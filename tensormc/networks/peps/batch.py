import jax
import jax.numpy as jnp
from functools import partial
import numpy as np
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
import tensormc.networks.peps.tensor as tensor
import tensormc.networks.peps.cmps as cmps
from tensormc.networks.peps.compress import SL_compress, PsiWE_fidelity
import tensormc.networks.peps.compress as compress
#------------------------------------------------------------------------------
def _tree_signature(tree):
    r'''
    Describe a pytree by its structure and leaf shapes and dtypes.
    Input:
        tree    : pytree to describe
    Return:
        treedef, signatures : tree structure and per-leaf (shape, dtype) pairs
    '''
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return treedef, tuple((tuple(leaf.shape), np.dtype(leaf.dtype).str) for leaf in leaves)
#------------------------------------------------------------------------------
def get_x1(Ls):
    r'''
    First column of the bulk scan: the first x whose left environment has stopped growing.
    Input:
        Ls      : left environments by column
    Return:
        x1      : first x with Ls[x] structurally equal to Ls[x+1]; len(Ls) if none
    '''
    for x in range(len(Ls)-1):
        if _tree_signature(Ls[x]) == _tree_signature(Ls[x+1]):
            return x
    return len(Ls)
#------------------------------------------------------------------------------
def get_x2(Rs):
    r'''
    Exclusive stop of the bulk scan: one past the last x whose right environment has stopped growing.
    Input:
        Rs      : right environments by column
    Return:
        x2      : x+1 for the last x with Rs[x] structurally equal to Rs[x-1]; 0 if none
    '''
    for x in range(len(Rs)-1, 0, -1):
        if _tree_signature(Rs[x]) == _tree_signature(Rs[x-1]):
            return x + 1
    return 0
#------------------------------------------------------------------------------
def get_t(x, y, ps, Ks, link):
    r'''
    Hopping amplitude of one link of the plaquette with lower-left corner (x, y).
          *----*
          |    |
         x,y---*
    Input:
        x, y    : lower-left corner of the plaquette
        ps      : samples by column and row
        Ks      : Ks[x][y][l] is the amplitude of the l-th link type from (x, y)
        link    : 'H'/'H0'/'H1' (x,y)->(x+1,y), 'V'/'V0'/'V1' (x,y)->(x,y+1),
                  'D+' (x,y)->(x+1,y+1), 'D-' (x+1,y)->(x,y+1)
    Return:
        t       : (Nb,) amplitude, conjugated where the source site is occupied
    '''
    if link[0] == 'H':  #account for H0 and H1
        t = Ks[x][y][0]
    elif link[0] == 'V':
        t = Ks[x][y][1]
    elif link == 'D+':
        t = Ks[x][y][2]
    elif link == 'D-':
        t = Ks[x+1][y][3]
    else:
      raise ValueError

    if link == 'D-':
        s0 = ps[x+1][y]
    else:
        s0 = ps[x][y]
    return jnp.where(s0 == 1, jnp.conj(t), t)  #hop from s0 to s1 contributes t.conj
    #return jnp.where(s0 == 1, t, jnp.conj(t))
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['link'])
def mark_site(link):
    r'''
    Flip mask of a link on the 2x2 plaquette.
    Input:
        link    : 'H0'/'H1'/'V0'/'V1'/'D+'/'D-'
    Return:
        s       : (4,) 0/1 mask over [LL, UL, LR, UR], with 1 on the two sites of the link
    '''
    if link == 'V0': #LL, UL
        s = [1, 1, 0, 0]
    elif link == 'V1': #LR, UR
        s = [0, 0, 1, 1]
    elif link == 'H0': #LL, LR
        s = [1, 0, 1, 0]
    elif link == 'H1': #UL, UR
        s = [0, 1, 0, 1]
    elif link == 'D+': #UL, UR
        s = [1, 0, 0, 1]
    elif link == 'D-': #UL, UR
        s = [0, 1, 1, 0]
    return jnp.array(s)
#------------------------------------------------------------------------------
@jax.jit
def coupling_mu(mu, ps):
    r'''
    On-site chemical-potential energy.
    Input:
        mu      : (Lx, Ly) chemical potentials
        ps      : (Lx, Ly, Nb) samples
    Return:
        H       : (Nb,) sum_i mu_i s_i
    '''
    print('Compile coupling_mu()')
    mu  = jnp.asarray(mu)
    ps  = jnp.asarray(ps)
    return jnp.tensordot(mu, ps, [[0,1],[0,1]]) #(Nb,)
#------------------------------------------------------------------------------
def coupling_nn(ps, n0=0):
    r'''
    Nearest-neighbor density repulsion.
    Input:
        ps      : (Lx, Ly, Nb) samples
        n0      : density offset; n0 = 1/2 matches the XXZ model
    Return:
        H       : (Nb,) sum_<ij> (n_i - n0) (n_j - n0)
    '''
    ps  = jnp.array(ps).transpose([2,0,1]) #[Nb, Lx, Ly]
    nnv = (ps[:, :, :-1]-n0) * (ps[:, :, 1:]-n0) #(Nb,Lx,Ly-1)
    nnh = (ps[:, :-1, :]-n0) * (ps[:, 1:, :]-n0) #(Nb,Lx-1,Ly)
    return jnp.sum(nnv, axis=(1, 2)) + jnp.sum(nnh, axis=(1, 2)) #(Nb,)
#------------------------------------------------------------------------------
def coupling_SzSz(ps):
    r'''
    Nearest-neighbor sum_<ij> Sz_i Sz_j for spin-1/2, with Sz = n - 1/2
    (n = 0 -> Sz = -1/2, n = 1 -> Sz = 1/2; S^+ maps to the hardcore boson b^dag).
    Input:
        ps      : (Lx, Ly, Nb) samples
    Return:
        H       : (Nb,) sum_<ij> Sz_i Sz_j
    '''
    ps_spin = jnp.transpose(jnp.array(ps)-0.5, [2,0,1]) #[Nb, Lx, Ly]
    ZZ_ver  = ps_spin[:, :, :-1] * ps_spin[:, :, 1:] #(Nb,Lx,Ly-1)
    ZZ_hor  = ps_spin[:, :-1, :] * ps_spin[:, 1:, :] #(Nb,Lx-1,Ly)
    return jnp.sum(ZZ_ver, axis=(1, 2)) + jnp.sum(ZZ_hor, axis=(1, 2)) #(Nb,)
#------------------------------------------------------------------------------
def twosite_action_v(mps, ps, data):
    r'''
    Amplitude after flipping the vertical bond (x,y)-(x,y+1) in a single column.
        x,y+1
        |
        x,y
    Input:
        mps     : one column of PEPS tensors
        ps      : one column of samples
        data    : {'y', 'L', 'R', 'B', 'T'}: row index, column environments, unit bottom env
                  below row y, and unit top env above row y+1
    Return:
        N_loc   : (Nb,) unit-scale amplitude, zero for aligned bonds
        s0, s1  : flipped samples at rows y and y+1
    '''
    y   = data['y']
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']

    s0, s1  = ps[y], ps[y+1]
    Nb  = s0.shape[0]

    fac = jnp.equal(s0 + s1, 1).astype(jnp.int64)
    s0  = (s0 + 1) % 2
    s1  = (s1 + 1) % 2
    hi  = tensor._hi_dtype(B.dtype)                      # fp64 / complex128 reduction
    LL  = tensor.slice_p(mps[y], s0)
    UL  = tensor.slice_p(mps[y+1], s1)
    B   = tensor.BT3(B, L[y], LL, R[y])
    B   = tensor.BT3(B, L[y+1], UL, R[y+1])
    N_loc = jnp.sum(B.astype(hi) * T.astype(hi), axis=(1,2,3))
    return N_loc * fac, s0, s1
#------------------------------------------------------------------------------
def twosite_action_h(peps, ps, data):
    r'''
    Amplitude after flipping the horizontal bond (x,y)-(x+1,y) in a two-column strip.
        s0--s2
    Input:
        peps    : the two PEPS columns (x, x+1)
        ps      : the two sample columns
        data    : {'y', 'L', 'R', 'B', 'T'}: row index, two-column environments, unit bottom
                  env below row y, and unit top env above row y
    Return:
        N_loc   : (Nb,) unit-scale amplitude, zero for aligned bonds
    '''
    y   = data['y']
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']
    s0, s2  = ps[0][y], ps[1][y]                         # LL, LR (row y horizontal pair)
    Nb  = s0.shape[0]
    fac = jnp.equal(s0 + s2, 1).astype(jnp.int64)        # 1 iff H bond antiparallel
    s0  = (s0 + 1) % 2                                    # flipped LL
    s2  = (s2 + 1) % 2                                    # flipped LR
    hi  = tensor._hi_dtype(B.dtype)
    LL  = tensor.slice_p(peps[0][y], s0)
    LR  = tensor.slice_p(peps[1][y], s2)
    B   = tensor.BT4(B, L[y], LL, LR, R[y])    # single row-y advance
    N_loc = jnp.sum(B.astype(hi) * T.astype(hi), axis=(1,2,3,4))
    return N_loc * fac
#------------------------------------------------------------------------------
def foursite_action(peps, ps, mark, data):
    r'''
    Amplitude after flipping one link of the 2x2 plaquette at rows (y, y+1) of a two-column strip.
    Input:
        peps    : the two PEPS columns (x, x+1)
        ps      : the two sample columns
        mark    : (4,) flip mask over [LL, UL, LR, UR] from mark_site
        data    : {'y', 'L', 'R', 'B', 'T'}: row index, two-column environments, unit bottom
                  env below row y, and unit top env above row y+1
    Return:
        N_loc   : (Nb,) unit-scale amplitude, zero unless exactly one marked site is occupied
        s0, s1, s2, s3 : flipped samples at LL, UL, LR, UR
    '''
    y   = data['y']
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']
    s0, s1, s2, s3  = ps[0][y], ps[0][y+1], ps[1][y], ps[1][y+1]
    Nb  = s0.shape[0]

    def hop(s0_, s1_, s2_, s3_):
        r'''
        Flip mask applied to one sample.
        Input:
            s0_, s1_, s2_, s3_ : samples at LL, UL, LR, UR
        Return:
            fac, s0, s1, s2, s3 : 1 if exactly one marked site is occupied, and flipped samples
        '''
        s   = jnp.array([s0_, s1_, s2_, s3_])
        fac = jnp.equal(jnp.dot(s, mark), 1).astype(jnp.int64)
        s   = (s + mark) % 2
        return fac, s[0], s[1], s[2], s[3]
    fac, s0, s1, s2, s3 = jax.vmap(hop)(s0, s1, s2, s3)

    hi  = tensor._hi_dtype(B.dtype)                      # fp64 / complex128 reduction
    LL  = tensor.slice_p(peps[0][y], s0)
    UL  = tensor.slice_p(peps[0][y+1], s1)
    LR  = tensor.slice_p(peps[1][y], s2)
    UR  = tensor.slice_p(peps[1][y+1], s3)
    B   = tensor.BT4(B, L[y], LL, LR, R[y])
    B   = tensor.BT4(B, L[y+1], UL, UR, R[y+1])
    N_loc = jnp.sum(B.astype(hi) * T.astype(hi), axis=(1,2,3,4))
    return N_loc * fac, s0, s1, s2, s3
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['sl_o'])
def coupling_hopping_v(Ks, peps, ps, env, sl_o=False):
    r'''
    Vertical nearest-neighbor hopping energy from single-column strips; horizontal bonds are
    obtained by calling it on the rotated lattice. Front/end columns are unrolled and the bulk
    between get_x1(Ls) and get_x2(Rs) uses jax.lax.scan.
    Input:
        Ks      : hopping amplitudes, Ks[x][y][1] for the vertical bond from (x, y)
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        env     : {'LE', 'RE'} column environments
        sl_o    : static flag to also return the holes, reusing the vertical environments
    Return:
        H       : (Nb,) vertical hopping energy
        zeros   : (Nb,) placeholder for the current
        o       : if sl_o, holes o[x][y] of shape (Nb, l*r*d*u)
    '''
    print('Compile coupling_hopping_v(sl_o={})'.format(sl_o))
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    LE  = env.get('LE')
    RE  = env.get('RE')
    ps  = jnp.array(ps)
    dtype   = peps[0][0].dtype

    def step(x, mps, L, R):
        r'''
        Vertical hopping energy and optional holes for one column.

        Input:
                x       : column index
                mps     : PEPS tensors in column x
                L, R    : surrounding column environments
        Return:
                H_sum   : (Nb,) top-normalized vertical hopping energy
                o_col   : if sl_o, top-normalized holes for each row
        '''
        W       = cmps.slice_p_col(mps, ps[x])
        TE, nrm_Ts  = tensor.SM_env(L, W, R, side='T')
        nrm_full    = nrm_Ts[0]
        N_loc   = TE[0].reshape((Nb,)).astype(tensor._hi_dtype(dtype))
        triv    = tensor.trivial_E(Nb, 3, dtype)
        ones    = jnp.ones([Nb], tensor._hi_real(dtype))
        B       = triv
        nrm_B   = ones
        if sl_o:
            o_col = []
        H_sum   = 0
        for y in range(Ly):
            if sl_o:
                T_h     = TE[y+1] if y+1 <= Ly-1 else triv
                nrm_h   = nrm_Ts[y+1] if y+1 <= Ly-1 else ones
                o_col.append(tensor.hole_row(L[y], R[y], B, T_h, N_loc, nrm_B, nrm_h, nrm_full).reshape([Nb, -1]))
            if y < Ly-1:
                T       = TE[y+2] if y+2 <= Ly-1 else triv
                nrm_T   = nrm_Ts[y+2] if y+2 <= Ly-1 else ones
                data    = {'y': y, 'L': L, 'R': R, 'B': B, 'T': T}
                hop, *_ = twosite_action_v(mps, ps[x], data)
                t       = get_t(x, y, ps, Ks, 'V')
                corr    = nrm_B * nrm_T / nrm_full
                H_sum   = H_sum + t * (hop / N_loc) * corr
                if sl_o or y < Ly-2:
                    B       = tensor.BT3(B, L[y], W[y], R[y])
                    B, s    = tensor._renorm_E(B)
                    nrm_B   = nrm_B * s
        if sl_o:
            return H_sum, o_col
        return H_sum

    def step_py(x):
        r'''
        Unrolled column (or column pair) x.
        Input:
            x       : column index
        Return:
            result  : result of step for column x
        '''
        print('-'*20, f'x: {x} (coupling_hopping_v)', '-'*20)
        L       = cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1]
        R       = cmps.trivial_E(Ly, Nb, dtype) if x == Lx-1 else RE[x+1]
        mps     = peps[x]
        H_col   = step(x, mps, L, R)
        return H_col
    def step_scan(_, x_):
        r'''
        Scanned bulk column (or column pair) x_ + x1.
        Input:
            _       : unused carry
            x_      : index into the stacked bulk
        Return:
            None, result : unchanged carry and result of step
        '''
        print('-'*20, f'x: {x_ + x1} (coupling_hopping_v)', '-'*20)
        L       = misc_j.take_x(LE_bulk, x_)
        R       = misc_j.take_x(RE_bulk, x_)
        mps     = misc_j.take_x(peps_bulk, x_)
        H_col   = step(x_ + x1, mps, L, R)
        return None, H_col

    xs  = list(range(Lx))
    Ls  = [cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1] for x in xs]
    Rs  = [cmps.trivial_E(Ly, Nb, dtype) if x == Lx-1 else RE[x+1] for x in xs]
    x1  = get_x1(Ls)
    x2  = max(get_x2(Rs), x1)
    Hs  = []
    if sl_o:
        o = []
    #----- front -----
    for x in xs[:x1]:
        result = step_py(x)
        if sl_o:
            H_col, o_col = result
            o.append(o_col)
        else:
            H_col = result
        Hs.append(H_col)
    #----- middle -----
    if x2 > x1:
        xs_bulk     = jnp.arange(x2-x1)
        peps_bulk   = misc_j.stack_x(peps[x1:x2])
        LE_bulk     = misc_j.stack_x(Ls[x1:x2])
        RE_bulk     = misc_j.stack_x(Rs[x1:x2])
        _, result   = jax.lax.scan(step_scan, None, xs_bulk)
        if sl_o:
            H_col, o_col = result
            o += [misc_j.take_x(o_col, x) for x in range(x2-x1)]
        else:
            H_col = result
        Hs += [misc_j.take_x(H_col, x) for x in range(x2-x1)]
    #----- end -----
    for x in xs[x2:Lx]:
        result = step_py(x)
        if sl_o:
            H_col, o_col = result
            o.append(o_col)
        else:
            H_col = result
        Hs.append(H_col)

    H   = jnp.sum(jnp.array(Hs), axis=(0,))
    if sl_o:
        return H, jnp.zeros([Nb]), o
    return H, jnp.zeros([Nb])
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['links'])
def coupling_hopping_hd(Ks, peps, ps, env, links=('H', 'D+', 'D-')):
    r'''
    Horizontal nearest-neighbor and diagonal next-nearest-neighbor hopping energy from
    two-column strips. Front/end column pairs are unrolled and the bulk between get_x1(Ls)
    and get_x2(Rs) uses jax.lax.scan.
    Input:
        Ks      : hopping amplitudes, Ks[x][y][0] for H, Ks[x][y][2] for D+, Ks[x][y][3] for D-
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        env     : {'LE', 'RE'} column environments
        links   : static subset of ('H', 'D+', 'D-'); 'H0' is accepted for 'H'
    Return:
        H       : (Nb,) hopping energy of the selected links
    '''
    print('Compile coupling_hopping_hd(links={})'.format(links))
    do_h    = 'H' in links or 'H0' in links
    diag    = tuple(link for link in links if link in ('D+', 'D-'))
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    LE  = env.get('LE')
    RE  = env.get('RE')
    ps  = jnp.array(ps)
    dtype   = peps[0][0].dtype

    def step(x, mps0, mps1, L, R):
        r'''
        Horizontal and diagonal hopping energy of the (x, x+1) column pair.

        Input:
                x       : left column index of the pair
                mps0    : PEPS tensors in column x
                mps1    : PEPS tensors in column x+1
                L, R    : surrounding two-column environments
        Return:
                H_sum   : (Nb,) top-normalized horizontal and diagonal hopping energy
        '''
        peps_   = [mps0, mps1]
        ps_     = [ps[x], ps[x+1]]
        W0      = cmps.slice_p_col(mps0, ps[x])
        W1      = cmps.slice_p_col(mps1, ps[x+1])
        TE, nrm_Ts  = tensor.DM_env(L, W0, W1, R, side='T')
        nrm_full    = nrm_Ts[0]
        N_loc   = TE[0].reshape((Nb,)).astype(tensor._hi_dtype(dtype))
        triv    = tensor.trivial_E(Nb, 4, dtype)
        ones    = jnp.ones([Nb], tensor._hi_real(dtype))
        B       = triv
        nrm_B   = ones
        if diag:
            marks   = jnp.array([mark_site(link) for link in diag])
        H_sum   = 0
        for y in range(Ly):
            # ---- horizontal NN at row y (single-row action, T = env above row y) ----
            if do_h:
                T_h     = TE[y+1] if y+1 <= Ly-1 else triv
                nrm_h   = nrm_Ts[y+1] if y+1 <= Ly-1 else ones
                data_h  = {'x': x, 'y': y, 'L': L, 'R': R, 'B': B, 'T': T_h}
                hop_h   = twosite_action_h(peps_, ps_, data_h)
                t_h     = get_t(x, y, ps, Ks, 'H')
                corr_h  = nrm_B * nrm_h / nrm_full
                H_sum   = H_sum + t_h * hop_h / N_loc * corr_h
            # ---- diagonals D+/D- at plaquette (y,y+1), T = env above row y+1 ----
            if y < Ly-1:
                if diag:
                    T_d     = TE[y+2] if y+2 <= Ly-1 else triv
                    nrm_d   = nrm_Ts[y+2] if y+2 <= Ly-1 else ones
                    data_d  = {'x': x, 'y': y, 'L': L, 'R': R, 'B': B, 'T': T_d}
                    ts      = [get_t(x, y, ps, Ks, link) for link in diag]
                    def body_fn(_, mark):
                        hop_loc, *_ = foursite_action(peps_, ps_, mark, data_d)
                        return None, hop_loc
                    _, hops = jax.lax.scan(body_fn, None, marks)
                    hop_sum = jnp.sum(hops * jnp.array(ts), axis=0)
                    corr_d  = nrm_B * nrm_d / nrm_full
                    H_sum   = H_sum + hop_sum / N_loc * corr_d
                if do_h or y < Ly-2:
                    B       = tensor.BT4(B, L[y], W0[y], W1[y], R[y])
                    B, s    = tensor._renorm_E(B)
                    nrm_B   = nrm_B * s
        return H_sum

    def step_py(x):
        r'''
        Unrolled column (or column pair) x.
        Input:
            x       : column index
        Return:
            result  : result of step for column x
        '''
        print('-'*20, f'x: {x} (coupling_hopping_hd)', '-'*20)
        return step(x, peps[x], peps[x+1], Ls[x], Rs[x])
    def step_scan(_, x_):
        r'''
        Scanned bulk column (or column pair) x_ + x1.
        Input:
            _       : unused carry
            x_      : index into the stacked bulk
        Return:
            None, result : unchanged carry and result of step
        '''
        print('-'*20, f'x: {x_ + x1} (coupling_hopping_hd)', '-'*20)
        L       = misc_j.take_x(LE_bulk, x_)
        R       = misc_j.take_x(RE_bulk, x_)
        mps0    = misc_j.take_x(peps_bulk, x_)
        mps1    = misc_j.take_x(peps_bulk, x_+1)
        H_col   = step(x_ + x1, mps0, mps1, L, R)
        return None, H_col

    xs  = list(range(Lx-1))
    Ls  = [cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1] for x in xs]
    Rs  = [cmps.trivial_E(Ly, Nb, dtype) if x == Lx-2 else RE[x+2] for x in xs]
    x1  = get_x1(Ls)
    x2  = max(get_x2(Rs), x1)
    Hs  = []
    #----- front -----
    for x in xs[:x1]:
        Hs.append(step_py(x))
    #----- middle -----
    if x2 > x1:
        xs_bulk     = jnp.arange(x2-x1)
        peps_bulk   = misc_j.stack_x(peps[x1:x2+1])
        LE_bulk     = misc_j.stack_x(Ls[x1:x2])
        RE_bulk     = misc_j.stack_x(Rs[x1:x2])
        _, H_col    = jax.lax.scan(step_scan, None, xs_bulk)
        Hs += [misc_j.take_x(H_col, x) for x in range(x2-x1)]
    #----- end -----
    for x in xs[x2:Lx-1]:
        Hs.append(step_py(x))
    return jnp.sum(jnp.array(Hs), axis=0)
#------------------------------------------------------------------------------
def attempt_hop_v(keys, mps, ps, data, P_old, nrm_old, stats):
    r'''
    Metropolis proposal on the vertical bond (y, y+1) of one column.
          s1
           |
          s0 (x,y)
    The acceptance ratio is (P_new / P_old) * (nrm_new / nrm_old)**2 with
    nrm_new = nrm_B * nrm_T.
    Input:
        keys    : (Nb,) PRNG keys
        mps     : one column of PEPS tensors
        ps      : one column of samples, updated in place
        data    : twosite_action_v data plus 'nrm_B' and 'nrm_T' scales of B and T
        P_old   : (Nb,) |unit amplitude|^2 of the current samples
        nrm_old : (Nb,) scale of the current amplitude
        stats   : (2,) [N_attempt, N_accpt]
    Return:
        keys, P_old, nrm_old, ps, stats : updated after the accept/reject step
    '''
    print('Compile attempt_hop_v()')
    nrm_B = data['nrm_B']
    nrm_T = data['nrm_T']
    N_loc, s0, s1 = twosite_action_v(mps, ps, data)   # unit-scale, * fac
    P_new   = jnp.abs(N_loc)**2                         # O(1)
    nrm_new = nrm_B * nrm_T                             # fp64 scale of the proposed amplitude
    ratio   = (P_new / P_old) * (nrm_new / nrm_old)**2  # |amp_new/amp_old|^2, O(1)
    def random_func(key_):
        r'''
        Uniform acceptance draw for one sample.
        Input:
            key_    : PRNG key
        Return:
            draw, key : uniform draw in [0, 1) and next PRNG key
        '''
        new_key, subkey = jax.random.split(key_)
        T_ = jax.random.uniform(subkey, minval=0, maxval=1, dtype=jnp.float64)
        return T_, new_key
    random_vec, keys = jax.vmap(random_func)(keys)
    accpt   = random_vec < ratio
    #----------------Update new ps-------------------
    y       = data['y']
    ps[y]   = jnp.where(accpt, s0, ps[y])
    ps[y+1] = jnp.where(accpt, s1, ps[y+1])
    N_acpt  = jnp.sum(accpt.astype(jnp.int64))
    stats   = stats + jnp.array([accpt.shape[0], N_acpt])
    P_old   = jnp.where(accpt, P_new, P_old)
    nrm_old = jnp.where(accpt, nrm_new, nrm_old)

    return keys, P_old, nrm_old, ps, stats
#------------------------------------------------------------------------------
def attempt_hop_h(keys, peps, ps, data, P_old, nrm_old, stats):
    r'''
    Metropolis proposal on the horizontal bond at row y of a two-column strip.
          s0--s2
    The acceptance ratio follows attempt_hop_v.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : the two PEPS columns (x, x+1)
        ps      : the two sample columns, updated in place
        data    : twosite_action_h data plus 'nrm_B' and 'nrm_T' scales of B and T
        P_old   : (Nb,) |unit amplitude|^2 of the current samples
        nrm_old : (Nb,) scale of the current amplitude
        stats   : (2,) [N_attempt, N_accpt]
    Return:
        keys, P_old, nrm_old, ps, stats : updated after the accept/reject step
    '''
    nrm_B   = data['nrm_B']
    nrm_T   = data['nrm_T']
    y       = data['y']
    N_loc   = twosite_action_h(peps, ps, data)           # unit-scale, * fac
    P_new   = jnp.abs(N_loc)**2                         # O(1)
    nrm_new = nrm_B * nrm_T                             # fp64 scale of the proposed amplitude
    ratio   = (P_new / P_old) * (nrm_new / nrm_old)**2  # |amp_new/amp_old|^2, O(1)
    def random_func(key_):
        r'''
        Uniform acceptance draw for one sample.
        Input:
            key_    : PRNG key
        Return:
            draw, key : uniform draw in [0, 1) and next PRNG key
        '''
        new_key, subkey = jax.random.split(key_)
        T_ = jax.random.uniform(subkey, minval=0, maxval=1, dtype=jnp.float64)
        return T_, new_key
    random_vec, keys = jax.vmap(random_func)(keys)
    accpt   = random_vec < ratio
    #----------------Update new ps-------------------
    s0      = (ps[0][y] + 1) % 2                        # flipped LL
    s2      = (ps[1][y] + 1) % 2                        # flipped LR
    ps[0][y] = jnp.where(accpt, s0, ps[0][y])
    ps[1][y] = jnp.where(accpt, s2, ps[1][y])
    N_acpt  = jnp.sum(accpt.astype(jnp.int64))
    stats   = stats + jnp.array([accpt.shape[0], N_acpt])
    P_old   = jnp.where(accpt, P_new, P_old)
    nrm_old = jnp.where(accpt, nrm_new, nrm_old)
    return keys, P_old, nrm_old, ps, stats
#------------------------------------------------------------------------------
def _sweep_V(keys, mps, ps_col, L, R, stats):
    r'''
    Metropolis proposals on every vertical bond of one column, bottom to top.
    Input:
        keys    : (Nb,) PRNG keys
        mps     : one column of PEPS tensors
        ps_col  : one column of samples
        L, R    : left and right column environments
        stats   : (2,) [N_attempt, N_accpt]
    Return:
        keys, ps_col, stats : updated keys, samples, and counts
    '''
    Ly          = len(ps_col)
    Nb          = len(ps_col[0])
    dtype       = mps[0].dtype
    W           = cmps.slice_p_col(mps, ps_col)
    TE, nrm_Ts  = tensor.SM_env(L, W, R, side='T') #Top environment (unit env + fp64 scale products)
    assert TE[0].shape == (Nb,1,1,1), TE[0].shape
    N_loc   = TE[0].reshape((Nb,))
    P_old   = jnp.abs(N_loc)**2                   # O(1) unit-scale |amplitude|^2
    nrm_old = nrm_Ts[0]                             # fp64 scale of the current amplitude (full strip)
    B       = tensor.trivial_E(Nb, 3, dtype)
    nrm_B   = jnp.ones([Nb], tensor._hi_real(dtype))          # running bottom-env scale product
    for y in range(Ly-1):
        T       = TE[y+2] if y+2 <= Ly-1 else tensor.trivial_E(Nb, 3, dtype)
        nrm_T   = nrm_Ts[y+2] if y+2 <= Ly-1 else jnp.ones([Nb], tensor._hi_real(dtype))
        data    = {'y': y, 'L': L, 'R': R, 'B': B, 'T': T, 'nrm_B': nrm_B, 'nrm_T': nrm_T}
        keys, P_old, nrm_old, ps_col, stats = attempt_hop_v(keys, mps, ps_col, data, P_old, nrm_old, stats)
        # --------- advance + renorm the running bottom env (accepted ps) --------
        LL      = tensor.slice_p(mps[y], ps_col[y])
        B       = tensor.BT3(B, L[y], LL, R[y])
        B, s    = tensor._renorm_E(B)
        nrm_B   = nrm_B * s
    return keys, ps_col, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter'])
def attempt_onecol(keys, mps, ps, L, R, Dl, biter):
    r'''
    Single-column Metropolis update: vertical-bond proposals (_sweep_V), then compression of the
    updated column into the next left environment.
    Input:
        keys    : (Nb,) PRNG keys
        mps     : one column of PEPS tensors
        ps      : one column of samples
        L, R    : left and right column environments
        Dl      : bond dimension of the compressed left environment
        biter   : SL_compress iterations
    Return:
        keys    : (Nb,) PRNG keys
        ps      : updated column of samples
        L       : new left environment
        L_nrm   : (Nb,) norm of the new left environment
        eps     : SL_compress convergence error
        stats   : (2,) [N_attempt, N_accpt]
    '''
    print('Compile attempt_onecol()')
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    keys, ps, stats = _sweep_V(keys, mps, ps, L, R, stats)
    keys, L, L_nrm, eps, _ = SL_compress(keys, cmps.slice_p_col(mps, ps), L, Dl, \
            side='L', biter=biter)
    return  keys, ps, L, L_nrm, eps, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter', 'V1'])
def attempt_twocol(keys, peps, ps, L, R1, R2, Dl, biter, V1):
    r'''
    Metropolis update of the column pair (x, x+1):
      (1) vertical bonds of column x (_sweep_V with R1),
      (2) horizontal bonds between x and x+1 (attempt_hop_h on the two-column strip with R2),
      (3) compression of column x into the next left environment,
      (4) if V1, vertical bonds of column x+1 with the new left env and a trivial right env.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : the two PEPS columns (x, x+1)
        ps      : the two sample columns
        L       : left environment of column x
        R1      : single-column right environment of column x, RE[x+1]
        R2      : two-column right environment of the pair, RE[x+2] or trivial at the last pair
        Dl      : bond dimension of the compressed left environment
        biter   : SL_compress iterations
        V1      : static flag for the last pair
    Return:
        keys    : (Nb,) PRNG keys
        ps      : updated sample columns
        L       : left environment of column x+1
        L_nrm   : (Nb,) norm of the new left environment
        eps     : SL_compress convergence error
        stats   : (2,) [N_attempt, N_accpt]
    '''
    print('Compile attempt_twocol()')
    Nb      = len(ps[0][0])
    Ly      = len(ps[0])
    dtype   = peps[0][0].dtype
    hi      = tensor._hi_dtype(dtype)
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    # ---------- (1) V0: vertical NN in column x via the onecol structure ----------
    keys, ps0, stats = _sweep_V(keys, peps[0], ps[0], L, R1, stats)
    ps[0]   = ps0
    # ---------- (2) H: horizontal NN between columns x, x+1 via twosite_action_h ----------
    W0      = cmps.slice_p_col(peps[0], ps[0])
    W1      = cmps.slice_p_col(peps[1], ps[1])
    TE, nrm_Ts = tensor.DM_env(L, W0, W1, R2, side='T')
    assert TE[0].shape == (Nb,1,1,1,1), TE[0].shape
    N_loc   = TE[0].reshape((Nb,))
    P_old   = jnp.abs(N_loc.astype(hi))**2
    nrm_old = nrm_Ts[0]
    B       = tensor.trivial_E(Nb, 4, dtype)
    nrm_B   = jnp.ones([Nb], tensor._hi_real(dtype))
    for y in range(Ly):
        T       = TE[y+1] if y+1 <= Ly-1 else tensor.trivial_E(Nb, 4, dtype)
        nrm_T   = nrm_Ts[y+1] if y+1 <= Ly-1 else jnp.ones([Nb], tensor._hi_real(dtype))
        data    = {'y': y, 'L': L, 'R': R2, 'B': B, 'T': T, 'nrm_B': nrm_B, 'nrm_T': nrm_T}
        keys, P_old, nrm_old, ps, stats = attempt_hop_h(keys, peps, ps, data, P_old, nrm_old, stats)
        if y < Ly-1:
            LL      = tensor.slice_p(peps[0][y], ps[0][y])
            LR      = tensor.slice_p(peps[1][y], ps[1][y])
            B       = tensor.BT4(B, L[y], LL, LR, R2[y])
            B, s    = tensor._renorm_E(B)
            nrm_B   = nrm_B * s
    # ---------- (3) SL_compress column x -> LE[x] ----------
    keys, L, L_nrm, eps, _ = SL_compress(keys, cmps.slice_p_col(peps[0], ps[0]), L, Dl, \
                    side='L', biter=biter)
    # ---------- (4) V1: vertical NN in column x+1 via onecol (last pair only) ----------
    if V1:
        R_triv = cmps.trivial_E(Ly, Nb, dtype)
        keys, ps1, stats = _sweep_V(keys, peps[1], ps[1], L, R_triv, stats)
        ps[1] = ps1
    return  keys, ps, L, L_nrm, eps, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter'])
def MC_sweep_onecol(keys, peps, ps, Dl, RE, biter):
    r'''
    Left-to-right Metropolis sweep with single-column updates (attempt_onecol). Front/end columns
    are unrolled; the bulk from misc.get_x1(D, Dl) to get_x2(Rs) uses jax.lax.scan.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        Dl      : bond dimension of the compressed left environments
        RE      : right environments
        biter   : SL_compress iterations
    Return:
        keys    : (Nb,) PRNG keys
        env     : {'LE', 'epsL_MC', 'p_accpt'}
        ps      : new samples by column
    '''
    print('Compile MC_sweep_onecol()')
    dtype = peps[0][0].dtype
    def step_py(carry, x):
        r'''
        Unrolled sweep step at column (or column pair) x.
        Input:
            carry   : sweep state
            x       : column index
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (MC step_py)', '-'*20)
        keys, L, stats = carry
        R       = cmps.trivial_E(Ly, Nb, dtype) if x == Lx - 1 else RE[x+1]
        mps     = peps[x]
        ps_col  = ps[x]
        keys, ps_col, L, nrm, eps, stats_ = \
                attempt_onecol(keys, mps, ps_col, L, R, Dl, biter)
        stats   += stats_
        return (keys, L, stats), (ps_col, L, nrm, eps)
    def step_scan(carry, x):
        r'''
        Scanned sweep step at bulk index x.
        Input:
            carry   : sweep state
            x       : index into the stacked bulk
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (MC step_scan)', '-'*20)
        keys, L, stats = carry
        R       = misc_j.take_x(RE_bulk, x)
        mps     = misc_j.take_x(peps_bulk, x)
        ps_col  = misc_j.take_x(ps_bulk, x)
        keys, ps_col, L, nrm, eps, stats_ = \
                attempt_onecol(keys, mps, ps_col, L, R, Dl, biter)
        stats   += stats_
        return (keys, L, stats), (ps_col, L, nrm, eps)

    ps_new, LE, LE_nrm, epsL = [], [], [], []
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    Lx      = len(ps)
    Ly      = len(ps[0])
    Nb      = len(ps[0][0])
    xs      = list(range(Lx))
    Rs      = [cmps.trivial_E(Ly, Nb, dtype) if x == Lx-1 else RE[x+1] for x in xs]
    D       = peps[0][0].shape[2]
    x1      = min(misc.get_x1(D, Dl) if D > 1 else 0, Lx)
    x2      = max(get_x2(Rs), x1)
    carry   = keys, cmps.trivial_E(Ly, Nb, dtype), stats
    #----- front -----
    for x in xs[:x1]:
        carry, (ps_col, L, nrm, eps) = step_py(carry, x)
        ps_new.append(ps_col)
        LE.append(L)
        LE_nrm.append(nrm)
        epsL.append(eps)
    #----- middle -----
    if x2 > x1:
        peps_bulk   = misc_j.stack_x(peps[x1:x2])
        ps_bulk     = misc_j.stack_x(ps[x1:x2])
        RE_bulk     = misc_j.stack_x(Rs[x1:x2])
        xs_bulk     = jnp.arange(x2-x1)
        carry, Y    = jax.lax.scan(step_scan, carry, xs_bulk)
        ps_new      += [misc_j.take_x(Y[0], i) for i in range(x2-x1)]
        LE          += [misc_j.take_x(Y[1], i) for i in range(x2-x1)]
        LE_nrm      += list(Y[2])
        epsL        += list(Y[3])
    #----- end -----
    for x in xs[x2:Lx]:
        carry, (ps_col, L, nrm, eps) = step_py(carry, x)
        ps_new.append(ps_col)
        LE.append(L)
        LE_nrm.append(nrm)
        epsL.append(eps)

    keys, _, stats = carry
    env = {'LE': LE, 'epsL_MC': epsL, 'p_accpt': stats[1]/stats[0]}
    return  keys, env, ps_new
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter'])
def MC_sweep_twocol(keys, peps, ps, Dl, RE, biter):
    r'''
    Left-to-right Metropolis sweep with column-pair updates (attempt_twocol). Front/end pairs are
    unrolled and the bulk uses jax.lax.scan; the last pair stays unrolled for its V1 sweep.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        Dl      : bond dimension of the compressed left environments
        RE      : right environments
        biter   : SL_compress iterations
    Return:
        keys    : (Nb,) PRNG keys
        env     : {'LE', 'epsL_MC', 'p_accpt'}; LE[Lx-1] is None
        ps      : new samples by column
    '''
    print('Compile MC_sweep_twocol()')
    dtype   = peps[0][0].dtype
    def step(carry, x, mps0, mps1, ps1, R1, R2, V1):
        r'''
        Metropolis moves of the (x, x+1) column pair.

        Input:
            carry   : (keys, L, ps0, stats); ps0 is column x after the previous pair's H moves
            x       : left column index of the pair
            mps0    : PEPS tensors in column x
            mps1    : PEPS tensors in column x+1
            ps1     : samples of column x+1 before this pair
            R1      : single-column right env of column x
            R2      : two-column right env of the pair
            V1      : static flag for the last pair, which also sweeps column x+1 vertically
        Return:
            carry   : (keys, L, ps1, stats) with ps1 after this pair's moves
            Y       : (ps0, L, L_nrm, eps) with ps0 final for column x
        '''
        keys, L, ps0, stats = carry
        keys, ps_pair, L, L_nrm, eps, stats_ = attempt_twocol(
                keys, [mps0, mps1], [list(ps0), list(ps1)], L, R1, R2, Dl, biter, V1)
        stats   += stats_
        return (keys, L, ps_pair[1], stats), (ps_pair[0], L, L_nrm, eps)
    def step_py(carry, x):
        r'''
        Unrolled sweep step at column (or column pair) x.
        Input:
            carry   : sweep state
            x       : column index
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (MC_twocol step_py)', '-'*20)
        return step(carry, x, peps[x], peps[x+1], ps[x+1], R1s[x], R2s[x], x == Lx-2)
    def step_scan(carry, x_):
        r'''
        Scanned sweep step at bulk index x_.
        Input:
            carry   : sweep state
            x_      : index into the stacked bulk
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x_ + x1} (MC_twocol step_scan)', '-'*20)
        mps0    = misc_j.take_x(peps_bulk, x_)
        mps1    = misc_j.take_x(peps_bulk, x_+1)
        ps1     = misc_j.take_x(ps_bulk, x_+1)
        R1      = misc_j.take_x(R1_bulk, x_)
        R2      = misc_j.take_x(R2_bulk, x_)
        return step(carry, x_ + x1, mps0, mps1, ps1, R1, R2, False)

    Nb      = len(ps[0][0])
    Lx      = len(ps)
    Ly      = len(ps[0])
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    xs      = list(range(Lx-1))
    R1s     = [RE[x+1] for x in xs]
    R2s     = [cmps.trivial_E(Ly, Nb, dtype) if x == Lx-2 else RE[x+2] for x in xs]
    D       = peps[0][0].shape[2]
    x1      = min(misc.get_x1(D, Dl) if D > 1 else 0, Lx-2)
    x2      = max(min(get_x2(R1s), get_x2(R2s), Lx-2), x1)
    ps_new, LE, LE_nrm, epsL = [], [], [], []
    carry   = keys, cmps.trivial_E(Ly, Nb, dtype), ps[0], stats
    #----- front -----
    for x in xs[:x1]:
        carry, (ps_col, L, L_nrm, eps) = step_py(carry, x)
        ps_new.append(ps_col)
        LE.append(L)
        LE_nrm.append(L_nrm)
        epsL.append(eps)
    #----- middle -----
    if x2 > x1:
        peps_bulk   = misc_j.stack_x(peps[x1:x2+1])
        ps_bulk     = misc_j.stack_x(ps[x1:x2+1])
        R1_bulk     = misc_j.stack_x(R1s[x1:x2])
        R2_bulk     = misc_j.stack_x(R2s[x1:x2])
        carry, Y    = jax.lax.scan(step_scan, carry, jnp.arange(x2-x1))
        ps_new      += [misc_j.take_x(Y[0], i) for i in range(x2-x1)]
        LE          += [misc_j.take_x(Y[1], i) for i in range(x2-x1)]
        LE_nrm      += list(Y[2])
        epsL        += list(Y[3])
    #----- end -----
    for x in xs[x2:Lx-1]:
        carry, (ps_col, L, L_nrm, eps) = step_py(carry, x)
        ps_new.append(ps_col)
        LE.append(L)
        LE_nrm.append(L_nrm)
        epsL.append(eps)
    keys, _, ps_last, stats = carry
    ps_new.append(list(ps_last))
    #For LE[Lx-1]
    LE.append(None)
    LE_nrm.append(None)
    epsL.append(0)
    env = {'LE': LE, 'epsL_MC': epsL, 'p_accpt': stats[1]/stats[0]}
    return  keys, env, ps_new
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['batched'])
def to_vec(O, batched=True):
    r'''
    Flatten a nested list of arrays into one vector.
    Input:
        O       : nested list of arrays
        batched : True keeps the leading batch axis
    Return:
        V       : (Nb, Np) if batched, else (Np,)
    '''
    print('Compile to_vec()')
    O   = jax.tree_util.tree_leaves(O) #flatten to 1D list
    if batched:
        Nb  = O[0].shape[0]
        O   = [x.reshape(Nb, -1) for x in O]
        return jnp.concatenate(O, axis=1)
    else:
        O   = [x.reshape(-1) for x in O]
        return jnp.concatenate(O, axis=0)
#------------------------------------------------------------------------------
@jax.jit
def to_array(V, O):
    r'''
    Reshape a flat vector into the nested tensor list of O; O only provides the shapes.
    Input:
        V       : (Np,) flat vector
        O       : (Lx, Ly) nested list of tensors, or (_, tensor) tuples
    Return:
        V_array : (Lx, Ly) nested list of tensors with the shapes of O
    '''
    i       = 0
    V_array = []
    Lx, Ly  = len(O), len(O[0])
    for x in range(Lx):
        col = []
        for y in range(Ly):
            T       = O[x][y]
            shape   = T[1].shape if isinstance(T, tuple) else T.shape
            dim     = np.prod(shape)
            col.append(jnp.reshape(V[i:i+dim], shape))
            i       += dim
        V_array.append(col)
    return V_array
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dp', 'biter', 'side'])
def SL_env(keys, peps, ps, Dp, biter=6, side='L'):
    r'''
    Single-layer boundary environments by successive SL_compress.
    LE[x] contracts columns 0..x and RE[x] columns x..Lx-1; each is normalized, with its
    conditional norm in nrms. 'T'/'B' rotate the lattice and return 'L'/'R' of the rotated one.
    Front/end columns are unrolled and the bulk uses jax.lax.scan.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        Dp      : bond dimension of the compressed environments
        biter   : SL_compress iterations
        side    : 'L', 'R', 'T', or 'B'
    Return:
        keys    : (Nb,) PRNG keys
        env     : environments by column; the last one in the sweep direction is None
        nrms    : conditional norms by column
        epss    : SL_compress convergence errors by column
        info    : {'phase', 'amp', 'ovs'}: amplitude phase, amplitude, and compression overlaps
    '''
    assert side in ['L', 'R', 'T', 'B']
    assert len(peps) > 3
    print('Compile SL_env(side=\'{}\')'.format(side))
    dtype = peps[0][0].dtype

    if side == 'T' or side == 'B':
        peps = misc_j.rotate_array(peps, r=1)  #discarded after use
        ps   = misc_j.rotate_array(ps, r=1)
        side = 'L' if side == 'T' else 'R'
        return SL_env(keys, peps, ps, Dp, biter=biter, side=side)


    def step_py(carry, x):
        r'''
        Unrolled sweep step at column (or column pair) x.
        Input:
            carry   : sweep state
            x       : column index
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (SL env {side})', '-'*20)
        keys, E = carry
        W       = cmps.slice_p_col(peps[x], ps[x])
        keys, E, nrm, eps, ov = SL_compress(keys, W, E, Dp, side, biter)
        return (keys, E), (E, nrm, eps, ov)
    def step_scan(carry, x):
        r'''
        Scanned sweep step at bulk index x.
        Input:
            carry   : sweep state
            x       : index into the stacked bulk
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (SL env {side})', '-'*20)
        keys, E = carry
        mps     = misc_j.take_x(peps_bulk, x)
        ps_col  = misc_j.take_x(ps_bulk, x)
        W       = cmps.slice_p_col(mps, ps_col)
        keys, E, nrm, eps, ov = SL_compress(keys, W, E, Dp, side, biter)
        return (keys, E), (E, nrm, eps, ov)

    env, nrms, epss, ovs = [], [], [], []
    Lx      = len(peps)
    Ly      = len(peps[0])
    Nb      = len(ps[0][0])

    xs      = list(range(Lx)) if side == 'L' else list(range(Lx-1,-1,-1))
    D       = peps[0][0].shape[2]
    x1      = min(misc.get_x1(D, Dp), Lx)
    x2      = max(x1, Lx-(x1-1))
    Lx_bulk = x2 - x1
    E       = cmps.trivial_E(Ly, Nb, dtype)
    carry   = keys, E

    for x in xs[:x1]:
        carry, (E, nrm, eps, ov) = step_py(carry, x)
        env.append(E)
        nrms.append(nrm)
        epss.append(eps)
        ovs.append(ov)

    if x2 > x1:
        xs_bulk     = jnp.arange(Lx_bulk)  # x = 0..nsteps-1 indexes the stacked bulk
        peps_bulk   = misc_j.stack_x([peps[x] for x in xs[x1:x2]])  #xs in reverse order if 'R'
        ps_bulk     = misc_j.stack_x([ps[x]   for x in xs[x1:x2]])
        carry, Y    = jax.lax.scan(step_scan, carry, xs_bulk)
        env         += [misc_j.take_x(Y[0], x) for x in range(Lx_bulk)]
        nrms        += list(Y[1])
        epss        += list(Y[2])
        ovs         += list(Y[3])

    for x in xs[x2:]:
        carry, (E, nrm, eps, ov) = step_py(carry, x)
        env.append(E)
        nrms.append(nrm)
        epss.append(eps)
        ovs.append(ov)
    keys, _     = carry

    assert env[-1] is None
    if side == 'R':
        env.reverse()
        nrms.reverse()
        epss.reverse()
        ovs.reverse()
    amp     = jnp.prod(jnp.array(nrms), axis=0)
    phase   = amp/jnp.abs(amp)

    print('SL_env x1:', x1)
    misc_j.show_mem('SL env {}'.format(side), env)
    return keys, env, nrms, epss, {'phase': phase, 'amp': amp, 'ovs': ovs}
#------------------------------------------------------------------------------
@jax.jit
def SL_o(peps, ps, env):
    r'''
    Holes of the single-layer amplitude, o[x][y] = d<s|Psi>/dA[x][y] / <s|Psi>.
    Input:
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        env     : {'LE', 'RE'} column environments
    Return:
        o       : (Lx, Ly) nested list of (Nb, l*r*d*u) holes
    '''
    print('Compile SL_o()')
    Lx      = len(peps)
    Ly      = len(peps[0])
    Nb      = len(ps[0][0])
    LE      = env.get('LE')
    RE      = env.get('RE')
    dtype   = peps[0][0].dtype
    o       = []
    for x in range(Lx):
        L   = cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1]
        R   = cmps.trivial_E(Ly, Nb, dtype) if x == Lx - 1 else RE[x+1]
        W   = cmps.slice_p_col(peps[x], ps[x])
        col = tensor.get_loghole(L, W, R)
        col = [t.reshape([Nb,-1]) for t in col]
        o.append(col)
    return o
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['vec'])
def SL_O(peps, ps, env, vec=True):
    r'''
    Full log-derivatives with the physical index restored (SL_o, then hit_O).
    Input:
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        env     : {'LE', 'RE'} column environments
        vec     : static flag to flatten the result with to_vec
    Return:
        O       : (Nb, Np) if vec, else (Lx, Ly) nested list of (Nb, p, l, r, d, u)
    '''
    print('Compile SL_O()')
    o   = SL_o(peps, ps, env)
    O   = hit_O(peps, ps, o)
    if not vec:
        return O
    else:
        return to_vec(O)
#------------------------------------------------------------------------------
@jax.jit
def hit_O(peps, ps, o):
    r'''
    Place each hole on its sampled physical index.
    Input:
        peps    : columns of PEPS tensors, used for the physical dimension
        ps      : samples by column and row
        o       : (Lx, Ly) nested list of (Nb, l, r, d, u) holes
    Return:
        O       : (Lx, Ly) nested list of (Nb, p, l, r, d, u)
    '''
    if isinstance(peps[0][0], tuple):
        nd = peps[0][0][1].shape[0]
    else:
        nd = peps[0][0].shape[0]
    _f = lambda p_, o_: tensor.put_data(p_, o_, nd=nd)
    return jax.tree.map(_f, ps, o)
#------------------------------------------------------------------------------
@jax.jit
def apply_Od(o, ps, Y, peps):
    r'''
    X = O^dag Y from the holes, without forming O.
    Input:
        o       : (Lx, Ly) nested list of (Nb, l*r*d*u) holes
        ps      : samples by column and row
        Y       : (Nb,)
        peps    : columns of PEPS tensors, used for the shapes
    Return:
        X       : (Np,)
    '''
    Lx  = len(ps)
    Ly  = len(ps[0])
    X   = []
    for x in range(Lx):
        for y in range(Ly):
            ts  = []
            K   = peps[x][y].shape[0]
            for k in range(K):
                o2  = jnp.where(ps[x][y][:,None] == k, o[x][y], 0)
                ts.append(o2.T.conj() @ Y)
            T   = jnp.stack(ts, axis=0).reshape([-1])
            X.append(T)
    return jnp.concatenate(X)
#------------------------------------------------------------------------------
@jax.jit
def apply_O(o, ps, X, peps):
    r'''
    Y = O X from the holes, without forming O.
    Input:
        o       : (Lx, Ly) nested list of (Nb, l*r*d*u) holes
        ps      : samples by column and row
        X       : (Np,)
        peps    : columns of PEPS tensors, used for the shapes
    Return:
        Y       : (Nb,)
    '''
    Lx  = len(ps)
    Ly  = len(ps[0])
    Nb  = o[0][0].shape[0]
    i   = 0
    Y   = 0
    for x in range(Lx):
        for y in range(Ly):
            shp = peps[x][y].shape
            dim = np.prod(shp)
            t   = X[i:i+dim].reshape(shp) #(nd, l, r, d, u)
            t   = tensor.slice_p(t, ps[x][y]).reshape([Nb,-1]) #(Nb,l*r*d*u)
            Y   += jnp.sum(o[x][y] * t, axis=1) #einsum('sa,sa->s', o[x][y], t)
            i   += dim
    return Y
#------------------------------------------------------------------------------
@jax.jit
def apply_Od_sym(o, ps, Y, peps, fold):
    r'''
    Symmetry-reduced O^dag: Ot^dag Y = fold(O^dag Y), with Ot = O B, B the orthonormal
    orbit-indicator basis of the point-group symmetric subspace, and fold = B^dag.
    Input:
        o       : (Lx, Ly) nested list of (Nb, l*r*d*u) holes
        ps      : samples by column and row
        Y       : (Nb,)
        peps    : columns of PEPS tensors, used for the shapes
        fold    : (Np,) -> (Ntheta,), B^dag
    Return:
        dth     : (Ntheta,)
    '''
    return fold(apply_Od(o, ps, Y, peps))
#------------------------------------------------------------------------------
@jax.jit
def apply_O_sym(o, ps, dth, peps, expand):
    r'''
    Symmetry-reduced O: Ot dth = O expand(dth), with expand = B (see apply_Od_sym).
    Input:
        o       : (Lx, Ly) nested list of (Nb, l*r*d*u) holes
        ps      : samples by column and row
        dth     : (Ntheta,)
        peps    : columns of PEPS tensors, used for the shapes
        expand  : (Ntheta,) -> (Np,), B
    Return:
        Y       : (Nb,)
    '''
    return apply_O(o, ps, expand(dth), peps)
#------------------------------------------------------------------------------
#@partial(jax.jit, static_argnames=['group_ops'])
def get_OOdag_sym(o, ps, peps, group_ops):
    r'''
    Symmetry-reduced minSR Gram matrix from the holes, without forming O:

        T = Ot Ot^dag = O Pi O^dag = (1/|G|) sum_g (P_g O) O^dag

    where Pi = B B^dag = (1/|G|) sum_g P_g is the point-group projector on parameter space.
    Since O[x][y][s,p,:] = delta(ps[x][y][s], p) o[x][y][s,:], each group element contributes

        [(P_g O) O^dag][s,s'] = sum_{x,y} (psg[x][y][s] == ps[x][y][s']) (og[x][y] o[x][y]^dag)[s,s']

    with og = g(o) and psg = g(ps) using the same site and leg transform.
    Input:
        o         : (Lx, Ly) nested list of (Nb, l*r*d*u) holes
        ps        : samples by column and row
        peps      : columns of PEPS tensors, used for the (l, r, d, u) shapes
        group_ops : tuple of |G| callables mapping a nested per-site tree (batch axis 0) to its
                    transformed tree; applied to both the (Nb, l, r, d, u) holes and the samples
    Return:
        T         : (Nb, Nb) O Pi O^dag
    '''
    print('Compile get_OOdag_sym()')
    Lx, Ly  = len(o), len(o[0])
    Nb      = o[0][0].shape[0]
    o5      = [[o[x][y].reshape((Nb,) + peps[x][y].shape[1:]) for y in range(Ly)]
               for x in range(Lx)]                       # unflatten legs for the group ops
    NG      = len(group_ops)
    T       = 0
    for op in group_ops:
        og  = op(o5)                                     # transformed hole tree (Nb,l,r,d,u)
        psg = op(ps)                                     # transformed sample tree (Nb,)
        for x in range(Lx):
            for y in range(Ly):
                mask    = psg[x][y][:, None] == ps[x][y][None, :]          # (Nb,Nb)
                ogf     = og[x][y].reshape(Nb, -1)
                of      = o5[x][y].reshape(Nb, -1)
                T       = T + mask * (ogf @ of.conj().T)                   # (Nb,Nb)
    return T / NG
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['batched'])
def LR_invert(env, batched=True):
    r'''
    Mirror a nested column list left-to-right, swapping the l and r legs of each tensor.
    Input:
        env     : list of columns, each an Ly-list of 5-leg tensors or None
        batched : True for (Nb, p, l, r, d, u) tensors, False for (p, l, r, d, u)
    Return:
        env_inv : mirrored list of columns
    '''
    def _f(T):
        r'''
        Swap the l and r legs of one unbatched tensor.
        Input:
            T       : (p, l, r, d, u)
        Return:
            T       : (p, r, l, d, u)
        '''
        return T.transpose([0,2,1,3,4])
    env_inv = []
    for col in env[::-1]:
        if col is None:
            env_inv.append(None)
        else:
            if batched:
                env_inv.append(jax.vmap(_f)(col))
            else:
                env_inv.append([_f(T) for T in col])
    return env_inv
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def SL_fidelity(
        peps,
        ps,
        env,
        side='L',
        ):
    r'''
    Fidelity of each compressed environment against its uncompressed one-column update,
    |<Psi|W R>|^2 / <W R|W R> with <Psi|Psi> = 1. 'L' is handled by mirroring to 'R'.
    Input:
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        env     : environments by column
        side    : 'L' or 'R'
    Return:
        fids    : (Lx, Nb); the first column in the sweep direction is 1
    '''
    print('Compile SL_fidelity(side=\'{}\')'.format(side))
    if side == 'L':
        peps = [[T.transpose([0,2,1,3,4]) for T in col] for col in peps[::-1]]
        env  = env[::-1]
        ps   = ps[::-1]
    Lx      = len(peps)
    Ly      = len(peps[0])
    Nb      = ps[0][0].shape[0]
    dtype   = peps[0][0].dtype
    fids    = [jnp.ones(Nb)]
    for x in range(1, Lx):
        Psi = env[x]
        W   = cmps.slice_p_col(peps[x], ps[x]) #Ly-list of 6-leg tensors
        R   = cmps.trivial_E(Ly, Nb, dtype) if x == Lx-1 else env[x+1]
        fid = PsiWE_fidelity(Psi, W, R, side='R') #always R, already inverted if L
        fids.append(fid)
    if side == 'L':
        fids    = fids[::-1]
    return jnp.array(fids) #(Lx,Nb)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def SL_loss(
        peps,
        ps,
        env,
        ovs,
        side='L',
        ):
    r'''
    Compression loss 1 - |<Psi|W R>|^2 / <W R|W R> for every SL_compress iteration, from the
    overlaps returned by SL_env. 'L' is handled by mirroring to 'R'.
    Input:
        peps    : columns of PEPS tensors
        ps      : samples by column and row
        env     : environments by column
        ovs     : per-column SL_compress overlaps |<Psi|W R>| for each iteration
        side    : 'L' or 'R'
    Return:
        loss    : (Lx, biter, Nb); zero for the first column in the sweep direction
    '''
    print('Compile SL_loss(side=\'{}\')'.format(side))
    dtype   = peps[0][0].dtype
    if side == 'L':
        peps = [[T.transpose([0,2,1,3,4]) for T in col] for col in peps[::-1]]
        env  = env[::-1]
        ps   = ps[::-1]
        ovs  = ovs[::-1]
    Lx      = len(peps)
    Ly      = len(peps[0])
    Nb      = ps[0][0].shape[0]
    fids    = [None]
    for x in range(1, Lx):
        Psi = env[x]
        W   = cmps.slice_p_col(peps[x], ps[x]) #Ly-list of 6-leg tensors
        R   = cmps.trivial_E(Ly, Nb, dtype) if x == Lx-1 else env[x+1]
        #fid = PsiWE_fidelity(Psi, W, R, side='R') #always R, already inverted if L
        WRWR = compress.get_WRWR(Psi, W, R, side='R')
        fid = ovs[x]**2/WRWR[None,:]
        fids.append(fid)
    fids[0] = jnp.ones_like(fids[1])
    if side == 'L':
        fids    = fids[::-1]
    return 1-jnp.array(fids) #(Lx,iter,Nb)
#------------------------------------------------------------------------------


