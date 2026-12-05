import jax
import jax.numpy as jnp
from functools import partial
import numpy as np
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
from tensormc.networks.peps.batch import get_x1, get_x2
import tensormc.networks.fpeps.tensor as tensor
import tensormc.networks.fpeps.cmps as cmps
import tensormc.networks.fpeps.sparse as sparse
from tensormc.networks.fpeps.compress import  SL_compress as sl_compress  #unbatched

#SAMPLE INDEX IS THE FIRST INDEX!!!
#------------------------------------------------------------------------------
def get_single_s(s, spin=None):
    r'''
    Occupation of one spin species from spinful samples, with the encoding
    0 -> (0,0), 1 -> (0,1), 2 -> (1,1), 3 -> (1,0) of (up, down), so that the parity of s
    equals that of up + down.
    Input:
        s       : samples, values in [0, 1, 2, 3] (or 0/1 if spin is None)
        spin    : None for spinless, 0 for up, 1 for down
    Return:
        n       : occupation of the selected spin, same shape as s; s itself if spin is None
    '''
    if spin is None:
        return s
    elif spin == 0:
        return jnp.array([0, 0, 1, 1], dtype=jnp.int32)[s]  # shape (Nb,)
    elif spin == 1:
        return jnp.array([0, 1, 1, 0], dtype=jnp.int32)[s]  # shape (Nb,)
    else:
        raise ValueError
#------------------------------------------------------------------------------
def to_ss(s):
    r'''
    Split spinful samples into (up, down) occupations: 0 -> (0,0), 1 -> (0,1), 2 -> (1,1),
    3 -> (1,0), so that the parity of s equals that of up + down.
    Input:
        s       : int or array with values in [0, 1, 2, 3]
    Return:
        ss      : s.shape + (2,) occupations (up, down)
    '''
    return jnp.array([[0, 0],
                      [0, 1],
                      [1, 1],
                      [1, 0]])[s]
#------------------------------------------------------------------------------
def to_s(ss):
    r'''
    Combine (up, down) occupations into a spinful sample: (0,0) -> 0, (0,1) -> 1, (1,1) -> 2,
    (1,0) -> 3 (inverse of to_ss). Unbatched.
    Input:
        ss      : (2,) occupations (up, down)
    Return:
        s       : sample in [0, 1, 2, 3]
    '''
    s_table = jnp.array([[0, 1],
                         [3, 2]], dtype=jnp.int32)
    su, sd  = ss[0], ss[1]
    s       = s_table[su, sd]
    return s
#------------------------------------------------------------------------------
def get_t(x, y, ps, Ks, link, spin=None):
    r'''
    Hopping amplitude of one link of the plaquette with lower-left corner (x, y).
          *----*
          |    |
         x,y---*
    Input:
        x, y    : lower-left corner of the plaquette
        ps      : samples by column and row
        Ks      : (Lx, Ly, nlink), or (2, Lx, Ly, nlink) if spinful; Ks[..., x, y, l] is the
                  amplitude of link type l from (x, y): 0 H, 1 V, 2 D+, 3 D-
        link    : 'H' (x,y)->(x+1,y), 'V' (x,y)->(x,y+1), 'D+' (x,y)->(x+1,y+1),
                  'D-' (x+1,y)->(x,y+1)
        spin    : None for spinless, 0/1 for the hopping spin
    Return:
        t       : (Nb,) amplitude, conjugated where the source site is occupied
    '''
    if Ks.ndim == 4:
        Ks = Ks[spin]
    else:
        assert Ks.ndim == 3, Ks.shape
    if link == 'H':
        t = Ks[x][y][0]
    elif link == 'V':
        t = Ks[x][y][1]
    elif link == 'D+':
        t = Ks[x][y][2]
    elif link == 'D-':
        t = Ks[x+1][y][3]
    else:
        raise ValueError(link)
    if link == 'D-':
        s0 = get_single_s(ps[x+1][y], spin)
    else:
        s0 = get_single_s(ps[x][y], spin)
    return jnp.where(s0==1, t.conj(), t)
#------------------------------------------------------------------------------
def JW_sgn(x, y, ps, link, spin=None):
    r'''
    Jordan-Wigner sign of a hop. The string runs row by row in the order
    0u0d, 1u1d, ..., over sites x = 0..Lx-1 at each y, and counts the particles strictly between
    the two sites; spinful hops also count the other spin at the earlier site.
    Input:
        x, y    : start of the hop, or the lower-left corner of the plaquette for 'D-'
        ps      : samples by column and row
        link    : 'H', 'V', 'D+', or 'D-' (see get_t)
        spin    : None for spinless, 0/1 for the hopping spin
    Return:
        sgn     : (Nb,) +/-1
    '''
    if link == 'H':
        x0, y0 = x, y
        x1, y1 = x+1, y
    elif link == 'V':
        x0, y0 = x, y+1
        x1, y1 = x, y
    elif link == 'D+':
        x0, y0 = x+1, y+1
        x1, y1 = x, y
    elif link == 'D-':
        x0, y0 = x, y+1
        x1, y1 = x+1, y
    else:
        raise ValueError(link)

    ps  = jnp.array(ps)

    def sum_range_x(ps, x_start, x_stop, y0):
        # sum ps[x_start:x_stop, y0, :] over x with dynamic bounds
        # ps: (Lx, Ly, Nb)
        r'''
        Sum ps[x_start:x_stop, y0] over x with traced bounds.
        Input:
            ps      : (Lx, Ly, Nb) samples
            x_start, x_stop : bounds on x
            y0      : row index
        Return:
            n       : (Nb,) sum
        '''
        Lx = ps.shape[0]
        xs = jnp.arange(Lx)[:, None]              # (Lx, 1)
        mask = (xs >= x_start) & (xs < x_stop)    # (Lx, 1) bool
        # ps[:, y0, :] is (Lx, Nb); mask broadcasts to (Lx, Nb)
        return jnp.sum(ps[:, y0, :] * mask, axis=0)  # (Nb,)

    if y0 == y1: # horizontal
        s   = sum_range_x(ps, x0+1, x1, y0)
    else:
        assert y0 == y1 + 1
        s   = sum_range_x(ps, x0 + 1, len(ps), y0) + sum_range_x(ps, 0, x1, y1)

    if spin is None:
        s   = s
    elif spin == 0:
        sd  = get_single_s(ps[x0][y0], 1)
        s   += sd
    elif spin == 1:
        su  = get_single_s(ps[x1][y1], 0)
        s   += su
    else:
        raise ValueError
    return (-1)**s
#------------------------------------------------------------------------------
def mark_site(link, spin=None):
    r'''
    Hop mask of a link: 'H' and 'V' act on the two sites of the 2-site actions ([s0, s2] and
    [s0, s1]), 'D+' and 'D-' on the plaquette [LL, UL, LR, UR] of foursite_action.
    Input:
        link    : 'H', 'V', 'D+', or 'D-'
        spin    : None  : spinless
                  0     : up spin
                  1     : down spin
                  2     : both up and down spin
    Return:
        s       : 0/1 mask with 1 on the two sites of the link; for spin 0/1/2 the up flags are
                  followed by the down flags
    '''
    if link in ('H', 'V'):
        s = [1, 1]
    elif link == 'D+': #LL, UR
        s = [1, 0, 0, 1]
    elif link == 'D-': #UL, LR
        s = [0, 1, 1, 0]
    else:
        raise ValueError(link)

    if spin is None:
        pass
    elif spin == 0:
        s = s + [0] * len(s)
    elif spin == 1:
        s = [0] * len(s) + s
    elif spin == 2:     # pair hop: an up and a down particle hop across the same link together
        s = s + s
    else:
        raise ValueError(spin)
    return jnp.array(s)
#------------------------------------------------------------------------------
def get(L, y):
    r'''
    Row y of a column environment.
    Input:
        L       : Ly-list of environments, or None at the lattice edge
        y       : row index
    Return:
        L[y], or None if L is None
    '''
    return None if L is None else L[y]
#------------------------------------------------------------------------------
@jax.jit
def coupling_mu(mu, ps):
    r'''
    Diagonal chemical-potential energy  H = sum_i mu_i n_i.

    Input:
        mu      : (Lx,Ly) per-site chemical potential
        ps      : Lx x Ly list of (Nb,) occupation samples
    Return:
        H       : (Nb,) diagonal energy
    '''
    print('Compile coupling_mu()')
    mu  = jnp.asarray(mu)
    ps  = jnp.asarray(ps)
    return jnp.tensordot(mu, ps, [[0,1],[0,1]]) #(Nb,)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['convention'])
def coupling_hubbardU(U, ps, convention='I'):
    r'''
    Diagonal on-site Hubbard interaction.
        convention I  : H = U sum_i n_{i,up} n_{i,down}
        convention II : H = U sum_i (n_{i,up} - 0.5)(n_{i,down} - 0.5)

    Input:
        U           : interaction strength (scalar)
        ps          : Lx x Ly list of (Nb,) spinful samples (s in {0,1,2,3})
        convention  : 'I' or 'II' (particle-hole-symmetric shift)
    Return:
        H           : (Nb,) interaction energy
    '''
    print('Compile coupling_hubbardU(convention={})'.format(convention))

    shift = 0 if convention == 'I' else 0.5
    def func_nn(s):
        ss      = to_ss(s)
        return (ss[:, 0] - shift) * (ss[:, 1] - shift)
    nns = jax.tree.map(func_nn, ps)
    H   = sum(jax.tree_util.tree_leaves(nns))
    return U * H
#------------------------------------------------------------------------------
def _terms(links, spinful):
    r'''
    Hop terms of one row, spin-major: (link, spin) pairs and the stacked hop masks.
    Input:
        links   : tuple of links ('H', 'V', 'D+', 'D-') with the same mask length
        spinful : whether the samples are spinful
    Return:
        terms   : list of (link, spin), with spin None if spinless
        marks   : (n_term, n) or (n_term, 2n) stacked mark_site masks
    '''
    spins   = [0, 1] if spinful else [None]
    terms   = [(link, spin) for spin in spins for link in links]
    marks   = jnp.array([mark_site(link, spin) for link, spin in terms])
    return terms, marks
#------------------------------------------------------------------------------
def _hop(ss, mark):
    r'''
    Hop across the marked sites. Spinless (len(mark) == n): allowed where exactly one marked site
    is occupied, and both marked sites are flipped. Spinful (len(mark) == 2n, up flags then down
    flags): each spin is flipped on its marked sites, and the hop is allowed where the number of
    up and of down particles is unchanged.
    Input:
        ss      : list of n (Nb,) samples at the sites
        mark    : (n,) or (2n,) 0/1 hop mask from mark_site
    Return:
        fac     : (Nb,) 1 where the hop is allowed, 0 otherwise
        ss      : hopped samples
    '''
    n   = len(ss)
    m   = jnp.asarray(mark)
    assert m.shape[0] in (n, 2*n), (m.shape, n)
    if m.shape[0] == n: #spinless
        s   = jnp.stack(ss)
        fac = jnp.equal(jnp.tensordot(m, s, [[0],[0]]), 1).astype(jnp.int32)
        s   = (s + m[:,None]) % 2
        return fac, list(s)
    else: #spinful
        s   = jnp.stack([to_ss(t) for t in ss])                # (n, Nb, 2)
        Nu  = jnp.sum(s[:,:,0], axis=0)
        Nd  = jnp.sum(s[:,:,1], axis=0)
        s   = s.at[:,:,0].set((s[:,:,0] + m[:n,None]) % 2)
        s   = s.at[:,:,1].set((s[:,:,1] + m[n:,None]) % 2)
        fac = (jnp.equal(Nu, jnp.sum(s[:,:,0], axis=0))
               * jnp.equal(Nd, jnp.sum(s[:,:,1], axis=0))).astype(jnp.int32)
        return fac, [jax.vmap(to_s)(t) for t in s]
#------------------------------------------------------------------------------
def _strip_amp(B, T):
    r'''
    Contract a bottom strip with a top strip.
    Input:
        B       : (q, data) bottom strip
        T       : (q, data) top strip, or None
    Return:
        N_loc   : (Nb,) amplitude
    '''
    return B[1] if T is None else jnp.sum(B[1] * T[1], axis=tuple(range(1,B[1].ndim)))
#------------------------------------------------------------------------------
def twosite_action_v(mps, ps, mark, data, fermion=False):
    r'''
    Amplitude after the vertical hop (x,y) <-> (x,y+1) in a single column.
        x,y+1
        |
        x,y
    Input:
        mps     : one column of fPEPS tensors (q, T)
        ps      : one column of samples
        mark    : (2,) or (4,) hop mask from mark_site('V', spin)
        data    : {'y', 'L', 'R', 'B', 'T'}: row index, column environments (None at the
                  lattice edge), unit bottom env below row y, and unit top env above row y+1
                  (None outside the strip)
        fermion : swap-gate flag
    Return:
        N_loc   : (Nb,) unit-scale amplitude, zero where the hop is not allowed
        s0, s1  : hopped samples at rows y and y+1
    '''
    y   = data['y']
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']
    Nb  = ps[y].shape[0]
    fac, (s0, s1) = _hop([ps[y], ps[y+1]], mark)
    LL  = tensor.slice_p(mps[y], s0)
    UL  = tensor.slice_p(mps[y+1], s1)
    B   = tensor.BT3(B, get(L,y), LL, get(R,y), fermion=fermion)
    B   = tensor.BT3(B, get(L,y+1), UL, get(R,y+1), fermion=fermion)
    return _strip_amp(B, T) * fac, s0, s1
#------------------------------------------------------------------------------
def twosite_action_h(peps, ps, mark, data, fermion=False):
    r'''
    Amplitude after the horizontal hop (x,y) <-> (x+1,y) in a two-column strip.
        s0--s2
    Input:
        peps    : the two fPEPS columns (x, x+1)
        ps      : the two sample columns
        mark    : (2,) or (4,) hop mask from mark_site('H', spin)
        data    : {'y', 'L', 'R', 'B', 'T'}: row index, column environments (None at the
                  lattice edge), unit bottom env below row y, and unit top env above row y
                  (None outside the strip)
        fermion : swap-gate flag
    Return:
        N_loc   : (Nb,) unit-scale amplitude, zero where the hop is not allowed
        s0, s2  : hopped samples at (x, y) and (x+1, y)
    '''
    y   = data['y']
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']
    Nb  = ps[0][y].shape[0]
    fac, (s0, s2) = _hop([ps[0][y], ps[1][y]], mark)
    LL  = tensor.slice_p(peps[0][y], s0)
    LR  = tensor.slice_p(peps[1][y], s2)
    B   = tensor.BT4(B, get(L,y), LL, LR, get(R,y), fermion=fermion)
    return _strip_amp(B, T) * fac, s0, s2
#------------------------------------------------------------------------------
def foursite_action(peps, ps, mark, data, fermion=False):
    r'''
    Amplitude after one hop on the 2x2 plaquette at rows (y, y+1) of a two-column strip.
    Input:
        peps    : the two fPEPS columns (x, x+1)
        ps      : the two sample columns
        mark    : (4,) or (8,) hop mask over [LL, UL, LR, UR] from mark_site('D+'/'D-', spin)
        data    : {'y', 'L', 'R', 'B', 'T'}: row index, column environments (None at the
                  lattice edge), unit bottom env below row y, and unit top env above row y+1
                  (None outside the strip)
        fermion : swap-gate flag
    Return:
        N_loc   : (Nb,) unit-scale amplitude, zero where the hop is not allowed
        s0, s1, s2, s3 : hopped samples at LL, UL, LR, UR
    '''
    y   = data['y']
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']
    Nb  = ps[0][y].shape[0]
    fac, (s0, s1, s2, s3) = _hop([ps[0][y], ps[0][y+1], ps[1][y], ps[1][y+1]], mark)
    LL  = tensor.slice_p(peps[0][y], s0)
    UL  = tensor.slice_p(peps[0][y+1], s1)
    LR  = tensor.slice_p(peps[1][y], s2)
    UR  = tensor.slice_p(peps[1][y+1], s3)
    B   = tensor.BT4(B, get(L,y), LL, LR, get(R,y), fermion=fermion)
    B   = tensor.BT4(B, get(L,y+1), UL, UR, get(R,y+1), fermion=fermion)
    return _strip_amp(B, T) * fac, s0, s1, s2, s3
#------------------------------------------------------------------------------
def _scan_hops(action, marks, ts, sgns):
    r'''
    Sum t * sgn * amplitude over the hop terms of one row with a single jax.lax.scan.
    Input:
        action  : mark -> (Nb,) unit-scale amplitude of the hop given by mark
        marks   : (n_term, ...) stacked hop masks
        ts      : (n_term, Nb) hopping amplitudes
        sgns    : (n_term, Nb) Jordan-Wigner signs, or None
    Return:
        hop_sum : (Nb,) sum over the terms
    '''
    def body_fn(_, mark):
        r'''
        Amplitude of one hop term.
        Input:
            _       : unused carry
            mark    : hop mask
        Return:
            None, N_loc : unchanged carry and (Nb,) amplitude
        '''
        return None, action(mark)
    _, hops = jax.lax.scan(body_fn, None, marks)
    if sgns is not None:
        hops = hops * sgns
    return jnp.sum(hops * ts, axis=0)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion', 'JW', 'sl_o'])
def coupling_hopping_v(Ks, peps, ps, env, fermion, JW, sl_o=False):
    r'''
    Vertical nearest-neighbor hopping energy from single-column strips; horizontal bonds are
    obtained by calling it on the rotated lattice. The spin terms of each bond use one
    jax.lax.scan; front/end columns are unrolled and the bulk between get_x1(Ls) and get_x2(Rs)
    uses jax.lax.scan.
    Input:
        Ks      : (Lx, Ly, nlink) or (2, Lx, Ly, nlink) hopping amplitudes; slot 1 is V
        peps    : columns of fPEPS tensors (q, T)
        ps      : samples by column and row
        env     : {'LE', 'RE'} column environments
        fermion : swap-gate flag
        JW      : whether to apply Jordan-Wigner signs
        sl_o    : static flag to also return the holes, reusing the vertical environments
    Return:
        H       : (Nb,) vertical hopping energy
        zeros   : (Nb,) placeholder for the current
        o       : if sl_o, holes o[x][y] of shape (Nb, -1)
    '''
    print('Compile coupling_hopping_v(dtype={}, sl_o={})'.format(Ks.dtype, sl_o))
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    LE  = env.get('LE')
    RE  = env.get('RE')
    ps  = jnp.array(ps)
    terms, marks = _terms(('V',), peps[0][0][1].shape[0] == 4)

    def step(x, mps, L, R):
        r'''
        Vertical hopping energy and optional holes for one column.

        Input:
                x       : column index
                mps     : fPEPS tensors in column x
                L, R    : surrounding column environments, None at the lattice edge
        Return:
                H_sum   : (Nb,) vertical hopping energy
                o_col   : if sl_o, holes for each row
        '''
        W       = cmps.slice_p_col(mps, ps[x])
        TE, nrm_Ts  = tensor.SM_env(L, W, R, side='T', fermion=fermion)
        nrm_full    = nrm_Ts[0]
        N_loc   = TE[0][1]
        ones    = jnp.ones([Nb], tensor._hi_real(N_loc.dtype))
        B       = None
        nrm_B   = ones
        if sl_o:
            o_col = []
        H_sum   = 0
        for y in range(Ly):
            if sl_o:
                T_h     = TE[y+1] if y+1 <= Ly-1 else None
                nrm_h   = nrm_Ts[y+1] if y+1 <= Ly-1 else ones
                G       = tensor.hole_row(get(L,y), get(R,y), B, T_h, W[y], N_loc,
                                          nrm_B, nrm_h, nrm_full, fermion, y)
                o_col.append(G[1].reshape([Nb, -1]))
            if y < Ly-1:
                T       = TE[y+2] if y+2 <= Ly-1 else None
                nrm_T   = nrm_Ts[y+2] if y+2 <= Ly-1 else ones
                data    = {'y': y, 'L': L, 'R': R, 'B': B, 'T': T}
                corr    = nrm_B * nrm_T / nrm_full
                ts      = jnp.array([get_t(x, y, ps, Ks, link, spin) for link, spin in terms])
                sgns    = jnp.array([JW_sgn(x, y, ps, link, spin) for link, spin in terms]) \
                            if JW else None
                action  = lambda mark: twosite_action_v(mps, ps[x], mark, data,
                                                        fermion=fermion)[0]
                H_sum   = H_sum + _scan_hops(action, marks, ts, sgns) / N_loc * corr
                if sl_o or y < Ly-2:
                    B       = tensor.BT3(B, get(L,y), W[y], get(R,y), fermion=fermion)
                    B, s    = tensor._renorm_E(B)
                    nrm_B   = nrm_B * s
        if sl_o:
            return H_sum, o_col
        return H_sum

    def step_py(x):
        r'''
        Unrolled column x.
        Input:
            x       : column index
        Return:
            result  : result of step for column x
        '''
        print('-'*20, f'x: {x} (coupling_hopping_v)', '-'*20)
        return step(x, peps[x], Ls[x], Rs[x])
    def step_scan(_, x_):
        r'''
        Scanned bulk column x_ + x1.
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
        return None, step(x_ + x1, mps, L, R)

    xs  = list(range(Lx))
    Ls  = [None if x == 0 else LE[x-1] for x in xs]
    Rs  = [None if x == Lx-1 else RE[x+1] for x in xs]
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
@partial(jax.jit, static_argnames=['fermion', 'JW', 'links'])
def coupling_hopping_hd(Ks, peps, ps, env, fermion, JW, links=('H', 'D+', 'D-')):
    r'''
    Horizontal nearest-neighbor and diagonal next-nearest-neighbor hopping energy from
    two-column strips. The horizontal and the diagonal terms of each row use one jax.lax.scan
    each; front/end column pairs are unrolled and the bulk between get_x1(Ls) and get_x2(Rs)
    uses jax.lax.scan.
    Input:
        Ks      : (Lx, Ly, nlink) or (2, Lx, Ly, nlink) hopping amplitudes; slot 0 is H,
                  2 is D+, 3 is D-
        peps    : columns of fPEPS tensors (q, T)
        ps      : samples by column and row
        env     : {'LE', 'RE'} column environments
        fermion : swap-gate flag
        JW      : whether to apply Jordan-Wigner signs
        links   : static subset of ('H', 'D+', 'D-')
    Return:
        H       : (Nb,) hopping energy of the selected links
    '''
    print('Compile coupling_hopping_hd(links={})'.format(links))
    assert set(links) <= {'H', 'D+', 'D-'}, links
    do_h    = 'H' in links
    diag    = tuple(link for link in links if link in ('D+', 'D-'))
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    LE  = env.get('LE')
    RE  = env.get('RE')
    ps  = jnp.array(ps)
    spinful = peps[0][0][1].shape[0] == 4
    terms_h, marks_h = _terms(('H',), spinful)
    if diag:
        terms_d, marks_d = _terms(diag, spinful)

    def step(x, mps0, mps1, L, R):
        r'''
        Horizontal and diagonal hopping energy of the (x, x+1) column pair.

        Input:
                x       : left column index of the pair
                mps0    : fPEPS tensors in column x
                mps1    : fPEPS tensors in column x+1
                L, R    : surrounding environments, None at the lattice edge
        Return:
                H_sum   : (Nb,) horizontal and diagonal hopping energy
        '''
        peps_   = [mps0, mps1]
        ps_     = [ps[x], ps[x+1]]
        W0      = cmps.slice_p_col(mps0, ps[x])
        W1      = cmps.slice_p_col(mps1, ps[x+1])
        TE, nrm_Ts  = tensor.DM_env(L, W0, W1, R, side='T', fermion=fermion)
        nrm_full    = nrm_Ts[0]
        N_loc   = TE[0][1]
        ones    = jnp.ones([Nb], tensor._hi_real(N_loc.dtype))
        B       = None
        nrm_B   = ones
        H_sum   = 0
        for y in range(Ly):
            # ---- horizontal NN at row y (single-row action, T = env above row y) ----
            if do_h:
                T_h     = TE[y+1] if y+1 <= Ly-1 else None
                nrm_h   = nrm_Ts[y+1] if y+1 <= Ly-1 else ones
                data_h  = {'y': y, 'L': L, 'R': R, 'B': B, 'T': T_h}
                corr_h  = nrm_B * nrm_h / nrm_full
                ts      = jnp.array([get_t(x, y, ps, Ks, link, spin) for link, spin in terms_h])
                sgns    = jnp.array([JW_sgn(x, y, ps, link, spin) for link, spin in terms_h]) \
                            if JW else None
                action  = lambda mark: twosite_action_h(peps_, ps_, mark, data_h,
                                                        fermion=fermion)[0]
                H_sum   = H_sum + _scan_hops(action, marks_h, ts, sgns) / N_loc * corr_h
            # ---- diagonals D+/D- at plaquette (y,y+1), T = env above row y+1 ----
            if y < Ly-1:
                if diag:
                    T_d     = TE[y+2] if y+2 <= Ly-1 else None
                    nrm_d   = nrm_Ts[y+2] if y+2 <= Ly-1 else ones
                    data_d  = {'y': y, 'L': L, 'R': R, 'B': B, 'T': T_d}
                    corr_d  = nrm_B * nrm_d / nrm_full
                    ts      = jnp.array([get_t(x, y, ps, Ks, link, spin)
                                         for link, spin in terms_d])
                    sgns    = jnp.array([JW_sgn(x, y, ps, link, spin)
                                         for link, spin in terms_d]) if JW else None
                    action  = lambda mark: foursite_action(peps_, ps_, mark, data_d,
                                                           fermion=fermion)[0]
                    H_sum   = H_sum + _scan_hops(action, marks_d, ts, sgns) / N_loc * corr_d
                if do_h or y < Ly-2:
                    B       = tensor.BT4(B, get(L,y), W0[y], W1[y], get(R,y), fermion=fermion)
                    B, s    = tensor._renorm_E(B)
                    nrm_B   = nrm_B * s
        return H_sum

    def step_py(x):
        r'''
        Unrolled column pair x.
        Input:
            x       : left column index
        Return:
            result  : result of step for the pair
        '''
        print('-'*20, f'x: {x} (coupling_hopping_hd)', '-'*20)
        return step(x, peps[x], peps[x+1], Ls[x], Rs[x])
    def step_scan(_, x_):
        r'''
        Scanned bulk column pair x_ + x1.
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
        return None, step(x_ + x1, mps0, mps1, L, R)

    xs  = list(range(Lx-1))
    Ls  = [None if x == 0 else LE[x-1] for x in xs]
    Rs  = [None if x == Lx-2 else RE[x+2] for x in xs]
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
def _metropolis(keys, N_loc, nrm_new, P_old, nrm_old, stats):
    r'''
    Accept/reject step shared by the vertical and horizontal proposals. The acceptance ratio is
    (P_new / P_old) * (nrm_new / nrm_old)**2 with P_new = |N_loc|^2.
    Input:
        keys    : (Nb,) PRNG keys
        N_loc   : (Nb,) unit-scale amplitude of the proposal
        nrm_new : (Nb,) scale of the proposed amplitude
        P_old   : (Nb,) |unit amplitude|^2 of the current samples
        nrm_old : (Nb,) scale of the current amplitude
        stats   : (2,) [N_attempt, N_accpt]
    Return:
        keys, accpt, P_old, nrm_old, stats : updated keys, (Nb,) acceptance, state, and counts
    '''
    P_new   = jnp.abs(N_loc) ** 2
    ratio   = (P_new / P_old) * (nrm_new / nrm_old) ** 2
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
    N_acpt  = jnp.sum(accpt.astype(stats.dtype))
    stats   = stats + jnp.array([accpt.shape[0], N_acpt], dtype=stats.dtype)
    P_old   = jnp.where(accpt, P_new, P_old)
    nrm_old = jnp.where(accpt, nrm_new, nrm_old)
    return keys, accpt, P_old, nrm_old, stats
#------------------------------------------------------------------------------
def attempt_hop_h(keys, peps, ps, mark, data, P_old, nrm_old, stats, fermion=False):
    r'''
    Metropolis proposal on the horizontal bond at row y of a two-column strip.
      s0--s2
    The acceptance ratio follows _metropolis with nrm_new = nrm_B * nrm_T.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : the two fPEPS columns (x, x+1)
        ps      : the two sample columns, updated in place
        mark    : hop mask from mark_site('H', spin)
        data    : twosite_action_h data plus 'nrm_B' and 'nrm_T' scales of B and T
        P_old   : (Nb,) |unit amplitude|^2 of the current samples
        nrm_old : (Nb,) scale of the current amplitude
        stats   : (2,) [N_attempt, N_accpt]
        fermion : swap-gate flag
    Return:
        keys, P_old, nrm_old, ps, stats : updated after the accept/reject step
    '''
    y       = data['y']
    N_loc, s0, s2 = twosite_action_h(peps, ps, mark, data, fermion=fermion)
    keys, accpt, P_old, nrm_old, stats = _metropolis(keys, N_loc, data['nrm_B'] * data['nrm_T'],
                                                     P_old, nrm_old, stats)
    #----------------Update new ps-------------------
    ps[0][y] = jnp.where(accpt, s0, ps[0][y])
    ps[1][y] = jnp.where(accpt, s2, ps[1][y])
    return keys, P_old, nrm_old, ps, stats
#------------------------------------------------------------------------------
def _sweep_V(keys, mps, ps_col, L, R, stats, fermion=False):
    r'''
    Metropolis proposals on every vertical bond of one column, bottom to top; the spin terms of
    each bond use one jax.lax.scan carrying the Metropolis state.
    Input:
        keys    : (Nb,) PRNG keys
        mps     : one column of fPEPS tensors (q, T)
        ps_col  : one column of samples
        L, R    : left and right column environments, None at the lattice edge
        stats   : (2,) [N_attempt, N_accpt]
        fermion : swap-gate flag
    Return:
        keys, ps_col, stats : updated keys, samples, and counts
    '''
    Ly      = len(ps_col)
    Nb      = len(ps_col[0])
    _, marks    = _terms(('V',), mps[0][1].shape[0] == 4)
    W           = cmps.slice_p_col(mps, ps_col)
    TE, nrm_Ts  = tensor.SM_env(L, W, R, side='T', fermion=fermion)
    assert TE[0][1].shape == (Nb,), TE[0][1].shape
    P_old   = jnp.abs(TE[0][1]) ** 2
    nrm_old = nrm_Ts[0]
    ones    = jnp.ones([Nb], tensor._hi_real(TE[0][1].dtype))
    B       = None
    nrm_B   = ones
    for y in range(Ly-1):
        T       = TE[y+2] if y+2 <= Ly-1 else None
        nrm_T   = nrm_Ts[y+2] if y+2 <= Ly-1 else ones
        data    = {'y': y, 'L': L, 'R': R, 'B': B, 'T': T, 'nrm_B': nrm_B, 'nrm_T': nrm_T}
        def body_fn(carry, mark):
            r'''
            One vertical proposal.
            Input:
                carry   : (keys, P_old, nrm_old, ps_col, stats)
                mark    : hop mask
            Return:
                carry, None : updated Metropolis state
            '''
            keys, P_old, nrm_old, ps_col, stats = carry
            return attempt_hop_v(keys, mps, ps_col, mark, data, P_old, nrm_old, stats,
                                 fermion=fermion), None
        (keys, P_old, nrm_old, ps_col, stats), _ = jax.lax.scan(
                body_fn, (keys, P_old, nrm_old, ps_col, stats), marks)
        # --------- advance + renorm the running bottom env (accepted ps) --------
        LL      = tensor.slice_p(mps[y], ps_col[y])
        B       = tensor.BT3(B, get(L,y), LL, get(R,y), fermion=fermion)
        B, s    = tensor._renorm_E(B)
        nrm_B   = nrm_B * s
    return keys, ps_col, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter', 'fermion'])
def attempt_onecol(keys, mps, ps, L, R, Dl, biter, fermion):
    r'''
    Single-column Metropolis update: vertical-bond proposals (_sweep_V), then compression of the
    updated column into the next left environment.
    Input:
        keys    : (Nb,) PRNG keys
        mps     : one column of fPEPS tensors (q, T)
        ps      : one column of samples
        L, R    : left and right column environments, None at the lattice edge
        Dl      : bond dimension of the compressed left environment
        biter   : SL_compress iterations
        fermion : swap-gate flag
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
    keys, ps, stats = _sweep_V(keys, mps, ps, L, R, stats, fermion=fermion)
    keys, L, L_nrm, eps = SL_compress(keys, cmps.slice_p_col(mps, ps), L, Dl, 'L', biter,
                                      fermion)
    return  keys, ps, L, L_nrm, eps, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter', 'fermion', 'V1'])
def attempt_twocol(keys, peps, ps, L, R1, R2, Dl, biter, fermion, V1):
    r'''
    Metropolis update of the column pair (x, x+1):
      (1) vertical bonds of column x (_sweep_V with R1),
      (2) horizontal bonds between x and x+1 (attempt_hop_h on the two-column strip with R2;
          the spin terms of each bond use one jax.lax.scan carrying the Metropolis state),
      (3) compression of column x into the next left environment,
      (4) if V1, vertical bonds of column x+1 with the new left env and no right env.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : the two fPEPS columns (x, x+1)
        ps      : the two sample columns
        L       : left environment of column x, None at the lattice edge
        R1      : single-column right environment of column x, RE[x+1]
        R2      : two-column right environment of the pair, RE[x+2] or None at the last pair
        Dl      : bond dimension of the compressed left environment
        biter   : SL_compress iterations
        fermion : swap-gate flag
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
    _, marks = _terms(('H',), peps[0][0][1].shape[0] == 4)
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    # ---------- (1) V0: vertical NN in column x via the onecol structure ----------
    keys, ps0, stats = _sweep_V(keys, peps[0], ps[0], L, R1, stats, fermion=fermion)
    ps[0]   = ps0
    # ---------- (2) H: horizontal NN between columns x, x+1 via twosite_action_h ----------
    W0      = cmps.slice_p_col(peps[0], ps[0])
    W1      = cmps.slice_p_col(peps[1], ps[1])
    TE, nrm_Ts = tensor.DM_env(L, W0, W1, R2, side='T', fermion=fermion)
    assert TE[0][1].shape == (Nb,), TE[0][1].shape
    P_old   = jnp.abs(TE[0][1]) ** 2
    nrm_old = nrm_Ts[0]
    ones    = jnp.ones([Nb], tensor._hi_real(TE[0][1].dtype))
    B       = None
    nrm_B   = ones
    for y in range(Ly):
        T       = TE[y+1] if y+1 <= Ly-1 else None
        nrm_T   = nrm_Ts[y+1] if y+1 <= Ly-1 else ones
        data    = {'y': y, 'L': L, 'R': R2, 'B': B, 'T': T, 'nrm_B': nrm_B, 'nrm_T': nrm_T}
        def body_fn(carry, mark):
            r'''
            One horizontal proposal.
            Input:
                carry   : (keys, P_old, nrm_old, ps, stats)
                mark    : hop mask
            Return:
                carry, None : updated Metropolis state
            '''
            keys, P_old, nrm_old, ps, stats = carry
            return attempt_hop_h(keys, peps, ps, mark, data, P_old, nrm_old, stats,
                                 fermion=fermion), None
        (keys, P_old, nrm_old, ps, stats), _ = jax.lax.scan(
                body_fn, (keys, P_old, nrm_old, ps, stats), marks)
        if y < Ly-1:
            LL      = tensor.slice_p(peps[0][y], ps[0][y])
            LR      = tensor.slice_p(peps[1][y], ps[1][y])
            B       = tensor.BT4(B, get(L,y), LL, LR, get(R2,y), fermion=fermion)
            B, s    = tensor._renorm_E(B)
            nrm_B   = nrm_B * s
    # ---------- (3) SL_compress column x -> LE[x] ----------
    keys, L, L_nrm, eps = SL_compress(keys, cmps.slice_p_col(peps[0], ps[0]), L, Dl, 'L', biter,
                                      fermion)
    # ---------- (4) V1: vertical NN in column x+1 via onecol (last pair only) ----------
    if V1:
        keys, ps1, stats = _sweep_V(keys, peps[1], ps[1], L, None, stats, fermion=fermion)
        ps[1] = ps1
    return  keys, ps, L, L_nrm, eps, stats
#------------------------------------------------------------------------------
def attempt_hop_v(keys, mps, ps, mark, data, P_old, nrm_old, stats, fermion=False):
    r'''
    Metropolis proposal on the vertical bond (y, y+1) of one column.
      s1
       |
      s0 (x,y)
    The acceptance ratio follows _metropolis with nrm_new = nrm_B * nrm_T.
    Input:
        keys    : (Nb,) PRNG keys
        mps     : one column of fPEPS tensors (q, T)
        ps      : one column of samples, updated in place
        mark    : hop mask from mark_site('V', spin)
        data    : twosite_action_v data plus 'nrm_B' and 'nrm_T' scales of B and T
        P_old   : (Nb,) |unit amplitude|^2 of the current samples
        nrm_old : (Nb,) scale of the current amplitude
        stats   : (2,) [N_attempt, N_accpt]
        fermion : swap-gate flag
    Return:
        keys, P_old, nrm_old, ps, stats : updated after the accept/reject step
    '''
    print('Compile attempt_hop_v()')
    y       = data['y']
    N_loc, s0, s1 = twosite_action_v(mps, ps, mark, data, fermion=fermion)
    keys, accpt, P_old, nrm_old, stats = _metropolis(keys, N_loc, data['nrm_B'] * data['nrm_T'],
                                                     P_old, nrm_old, stats)
    #----------------Update new ps-------------------
    ps[y]   = jnp.where(accpt, s0, ps[y])
    ps[y+1] = jnp.where(accpt, s1, ps[y+1])
    return keys, P_old, nrm_old, ps, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dl', 'biter', 'fermion'])
def MC_sweep_onecol(keys, peps, ps, Dl, RE, biter, fermion=False):
    r'''
    Left-to-right Metropolis sweep with single-column updates (attempt_onecol). Front/end columns
    are unrolled; the bulk from misc.get_x1(D, Dl) to get_x2(Rs) uses jax.lax.scan.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of fPEPS tensors (q, T)
        ps      : samples by column and row
        Dl      : bond dimension of the compressed left environments
        RE      : right environments
        biter   : SL_compress iterations
        fermion : swap-gate flag
    Return:
        keys    : (Nb,) PRNG keys
        env     : {'LE', 'epsL_MC', 'p_accpt'}
        ps      : new samples by column
    '''
    print('Compile MC_sweep_onecol()')
    def step_py(carry, x):
        r'''
        Unrolled sweep step at column x.
        Input:
            carry   : sweep state
            x       : column index
        Return:
            carry, Y : new sweep state and per-column outputs
        '''
        print('-'*20, f'x: {x} (MC step_py)', '-'*20)
        keys, L, stats = carry
        keys, ps_col, L, nrm, eps, stats_ = \
                attempt_onecol(keys, peps[x], ps[x], L, Rs[x], Dl, biter, fermion)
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
                attempt_onecol(keys, mps, ps_col, L, R, Dl, biter, fermion)
        stats   += stats_
        return (keys, L, stats), (ps_col, L, nrm, eps)

    ps_new, LE, LE_nrm, epsL = [], [], [], []
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    Lx      = len(ps)
    xs      = list(range(Lx))
    Rs      = [None if x == Lx-1 else RE[x+1] for x in xs]
    D       = peps[0][0][1].shape[2]
    x1      = min(max(misc.get_x1(D, Dl) if D > 1 else 0, 1), Lx)
    x2      = max(get_x2(Rs), x1)
    carry   = keys, None, stats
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
@partial(jax.jit, static_argnames=['Dl', 'biter', 'fermion'])
def MC_sweep_twocol(keys, peps, ps, Dl, RE, biter, fermion=False):
    r'''
    Left-to-right Metropolis sweep with column-pair updates (attempt_twocol). Front/end pairs are
    unrolled and the bulk uses jax.lax.scan; the last pair stays unrolled for its V1 sweep.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of fPEPS tensors (q, T)
        ps      : samples by column and row
        Dl      : bond dimension of the compressed left environments
        RE      : right environments
        biter   : SL_compress iterations
        fermion : swap-gate flag
    Return:
        keys    : (Nb,) PRNG keys
        env     : {'LE', 'epsL_MC', 'p_accpt'}; LE[Lx-1] is None
        ps      : new samples by column
    '''
    print('Compile MC_sweep_twocol()')
    def step(carry, x, mps0, mps1, ps1, R1, R2, V1):
        r'''
        Metropolis moves of the (x, x+1) column pair.

        Input:
            carry   : (keys, L, ps0, stats); ps0 is column x after the previous pair's H moves
            x       : left column index of the pair
            mps0    : fPEPS tensors in column x
            mps1    : fPEPS tensors in column x+1
            ps1     : samples of column x+1 before this pair
            R1      : single-column right env of column x
            R2      : two-column right env of the pair, None at the last pair
            V1      : static flag for the last pair, which also sweeps column x+1 vertically
        Return:
            carry   : (keys, L, ps1, stats) with ps1 after this pair's moves
            Y       : (ps0, L, L_nrm, eps) with ps0 final for column x
        '''
        keys, L, ps0, stats = carry
        keys, ps_pair, L, L_nrm, eps, stats_ = attempt_twocol(
                keys, [mps0, mps1], [list(ps0), list(ps1)], L, R1, R2, Dl, biter, fermion, V1)
        stats   += stats_
        return (keys, L, ps_pair[1], stats), (ps_pair[0], L, L_nrm, eps)
    def step_py(carry, x):
        r'''
        Unrolled sweep step at column pair x.
        Input:
            carry   : sweep state
            x       : left column index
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

    Lx      = len(ps)
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    xs      = list(range(Lx-1))
    R1s     = [RE[x+1] for x in xs]
    R2s     = [None if x == Lx-2 else RE[x+2] for x in xs]
    D       = peps[0][0][1].shape[2]
    x1      = min(max(misc.get_x1(D, Dl) if D > 1 else 0, 1), Lx-2)
    x2      = max(min(get_x2(R1s), get_x2(R2s), Lx-2), x1)
    ps_new, LE, LE_nrm, epsL = [], [], [], []
    carry   = keys, None, ps[0], stats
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
@partial(jax.jit, static_argnames=['Dp', 'side', 'biter', 'fermion'])
def SL_compress(keys, W, E, Dp, side='L', biter=10, fermion=False):
    r'''
    One boundary-MPS compression step: absorb column W into the running env E and truncate to
    bond Dp, returning a NORMALIZED env.
    (the env is cast back to the caller's input dtype); complex64/complex128 only.

    Input:
        keys    : (Nb,) PRNG keys (threaded through the randomized compression)
        W       : list of (sw, w); sw = (Nb,) parity of w, w = batched thin sparse array
                  silenced at z=0, bunch shape (Nb,l,r,d,u)
        E       : the running env from the previous column (None on the first column)
        Dp      : boundary-MPS bond dimension to truncate to
        side    : 'L' or 'R' (which side the env is grown from)
        biter   : # randomized-compression sweeps
        fermion : swap-gate flag
    Return:
        keys    : advanced PRNG keys
        E       : compressed env (None on the last column)
        nrm     : (Nb,) conditional norm stripped this step (fp64-scaled)
        eps     : mean compression error over the batch
    '''
    sparse.print_chi_mps('E (SL)   :', E)
    sparse.print_chi_mps('W (SL)   :', W)

    if E is None:  #first env
        Nb  = W[0][1].shape[0]
        return keys, W, jnp.ones((Nb,), dtype=W[0][1].dtype), 0
    elif W[1][1].ndim == 1+2*3:  #last env
        dtype = E[0][1].dtype
        if side == 'L':
            BE, nrm_B = tensor.ZM_env(E, W, side='B', fermion=fermion)
        elif side == 'R':
            BE, nrm_B = tensor.ZM_env(W, E, side='B', fermion=fermion)
        nrm = (BE[-1][1] * nrm_B[-1].astype(tensor._hi_dtype(BE[-1][1].dtype))).astype(dtype)
        Nb  = nrm.shape[0]
        return keys, None, nrm, 0
    else:          #compression in the bulk
        _compress   = partial(sl_compress, Dp=Dp, side=side, biter=biter, fermion=fermion)
        keys, E, nrm, eps = jax.vmap(_compress)(keys, W, E)
        return keys, E, nrm, jnp.average(eps)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dp', 'biter', 'side', 'fermion', 'x_', 'y_'])
def SL_env(keys, peps, ps, Dp, biter=6, side='L', fermion=False, x_=None, y_=None):
    r'''
    Single-layer boundary environments by successive SL_compress.
    LE[x] contracts columns 0..x and RE[x] columns x..Lx-1; each is normalized, with its
    conditional norm in nrms. 'T'/'B' rotate the lattice and return 'L'/'R' of the rotated one.
    Front/end columns are unrolled; the bulk from misc.get_x1(D, Dp) to Lx-x1+1 uses
    jax.lax.scan.
    Input:
        keys    : (Nb,) PRNG keys
        peps    : columns of fPEPS tensors (q, T)
        ps      : samples by column and row
        Dp      : bond dimension of the compressed environments
        biter   : SL_compress iterations
        side    : 'L', 'R', 'T', or 'B'
        fermion : swap-gate flag
        x_, y_  : site carrying the odd total parity, used by the fermionic rotation for 'T'/'B'
    Return:
        keys    : (Nb,) PRNG keys
        env     : environments by column; the last one in the sweep direction is None
        nrms    : conditional norms by column
        epss    : SL_compress convergence errors by column
        info    : {'phase', 'amp'}: amplitude phase and amplitude
    '''
    assert side in ['L', 'R', 'T', 'B']
    print('Compile SL_env(side=\'{}\')'.format(side))

    if side == 'T' or side == 'B':
        peps = misc_j.rotate_array(peps, r=1, fermion=fermion, x_=x_, y_=y_)  #discarded after use
        ps   = misc_j.rotate_array(ps, r=1)
        side = 'L' if side == 'T' else 'R'
        return SL_env(keys, peps, ps, Dp, biter=biter, side=side, fermion=fermion)

    def step_py(carry, x):
        r'''
        Unrolled compression of column x.
        Input:
            carry   : (keys, E) PRNG keys and running environment
            x       : column index
        Return:
            carry, Y : new carry and (E, nrm, eps)
        '''
        print('-'*20, f'x: {x} (SL env {side})', '-'*20)
        keys, E = carry
        W       = cmps.slice_p_col(peps[x], ps[x])
        keys, E, nrm, eps = SL_compress(keys, W, E, Dp, side, biter, fermion)
        return (keys, E), (E, nrm, eps)
    def step_scan(carry, x):
        r'''
        Scanned compression of bulk column x.
        Input:
            carry   : (keys, E) PRNG keys and running environment
            x       : index into the stacked bulk
        Return:
            carry, Y : new carry and (E, nrm, eps)
        '''
        print('-'*20, f'x: {x} (SL env {side})', '-'*20)
        keys, E = carry
        mps     = misc_j.take_x(peps_bulk, x)
        ps_col  = misc_j.take_x(ps_bulk, x)
        W       = cmps.slice_p_col(mps, ps_col)
        keys, E, nrm, eps = SL_compress(keys, W, E, Dp, side, biter, fermion)
        return (keys, E), (E, nrm, eps)

    env, nrms, epss = [], [], []
    Lx      = len(peps)
    xs      = list(range(Lx)) if side == 'L' else list(range(Lx-1,-1,-1))
    D       = peps[0][0][1].shape[2]
    x1      = min(max(misc.get_x1(D, Dp) if D > 1 else 0, 1), Lx)
    x2      = max(x1, Lx-(x1-1))
    Lx_bulk = x2 - x1
    carry   = keys, None

    for x in xs[:x1]:
        carry, (E, nrm, eps) = step_py(carry, x)
        env.append(E)
        nrms.append(nrm)
        epss.append(eps)

    if x2 > x1:
        xs_bulk     = jnp.arange(Lx_bulk)  # x = 0..nsteps-1 indexes the stacked bulk
        peps_bulk   = misc_j.stack_x([peps[x] for x in xs[x1:x2]])  #xs in reverse order if 'R'
        ps_bulk     = misc_j.stack_x([ps[x]   for x in xs[x1:x2]])
        carry, Y    = jax.lax.scan(step_scan, carry, xs_bulk)
        env         += [misc_j.take_x(Y[0], x) for x in range(Lx_bulk)]
        nrms        += list(Y[1])
        epss        += list(Y[2])

    for x in xs[x2:]:
        carry, (E, nrm, eps) = step_py(carry, x)
        env.append(E)
        nrms.append(nrm)
        epss.append(eps)
    keys, _     = carry

    assert env[-1] is None
    if side == 'R':
        env.reverse()
        nrms.reverse()
        epss.reverse()
    amp     = jnp.prod(jnp.array(nrms), axis=0)
    phase   = amp/jnp.abs(amp)

    print('SL_env x1:', x1)
    misc_j.show_mem('SL env {}'.format(side), env)
    return keys, env, nrms, epss, {'phase': phase, 'amp': amp}
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def SL_O(peps, ps, env, fermion=False):
    r'''
    Full (fat) O-vector: the log-hole d logψ/d T at every site, laid out as one thin param
    vector. Used by full-SR (SR 1-3) and the symmetry folds (fold over the orbit basis).

    Input:
        peps    : Lx x Ly thin (q,T) fPEPS
        ps      : Lx x Ly list of (Nb,) samples
        env     : {'LE', 'RE'} single-column env lists (from SL_env)
        fermion : swap-gate flag
    Return:
        O       : (Nb, Np) fat O-vector (concatenated over all sites)
    '''
    print('Compile SL_O()')
    Lx  = len(peps)
    Ly  = len(peps[0])
    Nb  = ps[0][0].shape[0]
    LE  = env.get('LE')
    RE  = env.get('RE')
    z   = 0

    O   = []
    for x in range(Lx):
        L   = None if x == 0 else LE[x-1]
        R   = None if x == Lx - 1 else RE[x+1]
        W   = cmps.slice_p_col(peps[x], ps[x])  #silenced at z=0
        col = tensor.get_loghole(L, W, R, fermion=fermion)
        shp = [A.shape for q,A in peps[x]] #forget charge
        col = [tensor.hit_p(p, o, sh) for p,o,sh in zip(ps[x], col, shp)]
        O   += col
    return jnp.concatenate(O, axis=1)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def SL_o(peps, ps, env, fermion=False):
    r'''
    SL small-o by site

    Input:
        peps    : 2D list of tuple(q, T)
        ps      : 2D list of (Nb,)
        env     : {'LE', 'RE'} single-column env lists (from SL_env)
        fermion : fTNS flag
    Return:
        o       : o[x][y] = (Nb,l*r*d*u/2)  #NO charge, pure tensor
    '''
    print('Compile SL_o()')
    Lx      = len(peps)
    Ly      = len(peps[0])
    Nb      = len(ps[0][0])
    LE      = env.get('LE')
    RE      = env.get('RE')
    o       = []
    for x in range(Lx):
        L   = None if x == 0 else LE[x-1]
        R   = None if x == Lx - 1 else RE[x+1]
        W   = cmps.slice_p_col(peps[x], ps[x])  #silenced at z=0
        hol = tensor.get_loghole(L, W, R, fermion=fermion)
        hol = [t[1].reshape([Nb,-1]) for t in hol] #forget charge
        o.append(hol)
    return o
#------------------------------------------------------------------------------
@jax.jit
def apply_Od(o, ps, Y, peps):
    r'''
    Compute X = Odag @ Y   #(Np,Nb) x (Nb,) -> (Np,)

    Input:
        o       : 2D-list of (Nb, l*d*r*u)
        ps      : 2D-list of (Nb,) samples
        Y       : (Nb,)
        peps    : peps[x][y] = (q, T), q the gauge charge (gives the param layout)
    Return:
        X       : (Np,) parameter updates
    '''
    Lx  = len(ps)
    Ly  = len(ps[0])
    X   = []
    for x in range(Lx):
        z   = 0
        for y in range(Ly):
            q, T = peps[x][y]

            shp = [i for i in T.shape[1:] if i != 1]  #squeeze
            shp[z] //= 2
            ts_fat  = []
            for k in range(T.shape[0]):
                Q   = (q + k)%2   #int
                o2  = jnp.where(ps[x][y][:,None] == k, o[x][y], 0)
                t   = o2.T.conj() @ Y #(np,)
                t   = t.reshape(shp) #(l/2, r, d, u) if x > 0 else (r/2,d,u)
                t   = Q, t
                _, t = sparse.fill_thin(t, z, out='bunch', in_='bunch') #drop charge
                ts_fat.append(t)
            T   = jnp.stack(ts_fat, axis=0).reshape([-1]) #(nd*l*r*d*u,), forget charge
            X.append(T)
    return jnp.concatenate(X)
#------------------------------------------------------------------------------
@jax.jit
def apply_O(o, ps, X, peps):
    r'''
    apply Odag to (Nb,)

    Input:
        o     : 2D-list of (Nb, l*d*r*u)
        ps    : 2D-list of (Nb,)
        X     : (Np,)
        peps  : peps[x][y] = (q, T) where q is the gauge charge
    Return:
        Y     : (Nb,) = O@X
    '''
    Lx  = len(ps)
    Ly  = len(ps[0])
    Nb  = o[0][0].shape[0]
    i   = 0
    Y   = 0
    for x in range(Lx):
        for y in range(Ly):
            q, T = peps[x][y]
            dim = np.prod(T.shape)
            t   = X[i:i+dim].reshape(T.shape) #(nd, l, r, d, u)
            t   = tensor.slice_p((q, t), ps[x][y])[1]
            t   = t.reshape([Nb,-1]) #(Nb,l*r*d*u/2)
            Y   += jnp.sum(o[x][y] * t, axis=1) #einsum('sa,sa->s', o[x][y], t)
            i   += dim
    return Y
