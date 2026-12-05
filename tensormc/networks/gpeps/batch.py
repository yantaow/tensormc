import sys
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from functools import partial, reduce
import numpy as np
import time, copy
import tensormc.networks.peps.cmps as cmps
import tensormc.networks.peps.tensor as tensor_ds
import tensormc.networks.gpeps.tensor as tensor
from tensormc.networks.peps.batch import to_vec
from tensormc.networks.peps.compress import SL_compress

#SAMPLE INDEX IS THE FIRST INDEX!!!
#------------------------------------------------------------------------------
def slice_p_tensor(x, y, peps, ps, ns):
    r'''
    Input:
        x, y    : coordinate of where the slicing happens
        peps    : the entire peps
        ps      : matter sample of the entire system
        ns      : gauge sample of the entire system
    Return:
        res     : (Nb, l, r, d, u), a 5-leg tensor
    '''
    shp_ch, T   = peps[x][y]
    ic          = tensor.get_ic(x, y, ps, ns, shp_ch)
    return tensor.slice_p(T, ic, ps[x][y])
#------------------------------------------------------------------------------
def slice_p_col(x, peps, ps, ns):
    r'''
    Input:
        x : column index
        peps : charge-aware PEPS
        ps, ns : matter and gauge samples
    Return:
        col : sampled site tensors in column x
    '''
    Ly  = len(peps[0])
    col = []
    for y in range(Ly):
        col.append(slice_p_tensor(x, y, peps, ps, ns))
    return col
#------------------------------------------------------------------------------
def mark_site(term, one=None):
    r'''
    p1-----p3
    |      |
    |      |
    |      |
    p0-----p2

    *--n2--*
    |      |
    n3     n1
    |      |
    *--n0--*
    ps  = [p0, p1, p2, p3]
    ns  = [n0, n1, n2, n3]
    pns = [p0, p1, p2, p3, n0, n1, n2, n3]

    such that
        p = (p + term[:4]) % 2
        n = (n + term[4:]) % N

    Input:
        term    : string that represents the coupling term
    Return:
        term    : a vector of 8 elements s.t.
                  pns --> (pns + term) % 2
    '''
    if term == 'V0': #LL, UL
        p   = [1, 1, 0, 0]
        n   = [0, 0, 0, 1]
    elif term == 'V1': #LR, UR
        p   = [0, 0, 1, 1]
        n   = [0, 1, 0, 0]
    elif term == 'H0': #LL, LR
        p   = [1, 0, 1, 0]
        n   = [1, 0, 0, 0]
    elif term == 'H1': #UL, UR
        p   = [0, 1, 0, 1]
        n   = [0, 0, 1, 0]
    elif term == 'UUUU':
        p   = [0, 0, 0, 0]
        n   = [one,one,-one,-one]
    else:
        raise ValueError
    return jnp.array(p + n)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['convention'])
def coupling_E(ps, N, g=1, convention='lgt'):
    r'''
    lgt convention:
        ...
    ising convention:
        HE = -g sum_l Z_l

    Input:
        gauge field ns: [Lx, Ly, 2, Nb]
    Input:
        ps : matter and gauge-field sample arrays
        N, g, convention : gauge order, coupling, and Hamiltonian convention
    Return:
        energy : electric energy per sample
    '''
    _, ns   = ps
    ns      = jnp.array(ns)
    Nb      = ns.shape[-1]
    ns_vec  = ns.reshape([-1, Nb]).T  #(Nb, #bonds)
    if convention == 'lgt':
        HEs = g * 2 * (1-jnp.cos(2*jnp.pi*ns_vec/N))
        return jnp.sum(HEs, axis=1)
    elif convention == 'ising':
        Zs_hor  = 1 - 2 * ns[:-1,:,0,:]
        Zs_ver  = 1 - 2 * ns[:,:-1,1,:]
        Z_sum   = jnp.sum(Zs_hor, axis=(0,1)) + jnp.sum(Zs_ver, axis=(0,1))
        return -g * Z_sum
#------------------------------------------------------------------------------
def foursite_action(peps, ps, ns, term, data):
    r'''
    Returns (x,y), (x, y+1), (x+1, y), (x+1,y+1) after application of magnetic plaquette
    Returns the four new tensors sliced by ps and ns, after a four-site UUUU
        The coordiate of the lower left tensor is (x, y)

    returns a LL,LR,UR,UL all with shape: [Nb, 1, nl, nr, nd, nu]
    Input:
        peps, ps, ns : gauge PEPS, matter samples, and gauge samples
        term, data : plaquette move and surrounding environments
    Return:
        amp, p_new, n_new : moved amplitude and proposed samples
    '''
    N   = data['N']
    x   = data['x']
    y   = data['y']
    L   = data['L']
    R   = data['R']
    B   = data['B']
    T   = data['T']

    p0, p1, p2, p3  = ps[x][y], ps[x][y+1], ps[x+1][y], ps[x+1][y+1]
    n0, n1, n2, n3  = ns[x][y][0], ns[x+1][y][1], ns[x][y+1][0], ns[x][y][1]
    Nb      = p0.shape[0]
    term    = jnp.asarray(term)
    if term.ndim == 1:      # non-batched (8,) term -> same move for every sample
        term = jnp.broadcast_to(term, (Nb, term.shape[0]))
    def cal(p0_, p1_, p2_, p3_, n0_, n1_, n2_, n3_, term_):
        r'''
        Input:
            p0_, p1_, p2_, p3_ : plaquette matter occupations
            n0_, n1_, n2_, n3_ : plaquette gauge fields
            term_ : proposed eight-component move
        Return:
            fac, p_, n_ : allowed-move factor and updated fields
        '''
        p_  = jnp.array([p0_, p1_, p2_, p3_])
        n_  = jnp.array([n0_, n1_, n2_, n3_])
        if sys.M >= 0:
            c1  = jnp.equal(jnp.dot(p_, term_[:4]), 1)
            c2  = jnp.equal(jnp.sum(term_[:4]), 0)  #UUUU term
            fac = jnp.logical_or(c1, c2).astype(jnp.int32)
        else: #no number csv, only parity csv
            fac = 1
        p_  = (p_ + term_[:4]) % 2
        n_  = (n_ + term_[4:]) % N
        return fac, p_, n_
    fac, p_new, n_new = jax.vmap(cal)(p0, p1, p2, p3, n0, n1, n2, n3, term)
    p_new   = p_new.T   #(4, Nb)
    n_new   = n_new.T   #(4, Nb)

    ps[x][y]        = p_new[0]
    ps[x][y+1]      = p_new[1]
    ps[x+1][y]      = p_new[2]
    ps[x+1][y+1]    = p_new[3]
    ns[x][y][0]     = n_new[0]
    ns[x+1][y][1]   = n_new[1]
    ns[x][y+1][0]   = n_new[2]
    ns[x][y][1]     = n_new[3]

    LL  = slice_p_tensor(x, y, peps, ps, ns)
    LR  = slice_p_tensor(x+1, y, peps, ps, ns)
    UR  = slice_p_tensor(x+1, y+1, peps, ps, ns)
    UL  = slice_p_tensor(x, y+1, peps, ps, ns)
    LL  = LL * fac[:,None,None,None,None]

    w2, w3  = UL, UR
    w0, w1  = LL, LR
    B1  = tensor_ds.BT4(B, L[y], w0, w1, R[y])
    B2  = tensor_ds.BT4(B1, L[y+1], w2, w3, R[y+1])
    amp = jnp.sum(B2 * T, axis=(1,2,3,4))

    ps[x][y]        = p0
    ps[x][y+1]      = p1
    ps[x+1][y]      = p2
    ps[x+1][y+1]    = p3
    ns[x][y][0]     = n0
    ns[x+1][y][1]   = n1
    ns[x][y+1][0]   = n2
    ns[x][y][1]     = n3

    return amp, p_new, n_new
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['N', 'convention'])
def coupling_BM(peps, ps, N, J, env, convention='lgt', h=1):
    r'''
    if J is None:
        only magnetic energy, no matter energy
    if J is not None:
        magnetic energy + matter energy

    H   = -h * (UUUU + h.c.) - J * GI-hopping
    Input:
        peps, ps : gauge PEPS and matter/gauge samples
        N, J, env, convention, h : gauge order, couplings, and environments
    Return:
        H_sum, Bps : local energy and plaquette ratios per sample
    '''
    ps, ns = ps
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    dtype = peps[0][0][1].dtype                          # input dtype (single in mixed-precision mode)
    LE  = env.get('LE')
    RE  = env.get('RE')

    Hs  = []
    Bps = []
    H_sum = 0
    for x in range(Lx-1):
        r'''
        Plaquette:
             *----*
             |    |
         (x,y)----*
        <L|peps[x]-peps[x+1]|R>
        '''
        L   = cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1]
        R   = cmps.trivial_E(Ly, Nb, dtype) if x == Lx-2 else RE[x+2]
        W0  = slice_p_col(x, peps, ps, ns)
        W1  = slice_p_col(x+1, peps, ps, ns)

        BE, nrm_B = tensor_ds.DM_env(L, W0, W1, R, side='B') #Bottom environment
        TE, nrm_T = tensor_ds.DM_env(L, W0, W1, R, side='T') #Top environment
        assert BE[-1].shape == (Nb,1,1,1,1)
        N_loc   = BE[-1][:,0,0,0,0]
        nrm_full = nrm_B[-1]
        Bp_col  = []
        for y in range(Ly-1):
            r'''
            LL: (x,y)     LR: (x+1, y)
            '''
            B   = tensor_ds.trivial_E(Nb, 4, dtype) if y == 0 else BE[y-1]
            T   = tensor_ds.trivial_E(Nb, 4, dtype) if y == Ly-2 else TE[y+2]
            sB  = jnp.ones([Nb], tensor_ds._hi_real(dtype)) if y == 0 else nrm_B[y-1]
            sT  = jnp.ones([Nb], tensor_ds._hi_real(dtype)) if y == Ly-2 else nrm_T[y+2]
            corr = sB * sT / nrm_full
            data = {'N': N, 'x': x, 'y': y, 'L': L, 'R': R, 'B': B, 'T': T}

            if convention == 'lgt':
                Js      = []
                marks   = []
                for one in [-1, 1]:
                    marks.append(mark_site('UUUU', one))
                    Js.append(-h)
            elif convention == 'ising':
                Js      = [-h]
                marks   = [mark_site('UUUU', 1)]

            if J is not None:
                for action in ['V0', 'H0']:
                    marks.append(mark_site(action))
                    Js.append(-J)
                if x == Lx-2:
                    marks.append(mark_site('V1'))
                    Js.append(-J)
                if y == Ly-2:
                    marks.append(mark_site('H1'))
                    Js.append(-J)
            marks   = jnp.array(marks)
            Js      = jnp.array(Js)
            def body_fn(carry, term):
                r'''
                Input:
                    carry : unused scan state
                    term : plaquette or hopping move
                Return:
                    carry, H_loc : unchanged state and moved amplitude
                '''
                H_loc, _, _ = foursite_action(peps, ps, ns, term, data)
                return 0, H_loc
            initial_carry = 0
            _, H_   = jax.lax.scan(body_fn, initial_carry, marks)
            H_loc   = jnp.array(H_)/N_loc * corr  #(N_marks, Nb)
            Bp_col.append(H_loc[0])
            H_sum   += jnp.sum(H_loc * Js[:,None], axis=(0,))
        Bps.append(Bp_col)
    return H_sum, jnp.array(Bps)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['N'])
def coupling_B_pureZ2(peps, ps, N, h, env):
    r'''
    only magnetic energy, no matter energy
    Input:
        peps, ps : gauge PEPS and matter/gauge samples
        N, h, env : gauge order, magnetic coupling, and environments
    Return:
        energy, Bps : magnetic energy and plaquette ratios per sample
    '''
    assert N == 2
    ps, ns = ps
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    dtype = peps[0][0][1].dtype
    LE  = env.get('LE')
    RE  = env.get('RE')

    Bps = []
    term = mark_site('UUUU', 1)
    for x in range(Lx-1):
        '''
        Plaquette:
             *----*
             |    |
         (x,y)----*
        <L|peps[x]-peps[x+1]|R>
        '''
        L = cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1]
        R = cmps.trivial_E(Ly, Nb, dtype) if x == Lx - 2 else RE[x+2]

        #<L|W0 W1|R>
        W0  = slice_p_col(x, peps, ps, ns)
        W1  = slice_p_col(x+1, peps, ps, ns)

        BE, nrm_B = tensor_ds.DM_env(L, W0, W1, R, side='B') #Bottom environment
        TE, nrm_T = tensor_ds.DM_env(L, W0, W1, R, side='T') #Top environment
        assert BE[-1].shape == (Nb,1,1,1,1)
        N_loc   = BE[-1][:,0,0,0,0]
        nrm_full = nrm_B[-1]
        col = []
        for y in range(Ly-1):
            r'''
            LL: (x,y)     LR: (x+1, y)
            '''
            B   = tensor_ds.trivial_E(Nb, 4, dtype) if y == 0 else BE[y-1]
            T   = tensor_ds.trivial_E(Nb, 4, dtype) if y == Ly-2 else TE[y+2]
            sB  = jnp.ones([Nb], tensor_ds._hi_real(dtype)) if y == 0 else nrm_B[y-1]
            sT  = jnp.ones([Nb], tensor_ds._hi_real(dtype)) if y == Ly-2 else nrm_T[y+2]
            corr = sB * sT / nrm_full
            data = {'N': N, 'x': x, 'y': y, 'L': L, 'R': R, 'B': B, 'T': T}

            Bp, _, _ = foursite_action(peps, ps, ns, term, data)
            col.append(Bp/N_loc * corr)
        Bps.append(col)
    Bps = jnp.array(Bps)
    return -2 * h * jnp.sum(Bps, axis=(0,1)), Bps  #UUUU = its hc, so needs multiply by 2
#------------------------------------------------------------------------------
def attempt_hop(keys, peps, ps, ns, term, data, P_old, nrm_old, stats):
    r'''
    action has 4 options: V0, H0, V1, H1
       * ---H1---*
       |         |
       V0        V1
       |         |
    (x,y)---H0---*

      s1 ------- s3
       |          |
       |          |
       |          |
      s0 ------- s2
    A new ps, ns is returned
    Input:
        keys, peps, ps, ns : PRNG keys, PEPS, and current samples
        term, data : move and surrounding contraction environments
        P_old, nrm_old, stats : current probability, scale, and counts
    Return:
        keys, P_old, nrm_old, ps, ns, stats : updated Metropolis state
    '''
    print('Compile attempt_hop()')
    N_loc, p_new, n_new = foursite_action(peps, ps, ns, term, data)
    P_new   = jnp.abs(N_loc)**2
    nrm_new = data['nrm_B'] * data['nrm_T']
    def random_func(key_):
        r'''
        Input:
            key_ : sample PRNG key
        Return:
            draw, key : uniform acceptance draw and next PRNG key
        '''
        T_ = jax.random.uniform(key_, minval=0, maxval=1, dtype=jnp.float64)
        new_key, _ = jax.random.split(key_)
        return T_, new_key
    random_vec, keys = jax.vmap(random_func)(keys)
    accpt   = random_vec < (P_new/P_old) * (nrm_new/nrm_old)**2
    #----------------Update new ps-------------------
    x, y            = data['x'], data['y']
    ps[x][y]        = jnp.where(accpt, p_new[0], ps[x][y])
    ps[x][y+1]      = jnp.where(accpt, p_new[1], ps[x][y+1])
    ps[x+1][y]      = jnp.where(accpt, p_new[2], ps[x+1][y])
    ps[x+1][y+1]    = jnp.where(accpt, p_new[3], ps[x+1][y+1])
    ns[x][y][0]     = jnp.where(accpt, n_new[0], ns[x][y][0])
    ns[x+1][y][1]   = jnp.where(accpt, n_new[1], ns[x+1][y][1])
    ns[x][y+1][0]   = jnp.where(accpt, n_new[2], ns[x][y+1][0])
    ns[x][y][1]     = jnp.where(accpt, n_new[3], ns[x][y][1])

    N_acpt  = jnp.sum(accpt.astype(jnp.int32))
    stats   = stats + jnp.array([accpt.shape[0], N_acpt])
    P_old   = jnp.where(accpt, P_new, P_old)
    nrm_old = jnp.where(accpt, nrm_new, nrm_old)

    return keys, P_old, nrm_old, ps, ns, stats
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['N', 'Dl', 'biter', 'matter'])
def MC_sweep_twocol(keys, N, peps, ps, Dl, RE, biter, matter=True):
    r'''
    Input:
        keys, ps : sample PRNG keys and matter/gauge configurations
        N, peps : gauge order and PEPS tensors
        Dl, RE, biter, matter : compression settings and sweep environments
    Return:
        keys, env, ps : updated keys, left environments, and samples
    '''
    print('Compile MC_sweep_twocol()')
    ps, ns = ps
    t0  = time.time()
    Nb  = len(ps[0][0])
    Lx  = len(peps)
    Ly  = len(peps[0])
    dtype = peps[0][0][1].dtype                          # input dtype (single in mixed-precision mode)
    LE, LE_nrm, epsL    = [], [], []
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]

    #Do a MC sweep: O(Lx*Ly) ~ O(L^2)
    for x in range(Lx-1):
        r'''
        P_ratio = |<L|peps_new[x]peps_new[x+1]|R>|^2/|<L|peps[x]peps[x+1]|R>|^2
        same <L| and |R> for P_old and P_new
        col_0 = peps_proj[x]
        col_1 = peps_proj[x+1]
        '''
        L   = cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1]
        R   = cmps.trivial_E(Ly, Nb, dtype) if x == Lx-2 else RE[x+2]

        W0  = slice_p_col(x, peps, ps, ns)
        W1  = slice_p_col(x+1, peps, ps, ns)

        BE  = []
        TE, nrm_T = tensor_ds.DM_env(L, W0, W1, R, side='T') #Top environment
        assert TE[0].shape == (Nb,1,1,1,1), TE[0].shape
        N_loc = TE[0][:,0,0,0,0]
        P_old = jnp.abs(N_loc)**2
        nrm_old = nrm_T[0]
        nrm_B = jnp.ones([Nb], tensor_ds._hi_real(dtype))
        for y in range(Ly-1):
            B   = tensor_ds.trivial_E(Nb, 4, dtype) if y == 0 else BE[y-1]
            T   = tensor_ds.trivial_E(Nb, 4, dtype) if y == Ly-2 else TE[y+2]
            nrm_Ty = jnp.ones([Nb], tensor_ds._hi_real(dtype)) if y == Ly-2 else nrm_T[y+2]
            # -----------MC attempts--------------
            data = {'N': N, 'x': x, 'y': y, 'L': L, 'R': R, 'B': B, 'T': T, 'nrm_B': nrm_B, 'nrm_T': nrm_Ty}
            # UUUU move: randomly propose B_p or its dagger per sample.
            # For N==2 the two coincide; for N>2 an equal-probability choice
            # keeps the proposal symmetric (detailed balance).
            def random_func(key_):
                r'''
                Input:
                    key_ : sample PRNG key
                Return:
                    sign, key : plaquette move direction and next PRNG key
                '''
                T_  = jax.random.choice(key_, jnp.array([-1, 1]))
                new_key, _ = jax.random.split(key_)
                return T_, new_key
            ones, keys = jax.vmap(random_func)(keys)        #ones: (Nb,) of +-1
            uuuu    = jax.vmap(lambda one: mark_site('UUUU', one))(ones)  #(Nb, 8)
            marks   = [uuuu]

            if matter:
                for action in ['V0', 'H0']:
                    marks.append(jnp.broadcast_to(mark_site(action), (Nb, 8)))
                if x == Lx-2:
                    marks.append(jnp.broadcast_to(mark_site('V1'), (Nb, 8)))
                if y == Ly-2:
                    marks.append(jnp.broadcast_to(mark_site('H1'), (Nb, 8)))

            marks = jnp.stack(marks, axis=0)                #(N_marks, Nb, 8)
            def body_fn(carry, term):
                r'''
                Input:
                    carry : keys, probabilities, samples, and acceptance counts
                    term : proposed plaquette move
                Return:
                    carry, unused : updated sweep state and dummy output
                '''
                keys, P_old, nrm_old, ps, ns, stats = carry
                carry = attempt_hop(keys, peps, ps, ns, term, data, P_old, nrm_old, stats)
                return carry, 0
            initial_carry = keys, P_old, nrm_old, ps, ns, stats
            final_carry, _ = jax.lax.scan(body_fn, initial_carry, marks)
            keys, P_old, nrm_old, ps, ns, stats = final_carry
            # --------- make new B1: can NOT cache; only B1 for proposed s are computed --------
            LL  = slice_p_tensor(x, y, peps, ps, ns)
            LR  = slice_p_tensor(x+1, y, peps, ps, ns)
            W0  = LL
            W1  = LR
            B1  = tensor_ds.BT4(B, L[y], W0, W1, R[y])
            B1, s = tensor_ds._renorm_E(B1)
            nrm_B = nrm_B * s
            BE.append(B1)
        keys, L1, L1_nrm, eps, ovs = SL_compress(keys,
                        slice_p_col(x, peps, ps, ns),
                        L,
                        Dl,
                        biter=biter,
                        )
        LE.append(L1)
        LE_nrm.append(L1_nrm)
        epsL.append(eps)
    LE.append(None) #LE[Lx-1]
    LE_nrm.append(None)
    epsL.append(0)
    env = {'LE': LE, 'epsL_MC': epsL, 'p_accpt': stats[1]/stats[0]}
    return  keys, env, (ps, ns)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dp', 'biter', 'side'])
def SL_env(keys, peps, ps, Dp, biter=6, side='L'):
    r'''
    LE[x] = left environment contraction including col 0,1,...,x, always return normalized LE
    LE_nrm[x] = |LE[x]|/|Lx[x-1]|, where |LE[-1]| = 1

    RE[x] = right environment contraction including col x, x+1, ..., Lx-1, always return normalized RE
    RE_nrm[x] = |RE[x]|/|RE[x+1]|
    Input:
        keys, peps, ps : PRNG keys, PEPS, and matter/gauge samples
        Dp, biter, side : bond dimension, iteration count, and sweep side
    Return:
        keys, env, nrms, epss, phase_amp : compressed environments and diagnostics
    '''
    print('Compile SL_env(side=\'{}\')'.format(side))
    ps, ns  = ps
    t0      = time.time()
    Lx      = len(peps)
    Ly      = len(peps[0])
    Nb      = len(ps[0][0])
    dtype   = peps[0][0][1].dtype                        # input dtype (single in mixed-precision mode)

    env     = [None] * Lx
    nrms    = [None] * Lx #conditional norm due to slicing on column x
    epss    = [None] * Lx
    E       = cmps.trivial_E(Ly, Nb, dtype)
    xs      = range(Lx) if side == 'L' else range(Lx-1,-1,-1)
    for x in xs:
        W   = slice_p_col(x, peps, ps, ns) #Ly-list of 4-leg tensors
        keys, E, nrm, eps, ovs = SL_compress(keys, W, E, Dp, side=side, biter=biter)
        env[x]  = E
        nrms[x] = nrm
        epss[x] = eps
    if side == 'L':
        assert env[-1] is None
    elif side == 'R':
        assert env[0] is None
    amp     = jnp.prod(jnp.array(nrms), axis=0)
    phase   = amp/jnp.abs(amp)
    return keys, env, nrms, epss, {'phase': phase, 'amp': amp}
#------------------------------------------------------------------------------
@jax.jit
def SL_o(peps, ps, env):
    r'''
    Input:
        peps, ps : gauge PEPS and matter/gauge samples
        env      : {'LE', 'RE'} compressed environments
    Return:
        o[x][y]: (Nb,l*r*d*u)
    '''
    print('Compile SL_o()')
    ps, ns  = ps
    Lx      = len(peps)
    Ly      = len(peps[0])
    Nb      = len(ps[0][0])
    LE      = env.get('LE')
    RE      = env.get('RE')
    dtype   = peps[0][0][1].dtype                        # input dtype (single in mixed-precision mode)
    o       = []
    for x in range(Lx):
        L   = cmps.trivial_E(Ly, Nb, dtype) if x == 0 else LE[x-1]
        R   = cmps.trivial_E(Ly, Nb, dtype) if x == Lx - 1 else RE[x+1]
        W   = slice_p_col(x, peps, ps, ns)
        hol = tensor_ds.get_loghole(L, W, R) #Ly-list of (Nb, l, r, d, u)
        hol = [t.reshape((Nb,-1)) for t in hol]
        o.append(hol)
    return o
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['vec'])
def SL_O(peps, ps, env, vec=True):
    r'''
    Input:
        peps: GI-PEPS, peps[x][y] with (Nc,Dm,Dl,Dr,Dd,Du)
        ps  : (ps, ns)
    Return:
        O   : O[x][y] with (Nb,Nc*Dm*Dl*Dr*Dd*Du), Dm=1
    '''
    print('Compile lgt SL_O()')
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
    Input:
        o[x][y]: (Nb,l*r*d*u) #l = Dl
    Return:
        O[x][y]: (Nb,Nc*l*r*d*u)

    Note:
        jnp.at[].set() is slow for complex dtype
        https://github.com/jax-ml/jax/issues/24872
        We seperately scatter update real and imag parts.
    '''
    print('Compile hit_O()')
    ps, ns = ps
    Lx  = len(peps)
    Ly  = len(peps[0])
    O   = []
    Nb  = o[0][0].shape[0]
    for x in range(Lx):
        col = []
        for y in range(Ly):
            shp_ch, A = peps[x][y] #A: [Nc, 1, Dl, Dr, Dd, Du], Dm=1
            Nc  = A.shape[0]
            ic  = tensor.get_ic(x, y, ps, ns, shp_ch)
            idx = jnp.arange(Nb)
            p   = 0
            Dm  = 1
            o_shape = o[x][y].shape[1:] #(l*r*d*u)
            if o[x][y].dtype == jnp.float64:
                logD    = jnp.zeros((Nb,Nc,Dm) + o_shape, dtype=jnp.float64)
                logD    = logD.at[idx, ic, p, ...].set(o[x][y])
            elif o[x][y].dtype == jnp.complex128:
                logD_re = jnp.zeros((Nb,Nc,Dm) + o_shape, dtype=jnp.float64)
                logD_im = jnp.zeros((Nb,Nc,Dm) + o_shape, dtype=jnp.float64)
                logD_re = logD_re.at[idx, ic, p, ...].set(o[x][y].real)
                logD_im = logD_im.at[idx, ic, p, ...].set(o[x][y].imag)
                logD    = logD_re + 1j * logD_im
            col.append(logD)
        O.append(col)
    return O
#------------------------------------------------------------------------------
@jax.jit
def apply_Od(o, ps, Y, peps):
    r'''
    compute X = Odag @ Y  #(Np,Nb) x (Nb,) -> (Np,)

    Input:
        o     : 2D-list of (Nb, l*d*r*u)
        ps    : 2D-list of (Nb,)
        Y     : (Nb,)
        shps  : 2D-list of peps shapes
                shps[x][y] = [Nc, np, nl, nr, nd, nu]; np == 1
    Return:
        X     : (Np,), parameter updates
    '''
    print('Compile apply_Od().')
    ps, ns = ps
    Lx  = len(peps)
    Ly  = len(peps[0])
    X   = []
    for x in range(Lx):
        for y in range(Ly):
            shp_ch, T = peps[x][y]
            ic  = tensor.get_ic(x, y, ps, ns, shp_ch) #(Nb,)
            Nc  = T.shape[0]
            ts  = []
            for k in range(Nc):
                o2  = jnp.where(k == ic[:,None], o[x][y], 0)
                t   = o2.T.conj() @ Y #(Np,)
                ts.append(t)
            T   = jnp.stack(ts, axis=0).reshape([-1]) #(Nc*l*r*d*u,)
            X.append(T)
    return jnp.concatenate(X)
#------------------------------------------------------------------------------
@jax.jit
def apply_O(o, ps, X, peps):
    r'''
    apply O to (Np,)

    Input:
        o     : 2D-list of (Nb, l*d*r*u)
        ps    : 2D-list of (Nb,)
        X     : (Np,)
        shps  : 2D-list of peps shapes
    Return:
        y     : (Nb,) = O@X
    '''
    print('Compile apply_O()')
    ps, ns  = ps
    Lx  = len(peps)
    Ly  = len(peps[0])
    Nb  = o[0][0].shape[0]
    i   = 0
    Y   = 0
    for x in range(Lx):
        for y in range(Ly):
            shp_ch, T = peps[x][y]
            ic  = tensor.get_ic(x, y, ps, ns, shp_ch)

            dim = np.prod(T.shape)
            t   = X[i:i+dim].reshape(T.shape) #(Nc,p=1,l,r,d,u)
            t   = tensor.slice_p(t, ic, ps[x][y]) #(Nb,l,r,d,u)
            t   = t.reshape([Nb,-1]) #(Nb,l*r*d*u)
            Y   += jnp.sum(o[x][y] * t, axis=1) #einsum('sa,sa->s', o[x][y], t)
            i   += dim
    return Y
#------------------------------------------------------------------------------
def to_array(V, peps):
    r'''
    Input:
        V       : all parameters vecotrized into a jnp vectory
        peps    : NOT changed. peps provides the charge information
    Return:
        V_array : 2D list, with the shape as peps
    '''
    i       = 0
    V_array = []
    Lx      = len(peps)
    Ly      = len(peps[0])
    for x in range(Lx):
        col = []
        for y in range(Ly):
            _, data = peps[x][y]
            shape   = data.shape
            dim     = np.prod(shape)
            col.append(jnp.reshape(V[i:i+dim], shape))
            i       += dim
        V_array.append(col)
    return V_array

