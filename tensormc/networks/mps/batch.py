import sys
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from functools import reduce, partial
import numpy as np
import time, copy
import tensormc.misc as misc
import tensormc.networks.peps.tensor as tensor

#SAMPLE INDEX IS THE FIRST INDEX!!!
#------------------------------------------------------------------------------
def coupling_SzSz(ps):
    r'''
    For spin-1/2 Heisenberg model

    n  | Sz=mz
    --------
    0  | -1/2
    1  | 1/2

    S^+ |-1/2> = |1/2>   <----->  b^dag |0> = |1>

    compute nearest neighbor sum_{<ij>} Sz_i Sz_j along the chain
        where Sz_i = -1/2, 1/2 if n = 0, 1, i.e. Z= [[-1/2,0],[0,1/2]]

    Input:
        ps      : (Lx, Nb) sampled spin occupations
    Return:
        ZZ      : (Nb,) nearest-neighbor SzSz sums
    '''
    ps_spin = jnp.array(ps) - 0.5           #(Lx, Nb)
    ZZ      = ps_spin[:-1] * ps_spin[1:]    #(Lx-1, Nb)
    return jnp.sum(ZZ, axis=0)              #(Nb,)
#------------------------------------------------------------------------------
@jax.jit
def coupling_hopping(Ks, mps, ps, env):
    r'''
    Evaluate nearest-neighbor hopping ratios along an MPS chain.

    Input:
        Ks      : hopping coefficients per bond
        mps     : chain tensors
        ps      : sampled occupations
        env     : left and right contraction environments
    Return:
        Hs      : (Nb,) hopping contribution for each sample
    '''
    print('Compile coupling_hopping()')
    Nb  = len(ps[0])
    Lx  = len(mps)
    LE  = env.get('LE')
    RE  = env.get('RE')

    Hs = []
    for x in range(Lx-1):
        r'''
        horizontal link:
         (x, y)----(x+1, y)
        <L|mps[x]-mps[x+1]|R>
        '''
        L   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == 0 else LE[x-1]
        R   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == Lx-2 else RE[x+2]

        #<L|W|R>
        W0  = tensor.slice_p(mps[x], ps[x])
        W1  = tensor.slice_p(mps[x+1], ps[x+1])

        N_loc       = jax.vmap(lambda l, w0, w1, r: l @ w0 @ w1 @ r)(L, W0, W1, R)
        H_loc, *_   = twosite_action(x, mps, ps, L, R)
        H_loc       *= jnp.where(ps[x]==1, Ks[x].conj(), Ks[x])
        Hs.append(H_loc/N_loc)
    return jnp.sum(jnp.array(Hs), axis=(0))
#------------------------------------------------------------------------------
@jax.jit
def LT(L, W, A):
    r'''
    L: 3-leg [Nb, t, b]
    W: 4-leg [Nb, p*, wL, wR]
    A: 3-leg [p, vL, vR]

                   i
                  /
        |--x  x---W---t        |---t
        |         |p*          |
        L         |     =      L
       /|         |p          /|
      i |--y  y---A---b      i |---b

    return B'

    Input:
        L       : (Nb,t,b) left environment
        W       : (Nb,p*,wL,wR) operator tensor
        A       : (p,vL,vR) MPS tensor
    Return:
        B       : (Nb,t,b) updated left environment
    '''
    LW  = jnp.einsum('ixy,ipxt->iypt', L, W)
    LWA = jnp.einsum('iypt,pyb->itb', LW, A)
    return LWA
#------------------------------------------------------------------------------
@jax.jit
def LT_Hloc(Ws, As):
    r'''
    L: 3-leg [Nb, t, b]
    W: 4-leg [Nb, p*, wL, wR]
    A: 3-leg [p, vL, vR]

    return Hloc

    Input:
        Ws      : sample-sliced operator tensors
        As      : MPS tensors
    Return:
        Hloc    : (Nb,) batched local matrix elements
    '''
    Nb  = Ws[0].shape[0]
    dtype = Ws[0].dtype
    L   = jnp.ones([Nb,1,1], dtype=dtype)
    for W, A in zip(Ws, As):
        L   = LT(L, W, A)
    assert L.shape == (Nb, 1, 1)
    return L[:,0,0]
#------------------------------------------------------------------------------
@jax.jit
def coupling_mpo(mps, mpo, ps, N_loc):
    r'''
    Input:
        mps     : list of A [p, vL, vR]
        mpo     : list of w [p, p*, wL, wR]
        ps      : sampled physical indices
        N_loc   : (Nb,) original amplitudes
    Return:
        Hloc    : (Nb,) MPO matrix-element ratios
    '''
    print('Compile coupling_mpo()')
    Nb  = len(ps[0])
    Lx  = len(mps)

    Ws  = [tensor.slice_p(w, s) for w,s in zip(mpo, ps)]  #[Nb, p*, wL, wR]
    return LT_Hloc(Ws, mps)/N_loc
#------------------------------------------------------------------------------
@jax.jit
def MC_sweep_twosite(keys, mps, ps, RE):
    r'''
    Sweep two-site, number-conserving hopping proposals across the chain.

    Input:
        keys    : batched random keys
        mps     : chain tensors
        ps      : sampled occupations, updated in place
        RE      : right environments
    Return:
        keys    : updated random keys
        env     : left environments and acceptance rate
        ps      : updated samples
    '''
    print('Compile MC_sweep_twosite()')
    t0  = time.time()
    Nb  = len(ps[0])
    Lx  = len(ps)
    LE, LE_nrm  = [], []
    stats       = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    for x in range(Lx-1):
        r'''
        P_ratio = |<L|mps_new[x]mps_new[x+1]|R>|^2/|<L|mps[x]mps[x+1]|R>|^2
        same <L| and |R> for P_old and P_new
        '''
        L   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == 0 else LE[x-1]
        R   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == Lx-2 else RE[x+2]
        print('-'*20, 'MC_twosite x :', x, '-'*20)
        keys, ps_col, L, L_nrm, stats_col = attempt_twosite(keys, mps[x:x+2], ps[x:x+2], L, R)
        ps[x:x+2]   = ps_col
        stats       += stats_col
        LE.append(L)
        LE_nrm.append(L_nrm)
    #For LE[Lx-1]
    LE.append(None)
    LE_nrm.append(None)
    env = {'LE': LE, 'p_accpt': stats[1]/stats[0]}
    return  keys, env, ps
#------------------------------------------------------------------------------
@jax.jit
def attempt_twosite(keys, mps, ps, L, R):
    r'''
    Input:
        keys    : batched random keys
        mps     : two neighboring MPS tensors
        ps      : two neighboring sample arrays
        L, R    : surrounding contraction environments
    Return:
        keys, ps : updated random keys and samples
        L, L_nrm: updated normalized left environment and scale
        stats   : proposal and acceptance counts
    '''
    print('Compile attempt_twosite()')
    t0  = time.time()
    Nb  = len(ps[0])
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]

    W0  = tensor.slice_p(mps[0], ps[0])
    W1  = tensor.slice_p(mps[1], ps[1])

    N_loc = jax.vmap(lambda l, w0, w1, r: l @ w0 @ w1 @ r)(L, W0, W1, R)
    P_old = jnp.abs(N_loc)**2

    keys, P_old, ps, stats  = attempt_hop(keys, mps, L, R, ps, P_old, stats)
    keys, L, L_nrm          = SL_compress(keys, tensor.slice_p(mps[0], ps[0]), L, side='L')
    return  keys, ps, L, L_nrm, stats
#------------------------------------------------------------------------------
@jax.jit
def attempt_hop(keys, mps, L, R, ps, P_old, stats):
    r'''
    (x,y)---H0---*

      s0 ------- s1
    A new ps is returned.

    Input:
        keys    : batched random keys
        mps     : neighboring MPS tensors
        L, R    : surrounding contraction environments
        ps      : neighboring sample arrays
        P_old   : current sample probabilities
        stats   : proposal and acceptance counts
    Return:
        keys, P_old, ps, stats : updated keys, probabilities, samples, counts
    '''
    print('Compile attempt_hop()')
    N_loc, s0, s1   = twosite_action(0, mps, ps, L, R)
    P_new           = jnp.abs(N_loc)**2
    def random_func(key_):
        r'''
        Input:
            key_ : sample PRNG key
        Return:
            draw, key : uniform acceptance draw and next PRNG key
        '''
        new_key, subkey = jax.random.split(key_)
        T_ = jax.random.uniform(subkey, minval=0, maxval=1, dtype=jnp.float64)
        return T_, new_key
    random_vec, keys = jax.vmap(random_func)(keys)
    accpt   = random_vec < (P_new/P_old)
    #----------------Update new ps-------------------
    ps[0]   = jnp.where(accpt, s0, ps[0])
    ps[1]   = jnp.where(accpt, s1, ps[1])

    N_acpt  = jnp.sum(accpt.astype(jnp.int64))
    stats   = stats + jnp.array([accpt.shape[0], N_acpt])
    P_old   = jnp.where(accpt, P_new, P_old)
    return keys, P_old, ps, stats
#------------------------------------------------------------------------------
@jax.jit
def MC_sweep_onesite(keys, mps, ps, RE):
    r'''
    Single-site Metropolis sweep. Proposes a single-site flip s -> (s+1)%2 at
    each site; unlike MC_sweep_twosite this does NOT conserve Mz.
    Left-to-right sweep, growing LE while consuming the precomputed RE.

    Input:
        keys    : batched random keys
        mps     : chain tensors
        ps      : sampled occupations, updated in place
        RE      : right environments
    Return:
        keys    : updated random keys
        env     : left environments and acceptance rate
        ps      : updated samples
    '''
    print('Compile MC_sweep_onesite()')
    t0  = time.time()
    Nb  = len(ps[0])
    Lx  = len(ps)
    LE, LE_nrm  = [], []
    stats       = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]
    for x in range(Lx):
        r'''
        P_ratio = |<L|mps_new[x]|R>|^2/|<L|mps[x]|R>|^2
        same <L| and |R> for P_old and P_new
        '''
        L   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == 0 else LE[x-1]
        R   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == Lx-1 else RE[x+1]
        print('-'*20, 'MC_onesite x :', x, '-'*20)
        keys, s_col, L, L_nrm, stats_col = attempt_onesite(keys, mps[x], ps[x], L, R)
        ps[x]   = s_col
        stats   += stats_col
        LE.append(L)
        LE_nrm.append(L_nrm)
    env = {'LE': LE, 'p_accpt': stats[1]/stats[0]}
    return  keys, env, ps
#------------------------------------------------------------------------------
@jax.jit
def attempt_onesite(keys, W_site, s, L, R):
    r'''
    Input:
        keys    : batched random keys
        W_site  : one MPS tensor (nd, l, r)
        s       : one site's samples (Nb,)
        L, R    : surrounding contraction environments
    Return:
        keys, s : updated random keys and samples
        L, L_nrm: updated normalized left environment and scale
        stats   : proposal and acceptance counts
    '''
    print('Compile attempt_onesite()')
    Nb  = len(s)
    stats   = jnp.array([0, 0], dtype=jnp.int64) #[N_attempt, N_accpt]

    W       = tensor.slice_p(W_site, s)
    N_loc   = jax.vmap(lambda l, w, r: l @ w @ r)(L, W, R)
    P_old   = jnp.abs(N_loc)**2

    keys, P_old, s, stats   = attempt_flip(keys, W_site, L, R, s, P_old, stats)
    keys, L, L_nrm          = SL_compress(keys, tensor.slice_p(W_site, s), L, side='L')
    return  keys, s, L, L_nrm, stats
#------------------------------------------------------------------------------
@jax.jit
def attempt_flip(keys, W_site, L, R, s, P_old, stats):
    r'''
    Propose flipping a single site s -> (s+1)%2 (does not conserve Mz).
    A new s is returned.

    Input:
        keys    : batched random keys
        W_site  : site tensor
        L, R    : surrounding contraction environments
        s       : current site samples
        P_old   : current sample probabilities
        stats   : proposal and acceptance counts
    Return:
        keys, P_old, s, stats : updated keys, probabilities, samples, counts
    '''
    print('Compile attempt_flip()')
    s0      = (s + 1) % 2
    W       = tensor.slice_p(W_site, s0)
    N_loc   = jax.vmap(lambda l, w, r: l @ w @ r)(L, W, R)
    P_new   = jnp.abs(N_loc)**2
    def random_func(key_):
        r'''
        Input:
            key_ : sample PRNG key
        Return:
            draw, key : uniform acceptance draw and next PRNG key
        '''
        new_key, subkey = jax.random.split(key_)
        T_ = jax.random.uniform(subkey, minval=0, maxval=1, dtype=jnp.float64)
        return T_, new_key
    random_vec, keys = jax.vmap(random_func)(keys)
    accpt   = random_vec < (P_new/P_old)
    #----------------Update new s-------------------
    s       = jnp.where(accpt, s0, s)
    N_acpt  = jnp.sum(accpt.astype(jnp.int64))
    stats   = stats + jnp.array([accpt.shape[0], N_acpt])
    P_old   = jnp.where(accpt, P_new, P_old)
    return keys, P_old, s, stats
#------------------------------------------------------------------------------
def twosite_action(x, mps, ps, L, R):
    r'''
    Return:
        N_loc   : The twocol amplitude after the hopping specified by s_array
        s0      : The s at lower left corner of the plaquette after the hop
        s1      :          upper left
        s2      :          lower right
        s3      :          upper right

    Input:
        x       : first site index
        mps     : chain tensors
        ps      : sampled occupations
        L, R    : surrounding contraction environments
    '''
    s0, s1  = ps[x], ps[x+1]
    fac     = jnp.equal(s0 + s1, 1).astype(jnp.int64)
    s0, s1  = (s0 + 1) % 2, (s1 + 1) % 2

    W0  = tensor.slice_p(mps[x], s0)
    W1  = tensor.slice_p(mps[x+1], s1)
    W0  = jnp.einsum('ilr,i->ilr', W0, fac)

    N_loc = jax.vmap(lambda l, w0, w1, r: l @ w0 @ w1 @ r)(L, W0, W1, R)
    return N_loc, s0, s1
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['batched'])
def to_vec(O, batched=True):
    r'''
    O is a nested-list of jnp arrays.

    Input:
        O       : nested list of parameter tensors
        batched : whether tensors have a leading sample axis
    Return:
        V       : flattened parameter vector or batch of vectors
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
    O is NOT changed. O provides the shape information.

    Input:
        V       : flattened parameter vector
        O       : MPS tensors providing output shapes
    Return:
        V_array : list of tensors reshaped to match O
    '''
    i       = 0
    V_array = []
    Lx      = len(O)
    for x in range(Lx):
        T       = O[x]
        shape   = T[1].shape if isinstance(T, tuple) else T.shape
        dim     = np.prod(shape)
        V_array.append(jnp.reshape(V[i:i+dim], shape))
        i       += dim
    return V_array
#------------------------------------------------------------------------------
@jax.jit
def hit_O(mps, ps, o):
    r'''
    Input:
        o[x]: (Nb, l*r)
    Return:
        O[x]: (Nb, p, l*r)
    '''
    Lx  = len(mps)
    O   = []
    for x in range(Lx):
        O.append(tensor.put_data(ps[x], o[x], nd=mps[x].shape[0]))
    return O
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def SL_env(keys, mps, ps, side='L'):
    r'''
    LE[x] = left environment contraction including col 0,1,...,x, always return normalized LE
    LE_nrm[x] = |LE[x]|/|Lx[x-1]|, where |LE[-1]| = 1

    RE[x] = right environment contraction including col x, x+1, ..., Lx-1, always return normalized RE
    RE_nrm[x] = |RE[x]|/|RE[x+1]|

    Input:
        keys    : batched random keys
        mps     : chain tensors
        ps      : sampled occupations
        side    : contraction direction ('L' or 'R')
    Return:
        keys    : updated random keys
        env     : normalized environments per site
        nrms    : conditional normalization factors
        epss    : zero truncation errors
        info    : final phase and amplitude
    '''
    assert side == 'L' or side == 'R'
    print('Compile SL_env(side=\'{}\')'.format(side))
    t0      = time.time()
    Lx      = len(mps)
    Nb      = len(ps[0])
    env     = [None] * Lx
    nrms    = [None] * Lx #conditional norm due to slicing on column x
    epss    = [0.0] * Lx  #no truncation in 1D single-layer (mirror peps API)
    E       = tensor.trivial_E(Nb, 1, mps[0].dtype)
    xs      = range(Lx) if side == 'L' else range(Lx-1,-1,-1)
    for x in xs:
        W   = tensor.slice_p(mps[x], ps[x])
        keys, E, nrm = SL_compress(keys, W, E, side=side)
        env[x]  = E
        nrms[x] = nrm
    assert E.shape == (Nb, 1), E.shape
    phase   = E[:, 0]
    amp     = jnp.prod(jnp.array(nrms), axis=0) * phase
    return keys, env, nrms, epss, {'phase': phase, 'amp': amp}
#------------------------------------------------------------------------------
@jax.jit
def SL_o(mps, ps, env):
    r'''
    Input:
        mps     : chain tensors
        ps      : sampled occupations
        env     : {'LE', 'RE'} contraction environments
    Return:
        o   : 1D list, o[x] = SL contraction of <s|Psi> with a hole at site x
    '''
    print('Compile SL_o()')
    Lx      = len(mps)
    Nb      = len(ps[0])
    LE      = env.get('LE')
    RE      = env.get('RE')
    o       = []
    for x in range(Lx):
        L   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == 0 else LE[x-1]
        R   = tensor.trivial_E(Nb, 1, mps[0].dtype) if x == Lx - 1 else RE[x+1]
        W       = tensor.slice_p(mps[x], ps[x])
        N_loc   = jax.vmap(lambda l, w, r: l @ w @ r)(L, W, R)
        hol     = jnp.einsum('il,ir->ilr', L, R)
        hol     = hol/N_loc[:,None,None]
        o.append(hol.reshape([Nb,-1]))
    return o
#------------------------------------------------------------------------------
@jax.jit
def SL_O(mps, ps, env):
    r'''
    Input:
        mps     : chain tensors
        ps      : sampled occupations
        env     : {'LE', 'RE'} contraction environments
    Return:
        O   : (Nb, Np) vectorized derivative <s|d_theta Psi>/<s|Psi>
    '''
    print('Compile SL_O()')
    o   = SL_o(mps, ps, env)
    O   = hit_O(mps, ps, o)
    return to_vec(O)
#------------------------------------------------------------------------------
@jax.jit
def apply_Od(o, ps, Y, mps):
    r'''
    compute X = Odag @ Y  #(Np,Nb) x (Nb,) -> (Np,)

    Input:
        o     : 1D-list of (Nb, l*r)
        ps    : 1D-list of (Nb,)
        Y     : (Nb,)
        mps   : 1D-list of mps tensors (for shapes)
    Return:
        X     : (Np,), parameter updates
    '''
    Lx  = len(ps)
    X   = []
    for x in range(Lx):
        ts  = []
        K   = mps[x].shape[0]
        for k in range(K):
            o2  = jnp.where(ps[x][:,None] == k, o[x], 0)
            ts.append(o2.T.conj() @ Y)
        T   = jnp.stack(ts, axis=0).reshape([-1])
        X.append(T)
    return jnp.concatenate(X)
#------------------------------------------------------------------------------
@jax.jit
def apply_O(o, ps, X, mps):
    r'''
    apply O to (Np,)

    Input:
        o     : 1D-list of (Nb, l*r)
        ps    : 1D-list of (Nb,)
        X     : (Np,)
        mps   : 1D-list of mps tensors (for shapes)
    Return:
        y     : (Nb,) = O@X
    '''
    Lx  = len(ps)
    Nb  = o[0].shape[0]
    i   = 0
    Y   = 0
    for x in range(Lx):
        shp = mps[x].shape
        dim = np.prod(shp)
        t   = X[i:i+dim].reshape(shp) #(nd, l, r)
        t   = tensor.slice_p(t, ps[x]).reshape([Nb,-1]) #(Nb, l*r)
        Y   += jnp.sum(o[x] * t, axis=1) #einsum('sa,sa->s', o[x], t)
        i   += dim
    return Y
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def SL_compress(keys, W, R, side='L'):
    r'''
    Always a normalized single-layer environment

    Input:
        keys    : batched random keys
        R       : [Nb, r] environment to contract
        W       : [Nb, l, r] sliced site tensor
        side    : contraction direction ('L' or 'R')
    Return:
        keys    : unchanged random keys
        WR      : [Nb, l] normalized environment
        nrm     : (Nb,) normalization factors
    '''
    print('Compile SL_compress()')
    assert side in ['L', 'R']

    if side == 'L':
        W   = W.transpose([0, 2, 1])

    WR  = jnp.einsum('ilr, ir->il', W, R)
    nrm = jnp.linalg.norm(WR, axis=1)
    WR  = WR/nrm[:,None]
    return keys, WR, nrm
