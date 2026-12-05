import jax
import jax.numpy as jnp
from functools import partial
import tensormc.networks.fpeps.sparse as sparse
import tensormc.networks.peps.tensor as tensor_ds

#------------------------------------------------------------------------------
def _hi_dtype(dt):
    r'''
    Accumulation dtype for strip reconstruction: float32/complex64 for single-or-lower
    precision inputs and float64/complex128 for double precision inputs.
    Input:
        dt : input tensor dtype
    Return:
        dtype : accumulation dtype
    '''
    return tensor_ds._hi_dtype(dt)
#------------------------------------------------------------------------------
def _hi_real(dt):
    r'''
    Real norm and scale dtype: float32 for single-or-lower precision inputs,
    float64 for double precision inputs.
    Input:
        dt : input tensor dtype
    Return:
        dtype : real scale dtype
    '''
    return tensor_ds._hi_real(dt)
#------------------------------------------------------------------------------
def _renorm_E(E):
    r'''
    Unit-L2 renorm of an UNBATCHED sparse env tuple E = (q, data). Only the dense `data` is
    rescaled; the parity `q` is untouched (a real +/-1 diagonal fermion sign commutes with the
    scalar, so renorm is sign-safe). Returns (E_r, s) where E_r = (q, data/s) has unit L2 and s
    is the scalar real, input-adaptive conditional norm. Linear transfers allow amplitude
    reconstruction from products of these norms. No leading batch axis is present.
    Input:
        E : unbatched charge and strip tensor
    Return:
        E_r, s : normalized charged environment and real norm
    '''
    q, data = E
    hi      = _hi_dtype(data.dtype)
    mag     = jnp.abs(data.astype(hi)).astype(_hi_real(data.dtype))
    peak    = jnp.max(mag)
    safe    = jnp.where(peak > 0, peak, jnp.ones_like(peak))
    scaled  = data.astype(hi) / safe
    norm    = jnp.sqrt(jnp.sum(jnp.abs(scaled) ** 2))
    factor  = jnp.where(norm > 0, norm, jnp.ones_like(norm))
    data_r  = (scaled / factor).astype(data.dtype)
    return (q, data_r), safe * factor
#------------------------------------------------------------------------------

r'''
BT4 with swap gates:

         | | | |
         l-w0w1r    =  l   w0  w1  r
        /|/|/|/|       |   |   |   |
      s1 / / / |       ------b'-----
        /|/|/| |
      s2 / / | |
        /|/| | |
      s3 / | | |
        /| | | |
      s4 ---b---
'''
#------------------------------------------------------------------------------
def sgn1(t, i, s):
    r'''
    Input:
        t   : jnp array (unbatched)
        i   : a leg of t
        s   : int, 0 or 1
    Return:
        t : tensor with a charge-sector sign applied to leg i
    '''
    assert t.shape[i] == 2
    idx     = [slice(None)] * t.ndim
    idx[i]  = 1
    sign    = 1 - 2 * (s % 2)
    return t.at[tuple(idx)].multiply(sign)
#------------------------------------------------------------------------------
##########################
# double MPO environment #
##########################
def bt_double_start(l, w0, w1, r):
    r'''
    unbatched. use tensordot
    Input:
        s1-s4   : gauge charge of l, w0, w1, r
        l       : (r, u)    split_shape, silenced at r
        w0, w1  : (l, r, u) split_shape, silenced at l
        r       : (l, u)    split_shape, silenced at l
    Return:
        s0', b' : gauge charge of new b, new b

                         l  w0  w1  r
         |  |  |  |      |   |   |  |
         l--w0-w1-r  =   ----b'------
    '''
    b   = sparse.tensordot(l, w0, [[0],[0]], 'B', 1)
    b   = sparse.tensordot(b, w1, [[1],[0]], 'B', 1)
    b   = sparse.tensordot(b, r, [[2],[0]], 'A', 0)
    return b
#------------------------------------------------------------------------------
def bt_double_end(b, l, w0, w1, r):
    r'''
    unbatched. use tensordot
    Input:
        b       : (l, w0, w1, r)    split_shape, silenced at l
        l       : (r, d)            split_shape, silenced at d
        w0, w1  : (l, r, d)         split_shape, silenced at d
        r       : (l, d)            split_shape, silenced at d
    Return:
        b'      : (q, number) contracted to a scalar
    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = sparse.tensordot(b, w0, [[0,3],[2,0]], 'B', 1)
    b   = sparse.tensordot(b, w1, [[0,2],[2,0]], 'B', 1)
    b   = (b[0]+r[0])%2, jnp.tensordot(b[1], r[1], [[0,1,2,3],[2,3,0,1]]) #the axes are in split_shape
    return b
#------------------------------------------------------------------------------
def bt_double_bulk(b, l, w0, w1, r):
    r'''
    unbatched. use tensordot
    Input:
        s0-s4   : gauge charge of b, l, w0, w1, r
        b       : (l, w0, w1, r)    split_shape, silenced at l
        l       : (r, d, u)         split_shape, silenced at d
        w0, w1  : (l, r, d, u)      split_shape, silenced at d
        r       : (l, d, u)         split_shape, silenced at d
    Return:
        s0', b' : gauge charge of new b, new b

    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = sparse.tensordot(b, w0, [[0,3],[2,0]], 'B', 1)
    b   = sparse.tensordot(b, w1, [[0,3],[2,0]], 'B', 1)
    b   = sparse.tensordot(b, r, [[0,3],[1,0]], 'A', 1)
    return b
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['case_'])
def BT4_boson(B, L, W0, W1, R, case_):
    r'''
    Input:
        B, L, W0, W1, R : strip and two-column row tensors
        case_ : start, end, or bulk contraction
    Return:
        B : next bottom environment without fermion signs
    '''
    if case_ == 'start':
        return bt_double_start(L, W0, W1, R)
    elif case_ == 'end':
        return bt_double_end(B, L, W0, W1, R)
    elif case_ == 'bulk':
        return bt_double_bulk(B, L, W0, W1, R)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT4_(B, L, W0, W1, R, fermion=False):
    r'''
    Input:
        B   : s, 5-leg [ul, uw0, uw1, ur]; split shape, silenced at ul
        L   : s, 4-leg [r, d, u];       split shape, silenced at d
        W0  : s, 4-leg [l, r, d, u];    split sahpe, silenced at d
        W1  : s, 5-leg [l, r, d, u];    split shape, silenced at d
        R   : s, 4-leg [l, d, u];       split shape, silenced at d
    Return:
        B'
    '''
    if B is None:
        case_ = 'start'
    elif W0[1].ndim == 6: #2x3
        case_ = 'end'
    elif W0[1].ndim == 8: #2x4
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'end']:  #non-trivial down legs of L,W0,W1,R
        s1  = L[0]
        s2  = W0[0]
        s3  = W1[0]
        s4  = R[0]
        L   = s1, sgn1(L[1], 2*1, (s2+s3+s4)%2)
        W0  = s2, sgn1(W0[1], 2*2, (s3+s4)%2)
        W1  = s3, sgn1(W1[1], 2*2, s4%2)
    return BT4_boson(B, L, W0, W1, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT4(B, L, W0, W1, R, fermion=False):
    r'''
    Input:
        B, L, W0, W1, R : bottom strip and adjacent column tensors
        fermion : whether to include swap-gate signs
    Return:
        B : next strip, reducing to one column at boundaries
    '''
    if L is None:
        return BT3(B, W0, W1, R, fermion=fermion)
    elif R is None:
        return BT3(B, L, W0, W1, fermion=fermion)
    else:
        return BT4_(B, L, W0, W1, R, fermion=fermion)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def TT4_(T, L, W0, W1, R, fermion=False):
    r'''
    Input:
        T   : s, 5-leg [ul, uw0, uw1, ur]; split shape, silenced at dl
        L   : s, 4-leg [r, d, u];       split shape, silenced at u
        W0  : s, 4-leg [l, r, d, u];    split sahpe, silenced at u
        W1  : s, 5-leg [l, r, d, u];    split shape, silenced at u
        R   : s, 4-leg [l, d, u];       split shape, silenced at u
    Return:
        T'
    '''
    if T is None:
        case_ = 'start'
    elif W0[1].ndim == 6:
        case_ = 'end'
    elif W0[1].ndim == 8:
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'start']: #non-trivial down legs of L,W0,W1,R
        s1  = L[0]
        s2  = W0[0]
        s3  = W1[0]
        s4  = R[0]
        L   = s1, sgn1(L[1], 2*1, (s2+s3+s4)%2)  #-4: d_ch leg
        W0  = s2, sgn1(W0[1], 2*2, (s3+s4)%2)
        W1  = s3, sgn1(W1[1], 2*2, s4%2)
    if case_ == 'bulk':
        L   = L[0], L[1].swapaxes(-1,-3).swapaxes(-2,-4)
        W0  = W0[0], W0[1].swapaxes(-1,-3).swapaxes(-2,-4)
        W1  = W1[0], W1[1].swapaxes(-1,-3).swapaxes(-2,-4)
        R   = R[0], R[1].swapaxes(-1,-3).swapaxes(-2,-4)
    return BT4_boson(T, L, W0, W1, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def TT4(T, L, W0, W1, R, fermion=False):
    r'''
    Input:
        T, L, W0, W1, R : top strip and adjacent column tensors
        fermion : whether to include swap-gate signs
    Return:
        T : next strip, reducing to one column at boundaries
    '''
    if L is None:
        return TT3(T, W0, W1, R, fermion=fermion)
    elif R is None:
        return TT3(T, L, W0, W1, fermion=fermion)
    else:
        return TT4_(T, L, W0, W1, R, fermion=fermion)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side', 'fermion'])
def DM_env(L, W0, W1, R, side='B', fermion=False):
    r'''
    double MPO environment builder (unbatched), renormalized per step. Each transfer step is
    renormed to unit L2 and the real scale tracked in float32 or float64. Amplitudes
    reconstruct by norm-product ratios (no logs). Unbatched analog of tensor.DM_env.
    Input:
        L, W0, W1, R : column of Z2 tensors (q, data), one per y
        side         : 'B' bottom (y ascending) or 'T' top (y descending)
        fermion      : apply swap-gate signs when True
    Return:
        env          : Ly-list; env[y] has unit L2
        nrm          : Ly-list; nrm[y] = scalar real float32/float64 product of stripped norms (true strip = env[y] * nrm[y])
    '''
    print('Compile DM_env(side={}, dtype={}, fermion={})'.format(side, W0[0][1].dtype, fermion))
    assert side == 'B' or side == 'T'
    if L is None:
        return SM_env(W0, W1, R, side=side, fermion=fermion)
    elif R is None:
        return SM_env(L, W0, W1, side=side, fermion=fermion)
    else:
        Ly      = len(W0)
        E       = None
        env     = [None] * Ly
        nrm     = [None] * Ly
        acc     = jnp.array(1.0, _hi_real(W0[0][1].dtype))          # running product of conditional norms
        ys      = range(Ly) if side == 'B' else range(Ly-1,-1,-1)
        for y in ys:
            T_func  = BT4 if side == 'B' else TT4
            E       = T_func(E, L[y], W0[y], W1[y], R[y], fermion=fermion)
            E, s    = _renorm_E(E)
            acc     = acc * s
            env[y]  = E
            nrm[y]  = acc
        return env, nrm
#------------------------------------------------------------------------------
##########################
# single MPO environment #
##########################
def bt_start(l, w, r):
    r'''
    unbatched. use tensordot
    Input:
        s1-s3   : gauge charge of l, w, r
        l       : (r, u)    split_shape, silenced at r
        w       : (l, r, u) split_shape, silenced at l
        r       : (l, u)    split_shape, silenced at l
    Return:
        s0', b' : gauge charge of new b, new b

                         l   w   r
         |  |  |         |   |   |
         l--w--r     =   ----b'---
    '''
    b   = sparse.tensordot(l, w, [[0],[0]], 'B', 1)
    b   = sparse.tensordot(b, r, [[1],[0]], 'A', 0)
    return b
#------------------------------------------------------------------------------
def bt_end(b, l, w, r):
    r'''
    unbatched. use tensordot
    Input:
        b       : (l, w, r)     split_shape, silenced at l
        l       : (r, d)        split_shape, silenced at d
        w       : (l, r, d)     split_shape, silenced at d
        r       : (l, d)        split_shape, silenced at d
    Return:
        b'      : (q, number) contracted to a scalar
    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = sparse.tensordot(b, w, [[0,2],[2,0]], 'B', 1)
    b   = (b[0]+r[0])%2, jnp.tensordot(b[1], r[1], [[0,1,2,3],[2,3,0,1]]) #in split_shape
    return b # a number
#------------------------------------------------------------------------------
def bt_bulk(b, l, w, r):
    r'''
    unbatched. use tensordot
    Input:
        s0-s3   : gauge charge of b, l, w, r
        b       : (l, w, r)     split_shape, silenced at l
        l       : (r, d, u)     split_shape, silenced at r
        w       : (l, r, d, u)  split_shape, silenced at l
        r       : (l, d, u)     split_shape, silenced at l
    Return:
        s0', b' : gauge charge of new b, new b

    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = sparse.tensordot(b, w, [[0,2],[2,0]], 'B', 1)
    b   = sparse.tensordot(b, r, [[0,2],[1,0]], 'A', 1)
    return b
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['case_'])
def BT3_boson(B, L, W, R, case_):
    r'''
    unbatched. bosonic single-MPO transfer dispatcher.
    Input:
        B, L, W, R : Z2 tensors (q, data)
        case_      : 'start', 'end' or 'bulk'
    Return:
        B'         : updated env tensor for the given case
    '''
    if case_ == 'start':
        return bt_start(L, W, R)
    elif case_ == 'end':
        return bt_end(B, L, W, R)
    elif case_ == 'bulk':
        return bt_bulk(B, L, W, R)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT3_(B, L, W, R, fermion=False):
    r'''
    Input:
        B   : s, 5-leg [l, w, r];       split shape, silenced at l
        L   : s, 4-leg [r, d, u];       split shape, silenced at r
        W   : s, 5-leg [l, r, d, u];    split shape, silenced at l
        R   : s, 4-leg [l, d, u];       split shape, silenced at l
    Return:
        B'
    '''
    if B is None:
        case_ = 'start'
    elif W[1].ndim == 6: #2x3
        case_ = 'end'
    elif W[1].ndim == 8: #2x4
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'end']:  #non-trivial down legs of L,W,W1,R
        s1  = L[0]
        s2  = W[0]
        s3  = R[0]
        L   = s1, sgn1(L[1], 2*1, (s2+s3)%2)
        W   = s2, sgn1(W[1], 2*2, s3%2)
    return BT3_boson(B, L, W, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT3(B, L, W, R, fermion=False):
    r'''
    Input:
        B, L, W, R : bottom strip and single-column row tensors
        fermion : whether to include swap-gate signs
    Return:
        B : next strip, reducing to an MPS strip at boundaries
    '''
    if L is None:
        return BM(B, W, R, fermion=fermion)
    elif R is None:
        return BM(B, L, W, fermion=fermion)
    else:
        return BT3_(B, L, W, R, fermion=fermion)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def TT3_(T, L, W, R, fermion=False):
    r'''
    Input:
        T   : s, 5-leg [l, w, r];       split shape, silenced at l
        L   : s, 4-leg [r, d, u];       split shape, silenced at r
        W   : s, 4-leg [l, r, d, u];    split sahpe, silenced at l
        R   : s, 4-leg [l, d, u];       split shape, silenced at l
    Return:
        T'
    '''
    if T is None:
        case_ = 'start'
    elif W[1].ndim == 6:
        case_ = 'end'
    elif W[1].ndim == 8:
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'start']: #non-trivial down legs of L,W,R
        s1  = L[0]
        s2  = W[0]
        s3  = R[0]
        L   = s1, sgn1(L[1], 2*1, (s2+s3)%2)  #-4: d_ch leg
        W   = s2, sgn1(W[1], 2*2, s3%2)
    if case_ == 'bulk':
        L   = L[0], L[1].swapaxes(-1,-3).swapaxes(-2,-4)
        W   = W[0], W[1].swapaxes(-1,-3).swapaxes(-2,-4)
        R   = R[0], R[1].swapaxes(-1,-3).swapaxes(-2,-4)
    return BT3_boson(T, L, W, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def TT3(T, L, W, R, fermion=False):
    r'''
    Input:
        T, L, W, R : top strip and single-column row tensors
        fermion : whether to include swap-gate signs
    Return:
        T : next strip, reducing to an MPS strip at boundaries
    '''
    if L is None:
        return TM(T, W, R, fermion=fermion)
    elif R is None:
        return TM(T, L, W, fermion=fermion)
    else:
        return TT3_(T, L, W, R, fermion=fermion)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side', 'fermion'])
def SM_env(L, W, R, side='B', fermion=False):
    r'''
    single MPO environment builder (unbatched), renormalized per step (the col=1 analog of
    DM_env). Ratio-based renorm uses unit-L2 envs and real float32/float64 scales.
    Input:
        L, W, R : column of Z2 tensors (q, data), one per y
        side    : 'B' bottom (y ascending) or 'T' top (y descending)
        fermion : apply swap-gate signs when True
    Return:
        env     : Ly-list; env[y] has unit L2
        nrm     : Ly-list; nrm[y] = scalar real float32/float64 product of stripped norms
                  (true strip = env[y] * nrm[y])
    '''
    print('Compile SM_env unbatched(side={}, dtype={}, fermion={})'.format(side, W[0][1].dtype, fermion))
    assert side == 'B' or side == 'T'
    Ly      = len(W)
    E       = None
    env     = [None] * Ly
    nrm     = [None] * Ly
    acc     = jnp.array(1.0, _hi_real(W[0][1].dtype))              # running product of conditional norms
    ys      = range(Ly) if side == 'B' else range(Ly-1,-1,-1)
    for y in ys:
        T_func  = BT3 if side == 'B' else TT3
        E       = T_func(E, L[y], W[y], R[y], fermion=fermion)
        E, s    = _renorm_E(E)
        acc     = acc * s
        env[y]  = E
        nrm[y]  = acc
    return env, nrm
#------------------------------------------------------------------------------
###################
# MPS environment #
###################
#BM: Bottom MPS environment
#------------------------------------------------------------------------------
def bm_start(l, r):
    r'''
    unbatched. use tensordot
    Input:
        s1-s3   : gauge charge of l, w, r
        l       : (r, u)    split_shape, silenced at r
        r       : (l, u)    split_shape, silenced at l
    Return:
        s0', b' : gauge charge of new b, new b

                      l   w
         |  |         |   |
         l--r     =   --b--
    '''
    b   = sparse.tensordot(l, r, [[0],[0]], 'A', 1)
    return b
#------------------------------------------------------------------------------
def bm_end(b, l, r):
    r'''
    unbatched. use tensordot
    Input:
        b       : (l, r)    split_shape, silenced at l
        l       : (r, d)    split_shape, silenced at d
        r       : (l, d)    split_shape, silenced at d
    Return:
        b'      : (q, number) contracted to a scalar
    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = (b[0]+r[0])%2, jnp.tensordot(b[1], r[1], [[0,1,2,3],[2,3,0,1]]) #in split_shape
    return b # a number
#------------------------------------------------------------------------------
def bm_bulk(b, l, r):
    r'''
    unbatched. use tensordot
    Input:
        s0-s1   : gauge charge of b, l, r
        b       : (l, r)        split_shape, silenced at l
        l       : (r, d, u)     split_shape, silenced at r
        r       : (l, d, u)     split_shape, silenced at l
    Return:
        s0', b' : gauge charge of new b, new b

    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = sparse.tensordot(b, r, [[0,1],[1,0]], 'A', 2)
    return b
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['case_'])
def BM_boson(B, L, R, case_):
    r'''
    Input:
        B, L, R : MPS strip and environment row tensors
        case_ : start, end, or bulk contraction
    Return:
        B : next MPS strip without fermion signs
    '''
    if case_ == 'start':
        return bm_start(L, R)
    elif case_ == 'end':
        return bm_end(B, L, R)
    elif case_ == 'bulk':
        return bm_bulk(B, L, R)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BM(B, L, R, fermion=False):
    r'''
    unbatched

    Input:
        B   : s, 3-leg [l, r];      split shape, silenced at l
        L   : s, 4-leg [r, d, u];   split shape, silenced at r
        R   : s, 4-leg [l, d, u];   split shape, silenced at l
    Return:
        B'
    '''
    if B is None:
        case_ = 'start'
    elif L[1].ndim == 4: #2x2
        case_ = 'end'
    elif L[1].ndim == 6: #2x3
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'end']:  #non-trivial down legs of L,W,W1,R
        s1  = L[0]
        s2  = R[0]
        L   = s1, sgn1(L[1], 2*1, s2%2)
    return BM_boson(B, L, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def TM(T, L, R, fermion=False):
    r'''
    Input:
        T   : s, 3-leg [l, r];      split shape, silenced at l
        L   : s, 4-leg [r, d, u];   split shape, silenced at r
        R   : s, 4-leg [l, d, u];   split shape, silenced at l
    Return:
        T'
    '''
    if T is None:
        case_ = 'start'
    elif L[1].ndim == 4:
        case_ = 'end'
    elif L[1].ndim == 6:
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'start']: #non-trivial down legs of L,W,R
        s1  = L[0]
        s2  = R[0]
        L   = s1, sgn1(L[1], 2*1, s2%2)  #-4: d_ch leg
    if case_ == 'bulk':
        L   = L[0], L[1].swapaxes(-1,-3).swapaxes(-2,-4)
        R   = R[0], R[1].swapaxes(-1,-3).swapaxes(-2,-4)
    return BM_boson(T, L, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side', 'fermion'])
def ZM_env(L, R, side='B', fermion=False):
    r'''
    Zero MPO environment builder (unbatched), renormalized per step. Same ratio-based renorm
    as DM_env/SM_env.
    Input:
        L, R    : column of Z2 tensors (q, data), one per y
        side    : 'B' bottom (y ascending) or 'T' top (y descending)
        fermion : apply swap-gate signs when True
    Return:
        env     : Ly-list; env[y] has unit L2
        nrm     : Ly-list; nrm[y] = scalar real float32/float64 product of stripped norms
                  (true strip = env[y] * nrm[y])
    '''
    #print('Compile ZM_env(side={}, dtype={}, fermion={})'.format(side, L[0][1].dtype, fermion))
    print('Compile ZM_env(side={}, fermion={})'.format(side, fermion))
    assert side == 'B' or side == 'T'
    Ly      = len(L)
    E       = None
    env     = [None] * Ly
    nrm     = [None] * Ly
    acc     = jnp.array(1.0, _hi_real(L[0][1].dtype))              # running product of conditional norms
    ys      = range(Ly) if side == 'B' else range(Ly-1,-1,-1)
    for y in ys:
        T_func  = BM if side == 'B' else TM
        E       = T_func(E, L[y], R[y], fermion=fermion)
        E, s    = _renorm_E(E)
        acc     = acc * s
        env[y]  = E
        nrm[y]  = acc
    return env, nrm

