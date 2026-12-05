import jax
import jax.numpy as jnp
from functools import partial
import tensormc.networks.fpeps.sparse as sparse
import tensormc.networks.peps.tensor as tensor_ds


#SAMPLE INDEX IS THE FIRST INDEX!!!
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
    Per-sample unit-L2 renorm of a sparse env tuple E = (q, data), data of shape (Nb, ...).
    Only the dense `data` is rescaled; the parity `q` is untouched (a real +/-1 diagonal
    fermion sign commutes with the scalar, so renorm is sign-safe). Returns (E_r, s) where
    E_r = (q, data/s) retains the input dtype and s is the (Nb,) real, input-adaptive
    conditional norm. Linear transfers allow reconstruction from products of these norms.
    Input:
        E : batched charge and strip tensor
    Return:
        E_r, s : normalized charged environment and per-sample scale
    '''
    q, data = E
    hi      = _hi_dtype(data.dtype)
    ax      = tuple(range(1, data.ndim))
    shape   = (data.shape[0],) + (1,) * (data.ndim - 1)
    mag     = jnp.abs(data.astype(hi)).astype(_hi_real(data.dtype))
    peak    = jnp.max(mag, axis=ax)
    safe    = jnp.where(peak > 0, peak, jnp.ones_like(peak))
    scaled  = data.astype(hi) / safe.reshape(shape)
    norm    = jnp.sqrt(jnp.sum(jnp.abs(scaled) ** 2, axis=ax))
    factor  = jnp.where(norm > 0, norm, jnp.ones_like(norm))
    data_r  = (scaled / factor.reshape(shape)).astype(data.dtype)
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
    Swap-gate sign on one leg of a split-shape tensor: multiply the odd charge sector (index 1) of
    leg i by (-1)**s.
    Input:
        t       : unbatched tensor in split shape
        i       : charge leg of t (dimension 2)
        s       : parity, 0 or 1
    Return:
        t       : tensor with the odd sector of leg i multiplied by (-1)**s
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
    First row of a two-column bottom strip. Unbatched.
                         l  w0  w1  r
         |  |  |  |      |   |   |  |
         l--w0-w1-r  =   ----b'------
    Input:
        l       : (q, (r, u))        split shape, silenced at r
        w0, w1  : (q, (l, r, u))     split shape, silenced at l
        r       : (q, (l, u))        split shape, silenced at l
    Return:
        b'      : (q, (l, w0, w1, r)) bottom strip, silenced at l
    '''
    b   = sparse.tensordot(l, w0, [[0],[0]], 'B', 1)
    b   = sparse.tensordot(b, w1, [[1],[0]], 'B', 1)
    b   = sparse.tensordot(b, r, [[2],[0]], 'A', 0)
    return b
#------------------------------------------------------------------------------
def bt_double_end(b, l, w0, w1, r):
    r'''
    Last row of a two-column bottom strip, closing it into a scalar. Unbatched.
    Input:
        b       : (q, (l, w0, w1, r)) bottom strip
        l, w0, w1, r : (q, data) tensors of the top row (no up leg)
    Return:
        amp     : (q, scalar) contracted strip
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
    Advance a two-column bottom strip through one bulk row. Unbatched.
    Input:
        b       : (q, (l, w0, w1, r))    split shape, silenced at l
        l       : (q, (r, d, u))         split shape, silenced at d
        w0, w1  : (q, (l, r, d, u))      split shape, silenced at d
        r       : (q, (l, d, u))         split shape, silenced at d
    Return:
        b'      : (q, (l, w0, w1, r))    bottom strip above the row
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
    Batched two-column bottom-strip step without swap-gate signs.
    Input:
        B, L, W0, W1, R : batched strip and row tensors
        case_   : static 'start', 'end', or 'bulk'
    Return:
        B'      : next strip (start/bulk) or scalar amplitude (end)
    '''
    if case_ == 'start':
        return jax.vmap(bt_double_start)(L, W0, W1, R)
    elif case_ == 'end':
        return jax.vmap(bt_double_end)(B, L, W0, W1, R)
    elif case_ == 'bulk':
        return jax.vmap(bt_double_bulk)(B, L, W0, W1, R)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT4_(B, L, W0, W1, R, fermion=False):
    r'''
    Two-column bottom-strip step with optional swap-gate signs on the down legs.
    Input:
        B       : (q, [Nb, l, w0, w1, r]) split shape, silenced at l; None for the first row
        L       : (q, [Nb, r, d, u])      split shape, silenced at d
        W0, W1  : (q, [Nb, l, r, d, u])   split shape, silenced at d
        R       : (q, [Nb, l, d, u])      split shape, silenced at d
        fermion : swap-gate flag
    Return:
        B'      : next strip, or (q, (Nb,)) amplitude after the last row
    '''
    if B is None:
        case_ = 'start'
    elif W0[1].ndim == 7: #1+2x3
        case_ = 'end'
    elif W0[1].ndim == 9: #1+2x4
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'end']:  #non-trivial down legs of L,W0,W1,R
        s1  = L[0]
        s2  = W0[0]
        s3  = W1[0]
        s4  = R[0]
        L   = s1, jax.vmap(sgn1, (0,None,0))(L[1], 2*1, (s2+s3+s4)%2)
        W0  = s2, jax.vmap(sgn1, (0,None,0))(W0[1], 2*2, (s3+s4)%2)
        W1  = s3, jax.vmap(sgn1, (0,None,0))(W1[1], 2*2, s4%2)
    return BT4_boson(B, L, W0, W1, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT4(B, L, W0, W1, R, fermion=False):
    r'''
    Two-column bottom-strip step; with no left (right) environment it reduces to the
    single-column BT3 with W0 (W1) playing the environment.
    Input:
        B, L, W0, W1, R : bottom strip and row tensors; L or R may be None at the lattice edge
        fermion : swap-gate flag
    Return:
        B'      : next strip, or amplitude after the last row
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
    Two-column top-strip step with optional swap-gate signs; reuses the bottom-strip contractions
    on the vertically flipped row.
    Input:
        T       : (q, [Nb, l, w0, w1, r]) split shape, silenced at l; None for the first row
        L       : (q, [Nb, r, d, u])      split shape, silenced at u
        W0, W1  : (q, [Nb, l, r, d, u])   split shape, silenced at u
        R       : (q, [Nb, l, d, u])      split shape, silenced at u
        fermion : swap-gate flag
    Return:
        T'      : next strip, or (q, (Nb,)) amplitude after the last row
    '''
    if T is None:
        case_ = 'start'
    elif W0[1].ndim == 7:
        case_ = 'end'
    elif W0[1].ndim == 9:
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'start']: #non-trivial down legs of L,W0,W1,R
        s1  = L[0]
        s2  = W0[0]
        s3  = W1[0]
        s4  = R[0]
        L   = s1, jax.vmap(sgn1, (0,None,0))(L[1], 2*1, (s2+s3+s4)%2)  #-4: d_ch leg
        W0  = s2, jax.vmap(sgn1, (0,None,0))(W0[1], 2*2, (s3+s4)%2)
        W1  = s3, jax.vmap(sgn1, (0,None,0))(W1[1], 2*2, s4%2)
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
    Two-column top-strip step; with no left (right) environment it reduces to the single-column
    TT3 with W0 (W1) playing the environment.
    Input:
        T, L, W0, W1, R : top strip and row tensors; L or R may be None at the lattice edge
        fermion : swap-gate flag
    Return:
        T'      : next strip, or amplitude after the last row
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
    Two-column strip environments, normalized after every row. The true strip is env[y] * nrm[y];
    env[y] keeps the input dtype and nrm[y] is real (see _hi_real). With L or R None, falls back to
    SM_env.
    Input:
        L       : left column environment (Ly-list of (q, data)), or None
        W0, W1  : the two sliced columns (Ly-lists of (q, data))
        R       : right column environment, or None
        side    : 'B' contracts bottom to top, 'T' top to bottom
        fermion : swap-gate flag
    Return:
        env     : Ly-list of unit strips; env[y] includes row y, and the last one is (q, (Nb,))
        nrm     : Ly-list of (Nb,) cumulative scales
    '''
    print('Compile DM_env(side={}, dtype={}, fermion={})'.format(side, W0[0][1].dtype, fermion))
    assert side == 'B' or side == 'T'
    if L is None:
        return SM_env(W0, W1, R, side=side, fermion=fermion)
    elif R is None:
        return SM_env(L, W0, W1, side=side, fermion=fermion)
    else:
        Ly      = len(W0)
        Nb      = W0[0][0].shape[0]
        E       = None
        env     = [None] * Ly
        nrm     = [None] * Ly
        acc     = jnp.ones([Nb], _hi_real(W0[0][1].dtype))          # running product of conditional norms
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
    First row of a single-column bottom strip. Unbatched.
                         l   w   r
         |  |  |         |   |   |
         l--w--r     =   ----b'---
    Input:
        l       : (q, (r, u))        split shape, silenced at r
        w       : (q, (l, r, u))     split shape, silenced at l
        r       : (q, (l, u))        split shape, silenced at l
    Return:
        b'      : (q, (l, w, r))     bottom strip, silenced at l
    '''
    b   = sparse.tensordot(l, w, [[0],[0]], 'B', 1)
    b   = sparse.tensordot(b, r, [[1],[0]], 'A', 0)
    return b
#------------------------------------------------------------------------------
def bt_end(b, l, w, r):
    r'''
    Last row of a single-column bottom strip, closing it into a scalar. Unbatched.
    Input:
        b       : (q, (l, w, r)) bottom strip
        l, w, r : (q, data) tensors of the top row (no up leg)
    Return:
        amp     : (q, scalar) contracted strip
    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = sparse.tensordot(b, w, [[0,2],[2,0]], 'B', 1)
    b   = (b[0]+r[0])%2, jnp.tensordot(b[1], r[1], [[0,1,2,3],[2,3,0,1]]) #in split_shape
    return b # a number
#------------------------------------------------------------------------------
def bt_bulk(b, l, w, r):
    r'''
    Advance a single-column bottom strip through one bulk row. Unbatched.
    Input:
        b       : (q, (l, w, r))     split shape, silenced at l
        l       : (q, (r, d, u))     split shape, silenced at r
        w       : (q, (l, r, d, u))  split shape, silenced at l
        r       : (q, (l, d, u))     split shape, silenced at l
    Return:
        b'      : (q, (l, w, r))     bottom strip above the row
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
    Batched single-column bottom-strip step without swap-gate signs.
    Input:
        B, L, W, R : batched strip and row tensors
        case_   : static 'start', 'end', or 'bulk'
    Return:
        B'      : next strip (start/bulk) or scalar amplitude (end)
    '''
    if case_ == 'start':
        return jax.vmap(bt_start)(L, W, R)
    elif case_ == 'end':
        return jax.vmap(bt_end)(B, L, W, R)
    elif case_ == 'bulk':
        return jax.vmap(bt_bulk)(B, L, W, R)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT3_(B, L, W, R, fermion=False):
    r'''
    Single-column bottom-strip step with optional swap-gate signs on the down legs.
    Input:
        B       : (q, [Nb, l, w, r])      split shape, silenced at l; None for the first row
        L       : (q, [Nb, r, d, u])      split shape, silenced at r
        W       : (q, [Nb, l, r, d, u])   split shape, silenced at l
        R       : (q, [Nb, l, d, u])      split shape, silenced at l
        fermion : swap-gate flag
    Return:
        B'      : next strip, or (q, (Nb,)) amplitude after the last row
    '''
    if B is None:
        case_ = 'start'
    elif W[1].ndim == 7: #1+2x3
        case_ = 'end'
    elif W[1].ndim == 9: #1+2x4
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'end']:  #non-trivial down legs of L,W,W1,R
        s1  = L[0]
        s2  = W[0]
        s3  = R[0]
        L   = s1, jax.vmap(sgn1, (0,None,0))(L[1], 2*1, (s2+s3)%2)
        W   = s2, jax.vmap(sgn1, (0,None,0))(W[1], 2*2, s3%2)
    return BT3_boson(B, L, W, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BT3(B, L, W, R, fermion=False):
    r'''
    Single-column bottom-strip step; with no left (right) environment it reduces to the
    zero-column BM with W playing the environment.
    Input:
        B, L, W, R : bottom strip and row tensors; L or R may be None at the lattice edge
        fermion : swap-gate flag
    Return:
        B'      : next strip, or amplitude after the last row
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
    Single-column top-strip step with optional swap-gate signs; reuses the bottom-strip
    contractions on the vertically flipped row.
    Input:
        T       : (q, [Nb, l, w, r])      split shape, silenced at l; None for the first row
        L       : (q, [Nb, r, d, u])      split shape, silenced at r
        W       : (q, [Nb, l, r, d, u])   split shape, silenced at l
        R       : (q, [Nb, l, d, u])      split shape, silenced at l
        fermion : swap-gate flag
    Return:
        T'      : next strip, or (q, (Nb,)) amplitude after the last row
    '''
    if T is None:
        case_ = 'start'
    elif W[1].ndim == 7:
        case_ = 'end'
    elif W[1].ndim == 9:
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'start']: #non-trivial down legs of L,W,R
        s1  = L[0]
        s2  = W[0]
        s3  = R[0]
        L   = s1, jax.vmap(sgn1, (0,None,0))(L[1], 2*1, (s2+s3)%2)  #-4: d_ch leg
        W   = s2, jax.vmap(sgn1, (0,None,0))(W[1], 2*2, s3%2)
    if case_ == 'bulk':
        L   = L[0], L[1].swapaxes(-1,-3).swapaxes(-2,-4)
        W   = W[0], W[1].swapaxes(-1,-3).swapaxes(-2,-4)
        R   = R[0], R[1].swapaxes(-1,-3).swapaxes(-2,-4)
    return BT3_boson(T, L, W, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def TT3(T, L, W, R, fermion=False):
    r'''
    Single-column top-strip step; with no left (right) environment it reduces to the zero-column
    TM with W playing the environment.
    Input:
        T, L, W, R : top strip and row tensors; L or R may be None at the lattice edge
        fermion : swap-gate flag
    Return:
        T'      : next strip, or amplitude after the last row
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
    Single-column strip environments, normalized after every row. The true strip is
    env[y] * nrm[y]; env[y] keeps the input dtype and nrm[y] is real (see _hi_real). With L or R
    None, falls back to ZM_env.
    Input:
        L       : left column environment (Ly-list of (q, data)), or None
        W       : sliced column (Ly-list of (q, data))
        R       : right column environment, or None
        side    : 'B' contracts bottom to top, 'T' top to bottom
        fermion : swap-gate flag
    Return:
        env     : Ly-list of unit strips; env[y] includes row y, and the last one is (q, (Nb,))
        nrm     : Ly-list of (Nb,) cumulative scales
    '''
    print('Compile SM_env(side={}, dtype={}, fermion={})'.format(side, W[0][1].dtype, fermion))
    assert side == 'B' or side == 'T'
    if L is None:
        return ZM_env(W, R, side=side, fermion=fermion)
    elif R is None:
        return ZM_env(L, W, side=side, fermion=fermion)
    else:
        Ly      = len(W)
        Nb      = W[0][0].shape[0]
        E       = None
        env     = [None] * Ly
        nrm     = [None] * Ly
        acc     = jnp.ones([Nb], _hi_real(W[0][1].dtype))          # running product of conditional norms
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
    First row of a zero-column bottom strip. Unbatched.
                      l   r
         |  |         |   |
         l--r     =   --b--
    Input:
        l       : (q, (r, u))        split shape, silenced at r
        r       : (q, (l, u))        split shape, silenced at l
    Return:
        b'      : (q, (l, r))        bottom strip
    '''
    b   = sparse.tensordot(l, r, [[0],[0]], 'A', 1)
    return b
#------------------------------------------------------------------------------
def bm_end(b, l, r):
    r'''
    Last row of a zero-column bottom strip, closing it into a scalar. Unbatched.
    Input:
        b       : (q, (l, r)) bottom strip
        l, r    : (q, data) tensors of the top row (no up leg)
    Return:
        amp     : (q, scalar) contracted strip
    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = (b[0]+r[0])%2, jnp.tensordot(b[1], r[1], [[0,1,2,3],[2,3,0,1]]) #in split_shape
    return b # a number
#------------------------------------------------------------------------------
def bm_bulk(b, l, r):
    r'''
    Advance a zero-column bottom strip through one bulk row. Unbatched.
    Input:
        b       : (q, (l, r))        split shape, silenced at l
        l       : (q, (r, d, u))     split shape, silenced at r
        r       : (q, (l, d, u))     split shape, silenced at l
    Return:
        b'      : (q, (l, r))        bottom strip above the row
    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 0)
    b   = sparse.tensordot(b, r, [[0,1],[1,0]], 'A', 2)
    return b
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['case_'])
def BM_boson(B, L, R, case_):
    r'''
    Batched zero-column bottom-strip step without swap-gate signs.
    Input:
        B, L, R : batched strip and row tensors
        case_   : static 'start', 'end', or 'bulk'
    Return:
        B'      : next strip (start/bulk) or scalar amplitude (end)
    '''
    if case_ == 'start':
        return jax.vmap(bm_start)(L, R)
    elif case_ == 'end':
        return jax.vmap(bm_end)(B, L, R)
    elif case_ == 'bulk':
        return jax.vmap(bm_bulk)(B, L, R)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def BM(B, L, R, fermion=False):
    r'''
    Zero-column bottom-strip step (no PEPS column between L and R) with optional swap-gate signs.
    Input:
        B       : (q, [Nb, l, r])         split shape, silenced at l; None for the first row
        L       : (q, [Nb, r, d, u])      split shape, silenced at r
        R       : (q, [Nb, l, d, u])      split shape, silenced at l
        fermion : swap-gate flag
    Return:
        B'      : next strip, or (q, (Nb,)) amplitude after the last row
    '''
    if B is None:
        case_ = 'start'
    elif L[1].ndim == 5: #1+2x2
        case_ = 'end'
    elif L[1].ndim == 7: #1+2x3
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'end']:  #non-trivial down legs of L,W,W1,R
        s1  = L[0]
        s2  = R[0]
        L   = s1, jax.vmap(sgn1, (0,None,0))(L[1], 2*1, s2%2)
    return BM_boson(B, L, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def TM(T, L, R, fermion=False):
    r'''
    Zero-column top-strip step with optional swap-gate signs; reuses the bottom-strip contractions
    on the vertically flipped row.
    Input:
        T       : (q, [Nb, l, r])         split shape, silenced at l; None for the first row
        L       : (q, [Nb, r, d, u])      split shape, silenced at r
        R       : (q, [Nb, l, d, u])      split shape, silenced at l
        fermion : swap-gate flag
    Return:
        T'      : next strip, or (q, (Nb,)) amplitude after the last row
    '''
    if T is None:
        case_ = 'start'
    elif L[1].ndim == 5:
        case_ = 'end'
    elif L[1].ndim == 7:
        case_ = 'bulk'
    else:
        raise ValueError

    if fermion and case_ in ['bulk', 'start']: #non-trivial down legs of L,W,R
        s1  = L[0]
        s2  = R[0]
        L   = s1, jax.vmap(sgn1, (0,None,0))(L[1], 2*1, s2%2)  #-4: d_ch leg
    if case_ == 'bulk':
        L   = L[0], L[1].swapaxes(-1,-3).swapaxes(-2,-4)
        R   = R[0], R[1].swapaxes(-1,-3).swapaxes(-2,-4)
    return BM_boson(T, L, R, case_)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side', 'fermion'])
def ZM_env(L, R, side='B', fermion=False):
    r'''
    Zero-column strip environments of <L|R>, normalized after every row (see SM_env).
    Input:
        L, R    : left and right column environments (Ly-lists of (q, data))
        side    : 'B' contracts bottom to top, 'T' top to bottom
        fermion : swap-gate flag
    Return:
        env     : Ly-list of unit strips; env[y] includes row y, and the last one is (q, (Nb,))
        nrm     : Ly-list of (Nb,) cumulative scales
    '''
    print('Compile ZM_env(side={}, fermion={})'.format(side, fermion))
    assert side == 'B' or side == 'T'
    Ly      = len(L)
    Nb      = L[0][0].shape[0]
    E       = None
    env     = [None] * Ly
    nrm     = [None] * Ly
    acc     = jnp.ones([Nb], _hi_real(L[0][1].dtype))          # running product of conditional norms
    ys      = range(Ly) if side == 'B' else range(Ly-1,-1,-1)
    for y in ys:
        T_func  = BM if side == 'B' else TM
        E       = T_func(E, L[y], R[y], fermion=fermion)
        E, s    = _renorm_E(E)
        acc     = acc * s
        env[y]  = E
        nrm[y]  = acc
    return env, nrm
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def ZM_amp(L, R, fermion=False):
    r'''
    Zero-column amplitude <L|R>, normalized after every row.
    Input:
        L, R    : left and right column environments (Ly-lists of (q, data))
        fermion : swap-gate flag
    Return:
        amp     : (Nb,) amplitude in _hi_dtype, charge dropped
    '''
    print('Compile ZM_amp(fermion={})'.format(fermion))
    Ly      = len(L)
    Nb      = L[0][0].shape[0]
    E       = None
    scale   = jnp.ones([Nb], _hi_real(L[0][1].dtype))
    for y in range(Ly):
        E       = BM(E, L[y], R[y], fermion=fermion)
        E, s    = _renorm_E(E)
        scale   = scale * s
    return E[1] * scale.astype(_hi_dtype(E[1].dtype))  #drop charge; fold scale back in
#------------------------------------------------------------------------------
####################
# slicing business #
####################
def slice_p(T, s):#, qT=0):
    r'''
    Slice the physical leg of an unbatched fPEPS tensor at each sample and convert it to the thin
    split form.
    Input:
        T       : (q, T) unbatched tensor; T is (p, l, r, d, u), fat, bunch shape
        s       : (Nb,) physical indices
    Return:
        Ts      : (q, data) batched thin tensor in split shape, silenced at z = 0;
                  q = (s + q_T) % 2
    '''
    Nb  = s.shape[0]
    qT, T = T
    T   = jnp.take(T, s, axis=0)  #unbatched T--> batched T
    T   = T.reshape((Nb,) + tuple(d for d in T.shape[1:] if d != 1))
    z   = 0
    q   = (s+qT)%2
    T   = jax.vmap(sparse.slice_fat, (0,None,None))((q, T), z, 'split')
    return T
#------------------------------------------------------------------------------
def hit_p(p, o, shp):
    r'''
    Place a thin hole on its sampled physical index and flatten it to the parameter vector of
    one site.
    Input:
        p       : (Nb,) physical indices
        o       : (q, T) batched thin hole in split shape, silenced at z = 0
        shp     : shape (p, l, r, d, u) of the site tensor
    Return:
        O       : (Nb, np) thin log-derivative of the site, z = 0
    '''
    z   = 0
    Nb  = p.shape[0]

    q,T = sparse.fill_thin_batch(o, z, out='bunch', in_='split')
    T   = T.reshape((Nb,) + shp[1:]) #add trivial axis -> (Nb,l,r,d,u)
    T   = tensor_ds.put_data(p, T, nd=shp[0])
    assert T.shape[1] == shp[0]
    O   = []
    Q   = (q+p)%2  #should be the same for all batch
    for k in range(T.shape[1]): #also works for spinful
        t   = (Q+k)%2, T[:,k,...].squeeze()
        _,t = sparse.slice_fat_batch(t, 0) #z = 0
        O.append(jnp.reshape(t, (Nb, -1)))
    return jnp.concatenate(O, axis=1) #(Nb,np)
#------------------------------------------------------------------------------
############
# log hole #
############
def mhole_bulk(l, r, b, t):
    r'''
    Hole of a site with all four environments (0 < x < Lx-1, 0 < y < Ly-1). Unbatched.
    Input:
        l, r, b, t : left, right, bottom, and top environments
    Return:
        hole    : (q, data) thin hole (l, r, d, u)
    '''
    l   = sparse.re_silence(l, 0, 2)
    r   = sparse.re_silence(r, 0, 1)
    b   = sparse.re_silence(b, 0, 2)

    lt  = sparse.tensordot(l, t, [[2],[0]], 'B', 2)
    rb  = sparse.tensordot(r, b, [[1],[2]], 'A', 2)
    res = sparse.tensordot(lt, rb, [[1,3],[2,1]], 'A', 0)
    return res[0], res[1].transpose([0,1,4,5,6,7,2,3])
#------------------------------------------------------------------------------
def mhole_top(l, r, b):
    r'''
    Hole of a site with left and right environments and one vertical strip (0 < x < Lx-1, y on
    the top or bottom edge). Unbatched.
    Input:
        l, r    : left and right environments
        b       : bottom or top strip
    Return:
        hole    : (q, data) thin hole
    '''
    l   = sparse.re_silence(l, 0, 1)
    r   = sparse.re_silence(r, 0, 1)

    bl  = sparse.tensordot(b, l, [[0],[1]], 'A', 2)
    res = sparse.tensordot(bl, r, [[1],[1]], 'A', 2)
    return res[0], res[1].transpose([2,3,4,5,0,1])
#------------------------------------------------------------------------------
def make_mhole(L, R, B, T):
    r'''
    Holes of a middle column (0 < x < Lx-1). Batched.
    Input:
        L, R    : left and right environments at the row
        B, T    : bottom and top strips, None at the bottom or top edge
    Return:
        holes   : (q, data) batched thin holes
    '''
    assert L is not None and R is not None
    if B is None:
        return jax.vmap(mhole_top)(L, R, T)
    elif T is None:
        return jax.vmap(mhole_top)(L, R, B)
    else:
        return jax.vmap(mhole_bulk)(L, R, B, T)
#------------------------------------------------------------------------------
#  def make_hole_bottom(sl, sr, st, l, r, t):
#      r'''
#      completely the same as make_hole_top
#      '''
#      l   = sparse.re_silence(l, sl, 0, 1)
#      r   = sparse.re_silence(r, sr, 0, 1)
#
#      tl, _ = sparse.tensordot(t, l, [[0],[1]], st, sl, 2, 'A')
#      res, _ = sparse.tensordot(tl, r, [[1],[1]], (st+sl)%2, sr, 2, 'A')
#      return
#------------------------------------------------------------------------------
def rhole_bulk(l, b, t):
    r'''
    Hole of a right-edge site (x = Lx-1) with bottom and top strips. Unbatched.
    Input:
        l       : left environment
        b, t    : bottom and top strips
    Return:
        hole    : (q, data) thin hole
    '''
    l   = sparse.re_silence(l, 0, 1)
    b   = sparse.tensordot(b, l, [[0],[1]], 'B', 2)
    b   = sparse.tensordot(b, t, [[2],[0]], 'A', 1)
    return b[0], b[1].transpose([2,3,0,1,4,5])
#------------------------------------------------------------------------------
def rhole_top(l, b):
    r'''
    Hole of a right-edge corner site (x = Lx-1, y on the top or bottom edge). Unbatched.
    Input:
        l       : left environment
        b       : bottom or top strip
    Return:
        hole    : (q, data) thin hole
    '''
    l   = sparse.re_silence(l, 0, 1)
    l   = sparse.tensordot(l, b, [[1],[0]], 'A', 0)
    return l
#------------------------------------------------------------------------------
def make_rhole(L, B, T):
    r'''
    Holes of the right edge column (x = Lx-1). Batched.
    Input:
        L       : left environment at the row
        B, T    : bottom and top strips, None at the bottom or top edge
    Return:
        holes   : (q, data) batched thin holes
    '''
    if B is None:
        return jax.vmap(rhole_top)(L, T)
    elif T is None:
        return jax.vmap(rhole_top)(L, B)
    else:
        return jax.vmap(rhole_bulk)(L, B, T)
#------------------------------------------------------------------------------
def make_lhole(R, B, T):
    r'''
    Holes of the left edge column (x = 0), computed as right-edge holes of the mirrored strips.
    Batched.
    Input:
        R       : right environment at the row
        B, T    : bottom and top strips, None at the bottom or top edge
    Return:
        holes   : (q, data) batched thin holes
    '''
    if B is not None:
        B   = jax.vmap(sparse.re_silence, (0,None,None))(B, 0, 1)
        B   = B[0], B[1].transpose([0,3,4,1,2])
    if T is not None:
        T   = jax.vmap(sparse.re_silence, (0,None,None))(T, 0, 1)
        T   = T[0], T[1].transpose([0,3,4,1,2])
    return make_rhole(R, B, T)
#------------------------------------------------------------------------------
def hole_row(l, r, b, t, w, N_loc, sB, sT, nrm_full, fermion=False, y=0):
    r'''
    Hole at one row, d<s|Psi>/dA / <s|Psi>, from unit environments and their scales. Shared by
    get_loghole and the sl_o path of batch.coupling_hopping_v, so both give the same holes.
    Input:
        l, r    : L[y] and R[y], or None at the left or right lattice edge
        b, t    : unit bottom strip below row y and unit top strip above row y, or None at the edge
        w       : W[y], the sliced tensor at row y; its charge enters the swap-gate signs
        N_loc   : (Nb,) unit full-strip amplitude
        sB, sT  : (Nb,) scales of b and t
        nrm_full : (Nb,) scale of the full strip
        fermion : swap-gate flag
        y       : row index; swap signs apply only for y > 0
    Return:
        G       : (q, data) thin hole times sB * sT / nrm_full / N_loc
    '''
    if l is None:
        G   = make_lhole(r, b, t)
        if fermion and y > 0:
            s3  = r[0]
            G   = G[0], jax.vmap(sgn1, (0,None,0))(G[1], 2*1, s3%2)
    elif r is None:
        if fermion and y > 0:
            s2  = w[0]
            l   = l[0], jax.vmap(sgn1, (0,None,0))(l[1], 2*1, s2%2)
        G   = make_rhole(l, b, t)
    else:
        if fermion and y > 0:
            s2  = w[0]
            s3  = r[0]
            l   = l[0], jax.vmap(sgn1, (0,None,0))(l[1], 2*1, (s2+s3)%2)
            b   = b[0], jax.vmap(sgn1, (0,None,0))(b[1], 2*1, s3%2)
        G   = make_mhole(l, r, b, t)  #gradient
    # scale-aware hole: b/t are unit-renormed (true scale sB/sT); the full strip scale is
    # nrm_full, so G_true/N_loc_true = (G_unit/N_loc_unit) * (sB*sT/nrm_full). input-adaptive real ratio.
    corr = (sB * sT / nrm_full).astype(_hi_dtype(G[1].dtype))
    G    = G[0], jax.vmap(lambda g, n, c: g / n * c)(G[1], N_loc, corr)
    return G
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['fermion'])
def get_loghole(L, W, R, fermion=False):
    r'''
    Holes of one column, d<s|Psi>/dA[y] / <s|Psi> for every row y (see hole_row).
    Input:
        L       : left environment (Ly-list of (q, data)), or None at x = 0
        W       : sliced column (Ly-list of (q, data)), thin split, silenced at z = 0
        R       : right environment, or None at x = Lx-1
        fermion : swap-gate flag
    Return:
        holes   : Ly-list of (q, data) thin holes (Nb, l, r, d, u)
    '''
    Ly  = len(W)
    Nb  = W[0][0].shape[0]

    BE, nrm_B = SM_env(L, W, R, side='B', fermion=fermion) #Bottom env (unit) + input-adaptive real scales
    TE, nrm_T = SM_env(L, W, R, side='T', fermion=fermion) #Top env
    N_loc    = TE[0][1]                                    # unit-scale strip amplitude
    nrm_full = nrm_T[0]                                    # input-adaptive real full top scale product
    holes    = []

    assert N_loc.shape == (Nb,)

    for y in range(Ly):
        b   = None if y == 0 else BE[y-1]
        t   = None if y == Ly-1 else TE[y+1]
        sB  = jnp.ones([Nb], _hi_real(W[0][1].dtype)) if y == 0     else nrm_B[y-1]
        sT  = jnp.ones([Nb], _hi_real(W[0][1].dtype)) if y == Ly-1  else nrm_T[y+1]
        l   = None if L is None else L[y]
        r   = None if R is None else R[y]
        holes.append(hole_row(l, r, b, t, W[y], N_loc, sB, sT, nrm_full, fermion, y))
    return holes


