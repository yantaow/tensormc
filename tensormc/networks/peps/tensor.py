import jax
import jax.numpy as jnp
from functools import partial
import numpy as np
from jax.numpy import einsum
#SAMPLE INDEX IS THE FIRST INDEX!!!
#------------------------------------------------------------------------------
def _hi_dtype(dt):
    r'''
    Accumulation dtype: float32/complex64 for single or lower precision inputs and
    float64/complex128 for double precision inputs.
    Input:
        dt      : input dtype
    Return:
        dtype   : accumulation dtype
    '''
    double = jnp.finfo(dt).bits >= 64
    if jnp.issubdtype(dt, jnp.complexfloating):
        return jnp.complex128 if double else jnp.complex64
    return jnp.float64 if double else jnp.float32
#------------------------------------------------------------------------------
def _hi_real(dt):
    r'''
    Real dtype of norms and scales: float32 for single or lower precision inputs and float64
    for double precision inputs.
    Input:
        dt      : input dtype
    Return:
        dtype   : real scale dtype
    '''
    return jnp.float64 if _hi_dtype(dt) in (jnp.float64, jnp.complex128) else jnp.float32
#------------------------------------------------------------------------------
def _renorm_E(E):
    r'''
    Normalize each sample of an environment to unit L2 over the non-batch axes. The norm is
    accumulated in _hi_real so that low-precision inputs neither overflow nor underflow.
    Input:
        E       : (Nb, ...) environment
    Return:
        E_r     : normalized environment, same dtype as E
        nrm     : (Nb,) real norm; zero norms are replaced by 1
    '''
    ax      = tuple(range(1, E.ndim))
    hi      = _hi_dtype(E.dtype)
    magnitude = jnp.abs(E).astype(_hi_real(E.dtype))
    peak    = jnp.max(magnitude, axis=ax)
    peak_safe = jnp.where(peak > 0, peak, jnp.ones_like(peak))
    shape   = (E.shape[0],) + (1,) * (E.ndim - 1)
    s       = peak_safe * jnp.sqrt(jnp.sum((magnitude / peak_safe.reshape(shape)) ** 2, axis=ax))
    s_safe  = jnp.where(s > 0, s, jnp.ones_like(s))
    E_r = E.astype(hi) / peak_safe.reshape(shape)
    E_r = (E_r / (s_safe / peak_safe).reshape(shape)).astype(E.dtype)
    return E_r, s_safe
#------------------------------------------------------------------------------
def slice_p(T, s):
    r'''
    Slice the physical leg of an unbatched tensor at each sample.
    Input:
        T       : (p, ...) unbatched tensor
        s       : (Nb,) physical indices
    Return:
        Ts      : (Nb, ...) batched tensor
    '''
    Ts  = jnp.take(T, s, axis=0)  #unbatched T--> batched Ts
    return Ts #(Nb,)
#------------------------------------------------------------------------------
def put_data(s, data, nd=2):
    r'''
    Insert a physical leg that is one-hot at each sample's physical index.
    Input:
        s       : (Nb,) physical indices
        data    : (Nb, ...) batched tensor, e.g. (Nb, l, r, d, u)
        nd      : physical dimension
    Return:
        T       : (Nb, nd, ...) with T[n, s[n]] = data[n] and zeros elsewhere
    '''
    Nb      = data.shape[0]
    N_triv  = data.ndim - 1

    data    = jnp.reshape(data, (Nb,1)  + data.shape[1:])
    idx     = jnp.arange(Nb)
    mask    = jnp.zeros((Nb, nd) + (1,) * N_triv, dtype=jnp.int32)
    mask    = mask.at[(idx, s, *([slice(None)] * N_triv))].set(1)
    return  data * mask
#------------------------------------------------------------------------------
def group_legs(a, axes):
    r'''
    Transpose and reshape a tensor so that each group of axes becomes one axis.
    Input:
        a       : tensor
        axes    : groups of axes in the desired order
    Return:
        a       : tensor with one axis per group
    '''
    nums = [len(k) for k in axes]
    flat = []
    for ax in axes:
        flat.extend(ax)
    a    = jnp.transpose(a, flat)
    shape = []
    m = 0
    for n in nums:
        shape.append(np.prod(a.shape[m:m + n]))
        m += n
    a = jnp.reshape(a, shape)

    return a
#------------------------------------------------------------------------------
@jax.jit
def BT3(B, L, W, R):
    r'''
    Advance a single-column bottom strip through one row.
        B: [Nb, l, m, r]
        L: [Nb, r, d, u]
        W: [Nb, l, r, d, u]
        R: [Nb, l, d, u]

               |  |  |
               L--W--R    =  l   m   r
              /| /| /|       |   |   |
             / |/ |/ |       ----B'---
            / /| /|  |
           / / |/ |  |
          / / /|  |  |
         1 2 3 ---B---
    Input:
        B, L, W, R : bottom strip and the row tensors
    Return:
        B'      : [Nb, l, m, r] bottom strip above the row
    '''
    BL      = einsum('iabc, idae->ibcde', B, L)
    BLW     = einsum('iabcd, iceaf->ibdef', BL, W)
    BLWR    = einsum('iabcd, icae->ibde', BLW, R)
    return BLWR
#------------------------------------------------------------------------------
@jax.jit
def TT3(T, L, W, R):
    r'''
    Advance a single-column top strip through one row.
        T: [Nb, l, m, r]
        L: [Nb, r, d, u]
        W: [Nb, l, r, d, u]
        R: [Nb, l, d, u]

             ---T---
             |  |  |
             L--W--R    =
            /| /| /|       ----T'---
           / |/ |/ |       |   |   |
          / /| /|  |       l   m   r
         / / |/ |  |
        / / /|  |  |
        1 2 3
    Input:
        T, L, W, R : top strip and the row tensors
    Return:
        T'      : [Nb, l, m, r] top strip below the row
    '''
    TL      = einsum('iabc, idea->ibcde', T, L)
    TLW     = einsum('iabcd, icefa->ibdef', TL, W)
    TLWR    = einsum('iabcd, icea->ibde', TLW, R)
    return TLWR
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def SM_env(L, W, R, side='B'):
    r'''
    Single-column strip environments, normalized after every row. The true strip is
    env[y] * nrm[y]; env[y] keeps the input dtype and nrm[y] is real (see _hi_real).
    Input:
        L, W, R : left environment, sliced column, and right environment (Ly-lists)
        side    : 'B' contracts bottom to top, 'T' top to bottom
    Return:
        env     : Ly-list of (Nb, l, m, r) unit strips; env[y] includes row y
        nrm     : Ly-list of (Nb,) cumulative scales
    '''
    assert side == 'B' or side == 'T'
    Ly      = len(L)
    Nb      = L[0].shape[0]
    E       = trivial_E(Nb, 3, W[0].dtype)             # input dtype (mixed precision)
    env     = [None] * Ly
    nrm     = [None] * Ly
    acc     = jnp.ones([Nb], _hi_real(W[0].dtype))              # running product of conditional norms
    ys      = range(Ly) if side == 'B' else range(Ly-1,-1,-1)
    T_func  = BT3 if side == 'B' else TT3
    for y in ys:
        E       = T_func(E, L[y], W[y], R[y])
        E, s    = _renorm_E(E)
        acc     = acc * s
        env[y]  = E
        nrm[y]  = acc
    return env, nrm
#------------------------------------------------------------------------------
@jax.jit
def BT4(b, l, w0, w1, r):
    r'''
    Advance a two-column bottom strip through one row.
        b : [Nb, l, m0, m1, r]
        l : [Nb, r, d, u]
        w0: [Nb, l, r, d, u]
        w1: [Nb, l, r, d, u]
        r : [Nb, l, d, u]

         |   |   |   |
         l---w0--w1--r    =  l   m0  m1  r
        /|  /|  /|  /|       |   |   |   |
          ----b--------       ----b'------
    Input:
        b, l, w0, w1, r : bottom strip and the row tensors
    Return:
        b'      : [Nb, l, m0, m1, r] bottom strip above the row
    '''
    bl      = einsum('iabcd,ieaf->ibcdef', b, l)
    blw0    = einsum('iabcde,idfag->ibcefg', bl, w0)
    blw0w1  = einsum('iabcde,idfag->ibcefg', blw0, w1)
    blw0w1r = einsum('iabcde,idaf->ibcef', blw0w1, r)
    return blw0w1r
#------------------------------------------------------------------------------
@jax.jit
def TT4(t, l, w0, w1, r):
    r'''
    Advance a two-column top strip through one row.
        t : [Nb, l, m0, m1, r]
        l : [Nb, r, d, u]
        w0: [Nb, l, r, d, u]
        w1: [Nb, l, r, d, u]
        r : [Nb, l, d, u]
    Input:
        t, l, w0, w1, r : top strip and the row tensors
    Return:
        t'      : [Nb, l, m0, m1, r] top strip below the row
    '''
    tl      = einsum('iabcd,iefa->ibcdef', t, l)
    tlw0    = einsum('iabcde,idfga->ibcefg', tl, w0)
    tlw0w1  = einsum('iabcde,idfga->ibcefg', tlw0, w1)
    tlw0w1r = einsum('iabcde,idfa->ibcef', tlw0w1, r)
    return tlw0w1r
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def DM_env(L, W0, W1, R, side='B'):
    r'''
    Two-column strip environments, normalized after every row. The true strip is
    env[y] * nrm[y]; env[y] keeps the input dtype and nrm[y] is real (see _hi_real).
    Input:
        L, W0, W1, R : left environment, two sliced columns, and right environment (Ly-lists)
        side    : 'B' contracts bottom to top, 'T' top to bottom
    Return:
        env     : Ly-list of (Nb, l, m0, m1, r) unit strips; env[y] includes row y
        nrm     : Ly-list of (Nb,) cumulative scales
    '''
    assert side == 'B' or side == 'T'
    Ly      = len(L)
    Nb      = L[0].shape[0]
    E       = trivial_E(Nb, 4, W0[0].dtype)            # input dtype (mixed precision)
    env     = [None] * Ly
    nrm     = [None] * Ly
    acc     = jnp.ones([Nb], _hi_real(W0[0].dtype))              # running product of conditional norms
    ys      = range(Ly) if side == 'B' else range(Ly-1,-1,-1)
    T_func  = BT4 if side == 'B' else TT4
    for y in ys:
        E       = T_func(E, L[y], W0[y], W1[y], R[y])
        E, s    = _renorm_E(E)
        acc     = acc * s
        env[y]  = E
        nrm[y]  = acc
    return env, nrm
#------------------------------------------------------------------------------
@jax.jit
def hole_row(l, r, b, t, N_loc, sB, sT, nrm_full):
    r'''
    Hole at one row, d<s|Psi>/dA / <s|Psi>, from unit environments and their scales. Shared by
    get_loghole and the sl_o path of batch.coupling_hopping_v, so both give the same holes.
    Input:
        l, r    : L[y] (Nb, r, d, u) and R[y] (Nb, l, d, u)
        b, t    : unit bottom env below row y and unit top env above row y
        N_loc   : (Nb,) unit full-strip amplitude
        sB, sT  : (Nb,) scales of b and t
        nrm_full : (Nb,) scale of the full strip
    Return:
        hole    : (Nb, l, r, d, u) hole times sB * sT / nrm_full
    '''
    lt  = einsum('iabc,icde->iabde', l, t)
    rb  = einsum('iabc,ideb->iacde', r, b)
    res = einsum('iabcd,iedbf->iacef', lt, rb)
    res = res.transpose([0,1,3,4,2])
    corr = sB * sT / nrm_full                          # input-adaptive real ratio, O(1) (missing ~one row)
    return res / (N_loc[:,None,None,None,None]) * corr[:,None,None,None,None]
#------------------------------------------------------------------------------
@jax.jit
def get_loghole(L, W, R):
    r'''
    Holes of one column, d<s|Psi>/dA[y] / <s|Psi> for every row y (see hole_row).
    Input:
        L       : Ly-list of (Nb, r, d, u)
        W       : Ly-list of (Nb, l, r, d, u) sliced column
        R       : Ly-list of (Nb, l, d, u)
    Return:
        holes   : Ly-list of (Nb, l, r, d, u)
    '''
    BE, nrm_B = SM_env(L, W, R, side='B')   # Bottom environment (unit) + input-adaptive real scale products
    TE, nrm_T = SM_env(L, W, R, side='T')   # Top environment
    Ly      = len(L)
    Nb      = L[0].shape[0]
    assert BE[-1].shape == (Nb,1,1,1)
    N_loc   = TE[0].reshape((Nb,))                      # unit-scale strip amplitude
    nrm_full = nrm_T[0]                                # input-adaptive real full top scale
    holes   = []
    for y in range(Ly):
        if y == 0:
            b   = trivial_E(Nb, 3, W[0].dtype)
            sB = jnp.ones([Nb], _hi_real(W[0].dtype))
        else:
            b   = BE[y-1]
            sB = nrm_B[y-1]
        if y == Ly-1:
            t   = trivial_E(Nb, 3, W[0].dtype)
            sT = jnp.ones([Nb], _hi_real(W[0].dtype))
        else:
            t   = TE[y+1]
            sT = nrm_T[y+1]
        holes.append(hole_row(L[y], R[y], b, t, N_loc, sB, sT, nrm_full))
    return holes
#------------------------------------------------------------------------------
def trivial_E(Nb, n_legs, dtype):
    r'''
    All-ones boundary environment of shape (Nb,) + (1,) * n_legs: n_legs = 3 for single-column
    strips, 4 for two-column strips, and 2 for BM.
    Input:
        Nb      : number of samples
        n_legs  : number of singleton legs
        dtype   : environment dtype
    Return:
        E       : all-ones environment
    '''
    return jnp.ones([Nb] + [1] * n_legs, dtype=dtype)
#------------------------------------------------------------------------------
@jax.jit
def BM(B, L, R):
    r'''
    Advance a zero-column strip through one row of left and right environments.
    Input:
        B       : [Nb, l, r]
        L       : [Nb, r, d, u]
        R       : [Nb, l, d, u]
    Return:
        B'      : [Nb, l, r]
    '''
    def bm(b, l, r):
        r'''
        unbatched. use tensordot
        Input:
            b   : (l, r)
            l   : (r, d, u)
            r   : (l, d, u)
        Return:
            b'  : new b
        '''
        b   = jnp.tensordot(b, l, [[0],[1]])
        b   = jnp.tensordot(b, r, [[0,1],[1,0]])
        return b
    return jax.vmap(bm)(B, L, R)
#------------------------------------------------------------------------------
@jax.jit
def ZM_amp(L, R):
    r'''
    Amplitude <L|R> of a left and right environment with no column in between, normalized
    after every row.
    Input:
        L, R    : left and right column environments (Ly-lists)
    Return:
        amp     : (Nb,) amplitude in _hi_dtype
    '''
    print('Compile ZM_amp()')
    Ly      = len(L)
    Nb      = L[0].shape[0]
    E       = trivial_E(Nb, 2, L[0].dtype)
    scale   = jnp.ones([Nb], _hi_real(L[0].dtype))
    for y in range(Ly):
        E       = BM(E, L[y], R[y])  #(Nb,l,r)
        E, s    = _renorm_E(E)
        scale   = scale * s
    return E.reshape((Nb,)).astype(_hi_dtype(E.dtype)) * scale
#------------------------------------------------------------------------------
@jax.jit
def SM_amp(L, W, R):
    r'''
    Single-column amplitude, normalized after every row.
    Input:
        L, W, R : left environment, sliced column, and right environment (Ly-lists)
    Return:
        amp     : (Nb,) amplitude in _hi_dtype
    '''
    Ly      = len(L)
    Nb      = L[0].shape[0]
    E       = trivial_E(Nb, 3, L[0].dtype)
    scale   = jnp.ones([Nb], _hi_real(L[0].dtype))
    for y in range(Ly):
        E       = BT3(E, L[y], W[y], R[y])
        E, s    = _renorm_E(E)
        scale   = scale * s
    return E.reshape((Nb,)).astype(_hi_dtype(E.dtype)) * scale
#------------------------------------------------------------------------------
@jax.jit
def DM_amp(L, W0, W1, R):
    r'''
    Two-column amplitude, normalized after every row.
    Input:
        L, W0, W1, R : left environment, two sliced columns, and right environment (Ly-lists)
    Return:
        amp     : (Nb,) amplitude in _hi_dtype
    '''
    Ly      = len(L)
    Nb      = L[0].shape[0]
    E       = trivial_E(Nb, 4, L[0].dtype)             # input dtype (mixed precision)
    scale   = jnp.ones([Nb], _hi_real(L[0].dtype))
    for y in range(Ly):
        E       = BT4(E, L[y], W0[y], W1[y], R[y])
        E, s    = _renorm_E(E)
        scale   = scale * s
    return E.reshape((Nb,)).astype(_hi_dtype(E.dtype)) * scale
