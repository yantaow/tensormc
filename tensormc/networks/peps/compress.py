import jax
import jax.numpy as jnp
from functools import partial
import numpy as np
import tensormc.networks.peps.tensor as tensor
import tensormc.networks.peps.cmps as cmps
import tensormc.src.linalg as LA
import tensormc.misc_jax as misc_j
from jax.numpy import einsum
#------------------------------------------------------------------------------
r'''
Dynamic-range guard for the boundary-MPS compression, which is memory-bandwidth-bound: running
it in fp16 ~halves HBM traffic, and the obstacle is fp16's narrow 5-bit exponent (range
6e-5..6.5e4) vs the ~1e-15..1e12 un-normalized magnitudes. Guard = renormalize every
accumulation step to O(1), with the real conditional norm and running scale in float32
or float64 according to the input. The stripped scale is folded into the returned amplitude
(ratios, no logs). For float64 the env is QR-gauged/renormalized each step, so its scale
is irrelevant downstream; only the amplitude bookkeeping needs it).
'''
#------------------------------------------------------------------------------
def _pnorm(T):
    r'''
    Per-sample real L2 norm, accumulated in _hi_real.
    Input:
        T       : (Nb, ...) tensor
    Return:
        s       : (Nb,) norm, bounded below by 1e-30
    '''
    x  = jnp.abs(T).astype(tensor._hi_real(T.dtype))
    s  = jnp.sqrt(jnp.sum(x ** 2, axis=tuple(range(1, T.ndim))))
    return jnp.maximum(s, jnp.asarray(1e-30, s.dtype))
#------------------------------------------------------------------------------
def _rescale(T, s):
    r'''
    Divide each sample by its scale, keeping the dtype of T.
    Input:
        T       : (Nb, ...) tensor
        s       : (Nb,) real scale
    Return:
        T       : (Nb, ...) rescaled tensor
    '''
    shape = (-1,) + (1,) * (T.ndim - 1)
    return (T.astype(tensor._hi_dtype(T.dtype)) / s.reshape(shape)).astype(T.dtype)
#------------------------------------------------------------------------------
def to_form(Psi, form='A'):
    r'''
    Bring a boundary MPS into canonical form by QR, rescaling every step. Psi is not normalized.
    Input:
        Psi     : Ly-list of (Nb, p, d, u)
        form    : 'A' (center at the last site) or 'B' (center at the first site)
    Return:
        Psi     : canonicalized MPS
        nrm     : (Nb,) |Psi|
    '''
    assert Psi[0].ndim == 4, Psi[0].shape
    if form == 'B':
        Psi = cmps.invert_cmps(Psi)
    Ly          = len(Psi)
    psi         = Psi[0]
    Nb          = psi.shape[0]
    scale       = jnp.ones(Nb, tensor._hi_real(psi.dtype))         # running product of stripped conditional norms
    for y in range(Ly-1):
        q, r    = LA.qr_tensor(psi)
        Psi[y]  = q
        psi     = einsum('iad, ipdu->ipau', r, Psi[y+1])
        s       = _pnorm(psi)
        psi     = _rescale(psi, s)
        scale   = scale * s
    nrm         = _pnorm(psi) * scale
    Psi[Ly-1]   = psi

    if form == 'B':
        Psi = cmps.invert_cmps(Psi)
    return Psi, nrm
#------------------------------------------------------------------------------
def WR_compression(W, R, Psi, biter=6):
    r'''
    Variational compression of W|R> into Psi by biter alternating sweeps, maximizing
    <Psi|W|R> / <Psi|Psi>. Environments are rescaled every step and the scales are folded back
    into the returned norm.
    Input:
        W       : Ly-list of (Nb, l, r, d, u) transfer column
        R       : Ly-list of (Nb, p, d, u) previous environment
        Psi     : Ly-list of (Nb, p, d, u) initial guess
        biter   : number of sweeps (even)
    Return:
        Psi     : compressed MPS
        nrm     : (Nb,) |<Psi|W|R>| of the last sweep
        eps     : relative change of nrm over the last two sweeps
        Fs      : (biter, Nb) nrm of every sweep
    '''
    assert biter % 2 == 0
    Nb      = R[0].shape[0]
    Ly      = len(R)
    dtype   = R[0].dtype
    def local_env(w, r, b, t):
        r'''
               ----t----
               |   |   |
                 --w---r
               |   |   |
               ----b----
            psi: [Nb, l, d, u]
        Input:
            w, r : transfer tensor and right environment at a row
            b, t : bottom and top compression environments
        Return:
            psi : effective MPS site tensor
        '''
        tr      = einsum('iabc,idec->iabde', t, r)
        trw     = einsum('iabcd,iecfb->iadef', tr, w)
        trwb    = einsum('iabcd,iedb->icea', trw, b)
        return trwb

    def update(carry, _):
        r'''
        Input:
            carry : top environments, transfer tensors, and current MPS
            _ : unused sweep index
        Return:
            carry, nrm : reversed sweep operands and true amplitude
        '''
        TE, W, R, Psi = carry
        BE  = []
        b   = tensor.trivial_E(Nb, 3, dtype)
        scale_b = jnp.ones(Nb, tensor._hi_real(dtype))    # running product of the stripped b-scales
        true_nrm = None
        for y in range(Ly):
            t   = tensor.trivial_E(Nb, 3, dtype) if y == Ly-1 else TE[y+1]
            psi = local_env(W[y], R[y], b, t)  #(Nb, l, d, u)
            nrm = _pnorm(psi)
            psi = _rescale(psi, nrm)
            if y < Ly - 1:
                Psi[y], _ = LA.qr_tensor(psi)
                b       = tensor.BT3(b, Psi[y].conj(), W[y], R[y])
                sb      = _pnorm(b)
                b       = _rescale(b, sb)
                scale_b = scale_b * sb
                BE.append(b)
            else:
                Psi[y]   = psi
                BE.append(None)
                true_nrm = nrm * scale_b         # fold the stripped b-scale back into the amplitude
        TE  = BE[::-1]
        W   = [jnp.swapaxes(t, -1, -2) for t in W[::-1]]
        R   = [jnp.swapaxes(t, -1, -2) for t in R[::-1]]
        Psi = [jnp.swapaxes(t, -1, -2) for t in Psi[::-1]]
        return (TE, W, R, Psi), true_nrm

    TE, _   = tensor.SM_env([t.conj() for t in Psi], W, R, side='T')  # renorm (unit); scale irrelevant here
    TE[0]   = None  #never used

    Fs  = []
    res = (TE, W, R, Psi)
    for k in range(biter):   #use python loop, it's faster
        res, nrm = update(res, 0)
        Fs.append(nrm)
    _, _, _, Psi = res

    eps = jnp.linalg.norm(Fs[-1]-Fs[-2])/jnp.linalg.norm(Fs[-1])
    return Psi, Fs[-1], eps, jnp.array(Fs)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['Dp', 'side', 'biter', 'dist'])
def SL_compress(keys, W, R, Dp, side='L', biter=6, dist='normal'):
    r'''
    Compress one column times an environment into a new single-layer environment.
    For the outermost column (unit outer bond), no compression is done; the amplitude is
    returned and the environment is None.
    Input:
        keys    : (Nb,) PRNG keys for the random initial guess
        W       : Ly-list of (Nb, l, r, d, u) sliced column
        R       : Ly-list of (Nb, l, d, u) previous environment
        Dp      : bond dimension of the compressed environment
        side    : 'L' or 'R' direction of the sweep
        biter   : WR_compression sweeps (even)
        dist    : unused
                  environment is cast back to the input dtype
    Return:
        keys    : (Nb,) PRNG keys
        WR      : Ly-list of (Nb, l, d, u) normalized environment, or None at the boundary
        nrm     : (Nb,) norm of W|R> (the amplitude at the boundary)
        eps     : WR_compression convergence error (0 at the boundary)
        ovs     : (biter, Nb) per-sweep overlaps (1 at the boundary)
    '''
    print('Compile SL_compress(side={})'.format(side))
    dtype = R[0].dtype
    if side == 'L':
        W   = [w.transpose([0,2,1,3,4]) for w in W]
    else:
        assert side == 'R'
    Ly  = len(R)
    WR  = []
    end = W[0].shape[1] == 1   #if l.dim = 1, last column during computing SL_env

    if end:
        r'''No compression. Last env is never used. Only compute the amp of WR.'''
        W   = [jnp.squeeze(w, axis=1) for w in W]
        nrm = tensor.ZM_amp(W, R)
        eps = 0
        WR  = None
        ovs = 1
    else:
        for y in range(Ly):
            Dp_p    = W[y].shape[1]
            Dp_d    = R[y].shape[-2] * W[y].shape[-2]
            Dp_d    = 1 if y == 0 else min(Dp_d, Dp)
            Dp_u    = R[y].shape[-1] * W[y].shape[-1]
            Dp_u    = 1 if y == Ly - 1 else min(Dp_u, Dp)
            shape   = (Dp_p, Dp_d, Dp_u)
            keys, T = misc_j.batched_random(keys, shape, dtype=R[y].dtype, dist='uniform')
            WR.append(T)
        WR, _   = to_form(WR, form='B')         #[Nb, p, d, u]
        WR, nrm, eps, ovs = WR_compression(W, R, WR, biter=biter)
    return keys, WR, nrm, eps, ovs
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def get_WRWR(Psi, W, R, side='R'):
    r'''
    Norm squared <W R|W R> of the uncompressed update.
    Input:
        Psi     : compressed environment, or None for the boundary
        W, R    : sliced column and previous environment
        side    : 'L' or 'R'
    Return:
        WRWR    : (Nb,) <W R|W R>.real; 1 if Psi is None
    '''
    Nb  = R[0].shape[0]
    if Psi is None:
        return jnp.ones([Nb])
    if side == 'L':
        W   = [w.transpose([0,2,1,3,4]) for w in W]
    W_dag   = [w.transpose([0,2,1,3,4]).conj() for w in W]
    R_dag   = [r.conj() for r in R]
    WR_WR   = tensor.DM_amp(R_dag, W_dag, W, R)
#      TE      = tensor.DM_env(R_dag, W_dag, W, R, side='T')  #(WR)^dag WR
#      assert TE[0].shape == (Nb, 1, 1, 1, 1)
#      WR_WR   = TE[0][:,0,0,0,0]
    return WR_WR.real #(Nb,)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['side'])
def PsiWE_fidelity(Psi, W, R, side='R'):
    r'''
    Fidelity of a compressed environment, |<Psi|W R>|^2 / <W R|W R>, assuming <Psi|Psi> = 1.
    Input:
        Psi     : compressed environment, or None for the boundary
        W, R    : sliced column and previous environment
        side    : 'L' or 'R'
    Return:
        fid     : (Nb,) fidelity; 1 if Psi is None
    '''
    print('Compile PsiWR_fidelity()')
    Nb  = R[0].shape[0]
    if Psi is None:
        return jnp.ones([Nb])
    if side == 'L':
        W   = [w.transpose([0,2,1,3,4]) for w in W]
    Psi_WR  = tensor.SM_amp(jax.tree.map(jnp.conj, Psi), W, R)
    W_dag   = [w.transpose([0,2,1,3,4]).conj() for w in W]
    R_dag   = [r.conj() for r in R]
    WR_WR   = tensor.DM_amp(R_dag, W_dag, W, R)
    return jnp.abs(Psi_WR)**2/WR_WR.real
    #Psi_Psi = cmps.overlap(Psi, Psi)
    #return jnp.abs(Psi_WR)**2/(Psi_Psi * WR_WR).real


