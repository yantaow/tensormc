import sys
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.scipy as jsp
import tensormc.misc_jax as misc_j

#------------------------------------------------------------------------------
def cholesky_qr(x, shift):
    r'''
    Return q = x r^-1, r = chol(x^dag x + shift*I). Runs entirely in the dtype of x
    (qr_cholesky promotes x to fp64 before calling, so both passes are fp64).

    Input:
        x       : matrix to factorize
        shift   : diagonal shift of the Gram matrix
    Return:
        q       : orthogonal factor in the dtype of x
        r       : upper-triangular factor
    '''
    m, n = x.shape
    a = jnp.conj(x).T @ x
    r = jsp.linalg.cholesky(a + shift * jnp.eye(n, dtype=x.dtype), lower=False)
    q = lax.linalg.triangular_solve(r, x, left_side=False, lower=False)
    return q, r
#------------------------------------------------------------------------------
def qr_cholesky(x, shift=1e-12):
    r'''
    UNbatched Cholesky-QR2, run fully in double precision (Gram + Cholesky + triangular
    solve), q/r cast back to the input dtype only at the end. The Gram matrix x^H x has
    squared condition number and the sub-fp32-eps shift makes a single-precision Cholesky
    hit a non-positive pivot -> NaN; and the per-column scale product underflows in fp32.
    Promoting the whole factorization to fp64 keeps it robust at negligible cost; fp64 input
    is a no-op. (This is the pre-986336d behavior: the fp32-trsm optimization broke the fp32
    boundary-MPS SL_compress env -- see note/optimize/vertical_env_renorm.)

    Input:
        x       : matrix to factorize
        shift   : diagonal shift of the Gram matrix
    Return:
        q       : orthogonal factor in the input dtype
        r       : upper-triangular factor in the input dtype
    '''
    if x.shape[0] <= x.shape[1]:
        return jnp.eye(x.shape[0], dtype=x.dtype), x
    else:
        dt_in   = x.dtype
        x       = misc_j.to_DP(x)                  # promote once; both passes run in fp64
        q0, r0  = cholesky_qr(x, shift=shift)
        q, r    = cholesky_qr(q0, shift=0)         # reorthogonalize
        r       = r @ r0
        return q.astype(dt_in), r.astype(dt_in)
#------------------------------------------------------------------------------
def qr_jnp(x):
    r'''
    Unbatched reduced QR factorization.

    Input:
        x       : matrix to factorize
    Return:
        q       : orthogonal factor
        r       : upper-triangular factor
    '''
    if x.shape[0] <= x.shape[1]:
        return jnp.eye(x.shape[0], dtype=x.dtype), x
    else:
        return jnp.linalg.qr(x, mode='reduced')
#------------------------------------------------------------------------------
print('qr method', sys.qr_method, 'in linalg.py')
if sys.qr_method in ['cholesky', 'chol']:
    _qr = qr_cholesky
elif sys.qr_method in ['householder', 'hh', 'jnp']:
    _qr = qr_jnp
else:
    raise ValueError(f'unknown qr_method: {sys.qr_method}')
qr_batch = jax.vmap(_qr)
#------------------------------------------------------------------------------
def qr_tensor(psi):
    r'''
    psi is batched 3-leg tensor, instead of batched matrix

    Input:
        psi : (Nb, p, l, r)
    Return:
        q   : (Nb, p, l, Dp), where Dp = min(m, n)
        r   : (Nb, Dp, n)
    '''
    Nb, N1, N2, N3 = psi.shape
    psi     = psi.reshape([Nb,N1*N2,N3])  #view as matrix
    q, r    = qr_batch(psi)
    q       = jnp.reshape(q, [Nb,N1,N2,-1])
    return q, r
#------------------------------------------------------------------------------
def check_isometry(Q):
    r'''
    Input:
        Q       : batch of matrices to check
    Return:
        errors  : norm of Q^dag Q - I for each matrix
    '''
    def check_isometry_local(q):
        r'''
        Input:
            q       : matrix to check for orthonormal columns
        Return:
            error   : norm of q^dag q - I
        '''
        Id = jnp.eye(q.shape[1], dtype=q.dtype)
        qq = q.T.conj() @ q
        return jnp.linalg.norm(qq - Id)
    return jax.vmap(check_isometry_local)(Q)

