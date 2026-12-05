import jax
import jax.numpy as jnp
from functools import partial
import tensormc.networks.fpeps.Z2 as Z2
import tensormc.misc_jax as misc_j
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['leg', 'order', 'N'])
def get_AE(A, leg, order, N=2):
    r'''
    Input:
        A   : bare fpeps tensor (p, l, r, d, u)  (charge dropped)
        leg : leg of A multiplied into E
                left  leg: leg = 1
                right leg: leg = 2
                down  leg: leg = 3
                up    leg: leg = 4
        order:  if 'AE', contract E's row to A  (---A--E_ij--)
                if 'EA', contract E's col to A  (--E_ij--A---)
        N   : number of Z2 charge sectors (=2)
    Return:
        AE  : (N*chi**2,) + A.shape, chi = D//N
              The zeroth axis enumerates the block-diagonal basis matrices
              E in the indicated leg. Block-diagonal E (only within-sector
              entries) keeps the tangent inside the Z2-symmetric manifold.
    '''
    D   = A.shape[leg]
    chi = D // N
    A   = jnp.swapaxes(A, 0, leg)  #bring leg to zero index
    AEs = []
    for n in range(N):
        for i in range(chi):
            for j in range(chi):
                E = jnp.zeros([D, D], dtype=A.dtype)
                E = E.at[n*chi + i, n*chi + j].set(1)
                if order == 'AE':
                    AE = jnp.tensordot(E, A, [[0],[0]])
                elif order == 'EA':
                    AE = jnp.tensordot(E, A, [[1],[0]])
                AEs.append(AE)
    AEs = jnp.array(AEs)
    AEs = jnp.swapaxes(AEs, 1, leg+1) #swap leg back to its original index
    return AEs
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['N'])
def gauge_vectors_bare(peps, N=2):
    r'''
    Input:
        peps    : 2D list of (q, T) tuples (fpeps)
    Return:
        gv      : (Np, Ng)  each column is a bond gauge tangent, living in the
                  Z2.to_vec / to_array parameter coordinates.
    Convention: right link of (x,y) -> (x,y,0); top link -> (x,y,1).
    '''
    Lx  = len(peps)
    Ly  = len(peps[0])
    D   = peps[0][0][1].shape[2]      #right-leg bond dim (uniform)
    chi = D // N
    dim = N * chi**2
    def _zero(qT):
        r'''
        Input:
            qT : site charge and tensor
        Return:
            q, zeros : charge and batched zero gauge tangents
        '''
        q, T = qT
        return q, jnp.zeros((dim,) + T.shape, dtype=T.dtype)
    gvs = []
    #----horizontal links----
    for x in range(Lx-1):
        for y in range(Ly):
            tmp = [[_zero(peps[a][b]) for b in range(Ly)] for a in range(Lx)]
            q0, A0      = peps[x][y]
            q1, A1      = peps[x+1][y]
            tmp[x][y]   = (q0,  get_AE(A0, leg=2, order='AE', N=N))
            tmp[x+1][y] = (q1, -get_AE(A1, leg=1, order='EA', N=N))
            gvs.append(Z2.to_vec(tmp, batched=True))   #(dim, Np)
    #----vertical links----
    for x in range(Lx):
        for y in range(Ly-1):
            tmp = [[_zero(peps[a][b]) for b in range(Ly)] for a in range(Lx)]
            q0, A0      = peps[x][y]
            q1, A1      = peps[x][y+1]
            tmp[x][y]   = (q0,  get_AE(A0, leg=4, order='AE', N=N))
            tmp[x][y+1] = (q1, -get_AE(A1, leg=3, order='EA', N=N))
            gvs.append(Z2.to_vec(tmp, batched=True))   #(dim, Np)
    gvs = jnp.concatenate(gvs, axis=0)
    return gvs.T  #(Np, Ng)
#------------------------------------------------------------------------------
def link_index(x, y, n, Lx, Ly):
    r'''
    Input:
        x, y    : link origin
        n       : 0 for horizontal, 1 for vertical
        Lx, Ly  : lattice size
    Return:
        index   : flat index of the selected link
    '''
    if n == 0:
        return x * Ly + y
    elif n == 1:
        return (Lx-1)*Ly + x * (Ly-1) + y
#------------------------------------------------------------------------------
def gv_kernel(Lx, Ly, D, N=2):
    r'''
    Input:
        Lx, Ly  : lattice size
        D       : bond dimension
        N       : number of charge sectors
    Return:
        ngv : (Ng, Nk), Nk = (Lx-1)*(Ly-1) elementary plaquettes.
              Each column is the identity-around-a-plaquette combination that
              maps gauge vectors to zero (the redundancy among bond gauges).
    '''
    chi = D // N
    dim = N * chi**2
    Ng  = (Lx*(Ly-1) + Ly*(Lx-1)) * dim
    Id  = jnp.eye(chi, dtype=jnp.float64).reshape([-1])
    Id  = jnp.tile(Id, N)             #block-diagonal identity, N sectors
    vs  = []
    for x in range(Lx-1):
        for y in range(Ly-1):
            v = jnp.zeros([Ng], dtype=jnp.float64)
            i = link_index(x,   y,   0, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(Id)
            i = link_index(x+1, y,   1, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(Id)
            i = link_index(x,   y+1, 0, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(-Id)
            i = link_index(x,   y,   1, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(-Id)
            vs.append(v)
    return jnp.array(vs).T
#------------------------------------------------------------------------------
def compute_Qnv(Lx, Ly, D, N=2):
    r'''
    Input:
        Lx, Ly  : lattice size
        D       : bond dimension
        N       : number of charge sectors
    Return:
        Qnv     : orthonormal complement of plaquette redundancies
    '''
    nv  = gv_kernel(Lx, Ly, D, N=N)             #full column rank
    return misc_j.colvec_complement(nv, method='qr')
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['projective', 'M', 'N'])
def gauge_vectors(peps, projective=False, M=None, N=2):
    r'''
    Input:
        peps        : charge-aware PEPS tensors
        projective  : include the global-scale gauge mode
        M           : particle number for an optional number-gauge mode
        N           : number of charge sectors
    Return:
        gv          : independent gauge tangent vectors as columns
    '''
    Lx, Ly  = len(peps), len(peps[0])
    D       = peps[0][0][1].shape[2]
    gv      = gauge_vectors_bare(peps, N=N)
    Qnv     = compute_Qnv(Lx, Ly, D, N=N)
    gv      = gv @ Qnv                          #make columns independent
    if M is not None and M > 0:
        def _f(qT):
            r'''
            Input:
                qT : site charge and physical tensor
            Return:
                q, T : charge and number-weighted physical tensor
            '''
            q, T = qT
            return q, jnp.stack([T[0], (M-Lx*Ly)/M * T[1]], axis=0)
        v1  = [[_f(peps[x][y]) for y in range(Ly)] for x in range(Lx)]
        v1  = Z2.to_vec(v1, batched=False)
        gv  = jnp.hstack([gv, v1[:, None]])
    if projective:
        v1  = Z2.to_vec(peps, batched=False)
        v1  = v1 / jnp.linalg.norm(v1)
        gv  = jnp.hstack([gv, v1[:, None]])
    return gv
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['M', 'N', 'projective'])
def preconditioner_O(peps, M=None, projective=True, N=2):
    r'''
    Input:
        peps    : 2D list of (q, T) tuples (fpeps, Z2-symmetric fermion PEPS)
    Return:
        Q       : (Np, Np-Ng) isometry spanning the orthogonal complement of the
                  gauge (null) space of the quantum geometric tensor S.
    Solve S x = g on the gauge-free subspace via x = Q y: (Q^dag S Q) y = Q^dag g.
    The null space comes from (i) per-bond gauge redundancy (minus the
    plaquette dependencies), (ii) the projective normalization/global-scale
    mode, and (iii) the particle-number mode.
    '''
    print('Compile preconditioner_O()')
    gv  = gauge_vectors(peps, projective=projective, M=M, N=N)
    return misc_j.colvec_complement(gv, method='qr')  #qr: fast, needs full rank
