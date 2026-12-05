import os
import sys, jax
import numpy as np
import scipy as sp
import time, math, parse
import jax.numpy as jnp
from functools import partial, lru_cache
import tensormc.networks.peps.batch as batch
import tensormc.misc_jax as misc_j
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['leg', 'order'])
def get_AE(A, leg, order):
    r'''
    Input:
        A   : (p, l, r, d, u)
        leg : leg of A muliplied into E
                left  leg: leg = 1
                right leg: leg = 2
                down  leg: leg = 3
                up    leg: leg = 4
        order:  if 'AE', contract X's row to A
                if 'EA', contract X's col to A
    Return:
        AE  : (D*D,) + A.shape, where D = A.shape[leg]
        e.g. for right leg
               |
            ---A--E_ij--, where E_ij is the matrix with (i,j)th element equal to 1, else 0
              /|
        The zeroth index of AE counts the basis matrix in the indicated leg of A
    '''
    D   = A.shape[leg]
    A   = jnp.swapaxes(A, 0, leg)  #bring leg to zero index
    AEs = []

    for i in range(D):
        for j in range(D):
            E = jnp.zeros([D, D], dtype=jnp.float64)
            E = E.at[i,j].set(1)
            if order == 'AE':
                AE = jnp.tensordot(E, A, [[0],[0]])
            elif order == 'EA':
                AE = jnp.tensordot(E, A, [[1],[0]])
            AEs.append(AE)
    AEs = jnp.array(AEs)

    AEs = jnp.swapaxes(AEs, 1, leg+1) #swap back to leg's original index
    return AEs
#------------------------------------------------------------------------------
@jax.jit
def gauge_vectors_bare(peps):
    r'''
    Gauge directions of the PEPS: for every bond and every elementary matrix E_ij, insert E_ij on
    one side of the bond and -E_ij on the other. The columns are linearly dependent; see
    gauge_vectors for an independent set.
    Input:
        peps    : (Lx, Ly) nested list of (p, l, r, d, u) tensors
    Return:
        gv      : (Np, Ng) gauge vectors, Ng = (Lx*(Ly-1) + Ly*(Lx-1)) * D**2
    '''
    Lx  = len(peps)
    Ly  = len(peps[0])
    gvs = []
    #----horizontal links----
    for x in range(Lx-1):
        for y in range(Ly):
            D           = peps[x][y].shape[2]
            def _func(T):
                r'''
                Input:
                    T : site tensor
                Return:
                    zeros : one zero tangent tensor per bond generator
                '''
                return jnp.zeros((D**2,) + T.shape, dtype=T.dtype)
            tmp         = jax.tree.map(_func, peps)
            tmp[x][y]   = get_AE(peps[x][y], leg=2, order='AE')
            tmp[x+1][y] = -get_AE(peps[x+1][y], leg=1, order='EA')
            gv          = batch.to_vec(tmp) #batch of D**2
            gvs.append(gv)
    #----vertical links----
    for x in range(Lx):
        for y in range(Ly-1):
            D           = peps[x][y].shape[4]
            def _func(T):
                r'''
                Input:
                    T : site tensor
                Return:
                    zeros : one zero tangent tensor per bond generator
                '''
                return jnp.zeros((D**2,) + T.shape, dtype=T.dtype)
            tmp         = jax.tree.map(_func, peps)
            tmp[x][y]   = get_AE(peps[x][y], leg=4, order='AE')
            tmp[x][y+1] = -get_AE(peps[x][y+1], leg=3, order='EA')
            gv          = batch.to_vec(tmp) #batch of D**2
            gvs.append(gv)
    gvs = jnp.concatenate(gvs, axis=0)
    return gvs.T  #(Np, Ng)
#------------------------------------------------------------------------------
def link_index(x, y, n, Lx, Ly):
    r'''
    n = 0 for horizontal; n = 1 for vertical.

    Input:
        x, y    : link origin
        n       : link orientation
        Lx, Ly  : lattice size
    Return:
        index   : flat index of the selected link
    '''
    if n == 0:      #horizontal links
        return x * Ly + y
    elif n == 1:    #vertical links
        return (Lx-1)*Ly + x * (Ly-1) + y
#------------------------------------------------------------------------------
# No need to jit: only called once.
def gv_kernel(Lx, Ly, D):
    r'''
    Input:
        Lx, Ly  : size of the peps
        D       : bond dimension of peps (assuming uniformity)
    Return:
        ngv     : (Ng, Nk)
                  Ng: number of gauge vectors in a peps
                  Nk: dim(kernel of gv) = # of elementary plaquettes = (Lx-1)*(Ly-1)
        col vectors of ngv live in the coordinate space relative to the gauge vectors
    '''
    Ng  = (Lx*(Ly-1) + Ly*(Lx-1)) * D**2
    vs  = []
    Id  = jnp.eye(D, dtype=jnp.float64).reshape([-1])  #identity vec
    for x in range(Lx-1):
        for y in range(Ly-1):
            v = jnp.zeros([Ng], dtype=jnp.float64)
            #---(x,y,0) link
            i = link_index(x, y, 0, Lx, Ly)
            v = v.at[i*D**2:(i+1)*D**2].set(Id)
            #---(x+1,y,1) link
            i = link_index(x+1, y, 1, Lx, Ly)
            v = v.at[i*D**2:(i+1)*D**2].set(Id)
            #---(x,y+1,0) link
            i = link_index(x, y+1, 0, Lx, Ly)
            v = v.at[i*D**2:(i+1)*D**2].set(-Id)
            #---(x,y,1) link
            i = link_index(x, y, 1, Lx, Ly)
            v = v.at[i*D**2:(i+1)*D**2].set(-Id)
            vs.append(v)
    return jnp.array(vs).T
#------------------------------------------------------------------------------
def compute_Qnv(Lx, Ly, D):
    r'''
    Input:
        Lx, Ly  : lattice size
        D       : bond dimension (assumed uniform)
    Return:
        Qnv     : (Nk, Np-Ng) orthonormal complement of the gauge-kernel column space
                  (spans the directions along which the gauge vectors vanish)
    '''
    print('Computing Qnv')
    nv  = gv_kernel(Lx, Ly, D)   #full column rank
    Qnv = misc_j.colvec_complement(nv, method='qr')
    return Qnv
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['projective', 'M'])
def gauge_vectors(peps, projective=False, M=None):
    r'''
    Input:
        peps        : 2D list of 5-leg tensors: (p,l,r,d,u)
        projective  : True -> append the state itself as a gauge vector
        M           : if > 0, append the (1+x),(1+y)-weighted number-conservation vector
    Return:
        gv          : (Np, Ng) independent gauge vectors spanning the kernel of O
    '''
    Lx, Ly, D = len(peps), len(peps[0]), peps[0][0].shape[2]
    gv  = gauge_vectors_bare(peps)
    Qnv = compute_Qnv(Lx, Ly, D)
    gv  = gv @ Qnv   #make colvecs of gv independent
    if M is not None and M > 0:
        def _f(T):
            r'''
            A --> (1+x) A for s = 0
            A --> (1+y) A for s = 1
            Then (1+x)^(Lx*Ly-M) (1+y)^M = 1 ==> y/x = (M-Lx*Ly)/M
            Input:
                T : physical site tensor
            Return:
                weighted : particle-number gauge tangent tensor
            '''
            return jnp.stack([T[0], (M-Lx*Ly)/M *T[1]], axis=0)
        v1  = jax.tree.map(_f, peps)
        v1  = batch.to_vec(v1, batched=False)
        gv  = jnp.hstack([gv, v1[:,None]])
    if projective:
        v1  = batch.to_vec(peps, batched=False)
        v1  = v1/jnp.linalg.norm(v1)
        gv  = jnp.hstack([gv, v1[:,None]])
    return gv
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['projective', 'M'])
def preconditioner_O(peps, projective=True, M=None):
    r'''
    Input:
        peps    : 2D list of 5-leg tensors: (p,l,r,d,u)
    Return:
        Q       : A preconditioner to O
                  Q's column vectors are linearly independent and span the
                  orthogonal complement to the kernel of O, i.e. span the
                  row space of O.
    When solving Ox = b, one can solve for y s.t. OQ y = b, and let x = Qy.
    For any solution x*, x* + x0 is also a solution for any x0 in ker(Q).
    Thus, we restrict to x0 = 0, i.e. restricting x in the orthospace to ker(O).
    This is accomplished via parametrizing x = Qy with arbitrary y.

    O has a non-trivial kernel due to the tns gauge redundancy and the projective
    nature of the quantum states.
    '''
    print('Compile preconditioner_O()')
    gv  = gauge_vectors(peps, projective=projective, M=M)
    Q   = misc_j.colvec_complement(gv, method='qr') #use qr instead of svd, fast!!
    return Q

