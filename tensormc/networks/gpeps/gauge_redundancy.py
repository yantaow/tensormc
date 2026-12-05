import os
import sys, jax
import numpy as np
import scipy as sp
import time, math, parse
import jax.numpy as jnp
from functools import partial
import tensormc.misc_jax as misc_j
import tensormc.networks.gpeps.batch as batch
import tensormc.networks.peps.batch as batch_dense
import tensormc.networks.gpeps.utils as util
#------------------------------------------------------------------------------
def ch_from_ch_i(i, shp_ch, N=2):
    r'''
    Invert ch_i = to_i(ch, shp_ch) // N.
    Gauge condition:
        n0 + n1 + n2 + n3 + n4 == 0 mod N
    Input:
        i       : scalar ch_i
        shp_ch  : length-5 shape tuple/list
        N       : gauge modulus
    Return:
        ch      : (5,) charge vector
    '''
    ks = jnp.arange(N)
    full_is = i * N + ks
    candidates = jnp.array(jnp.unravel_index(full_is, shp_ch)).T  #(N,5)
    good = (jnp.sum(candidates, axis=1) % N) == 0
    return candidates[jnp.argmax(good)] #assumes exactly one valid candidate
#------------------------------------------------------------------------------
def ch_from_ch_i_batch(ch_i, shp_ch, N=2):
    r'''
    Input:
        ch_i    : batch of flattened charge indices
        shp_ch  : charge dimensions of each site tensor
        N       : gauge modulus
    Return:
        ch      : batch of charge vectors
    '''
    return jax.vmap(lambda i: ch_from_ch_i(i, shp_ch, N))(ch_i)
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['leg', 'order', 'N'])
def get_AE(A, leg, order, N=2):
    r'''
    Input:
        A   : (Nc, p, l, r, d, u)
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
    #A, chs = A
    shp_ch, A = A
    chi = A.shape[leg+1]
    Nc  = A.shape[0]

    AEs = []
    for n in range(N):
        ics = np.arange(Nc)
        chs = ch_from_ch_i_batch(ics, shp_ch, N=N) #(Nc, 5)
        hit  = (chs[:,leg] == n)
        mask = hit[:,None,None,None,None,None]
        for i in range(chi):
            for j in range(chi):
                E = jnp.zeros([chi, chi], dtype=jnp.float64)
                E = E.at[i,j].set(1)
                if order == 'AE':
                    AE  = misc_j.mT(E, A, leg+1, order='Tm')
                elif order == 'EA':
                    AE  = misc_j.mT(E, A, leg+1, order='mT')
                AE  = jnp.where(mask, AE, jnp.zeros_like(A))
                AEs.append(AE)
    AEs = jnp.array(AEs)
    return AEs
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['N'])
def gauge_vectors_bare(peps, N=2):
    r'''
    Input:
        peps    : peps[x][y] = data, chs

    Return:
        gv      : (Np, Ng)  #Ng = number of gauge vectors
                  each column vector of gv is a null vector to O
                  col(gv) \subset kernel of O
    Intermediate:
        Label a right link of (x,y) as (x,y,0); top link as (x,y,1)
    '''
    Lx  = len(peps)
    Ly  = len(peps[0])
    gvs = []
    chi = peps[0][0][1].shape[3] #(Nc,p,l,r,d,u)
    dim = N * chi**2
    def _func(T):
        r'''
        Input:
            T : site tensor
        Return:
            zeros : batched zero gauge tangents for this site
        '''
        return jnp.zeros((dim,) + T[1].shape, dtype=T[1].dtype)
    def is_leaf(o):
        r'''
        Input:
            o : candidate pytree node
        Return:
            leaf : whether the node is a charge-tensor pair
        '''
        return isinstance(o, tuple)
    #----horizontal links----
    for x in range(Lx-1):
        for y in range(Ly):
            tmp         = jax.tree.map(_func, peps, is_leaf=is_leaf)
            tmp[x][y]   = get_AE(peps[x][y], leg=2, order='AE', N=N)
            tmp[x+1][y] = -get_AE(peps[x+1][y], leg=1, order='EA', N=N)
            gv          = batch_dense.to_vec(tmp) #batch size = N * chi**2
            gvs.append(gv)
    #----vertical links----
    for x in range(Lx):
        for y in range(Ly-1):
            tmp         = jax.tree.map(_func, peps, is_leaf=is_leaf)
            tmp[x][y]   = get_AE(peps[x][y], leg=4, order='AE', N=N)
            tmp[x][y+1] = -get_AE(peps[x][y+1], leg=3, order='EA', N=N)
            gv          = batch_dense.to_vec(tmp) #Z2 of D**2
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
def gv_kernel(Lx, Ly, D, N=2):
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
    vs  = []
    chi = D // N
    dim = N * (D//N)**2
    Ng  = (Lx*(Ly-1) + Ly*(Lx-1)) * dim

    Id  = jnp.eye(chi, dtype=jnp.float64).reshape([-1])  #identity vec
    Id  = jnp.tile(Id, N)
    for x in range(Lx-1):
        for y in range(Ly-1):
            v = jnp.zeros([Ng], dtype=jnp.float64)
            #---(x,y,0) link
            i = link_index(x, y, 0, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(Id)
            #---(x+1,y,1) link
            i = link_index(x+1, y, 1, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(Id)
            #---(x,y+1,0) link
            i = link_index(x, y+1, 0, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(-Id)
            #---(x,y,1) link
            i = link_index(x, y, 1, Lx, Ly)
            v = v.at[i*dim:(i+1)*dim].set(-Id)
            vs.append(v)
    return jnp.array(vs).T
#------------------------------------------------------------------------------
def compute_Qnv(Lx, Ly, D, N=2):
    r'''
    Input:
        Lx, Ly  : lattice size
        D       : bond dimension
        N       : gauge modulus
    Return:
        Qnv     : orthonormal complement of plaquette redundancies
    '''
    nv  = gv_kernel(Lx, Ly, D, N=N)  #full column rank
    Qnv = misc_j.colvec_complement(nv, method='qr')
    return Qnv
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['projective', 'M', 'N'])
def gauge_vectors(peps, projective=False, M=None, N=2):
    r'''
    Input:
        peps        : charge-aware PEPS tensors
        projective  : include the global-scale gauge mode
        M           : particle number for an optional number-gauge mode
        N           : gauge modulus
    Return:
        gv          : independent gauge tangent vectors as columns
    '''
    Lx, Ly, D = len(peps), len(peps[0]), peps[0][0][1].shape[3] * N
    gv  = gauge_vectors_bare(peps, N=N)
    Qnv = compute_Qnv(Lx, Ly, D, N=N)
    gv  = gv @ Qnv   #make colvecs of gv independent
    if M is not None and M > 0:
        def _f(T):
            r'''
            Input:
                T : charge-aware physical site tensor
            Return:
                weighted : particle-number gauge tangent at this site
            '''
            r'''
            A --> (1+x) A for s = 0
            A --> (1+y) A for s = 1
            Then (1+x)^(Lx*Ly-M) (1+y)^M = 1 ==> y/x = (M-Lx*Ly)/M
            '''
            Nc  = T.shape[0]  #first half have p = 0; second half have p = 1
            return jnp.stack([T[:Nc//2], (M-Lx*Ly)/M *T[Nc//2:]], axis=1)
        v1  = jax.tree.map(_f, util.drop_charge(peps))
        v1  = batch_dense.to_vec(v1, batched=False)
        gv  = jnp.hstack([gv, v1[:,None]])
    if projective:
        v1  = batch_dense.to_vec(util.drop_charge(peps), batched=False)
        v1  = v1/jnp.linalg.norm(v1)
        gv  = jnp.hstack([gv, v1[:,None]])
    return gv
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['M', 'N', 'projective'])
def preconditioner_O(peps, M=None, projective=True, N=2):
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
    gv  = gauge_vectors(peps, projective=projective, M=M, N=N)
    Q   = misc_j.colvec_complement(gv, method='qr') #use qr instead of svd, fast!!
    return Q

