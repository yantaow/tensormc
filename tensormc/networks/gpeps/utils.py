import sys
import random
import math
import numpy as np
import scipy as sp
import time, math
import jax
import jax.numpy as jnp
import copy
import itertools
import tensormc.misc as misc
import tensormc.networks.peps.utils as util

#------------------------------------------------------------------------------
def get_ps(N, M, Lx, Ly, Nb, exact):
    r'''
    Sample matter occupations and gauge fields.

    Input:
        N       : gauge modulus
        M       : number of occupied sites, or negative for even parity
        Lx, Ly  : lattice size
        Nb      : number of samples
        exact   : enumerate all configurations instead of sampling randomly
    Return:
        ps      : (Lx, Ly, Nb) matter occupations
        ns      : (Lx, Ly, 2, Nb) gauge fields
    '''
    ps  = np.zeros([Lx, Ly, Nb], dtype=int)
    ns  = np.zeros([Lx, Ly, 2, Nb], dtype=int)
    if exact:
        dim_v   = N**((Lx-1)*(Ly-1))
        dim_p   = math.comb(Lx*Ly, M)
        configs = list(itertools.combinations(range(Lx*Ly), M))
    for k in range(Nb):
        if exact:
            #k encoded as (kv, kp)
            kv  = k // dim_p
            kp  = k % dim_p
            S   = misc.to_base_N(kv, N, length=(Lx-1)*(Ly-1))
            v   = np.reshape(S, [Lx-1,Ly-1])
            cf  = configs[kp]
            p   = util.ss_from_config(Lx, Ly, cf)
        else:
            v   = np.random.randint(0, high=N, size=[Lx-1,Ly-1])
            if M >= 0:
                p   = util.ss_from_config(Lx, Ly, np.random.choice(Lx*Ly, M, replace=False))
            else:
                p = [np.random.randint(0, 2) for i in range(Lx*Ly-1)]
                p += [np.sum(p) % 2]
                p = np.reshape(p, [Lx,Ly])
                assert np.sum(p) % 2 == 0
        ps[:,:,k]   = p
        ns[:,:,:,k] = solve_gauge_fields(Lx, Ly, p, v, N, active='H')
    return util.np_to_jnp(ps, ndim=2), util.np_to_jnp(ns, ndim=3)
#------------------------------------------------------------------------------
def solve_gauge_fields(Lx, Ly, ps, vs, N, active='H'):
    r'''
    Complete gauge fields on the lattice from sampled links.

    Input:
        Lx, Ly  : lattice size
        ps      : (Lx, Ly) matter occupations, or None
        vs      : (Lx-1, Ly-1) sampled gauge fields
                  For active='H', links to the right of (x,y) on the first
                  Ly-1 rows; for active='V', vertical links on the first
                  Lx-1 columns.
        N       : gauge modulus
        active  : orientation of sampled links
    Return:
        ns      : (Lx, Ly, 2) gauge fields on the entire lattice
    '''
    ns = np.zeros([Lx, Ly, 2], dtype=int)

    if active == 'H':
        for x in range(Lx-1):
            for y in range(Ly-1):
                ns[x][y][0] = vs[x][y]

        #Solve for gauge fields on vertical links
        for y in range(Ly-1):
            for x in range(Lx):
                '''
                        ^
                        |
                        nU
                        |
                --nL-->(x,y)--nR-->
                      / ^
                     /  |
                    p   nD
                        |
                solve for nR given nD, nU, and nL:
                    CdagC + nL + nD - nU - nR = P(x,y) modulo N
                '''
                #This works because everything below has already been updated
                nD = ns[x][y-1][1]
                nL = ns[x-1][y][0]
                nR = ns[x][y][0]
                p  = ps[x][y] if ps is not None else 0
                P  = sys.Qs[x][y]
                nU = (p + nL + nD - nR - P) % N
                ns[x][y][1] = nU

        #Solve for gauge fields on the last row
        y = Ly - 1
        for x in range(Lx-1):
            '''
                   |
                   nU
                   |
            --nL--(x,y)--nR--
                   |
                   nD
                   |
            solve for nR given nD, nU, and nL:
                0 + nL + nD - nU - nR = P(x,y) modulo N
            '''
            nD = ns[x][y-1][1]
            nL = ns[x-1][y][0]
            nU = ns[x][y][1]
            p  = ps[x][y] if ps is not None else 0
            P  = sys.Qs[x][y]
            nR = (p + nL + nD - nU - P) % N
            ns[x][y][0] = nR
    return ns
#------------------------------------------------------------------------------
def apply_Bp(peps, x, y, N=2):
    r'''
    Apply a sigma^z on the right link of site (0, 0) of a Z2 gauge PEPS.
    Input:
        peps    : nested list of (charge, data) pairs, modified in place
        x, y    : site index, must be (0, 0)
        N       : gauge modulus, must be 2
    Return:
        peps    : updated nested list
    '''
    assert (N, x, y) == (2, 0, 0)
    shp_ch, data = peps[x][y]
    assert data.ndim == 6 and len(shp_ch) == 5
    data    = np.array(data)
    data[1] *= -1
    data    = jnp.array(data)
    peps[x][y] = (shp_ch, data)
    return peps
#------------------------------------------------------------------------------
def random_peps(Lx, Ly, N, D, p_dim=1, dist='uniformP'):
    r'''
    Input:
        Lx, Ly  : lattice size
        N       : ZN gauge field
        D       : data bond dimension; GI-PEPS has bond dimension N*D
        p_dim   : matter field bond dimension
    Return:
        peps    : 2D list of (data, shp_ch)
                  data  : 6-leg tensor of shape (Nc,1,D,D,D,D) in the bulk
                  shp_ch: 5-lenth vector = [p_dim, N, N, N, N] in the bulk
    '''
    qconj   = np.array([1,1,-1,1,-1])
    peps    = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            chs = []
            nl  = 1 if x == 0 else N
            nr  = 1 if x == Lx-1 else N
            nd  = 1 if y == 0 else N
            nu  = 1 if y == Ly-1 else N
            shp_ch  = [p_dim, nl, nr, nd, nu]
            Nc  = np.prod(shp_ch) // N

            r''' Old definition of lgt peps:

            Ds  = [nm, nl, nr, nd, nu]
            ranges  = [range(n) for n in Ds]
            for ch in itertools.product(*ranges):
                q   = np.sum(np.array(ch) * qconj)
                if q % N == Qs[x][y] % N:
                    chs.append(ch)
            Nc  = len(chs)
            peps[x][y]  = (jnp.array(data), jnp.array(chs)) #chs: (Nc,5)
            '''
            Dm  = 1 #matter bond dimension per charge sector: spinless and flavorless
            Dl  = 1 if x == 0 else D
            Dr  = 1 if x == Lx-1 else D
            Dd  = 1 if y == 0 else D
            Du  = 1 if y == Ly-1 else D
            shp = [Nc, Dm, Dl, Dr, Dd, Du]
            if dist == 'ones':
                data = np.ones([Nc, Dm, Dl, Dr, Dd, Du], dtype=sys.DTYPE)
            else:
                data = misc.normalized_random(shp, dist=dist, dtype=sys.DTYPE)
            data    = jnp.array(data)   #(Nc,1,D,D,D,D) in the bulk
            shp_ch  = jnp.array(shp_ch) #(p_dim,N,N,N,N) in the bulk
            #col.append((data, shp_ch))
            col.append((shp_ch, data))
        peps.append(col)
    return peps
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
#------------------------------------------------------------------------------
#  def descend(peps, gd, dt):
#      r'''
#      return a new peps, does not change peps
#      '''
#      gd  = to_array(gd, peps)
#      def _f(A, g):
#          return A[0], A[1] - dt * g
#      def is_leaf(o):
#          return isinstance(o, tuple)
#      return jax.tree.map(_f, peps, gd, is_leaf=is_leaf)
#------------------------------------------------------------------------------
def drop_charge(peps):
    r'''
    Return a new PEPS with only its data tensors; do not change peps.

    Input:
        peps    : nested list of (charge, data) pairs
    Return:
        data    : nested list of data tensors
    '''
    def _f(A):
        r'''
        Input:
            A : charge and site tensor
        Return:
            tensor : site tensor without its charge label
        '''
        return A[1]
    def is_leaf(o):
        r'''
        Input:
            o : candidate pytree node
        Return:
            leaf : whether the node is a charge-tensor pair
        '''
        return isinstance(o, tuple)
    return jax.tree.map(_f, peps, is_leaf=is_leaf)
#------------------------------------------------------------------------------
def LR_invert(peps):
    r'''
    Flip the left and right legs of a PEPS copy.

    Input:
        peps    : nested list of (charge, data) pairs
    Return:
        Phi_I   : horizontally reflected nested list
    '''
    Phi_I = []
    for col in peps[::-1]:
        cmps = []
        for T in col:
            #data, chs   = T
            chs, data   = T
            data_inv    = jnp.transpose(data, [0, 1, 3, 2, 4, 5])
            chs_inv     = chs.at[:, [1,2]].set(chs[:,[2,1]])
            #T_inv       = [data_inv, chs_inv]
            T_inv       = [chs_inv, data_inv]
            cmps.append(T_inv)
        Phi_I.append(cmps)
    return Phi_I
#------------------------------------------------------------------------------
def LR_invert_ns(ns):
    r'''
    Input:
        ns: [Lx, Ly, 2, Nb]
    Return:
        The LR_invert version of the gauge fields

    Given a rank-4 jnp array ns, with indices ns[x][y][a][k].
    Take nn = ns[::-1]. Construct R such that R[x][y][0][k] = nn[x+1][y][0][k]
        and R[-1][y][0][k] = 0, and R[x][y][1][k] = nn[x][y][1][k]
    '''
    nn  = ns[::-1]
    Lx  = len(ns)
    Ly  = len(ns[0])
    Nb  = ns[0][0][0].shape[0]
    R   = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            if x == Lx - 1:
                T0 = jnp.zeros((Nb,), dtype=jnp.int64)
            else:
                T0  = nn[x+1][y][0]
            T1  = nn[x][y][1]
            col.append([T0, T1])
        R.append(col)
    return R

