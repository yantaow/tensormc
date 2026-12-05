import sys
import random
import math
import numpy as np
import scipy as sp
import time, math
import jax
import jax.numpy as jnp
import copy
import tensormc.misc as misc
#------------------------------------------------------------------------------
def tfd_to_pure(peps):
    r'''
    Merge the two physical legs of every PEPS tensor.

    Input:
        peps    : nested list of tensors with shape (p,q,l,r,d,u)
    Return:
        peps_   : nested list of tensors with shape (p*q,l,r,d,u)
    '''
    Lx, Ly  = len(peps), len(peps[0])
    peps_   = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            shp = peps[x][y].shape
            col.append(peps[x][y].reshape((-1,) + shp[2:]))
        peps_.append(col)
    return peps_
#------------------------------------------------------------------------------
def get_ps(Nb, Lx, Ly, M=-1, exact=False, configs=None, spinful=False, Mu=None, Md=None):
    r'''
    Build the initial samples.
    Input:
        Nb      : number of samples
        Lx, Ly  : lattice size
        M       : occupied sites per sample; negative for unconstrained binary samples
        exact   : enumerate all configurations instead of sampling
        configs : precomputed list of occupied-site configurations (exact, non-spinful)
        spinful : two-species (up/down) samples; Mu/Md give the occupations
        Mu, Md  : up/down occupations for spinful samples
    Return:
        ps      : (Lx, Ly, Nb) int samples
    '''
    ps  = np.zeros([Lx, Ly, Nb], dtype=int)
    for n in range(Nb):
        if exact:
            assert not spinful
            S = ss_from_config(Lx, Ly, configs[n])
        elif spinful:
            Su  = ss_from_config(Lx, Ly, np.random.choice(Lx*Ly, Mu, replace=False))
            Sd  = ss_from_config(Lx, Ly, np.random.choice(Lx*Ly, Md, replace=False))
            S   = 3*Su + Sd - 2 * Su * Sd
        elif M < 0:
            S = np.reshape([np.random.randint(0, 2) for i in range(Lx*Ly)], (Lx, Ly))
        else:
            S = ss_from_config(Lx, Ly, np.random.choice(Lx*Ly, M, replace=False))
        ps[:, :, n] = S
    return ps
#------------------------------------------------------------------------------
def ss_from_config(Lx, Ly, config, ndim=2):
    r'''
    Input:
        Lx, Ly  : lattice size
        config  : list of occupied-site flat indices (0 <= i < Lx*Ly)
        ndim    : returned shape -- 2 for (Lx, Ly), 1 for (Lx*Ly,)
    Return:
        ps      : (Lx, Ly) or (Lx*Ly,) int32 array of 0/1 with 1 at each config index
    '''
    ps = np.zeros(Lx*Ly, dtype=np.int32)
    for i in config:
        ps[i] = 1
    if ndim == 2:
        return ps.reshape([Lx, Ly])
    elif ndim == 1:
        return ps.reshape([Lx*Ly])
    else:
        raise ValueError
#------------------------------------------------------------------------------
def to_array(V, O, Lx, Ly):
    r'''
    O is NOT changed. O provides the shape information.

    Input:
        V       : flat parameter vector
        O       : nested tensor list providing output shapes
        Lx, Ly  : lattice size
    Return:
        V_array : (Lx, Ly) nested list of reshaped tensors
    '''
    i       = 0
    V_array = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            shape   = O[x][y].shape
            dim     = np.prod(shape)
            col.append(jnp.reshape(V[i:i+dim], shape))
            i       += dim
        V_array.append(col)
    return V_array
#------------------------------------------------------------------------------
def euclidean_descent(peps, egrad, dt, Lx=None, Ly=None):
    r'''
    Update every PEPS tensor in place by a Euclidean gradient step.

    Input:
        peps    : nested list of PEPS tensors, modified in place
        egrad   : nested list of gradients with matching shapes
        dt      : step size
        Lx, Ly  : optional lattice dimensions (inferred from peps)
    Return:
        peps    : updated nested list
    '''
    Lx  = len(peps)
    Ly  = len(peps[0])
    for x in range(Lx):
        for y in range(Ly):
            peps[x][y] = peps[x][y] - dt * egrad[x][y]
    return peps
#------------------------------------------------------------------------------
def np_to_jnp(M, ndim=2):
    r'''
    Always return a list when M is not None.

    Input:
        M       : nested list of NumPy tensors, or None
        ndim    : nesting depth (1, 2, or 3)
    Return:
        M_jnp   : nested list of JAX tensors, or None
    '''
    if M is None:
        return None
    elif ndim == 2:
        M_jnp = []
        for x in range(len(M)):
            col_jnp  = []
            for y in range(len(M[x])):
                col_jnp.append(jnp.array(M[x][y]))
            M_jnp.append(col_jnp)
        return M_jnp
    elif ndim == 3:
        M_jnp = []
        for x in range(len(M)):
            col_jnp  = []
            for y in range(len(M[x])):
                col_jnp.append([jnp.array(t) for t in M[x][y]])
            M_jnp.append(col_jnp)
        return M_jnp
    elif ndim == 1:
        col_jnp = []
        for m in M:
            col_jnp.append(jnp.array(m))
        return col_jnp
    else:
        raise ValueError
#------------------------------------------------------------------------------
def jnp_to_np(M):
    r'''
    Input:
        M   : (Lx, Ly) nested list of jnp tensors
    Return:
        (Lx, Ly) nested list of the same tensors cast to numpy
    '''
    Lx  = len(M)
    Ly  = len(M[0])
    peps_np = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            col.append(np.array(M[x][y]))
        peps_np.append(col)
    return peps_np
#------------------------------------------------------------------------------
def estimate_memory(peps):
    r'''
    Print PEPS and boundary-environment memory estimates in GiB. Diagnostic only; relies on
    module-level Lx, Ly, key, Dl, Dr, biter, N_batch, and batch_nojit being defined by the caller.
    Input:
        peps    : nested list of PEPS tensors
    Return:
        None
    '''
    mem = 0
    for x in range(Lx):
        for y in range(Ly):
            mem += peps[x][y].nbytes

    keys    = jax.random.split(key, 1) #make this an input and update constantly
    Ss      = np.zeros([Lx, Ly, 1], dtype=int)
    _, RE, _, _, _ = batch_nojit.SL_env(keys, peps, Ss, Dr, biter=biter, side='R')
    _, LE, _, _, _ = batch_nojit.SL_env(keys, peps, Ss, Dl, biter=biter, side='L')

    mem_env = np.sum([[T.nbtyes for T in col] for col in RE])
    mem_env += np.sum([[T.nbtyes for T in col] for col in LE])

    print('PEPS mem :', mem/(1024**3), 'Gb')
    print('env mem  :', mem_env/(1024**3) * N_batch, 'Gb')
    print('hole mem :', mem/(1024**3) * N_batch, 'Gb')
#------------------------------------------------------------------------------
def replace_nan(x):
    r'''
    Zero the whole array if it contains any NaN.
    Input:
        x       : array
    Return:
        x       : x, or zeros if any entry of x is NaN
    '''
    return jax.lax.select(jnp.any(jnp.isnan(x)), jnp.zeros_like(x), x)
#------------------------------------------------------------------------------
def random_peps(Lx, Ly, chi, dtype, d=2, dist='uniformP', tfd=False):
    r'''
    Random PEPS with open boundaries (boundary bonds have dimension 1).
    Input:
        Lx, Ly  : lattice size
        chi     : bulk bond dimension
        dtype   : tensor dtype
        d       : physical dimension
        dist    : distribution passed to misc.normalized_random
        tfd     : True for (d, d, l, r, d, u) tensors, else (d, l, r, d, u)
    Return:
        peps    : (Lx, Ly) nested list of JAX tensors
    '''
    peps    = []
    for x in range(Lx):
        col = []
        for y in range(Ly):
            chi_l = 1 if x == 0     else chi
            chi_r = 1 if x == Lx-1  else chi
            chi_d = 1 if y == 0     else chi
            chi_u = 1 if y == Ly-1  else chi
            if tfd:
                T = misc.normalized_random([d, d, chi_l, chi_r, chi_d, chi_u], dist=dist, dtype=dtype)
            else:
                T = misc.normalized_random([d, chi_l, chi_r, chi_d, chi_u], dist=dist, dtype=dtype)
            col.append(T)
        peps.append(col)
    peps    = np_to_jnp(peps) #list of np to list of jnp
    return peps

