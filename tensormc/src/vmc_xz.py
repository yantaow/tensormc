import os
import sys
import random
from functools import partial, cache
import numpy as np
import scipy as sp
from itertools import combinations
import time, math, parse, pickle
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import jax.profiler
import warnings
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
import tensormc.src.sr as sr
import tensormc.src.vmc as vmc
#------------------------------------------------------------------------------
hadmard = 1/jnp.sqrt(2) * jnp.array([[1,1],[1,-1]])
#------------------------------------------------------------------------------
def change_basis(peps):
    r'''
    Change the basis from X to Z.

    Input:
        peps    : nested list of tensors in the X basis
    Return:
        peps_x  : nested list of tensors in the Z basis
    '''
    Lx, Ly  = len(peps), len(peps[0])
    peps_x = []
    for x in range(Lx):
        mps = []
        for y in range(Ly):
            T   = peps[x][y]
            T   = jnp.tensordot(hadmard, T, [[1],[0]])
            mps.append(T)
        peps_x.append(mps)
    return peps_x
#------------------------------------------------------------------------------
def gd_energy(keys, ps, peps, gd_args, coups):
    r'''
    Basis-adaptive gradient: evaluate the X-basis piece on change_basis(peps)
    and the Z-basis piece on peps, each via the shared natural_gradient helper.

    Input:
        keys    : per-sample random keys
        ps      : pair of X- and Z-basis samples
        peps    : PEPS tensors
        gd_args : gradient and local-energy settings
        coups   : Hamiltonian couplings
    Return:
        keys    : updated random keys
        ps      : updated samples in both bases
        gx, gz  : X- and Z-basis gradients
        info    : combined energy and sampling statistics
    '''
    ps_x, ps_z = ps
    loc_args = gd_args['args_0']
    loc_args['coups']   = coups
    args_1  = gd_args['args_1']
    _precond = args_1.get('_precond', None)

    #----- x -----
    print('-'*5, 'x', '-'*5)
    peps_x  = change_basis(peps)
    loc_args['_loc_E'] = args_1['_loc_E_X']
    Qx  = _precond(peps_x) if _precond is not None else None
    keys, ps_x, gx, info_x = vmc.natural_gradient(keys, ps_x, peps_x, loc_args, args_1, coups, Q=Qx)
    #----- z -----
    print('-'*5, 'z', '-'*5)
    loc_args['_loc_E'] = args_1['_loc_E_Z']
    Qz  = _precond(peps) if _precond is not None else None
    keys, ps_z, gz, info_z = vmc.natural_gradient(keys, ps_z, peps, loc_args, args_1, coups, Q=Qz)
    #--------------
    info = info_z
    info['H_avg'] = info_z['H_avg'] + info_x['H_avg']
    info['H_std'] = jnp.sqrt(info_z['H_std']**2 + info_x['H_std']**2)
    info['H_ste'] = info['H_std']/jnp.sqrt(keys.shape[0])
    info['Z_avg'] = info_z['X_avg'] #must before X
    info['X_avg'] = info_x['X_avg']

    ps  = (ps_x, ps_z)
    return keys, ps, gx, gz, info
#------------------------------------------------------------------------------
def tvmc_RK(keys, ps, peps, dt, bs, cs, gd_args, _to_array=None, _descend=None, coups={}):
    r'''
    RK4:
    y = y0 + dt * sum_{i=0}^3 b_i gd_i
        where:
            gd_0 = gd(y0)
            gd_1 = gd(y0 + c_1 * gd_0)
            gd_2 = gd(y0 + c_2 * gd_1)
            gd_3 = gd(y0 + c_3 * gd_2)

    Input:
        keys, ps, peps : random keys, samples, and PEPS tensors
        dt              : integration step
        bs, cs          : Runge-Kutta weights and stage offsets
        gd_args         : gradient settings
        _to_array       : parameter-vector conversion callback
        _descend        : optional parameter update callback
        coups           : Hamiltonian couplings
    Return:
        keys, ps, peps, info : updated keys, samples, tensors, and statistics
    '''
    if _descend is None:
        _descend = partial(descend, to_array=_to_array)

    t0      = coups.get('t', 0)
    gx      = 0 #final Runge Kutta gradient
    gz      = 0
    for i, (b, c) in enumerate(zip(bs, cs)):
        if len(bs) > 1: print('-'*10, 't:', t0+c*abs(dt), 'RK i:', i, '-'*10)
        peps_       = peps if i == 0 else _descend(peps, gx_, gz_, dt * c)
        coups['t']  = t0 + c * abs(dt)  #for time-dependent Hamiltonian
        keys, ps, gx_, gz_, info_ = gd_energy(keys, ps, peps_, gd_args, coups=coups)
        gx          += gx_ * b
        gz          += gz_ * b
        if i == 0:
            info = info_
    peps = _descend(peps, gx, gz, dt)
    coups['t'] = t0 + abs(dt)
    return keys, ps, peps, info
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['to_array'])
def descend(peps, gx, gz, dt, to_array):
    r'''
    Input:
        peps    : 2D list of jnp-arrays
        gx, gz  : Np-vectors of X- and Z-basis gradients
        dt      : time step
        to_array: callback converting gradient vectors to PEPS tensors
    Return:
        peps    : peps - dt * (change_basis(gx) + gz)
    '''
    gx      = to_array(gx, peps)
    gz      = to_array(gz, peps)
    gx      = change_basis(gx)  #hadmard is hermitian
    peps    = jax.tree.map(lambda p, dp: p - dt*dp, peps, gx)
    peps    = jax.tree.map(lambda p, dp: p - dt*dp, peps, gz)
    return peps
