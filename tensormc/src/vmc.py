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
#------------------------------------------------------------------------------
_append = lambda a, b: jnp.append(a, b, axis=0)
# host-copy only when concrete; under jit tracing leave the tracer untouched so
# compute_local can be fused into a jitted step (np.array() rejects tracers).
def _to_host(a):
    r'''
    Input:
        a       : concrete JAX array or traced value
    Return:
        a       : NumPy array when concrete, otherwise the original tracer
    '''
    try:
        return np.array(a)
    except jax.errors.TracerArrayConversionError:
        return a
#------------------------------------------------------------------------------
def _traced(x):
    r'''
    Input:
        x       : scalar value to inspect
    Return:
        traced  : whether x is a JAX boolean tracer
    '''
    try:
        bool(x)
        return False
    except jax.errors.TracerBoolConversionError:
        return True
#------------------------------------------------------------------------------
from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as _PS
from jax.sharding import AxisType as _AxisType
# Auto (not the jax>=0.10 Explicit default): keeps gather sharding inference working and matches
# the ps/keys mesh in the run files. See peps/tensor.py:slice_p. (axis_types kwarg accepted on 0.6.2)
_mesh = jax.make_mesh((jax.local_device_count(),), ("batch",), axis_types=(_AxisType.Auto,))
_MULTI_GPU = jax.local_device_count() > 1

# Deferred all-reduce: accumulate UN-reduced per-device partials (psum once at the end).
# donate odo so XLA reuses the same (Np,Np) buffer each call -> no fragmentation, and
# NO collective inside the loop (the 9 redundant 22GiB all-reduces collapse to 1).
if _MULTI_GPU:
    @partial(jax.jit, donate_argnums=(0,))
    def _accum_odo(odo, o_):
        r'''
        Input:
            odo : per-device accumulated derivative Gram matrix
            o_  : sharded derivative batch
        Return:
            odo : updated per-device Gram matrix
        '''
        f = lambda odo, o_: odo + o_.conj().T @ o_
        return shard_map(f, _mesh, in_specs=(_PS(), _PS("batch", None)),
                         out_specs=_PS(), check_rep=False)(odo, o_)

    @partial(jax.jit, donate_argnums=(0,))
    def _accum_odH(odH, o_, H_):
        r'''
        Input:
            odH : per-device accumulated derivative-energy product
            o_  : sharded derivative batch
            H_  : sharded local energies
        Return:
            odH : updated per-device product
        '''
        f = lambda odH, o_, H_: odH + o_.conj().T @ H_
        return shard_map(f, _mesh, in_specs=(_PS(), _PS("batch", None), _PS("batch")),
                         out_specs=_PS(), check_rep=False)(odH, o_, H_)

    def _init_odo(o_):
        r'''
        Input:
            o_  : sharded derivative batch
        Return:
            odo : per-device derivative Gram matrix
        '''
        f = lambda o_: o_.conj().T @ o_
        return shard_map(f, _mesh, in_specs=(_PS("batch", None),),
                         out_specs=_PS(), check_rep=False)(o_)

    def _init_odH(o_, H_):
        r'''
        Input:
            o_  : sharded derivative batch
            H_  : sharded local energies
        Return:
            odH : per-device derivative-energy product
        '''
        f = lambda o_, H_: o_.conj().T @ H_
        return shard_map(f, _mesh, in_specs=(_PS("batch", None), _PS("batch")),
                         out_specs=_PS(), check_rep=False)(o_, H_)

    @jax.jit
    def _psum_batch(x):
        r'''
        Input:
            x   : per-device partial result
        Return:
            sum : partial results summed across the batch mesh
        '''
        return shard_map(lambda x: jax.lax.psum(x, "batch"), _mesh,
                         in_specs=_PS(), out_specs=_PS(), check_rep=False)(x)
else:
    # Single device: shard_map/psum are no-ops (mesh "batch" has size 1). Un-jitted eager
    # shard_map added heavy per-step overhead (the slow "accum"), and jax>=0.10 rejects the
    # in_specs against a P(None,None) input. Plain jitted matmuls are identical and fast.
    @partial(jax.jit, donate_argnums=(0,))
    def _accum_odo(odo, o_):
        r'''
        Input:
            odo : accumulated derivative Gram matrix
            o_  : derivative batch
        Return:
            odo : updated Gram matrix
        '''
        return odo + o_.conj().T @ o_

    @partial(jax.jit, donate_argnums=(0,))
    def _accum_odH(odH, o_, H_):
        r'''
        Input:
            odH : accumulated derivative-energy product
            o_  : derivative batch
            H_  : local energies
        Return:
            odH : updated derivative-energy product
        '''
        return odH + o_.conj().T @ H_

    @jax.jit
    def _init_odo(o_):
        r'''
        Input:
            o_  : derivative batch
        Return:
            odo : derivative Gram matrix
        '''
        return o_.conj().T @ o_

    @jax.jit
    def _init_odH(o_, H_):
        r'''
        Input:
            o_  : derivative batch
            H_  : local energies
        Return:
            odH : derivative-energy product
        '''
        return o_.conj().T @ H_

    @jax.jit
    def _psum_batch(x):
        r'''
        Input:
            x   : single-device partial result
        Return:
            x   : unchanged result
        '''
        return x
#------------------------------------------------------------------------------
def compute_local(keys,
        ps,
        peps,
        exact,
        Ns,
        _mcmc,
        _SL_env,
        _SL_o,
        _loc_E=None,
        _SL_fid=None,
        col=2,
        coups=None,
        burn=0,
        gap=1,
        smallo=True,
        verbose=False,
        ):
    r'''
    Sample and accumulate the local energies and derivatives for minSR / full-SR.

    Input:
        keys, ps, peps : random keys, samples, and network tensors
        exact, Ns      : exact-sampling flag and number of sweeps
        _mcmc          : sampling callback
        _SL_env, _SL_o : environment and derivative callbacks
        _loc_E         : local-energy callback
        _SL_fid, col   : optional fidelity callback and environment mode
        coups          : Hamiltonian couplings
        burn, gap      : burn-in sweeps and measurement interval
        smallo, verbose : derivative layout and diagnostic output flags
    Return:
        keys, ps        : updated random keys and samples
        P               : normalized sample weights
        o, H            : derivatives and local energies
        info            : sampling and energy statistics
    '''
    if exact:
        Ns      = 1
        burn    = 0
    ta      = time.time()
    Lx, Ly  = len(ps), len(ps[0])
    Nb      = keys.shape[0]
    N_accum = 0
    env     = {}
    for n in range(1, Ns+1):
        t0  = misc_j.get_time()
        if exact:
            keys, env['LE'], _, epsLE, infoL = _SL_env(keys, peps, ps, side='L')
            P_  = jnp.abs(infoL['amp'])**2
        else:
            keys, ps, env   = _mcmc(keys, peps, ps, env=env)
            P_  = jnp.ones((Nb,), dtype=jnp.int64)
        t1  = misc_j.get_time(keys)
        if n > burn and n % gap == 0:
            if 'RE' not in env:
                keys, env['RE'], _, epsE, infoR = _SL_env(keys, peps, ps, side='R') #for SL_o
            if 'LE' not in env:
                keys, env['LE'], _, epsE, infoL = _SL_env(keys, peps, ps, side='L') #for SL_o
            if col == 1:
                keys, env['TE'], *_ = _SL_env(keys, peps, ps, side='T')
                keys, env['BE'], *_ = _SL_env(keys, peps, ps, side='B')
            t2      = misc_j.get_time(keys)
            loc_out = _loc_E(peps, ps, env, coups=coups)
            if len(loc_out) == 3:
                H_, X_, o_ = loc_out
                t3      = misc_j.get_time((H_, o_))
                t4      = t3
            else:
                H_, X_  = loc_out
                t3      = misc_j.get_time(H_)
                o_      = _SL_o(peps, ps, env)
                t4      = misc_j.get_time(o_)
            X_      = jnp.moveaxis(X_, -1, 0)
            H_, o_  = misc_j.to_DP(H_), jax.tree.map(misc_j.to_DP, o_)
            if N_accum == 0:
                H, P, X, o = H_, P_, X_, o_
                if smallo:
                    p   = ps
            else:
                H   = _append(H, H_)
                P   = _append(P, P_)
                X   = _append(X, X_)
                if smallo:
                    o   = jax.tree.map(_append, o, o_)
                    p   = jax.tree.map(_append, p, ps)
                else:
                    o   = _append(o, o_)
            N_accum += 1
            if verbose:
                print('-'*5, 'n:', n, '-'*5)
                print('p_accpt  :', env.get('p_accpt', 1))
                print('H_std_   :', jnp.std(H_.real))
                print('H_avg_   :', jnp.mean(H_.real))
                #print('epsL_MC  :', np.array(env.get('epsL_MC',[])))
                #print('epsR_env :', np.array(epsE))
                misc.print_t(t1 - t0, 'mcmc')
                print(f'eval t   : {t4-t1:.4f} = {t2-t1:.2f}(env) + {t3-t2:.2f}(H_loc) + {t4-t3:.2f}(o)')
                misc_j.show_mem('env mem  ', env)
                misc_j.show_mem('o mem    ', o)
    lossL   = jnp.zeros([Lx, 1]) if _SL_fid is None else 1-_SL_fid(peps, ps, env['LE'])
    epsL    = _to_host(env.get('epsL_MC',[]))
    p_acpt  = env.get('p_accpt', 1)
    del o_, H_, P_, X_, env
    H_std   = jnp.std(H.real)
    H_avg   = jnp.average(H, axis=0, weights=P)
    X_avg   = jnp.average(X, axis=0, weights=P)
    P       = P/jnp.sum(P)
    info    = {'H_avg'  : H_avg,
               'H_std'  : H_std,
               'H_ste'  : H_std/jnp.sqrt(H.shape[0]),
               'X_avg'  : X_avg,
               'p_accpt': p_acpt,
               'epsRE'  : _to_host(epsE),
                'lossL'  : jnp.mean(lossL, axis=1),
                }
    if smallo:
        o   = (o, p)
    if verbose:
        if _SL_fid is not None:
            print('lossL min:', jnp.min(lossL, axis=1))
            print('lossL avg:', jnp.mean(lossL, axis=1))
            print('lossL max:', jnp.max(lossL, axis=1))
        print('epsL     :', epsL)
        print('Havg     :', H_avg)
    if not _traced(H_avg):
        assert not jnp.isnan(H_avg), "H_avg contains NaN in compute_local"
    return keys, ps, P, o, H, info
#------------------------------------------------------------------------------
def average_local(keys, ps, peps,
        exact,
        Ns,
        _mcmc,
        _SL_env,
        _SL_o,
        _loc_E,
        _SL_fid=None,
        col=2,
        coups=None,
        burn=0,
        gap=1,
        verbose=False,
        ):
    r'''
    On-the-fly S/gd accumulator for full-SR (SR 1-3). Forms S=<O^dag O>-<O^dag><O>
    and gd without materializing the (Nb, Np) O matrix, using deferred all-reduce
    (one psum at the end). MCMC only (asserts not exact).

    Input:
        keys, ps, peps : random keys, samples, and network tensors
        exact, Ns      : exact-sampling flag (must be false) and sweep count
        _mcmc          : sampling callback
        _SL_env, _SL_o : environment and derivative callbacks
        _loc_E         : local-energy callback
        _SL_fid, col   : optional fidelity callback and environment mode
        coups          : Hamiltonian couplings
        burn, gap      : burn-in sweeps and measurement interval
        verbose        : diagnostic output flag
    Return:
        keys, ps        : updated random keys and samples
        S, gd           : centered SR matrix and gradient vector
        info            : sampling and energy statistics
    '''
    assert not exact

    ta      = time.time()
    Lx, Ly  = len(ps), len(ps[0])
    Nb      = keys.shape[0]
    N_accum = 0
    env     = {}

    H, X, o_avg, odo_avg, odH_avg = 0, 0, 0, 0, 0
    for n in range(1, Ns+1):
        t0  = misc_j.get_time()
        keys, ps, env   = _mcmc(keys, peps, ps, env=env)
        t1  = misc_j.get_time(keys)
        if n > burn and n % gap == 0:
            if 'RE' not in env:
                keys, env['RE'], _, epsE, infoR = _SL_env(keys, peps, ps, side='R') #for SL_o
            if 'LE' not in env:
                keys, env['LE'], _, epsE, infoL = _SL_env(keys, peps, ps, side='L') #for SL_o
            if col == 1:
                keys, env['TE'], _, _, _ = _SL_env(keys, peps, ps, side='T')
                keys, env['BE'], _, _, _ = _SL_env(keys, peps, ps, side='B')
            t2      = misc_j.get_time(keys)
            H_, X_  = _loc_E(peps, ps, env, coups=coups)
            X_      = jnp.moveaxis(X_, -1, 0) #bring batch axis to 0-th axis
            t3      = misc_j.get_time(H_)
            o_      = _SL_o(peps, ps, env) #(Nb, Np)
            H_, o_  = misc_j.to_DP(H_), jax.tree.map(misc_j.to_DP, o_)
            t4      = misc_j.get_time(o_)
            H       += H_
            X       += X_
            o_avg   += jnp.sum(o_, axis=0) #(Np,) raw partial; normalized after loop
            if N_accum == 0:                         # prime donated buffers
                odo_avg = _init_odo(o_)              # (Np,Np) per-device partial, no psum
                odH_avg = _init_odH(o_, H_)          # (Np,)   per-device partial, no psum
            else:
                odo_avg = _accum_odo(odo_avg, o_)    # donated in-place, no collective
                odH_avg = _accum_odH(odH_avg, o_, H_)
            N_accum += 1
            if verbose:
                print('-'*5, 'n:', n, '-'*5)
                print('p_accpt  :', env.get('p_accpt', 1))
                print('H_std_   :', jnp.std(H_.real))
                print('H_avg_   :', jnp.mean(H_.real))
                print('epsL_MC  :', np.array(env.get('epsL_MC',[])))
                print('epsR_env :', np.array(epsE))
                misc.print_t(t1 - t0, 'mcmc')
                print(f'eval t   : {t4-t1:.4f} = {t2-t1:.2f}(env) + {t3-t2:.2f}(H_loc) + {t4-t3:.2f}(o)')
                misc_j.show_mem('env mem  ', env)
    tb      = misc_j.get_time(H)

    lossL   = jnp.zeros([Lx, 1]) if _SL_fid is None else 1-_SL_fid(peps, ps, env['LE'])
    epsL    = _to_host(env.get('epsL_MC',[]))
    p_acpt  = env.get('p_accpt', 1)
    del o_, H_, X_, env

    H       /= N_accum  #(Nb,)
    X       /= N_accum  #(Nb,Lx*Ly)
    o_avg   /= (N_accum * Nb)            #(Np,)  <o> : sum over all samples / total
    odo_avg = _psum_batch(odo_avg) / (N_accum * Nb)  #(Np,Np) the ONE all-reduce
    odH_avg = _psum_batch(odH_avg) / (N_accum * Nb)  #(Np,)   the ONE all-reduce

    H_std   = jnp.std(H.real)
    H_avg   = jnp.average(H, axis=0)
    X_avg   = jnp.average(X, axis=0)
    gd      = odH_avg - o_avg.conj() * H_avg
    S       = odo_avg - o_avg.conj()[:,None] * o_avg[None,:]
    del o_avg, odH_avg, odo_avg

    info    = {'H_avg'  : H_avg,
               'H_std'  : H_std,
               'H_ste'  : H_std/jnp.sqrt(H.shape[0]),
               'X_avg'  : X_avg,
               'p_accpt': p_acpt,
               'epsRE'  : _to_host(epsE),
               'lossL'  : jnp.mean(lossL, axis=1),
               }
    if verbose:
        if _SL_fid is not None:
            print('lossL avg:', jnp.mean(lossL, axis=1))
            print('lossL min:', jnp.min(lossL, axis=1))
            print('lossL max:', jnp.max(lossL, axis=1))
        print('epsL     :', epsL)
        print('Havg     :', H_avg)
        print('Hstd     :', H_std)
        misc.print_t(tb - ta, 'acm')
        misc.print_t(time.time() - tb, 'avg')
        misc_j.show_mem('S mem    ', S)
        misc_j.show_mem('gd mem   ', gd)

    _gdn    = jnp.linalg.norm(gd)
    if not _traced(_gdn):
        assert not jnp.isnan(_gdn), "gd contains NaN in average_local"
    return keys, ps, S, gd, info
#------------------------------------------------------------------------------
def natural_gradient(keys, ps, peps, loc_args, args_1, coups, Q=None):
    r'''
    Single-basis gradient: full-SR (SR<=3) uses the on-the-fly average_local +
    sr_Sg fast path; minSR (SR>3) uses compute_local + sr.sr. Shared by the
    standard (vmc) and basis-adaptive (vmc_xz) drivers.

    Input:
        keys, ps, peps : random keys, samples, and network tensors
        loc_args        : local-energy sampling settings
        args_1          : SR solver settings
        coups           : Hamiltonian couplings
        Q               : optional gauge-free basis
    Return:
        keys, ps        : updated random keys and samples
        g               : natural-gradient update
        info            : combined energy and solver statistics
    '''
    reg     = args_1['reg']
    batch   = args_1.get('batch', None)
    SR      = args_1['SR']
    exact   = loc_args['exact']

    if SR <= 3 and not exact:
        keys, ps, S, gd, info = average_local(keys, ps, peps, **loc_args)
        t0  = misc_j.get_time(keys)
        g, info_sr = sr.sr_Sg(S, gd, reg, SR=SR, Q=Q)
    else:
        keys, ps, P, op, H, info = compute_local(keys, ps, peps, **loc_args, smallo=(SR>3))
        t0  = misc_j.get_time(keys)
        g, info_sr = sr.sr(op, H, reg, P=P, SR=SR, peps=peps, batch=batch, Q=Q)
    print('info_sr  :', info_sr)
    misc.print_t(misc_j.get_time(g) - t0, 'sr')
    return keys, ps, g, {**info, **info_sr}
#------------------------------------------------------------------------------
def gd_energy(keys, ps, peps, gd_args, coups):
    r'''
    Compute the natural energy gradient for one sampling basis.

    Input:
        keys, ps, peps : random keys, samples, and network tensors
        gd_args         : local-energy and SR solver settings
        coups           : Hamiltonian couplings
    Return:
        keys, ps        : updated random keys and samples
        g               : natural-gradient update
        info            : energy and solver statistics
    '''
    loc_args    = gd_args['args_0']
    loc_args['coups']   = coups
    args_1      = gd_args['args_1']
    _precond    = args_1.get('_precond', None)
    Q           = _precond(peps) if _precond is not None else None
    return natural_gradient(keys, ps, peps, loc_args, args_1, coups, Q=Q)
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
        keys, ps, peps : random keys, samples, and network tensors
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

    t0  = coups.get('t', 0)
    gd  = 0 #final Runge Kutta gradient
    for i, (b, c) in enumerate(zip(bs, cs)):
        if len(bs) > 1: print('-'*10, 't:', t0+c*abs(dt), 'RK i:', i, '-'*10)
        peps_       = peps if i == 0 else _descend(peps, gd_, dt * c)
        coups['t']  = t0 + c * abs(dt)  #for time-dependent Hamiltonian
        keys, ps, gd_, info_ = gd_energy(keys, ps, peps_, gd_args, coups=coups)
        gd          += gd_ * b
        if i == 0:
            info = info_
    peps = _descend(peps, gd, dt)
    coups['t'] = t0 + abs(dt)
    return keys, ps, peps, info
#------------------------------------------------------------------------------
@partial(jax.jit, static_argnames=['to_array'])
def descend(peps, gd, dt, to_array):
    r'''
    Input:
        peps    : 2D list of jnp-arrays
        gd      : Np-vec of gradients
        dt      : time step
        to_array: callback converting gradient vectors to network tensors
    Return:
        peps    : peps - gd * dt
    '''
    gd  = to_array(gd, peps)
    if isinstance(peps[0][0], tuple):
        return jax.tree.map(lambda p, dp: (p[0], p[1] - dt*dp), peps, gd, is_leaf=lambda x: isinstance(x, tuple))
    else:
        return jax.tree.map(lambda p, dp: p - dt*dp, peps, gd)
