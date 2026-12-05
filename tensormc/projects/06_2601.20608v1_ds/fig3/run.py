import os, sys, argparse
#---------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument('--jax_cache', type=int, default=1)  # JAX persistent compilation cache
p.add_argument('--comp', type=int, default=1)
p.add_argument('--qr_method', default='chol')
p.add_argument('--use_jaxmg', type=int, default=0)
p.add_argument('--model', default='QSG')
p.add_argument('--Lx', type=int, default=5)
p.add_argument('--Ly', type=int, default=5)
p.add_argument('--g', type=float, default=0.5)       # transverse field
p.add_argument('--exact', type=int, default=0)
p.add_argument('--col', type=int, default=2)         # Ising: LE/RE only
p.add_argument('--SR', type=int, default=3)
p.add_argument('--Q', type=int, default=0)
p.add_argument('--reg', type=float, default=1e-2)
p.add_argument('--D', type=int, default=4)
p.add_argument('--f', type=int, default=3)
p.add_argument('--biter', type=int, default=6)
p.add_argument('--Nb', type=int, default=1024)
p.add_argument('--Ns', type=int, default=1)
p.add_argument('--burn', type=int, default=0)
p.add_argument('--pburn', type=int, default=100)
p.add_argument('--stps', type=int, default=50000)
p.add_argument('--dt', default='0.05')               # imaginary-time step (real dt = ground state)
p.add_argument('--RK', type=int, default=1)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--Jseed', type=int, default=0)       # disorder realization of J_ij = +/-1
p.add_argument('--ds', type=int, default=1)          # direct-sampling MC sweep
p.add_argument('--verbose', type=int, default=1)
p.add_argument('--save', type=int, default=100)
p.add_argument('--restart', default='uniformP')
p.add_argument('--T0', type=float, default=0)
p.add_argument('--note_', default='')
args    = p.parse_args()
args.dt = complex(args.dt) if 'j' in args.dt else float(args.dt)
globals().update(vars(args))

if jax_cache:
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("jax_cache"))
import jax  # import AFTER setting the env var
if jax_cache:
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")
    # NOT "all": kernel cache crashes jax>=0.10
if not comp:
    jax.config.update('jax_disable_jit', True)
jax.config.update('jax_enable_x64', True) #enable double precision
from jax.sharding import PartitionSpec as PS
from jax.sharding import AxisType
mesh    = jax.make_mesh((jax.local_device_count(),), ('batch',), axis_types=(AxisType.Auto,))
shard   = jax.sharding.NamedSharding(mesh, PS('batch'))

import random
import numpy as np
from itertools import combinations
import time, pickle
import jax.numpy as jnp
from functools import partial
from pathlib import Path

from datetime import datetime
now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print('time 0   :', now)
print('args     :', globals()['args'])
print('note_    :', note_)
print('backend  :', jax.default_backend())
print('cuda core:', os.environ.get("CUDA_VISIBLE_DEVICES"))
print('===== env =====')
print('jax ver  :', jax.__version__)
print('conda env:', os.environ.get('CONDA_DEFAULT_ENV', '?'))
for k in sorted(os.environ):
    if 'XLA' in k or 'CUDA' in k or 'jax' in k or 'JAX' in k:
        print(f'{k}={os.environ[k]}')
#---------------------------------------------------------------
Dl      = f * D
Dr      = f * D
#---------------------------------------------------------------
import tensormc.misc_jax as misc_j   # early: to_DT needed before the sys.DTYPE-dependent imports
sys.qr_method   = qr_method
sys.use_jaxmg   = use_jaxmg
sys.DTYPE       = jnp.float64
DTYPE           = sys.DTYPE
if not comp:
    jax.config.update('jax_disable_jit', True)
#---------------------------------------------------------------
import tensormc.misc as misc
import tensormc.networks.peps.utils as util
import tensormc.src.propagator as pro
import tensormc.networks.peps.batch as batch
import tensormc.networks.peps.batch_ising as batch_ising
import tensormc.networks.peps.gauge_redundancy as gr
import tensormc.src.vmc as vmc
#------------------------------------------------------------------------------
if exact:
    Ns  = 1
    Nb  = 2**(Lx*Ly)
#---------------------------------------------------------------
if seed < 0:
    seed = random.randrange(10000)
np.random.seed(seed)
np.set_printoptions(precision=5, linewidth=1e10, suppress=False, threshold=1000)
#---------------------------------------------------------------
# quenched random couplings J_ij = +/-1 with prob 1/2 (own RNG stream, independent of MC seed)
_Jrng   = np.random.RandomState(Jseed)
J_ver   = jnp.array(_Jrng.choice([-1., 1.], size=(Lx, Ly-1)), dtype=misc_j.to_DT(jnp.float64))  # bond (x,y)-(x,y+1)
J_hor   = jnp.array(_Jrng.choice([-1., 1.], size=(Lx-1, Ly)), dtype=misc_j.to_DT(jnp.float64))  # bond (x,y)-(x+1,y)
#---------------------------------------------------------------
note_1  = '{}_{}x{}_D{}_g{}'.format(model, Lx, Ly, D, g)
note_2  = 'f{}_iter{}_dt{}_col{}_SR{}_Q{}_reg{}_Nb{}_Ns{}_burn{}_exact{}_qr{}_seed{}_Jseed{}_ds{}_RE{}_RK{}'\
        .format(f, biter, dt, col, SR, Q, reg, Nb, Ns, burn, exact, qr_method, seed, Jseed, ds, restart[:2], RK)
note    = note_1 + '_' + note_2 + note_
#---------------------------------------------------------------
log_dir = Path(f'log{note}')
log_dir.mkdir(parents=True, exist_ok=True)
states_dir  = log_dir / 'states'
if save > 0:
    states_dir.mkdir(exist_ok=True)
fs      = open(log_dir/'avg.out', 'w')
fs2     = open(log_dir/'ps.out', 'w')
#------------------------------------------------------------------------------
# quantum spin glass ground state: H = -sum_<ij> J_ij Z_i Z_j - g sum_i X_i
@jax.jit
def local_energy(peps, ps, env, coups=None):
    Nb      = ps[0][0].shape[0]
    ZZ_sum  = coupling_ZZ_J(ps)
    Xs      = batch_ising.coupling_onesite(peps, ps, env)
    X_sum   = jnp.sum(jnp.array(Xs), axis=(0,1))
    H_sum   = -ZZ_sum - g * X_sum
    return H_sum, jnp.array(Xs).reshape([Lx*Ly, Nb])
#------------------------------------------------------------------------------
def coupling_ZZ_J(ps):
    r'''
    nearest neighbor sum_{<ij>} J_ij Z_i Z_j with quenched J_ij = +/-1,
    Z_i = 1-2*s_i (Z = diag(1,-1)); mirrors batch_ising.coupling_ZZ but weighted by J.
    '''
    ps_spin = jnp.transpose(1-2*jnp.array(ps), [2,0,1])  #[Nb, Lx, Ly]
    ZZ_ver  = ps_spin[:, :, :-1] * ps_spin[:, :, 1:]     #(Nb,Lx,Ly-1)
    ZZ_hor  = ps_spin[:, :-1, :] * ps_spin[:, 1:, :]     #(Nb,Lx-1,Ly)
    return jnp.sum(J_ver * ZZ_ver, axis=(1, 2)) + jnp.sum(J_hor * ZZ_hor, axis=(1, 2))  #(Nb,)
#------------------------------------------------------------------------------
def mcmc(keys, peps, ps, Dl, Dr, biter, env={}, ds=1):
    r'''
    '''
    if env.get('RE') is None:
        keys, RE, *_ = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R')
    else:
        RE = env.get('RE')
    if ds:
        keys, env, ps   = batch_ising.MC_sweep_col_ds(keys, peps, ps, Dl, RE, biter)
        #keys, RE, *_    = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R')
        #---
        RE              = env['LE'][::-1] # no need for LR invert
        peps            = misc_j.LR_invert(peps)
        ps              = ps[::-1]
        keys, env, ps   = batch_ising.MC_sweep_onecol(keys, peps, ps, Dr, RE, biter)
        ps              = ps[::-1]
        #peps           = misc_j.LR_invert(peps) #not needed, peps is also mutated or returned
        env['RE']       = env['LE'][::-1]
        del env['LE']
        #---
    else:
        keys, env, ps   = batch_ising.MC_sweep_onecol(keys, peps, ps, Dl, RE, biter)
    return keys, ps, env
#------------------------------------------------------------------------------
if __name__ == '__main__':
    r'''
    '''
    nd  = 2
    Np  = (Lx-2)*(Ly-2)*D**4*nd + (Lx-2+Ly-2)*2*D**3*nd + 4*D**2*nd #bulk + edge + corner
    Ng  = (Lx*(Ly-1) + Ly*(Lx-1)) * D**2
    Nk  = (Lx-1)*(Ly-1)
    print('seed     :', seed)
    print('Jseed    :', Jseed)
    print('backend  :', jnp.array([1]).device)
    print('DTYPE    :', DTYPE)
    print('g        :', g)
    print('J_ver    :\n', misc.show(np.array(J_ver)))
    print('J_hor    :\n', misc.show(np.array(J_hor)))
    print('note_1   :', note_1)
    print('note_2   :', note_2)
    print('Np       :', Np)
    print('Ng       :', Ng)
    print('Nk       :', Nk)
    print(f'rank     : Np - (Ng - Nk) - 1 = {Np} - ({Ng} - {Nk}) - 1 = {Np-Ng+Nk-1}')

    if os.path.exists(restart):
        print('wf load (file found)  :', restart)
        with open(restart, 'rb') as file:
            peps = pickle.load(file)
        for x in range(Lx):
            for y in range(Ly):
                peps[x][y] = peps[x][y].astype(DTYPE)
        try:
            T0  = float(misc.parse(restart)['T'])
        except:
            pass
    else:
        print('restart  :', restart)
        print('state not found. Random initialization.', restart)
        peps = util.random_peps(Lx, Ly, D, DTYPE, d=nd, dist=restart)
    print('T0       :', T0)
    misc.print_chi(peps)
    key     = jax.random.PRNGKey(seed)
    keys    = jax.random.split(key, Nb) #constantly update
    _SL_env = jax.jit(partial(batch.SL_env, Dp=Dl, biter=biter), static_argnames=['side'])
    _mcmc   = jax.jit(partial(mcmc, Dl=Dl, Dr=Dr, biter=biter, ds=ds))
    _loc_E  = jax.jit(local_energy)
    _to_array = jax.jit(batch.to_array)

    if SR in [1,2,3]:
        _SL_o       = jax.jit(batch.SL_O)
    else:
        _SL_o       = jax.jit(batch.SL_o)
    args_0 = {
        'exact'   : exact,
        'Ns'      : Ns,
        'burn'    : burn,
        '_SL_env' : _SL_env,
        '_mcmc'   : _mcmc,
        '_loc_E'  : _loc_E,
        '_SL_o'   : _SL_o,
        '_SL_fid' : batch.SL_fidelity,
        'col'     : col,
        'verbose' : True,
        }
    args_1 = {
        'reg'     : reg,
        'SR'      : SR,
        'batch'   : batch,
        '_precond': jax.jit(partial(gr.preconditioner_O, M=None)) if Q else None,
        }
    gd_args = {'args_0': args_0, 'args_1': args_1}

    ps      = util.np_to_jnp(util.get_ps(Nb, Lx, Ly, M=-1))
    if jax.local_device_count() > 1:
        keys = jax.device_put(keys, shard)
        ps   = jax.device_put(ps, shard)
        peps = jax.device_put(peps, jax.sharding.NamedSharding(mesh, PS()))  # replicate on the mesh
    env = {}
    for k in range(pburn):
        print('-'*5, 'burn:', k, '-'*5)
        t0  = time.time()
        keys, ps, env = _mcmc(keys, peps, ps, env=env)
        print('epsL_MC  :', np.array(env.get('epsL_MC', [])))
        print('p_accpt  :', env.get('p_accpt', 1))
        print('mcmc time:', time.time() - t0)
    bs, cs  = pro.get_RK_coeffs(RK)
    _tvmc   = partial(vmc.tvmc_RK, dt=dt, bs=bs, cs=cs, gd_args=gd_args, _to_array=_to_array)
    coups   = {'t': T0}
    for k in range(stps):
        print('-'*10, f'k{k}_T{T0+k*abs(dt):.3f}_' + note, '-'*10)
        misc.save_wf(k, peps, T0, ps, save=save, states_dir=states_dir, prefix=note_1+'_', suffix='_'+note_2, dt=dt)
        t0      = time.time()
        keys, ps, peps, info = _tvmc(keys, ps, peps, coups=coups)
        misc.output(k, ps, info, fs, fs2, t0, T0=T0, dt=dt, Lx=Lx, Ly=Ly, sx=True, lossL=True)
        print('run time :', time.time() - t0)
