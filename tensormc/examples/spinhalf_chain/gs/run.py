import os, sys, argparse
p = argparse.ArgumentParser()
p.add_argument('--comp', type=int, default=1)
p.add_argument('--DTYPE', default='float')
p.add_argument('--qr_method', default='chol')
p.add_argument('--jax_cache', type=int, default=1)  # JAX persistent compilation cache
p.add_argument('--L', type=int, default=20)          # chain length
p.add_argument('--J', type=float, default=1.0)       # AFH coupling
p.add_argument('--M', type=int, default=-1)          # up-spins (Mz sector), default L//2 -> Mz=0
p.add_argument('--exact', type=int, default=0)
p.add_argument('--SR', type=int, default=3)
p.add_argument('--Q', type=int, default=0)
p.add_argument('--reg', type=float, default=1e-2)
p.add_argument('--D', type=int, default=10)
p.add_argument('--Nb', type=int, default=1024)
p.add_argument('--Ns', type=int, default=1)
p.add_argument('--burn', type=int, default=0)
p.add_argument('--pburn', type=int, default=40)
p.add_argument('--stps', type=int, default=3000)
p.add_argument('--dt', default='.05')
p.add_argument('--RK', type=int, default=1)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--save', type=int, default=1)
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
print('backend  :', jax.default_backend())
print('cuda core:', os.environ.get("CUDA_VISIBLE_DEVICES"))
print('===== env =====')
print('jax ver  :', jax.__version__)
print('conda env:', os.environ.get('CONDA_DEFAULT_ENV', '?'))
for k in sorted(os.environ):
    if 'XLA' in k or 'CUDA' in k or 'jax' in k or 'JAX' in k:
        print(f'{k}={os.environ[k]}')
#---------------------------------------------------------------
if M < 0:
    M   = L // 2   # Mz = 0 sector
#---------------------------------------------------------------
assert DTYPE in ['float', 'complex', 'real']
sys.qr_method   = qr_method
sys.DTYPE       = jnp.complex128 if DTYPE == 'complex' else jnp.float64
sys.M           = M
DTYPE           = sys.DTYPE
if not comp:
    jax.config.update('jax_disable_jit', True)
#---------------------------------------------------------------
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
import tensormc.networks.mps.batch as batch
import tensormc.networks.mps.utils as util
import tensormc.src.propagator as pro
import tensormc.src.vmc as vmc
#------------------------------------------------------------------------------
# H = J sum_i S_i . S_{i+1} = J sum_i [ Sz_i Sz_{i+1} + 1/2 (S+_i S-_{i+1} + h.c.) ]
Ks  = (J / 2.0) * np.ones(L - 1)   # off-diagonal hopping coefficient per bond
#------------------------------------------------------------------------------
if exact:
    configs = list(combinations(range(L), M))
    Ns  = 1
    Nb  = len(configs)
#---------------------------------------------------------------
if seed < 0:
    seed = random.randrange(10000)
np.random.seed(seed)
np.set_printoptions(precision=5, linewidth=1e10, suppress=False, threshold=2000)
#---------------------------------------------------------------
note_1  = 'AFH_L{}_J{}_M{}_D{}'.format(L, J, M, D)
note_2  = 'iter_dt{}_SR{}_Q{}_reg{}_Nb{}_Ns{}_burn{}_exact{}_qr{}_seed{}_RE{}_RK{}'\
        .format(dt, SR, Q, reg, Nb, Ns, burn, exact, qr_method, seed, restart[:2], RK)
note    = note_1 + '_' + note_2 + note_
#---------------------------------------------------------------
log_dir = Path(f'log{note}')
log_dir.mkdir(parents=True, exist_ok=True)
for sh_file in Path('.').glob('*.sh'):
    try:
        (log_dir / sh_file.name).symlink_to('..'/sh_file)
    except:
        pass
states_dir  = log_dir / 'states'
if save > 0:
    states_dir.mkdir(exist_ok=True)
fs      = open(log_dir/'avg.out', 'w')
fs2     = open(log_dir/'ps.out', 'w')
#------------------------------------------------------------------------------
@jax.jit
def local_energy(mps, ps, env, coups=None):
    r'''
    H_loc = J [ sum_i Sz_i Sz_{i+1} + 1/2 sum_i (S+_i S-_{i+1} + h.c.) ]
    '''
    Nb      = ps[0].shape[0]
    H_zz    = J * batch.coupling_SzSz(ps)               #(Nb,) diagonal
    H_xy    = batch.coupling_hopping(Ks, mps, ps, env)  #(Nb,) off-diagonal, Ks=J/2
    X       = jnp.stack([jnp.asarray(s) for s in ps], axis=0)  #(L, Nb), <n_i> = 1/2 + <Sz_i>
    return H_zz + H_xy, X
#------------------------------------------------------------------------------
def mcmc(keys, mps, ps, env={}):
    r'''
    Two-site (bond) Metropolis sweep; number-conserving, stays in the Mz sector.
    '''
    keys, RE, *_    = batch.SL_env(keys, mps, ps, side='R')
    keys, env, ps   = batch.MC_sweep_twosite(keys, mps, ps, RE)
    return keys, ps, env  #env contains LE
#------------------------------------------------------------------------------
def random_mps(L, chi, dtype, d=2, dist='uniformP'):
    r'''
    1D chain of 3-leg tensors (nd, l, r), OBC.
    '''
    mps = []
    for x in range(L):
        chi_l = 1 if x == 0     else chi
        chi_r = 1 if x == L - 1 else chi
        mps.append(jnp.array(misc.normalized_random([d, chi_l, chi_r], dist=dist, dtype=dtype)))
    return mps
#------------------------------------------------------------------------------
if __name__ == '__main__':
    Np  = int(sum(np.prod([2, D if x > 0 else 1, D if x < L-1 else 1]) for x in range(L)))
    print('seed     :', seed)
    print('backend  :', jnp.array([1]).device)
    print('DTYPE    :', DTYPE)
    print('note_1   :', note_1)
    print('note_2   :', note_2)
    print('Np       :', Np)
    print('Ns*Nb    :', Ns*Nb, '(minSR needs Ns*Nb < Np)')

    if os.path.exists(restart):
        print('wf load (file found)  :', restart)
        with open(restart, 'rb') as f:
            mps = pickle.load(f)
        mps = [t.astype(DTYPE) for t in mps]
        try:
            T0  = float(misc.parse(restart)['T'])
        except:
            pass
    else:
        print('state not found. Random initialization.', restart)
        mps = random_mps(L, D, DTYPE, d=2, dist=restart)
    print('T0       :', T0)

    _mcmc   = jax.jit(mcmc)
    _loc_E  = jax.jit(local_energy)
    _SL_env = batch.SL_env

    if SR in [1,2,3]:
        _SL_o       = jax.jit(batch.SL_O)
    else:
        _SL_o       = jax.jit(batch.SL_o)
    _to_array   = jax.jit(batch.to_array)
    args_0 = {
        'exact'   : exact,
        'Ns'      : Ns,
        'burn'    : burn,
        '_SL_env' : _SL_env,
        '_mcmc'   : _mcmc,
        '_loc_E'  : _loc_E,
        '_SL_o'   : _SL_o,
        '_SL_fid' : None,
        'col'     : 2,
        'verbose' : True,
        }
    args_1 = {
        'reg'     : reg,
        'SR'      : SR,
        'batch'   : batch,
        }
    gd_args = {'args_0': args_0, 'args_1': args_1}

    ps      = util.get_ps(Nb, L, M, exact=exact, configs=configs if exact else None)
    key     = jax.random.PRNGKey(seed)
    keys    = jax.random.split(key, Nb) #constantly update
    if jax.local_device_count() > 1:
        keys = jax.device_put(keys, shard)
        mps  = jax.device_put(mps, jax.sharding.NamedSharding(mesh, PS()))  # replicate on the mesh
    if not exact:
        for k in range(pburn):
            print('-'*5, 'burn:', k, '-'*5)
            keys, ps, _ = _mcmc(keys, mps, ps)
    bs, cs  = pro.get_RK_coeffs(RK)
    _tvmc   = partial(vmc.tvmc_RK, dt=dt, bs=bs, cs=cs, gd_args=gd_args, _to_array=_to_array)
    coups   = {'t': T0}
    for k in range(stps):
        print('-'*10, f'k{k}_' + note, '-'*10)
        misc.save_wf(k, mps, T0, save=save, states_dir=states_dir, prefix=note_1+'_', suffix='_'+note_2)
        t0      = time.time()
        keys, ps, mps, info = _tvmc(keys, ps, mps, coups=coups)
        misc.output(k, ps, info, fs, fs2, t0, T0=T0, dt=dt, ndim=1, lossL=True)
        print('run time :', time.time() - t0)
