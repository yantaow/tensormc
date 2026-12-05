import os, sys, argparse
#---------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument('--jax_cache', type=int, default=1)  # JAX persistent compilation cache
p.add_argument('--comp', type=int, default=1)
p.add_argument('--DTYPE', default='float')
p.add_argument('--qr_method', default='chol')
p.add_argument('--model', default='lgtIsing')
p.add_argument('--N', type=int, default=2)
p.add_argument('--p_dim', type=int, default=1)
p.add_argument('--Lx', type=int, default=4)
p.add_argument('--Ly', type=int, default=4)
p.add_argument('--M', type=int, default=0)
p.add_argument('--h', type=float, default=1)
p.add_argument('--g', type=float, default=0.1)
p.add_argument('--J', type=float, default=0.1)
p.add_argument('--exact', type=int, default=0)
p.add_argument('--SR', type=int, default=0)
p.add_argument('--Q', type=int, default=0)          # 1: gauge-redundancy preconditioner
p.add_argument('--reg', type=float, default=1e-2)
p.add_argument('--D', type=int, default=2)
p.add_argument('--fL', type=int, default=1)
p.add_argument('--fR', type=int, default=1)
p.add_argument('--biter', type=int, default=6)
p.add_argument('--Nb', type=int, default=1024)
p.add_argument('--Ns', type=int, default=1)
p.add_argument('--burn', type=int, default=0)
p.add_argument('--pburn', type=int, default=40)
p.add_argument('--stps', type=int, default=50000)
p.add_argument('--dt', default='0.05')
p.add_argument('--RK', type=int, default=1)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--verbose', type=int, default=1)
p.add_argument('--save', type=int, default=1)
p.add_argument('--restart', default='uniformP')
p.add_argument('--T0', type=float, default=0)
p.add_argument('--Bp', type=int, default=0)         # 1: apply vison-pair string kick at T0=0 (dynamics quench)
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
import math
import numpy as np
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
assert model in ['lgtBoson', 'lgtIsing', 'lgtZ2']
if model == 'lgtZ2':
    p_dim   = 1
    M       = 0
    J       = None
elif model == 'lgtBoson':
    p_dim   = 2
    M       = (Lx*Ly)//2 if M < 0 else M
elif model == 'lgtIsing':
    p_dim   = 2
    M       = -1
else:
    raise ValueError
#---------------------------------------------------------------
assert DTYPE in ['float', 'complex', 'real']
sys.qr_method   = qr_method
sys.DTYPE       = jnp.complex128 if DTYPE == 'complex' else jnp.float64
sys.M           = M
sys.N           = N     # Z_N gauge modulus (read by gpeps.tensor.get_ic)
sys.Qs          = np.zeros([Lx, Ly], dtype=np.int32)
DTYPE           = sys.DTYPE
if not comp:
    jax.config.update('jax_disable_jit', True)
#---------------------------------------------------------------
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
import tensormc.networks.peps.utils as util
import tensormc.networks.gpeps.utils as util_lgt
import tensormc.networks.gpeps.batch as batch
import tensormc.networks.gpeps.gauge_redundancy as gr
import tensormc.networks.peps.batch as batch_dense
import tensormc.src.propagator as pro
import tensormc.src.vmc as vmc
#---------------------------------------------------------------
Dl    = fL * D
Dr    = fR * D
#---------------------------------------------------------------
if exact:
    dim_v   = N**((Lx-1)*(Ly-1))
    dim_p   = math.comb(Lx*Ly, M)
    Nb      = dim_v * dim_p
    Ns      = 1
#---------------------------------------------------------------
if seed < 0:
    seed = random.randrange(10000)
np.random.seed(seed)
np.set_printoptions(precision=5, linewidth=1e10, suppress=False, threshold=1000)
#---------------------------------------------------------------
note_1  = '{}_{}x{}_M{}_D{}_J{}_h{}_g{}'.format(model, Lx, Ly, M, D, J, h, g)
note_2  = 'f{}_iter{}_dt{}_SR{}_reg{}_Nb{}_Ns{}_burn{}_Q{}_exact{}_seed{}_RK{}_RE{}' \
        .format(fL, biter, dt, SR, reg, Nb, Ns, burn, Q, exact, seed, RK, restart[:2])
note    = note_1 + '_' + note_2
#---------------------------------------------------------------
log_dir = Path(f'log{note}')
log_dir.mkdir(parents=True, exist_ok=True)
for sh_file in Path('.').glob('*.sh'):
    try:
        (log_dir / sh_file.name).symlink_to('..'/sh_file)
    except:
        pass
states_dir  = log_dir / 'states'
data_dir    = log_dir / 'data'
if save > 0:
    states_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
fs      = open(log_dir/'avg.out', 'w')
fs2     = open(log_dir/'ps.out', 'w')
#------------------------------------------------------------------------------
@jax.jit
def local_energy_Z2(peps, ps, env, coups=None):
    r'''
    Pure Z2 gauge theory. No matter.
    '''
    H_E     = batch.coupling_E(ps, N, g=g)
    H_B, Bp = batch.coupling_B_pureZ2(peps, ps, N, h, env)
    return H_E + H_B, Bp
#------------------------------------------------------------------------------
@jax.jit
def local_energy_ising(peps, ps, env, coups=None):
    r'''
    Z2 gauge theory coupled to a Higgs (Ising) matter field:
        H = -sum_i sigma^z_i - sum_p B_p - J sum_l sigma^x_l- X_l sigma^x_l+ - g sum_l Z_l
    '''
    H_E     = batch.coupling_E(ps, N, g=g, convention='ising')
    H_BM,Bp = batch.coupling_BM(peps, ps, N, J, env, h=1, convention='ising')
    ms      = jnp.array(ps[0])
    H_m     = -jnp.sum(1-2*ms, axis=(0,1))
    return H_E + H_BM + H_m, Bp
#------------------------------------------------------------------------------
@jax.jit
def local_energy_boson(peps, ps, env, coups=None):
    H_E     = batch.coupling_E(ps, N, g=g, convention='lgt')
    H_BM,Bp = batch.coupling_BM(peps, ps, N, J, env, convention='lgt')
    return H_E + H_BM, Bp
#------------------------------------------------------------------------------
def mcmc(keys, peps, ps, env={}):
    r'''
    '''
    keys, RE, _, _, _   = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R')
    keys, env, ps   = batch.MC_sweep_twocol(keys, N, peps, ps, Dl, RE, biter, matter=p_dim > 1)
    return keys, ps, env
#------------------------------------------------------------------------------
def apply_Bp(peps, x, y):
    r'''
    apply a Z operator on the top (vertical) link of site (x, y).
    '''
    assert N  == 2
    shp_ch, A = peps[x][y]
    A   = np.array(A)
    assert np.prod(shp_ch) == N**5  #not on the boundary
    for i in range(N**5):
        chs = np.array(misc.to_base_N(i, N, length=5))
        if np.sum(chs) % N == sys.Qs[x][y] and chs[4] == 1: #top leg has index 4
            A[i//N] *= -1
    A    = jnp.array(A)
    peps[x][y] = (shp_ch, A)
    return peps
#------------------------------------------------------------------------------
def apply_Bp_string(peps):
    r'''
    A horizontal string of Z operators on the top links of a middle row.
    Its two endpoints host a pair of visons (magnetic-flux excitations),
    the T=0 quench used for Fig. 4.
    '''
    y   = Ly//2 - 1
    for x in range(Lx//3, 2*Lx//3):
        peps = apply_Bp(peps, x, y)
    return peps
#------------------------------------------------------------------------------
if __name__ == '__main__':
    r'''
    '''
    nd    = p_dim
    D_lgt = N*D
    Np  = (Lx-2)*(Ly-2)*D_lgt**4*nd + (Lx-2+Ly-2)*2*D_lgt**3*nd + 4*D_lgt**2*nd #bulk + edge + corner
    Ng  = (Lx*(Ly-1) + Ly*(Lx-1)) * D_lgt**2
    Nk  = (Lx-1)*(Ly-1)
    Np  = Np//N
    Ng  = Ng//N
    print('seed     :', seed)
    print('backend  :', jnp.array([1]).device)
    print('DTYPE    :', DTYPE)
    print('note_1   :', note_1)
    print('note_2   :', note_2)
    print('Np       :', Np)
    print('Ng       :', Ng)
    print('Nk       :', Nk)
    print(f'rank     : Np - (Ng - Nk) - 1 = {Np} - ({Ng} - {Nk}) - 1 = {Np-Ng+Nk-1}')

    if os.path.exists(restart):
        print('wf load (file found)  :', restart)
        with open(restart, 'rb') as f:
            peps = pickle.load(f)
        for x in range(Lx):                      # cast to run dtype (float gs -> complex dynamics)
            for y in range(Ly):
                shp, A      = peps[x][y]
                peps[x][y]  = (shp, jnp.array(A).astype(DTYPE))
    else:
        print('state not found. Random initialization.', restart)
        peps = util_lgt.random_peps(Lx, Ly, N, D, p_dim=p_dim, dist=restart)
    if Bp and abs(T0) < 1e-8:
        peps = apply_Bp_string(peps)
    misc.print_chi(peps, i0=-1)
    key     = jax.random.PRNGKey(seed)
    keys    = jax.random.split(key, Nb) #constantly update
    _mcmc   = jax.jit(mcmc)
    _SL_env = jax.jit(partial(batch.SL_env, Dp=Dr, biter=biter), static_argnames=['side'])
    _to_array = jax.jit(batch.to_array)

    if model == 'lgtBoson':
        _loc_E  = local_energy_boson
    elif model == 'lgtIsing':
        _loc_E  = local_energy_ising
    elif model == 'lgtZ2':
        _loc_E  = local_energy_Z2
    if SR in [1,2,3]:
        _SL_o    = jax.jit(batch.SL_O)
        _precond = partial(gr.preconditioner_O, N=N) if Q else None
    else:
        _SL_o    = jax.jit(batch.SL_o)
        _precond = None

    args_0 = {
              'exact'      : exact,
              'Ns'         : Ns,
              'burn'       : burn,
              '_SL_env'    : _SL_env,
              '_mcmc'      : _mcmc,
              '_loc_E'     : _loc_E,
              '_SL_o'      : _SL_o,
              #'_SL_fid'   : batch.SL_fidelity,
              'col'        : 2,
              'verbose'    : True,
              }
    args_1 = {
              'reg'        : reg,
              'SR'         : SR,
              'batch'      : batch,
              '_precond'   : _precond,
              }
    gd_args = {'args_0': args_0, 'args_1': args_1}

    ps  = util_lgt.get_ps(N, M, Lx, Ly, Nb, exact)  #matter field, gauge field
    if jax.local_device_count() > 1:
        keys = jax.device_put(keys, shard)
        ps   = jax.device_put(ps, shard)
        peps = jax.device_put(peps, jax.sharding.NamedSharding(mesh, PS()))  # replicate on the mesh
    for k in range(pburn):
        print('-'*5, 'burn:', k, '-'*5)
        keys, ps, _ = _mcmc(keys, peps, ps)

    bs, cs  = pro.get_RK_coeffs(RK)
    _tvmc   = partial(vmc.tvmc_RK, dt=dt, bs=bs, cs=cs, gd_args=gd_args, _to_array=_to_array)
    coups   = {'t': 0}
    for k in range(stps):
        print('-'*10, f'k{k}_T{T0+k*abs(dt):.3f}_' + note, '-'*10)
        misc.save_wf(k, peps, T0, ps, save=save, states_dir=states_dir, dt=dt)
        t0      = time.time()
        keys, ps, peps, info = _tvmc(keys, ps, peps, coups=coups)
        misc.output(k, ps, info, fs, fs2, t0, T0=T0, dt=dt, Lx=Lx, Ly=Ly, gauge=True, verbose=verbose)
        print('run time :', time.time() - t0)
