import os, sys, argparse
#---------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument('--jax_cache', type=int, default=1)  # JAX persistent compilation cache
p.add_argument('--comp', type=int, default=1)
p.add_argument('--DTYPE', default='complex')
p.add_argument('--qr_method', default='chol')
p.add_argument('--model', default='bose')
p.add_argument('--Lx', type=int, default=4)
p.add_argument('--Ly', type=int, default=4)
p.add_argument('--M', type=int, default=-1)          # total particle number
p.add_argument('--U0', type=float, default=0)        # impurity strength
p.add_argument('--vmax', type=float, default=0)      # drag velocity
p.add_argument('--V', type=float, default=0)         # nn interaction
p.add_argument('--exact', type=int, default=0)
p.add_argument('--col', type=int, default=2)
p.add_argument('--SR', type=int, default=8)
p.add_argument('--Q', type=int, default=0)
p.add_argument('--reg', type=float, default=1e-8)
p.add_argument('--D', type=int, default=4)
p.add_argument('--fL', type=int, default=1)
p.add_argument('--fR', type=int, default=1)
p.add_argument('--biter', type=int, default=6)
p.add_argument('--Nb', type=int, default=1024)
p.add_argument('--Ns', type=int, default=1)
p.add_argument('--burn', type=int, default=0)
p.add_argument('--pburn', type=int, default=40)
p.add_argument('--stps', type=int, default=50000)
p.add_argument('--dt', default='0.01j')
p.add_argument('--RK', type=int, default=4)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--verbose', type=int, default=1)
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
Dl      = fL * D
Dr      = fR * D
if M < 0:
    M   = (Lx*Ly)//2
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
import tensormc.networks.peps.utils as util
import tensormc.src.propagator as pro
import tensormc.networks.peps.batch as batch
import tensormc.networks.peps.gauge_redundancy as gr
from tensormc.src.models import get_model
import tensormc.src.vmc as vmc
import sf_coupling
#------------------------------------------------------------------------------
if exact:
    configs = list(combinations(range(Lx*Ly), M))
    Ns  = 1
    Nb  = len(configs)
#---------------------------------------------------------------
if seed < 0:
    seed = random.randrange(10000)
np.random.seed(seed)
np.set_printoptions(precision=5, linewidth=1e10, suppress=False, threshold=2000)
#---------------------------------------------------------------
model, mu, Ks, coup_links = get_model(model, Lx, Ly)
hd_links = ('H',) + tuple(link for link in coup_links if link[0] == 'D')
Ks      = np.array(Ks)
note_1  = '{}_{}x{}_M{}_D{}_v{}_U{}'.format(model, Lx, Ly, M, D, vmax, U0)
note_2  = 'fL{}_fR{}_iter{}_dt{}_col{}_SR{}_Q{}_reg{}_Nb{}_Ns{}_burn{}_exact{}_qr{}_seed{}_RE{}_RK{}'\
        .format(fL, fR, biter, dt, col, SR, Q, reg, Nb, Ns, burn, exact, qr_method, seed, restart[:2], RK)
note    = note_1 + '_' + note_2 + note_
#------------------------------------------------------------------------------
try:
    print('links:', coup_links)
    print('mu   :\n', misc.show(mu))
    print('Kx   :\n', misc.show(Ks[:,:,0]))
    print('Ky   :\n', misc.show(Ks[:,:,1]))
    print('D+   :\n', misc.show(Ks[:,:,2]))
    print('D-   :\n', misc.show(Ks[:,:,3]))
except:
    pass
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
def local_energy_onecol(peps, ps, env, coups=None):
    t       = coups['t']
    mu      = sf_coupling.get_U(t, Lx, Ly, vmax=vmax, U0=U0)
    Nb      = ps[0][0].shape[0]
    H_mu    = batch.coupling_mu(mu, ps)
    Hv, nnv = batch.coupling_hopping_v(Ks, peps, ps, env)
    Ks_r    = misc_j.rotate_array(Ks[:,:,0])
    Ks_r    = jnp.stack([jnp.zeros_like(Ks_r), Ks_r], axis=2)
    peps_r  = misc_j.rotate_array(peps)
    ps_r    = misc_j.rotate_array(ps)
    Hh, nnh = batch.coupling_hopping_v(Ks_r, peps_r, ps_r, {'LE': env['TE'], 'RE': env['BE']})
    nnh     = misc_j.rotate_array(nnh, r=-1)

    Xs      = jnp.concatenate([jnp.reshape(jnp.array(ps), [-1, Nb]), nnh.reshape([-1,Nb]), nnv.reshape([-1,Nb])], axis=0)
    return Hh + Hv + H_mu, Xs
#------------------------------------------------------------------------------
@jax.jit
def local_energy_twocol(peps, ps, env, coups=None):
    t         = coups['t']
    mu        = sf_coupling.get_U(t, Lx, Ly, vmax=vmax, U0=U0)
    H_mu      = batch.coupling_mu(mu, ps)
    H_hd      = batch.coupling_hopping_hd(Ks, peps, ps, env, links=hd_links)
    H_v, _    = batch.coupling_hopping_v(Ks, peps, ps, env)
    H_hop     = H_hd + H_v
    ps        = jnp.array(ps).reshape([Lx*Ly, Nb])
    Js        = jnp.zeros([(Lx-1)*Ly + Lx*(Ly-1), Nb])
    return H_mu + H_hop, jnp.concatenate([ps, Js], axis=0)
#------------------------------------------------------------------------------
def mcmc_onecol(keys, peps, ps, Dl, Dr, biter, env={}):
    r'''
    '''
    peps_r          = misc_j.rotate_array(peps)
    ps_r            = misc_j.rotate_array(ps)
    keys, REr, *_   = batch.SL_env(keys, peps_r, ps_r, Dr, biter=biter, side='R')
    keys, _, ps_r   = batch.MC_sweep_onecol(keys, peps_r, ps_r, Dl, REr, biter)

    ps              = misc_j.rotate_array(ps_r, r=-1)
    keys, RE, *_    = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R')
    keys, env, ps   = batch.MC_sweep_onecol(keys, peps, ps, Dl, RE, biter)
    return keys, ps, env  #env contains (and only) LE
#------------------------------------------------------------------------------
def mcmc_twocol(keys, peps, ps, Dl, Dr, biter, env={}):
    r'''
    '''
    if env.get('RE') is None:
        keys, RE, *_    = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R')
    else:
        RE = env.get('RE')
    keys, env, ps   = batch.MC_sweep_twocol(keys, peps, ps, Dl, RE, biter)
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
        peps = util.random_peps(Lx, Ly, D, DTYPE, d=2, dist=restart)
    print('T0       :', T0)
    misc.print_chi(peps)
    if col == 1:
        _mcmc   = jax.jit(partial(mcmc_onecol, Dl=Dl, Dr=Dr, biter=biter))
        _loc_E  = jax.jit(local_energy_onecol)
    elif col == 2:
        _mcmc   = jax.jit(partial(mcmc_twocol, Dl=Dl, Dr=Dr, biter=biter))
        _loc_E  = jax.jit(local_energy_twocol)
    _SL_env = jax.jit(partial(batch.SL_env, Dp=Dl, biter=biter), static_argnames=['side'])

    if SR in [1,2,3]:
        _SL_o       = jax.jit(batch.SL_O)
        _to_array   = jax.jit(batch.to_array)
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
        '_SL_fid' : batch.SL_fidelity,
        'col'     : col,
        'verbose' : True,
        }
    args_1 = {
        'reg'     : reg,
        'SR'      : SR,
        'batch'   : batch,
        }
    if Q and SR in [1,2,3]:
        args_1['_precond'] = gr.preconditioner_O    # boson gauge preconditioner
        print('precond  : gr.preconditioner_O (Q=1)')
    gd_args = {'args_0': args_0, 'args_1': args_1}

    ps      = util.np_to_jnp(util.get_ps(Nb, Lx, Ly, M=M, exact=exact, configs=configs if exact else None))
    key     = jax.random.PRNGKey(seed)
    keys    = jax.random.split(key, Nb) #constantly update
    if jax.local_device_count() > 1:
        keys = jax.device_put(keys, shard)
        ps   = jax.device_put(ps, shard)
        peps = jax.device_put(peps, jax.sharding.NamedSharding(mesh, PS()))  # replicate on the mesh
    if not exact:
        for k in range(pburn):
            print('-'*5, 'burn:', k, '-'*5)
            keys, ps, _ = _mcmc(keys, peps, ps)
    bs, cs  = pro.get_RK_coeffs(RK)
    _tvmc   = partial(vmc.tvmc_RK, dt=dt, bs=bs, cs=cs, gd_args=gd_args, _to_array=_to_array)
    coups   = {'t': T0}
    for k in range(stps):
        print('-'*10, f'k{k}_T{T0+k*abs(dt):.3f}_' + note, '-'*10)
        print('coups t  :', coups['t'])
        misc.save_wf(k, peps, T0, ps, save=save, states_dir=states_dir, prefix=note_1+'_', suffix='_'+note_2, dt=dt)
        t0      = time.time()
        keys, ps, peps, info = _tvmc(keys, ps, peps, coups=coups)
        misc.output(k, ps, info, fs, fs2, t0, T0=T0, dt=dt, Lx=Lx, Ly=Ly, lossL=True)
        print('run time :', time.time() - t0)
