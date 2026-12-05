import os, sys, argparse
#---------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument('--jax_cache', type=int, default=1)  # JAX persistent compilation cache
p.add_argument('--comp', type=int, default=1)
p.add_argument('--use_jaxmg', type=int, default=0)
p.add_argument('--qr_method', default='chol')
p.add_argument('--model', default='TriChern')
p.add_argument("--tp", type=float, default=-0.2)     # next-nearest hopping t-prime
p.add_argument('--pin_up', type=float, default=0)
p.add_argument('--pin_down', type=float, default=0)
p.add_argument('--Lx', type=int, default=4)
p.add_argument('--Ly', type=int, default=4)
p.add_argument('--Mu', type=int, default=-1)         # spin up number
p.add_argument('--Md', type=int, default=-1)         # spin down number
p.add_argument('--x_', type=int, default=-1)         # pinning site x (<0: no pin)
p.add_argument('--y_', type=int, default=-1)         # pinning site y (<0: no pin)
p.add_argument('--U', type=int, default=0)           # hubbard U
p.add_argument('--exact', type=int, default=0)
p.add_argument('--col', type=int, default=1)
p.add_argument('--SR', type=int, default=8)
p.add_argument('--Q', type=int, default=0)           # 1: gauge-redundancy preconditioner
p.add_argument('--reg', type=float, default=1e-2)
p.add_argument('--D', type=int, default=4)
p.add_argument('--fL', type=int, default=3)
p.add_argument('--fR', type=int, default=3)
p.add_argument('--biter', type=int, default=6)
p.add_argument('--Nb', type=int, default=1024)
p.add_argument('--Ns', type=int, default=1)
p.add_argument('--burn', type=int, default=0)
p.add_argument('--pburn', type=int, default=40)
p.add_argument('--stps', type=int, default=50000)
p.add_argument('--dt', default='.05')
p.add_argument('--RK', type=int, default=1)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--verbose', type=int, default=1)
p.add_argument('--save', type=int, default=1)
p.add_argument('--restart', default='uniformP')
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
JW      = 1
fTNS    = 1
Dl      = fL * D
Dr      = fR * D
if Mu < 0: Mu = (Lx*Ly)//2
if Md < 0: Md = (Lx*Ly)//2
if x_ < 0 or y_ < 0:
    x_  = None
    y_  = None
else:
    assert x_ >= 0 and y_ >= 0
    if (Mu + Md) % 2 == 0:   #make odd parity at (x_, y_)
        Mu += 1
#---------------------------------------------------------------
import tensormc.misc_jax as misc_j   # early: to_DT needed before the sys.DTYPE-dependent imports
sys.qr_method   = qr_method
spinful         = 1
sys.use_jaxmg   = use_jaxmg
sys.DTYPE       = jnp.complex128
DTYPE           = sys.DTYPE
M               = Mu + Md if spinful else Mu
sys.M           = M
if not comp:
    jax.config.update('jax_disable_jit', True)
#---------------------------------------------------------------
import tensormc.misc as misc
import tensormc.networks.peps.utils as util
import tensormc.src.propagator as pro
import tensormc.networks.fpeps.Z2 as Z2
import tensormc.networks.fpeps.batch as batch
import tensormc.networks.fpeps.gauge_redundancy as gr
import tensormc.networks.peps.batch as batch_dense
from tensormc.src.models import get_model
import tensormc.src.vmc as vmc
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
model, mu, Ks, coup_links = get_model(model, Lx, Ly, tp=tp)
hd_links = ('H',) + tuple(link for link in coup_links if link[0] == 'D')
Ks      = np.array(Ks)
note_1  = '{}_{}x{}_Mu{}_Md{}_D{}_U{}_tp{}_u{}_d{}'.format(model, Lx, Ly, Mu, Md, D, U, tp, pin_up, pin_down)
note_2  = 'f{}_iter{}_dt{}_col{}_SR{}_Q{}_reg{}_Nb{}_Ns{}_burn{}_qr{}_H{}_M{}_RK{}_seed{}'\
        .format(fL, biter, dt, col, SR, Q, reg, Nb, Ns, burn, qr_method, DTYPE.__name__, DTYPE.__name__, RK, seed)
note    = note_1 + '_' + note_2 + note_
mu_up   = np.zeros([Lx, Ly])
mu_down = np.zeros([Lx, Ly])
if x_ is not None and y_ is not None:
    mu_up[x_][y_]   = -pin_up
    mu_down[x_][y_] = -pin_down
#---------------------------------------------------------------
#------------------------------------------------------------------------------
try:
    print('links:', coup_links)
    print('Ks   :', Ks.shape)
    print('U    :', U)
    print('mu_u :\n', misc.show(mu_up))
    print('mu_d :\n', misc.show(mu_down))
    print('Kx   :\n', misc.show(Ks[:,:,0]))
    print('Ky   :\n', misc.show(Ks[:,:,1]))
    print('D+   :\n', misc.show(Ks[:,:,2]))
    print('D-   :\n', misc.show(Ks[:,:,3]))
except:
    pass
#---------------------------------------------------------------
log_dir = Path(f'log{note}')
log_dir.mkdir(parents=True, exist_ok=True)
states_dir  = log_dir / 'states'
if save > 0:
    states_dir.mkdir(exist_ok=True)
fs      = open(log_dir/'avg.out', 'w')
fs2     = open(log_dir/'ps.out', 'w')
#------------------------------------------------------------------------------
@jax.jit
def local_energy(peps, ps, env, coups=None):
    ss      = batch.to_ss(jnp.array(ps)) #[Lx, Ly, Nb, 2]
    H_hd      = batch.coupling_hopping_hd(Ks, peps, ps, env, fTNS, JW, links=hd_links)
    H_v, _    = batch.coupling_hopping_v(Ks, peps, ps, env, fTNS, JW)
    H_hop     = H_hd + H_v
    H_U       = batch.coupling_hubbardU(U, ps, convention="I")
    H_up      = batch.coupling_mu(mu_up, ss[:,:,:,0])
    H_down    = batch.coupling_mu(mu_down, ss[:,:,:,1])
    H_sum     = H_hop + H_U + H_up + H_down
    print('H_sum.dtype  :', H_sum.dtype)
    return H_sum, ss.transpose([0,1,3,2]).reshape([-1,Nb]) #[Lx*Ly*2, Nb]
#------------------------------------------------------------------------------
def mcmc_onecol(keys, peps, ps, Dl, Dr, biter, env={}):
    r'''
    '''
    peps_r  = misc_j.rotate_array(peps, r=1, fermion=fTNS, x_=x_, y_=y_)
    #----
    ps_r            = misc_j.rotate_array(ps, r=1)
    keys, REr, *_   = batch.SL_env(keys, peps_r, ps_r, Dr, biter=biter, side='R', fermion=fTNS)
    keys, _, ps_r   = batch.MC_sweep_onecol(keys, peps_r, ps_r, Dl, REr, biter, fermion=fTNS)
    #----
    ps              = misc_j.rotate_array(ps_r, r=-1)
    keys, RE, *_    = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R', fermion=fTNS)
    keys, env, ps   = batch.MC_sweep_onecol(keys, peps, ps, Dl, RE, biter, fermion=fTNS)
    return keys, ps, env  #env contains only LE
#------------------------------------------------------------------------------
def mcmc_twocol(keys, peps, ps, Dl, Dr, biter, env={}):
    r'''
    '''
    if env.get('RE') is None:
        keys, RE, *_    = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R', fermion=fTNS)
    else:
        RE = env.get('RE')
    keys, env, ps   = batch.MC_sweep_twocol(keys, peps, ps, Dl, RE, biter, fermion=fTNS)
    return keys, ps, env
#------------------------------------------------------------------------------
if __name__ == '__main__':
    r'''
    '''
    nd  = 4 if spinful else 2
    Np  = (Lx-2)*(Ly-2)*D**4*nd + (Lx-2+Ly-2)*2*D**3*nd + 4*D**2*nd #bulk + edge + corner
    Ng  = (Lx*(Ly-1) + Ly*(Lx-1)) * D**2
    Np  = Np // 2
    Ng  = Ng // 2
    Nk  = (Lx-1)*(Ly-1)
    print('seed     :', seed)
    print('backend  :', jnp.array([1]).device)
    print('spinful  :', spinful)
    print('DTYPE    :', DTYPE)
    print('note_1   :', note_1)
    print('note_2   :', note_2)
    print('Np       :', Np)
    print('Ng       :', Ng)
    print('Nk       :', Nk)
    print(f'rank     : Np - (Ng - Nk) - 2 = {Np} - ({Ng} - {Nk}) - 2 = {Np-Ng+Nk-2}')

    if os.path.exists(restart):
        print('wf load (file found)  :', restart)
        with open(restart, 'rb') as file:
            peps = pickle.load(file)
        try:
            T0  = float(misc.parse(restart)['T'])
        except Exception:
            T0  = 0
        Z2.measure_OD(peps, st='init peps')
    else:
        print('state not found. Random initialization.', restart)
        peps = util.random_peps(Lx, Ly, D, DTYPE, d=nd, dist=restart)
        T0   = 0
    print('T0   :', T0)
    qs  = np.zeros([Lx, Ly], dtype=int)
    for x in range(Lx):
        for y in range(Ly):
            if not isinstance(peps[x][y], tuple):
                q   = int(sys.M % 2 == 1 and x == x_ and y == y_)
                peps[x][y] = (q, peps[x][y])
            else:
                q,_ = peps[x][y]
            qs[x][y] = q
    print('qs   :\n', misc.show(qs))
    Z2.clean_OD(peps, st='init peps')
    misc.print_chi(peps)
    if col == 1:
        _mcmc   = jax.jit(partial(mcmc_onecol, Dl=Dl, Dr=Dr, biter=biter))
    elif col == 2:
        _mcmc   = jax.jit(partial(mcmc_twocol, Dl=Dl, Dr=Dr, biter=biter))
    _SL_env = jax.jit(partial(batch.SL_env, Dp=Dl, biter=biter, fermion=fTNS, x_=x_, y_=y_), static_argnames=['side'])
    _loc_E  = jax.jit(local_energy)

    if SR in [1,2,3]:
        _SL_o       = jax.jit(partial(batch.SL_O, fermion=fTNS))
        _to_array   = jax.jit(Z2.to_array)
        _precond    = jax.jit(partial(gr.preconditioner_O, M=M, projective=True, N=2)) if Q else None
    else:
        _SL_o       = jax.jit(partial(batch.SL_o, fermion=fTNS))
        _to_array   = jax.jit(batch_dense.to_array)
        _precond    = None

    args_0 = {
        'exact'   : exact,
        'Ns'      : Ns,
        'burn'    : burn,
        '_SL_env' : _SL_env,
        '_mcmc'   : _mcmc,
        '_loc_E'  : _loc_E,
        '_SL_o'   : _SL_o,
        'col'     : col,
        'verbose' : True,
        }
    args_1 = {
        'reg'     : reg,
        'SR'      : SR,
        'batch'   : batch,
        '_precond': _precond,
        }
    gd_args = {'args_0': args_0, 'args_1': args_1}

    ps      = util.np_to_jnp(util.get_ps(Nb, Lx, Ly, M=M, exact=exact, configs=configs if exact else None, spinful=True, Mu=Mu, Md=Md))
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
        Z2.measure_OD(peps, st='peps')
        misc.save_wf(k, peps, T0, ps, save=save, states_dir=states_dir, prefix=note_1+'_', suffix='_'+note_2, dt=dt)
        t0      = time.time()
        keys, ps, peps, info = _tvmc(keys, ps, peps, coups=coups)
        misc.output(k, ps, info, fs, fs2, t0, T0=T0, dt=dt, Lx=Lx, Ly=Ly, spinful=True, verbose=verbose)
        print('run time :', time.time() - t0)
