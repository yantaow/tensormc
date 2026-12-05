import os, sys, argparse
#---------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument('--jax_cache', type=int, default=1)  # JAX persistent compilation cache
p.add_argument('--comp', type=int, default=1)
p.add_argument('--jaxmg', type=int, default=0)
p.add_argument('--DTYPE', default='complex')
p.add_argument('--qr_method', default='chol')
p.add_argument('--model', default='rydberg')
p.add_argument('--delta', type=float, default=19.48)  #delta>0: FM, delta <0 : AFM
p.add_argument('--tau', type=float, default=1.45)
p.add_argument('--L', type=int, default=-1)
p.add_argument('--Lx', type=int, default=-1)
p.add_argument('--Ly', type=int, default=-1)
p.add_argument('--exact', type=int, default=0)
p.add_argument('--col', type=int, default=0)
p.add_argument('--SR', type=int, default=8)
p.add_argument('--Q', type=int, default=1)
p.add_argument('--reg', type=float, default=1e-3)
p.add_argument('--D', type=int, default=4)
p.add_argument('--f', type=int, default=3)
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
p.add_argument('--ds', type=int, default=1)
p.add_argument('--note_', default='FM')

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
import scipy as sp
from itertools import combinations
import time, math, parse, pickle
import jax.numpy as jnp
import jax.profiler
import warnings
from functools import partial
from pathlib import Path

assert note_ in ['FM', 'AFM']
from datetime import datetime
now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print('time 0   :', now)
print('args     :', globals()['args'])
print('backend  :', jax.default_backend())
print('===== env =====')
print('jax ver  :', jax.__version__)
print('conda env:', os.environ.get('CONDA_DEFAULT_ENV', '?'))
for k in sorted(os.environ):
    if 'XLA' in k or 'CUDA' in k or 'jax' in k or 'JAX' in k:
        print(f'{k}={os.environ[k]}')
#---------------------------------------------------------------
if L < 0:
    assert Lx > 0 and Ly > 0
else:
    assert Lx < 0 and Ly < 0
    Lx, Ly  = L, L
fL, fR  = f, f
Dl      = fL * D
Dr      = fR * D
#---------------------------------------------------------------
assert DTYPE in ['float', 'complex', 'real']
sys.qr_method   = qr_method
sys.DTYPE       = jnp.complex128 if DTYPE == 'complex' else jnp.float64
DTYPE           = sys.DTYPE
if not comp:
    jax.config.update('jax_disable_jit', True)
#---------------------------------------------------------------
import tensormc.misc as misc
import tensormc.misc_jax as misc_j
import tensormc.networks.peps.utils as util
import tensormc.networks.peps.batch_ising as batch_ising
import tensormc.networks.peps.batch as batch
import tensormc.networks.peps.gauge_redundancy as gr
import tensormc.src.propagator as pro
import tensormc.src.vmc_xz as vmc
#------------------------------------------------------------------------------
if exact:
    Nb  = 2**(Lx*Ly)
    Ns  = 1
    burn = 0
#---------------------------------------------------------------
if seed < 0:
    seed = random.randrange(10000)
np.random.seed(seed)
np.set_printoptions(precision=7, linewidth=1e10, suppress=False, threshold=1000)
#---------------------------------------------------------------
if L > 0:
    note_1  = '{}_L{}_D{}'.format(model, L, D)
else:
    note_1  = '{}_{}x{}_D{}'.format(model, Lx, Ly, D)
note_2  = 'f{}_dt{}_col{}_SR{}_Q{}_reg{}_Nb{}_Ns{}_burn{}_ds{}_qr{}_exact{}_seed{}_RK{}'\
        .format(f, dt, col, SR, Q, reg, Nb, Ns, burn, ds, qr_method, exact, seed, RK)
note    = note_1 + '_' + note_2 + '_' + note_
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
delta   = abs(delta)
#------------------------------------------------------------------------------
def field_h(t):
    r'''Staggered transverse field h(x,y,t)=delta*exp(-t/tau) on the even sublattice
    (== the field used in local_energy_Y); for program-level <H_Y>/<H_XZ> reconstruction.'''
    x   = jnp.arange(Lx)[:, None]
    y   = jnp.arange(Ly)[None, :]
    d   = -delta if note_ == 'AFM' else delta
    return d * jnp.exp(-t/tau) * (1-(x + y) % 2)
#------------------------------------------------------------------------------
sigma_y  = jnp.array([[0,-1j],[1j,0]])
@jax.jit
def local_energy_Y(peps, ps, env, coups=None, delta=delta):
    print('Compile local_energy_Y()')
    Y   = batch_ising.coupling_onesite(peps, ps, env, O=sigma_y)
    Y   = jnp.array(Y) #(Lx, Ly, Nb)
    x   = jnp.arange(Lx)[:, None]   # shape (Lx, 1)
    y   = jnp.arange(Ly)[None, :]   # shape (1, Ly)
    if note_ == 'AFM':
        delta *= -1
    h   = delta * jnp.exp(-coups['t']/tau) * (1-(x + y) % 2) # shape (Lx, Ly)
    Hs  = (1+Y)/2 #(Lx, Ly, Nb)
    Hs  = h * Hs.transpose([2,0,1]) #(Nb,Lx,Ly)
    H_sum   = jnp.sum(Hs, axis=(1,2))
    #print('h    :\n', misc.show(np.array(h)))
    return H_sum, Y
#------------------------------------------------------------------------------
@jax.jit
def local_energy_diag(peps, ps, env, coups=None):
    r'''
    E = -1/2 * sum_{i<j} 1/r_ij^3 sigma_i^z sigma_j^z
    '''
    print('Compile local_energy_diag()')
    Z       = jnp.array(ps)          # (Lx, Ly, Nb)
    Z       = 1 - 2 * Z              # 0 -> +1, 1 -> -1
    Lx, Ly, Nb = Z.shape
    N       = Lx * Ly
    Z       = Z.reshape(N, Nb)  # (N, Nb)
    coords  = jnp.array([(x, y) for x in range(Lx) for y in range(Ly)])
    i, j    = jnp.triu_indices(N, k=1)
    rij     = jnp.linalg.norm(coords[i] - coords[j], axis=1)
    Jij     = 1.0 / rij**3
    E       = -1/2 * jnp.sum(Jij[:, None] * Z[i] * Z[j], axis=0)
    return E, Z
#------------------------------------------------------------------------------
@jax.jit
def local_energy_YZ(peps, ps, env, coups=None):
    H_ZZ, _ = local_energy_diag(peps, ps, env)
    H_Y, Y  = local_energy_Y(peps, ps, env, coups=coups)
    return H_ZZ + H_Y, Y
    #return H_ZZ, Y
#------------------------------------------------------------------------------
def mcmc(keys, peps, ps, Dl, Dr, biter, env={}, ds=True):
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
def get_ps(Nb):
    r'''
    Return:
        2D list of ps
    '''
    ps = np.zeros([Lx, Ly, Nb], dtype=int)
    for n in range(Nb):
        if exact:
            S = misc.to_base_N(n, 2, length=Lx*Ly)
            S = np.reshape(S, [Lx,Ly])
        else:
            #S = misc.to_base_N(np.random.randint(0, 2**(Lx*Ly)), 2, length=Lx*Ly)
            S = [np.random.randint(0, 2) for i in range(Lx*Ly)]
            S = np.reshape(S, [Lx,Ly])
        ps[:, :, n] = S
    return ps
#------------------------------------------------------------------------------
def output(k, ps, info, fs, fs2, t1, T0=0):
    r'''
    '''
    H_avg   = info['H_avg']
    H_std   = info['H_std']
    H_ste   = info['H_ste']
    X_avg   = info['X_avg'].reshape([Lx, Ly]).real
    Y_avg   = info['Z_avg'].reshape([Lx, Ly]).real
    H_Y     = float(jnp.sum(field_h(T0 + k*abs(dt)) * (1 + Y_avg) / 2))  # <H_Y>, == local_energy_Y
    H_XZ    = H_avg.real - H_Y                                            # field-free interaction energy
    print('H_avg    :', H_avg, '+/-', H_ste, flush=True)
    print('H_std    :', H_std.real, flush=True)
    print('H_XZ     :', H_XZ, flush=True)
    print('p_accpt  :', info.get('p_accpt', 1), flush=True)
    if verbose:
        print('X_avg   :\n', misc.show(X_avg))
        print('Y_avg   :\n', misc.show(Y_avg))
    output  = [k, T0 + k*abs(dt), H_XZ, H_ste.real, info.get('p_accpt', 1), H_avg.real, time.time() - t1]
    output  += [info['error_0'], info['error'], info['|gd|'], info['|X|'], max(info['epsRE']), max(info['lossL'])]
    fs.write('\t'.join([str(num) for num in output]) + '\n')
    fs.flush()

    output2 = [k, T0 + k*abs(dt), H_XZ] + Y_avg.real.flatten().tolist()
    fs2.write('\t'.join([str(num) for num in output2]) + '\n')
    fs2.flush()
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
    print('note_2   :', note_2 + '_' + note_)
    print('delta    :', delta)
    print('tau      :', tau)
    print('Np       :', Np)
    print('Ng       :', Ng)
    print('Nk       :', Nk)
    print(f'rank     : Np - (Ng - Nk) - 1 = {Np} - ({Ng} - {Nk}) - 1 = {Np-Ng+Nk-1}')

    if os.path.exists(restart):
        print('wf load (file found)  :', restart)
        with open(restart, 'rb') as file:
            peps = pickle.load(file)
        try:
            params = misc.parse(restart, splitter=r'_')
            print('param:', params)
            T0  = float(params['T'])
        except:
            T0  = 0
    else:
        print('state not found. Random initialization.', restart)
        peps = util.random_peps(Lx, Ly, D, DTYPE, d=nd, dist=restart)
    print('T0       :', T0)
    misc.print_chi(peps)

    _mcmc   = jax.jit(partial(mcmc, Dl=Dl, Dr=Dr, biter=biter, ds=ds))
    _SL_env = jax.jit(partial(batch.SL_env, Dp=Dr, biter=biter), static_argnames=['side'])
    _to_array = jax.jit(batch.to_array)
    if SR in [1,2,3]:
        _SL_o       = jax.jit(batch.SL_O)
    else:
        _SL_o       = jax.jit(batch.SL_o)
    args_0  = {
        'exact'   : exact,
        'Ns'      : Ns,
        'burn'    : burn,
        '_SL_env' : _SL_env,
        '_mcmc'   : _mcmc,
        '_SL_o'   : _SL_o,
        'col'     : col,
        'verbose' : True,
        '_SL_fid' : batch.SL_fidelity,
        }
    args_1  = {
        'reg'     : reg,
        'SR'      : SR,
        'batch'   : batch,
        '_loc_E_X': local_energy_diag,
        '_loc_E_Z': local_energy_YZ,
        '_precond': jax.jit(partial(gr.preconditioner_O, M=None, projective=True)) if Q else None,
        }
    gd_args = {'args_0': args_0, 'args_1': args_1}

    ps_x    = util.np_to_jnp(get_ps(Nb))
    ps_z    = util.np_to_jnp(get_ps(Nb))
    key     = jax.random.PRNGKey(seed)
    keys    = jax.random.split(key, Nb) #constantly update
    if jax.local_device_count() > 1:
        keys = jax.device_put(keys, shard)
        ps_x = jax.device_put(ps_x, shard)
        ps_z = jax.device_put(ps_z, shard)
        peps = jax.device_put(peps, jax.sharding.NamedSharding(mesh, PS()))  # replicate on the mesh

    if not exact:
        peps_x  = vmc.change_basis(peps)
        for k in range(pburn):
            print('-'*5, 'x burn:', k, '-'*5)
            t0  = time.time()
            keys, ps_x, _ = _mcmc(keys, peps_x, ps_x)
            print('mc time  :', time.time() - t0)
        for k in range(pburn):
            print('-'*5, 'z burn:', k, '-'*5)
            t0  = time.time()
            keys, ps_z, _ = _mcmc(keys, peps, ps_z)
            print('mc time  :', time.time() - t0)

    ps      = (ps_x, ps_z)
    bs, cs  = pro.get_RK_coeffs(RK)
    _tvmc   = partial(vmc.tvmc_RK, dt=dt, bs=bs, cs=cs, gd_args=gd_args, _to_array=_to_array)
    coups   = {'t': T0}
    for k in range(stps):
        print('-'*10, f'k{k}_T{T0+k*abs(dt):.3f}_' + note, '-'*10)
        misc.save_wf(k, peps, T0, save=save, states_dir=states_dir, prefix='wf_', suffix='_', dt=dt)
        t0      = time.time()
        keys, ps, peps, info = _tvmc(keys, ps, peps, coups=coups)
        output(k, ps, info, fs, fs2, t0, T0=T0)
        print('run time :', time.time() - t0)

