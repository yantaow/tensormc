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
p.add_argument('--L', type=int, default=-1)
p.add_argument('--Lx', type=int, default=-1)
p.add_argument('--Ly', type=int, default=-1)
p.add_argument('--exact', type=int, default=0)
p.add_argument('--col', type=int, default=0)
p.add_argument('--SR', type=int, default=8)
p.add_argument('--Q', type=int, default=1)
p.add_argument('--reg', type=float, default=1e-3)
p.add_argument('--ad', type=int, default=0)  # LM lagged auto-damping of reg
p.add_argument('--reg_lo', type=float, default=1e-8)
p.add_argument('--reg_hi', type=float, default=1e-2)
p.add_argument('--D', type=int, default=4)
p.add_argument('--f', type=int, default=3)
p.add_argument('--biter', type=int, default=6)
p.add_argument('--Nb', type=int, default=1024)
p.add_argument('--Ns', type=int, default=1)
p.add_argument('--burn', type=int, default=0)
p.add_argument('--pburn', type=int, default=40)
p.add_argument('--stps', type=int, default=1000)
p.add_argument('--dt', default='0.05')
p.add_argument('--lr', type=float, default=0.1)
p.add_argument('--RK', type=int, default=1)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--verbose', type=int, default=1)
p.add_argument('--save', type=int, default=10)
p.add_argument('--restart', default='uniformP')
p.add_argument('--T0', type=float, default=0)
p.add_argument('--ds', type=bool, default=True)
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

J       = 1
if 'AFM' in note_:
    delta *= -1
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
import sample_Vphi.sampler_Vphi as Vphi
import fid as fid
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
note_1  = '{}_{}x{}_D{}'.format(model, Lx, Ly, D)
note_2  = 'f{}_dt{}_lr{}_SR{}_reg{}_Nb{}_qr{}_seed{}'.format(f, dt, lr, SR, reg, Nb, qr_method, seed)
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
        keys, RE, *_    = batch.SL_env(keys, peps, ps, Dr, biter=biter, side='R')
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
    I       = info['I'].real
    print('I        :', I)
    print('p_accpt  :', info.get('p_accpt', 1), flush=True)
    output  = [k, T0 + k*abs(lr), I, 0, info['p_accpt'], 0, time.time() - t1]
    output  += [info['error_0'], info['error'], info['|gd|'], info['|X|'], max(info['epsRE'])]
    output  += [info.get('reg', reg), info.get('rho', float('nan'))]
    fs.write('\t'.join([str(num) for num in output]) + '\n')
    fs.flush()
#      output2 = [k, T0 + k*abs(dt), H_avg.real] + X_avg.real.flatten().tolist()
#      fs2.write('\t'.join([str(num) for num in output2]) + '\n')
#      fs2.flush()
#------------------------------------------------------------------------------
@jax.jit
def descend(peps, gd, stp):
    r'''
    Input:
        peps    : 2D list of jnp-arrays
        gd      : Np-vec of gradients
        stp     : time step
    Return:
        peps    : peps - gd * stp
    '''
    gd  = batch.to_array(gd, peps)
    return jax.tree.map(lambda p, dp: p - stp*dp, peps, gd)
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
    print('Np       :', Np)
    print('Ng       :', Ng)
    print('Nk       :', Nk)
    print(f'rank     : Np - (Ng - Nk) - 1 = {Np} - ({Ng} - {Nk}) - 1 = {Np-Ng+Nk-1}')

    if os.path.exists(restart):
        print('wf load (file found)  :', restart)
        with open(restart, 'rb') as file:
            peps = pickle.load(file)
    else:
        print('state not found. Random initialization.', restart)
        peps = util.random_peps(Lx, Ly, D, DTYPE, d=nd, dist=restart)
    misc.print_chi(peps)
    J           = Vphi.build_J_opp(Lx, Ly, dtype=jnp.float64)
    _mcmc_psi   = jax.jit(partial(mcmc, Dl=Dl, Dr=Dr, biter=biter, ds=ds))
    _mcmc_phi, _amp_phi = Vphi.get_mcmc2_amp2(Lx, Ly, dt, J, delta)
    _mcmc_phi   = jax.jit(_mcmc_phi)
    _amp_phi    = jax.jit(_amp_phi)
    _SL_env = jax.jit(partial(batch.SL_env, Dp=Dr, biter=biter), static_argnames=['side'])
    if SR in [1,2,3]:
        _SL_o       = jax.jit(batch.SL_O)
    else:
        _SL_o       = jax.jit(batch.SL_o)
    _ptvmc  = partial(fid.ptvmc,
        exact=exact,
        SR=SR,
        _mcmc_psi=_mcmc_psi,
        _mcmc_phi=_mcmc_phi,
        _amp_phi=_amp_phi,
        _SL_env=_SL_env,
        _SL_O=_SL_o,
        _descend=descend,
        stp=lr,
        batch=batch,
        ad=bool(ad),
        reg_lo=reg_lo,
        reg_hi=reg_hi,
        )
    #_ptvmc  = jax.jit(_ptvmc)

    ps_x    = util.np_to_jnp(get_ps(Nb))
    ps_y    = util.np_to_jnp(get_ps(Nb))
    key     = jax.random.PRNGKey(seed)
    keys    = jax.random.split(key, Nb) #constantly update
    if jax.local_device_count() > 1:
        keys = jax.device_put(keys, shard)
        ps_x = jax.device_put(ps_x, shard)
        ps_y = jax.device_put(ps_y, shard)
        peps = jax.device_put(peps, jax.sharding.NamedSharding(mesh, PS()))  # replicate on the mesh

    if not exact:
        for k in range(pburn):
            print('-'*5, 'x burn:', k, '-'*5)
            keys, ps_x, _ = _mcmc_psi(keys, peps, ps_x)
        for k in range(pburn):
            print('-'*5, 'y burn:', k, '-'*5)
            keys, ps_y  = _mcmc_phi(keys, ps_y)

    reg_cur = reg
    I_prev  = None
    M_prev  = None
    for k in range(stps):
        print('-'*10, f'k{k}_T{T0+k*abs(dt):.3f}_' + note, '-'*10)
        misc.save_wf(k, peps, T0, save=save, states_dir=states_dir, prefix='wf_', suffix='_', dt=dt)
        t0      = time.time()
        keys, ps_x, ps_y, peps, info = _ptvmc(
            keys, ps_x, ps_y, peps, reg=reg_cur, I_prev=I_prev, M_prev=M_prev)
        if ad:
            reg_cur = info['reg']
            I_prev  = info['I_noCV']
            M_prev  = info['M']
        output(k, (ps_x, ps_y), info, fs, fs2, t0, T0=T0)
        print('F        :', info['F'])
        print('I        :', info['I'])
        if ad:
            print('reg      :', info['reg'])
            print('rho      :', info['rho'])
        print('epsRE    :', np.array(info['epsRE']))
        print('run time :', time.time() - t0)

