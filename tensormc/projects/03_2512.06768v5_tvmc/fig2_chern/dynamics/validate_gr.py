import os, sys, pickle
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

sys.qr_method = 'chol'
sys.DTYPE = jnp.complex128
sys.M = 24

import tensormc.networks.fpeps.Z2 as Z2
import tensormc.networks.fpeps.gauge_redundancy as gr
import tensormc.networks.fpeps.batch as batch
import tensormc.networks.peps.utils as util

WF = '../wfs/Chern_6x6_M24_D4_pin1_gs.npz'
with open(WF, 'rb') as f:
    peps = pickle.load(f)
Lx, Ly = len(peps), len(peps[0])
# ensure charge-tagged
for x in range(Lx):
    for y in range(Ly):
        if not isinstance(peps[x][y], tuple):
            peps[x][y] = (0, peps[x][y])
Z2.clean_OD(peps, st='peps')
print('Lx,Ly =', Lx, Ly)

# ---------- (a) roundtrip to_vec(to_array) == id ----------
Np_from_precond = None
v0 = Z2.to_vec(peps, batched=False)
Np = v0.shape[0]
print('Np (to_vec) =', Np)
rng = np.random.default_rng(0)
v = jnp.array(rng.standard_normal(Np))
arr = Z2.to_array(v, peps)          # vec -> peps-shaped arrays
arr = [[(peps[x][y][0], arr[x][y]) for y in range(Ly)] for x in range(Lx)]
v_rt = Z2.to_vec(arr, batched=False)
print('roundtrip |to_vec(to_array(v)) - v| =', float(jnp.linalg.norm(v_rt - v)),
      '  |v| =', float(jnp.linalg.norm(v)))

# ---------- (b) preconditioner shape / rank ----------
D = peps[0][0][1].shape[2]
N = 2
chi = D//N
dim = N*chi**2
Ng_raw = (Lx*(Ly-1) + Ly*(Lx-1)) * dim
Nk = (Lx-1)*(Ly-1)
Ng_indep = Ng_raw - Nk
print(f'Ng_raw={Ng_raw} Nk={Nk} Ng_indep={Ng_indep}  (+2 for M & projective) -> expect Np-{Ng_indep+2}')
Q = gr.preconditioner_O(peps, M=sys.M, projective=True, N=2)
print('Q.shape =', Q.shape, ' -> gauge modes removed =', Np - Q.shape[1])
print('expected removed =', Ng_indep + 2)
# isometry check
QtQ = Q.conj().T @ Q
print('|Q^dag Q - I| =', float(jnp.linalg.norm(QtQ - jnp.eye(Q.shape[1]))))

# ---------- (c) gauge vectors are ~null vectors of S ----------
# build a small O matrix from SL_O on random configs, check O @ gaugevec ~ 0
M = sys.M
Nb = 64
ps = np.zeros([Lx, Ly, Nb], dtype=int)
for n in range(Nb):
    S = util.ss_from_config(Lx, Ly, rng.choice(Lx*Ly, M, replace=False))
    ps[:, :, n] = S
ps = util.np_to_jnp(ps)
biter = 6
Dl = 3*D
fTNS = 1
key = jax.random.PRNGKey(0)
keys = jax.random.split(key, Nb)
keys, LE, *_ = batch.SL_env(keys, peps, ps, Dl, biter=biter, side='L', fermion=fTNS)
keys, RE, *_ = batch.SL_env(keys, peps, ps, Dl, biter=biter, side='R', fermion=fTNS)
O = batch.SL_O(peps, ps, {'LE': LE, 'RE': RE}, fermion=fTNS)   # (Nb, Np)
O = O - jnp.mean(O, axis=0, keepdims=True)        # center like SR
print('O.shape =', O.shape)
gv = gr.gauge_vectors(peps, projective=True, M=M, N=2)   # (Np, Ng+2)
OG = O @ gv                                       # (Nb, Ng+2) should be ~0
rand = jnp.array(rng.standard_normal((Np, gv.shape[1])))
Orand = O @ rand
print('||O @ gauge_vectors|| =', float(jnp.linalg.norm(OG)))
print('||O @ random||        =', float(jnp.linalg.norm(Orand)), ' (reference scale)')
print('ratio gauge/random    =', float(jnp.linalg.norm(OG)/jnp.linalg.norm(Orand)))
