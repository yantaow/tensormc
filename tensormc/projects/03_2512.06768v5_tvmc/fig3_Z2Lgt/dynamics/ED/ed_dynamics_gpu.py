r'''
GPU ED benchmark for the 6x6 pure-Z2 quench (fig3_Z2Lgt/dynamics_new).

Same model / conventions / kick / observable as ed_dynamics.py (see its header):
    H  = 4g*sum_l n_l  - 2h*sum_p B_p      (reduced active-vertical basis, dim=2^25)
    kick = Z on right link of (0,0) = Z_0
    observable Bps[x][y] = <B_p>,  plaquette index p = x*(Ly-1)+y  (frame = identity)

Split for speed:
  * GS on CPU via scipy eigsh on a CSR H (matrix built matrix-free from permutation
    blocks); E0 = -38.53687 for 6x6 g=0.1 h=1 (matches tVMC -38.5369).
  * real-time on GPU (JAX), matrix-free: H|psi> = HE*psi - 2h*sum_p psi[idx_p],
    idx_p = base XOR mask_p (a gather).  RK4 with many small substeps -- the GPU
    matvec is cheap, so dt_int is tiny (dt_int*||H|| << 1) and RK4's O(y^6) damping
    of high-energy modes is negligible; energy is conserved to ~1e-6.
'''
import os, sys, time, argparse
import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import eigsh

p = argparse.ArgumentParser()
p.add_argument('--Lx', type=int, default=6)
p.add_argument('--Ly', type=int, default=6)
p.add_argument('--h',  type=float, default=1.0)
p.add_argument('--g',  type=float, default=0.1)
p.add_argument('--dt', type=float, default=0.02)   # recorded time step (matches |tVMC dt|)
p.add_argument('--T',  type=float, default=3.0)
p.add_argument('--sub',type=int,   default=20)     # RK4 substeps per recorded dt
p.add_argument('--out',default='ed_ps.out')
args = p.parse_args()

Lx, Ly, h, g = args.Lx, args.Ly, args.h, args.g
length = (Lx-1)*(Ly-1)
dim    = 1 << length
print(f'Lx,Ly {Lx},{Ly}  h,g {h},{g}  dim 2^{length}={dim}', flush=True)

base = np.arange(dim, dtype=np.int64)
bits = [((base >> np.int64(length-1-i)) & 1).astype(np.int8) for i in range(length)]

# ---- electric diagonal (all 60 links; horizontals+last-col fixed by Gauss-law XOR)
n_sum = np.zeros(dim, dtype=np.int32)
for y in range(Ly):
    s = np.zeros(dim, dtype=np.int8)
    for x in range(Lx-1):
        if y < Ly-1: s ^= bits[x*(Ly-1) + y]
        if y > 0:    s ^= bits[x*(Ly-1) + (y-1)]
        n_sum += s
for y in range(Ly-1):
    s = np.zeros(dim, dtype=np.int8)
    for x in range(Lx-1):
        s ^= bits[x*(Ly-1) + y]
    n_sum += s
for i in range(length):
    n_sum += bits[i]
HE = (4.0*g) * n_sum.astype(np.float64)

# ---- plaquette masks: B_p = X_i (X_i' if x<Lx-2), i=x*(Ly-1)+y, i'=(x+1)*(Ly-1)+y
def qmask(i):
    return np.int64(1) << np.int64(length - 1 - i)
masks = []
for x in range(Lx-1):
    for y in range(Ly-1):
        m = int(qmask(x*(Ly-1)+y))
        if x < Lx-2:
            m ^= int(qmask((x+1)*(Ly-1)+y))
        masks.append(np.int64(m))
Np   = len(masks)
mB2h = -2.0*h

# ---- ground state (CPU, CSR eigsh)
t0 = time.time()
rows = [base] + [base ^ m for m in masks]
cols = [base] + [base for _ in masks]
data = [HE]   + [np.full(dim, mB2h) for _ in masks]
H = sps.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(dim, dim))
del rows, cols, data
print('H build', time.time()-t0, 's  nnz', H.nnz, flush=True)
t0 = time.time()
w, v = eigsh(H, k=1, which='SA')
E0 = float(w[0])
gs = v[:, 0]
print('GS eig', time.time()-t0, 's  E0', repr(E0), flush=True)
del H

# ================================================================ GPU real-time
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
print('jax backend:', jax.default_backend(), flush=True)

idx_np = np.stack([(base ^ m).astype(np.int32) for m in masks])   # (Np, dim)
HE_j   = jnp.asarray(HE)
IDX    = jnp.asarray(idx_np)
sign0  = (1 - 2*bits[0]).astype(np.float64)                       # Z_0 kick
psi    = jnp.asarray((gs * sign0).astype(np.complex128))
del idx_np

@jax.jit
def Hmv(psi):
    out = HE_j * psi
    for pp in range(Np):
        out = out + mB2h * psi[IDX[pp]]
    return out

@jax.jit
def rk4(psi, dt):
    k1 = -1j*Hmv(psi)
    k2 = -1j*Hmv(psi + 0.5*dt*k1)
    k3 = -1j*Hmv(psi + 0.5*dt*k2)
    k4 = -1j*Hmv(psi + dt*k3)
    return psi + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

@jax.jit
def observe(psi):
    nrm = jnp.vdot(psi, psi).real
    E   = jnp.vdot(psi, Hmv(psi)).real / nrm
    Bp  = jnp.stack([jnp.vdot(psi, psi[IDX[pp]]).real for pp in range(Np)]) / nrm
    return E, nrm, Bp

@jax.jit
def advance(psi, dt_int, nsub):
    def body(i, s):
        return rk4(s, dt_int)
    return jax.lax.fori_loop(0, nsub, body, psi)

dt_rec = args.dt
nsub   = args.sub
dt_int = dt_rec / nsub
nrec   = int(round(args.T / dt_rec)) + 1

fs = open(args.out, 'w')
t0 = time.time()
for k in range(nrec):
    E, nrm, Bp = observe(psi)
    E = float(E)
    nrm = float(nrm)
    Bp = np.asarray(Bp)
    fs.write('\t'.join(str(x) for x in ([k, k*dt_rec, E] + Bp.tolist())) + '\n')
    fs.flush()
    if k % 10 == 0:
        print(f'k{k:4d} T{k*dt_rec:6.3f}  E={E:.8f}  |psi|^2={nrm:.8f}  ({time.time()-t0:.1f}s)', flush=True)
    psi = advance(psi, dt_int, nsub)
fs.close()
print('done. wrote', args.out, 'in', time.time()-t0, 's', flush=True)
