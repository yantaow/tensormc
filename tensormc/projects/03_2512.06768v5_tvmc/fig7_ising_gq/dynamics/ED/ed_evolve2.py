r'''
Scalable ED evolver for the 2D transverse-field Ising quench, in the rotated
"IsingXXZ" frame produced by peps_to_vec (Hadamard on every physical leg):

    H = - sum_<ij> X_i X_j  -  g sum_i Z_i

Observable <Z_i> in this frame == <sigma^x_i> of the original IsingZZX model.

Everything is done in the *physical / tensor-axis* convention: psi is a
[2]*N array whose axis (x,y) = x*Ly + y is physical site (x,y).  So
  - Z_i is diagonal with value z_i = 1-2*bit(axis i)
  - X_i X_j flips axes i and j  ->  jnp.flip(psi, axis=(i,j))
This is self-consistent (H and observable use the same site<->axis map), so
site (x,y) is unambiguously physical and the center (Lx//2,Ly//2) is the
lattice center -- matching tVMC's <sigma^x> ordering.

Evolution: psi(t) = exp(-iHt) psi0 via RK4 with `nsub` fine substeps per macro
step dt (||H|| ~ O(N) is large, so substeps are needed for accuracy).  jax, GPU
if visible.  Matrix-free -- scales to 5x5 = 2^25 (0.5 GB state vector).

Output ps_<model>_<Lx>x<Ly>_D<D>_exact.out, one row per step (framework format):
    k   T0+|k*dt|   <H>   <Z_00> <Z_01> ...   (row-major x*Ly+y)
'''
import os, time, argparse
import numpy as np
import parse as parselib

p = argparse.ArgumentParser()
p.add_argument('--npy',    required=True)
p.add_argument('--g',      type=float, default=3.04438)
p.add_argument('--dt',     type=float, default=0.02)
p.add_argument('--k_iter', type=int,   default=201)
p.add_argument('--nsub',   type=int,   default=20)
p.add_argument('--bc',     default='OBC')
p.add_argument('--out',    default='')
args = p.parse_args()

base = os.path.basename(args.npy)
res  = parselib.parse('{}_{}x{}_D{}_T{}.npy', base) or parselib.parse('{}_{}x{}_D{}_T{}', base)
model = res[0]
Lx = int(res[1])
Ly = int(res[2])
D = int(res[3])
T0 = float(res[4])
N = Lx*Ly
g = args.g
print(f'model={model} Lx={Lx} Ly={Ly} D={D} T0={T0}  N={N} dim=2^{N}')
site = lambda x, y: x*Ly + y
ic = site(Lx//2, Ly//2)
print('center site (x,y) =', (Lx//2, Ly//2), '-> flat', ic)

def nn_bonds(Lx, Ly, bc='OBC'):
    b = []
    for x in range(Lx):
        for y in range(Ly):
            i = site(x, y)
            if bc == 'PBC' or x+1 < Lx:
                j = site((x+1) % Lx, y)
                b.append((min(i, j), max(i, j)))
            if bc == 'PBC' or y+1 < Ly:
                j = site(x, (y+1) % Ly)
                b.append((min(i, j), max(i, j)))
    return sorted(set(b))
bonds = nn_bonds(Lx, Ly, args.bc)
print(f'{len(bonds)} bonds')

psi0 = np.load(args.npy).astype(np.complex128).reshape(-1)
psi0 /= np.sqrt(np.vdot(psi0, psi0).real)
out = args.out or f'ps_{model}_{Lx}x{Ly}_D{D}_exact.out'

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from functools import partial
print('jax backend:', jax.default_backend())
shp = tuple([2]*N)

# diagonal value of  -g sum_i Z_i  :  z_i = 1-2*bit(axis i)
def zaxis(i):
    s = [1]*N
    s[i] = 2
    return np.array([1.0, -1.0]).reshape(s)
diagZ = np.zeros(shp)
for i in range(N):
    diagZ = diagZ + np.broadcast_to(zaxis(i), shp)
Hdiag = jnp.asarray((-g*diagZ).reshape(-1))
bonds_ax = [(int(i), int(j)) for (i, j) in bonds]

@jax.jit
def Hpsi(psi):                       # psi flat (2^N,)
    pr  = psi.reshape(shp)
    out = Hdiag * psi
    acc = jnp.zeros_like(pr)
    for (i, j) in bonds_ax:
        acc = acc + jnp.flip(pr, axis=(i, j))    # X_i X_j
    return out - acc.reshape(-1)

@partial(jax.jit, static_argnames=('nsub',))
def macro_step(psi, dt, nsub):
    h = dt/nsub
    def body(_, ps):
        f  = lambda q: -1j*Hpsi(q)
        k1 = f(ps)
        k2 = f(ps + 0.5*h*k1)
        k3 = f(ps + 0.5*h*k2)
        k4 = f(ps + h*k3)
        return ps + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    return jax.lax.fori_loop(0, nsub, body, psi)

zv = jnp.asarray([1.0, -1.0])
@jax.jit
def observe(psi):
    pr  = (psi.conj()*psi).real
    ov  = jnp.sum(pr)
    prn = pr.reshape(shp)
    mz  = jnp.array([jnp.tensordot(prn, zv, axes=(i, 0)).sum() for i in range(N)]) / ov
    E   = jnp.vdot(psi, Hpsi(psi)).real / ov
    return mz, E

psi = jnp.asarray(psi0)
fo = open(out, 'w')
t_wall = time.time()
for k in range(args.k_iter):
    mz, E = observe(psi)
    mz = np.array(mz)
    E = float(E)
    row = [k, T0 + abs(k*args.dt), E] + mz.tolist()
    fo.write('\t'.join(str(v) for v in row) + '\n')
    fo.flush()
    if k % 10 == 0 or k == args.k_iter-1:
        print(f'k={k:4d} T={T0+abs(k*args.dt):.3f} <Z_c>={mz[ic]:.6f} E={E:.6f} ({time.time()-t_wall:.1f}s)')
    if k < args.k_iter-1:
        psi = macro_step(psi, args.dt, args.nsub)
fo.close()
print('done ->', out)
