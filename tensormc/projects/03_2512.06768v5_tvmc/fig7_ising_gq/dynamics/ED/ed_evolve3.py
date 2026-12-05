r'''
Scalable ED evolver for the 2D transverse-field Ising GLOBAL QUENCH of
arXiv:2512.06768 Eq.(25):   H_Ising = - sum_<ij> Z_i Z_j - h sum_i X_i ,
quench h: infinity -> h_c = 3.04438 (square-lattice critical field).
Initial state = product state polarized along +x  (|+x>^{tensor N}).
Observable: <sigma^x> at the middle site vs time.

We work in the Hadamard-rotated ("IsingXXZ") frame (X<->Z on every site):
    H = - sum_<ij> X_i X_j  -  g sum_i Z_i ,   observe <Z_i> == <sigma^x_i>.
There the initial +x product state becomes the single Z-basis state |0...0>
(all spins up, statevector index 0), and the observable <Z_i> is diagonal.

Physical / tensor-axis convention: psi is a [2]*N array, axis (x,y)=x*Ly+y is
site (x,y).  Z_i diagonal (z_i=1-2*bit axis i); X_iX_j = flip axes i,j.
Evolution exp(-iHt) via RK4 with `nsub` fine substeps per macro step dt
(||H||~O(N) large -> substeps needed).  jax, GPU if visible; matrix-free -> 2^25 ok.

--init plusx : start from |+x>^N (paper quench).  Requires --Lx --Ly (--T0 default 0).
--init npy   : start from --npy (e.g. a peps_to_vec state); Lx,Ly,T0 parsed from its name.

Output ps_<model>_<Lx>x<Ly>_exact.out (plusx) / _D<D>_exact.out (npy), framework format:
    k   T0+|k*dt|   <H>   <Z_00> <Z_01> ...   (row-major x*Ly+y)
'''
import os, time, argparse
import numpy as np
import parse as parselib

p = argparse.ArgumentParser()
p.add_argument('--init',   default='plusx', choices=['plusx', 'npy'])
p.add_argument('--npy',    default='')
p.add_argument('--Lx',     type=int, default=5)
p.add_argument('--Ly',     type=int, default=5)
p.add_argument('--model',  default='IsingZZX')
p.add_argument('--T0',     type=float, default=0.0)
p.add_argument('--g',      type=float, default=3.04438)
p.add_argument('--dt',     type=float, default=0.01)
p.add_argument('--k_iter', type=int,   default=401)
p.add_argument('--nsub',   type=int,   default=20)
p.add_argument('--bc',     default='OBC')
p.add_argument('--out',    default='')
args = p.parse_args()
g = args.g

if args.init == 'npy':
    base = os.path.basename(args.npy)
    res  = parselib.parse('{}_{}x{}_D{}_T{}.npy', base) or parselib.parse('{}_{}x{}_D{}_T{}', base)
    model = res[0]
    Lx = int(res[1])
    Ly = int(res[2])
    D = int(res[3])
    T0 = float(res[4])
    default_out = f'ps_{model}_{Lx}x{Ly}_D{D}_exact.out'
else:
    model, Lx, Ly, T0 = args.model, args.Lx, args.Ly, args.T0
    default_out = f'ps_{model}_{Lx}x{Ly}_exact.out'
N = Lx*Ly
print(f'init={args.init} model={model} Lx={Lx} Ly={Ly} T0={T0}  N={N} dim=2^{N}  g={g}')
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

if args.init == 'npy':
    psi0 = np.load(args.npy).astype(np.complex128).reshape(-1)
else:
    psi0 = np.zeros(1 << N, dtype=np.complex128)
    psi0[0] = 1.0   # |0...0> == |+x>^N rotated
psi0 /= np.sqrt(np.vdot(psi0, psi0).real)
out = args.out or default_out

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from functools import partial
print('jax backend:', jax.default_backend())
shp = tuple([2]*N)

def zaxis(i):
    s = [1]*N
    s[i] = 2
    return np.array([1.0, -1.0]).reshape(s)
diagZ = np.zeros(shp)
for i in range(N):
    diagZ = diagZ + np.broadcast_to(zaxis(i), shp)
Hdiag = jnp.asarray((-g*diagZ).reshape(-1))         # diagonal of -g sum_i Z_i
bonds_ax = [(int(i), int(j)) for (i, j) in bonds]

@jax.jit
def Hpsi(psi):
    pr  = psi.reshape(shp)
    out = Hdiag * psi
    acc = jnp.zeros_like(pr)
    for (i, j) in bonds_ax:
        acc = acc + jnp.flip(pr, axis=(i, j))       # -sum X_i X_j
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
