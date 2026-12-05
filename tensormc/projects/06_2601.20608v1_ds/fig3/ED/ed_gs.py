r'''
Exact-diagonalization ground-state benchmark for the 5x5 quantum spin glass

    H = - sum_<ij> J_ij Z_i Z_j  -  g sum_i X_i ,   J_ij = +/-1 quenched

The random couplings J_ver, J_hor are regenerated with the SAME
np.random.RandomState(Jseed) call sequence as run.py, so the disorder
realization is identical to the VMC run.

Conventions match run.py exactly:
  - flat site index i = x*Ly + y   (physical tensor axis (x,y))
  - Z_i eigenvalue z_i = 1-2*bit(axis i);  X_i flips axis i
  - J_ver[x,y] weights bond (x,y)-(x,y+1);  J_hor[x,y] weights bond (x,y)-(x+1,y)

Matrix-free (jax, GPU if visible); lowest algebraic eigenvalue via scipy Lanczos.
Scales to 5x5 = 2^25 (0.27 GB real state vector).

Output ed_gs_QSG_<Lx>x<Ly>_g<g>_Jseed<Jseed>.out:
    E0
    <X_00> <X_01> ...   (row-major x*Ly+y)
'''
import os, time, argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--Lx',    type=int,   default=5)
p.add_argument('--Ly',    type=int,   default=5)
p.add_argument('--g',     type=float, default=0.5)
p.add_argument('--Jseed', type=int,   default=0)
p.add_argument('--k',     type=int,   default=2)      # number of eigenpairs
p.add_argument('--out',   default='')
args = p.parse_args()

Lx, Ly, g, Jseed = args.Lx, args.Ly, args.g, args.Jseed
N   = Lx*Ly
site = lambda x, y: x*Ly + y
#---------------------------------------------------------------
# regenerate the exact same disorder realization as run.py
_Jrng = np.random.RandomState(Jseed)
J_ver = _Jrng.choice([-1., 1.], size=(Lx, Ly-1))   # bond (x,y)-(x,y+1)
J_hor = _Jrng.choice([-1., 1.], size=(Lx-1, Ly))   # bond (x,y)-(x+1,y)
print(f'Lx={Lx} Ly={Ly} N={N} dim=2^{N} g={g} Jseed={Jseed}')
print('J_ver:\n', J_ver)
print('J_hor:\n', J_hor)

# (i, j, J) bond list, i<j on flat axes
bonds = []
for x in range(Lx):
    for y in range(Ly-1):
        bonds.append((site(x, y), site(x, y+1), float(J_ver[x, y])))
for x in range(Lx-1):
    for y in range(Ly):
        bonds.append((site(x, y), site(x+1, y), float(J_hor[x, y])))
print(f'{len(bonds)} bonds')
#---------------------------------------------------------------
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
print('jax backend:', jax.default_backend())
shp = tuple([2]*N)

def zaxis(i):
    s = [1]*N
    s[i] = 2
    return np.array([1.0, -1.0]).reshape(s)

# diagonal of  -sum_<ij> J_ij Z_i Z_j
diagZZ = np.zeros(shp)
for (i, j, J) in bonds:
    diagZZ = diagZZ + J * np.broadcast_to(zaxis(i)*zaxis(j), shp)
Hdiag = jnp.asarray((-diagZZ).reshape(-1))
axes  = list(range(N))

@jax.jit
def Hpsi(psi):                       # psi flat (2^N,), real
    pr  = psi.reshape(shp)
    out = Hdiag * psi
    acc = jnp.zeros_like(pr)
    for i in axes:
        acc = acc + jnp.flip(pr, axis=i)     # X_i
    return out - g*acc.reshape(-1)
#---------------------------------------------------------------
from scipy.sparse.linalg import LinearOperator, eigsh
dim = 2**N
def matvec(v):
    return np.asarray(Hpsi(jnp.asarray(v.reshape(-1))))
H_op = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)

t0 = time.time()
vals, vecs = eigsh(H_op, k=args.k, which='SA')
order = np.argsort(vals)
vals  = vals[order]
vecs = vecs[:, order]
E0 = float(vals[0])
print(f'eigsh done ({time.time()-t0:.1f}s)')
print('lowest eigenvalues:', vals)
print(f'E0 = {E0:.10f}')
#---------------------------------------------------------------
# ground-state <X_i> = <psi| X_i |psi>  (X_i flips axis i)
psi = jnp.asarray(vecs[:, 0])
pr  = psi.reshape(shp)
mx  = np.array([float(jnp.vdot(psi, jnp.flip(pr, axis=i).reshape(-1)).real) for i in axes])
print('sum <X_i> =', mx.sum())
print('<X_i> (x*Ly+y):\n', mx.reshape(Lx, Ly))
#---------------------------------------------------------------
out = args.out or f'ed_gs_QSG_{Lx}x{Ly}_g{g}_Jseed{Jseed}.out'
with open(out, 'w') as f:
    f.write(f'{E0:.12f}\n')
    f.write('\t'.join(f'{v:.12f}' for v in mx) + '\n')
print('done ->', out)
