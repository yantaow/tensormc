r'''
Matrix-free (JAX/GPU) exact-diagonalization check for the hardcore-boson superfluid drag,
scalable to the 5x5 (dim = C(25,12) = 5,200,300) system where a dense/CSR build is infeasible.

Hamiltonian (matches tensormc `bose` conventions):
    H(t) = J * sum_<ij> (b_i^dag b_j + h.c.)  +  sum_i mu_i(t) n_i ,   J = -1, open BC
    mu_i(t) = U0 * exp(-|r_i - R(t)|^2 / (2 sigma^2)),  R(t) = (get_x(t), (Ly-1)/2)
hardcore bosons (n_i in {0,1}), fixed particle number M, site index i = x*Ly + y.

Representation: each Fock state is a bitmask (bit i = n_i). The M-particle sector is the
sorted array `cfg` of all C(N,M) masks; a hop is an O(1) bit edit + searchsorted lookup.
The Hamiltonian is applied as a scatter-add on the GPU (never materialized).

GS via scipy.eigsh over a LinearOperator wrapping the GPU matvec; real-time RK4 in JAX.
Output `ed.out` mirrors tVMC ps.out columns: [k, T, E, n0..n_{N-1}].
'''
import argparse, time
import numpy as np
from itertools import combinations
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import scipy.sparse.linalg as spla

p = argparse.ArgumentParser()
p.add_argument('--Lx', type=int, default=5)
p.add_argument('--Ly', type=int, default=5)
p.add_argument('--M',  type=int, default=-1)      # -1 -> (Lx*Ly)//2
p.add_argument('--U0', type=float, default=2.0)
p.add_argument('--vmax', type=float, default=0.5)
p.add_argument('--sigma', type=float, default=1.0)
p.add_argument('--tau', type=float, default=1.0)
p.add_argument('--x0', type=float, default=1.0)   # impurity start column (sf_coupling: x0=1)
p.add_argument('--J',  type=float, default=-1.0)
p.add_argument('--dt', type=float, default=0.02)  # physical output step |dt|
p.add_argument('--stps', type=int, default=201)   # T = 0 .. (stps-1)*dt  (201 -> T=4.0)
p.add_argument('--sub', type=int, default=10)     # RK4 substeps per output step
p.add_argument('--out', default='ed.out')
args = p.parse_args()
Lx, Ly = args.Lx, args.Ly
N = Lx * Ly
M = args.M if args.M >= 0 else (N // 2)
J = args.J

def site(x, y): return x * Ly + y

# ---- impurity field (identical formulas to sf_coupling.py) ----
def get_x(t):
    tau, vmax, x0 = args.tau, args.vmax, args.x0
    if t < tau:
        dx = vmax * (t/2 - tau/(2*np.pi) * np.sin(np.pi * t/tau))
    else:
        dx = vmax * (tau/2 + t - tau)
    return x0 + dx

def mu_field(t):
    y0 = 0.5 * (Ly - 1)
    xR = get_x(t)
    mu = np.zeros(N)
    for x in range(Lx):
        for y in range(Ly):
            r2 = (x - xR)**2 + (y - y0)**2
            mu[site(x, y)] = args.U0 * np.exp(-0.5 * r2 / args.sigma**2)
    return mu

# ---- basis: sorted bitmasks of all C(N,M) occupations ----
t0 = time.time()
comb = np.array(list(combinations(range(N), M)), dtype=np.int64)   # (dim, M) occupied sites
cfg  = (np.int64(1) << comb).sum(1)                                # bitmask per state
del comb
cfg.sort()
dim = cfg.size
print(f'Lx={Lx} Ly={Ly} N={N} M={M}  Hilbert dim={dim}  (enum {time.time()-t0:.1f}s)', flush=True)

# occupation bits occ[state, i] = n_i  (dim, N) int8  -> density obs + diagonal mu.n
occ = ((cfg[:, None] >> np.arange(N)[None, :]) & 1).astype(np.int8)

# ---- bonds (open BC) ----
bonds = []
for x in range(Lx):
    for y in range(Ly):
        if x + 1 < Lx: bonds.append((site(x, y), site(x + 1, y)))
        if y + 1 < Ly: bonds.append((site(x, y), site(x, y + 1)))
print('n_bonds  :', len(bonds), '(expect', Lx*(Ly-1) + Ly*(Lx-1), ')', flush=True)

# ---- precompute hop transitions (src -> dst) for J * sum_bond (b^dag b + h.c.) ----
src_list, dst_list = [], []
for (a, b) in bonds:
    ba = (cfg >> a) & 1
    bb = (cfg >> b) & 1
    for (occ_bit, hop) in [(a, (a, b)), (b, (b, a))]:   # move particle occ_bit: hop[0]->hop[1]
        i, j = hop
        m   = (((cfg >> i) & 1) == 1) & (((cfg >> j) & 1) == 0)
        src = np.nonzero(m)[0]
        new = cfg[src] - (np.int64(1) << i) + (np.int64(1) << j)
        dst = np.searchsorted(cfg, new)
        src_list.append(src)
        dst_list.append(dst)
SRC = jnp.asarray(np.concatenate(src_list).astype(np.int32))
DST = jnp.asarray(np.concatenate(dst_list).astype(np.int32))
# sanity: every hop lands on a valid M-particle state (bit-count preserved)
_dstmask = cfg[np.asarray(DST)]
assert np.all(np.array([bin(int(m)).count('1') for m in _dstmask[:1000]]) == M), 'hop broke particle number'
print('n_transitions:', SRC.size, f'  (build {time.time()-t0:.1f}s)', flush=True)

occ_j = jnp.asarray(occ.astype(np.float64))    # (dim, N) for diag & density

@jax.jit
def apply_H(psi, mu):
    r'''H(t) psi with mu = mu_field(t) (shape (N,)).'''
    diag = occ_j @ mu                          # (dim,) onsite energy per state
    out  = diag * psi
    out  = out.at[DST].add(J * psi[SRC])       # hopping (both directions -> Hermitian)
    return out

# ---- ground state of H(0) via Lanczos over the GPU matvec ----
mu0 = jnp.asarray(mu_field(0.0))
def mv0(x):
    return np.asarray(apply_H(jnp.asarray(x), mu0)).real
H0 = spla.LinearOperator((dim, dim), matvec=mv0, dtype=np.float64)
t1 = time.time()
E0, V0 = spla.eigsh(H0, k=1, which='SA')
psi = jnp.asarray(V0[:, 0].astype(np.complex128))
psi = psi / jnp.linalg.norm(psi)
print(f'GS energy (ED) : {E0[0]:.10f}   (eigsh {time.time()-t1:.1f}s)', flush=True)

# ---- real-time RK4:  dpsi/dt = -i H(t) psi ----
dt, sub = args.dt, args.sub
h = dt / sub

@jax.jit
def rk4(psi, mu_a, mu_b, mu_c):
    # mu_a=mu(t), mu_b=mu(t+h/2), mu_c=mu(t+h)
    k1 = -1j * apply_H(psi,            mu_a)
    k2 = -1j * apply_H(psi + 0.5*h*k1, mu_b)
    k3 = -1j * apply_H(psi + 0.5*h*k2, mu_b)
    k4 = -1j * apply_H(psi +     h*k3, mu_c)
    return psi + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)

fs = open(args.out, 'w')
fs.write('# k\tT\tE\t' + '\t'.join(f'n{i}' for i in range(N)) + '\n')
t = 0.0
for k in range(args.stps):
    T  = k * dt
    mu = jnp.asarray(mu_field(T))
    E  = jnp.vdot(psi, apply_H(psi, mu)).real
    dens = jnp.real(jnp.abs(psi)**2 @ occ_j)                 # (N,)
    fs.write(f'{k}\t{T:.6f}\t{float(E):.10f}\t' +
             '\t'.join(f'{float(d):.8f}' for d in dens) + '\n')
    fs.flush()
    if k % 20 == 0:
        print(f'k={k:4d} T={T:6.3f}  E={float(E):.8f}  norm={float(jnp.linalg.norm(psi)):.6f}  '
              f'Ntot={float(dens.sum()):.4f}', flush=True)
    for _ in range(sub):
        mu_a = jnp.asarray(mu_field(t))
        mu_b = jnp.asarray(mu_field(t + 0.5*h))
        mu_c = jnp.asarray(mu_field(t + h))
        psi = rk4(psi, mu_a, mu_b, mu_c)
        t += h
fs.close()
print('done ->', args.out, flush=True)
