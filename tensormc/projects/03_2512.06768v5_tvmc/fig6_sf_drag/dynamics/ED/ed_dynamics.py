r'''
Exact diagonalization check for the 4x4 hardcore-boson dynamics done by tVMC in
dynamics_new/.  Hamiltonian (matches tensormc conventions):
    H(t) = -sum_<ij> (b_i^dag b_j + h.c.)  +  sum_i mu_i(t) n_i
hardcore bosons, open boundary, J=-1 (from models.bose()).
mu_i(t) = U0 * exp(-|r_i - R(t)|^2 / (2 sigma^2)),  R(t)=(get_x(t), (Ly-1)/2)
Real-time evolution, physical time T = k*|dt|.  Start from exact GS of H(0).
'''
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from itertools import combinations
import argparse, time

p = argparse.ArgumentParser()
p.add_argument('--Lx', type=int, default=4)
p.add_argument('--Ly', type=int, default=4)
p.add_argument('--M',  type=int, default=8)
p.add_argument('--U0', type=float, default=2.0)
p.add_argument('--vmax', type=float, default=0.5)
p.add_argument('--sigma', type=float, default=1.0)
p.add_argument('--tau', type=float, default=1.0)
p.add_argument('--x0', type=float, default=3.0)
p.add_argument('--J',  type=float, default=-1.0)
p.add_argument('--dt', type=float, default=0.02)   # physical step |dt|
p.add_argument('--stps', type=int, default=200)
p.add_argument('--sub', type=int, default=20)      # RK4 substeps per output step
p.add_argument('--out', default='ed.out')
args = p.parse_args()
Lx, Ly, M = args.Lx, args.Ly, args.M
N = Lx*Ly

def site(x, y):     return x*Ly + y     # flat index i = x*Ly + y (matches tVMC)

# ----- impurity field (identical formulas to sf_coupling.py) -----
def get_x(t):
    tau, vmax, x0 = args.tau, args.vmax, args.x0
    if t < tau:
        dx = vmax*(t/2 - tau/(2*np.pi)*np.sin(np.pi*t/tau))
    else:
        dx = vmax*(tau/2 + t - tau)
    return x0 + dx

def mu_field(t):
    y0 = 0.5*(Ly-1)
    xR = get_x(t)
    mu = np.zeros(N)
    for x in range(Lx):
        for y in range(Ly):
            r2 = (x-xR)**2 + (y-y0)**2
            mu[site(x,y)] = args.U0*np.exp(-0.5*r2/args.sigma**2)
    return mu

# ----- basis: all C(N, M) occupations -----
configs = list(combinations(range(N), M))
dim = len(configs)
index = {c: i for i, c in enumerate(configs)}
print(f'Lx={Lx} Ly={Ly} M={M} N={N}  Hilbert dim={dim}', flush=True)

occ = np.zeros((dim, N), dtype=np.int8)   # occupation number per site per state
for i, c in enumerate(configs):
    occ[i, list(c)] = 1

# ----- nearest-neighbor bonds (open BC) -----
bonds = []
for x in range(Lx):
    for y in range(Ly):
        if x+1 < Lx: bonds.append((site(x,y), site(x+1,y)))
        if y+1 < Ly: bonds.append((site(x,y), site(x,y+1)))
print('n_bonds  :', len(bonds), '(expect', Lx*(Ly-1)+Ly*(Lx-1), ')', flush=True)

# ----- static hopping matrix H_hop = J * sum_bond (b_i^dag b_j + h.c.) -----
# hardcore: b_i^dag b_j |...n_i=0,n_j=1...> = |...n_i=1,n_j=0...>
rows, cols = [], []
for a, c in enumerate(configs):
    s = set(c)
    for (i, j) in bonds:
        if (i in s) and (j not in s):      # move particle j<-i : b_j^dag b_i
            nc = tuple(sorted((s - {i}) | {j}))
            rows.append(index[nc])
            cols.append(a)
        if (j in s) and (i not in s):      # b_i^dag b_j
            nc = tuple(sorted((s - {j}) | {i}))
            rows.append(index[nc])
            cols.append(a)
vals = np.full(len(rows), args.J, dtype=np.complex128)
H_hop = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim))
# hermiticity check
assert (abs(H_hop - H_hop.getH()).max()) < 1e-12, 'H_hop not Hermitian'
print('H_hop nnz:', H_hop.nnz, flush=True)

def H_mu_diag(t):
    r'''diagonal onsite term sum_i mu_i(t) n_i as a (dim,) vector'''
    return occ @ mu_field(t)          # (dim,)

def apply_H(psi, t):
    r'''H(t) psi = H_hop psi + diag(mu.n) psi'''
    return H_hop @ psi + H_mu_diag(t)*psi

def energy(psi, t):
    return np.vdot(psi, apply_H(psi, t)).real

# ----- ground state of H(0) via Lanczos -----
t1 = time.time()
mu0 = H_mu_diag(0.0)
H0  = H_hop + sp.diags(mu0)
E0, V0 = spla.eigsh(H0, k=1, which='SA')
psi = V0[:, 0].astype(np.complex128)
psi /= np.linalg.norm(psi)
print(f'GS energy: {E0[0]:.10f}   (diag time {time.time()-t1:.1f}s)', flush=True)

# ----- real-time RK4:  i dpsi/dt = H(t) psi  ->  dpsi/dt = -i H(t) psi -----
dt   = args.dt
sub  = args.sub
h    = dt/sub                     # fine substep
fs   = open(args.out, 'w')
fs.write('# k\tT\tE\t' + '\t'.join([f'n{i}' for i in range(N)]) + '\n')

def rk4_step(psi, t, h):
    k1 = -1j*apply_H(psi,          t)
    k2 = -1j*apply_H(psi + 0.5*h*k1, t+0.5*h)
    k3 = -1j*apply_H(psi + 0.5*h*k2, t+0.5*h)
    k4 = -1j*apply_H(psi +     h*k3, t+h)
    return psi + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)

t = 0.0
for k in range(args.stps):
    T = k*dt
    E = energy(psi, T)
    dens = (np.abs(psi)**2) @ occ          # (N,) site densities
    fs.write(f'{k}\t{T:.6f}\t{E:.10f}\t' + '\t'.join(f'{d:.8f}' for d in dens) + '\n')
    fs.flush()
    if k % 20 == 0:
        print(f'k={k:4d} T={T:6.3f}  E={E:.8f}  norm={np.linalg.norm(psi):.6f}  Ntot={dens.sum():.4f}', flush=True)
    # advance one output step with `sub` fine RK4 substeps
    for _ in range(sub):
        psi = rk4_step(psi, t, h)
        t  += h
fs.close()
print('done. output ->', args.out, flush=True)
