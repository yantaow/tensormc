r'''
ED benchmark for the 6x6 pure Z2 gauge-theory tVMC dynamics
(tensormc projects/03_2512.06768_tvmc/fig3_Z2Lgt/dynamics_new).

Model (reduced "active vertical gauge field" basis, dim = 2**((Lx-1)*(Ly-1))),
matching ED/ED/examples/Z2_pure/run.py and the tVMC gpeps couplings:

    H = HE + HB
    HE = 4 g * sum_l n_l        (electric, diagonal; n_l = 0/1 on every link,
                                 horizontals + last-col verticals fixed by Gauss
                                 law as cumulative XOR of the active fields)
    HB = -2 h * sum_p B_p       (magnetic; B_p = product of X on the plaquette's
                                 active gauge fields: X_i (and X_i' if x<Lx-2),
                                 i = x*(Ly-1)+y, i' = (x+1)*(Ly-1)+y)

The tVMC observable Bps[x][y] is <B_p> per plaquette (== <UUUU>), written to
ps.out columns [3:].  X_avg order is C-flatten over (x in 0..Lx-2, y in 0..Ly-2),
i.e. plaquette index p = x*(Ly-1)+y -- identical to the mask ordering below.

Quench: |psi0> = Z_link(right of (0,0)) |GS>.  n_{right link of (0,0)} = active
field vs[0,0] = qubit 0, so the kick is Z_0 = diag((-1)^{bit0}) in this basis.
Z_l is diagonal (commutes with the star gauge generators) -> gauge invariant, so
<B_p(t)> here is directly comparable to tVMC ps.out.

Matrix-free build of a CSR H (the plaquette flips are permutation blocks); GS via
eigsh, exact real-time evolution via chunked expm_multiply (norm-preserving).
'''
import os, sys, time
import argparse
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator

p = argparse.ArgumentParser()
p.add_argument('--Lx', type=int, default=6)
p.add_argument('--Ly', type=int, default=6)
p.add_argument('--h',  type=float, default=1.0)
p.add_argument('--g',  type=float, default=0.1)
p.add_argument('--dt', type=float, default=0.02)   # recorded time step (matches |tVMC dt|)
p.add_argument('--T',  type=float, default=3.0)    # final time
p.add_argument('--sub',type=int,   default=4)      # RK4 substeps per recorded dt
p.add_argument('--out',default='ed_ps.out')
args = p.parse_args()

Lx, Ly, h, g = args.Lx, args.Ly, args.h, args.g
length = (Lx-1)*(Ly-1)
dim    = 1 << length
print(f'Lx,Ly   : {Lx},{Ly}')
print(f'h,g     : {h},{g}')
print(f'length  : {length}   dim = 2^{length} = {dim}')

base = np.arange(dim, dtype=np.int64)

def qmask(i):                       # qubit i -> integer bit mask (MSB-first, matching to_base_N)
    return np.int64(1) << np.int64(length - 1 - i)

bits = [((base >> np.int64(length-1-i)) & 1).astype(np.int8) for i in range(length)]

# ---------------------------------------------------------------- electric diagonal
t0 = time.time()
n_sum = np.zeros(dim, dtype=np.int32)
for y in range(Ly):                 # horizontal links: cumulative XOR along the row
    s = np.zeros(dim, dtype=np.int8)
    for x in range(Lx-1):
        if y < Ly-1:
            s ^= bits[x*(Ly-1) + y]
        if y > 0:
            s ^= bits[x*(Ly-1) + (y-1)]
        n_sum += s
for y in range(Ly-1):               # last-column vertical links
    s = np.zeros(dim, dtype=np.int8)
    for x in range(Lx-1):
        s ^= bits[x*(Ly-1) + y]
    n_sum += s
for i in range(length):             # active vertical links
    n_sum += bits[i]
HE = (4.0 * g) * n_sum.astype(np.float64)   # diagonal
print('HE build:', time.time()-t0, 's')

# ---------------------------------------------------------------- plaquette masks
masks = []
for x in range(Lx-1):
    for y in range(Ly-1):
        m = int(qmask(x*(Ly-1)+y))
        if x < Lx-2:
            m ^= int(qmask((x+1)*(Ly-1)+y))
        masks.append(np.int64(m))          # plaquette (x,y) at index x*(Ly-1)+y
Np = len(masks)
mB2h = -2.0 * h

# ---------------------------------------------------------------- build CSR H once
# H = diag(HE) + mB2h * sum_p P(mask_p),  P(mask) a permutation: row = col ^ mask.
# C-level sparse matvec is ~10x faster than a Python-callback LinearOperator.
import scipy.sparse as sps
t0 = time.time()
rows = [base] + [base ^ m for m in masks]
cols = [base] + [base for _ in masks]
data = [HE]   + [np.full(dim, mB2h) for _ in masks]
H = sps.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(dim, dim))
del rows, cols, data
print('H build :', time.time()-t0, 's   nnz =', H.nnz)

def measure_Bp(psi):
    return np.array([np.vdot(psi, psi[base ^ m]).real for m in masks])

# ---------------------------------------------------------------- ground state
t0 = time.time()
w, v = eigsh(H, k=1, which='SA')
E0 = float(w[0])
gs = v[:, 0].astype(np.complex128)
print('GS eig  :', time.time()-t0, 's')
print('E0       :', repr(E0))
print('GS <B_p> :\n', measure_Bp(gs).reshape(Lx-1, Ly-1))
print('GS <H>   :', np.vdot(gs, H @ gs).real)

# ---------------------------------------------------------------- kick: Z on qubit 0
sign0 = (1 - 2*bits[0]).astype(np.float64)   # (-1)^{bit0}
psi = gs * sign0
print('kicked <H>  :', np.vdot(psi, H @ psi).real)
print('kicked <B_p>:\n', measure_Bp(psi).reshape(Lx-1, Ly-1))

# ---------------------------------------------------------------- exact real-time
# expm_multiply is machine-precision and norm-preserving for anti-Hermitian A=-iH,
# unlike RK4 which (at dt*||H|| ~ O(1)) damps the high-energy modes the kick excites.
# Chunk the trajectory so only `chunk` output vectors are held at once.
from scipy.sparse.linalg import expm_multiply
A = (-1j) * H

dt_rec = args.dt
nrec   = int(round(args.T / dt_rec)) + 1
chunk  = max(1, args.sub)      # # of time points computed per expm_multiply call

def write_row(fs, k, psi):
    T   = k * dt_rec
    nrm = np.vdot(psi, psi).real
    phi = psi / np.sqrt(nrm)
    E   = np.vdot(phi, H @ phi).real
    Bp  = measure_Bp(phi)
    fs.write('\t'.join(str(x) for x in ([k, T, E] + Bp.tolist())) + '\n')
    fs.flush()
    return E, nrm

fs = open(args.out, 'w')
t0 = time.time()
E, nrm = write_row(fs, 0, psi)
print(f'k   0 T 0.000  E={E:.8f}  |psi|^2={nrm:.8f}  ({time.time()-t0:.1f}s)', flush=True)
k = 0
while k < nrec - 1:
    n  = min(chunk, nrec - 1 - k)
    Xs = expm_multiply(A, psi, start=dt_rec, stop=n*dt_rec, num=n, endpoint=True)
    Xs = Xs.reshape(n, dim)
    for j in range(n):
        E, nrm = write_row(fs, k+1+j, Xs[j])
        if (k+1+j) % 10 == 0:
            print(f'k{k+1+j:4d} T{(k+1+j)*dt_rec:6.3f}  E={E:.8f}  |psi|^2={nrm:.8f}  ({time.time()-t0:.1f}s)', flush=True)
    psi = Xs[-1].copy()
    k  += n
fs.close()
print('done. wrote', args.out, 'in', time.time()-t0, 's')
