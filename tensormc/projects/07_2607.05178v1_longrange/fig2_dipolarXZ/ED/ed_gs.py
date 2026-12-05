import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Exact GS energy reference for the AFM dipolar-XZ protocol.
#
# The AFM protocol follows the HIGHEST-energy branch of H(t); as the field
# decays H -> H_XZ, so the plateau target is the top of the H_XZ spectrum,
# i.e. the ground-state energy of -H_XZ (the "x -1" reference).
#
#   H_XZ = -1/2 sum_{i<j} 1/r^3 (X_i X_j + Z_i Z_j)
#
# Same construction as run_ED.py.

import argparse
p = argparse.ArgumentParser()
p.add_argument('--Lx', type=int, default=4)
p.add_argument('--Ly', type=int, default=4)
args = p.parse_args()
Lx, Ly = args.Lx, args.Ly

N   = Lx * Ly
dim = 2**N
coords = [(x, y) for x in range(Lx) for y in range(Ly)]

pairs = []
for i in range(N):
    xi, yi = coords[i]
    for j in range(i + 1, N):
        xj, yj = coords[j]
        r = np.sqrt((xi - xj)**2 + (yi - yj)**2)
        pairs.append((i, j, 1 / r**3))

# Pauli X, Z in the Z basis
X_ops, Z_ops = [], []
for i in range(N):
    rX, cX, vX, rZ, cZ, vZ = [], [], [], [], [], []
    for s in range(dim):
        bit = (s >> i) & 1
        rZ.append(s)
        cZ.append(s)
        vZ.append(+1 if bit == 0 else -1)
        rX.append(s ^ (1 << i))
        cX.append(s)
        vX.append(1.0)
    X_ops.append(sp.csr_matrix((vX, (rX, cX)), shape=(dim, dim), dtype=complex))
    Z_ops.append(sp.csr_matrix((vZ, (rZ, cZ)), shape=(dim, dim), dtype=complex))

HXZ = sp.csr_matrix((dim, dim), dtype=complex)
for i, j, J in pairs:
    HXZ += -0.5 * J * (X_ops[i] @ X_ops[j] + Z_ops[i] @ Z_ops[j])

E_min = spla.eigsh(HXZ, k=1, which='SA', return_eigenvectors=False)[0].real
E_max = spla.eigsh(HXZ, k=1, which='LA', return_eigenvectors=False)[0].real
print(f'N={N}  E_min(H_XZ)={E_min:.6f}  E_max(H_XZ)={E_max:.6f}')
print(f'AFM plateau reference (top of spectrum) = {E_max:.6f}')
with open(f'ed_gs_{Lx}x{Ly}_AFM.out', 'w') as f:
    f.write(f'{E_max:.10f}\n')
