r'''
Exact ground state of the spin-1/2 antiferromagnetic Heisenberg chain

    H = J sum_i S_i . S_{i+1}
      = J sum_i [ Sz_i Sz_{i+1} + 1/2 (S+_i S-_{i+1} + S-_i S+_{i+1}) ]

OBC, L sites, in the Mz = 0 sector (M = L/2 up-spins). This is the *exact*
benchmark that matches the tVMC run in run.py (same boundary conditions,
same sector). Sparse Lanczos (scipy eigsh) on the C(L, L/2) sector.

For L = 20: sector dim = C(20,10) = 184756, solved in a few seconds.

Usage:
    python3 ed.py --L 20 --J 1
'''
import argparse
import numpy as np
from itertools import combinations
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
#------------------------------------------------------------------------------
def build_H(L, J, pbc=False):
    r'''
    Build H in the Mz=0 sector using bit representation (bit i = 1 -> up spin).
    '''
    M       = L // 2
    states  = [sum(1 << i for i in c) for c in combinations(range(L), M)]
    states.sort()
    index   = {s: n for n, s in enumerate(states)}
    dim     = len(states)

    bonds   = [(i, i + 1) for i in range(L - 1)]
    if pbc:
        bonds.append((L - 1, 0))

    rows, cols, vals = [], [], []
    for n, s in enumerate(states):
        diag = 0.0
        for i, j in bonds:
            bi  = (s >> i) & 1
            bj  = (s >> j) & 1
            #Sz Sz : +1/4 if aligned, -1/4 if anti-aligned
            diag += 0.25 if bi == bj else -0.25
            #1/2 (S+S- + S-S+): flips an anti-aligned pair, matrix element J/2
            if bi != bj:
                s2  = s ^ (1 << i) ^ (1 << j)
                m   = index[s2]
                rows.append(m)
                cols.append(n)
                vals.append(0.5 * J)
        rows.append(n)
        cols.append(n)
        vals.append(J * diag)

    H = csr_matrix((vals, (rows, cols)), shape=(dim, dim))
    return H, dim
#------------------------------------------------------------------------------
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--L', type=int, default=20)
    p.add_argument('--J', type=float, default=1.0)
    p.add_argument('--pbc', type=int, default=0)
    a = p.parse_args()

    H, dim = build_H(a.L, a.J, pbc=bool(a.pbc))
    print(f'L        : {a.L}')
    print(f'J        : {a.J}')
    print(f'BC       : {"PBC" if a.pbc else "OBC"}')
    print(f'Mz sector: 0  (M = {a.L//2} up-spins)')
    print(f'dim      : {dim}')

    E, _ = eigsh(H, k=2, which='SA')
    E    = np.sort(E)
    print(f'E0       : {E[0]:.10f}')
    print(f'E0/site  : {E[0]/a.L:.10f}')
    print(f'E1 - E0  : {E[1]-E[0]:.6e}')
