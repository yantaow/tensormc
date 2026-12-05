r'''
Exact diagonalization for pure Z_N gauge theory (open BC), matching the tensormc
VMC Hamiltonian in networks/gpeps/batch.py:

    H = H_E + H_B
    H_E = 2 g  * sum_{links l}  (1 - cos(2 pi n_l / N))          # electric, diagonal
    H_B = -h  * sum_{plaquettes p} ( B_p + B_p^dagger )          # magnetic

B_p is the Z_N plaquette (flux) operator: it shifts the 4 links around plaquette
(x,y) by  n0+=1, n1+=1, n2-=1, n3-=1 (mod N) with
    n0 = ns[x  ][y  ][0]  (bottom horizontal, right of (x,y))
    n1 = ns[x+1][y  ][1]  (right  vertical)
    n2 = ns[x  ][y+1][0]  (top    horizontal)
    n3 = ns[x  ][y  ][1]  (left   vertical)
exactly as gpeps.batch.mark_site('UUUU',+1)/foursite_action. B_p is a permutation
(coefficient 1) and preserves Gauss's law, so it maps physical states to physical
states.

Physical (gauge-invariant, Qs=0) states are labelled by the (Lx-1)*(Ly-1) "active"
horizontal links v[x][y]=ns[x][y][0] (x<Lx-1, y<Ly-1); all other links are fixed by
Gauss's law via solve_gauge_fields (a copy of gpeps.utils.solve_gauge_fields,
active='H'). Hilbert space dim = N**((Lx-1)*(Ly-1)).

Pure numpy/scipy. For 3x3 N=3 dim=3**4=81 (trivial).
'''
import sys, argparse, itertools
import numpy as np

# ----------------------------------------------------------------------------
def solve_gauge_fields(Lx, Ly, vs, N, Qs):
    r'''
    Exact copy of gpeps.utils.solve_gauge_fields (active='H'), pure gauge (p=0).
    vs : (Lx-1, Ly-1) active horizontal links; returns full ns[Lx,Ly,2].
    ns[x,y,0]=horizontal link (right of (x,y)); ns[x,y,1]=vertical link (up of (x,y)).
    Boundary slots ns[Lx-1,:,0] and ns[:,Ly-1,1] stay 0 (numpy wrap-around gives 0).
    '''
    ns = np.zeros((Lx, Ly, 2), dtype=int)
    for x in range(Lx-1):
        for y in range(Ly-1):
            ns[x, y, 0] = vs[x, y]
    # verticals: march upward, y=0..Ly-2, x=0..Lx-1
    for y in range(Ly-1):
        for x in range(Lx):
            nD = ns[x, y-1, 1]     # y=0 -> ns[x,-1,1]=ns[x,Ly-1,1]=0
            nL = ns[x-1, y, 0]     # x=0 -> ns[-1,y,0]=ns[Lx-1,y,0]=0
            nR = ns[x, y, 0]
            ns[x, y, 1] = (nL + nD - nR - Qs[x, y]) % N
    # last row y=Ly-1 horizontals
    y = Ly - 1
    for x in range(Lx-1):
        nD = ns[x, y-1, 1]
        nL = ns[x-1, y, 0]
        nU = ns[x, y, 1]          # top boundary vertical = 0
        ns[x, y, 0] = (nL + nD - nU - Qs[x, y]) % N
    return ns

# ----------------------------------------------------------------------------
def gauss_ok(ns, Lx, Ly, N, Qs):
    for x in range(Lx):
        for y in range(Ly):
            nR = ns[x, y, 0]
            nU = ns[x, y, 1]
            nL = ns[x-1, y, 0] if x > 0 else 0
            nD = ns[x, y-1, 1] if y > 0 else 0
            if (nL + nD - nR - nU - Qs[x, y]) % N != 0:
                return False
    return True

# ----------------------------------------------------------------------------
def build_H(Lx, Ly, N, g, h, Qs, sparse=False):
    nfree = (Lx-1)*(Ly-1)
    configs = list(itertools.product(range(N), repeat=nfree))
    dim = len(configs)
    index = {c: i for i, c in enumerate(configs)}
    print(f'Lx={Lx} Ly={Ly} N={N}  dim={dim}=N^{nfree}')

    rows, cols, vals = [], [], []
    def add(i, j, v):
        rows.append(i)
        cols.append(j)
        vals.append(v)
    for i, c in enumerate(configs):
        v  = np.array(c, dtype=int).reshape(Lx-1, Ly-1)
        ns = solve_gauge_fields(Lx, Ly, v, N, Qs)
        assert gauss_ok(ns, Lx, Ly, N, Qs), 'Gauss violated in basis build'
        # electric (diagonal): 2 g sum_l (1 - cos(2 pi n/N)) over ALL slots (bdry=0->0)
        add(i, i, 2.0 * g * np.sum(1.0 - np.cos(2*np.pi*ns/N)))
        # magnetic: -h (B_p + B_p^dag) over plaquettes
        for x in range(Lx-1):
            for y in range(Ly-1):
                for sgn in (+1, -1):            # B_p and B_p^dagger
                    ns2 = ns.copy()
                    ns2[x,   y,   0] = (ns2[x,   y,   0] + sgn) % N   # n0
                    ns2[x+1, y,   1] = (ns2[x+1, y,   1] + sgn) % N   # n1
                    ns2[x,   y+1, 0] = (ns2[x,   y+1, 0] - sgn) % N   # n2
                    ns2[x,   y,   1] = (ns2[x,   y,   1] - sgn) % N   # n3
                    vp  = ns2[:Lx-1, :Ly-1, 0]
                    if not sparse:  # self-check (skip for big dim: it doubles work)
                        assert np.array_equal(solve_gauge_fields(Lx, Ly, vp, N, Qs), ns2), \
                            'shifted config not reproduced by its active links'
                    add(index[tuple(vp.flatten())], i, -h)
    if sparse:
        from scipy.sparse import coo_matrix
        return coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
    H = np.zeros((dim, dim), dtype=float)
    for i, j, val in zip(rows, cols, vals):
        H[i, j] += val
    return H

# ----------------------------------------------------------------------------
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--N',  type=int,   default=3)
    ap.add_argument('--Lx', type=int,   default=3)
    ap.add_argument('--Ly', type=int,   default=3)
    ap.add_argument('--g',  type=float, default=0.35)
    ap.add_argument('--h',  type=float, default=1.0)
    ap.add_argument('--k',  type=int,   default=6, help='# low eigenvalues to print')
    ap.add_argument('--sparse', type=int, default=0, help='1: sparse eigsh (large dim)')
    a = ap.parse_args()

    Qs = np.zeros((a.Lx, a.Ly), dtype=int)     # pure gauge, even Z_N
    H  = build_H(a.Lx, a.Ly, a.N, a.g, a.h, Qs, sparse=bool(a.sparse))
    print(f'g={a.g} h={a.h}')
    if a.sparse:
        from scipy.sparse.linalg import eigsh
        w = eigsh(H, k=min(a.k, H.shape[0]-2), which='SA', return_eigenvectors=False)
        w = np.sort(w)
    else:
        assert np.allclose(H, H.T), 'H not symmetric'
        w = np.linalg.eigvalsh(H)
    print('E0        :', w[0])
    print(f'lowest {a.k} :', np.array2string(w[:a.k], precision=8))
