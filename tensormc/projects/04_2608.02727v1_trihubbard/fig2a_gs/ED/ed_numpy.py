r'''
Pure numpy/scipy ED for the TriChern model (pi/2-flux triangular Hubbard) on Lx x Ly, OBC.
No quspin. Matches EXACTLY the physical Hamiltonian the tensormc fpeps VMC evaluates:

    H = sum_bonds [ t_AB (c_A^dag c_B)_{s=up,dn} + h.c. ]  +  U sum_i (n_i,up - 1/2)(n_i,dn - 1/2)

  site index i = x*Ly + y ; OPEN boundaries ; J = -1 ; unit cell (1,2) -> amp depends on y%2:
    H  bond A=(x,y)->B=(x+1,y)   : t = -1j (y even), +1j (y odd)     [ J*1j , -J*1j ]
    V  bond A=(x,y)->B=(x,y+1)   : t = -1  (y even), +1  (y odd)     [ J , -J ]
    D+ bond A=(x,y)->B=(x+1,y+1) : t = -1                            [ J ]
  hopping spin-independent; mu = 0.

Tensor-product trick (up (x) down). Hopping acts within each spin sector; U is diagonal in the
product basis. A state is a matrix Psi[iu, id], shape (Ns1, Ns1) with Ns1 = C(N, Mu) = C(N, Md):
    H Psi = h @ Psi  +  (h @ Psi.T).T  +  D * Psi
    h[a,b]      = <a| single-species hopping |b>          (JW signs, sparse Ns1 x Ns1)
    D[iu,id]    = U * sum_i (nu_i[iu]-1/2)(nd_i[id]-1/2)   (real, Ns1 x Ns1)
Because up/down each conserve number (U(1) x U(1)) and hop only within their sector, and moving a
down operator past ALL up electrons gives (-1)^(2 Mu)=+1, the up/down JW strings decouple -> the
two h's are the same single-species matrix. Ground-state energy is JW-convention independent.

Ground state via a pure-numpy Lanczos (3-term recurrence + local reorthogonalization).

Usage:
    python3 ed_numpy.py --Lx 4 --Ly 4 --Mu 8 --Md 8 --U 13
'''
import argparse
import numpy as np
from itertools import combinations
import scipy.sparse as sp        # sparse storage/matvec of the small single-species hopping matrix


def build_bonds(Lx, Ly, J=-1.0):
    def idx(x, y):
        return x * Ly + y
    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            if x + 1 < Lx:
                bonds.append((idx(x, y), idx(x + 1, y), (J * 1j) if y % 2 == 0 else (-J * 1j)))  # H
            if y + 1 < Ly:
                bonds.append((idx(x, y), idx(x, y + 1), J if y % 2 == 0 else -J))                # V
            if x + 1 < Lx and y + 1 < Ly:
                bonds.append((idx(x, y), idx(x + 1, y + 1), J))                                  # D+
    return bonds


def single_particle_matrix(N, bonds):
    h = np.zeros((N, N), dtype=complex)
    for A, B, t in bonds:
        h[A, B] += t
        h[B, A] += np.conj(t)
    return h


def free_fermion_energy(N, bonds, Mu, Md):
    eps = np.linalg.eigvalsh(single_particle_matrix(N, bonds))
    return float(np.sort(eps)[:Mu].sum() + np.sort(eps)[:Md].sum()), eps


def _jw(mask, cre, ann):
    r'''sign of c^dag_cre c_ann |mask> ; requires ann occupied, cre empty (cre != ann).'''
    s = bin(mask & ((1 << ann) - 1)).count('1')          # occupied below the annihilation site
    m1 = mask & ~(1 << ann)
    s += bin(m1 & ((1 << cre) - 1)).count('1')            # occupied below the creation site (after removal)
    return 1.0 if (s % 2 == 0) else -1.0


def build_hopping(N, Npart, bonds):
    r'''single-species many-body hopping matrix h (Ns1 x Ns1, sparse complex) and occupation matrix.'''
    configs = [sum(1 << i for i in occ) for occ in combinations(range(N), Npart)]
    index = {m: a for a, m in enumerate(configs)}
    Ns1 = len(configs)
    rows, cols, vals = [], [], []
    for a, mask in enumerate(configs):
        for (i, j, t) in bonds:
            # c^dag_i c_j : j occupied, i empty
            if (mask >> j) & 1 and not (mask >> i) & 1:
                new = (mask & ~(1 << j)) | (1 << i)
                rows.append(index[new])
                cols.append(a)
                vals.append(t * _jw(mask, i, j))
            # c^dag_j c_i (h.c.) : i occupied, j empty
            if (mask >> i) & 1 and not (mask >> j) & 1:
                new = (mask & ~(1 << i)) | (1 << j)
                rows.append(index[new])
                cols.append(a)
                vals.append(np.conj(t) * _jw(mask, j, i))
    h = sp.csr_matrix((vals, (rows, cols)), shape=(Ns1, Ns1), dtype=np.complex128)
    occ = np.array([[(m >> i) & 1 for i in range(N)] for m in configs], dtype=np.float64)  # (Ns1, N)
    return h, occ


def lanczos_ground(matvec, dim, maxiter=400, tol=1e-10, seed=0):
    r'''ground-state energy via 3-term Lanczos with local reorthogonalization.'''
    rng = np.random.default_rng(seed)
    v = (rng.standard_normal(dim) + 1j * rng.standard_normal(dim)).astype(np.complex128)
    v /= np.linalg.norm(v)
    v_prev = np.zeros_like(v)
    beta = 0.0
    alphas, betas = [], []
    E_prev = np.inf
    for it in range(maxiter):
        w = matvec(v)
        w -= beta * v_prev
        alpha = np.vdot(v, w).real
        w -= alpha * v
        w -= np.vdot(v, w) * v                    # one local reorthogonalization pass
        alphas.append(alpha)
        beta = float(np.linalg.norm(w))
        betas.append(beta)
        if it > 0 and (it % 4 == 0 or it == maxiter - 1):
            m = len(alphas)
            T = (np.diag(np.array(alphas))
                 + np.diag(np.array(betas[:m - 1]), 1)
                 + np.diag(np.array(betas[:m - 1]), -1))
            E0 = float(np.linalg.eigvalsh(T).min())
            print(f'  lanczos it={it:4d}  E0={E0:.10f}  d={abs(E0-E_prev):.2e}', flush=True)
            if abs(E0 - E_prev) < tol:
                return E0, it
            E_prev = E0
        if beta < 1e-12:
            break
        v_prev = v
        v = w / beta
    m = len(alphas)
    T = (np.diag(np.array(alphas))
         + np.diag(np.array(betas[:m - 1]), 1)
         + np.diag(np.array(betas[:m - 1]), -1))
    return float(np.linalg.eigvalsh(T).min()), len(alphas)


def ed_energy(Lx, Ly, Mu, Md, U, maxiter=400, tol=1e-10, seed=0):
    N = Lx * Ly
    bonds = build_bonds(Lx, Ly)
    assert Mu == Md, 'tensor-product build assumes Mu == Md (same single-species basis)'
    h, occ = build_hopping(N, Mu, bonds)
    Ns1 = h.shape[0]
    assert np.allclose((h - h.getH()).toarray(), 0), 'hopping matrix not Hermitian'
    C = occ - 0.5                                   # (Ns1, N)
    D = (U * (C @ C.T)).astype(np.float64)          # (Ns1, Ns1) real; U (nu-1/2).(nd-1/2)
    print(f'Ns1 (single-species) : {Ns1}   full dim : {Ns1*Ns1}', flush=True)

    def matvec(x):
        Psi = x.reshape(Ns1, Ns1)
        out = h @ Psi
        out += (h @ Psi.T).T
        out += D * Psi
        return out.ravel()

    E0, its = lanczos_ground(matvec, Ns1 * Ns1, maxiter=maxiter, tol=tol, seed=seed)
    return E0, Ns1 * Ns1, its


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--Lx', type=int, default=4)
    p.add_argument('--Ly', type=int, default=4)
    p.add_argument('--Mu', type=int, default=8)
    p.add_argument('--Md', type=int, default=8)
    p.add_argument('--U', type=float, default=13.0)
    p.add_argument('--maxiter', type=int, default=400)
    p.add_argument('--tol', type=float, default=1e-10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--free_only', type=int, default=0)
    a = p.parse_args()

    N = a.Lx * a.Ly
    Ef, eps = free_fermion_energy(N, build_bonds(a.Lx, a.Ly), a.Mu, a.Md)
    print('=' * 60)
    print(f'lattice        : {a.Lx} x {a.Ly}  (OBC), N = {N} sites')
    print(f'filling        : Mu={a.Mu}, Md={a.Md}')
    print(f'U              : {a.U}   (convention II)')
    print('single-particle levels:', np.round(eps, 6))
    print(f'FREE (U=0) E   : {Ef:.10f}', flush=True)
    if a.free_only:
        raise SystemExit

    import time
    t0 = time.time()
    E0, dim, its = ed_energy(a.Lx, a.Ly, a.Mu, a.Md, a.U,
                             maxiter=a.maxiter, tol=a.tol, seed=a.seed)
    print('-' * 60)
    print(f'ED  E (U={a.U}) : {E0:.10f}   [dim {dim}, {its} Lanczos its, {time.time()-t0:.1f}s]')
