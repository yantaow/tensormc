r'''
ED benchmark for the TriChern model (pi/2-flux triangular Hubbard) on Lx x Ly, OBC.

Matches EXACTLY the physical Hamiltonian the tensormc fpeps VMC evaluates
(networks/fpeps/batch.py: coupling_hopping_hd / get_t / coupling_hubbardU convention 'II'):

    H = sum_bonds [ t_AB (c†_{A,s} c_{B,s})_{s=up,down} + h.c. ]
        + U sum_i (n_{i,up} - 1/2)(n_{i,down} - 1/2)

  site index i = x*Ly + y ; OPEN boundaries ; J = -1 ; unit cell (1,2) -> amp depends on y%2:
    H  bond A=(x,y)->B=(x+1,y)   : t = -1j (y even), +1j (y odd)     [ J*1j , -J*1j ]
    V  bond A=(x,y)->B=(x,y+1)   : t = -1  (y even), +1  (y odd)     [ J , -J ]
    D+ bond A=(x,y)->B=(x+1,y+1) : t = -1                            [ J ]
  hopping is spin-independent; mu = 0 (no pin in the GS benchmark).

The ground-state ENERGY is invariant to the JW ordering, so only the physical H is needed
(no need to reproduce the VMC's JW string bookkeeping).

Usage:
    python3 ed_benchmark.py --Lx 4 --Ly 4 --Nup 8 --Ndown 8 --U 13
'''
import argparse
import numpy as np


def build_bonds(Lx, Ly, J=-1.0):
    r'''Return list of (A, B, t): coefficient t of c_A^dag c_B (h.c. added separately).'''
    def idx(x, y):
        return x * Ly + y

    def amp_h(y):
        return (J * 1j) if (y % 2 == 0) else (-J * 1j)   # -1j / +1j

    def amp_v(y):
        return J if (y % 2 == 0) else -J                 # -1 / +1

    def amp_d(y):
        return J                                         # -1

    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            if x + 1 < Lx:
                bonds.append((idx(x, y), idx(x + 1, y), amp_h(y)))          # H
            if y + 1 < Ly:
                bonds.append((idx(x, y), idx(x, y + 1), amp_v(y)))          # V
            if x + 1 < Lx and y + 1 < Ly:
                bonds.append((idx(x, y), idx(x + 1, y + 1), amp_d(y)))      # D+
    return bonds


def single_particle_matrix(Lx, Ly):
    r'''(N,N) hopping matrix h[A,B] = coeff of c_A^dag c_B, Hermitian.'''
    N = Lx * Ly
    h = np.zeros((N, N), dtype=complex)
    for A, B, t in build_bonds(Lx, Ly):
        h[A, B] += t
        h[B, A] += np.conj(t)
    return h


def free_fermion_energy(Lx, Ly, Nup, Ndown):
    r'''U=0 ground-state energy: sum of lowest Nup + lowest Ndown single-particle levels.'''
    h = single_particle_matrix(Lx, Ly)
    assert np.allclose(h, h.conj().T), 'single-particle matrix not Hermitian'
    eps = np.linalg.eigvalsh(h)
    return float(np.sort(eps)[:Nup].sum() + np.sort(eps)[:Ndown].sum()), eps


def ed_energy(Lx, Ly, Nup, Ndown, U, k=1, sparse_thresh=3_000_000, ncv=None, maxiter=None,
              tol=0, edtype=np.complex128):
    from quspin.basis import spinful_fermion_basis_general
    from quspin.operators import hamiltonian

    N = Lx * Ly
    bonds = build_bonds(Lx, Ly)

    basis = spinful_fermion_basis_general(N, Nf=(Nup, Ndown))
    print('Ns (basis dim) :', basis.Ns)

    hop_up    = [[t, A, B] for (A, B, t) in bonds]
    hop_up_hc = [[np.conj(t), B, A] for (A, B, t) in bonds]
    hop_dn    = [[t, A, B] for (A, B, t) in bonds]
    hop_dn_hc = [[np.conj(t), B, A] for (A, B, t) in bonds]
    UU        = [[U, i, i] for i in range(N)]          # U n_up(i) n_down(i)

    static = [
        ['+-|', hop_up], ['+-|', hop_up_hc],           # up hopping + h.c.
        ['|+-', hop_dn], ['|+-', hop_dn_hc],           # down hopping + h.c.
        ['n|n', UU],                                   # U n_up n_down
    ]
    # convention II: (n_u-1/2)(n_d-1/2) = n_u n_d - 1/2 n_u - 1/2 n_d + 1/4.
    # Nup, Ndown are fixed in this sector, so the linear + constant pieces are a constant shift:
    const_shift = U * (-0.5 * (Nup + Ndown) + 0.25 * N)

    no_checks = dict(check_herm=True, check_symm=False, check_pcon=False)
    import gc, time
    from scipy.sparse.linalg import eigsh
    print('build dtype    :', np.dtype(edtype).name)
    H = hamiltonian(static, [], basis=basis, dtype=edtype, **no_checks)
    t0 = time.time()
    if basis.Ns <= sparse_thresh:
        E = np.sort(H.eigsh(k=k, which='SA')[0].real)
    else:
        # Large sector: diagonalize the sparse csr directly. quspin's quantum_LinearOperator
        # segfaults here; H.eigsh()/tocsr() both build a csr. Use edtype=complex64 to halve
        # every buffer (matrix + its copy + Lanczos vectors) so the peak stays well under RAM.
        print('sparse csr + eigsh (large Hilbert space)')
        M = H.tocsr()
        del H
        gc.collect()
        E = np.sort(eigsh(M, k=k, which='SA', ncv=ncv, maxiter=maxiter, tol=tol,
                          return_eigenvectors=False).real)
    print(f'eigsh wall time: {time.time()-t0:.1f} s')

    return E + const_shift, basis.Ns


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--Lx', type=int, default=4)
    p.add_argument('--Ly', type=int, default=4)
    p.add_argument('--Nup', type=int, default=8)
    p.add_argument('--Ndown', type=int, default=8)
    p.add_argument('--U', type=float, default=13.0)
    p.add_argument('--k', type=int, default=1)               # #lowest eigenvalues
    p.add_argument('--free_only', type=int, default=0)
    p.add_argument('--ncv', type=int, default=None)          # Lanczos subspace size
    p.add_argument('--maxiter', type=int, default=None)
    p.add_argument('--tol', type=float, default=0)
    p.add_argument('--sparse_thresh', type=int, default=3_000_000)
    p.add_argument('--edtype', default='complex128')         # complex64 halves memory for big sectors
    a = p.parse_args()

    Ef, eps = free_fermion_energy(a.Lx, a.Ly, a.Nup, a.Ndown)
    print('=' * 60)
    print(f'lattice        : {a.Lx} x {a.Ly}  (OBC), N = {a.Lx*a.Ly} sites')
    print(f'filling        : Nup={a.Nup}, Ndown={a.Ndown}')
    print(f'U              : {a.U}   (convention II)')
    print('single-particle levels:', np.round(eps, 6))
    print(f'FREE (U=0) E   : {Ef:.10f}')
    if a.free_only:
        raise SystemExit

    E, Ns = ed_energy(a.Lx, a.Ly, a.Nup, a.Ndown, a.U, k=a.k,
                      ncv=a.ncv, maxiter=a.maxiter, tol=a.tol,
                      sparse_thresh=a.sparse_thresh, edtype=getattr(np, a.edtype))
    print('-' * 60)
    print(f'ED  E (U={a.U}) : {E[0]:.10f}     [Hilbert dim {Ns}]')
    if a.k > 1:
        print('lowest k       :', np.round(E, 8))
