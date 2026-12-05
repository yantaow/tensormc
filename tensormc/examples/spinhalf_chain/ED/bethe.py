r'''
Exact ground state of the spin-1/2 Heisenberg chain via BETHE ANSATZ

    H = J sum_i S_i . S_{i+1}

The XXX chain is Bethe-ansatz solvable for both open (OBC) and periodic (PBC)
boundary conditions. The ground state in the Mz = 0 sector has M = L/2 magnons
with all-real rapidities {lambda_j}, theta_n(x) = 2*arctan(2x/n).

OBC (Alcaraz et al. 1987, Sklyanin 1988), I_j = 1, ..., M:

    2L * theta_1(lambda_j) = 2*pi*I_j + sum_{k != j} [theta_2(lambda_j - lambda_k)
                                                     + theta_2(lambda_j + lambda_k)]
    E = J * [ (L-1)/4 - sum_j 2/(4*lambda_j^2 + 1) ]

PBC, consecutive I_j symmetric about 0 (integers if M odd, half-integers if M even):

    L * theta_1(lambda_j) = 2*pi*I_j + sum_{k != j} theta_2(lambda_j - lambda_k)
    E = J * [ L/4 - sum_j 2/(4*lambda_j^2 + 1) ]

As L -> infinity, E/L -> J*(1/4 - ln 2) = -0.4431 (Hulthen).

The tVMC run (run.py) uses OBC, so the default `python3 bethe.py` is the
benchmark for the tVMC energy; validate it against `python3 ed.py`.
`--pbc 1` gives the periodic reference; validate it against `python3 ed.py --pbc 1`.

Usage:
    python3 bethe.py --L 20 --J 1 [--pbc 1]
'''
import argparse
import numpy as np
#------------------------------------------------------------------------------
def theta(x, n):
    return 2.0 * np.arctan(2.0 * x / n)
#------------------------------------------------------------------------------
def solve_bethe(L, J=1.0, pbc=False, tol=1e-14, itmax=100000, mix=0.5):
    r'''
    Ground state, Mz=0 sector: M = L/2 magnons, all real rapidities.
    Fixed-point iteration on the log-form Bethe ansatz equations.

    Input:
        L       : chain length (even)
        J       : exchange coupling
        pbc     : periodic if True, open otherwise
        tol     : convergence tolerance on the rapidities
        itmax   : maximum number of iterations
        mix     : linear mixing of the fixed-point update
    Return:
        E       : ground-state energy
        lam     : rapidities
        it      : number of iterations
        step    : final rapidity change
    '''
    assert L % 2 == 0, 'need even L for Mz=0'
    M   = L // 2
    if pbc:
        I   = np.arange(M) - (M - 1) / 2.0
        lam = 0.5 * np.tan(np.pi * I / L)
    else:
        I   = np.arange(1, M + 1)
        lam = 0.5 * np.tan(np.pi * I / (2 * L + 2))

    for it in range(itmax):
        diff    = lam[:, None] - lam[None, :]
        S       = np.sum(theta(diff, 2), axis=1)
        if pbc:
            rhs = (2.0 * np.pi * I + S) / L
        else:
            summ    = lam[:, None] + lam[None, :]
            S       += np.sum(theta(summ, 2), axis=1) - theta(2.0 * lam, 2)
            rhs     = (2.0 * np.pi * I + S) / (2 * L)
        lam_new = 0.5 * np.tan(rhs / 2.0)
        step    = np.max(np.abs(lam_new - lam))
        lam     = (1 - mix) * lam + mix * lam_new
        if step < tol:
            break

    E0  = L / 4.0 if pbc else (L - 1) / 4.0
    E   = J * (E0 - np.sum(2.0 / (4.0 * lam**2 + 1.0)))
    return E, lam, it, step
#------------------------------------------------------------------------------
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--L', type=int, default=20)
    p.add_argument('--J', type=float, default=1.0)
    p.add_argument('--pbc', type=int, default=0)
    a = p.parse_args()

    E, lam, it, step = solve_bethe(a.L, a.J, pbc=bool(a.pbc))
    print(f'L        : {a.L}')
    print(f'J        : {a.J}')
    print(f'BC       : {"PBC" if a.pbc else "OBC"} (Bethe ansatz)')
    print(f'M magnons: {a.L//2}')
    print(f'iters    : {it}  (residual {step:.2e})')
    print(f'rapidity : {np.array2string(np.sort(lam), precision=5)}')
    print(f'E0       : {E:.10f}')
    print(f'E0/site  : {E/a.L:.10f}')
    print(f'(L->inf) : {a.J*(0.25 - np.log(2)):.10f}  [Hulthen, E/site]')
