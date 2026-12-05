r'''
Exact-diagonalization benchmark for the 4x4 Hofstadter hardcore-boson
charge-pumping dynamics run by dynamics_new/run.py.

Reproduces the SAME Hamiltonian the tVMC evaluates:
  * hardcore bosons (n_i in {0,1}), H = sum_bonds ( t c_i^dag c_j + h.c. )
  * open boundaries (matches the batch.coupling_hopping loops: no wrap)
  * Landau gauge:  t_h = -1  (rightward),  t_v(x) = -exp(-2 pi i x / q) (upward)
  * charge pump: the HORIZONTAL bond amplitude on the masked sites
    (x == Lx//2-1) & (y <= Ly//2-1)  ->  sites (1,0),(1,1) for 4x4
    is multiplied by  phase(t) = exp(i 2 pi t / T).
  * real-time Schrodinger evolution  i d|psi>/dt = H(t)|psi>, starting from
    the ground state of H(t=0) in the M-particle sector.

Two checks:
  (1) E_gs of H(t=0) vs the tVMC/DMRG value -4.9110683084249
  (2) trajectory <H(t)>, density <n_i(t)>, and pumped charge over t in [0,T],
      to compare against dynamics_new ps.out / avg.out / H_avg column.

Pure numpy/scipy; run under conda env `jax` (has both). No tensormc imports,
so it is a genuinely independent cross-check of the physics.
'''
import argparse
import numpy as np
from itertools import combinations
from scipy.linalg import expm, eigh

p = argparse.ArgumentParser()
p.add_argument('--Lx', type=int, default=4)
p.add_argument('--Ly', type=int, default=4)
p.add_argument('--M',  type=int, default=2)     # particle number
p.add_argument('--q',  type=int, default=4)     # Hofstadter flux denominator
p.add_argument('--T',  type=float, default=10)  # pump period
p.add_argument('--dt', type=float, default=0.01)# ED time step (matches tVMC abs(dt))
p.add_argument('--every', type=int, default=10) # record every `every` steps
p.add_argument('--out', default='ed_avg.out')
args = p.parse_args()
Lx, Ly, M, q, T, dt = args.Lx, args.Ly, args.M, args.q, args.T, args.dt
J   = -1.0
Ns  = Lx * Ly

def idx(x, y):
    return x * Ly + y   # matches tVMC ps flatten: reshape([Lx,Ly]) -> [x,y]

# --- static hopping amplitudes -------------------------------------------------
# t_h[x,y] : amplitude of the term c_{x,y}^dag c_{x+1,y}  (horizontal link H)
# t_v[x,y] : amplitude of the term c_{x,y}^dag c_{x,y+1}  (vertical   link V)
# NOTE ON THE x CONVENTION (matched to tVMC's xy ordering, x=y=0 = lower-left):
#   the Landau-gauge phase runs from the RIGHT edge, t_v(x) = -exp(-2 pi i (Lx-1-x)/q),
#   i.e. the mirror of the textbook -exp(-2 pi i x/q). Equivalently the flux is +2pi/q
#   in this frame. This fixes the pump CHIRALITY to match tVMC: without it the charge
#   pumps in the mirror (-x) direction and densities come out x-reflected (energy is
#   reflection-invariant, so it agrees either way -- density is what pins the frame).
t_h = J * np.ones((Lx, Ly), dtype=complex)
t_v = J * np.exp(-2j * np.pi * ((Lx - 1 - np.arange(Lx)) % q) / q)[:, None] * np.ones((Lx, Ly), dtype=complex)

# charge-pump mask (matches run.py): horizontal bonds leaving these sites get the phase
x0, y0 = Lx // 2 - 1, Ly // 2 - 1
mask = np.zeros((Lx, Ly), dtype=bool)
for x in range(Lx):
    for y in range(Ly):
        mask[x, y] = (x == x0) and (y <= y0)
print('pump-flux sites (x,y):', [(x, y) for x in range(Lx) for y in range(Ly) if mask[x, y]])

# --- Hilbert space: M hardcore bosons on Ns sites ------------------------------
configs = list(combinations(range(Ns), M))         # occupied-site tuples
state2i = {c: i for i, c in enumerate(configs)}
dim     = len(configs)
occ     = np.zeros((dim, Ns), dtype=np.int8)         # occupation for density obs
for i, c in enumerate(configs):
    for s in c:
        occ[i, s] = 1
print(f'Lx x Ly = {Lx}x{Ly}, M = {M}, q = {q}, dim = {dim}')

# Precompute the bond list once: (site_i, site_j, base_amp, is_pumped)
bonds = []
for x in range(Lx):
    for y in range(Ly):
        if x < Lx - 1:  # horizontal link (x,y)-(x+1,y)
            bonds.append((idx(x, y), idx(x + 1, y), t_h[x, y], bool(mask[x, y])))
        if y < Ly - 1:  # vertical link (x,y)-(x,y+1)
            bonds.append((idx(x, y), idx(x, y + 1), t_v[x, y], False))

def build_H(phase):
    r'''Dense (dim x dim) Hermitian H for a given pump phase = exp(i 2pi t/T).'''
    H = np.zeros((dim, dim), dtype=complex)
    for i, c in enumerate(configs):
        occ_set = set(c)
        for (a, b, amp, pumped) in bonds:
            A = amp * phase if pumped else amp
            # term  A c_a^dag c_b : move particle b -> a  (needs b occ, a empty)
            if b in occ_set and a not in occ_set:
                nc = tuple(sorted((occ_set - {b}) | {a}))
                H[state2i[nc], i] += A            # hardcore boson: no sign
            # h.c. term  conj(A) c_b^dag c_a : move a -> b
            if a in occ_set and b not in occ_set:
                nc = tuple(sorted((occ_set - {a}) | {b}))
                H[state2i[nc], i] += np.conj(A)
    return H

# --- Check (1): ground state of H(t=0) -----------------------------------------
H0 = build_H(phase=1.0)                              # t=0 -> phase=1 (no flux)
assert np.allclose(H0, H0.conj().T), 'H0 not Hermitian!'
evals, evecs = eigh(H0)
E_gs  = evals[0]
psi   = evecs[:, 0].astype(complex)
print('\n===== CHECK 1: ground state of H(t=0) =====')
print(f'E_gs (ED)        = {E_gs:.13f}')
print(f'E_gs (tVMC/DMRG) = -4.9110683084249')
print(f'|difference|     = {abs(E_gs - (-4.9110683084249)):.2e}')
print(f'gap E1 - E0      = {evals[1]-evals[0]:.6f}')

# --- Check (2): real-time evolution under H(t), charge pumping ------------------
nsteps = int(round(T / dt))
print(f'\n===== CHECK 2: real-time evolution, T={T}, dt={dt}, nsteps={nsteps} =====')
fo = open(args.out, 'w')   # same layout as tVMC ps.out: [k, t, E_real] + <n_i>.flatten(), tab-sep, no header

def measure(psi, t):
    phase = np.exp(-1j * 2 * np.pi * t / T)   # sign paired with the mirrored gauge above
    H = build_H(phase)
    E = np.vdot(psi, H @ psi)
    p2 = np.abs(psi) ** 2
    dens = p2 @ occ                                  # <n_i>, shape (Ns,), idx=x*Ly+y
    return E, dens

def record(k, t, psi):
    E, dens = measure(psi, t)
    row = [k, t, E.real] + list(dens)               # mirror ps.out columns exactly
    fo.write('\t'.join(str(v) for v in row) + '\n')
    fo.flush()
    if k % (args.every * 10) == 0 or k == 0:
        print(f'k={k:4d} t={t:6.3f}  E={E.real:+.6f}  N={dens.sum():.4f}  Im(E)={E.imag:+.1e}  '
              f'n(x,y)=\n{dens.reshape(Lx,Ly).round(4)}')
    return E

record(0, 0.0, psi)
# 2nd-order (midpoint) product integrator: exp(-i H(t+dt/2) dt)
for k in range(1, nsteps + 1):
    t_mid = (k - 0.5) * dt
    U = expm(-1j * build_H(np.exp(-1j * 2 * np.pi * t_mid / T)) * dt)
    psi = U @ psi
    if k % args.every == 0 or k == nsteps:
        record(k, k * dt, psi)
fo.close()

# --- pumped-charge summary -----------------------------------------------------
_, dens0 = measure(evecs[:, 0].astype(complex), 0.0)
_, densT = measure(psi, T)
xcoord = np.array([x for x in range(Lx) for y in range(Ly)])   # idx-ordered x
xcm0 = (dens0 * xcoord).sum() / dens0.sum()
xcmT = (densT * xcoord).sum() / densT.sum()
print('\n===== pumped-charge summary =====')
print(f'norm(psi(T))         = {np.linalg.norm(psi):.10f}  (unitarity check)')
print(f'<x> center-of-mass   : t=0 {xcm0:.5f} -> t=T {xcmT:.5f}   (Delta = {xcmT-xcm0:+.5f})')
print(f'density(t=0):\n{dens0.reshape(Lx,Ly).round(4)}')
print(f'density(t=T):\n{densT.reshape(Lx,Ly).round(4)}')
print(f'\nwrote trajectory to {args.out}')
