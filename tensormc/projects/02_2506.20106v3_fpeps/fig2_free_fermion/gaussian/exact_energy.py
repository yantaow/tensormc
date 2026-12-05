"""Exact free-fermion (gaussian) ground-state energy via single-particle diagonalization.

Provides the exact-benchmark reference for the fig2_free_fermion energy trajectories.
`make_energy_fig.py` imports GEOM and exact_energy from here.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../..')))
from tensormc.src.models import get_model

# per-model geometry (matches the run.py / sub launchers)
GEOM = {
    "insulator": dict(model="Insulator", Lx=10, Ly=10, dtype=float,   title="sublattice band insulator"),
    "dirac":     dict(model="Dirac",     Lx=10, Ly=10, dtype=float,   title="Dirac semimetal"),
    "fermi":     dict(model="Fermi",     Lx=10, Ly=10, dtype=float,   title="Fermi-surface metal"),
    "chern":     dict(model="Chern",     Lx=12, Ly=12, dtype=complex, title="Chern insulator"),
}
# neighbour offset for each link label produced by get_model
OFFSET = {"H0": (1, 0), "V0": (0, 1), "D+": (1, 1), "D-": (-1, 1)}


def exact_energy(model, Lx, Ly, dtype):
    name, mus, Ks, links = get_model(model, Lx, Ly)
    N = Lx * Ly
    idx = lambda x, y: x * Ly + y
    H = np.zeros((N, N), dtype=dtype)
    for x in range(Lx):
        for y in range(Ly):
            i = idx(x, y)
            H[i, i] += mus[x][y]
            for lk, t in zip(links, Ks[x][y]):
                dx, dy = OFFSET[lk]
                xj, yj = x + dx, y + dy
                if 0 <= xj < Lx and 0 <= yj < Ly:      # OBC
                    j = idx(xj, yj)
                    H[i, j] += t
                    H[j, i] += np.conj(t)
    M = 2 * N // 3 if model == "Chern" else N // 2     # filling
    e = np.linalg.eigvalsh(H)
    return float(np.sort(e)[:M].sum())
