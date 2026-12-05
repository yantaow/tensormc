import argparse
import time
from functools import partial
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.experimental import sparse as jsparse

jax.config.update('jax_enable_x64', True)


def build_bonds(Lx, Ly, J=-1.0):
    def idx(x, y):
        return x * Ly + y

    bonds = []
    for x in range(Lx):
        for y in range(Ly):
            if x + 1 < Lx:
                bonds.append((idx(x, y), idx(x + 1, y), J * 1j if y % 2 == 0 else -J * 1j))
            if y + 1 < Ly:
                bonds.append((idx(x, y), idx(x, y + 1), J if y % 2 == 0 else -J))
            if x + 1 < Lx and y + 1 < Ly:
                bonds.append((idx(x, y), idx(x + 1, y + 1), J))
    return bonds


def _jw(mask, cre, ann):
    sign = bin(mask & ((1 << ann) - 1)).count('1')
    moved = mask & ~(1 << ann)
    sign += bin(moved & ((1 << cre) - 1)).count('1')
    return 1.0 if sign % 2 == 0 else -1.0


def build_hopping(N, Npart, bonds):
    configs = [sum(1 << i for i in occ) for occ in combinations(range(N), Npart)]
    index = {mask: i for i, mask in enumerate(configs)}
    rows, cols, vals = [], [], []
    for a, mask in enumerate(configs):
        for i, j, hopping in bonds:
            if (mask >> j) & 1 and not (mask >> i) & 1:
                new = (mask & ~(1 << j)) | (1 << i)
                rows.append(index[new])
                cols.append(a)
                vals.append(hopping * _jw(mask, i, j))
            if (mask >> i) & 1 and not (mask >> j) & 1:
                new = (mask & ~(1 << i)) | (1 << j)
                rows.append(index[new])
                cols.append(a)
                vals.append(np.conj(hopping) * _jw(mask, j, i))
    size = len(configs)
    hamiltonian = sp.csr_matrix((vals, (rows, cols)), shape=(size, size), dtype=np.complex128)
    occupations = np.array([[(mask >> i) & 1 for i in range(N)] for mask in configs], dtype=np.float64)
    return hamiltonian, occupations


def to_bcoo(csr):
    coo = csr.tocoo()
    indices = np.stack([coo.row, coo.col], axis=1)
    return jsparse.BCOO((jnp.asarray(coo.data), jnp.asarray(indices)), shape=csr.shape).sort_indices()


@partial(jax.jit, static_argnums=())
def _apply(hu, hd, diagonal, psi):
    return hu @ psi + (hd @ psi.T).T + diagonal * psi


def lanczos_gs(apply_fn, shape, m=300, tol=1e-11, seed=0):
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    v0 = jnp.asarray(v0.astype(np.complex128))
    v0 /= jnp.linalg.norm(v0)
    v = v0
    v_prev = jnp.zeros_like(v)
    beta = 0.0
    alphas, betas = [], []
    energy_prev = np.inf
    used = m
    for iteration in range(m):
        w = apply_fn(v) - beta * v_prev
        alpha = jnp.vdot(v, w).real
        w -= alpha * v
        w -= jnp.vdot(v, w) * v
        alphas.append(float(alpha))
        beta = float(jnp.linalg.norm(w))
        betas.append(beta)
        if iteration > 0 and (iteration % 8 == 0 or iteration == m - 1):
            size = len(alphas)
            tri = np.diag(alphas) + np.diag(betas[:size - 1], 1) + np.diag(betas[:size - 1], -1)
            energy = float(np.linalg.eigvalsh(tri).min())
            print(f'  [gs] it={iteration:4d}  E0={energy:.10f}  d={abs(energy - energy_prev):.2e}', flush=True)
            if abs(energy - energy_prev) < tol:
                used = iteration + 1
                break
            energy_prev = energy
        if beta < 1e-12:
            used = iteration + 1
            break
        v_prev, v = v, w / beta
    alphas, betas = alphas[:used], betas[:used]
    tri = np.diag(alphas) + np.diag(betas[:used - 1], 1) + np.diag(betas[:used - 1], -1)
    eigenvalues, eigenvectors = np.linalg.eigh(tri)
    coefficients = eigenvectors[:, 0]
    v = v0
    v_prev = jnp.zeros_like(v)
    beta = 0.0
    gs = jnp.zeros_like(v)
    for iteration in range(used):
        gs += coefficients[iteration] * v
        w = apply_fn(v) - beta * v_prev
        alpha = jnp.vdot(v, w).real
        w -= alpha * v
        w -= jnp.vdot(v, w) * v
        beta = float(jnp.linalg.norm(w))
        if beta < 1e-12:
            break
        v_prev, v = v, w / beta
    return float(eigenvalues[0]), gs / jnp.linalg.norm(gs), used


def densities(psi, occu, occd):
    probability = jnp.abs(psi) ** 2
    return occu.T @ probability.sum(axis=1), occd.T @ probability.sum(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--Lx', type=int, default=4)
    parser.add_argument('--Ly', type=int, default=4)
    parser.add_argument('--Mu', type=int, default=9)
    parser.add_argument('--Md', type=int, default=8)
    parser.add_argument('--U', type=float, default=13.0)
    parser.add_argument('--pin_up', type=float, default=4.4)
    parser.add_argument('--pin_down', type=float, default=3.6)
    parser.add_argument('--x_', type=int, default=0)
    parser.add_argument('--y_', type=int, default=0)
    parser.add_argument('--Tmax', type=float, default=5.0)
    parser.add_argument('--dt_save', type=float, default=0.1)
    parser.add_argument('--dt_int', type=float, default=0.005)
    parser.add_argument('--gs_m', type=int, default=400)
    parser.add_argument('--out', default='ps_ed.out')
    args = parser.parse_args()
    N = args.Lx * args.Ly
    bonds = build_bonds(args.Lx, args.Ly)
    started = time.time()
    hu_sp, occu = build_hopping(N, args.Mu, bonds)
    hd_sp, occd = build_hopping(N, args.Md, bonds)
    print(f'Ns_up={hu_sp.shape[0]} Ns_dn={hd_sp.shape[0]} full dim={hu_sp.shape[0] * hd_sp.shape[0]} '
          f'(built in {time.time() - started:.1f}s)', flush=True)
    hu, hd = to_bcoo(hu_sp), to_bcoo(hd_sp)
    occu_j, occd_j = jnp.asarray(occu), jnp.asarray(occd)
    diagonal_free = jnp.asarray(args.U * ((occu - 0.5) @ (occd - 0.5).T))
    site = args.x_ * args.Ly + args.y_
    mu_up, mu_down = np.zeros(N), np.zeros(N)
    mu_up[site], mu_down[site] = -args.pin_up, -args.pin_down
    diagonal_pin = diagonal_free + jnp.asarray(occu @ mu_up)[:, None] + jnp.asarray(occd @ mu_down)[None, :]
    apply_pin = jax.jit(lambda psi: _apply(hu, hd, diagonal_pin, psi))
    apply_free = jax.jit(lambda psi: _apply(hu, hd, diagonal_free, psi))
    energy_pin, psi, used = lanczos_gs(apply_pin, (hu_sp.shape[0], hd_sp.shape[0]), m=args.gs_m)
    energy_free = float(jnp.vdot(psi, apply_free(psi)).real)
    print(f'E_pinned={energy_pin:.10f} [{used} its] E0_free={energy_free:.10f}', flush=True)

    @jax.jit
    def rk4_step(state, dt):
        k1 = -1j * apply_free(state)
        k2 = -1j * apply_free(state + 0.5 * dt * k1)
        k3 = -1j * apply_free(state + 0.5 * dt * k2)
        k4 = -1j * apply_free(state + dt * k3)
        return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    n_sub = max(1, int(round(args.dt_save / args.dt_int)))
    dt = args.dt_save / n_sub
    rows = []

    def record(k, current_time, state):
        n_up, n_down = densities(state, occu_j, occd_j)
        energy = float(jnp.vdot(state, apply_free(state)).real)
        rows.append([k, current_time, energy] + np.asarray(n_up).tolist() + np.asarray(n_down).tolist())
        print(f'k={k:4d} T={current_time:6.3f} <H>={energy:.6f}', flush=True)

    record(0, 0.0, psi)
    for saved in range(1, int(round(args.Tmax / args.dt_save)) + 1):
        for _ in range(n_sub):
            psi = rk4_step(psi, dt)
        psi /= jnp.linalg.norm(psi)
        psi.block_until_ready()
        record(saved * 10, saved * args.dt_save, psi)
    header = '# k T <H> ' + ' '.join(f'su{i}' for i in range(N)) + ' ' + ' '.join(f'sd{i}' for i in range(N))
    np.savetxt(args.out, np.array(rows), fmt='%.8e', header=header)
    print(f'wrote {args.out} ({len(rows)} rows)', flush=True)


if __name__ == '__main__':
    main()
