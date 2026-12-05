# CLI Parameters

Every project is driven by a `run.py` with an `argparse` interface (`--flag value`). The
flags below are the shared set used across projects; individual projects add a few of
their own (e.g. spin-resolved `--Mu`/`--Md`, pin flags, `--Qbg`). Defaults vary by model,
so they are not listed here — check each project's `run.py`.

## Model & system

| Flag | Meaning |
|---|---|
| `--model` | Hamiltonian to build (`Dirac`, `Fermi`, `Hof`, `TriChern`, `lgtZN`, `lgtZ2`, `lgtIsing`, `lgtBoson`, …) |
| `--Lx`, `--Ly` | lattice dimensions |
| `--M` | total particle number (`-1` = model default / half filling) |

## Ansatz & precision

| Flag | Meaning |
|---|---|
| `--D` | PEPS bond dimension |
| `--f` or `--fL`, `--fR` | boundary-MPS bond-dimension factor(s) (\(D' = fD\)); availability depends on the driver |
| `--biter` | boundary compression sweeps (**must be even**) |
| `--col` | local-energy strip width: `1` = single-column strips (`coupling_hopping_v` on the lattice and its rotation; needs the top/bottom environments), `2` = two-column strips (`coupling_hopping_hd` + `coupling_hopping_v`; required for diagonal couplings) |
| `--mccol` | Metropolis sampler, where offered: `1` = single-column sweep, `2` = column-pair sweep (otherwise the sampler follows `--col`) |
| `--DTYPE` | real or complex parameter type (`float`/`complex`) where offered; all calculations use `float64` or `complex128` |
| `--qr_method` | QR method for boundary-MPS compression (`chol` = Cholesky / `hh` = Householder) |

## Optimization (SR)

| Flag | Meaning |
|---|---|
| `--SR` | SR solver: `1,2,3` = full-SR, `8` = minSR (valid when `Ns·Nb < Np`) |
| `--Q` | `1` enables the gauge-redundancy preconditioner (SR ∈ {1,2,3} only) |
| `--reg` | SR regularization |

## Sampling

| Flag | Meaning |
|---|---|
| `--Nb` | Markov-chain batch size |
| `--Ns` | number of MC sweeps accumulated sequentially per step |
| `--burn` | burn-in sweeps within each step |
| `--pburn` | burn-in sweeps pre-run before VMC |

## Time evolution

| Flag | Meaning |
|---|---|
| `--dt` | time step (real value = imaginary time; `j` suffix = real time) |
| `--RK` | Runge–Kutta order (`1` = Euler, `2`, `4`) |
| `--stps` | number of steps |

## I/O & bookkeeping

| Flag | Meaning |
|---|---|
| `--exact` | `1` = full configuration sum (small systems only) |
| `--seed` | RNG seed |
| `--save` | save wavefunction snapshots |
| `--restart` | initial state (`uniformP`, or a wavefunction path) |
| `--verbose` | logging verbosity |
| `--note_` | free-text tag folded into output filenames |
| `--comp` | `0` disables `jax.jit` (debugging) |
| `--jax_cache` | `1` enables the persistent compilation cache (see [Installation](../installation.md)) |
