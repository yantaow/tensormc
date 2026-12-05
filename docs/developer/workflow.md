# Workflow

A typical study — ground state, then dynamics, validated against ED — follows the same
shape across projects.

## 1. Ground state

```bash
python run.py --model <name> --Lx L --Ly L \
              --D 4 --f 3 --SR 8 --Nb 1024 \
              --dt 0.05 --RK 1 --stps 50000 \
              --restart uniformP --save 1
```

- `--dt` real (e.g. `0.05`) = imaginary-time cooling.
- Watch the energy in `run.out`; the tail mean is the variational estimate.
- Increase `--D` for a tighter variational bound (expect a monotone hierarchy).

## 2. Real-time dynamics

```bash
python run.py --model <name> --Lx L --Ly L \
              --D 4 --f 4 --SR 3 --Q 1 --Nb 4096 \
              --dt 0.01j --RK 4 --stps <n> \
              --restart <path/to/ground_state.wf>
```

- `--dt 0.01j` (complex) = real time; use a higher `--RK` and enough substeps that energy
  is conserved.
- Restart from the ground-state wavefunction. Filenames encode the start time `T0` — use a
  clean name (no `_T<num>_` token) if you want `T0 = 0`.
- For long-time stability of gauge / fermionic models, enable `--Q 1` (full-SR path).

## 3. Choosing the SR solver

- **`Ns·Nb < Np`** (few samples, many parameters — typical at large \(D\)): use minSR,
  `--SR 8`.
- **`Nb > Np`** (many samples): full-SR, `--SR 3`, optionally with `--Q 1`.
- If a small-\(D\) run NaNs mid-optimization, the manifold is too small for minSR — switch
  to full-SR or raise `--reg`.

## 4. Validate

Run the project's ED benchmark at a small lattice and compare energies (to Monte-Carlo
noise) and, for dynamics, time-dependent observables. Match the output frame convention
before computing RMSE.

## Performance notes

- Give each concurrent job its own `JAX_COMPILATION_CACHE_DIR`.
- The first step pays JIT compilation; steady-state timing is what matters.
- `f` (boundary bond dimension) trades cost for environment accuracy — raise it if
  dynamics energy drifts.
