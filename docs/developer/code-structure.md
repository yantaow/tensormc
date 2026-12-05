# Code Structure

```
tensormc/
├── src/
│   ├── vmc.py          VMC / tVMC drivers: gd_energy, tvmc_RK, compute_local
│   ├── sr.py           stochastic reconfiguration solvers (full-SR + minSR)
│   ├── models.py       Hamiltonian definitions and couplings (get_model)
│   ├── propagator.py   time-evolution steppers
│   ├── linalg.py       linear-algebra helpers
│   └── jax_custom.py   jittable conjugate gradient
├── networks/
│   ├── mps/            matrix product states
│   ├── peps/           dense (bosonic) PEPS
│   ├── fpeps/          fermionic PEPS
│   └── gpeps/          gauge-invariant PEPS (ZN)
├── misc.py             host-side helpers: filename parsing, I/O
├── misc_jax.py         jax utilities
└── projects/           paper reproductions (run.py + launcher + ED benchmark per figure)
```

## Core call flow

1. `run.py` parses flags, sets the `sys.*` globals read by the library (`DTYPE`, `qr_method`,
   particle number `M`, gauge group `N` and background charges `Qs`, `use_jaxmg`), builds
   the `local_energy()` and `mcmc()` functions, and constructs an initial PEPS. Whether an
   fPEPS is spinful is read from its physical dimension (4 spinful, 2 spinless), not from a
   global flag.
2. **Ground state**: `vmc.tvmc_RK` with `RK=1` and real `dt` advances parameters by
   imaginary-time descent, solving an SR system at each step.
3. **Dynamics**: `vmc.tvmc_RK` advances parameters along the time-dependent variational
   principle, solving an SR system at each RK stage.
4. Observables are written to `ps.out` / `run.out`; wavefunctions to `states/`.

## Local energy and sampling (`peps`, `fpeps`)

The hopping energy and the Metropolis sampler have the same structure in `peps.batch` and
`fpeps.batch`:

| Function | Role |
|---|---|
| `coupling_hopping_v` | vertical nearest-neighbor bonds from single-column strips; horizontal bonds by calling it on the rotated lattice (`col=1`) |
| `coupling_hopping_hd` | horizontal and diagonal bonds from two-column strips, selected by a static `links` subset of `('H', 'D+', 'D-')` (`col=2`, together with `coupling_hopping_v`) |
| `MC_sweep_onecol` / `MC_sweep_twocol` | single-column (vertical moves) and column-pair (vertical and horizontal moves) Metropolis sweeps |
| `SL_env` | left/right (or rotated top/bottom) boundary environments |

`coupling_hopping_v` always takes the full `Ks` array and reads slot 1 (V); for the rotated
horizontal call, the run file stacks the rotated H amplitudes into slot 1.

### Strip transfer operators (`peps.tensor`, `fpeps.tensor`)

The strip kernels advance the boundary environments through one row:

| Function | Role |
|---|---|
| `BT3` / `TT3` | single-column bottom/top strip through one row (row tensors `L`, `W`, `R`) |
| `BT4` / `TT4` | two-column bottom/top strip through one row (row tensors `L`, `W0`, `W1`, `R`) |
| `SM_env` / `DM_env` | normalized single- and two-column strip environments built from the kernels |

The fermionic backend (`fpeps.tensor`, `fpeps.tensor_unbatch`) mirrors these with swap-gate
signs (`BT3_`/`TT3_`, `BT4_`/`TT4_`, sharing the bosonic contractions `BT3_boson`/`BT4_boson`).

**Scans.** Every column loop above unrolls the front/end columns and runs the structurally
homogeneous bulk in `jax.lax.scan`, so the compiled program size does not grow with \(L_x\).
The bulk bounds come from `peps.batch.get_x1(Ls)` (first column whose left environment has
stopped growing) and `get_x2(Rs)` (exclusive end of the saturated right environments); the
samplers, whose left environments are built during the sweep, use `misc.get_x1(D, Dl)`.
In fPEPS, each row's hop terms (both spins, and every diagonal link) also run in one
`lax.scan`; a hop term's spin is carried in its mask from `mark_site(link, spin)`.

## Amplitude representations

- `to_array` / `to_vec` convert between the PEPS tensors and the flat parameter vector.
  The layout differs by SR regime and ansatz (bosonic `peps.batch` vs fermionic
  `fpeps.Z2` vs gauge `gpeps.batch`).
- `SL_O` returns the \((N_b, N_p)\) sample-by-parameter matrix for full-SR; `SL_o` is the
  small-o object used by minSR.

## Gauge-redundancy preconditioner

`{peps,fpeps,gpeps}/gauge_redundancy.preconditioner_O` builds a projector \(Q\) onto the
non-redundant parameter subspace. `vmc.gd_energy` reads `args_1['_precond']`, evaluates
`Q = _precond(peps)`, and passes it into the SR solver, which projects \(O\!\cdot\!Q\) and
\(Q^\dagger\!\cdot\!g\). Enabled only for the full-SR path (`SR ∈ {1,2,3}`).
