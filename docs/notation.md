# Notation

This page explains the meaning behind the most-used `run.py` flags. For the detailed
flag list and defaults, see [CLI Parameters](reference/cli.md).

## Leg convention

The sample (batch) index `i` in \([0, N_b)\), where \(N_b\) is the batch size, is always the
**first** axis when present.

**MPS tensor** — `(p, l, r)`: physical, left, right.

```
          p
          |
    l ----A---- r        A[p, l, r]
```

**PEPS tensor** — `(p, l, r, d, u)`: physical, left, right, down, up.

```
          u
          |
    l ----A---- r        A[p, l, r, d, u]
         /|
        p d
```

**Batched single-layer tensor** (physical leg sliced by a sample) — `(i, l, r, d, u)`.

```
          u
          |
    l ----A---- r        A[i, l, r, d, u]
          |
          d
```

**Batched bMPS tensor** (boundary MPS for single-layer environment) — `(i, v, d, u)`.

```
          u
          |
          A ---- v       A[i, v, d, u]
          |
          d
```

## Lattice size — `Lx`, `Ly`

The system is an \(L_x \times L_y\) grid of lattice sites, with \(x\in[0,L_x)\) the
x-coordinate indexing a column and \(y\in[0,L_y)\) the y-coordinate indexing a row (origin at
the lower-left). When needed, sites are flattened to a single index

\[
i \;=\; x\,L_y + y ,
\]

which is the order used for per-site observables in the output (`ps.out`).

## Particle number — `M`

`M` is the total number of particles (fermions or hardcore bosons) in the
number-conserving sector being simulated.

- `M = -1` selects the **model default**: half filling \(M = L_x L_y/2\) for most models.
- **Spinful** models split this into `--Mu` / `--Md` (the ↑ and ↓ counts).
- Systems without definite number have no `M`.

## Gauge group — `N`

For lattice gauge theory (the `networks.gpeps` module), `N` selects the gauge group
\(\mathbb{Z}_N\): each link variable takes one of \(N\) values. Every gauge-theory `run.py`
sets `sys.N = N`; the tensor construction
(`gpeps/tensor.py`) reads it, so it must be set before the ansatz is built.

The `gpeps` bond dimension `D` is the *dense-PEPS* bond after the configuration is sliced by
the gauge charge; the full gauge-PEPS bond is

\[
D_\text{peps} \;=\; N\,D .
\]

## Monte-Carlo sampling — `Nb`, `Ns`

Energies and gradients are estimated from configurations \(s\) drawn by Markov-chain Monte
Carlo. Two flags set how many samples are used per optimization step:

- `Nb` — the **batch size**: the number of configurations sampled in parallel.
- `Ns` — the number of **sequential** MC sweeps in sample accumulation.

The **total sample size** each step is \(N_s N_b\).

## Stochastic reconfiguration — `SR`, `reg`

`SR` selects the natural-gradient (imaginary-time / TDVP) solver used to update the
parameters. All variants solve the same equation \(S\,\dot\theta = -g\) (with quantum
geometric metric \(S\) and energy gradient \(g\)); they differ in **which matrix is
formed** and in the linear-algebra backend.

| `SR` | Method | Matrix formed | Backend |
|---|---|---|---|
| `1` | full-SR | \(N_p \times N_p\) metric \(S\) | conjugate gradient |
| `2` | full-SR | \(N_p \times N_p\) metric \(S\) | SVD |
| `3` | full-SR | \(N_p \times N_p\) metric \(S\) | Cholesky |
| `7` | minSR | \((N_s N_b)^2\) sample-space Gram matrix | SVD |
| `8` | minSR | \((N_s N_b)^2\) sample-space Gram matrix | Cholesky |

- **full-SR** (`1, 2, 3`) builds the metric directly in parameter space (dimension \(N_p\),
  the number of variational parameters).
- **minSR** (`7, 8`) builds the much smaller sample-space Gram matrix instead — equivalent to
  full-SR but far cheaper when there are fewer samples than parameters. It is **only valid when
  \(N_s N_b < N_p\)** (otherwise it degenerates).

Rule of thumb: use minSR (`8`) at large bond dimension \(D\) (where \(N_p \gg\) sample
count), and full-SR (`3`) at small \(D\) or whenever the `Q=1` preconditioner is needed.

### Regularization — `reg`

The metric \(S\) is generally singular (or near-singular), so a small diagonal shift `reg`
is added before the solve, \((S + \texttt{reg}\,\mathbb{1})\,\dot\theta = -g\), to keep the
inversion stable. Larger `reg` damps the update and stabilizes stiff regions; smaller `reg`
tracks the exact natural gradient more faithfully.

- **full-SR** adds `reg` to the sample-averaged metric \(S\).
- **minSR** adds the bare `reg` (not `reg`\(\times N_b\)) to the diagonal of the sample-space
  Gram matrix \(T = O\,O^\dagger\).
- The reported `error_0` is the unregularized residual \(|S\dot\theta - g|^2\); a large
  `error_0` means the shift is large compared with the curvature it regularizes.
- Typical values range from `1e-8` for time evolution up to `1e-2`–`5e-2` for ground state
  optimization.

## Gauge-redundancy preconditioner — `Q`

The PEPS parametrization is redundant: per-bond gauge transformations (and, for
number-conserving or projective ansätze, the global particle-number and normalization
modes) change the parameters \(\theta\) without changing the physical state. Those
directions are a **null space** of the quantum geometric metric \(S\), so \(S\) is
singular. A small regularizer `reg` only masks this, and stiff real-time quenches still
blow up. `Q` is therefore essential for those runs, not just an optimization.

`Q=1` builds an isometry \(Q:(N_p, N_p-N_g)\) whose columns span the **gauge-free
subspace** — the row space of the sample derivative operator \(O\), i.e. the orthogonal
complement of the null space of \(S\). The SR equation is then solved on that subspace,

\[
\big(Q^\dagger S\,Q\big)\,y \;=\; Q^\dagger g , \qquad \dot\theta = Q\,y ,
\]

which gives the **same physical update** as `Q=0` but a machine-precision SR residual even
at tiny `reg`.

- `Q = 0` — **off** (default): solve \(S\dot\theta=-g\) directly.
- `Q = 1` — **on**: restrict the solve to the gauge-free subspace via the isometry above.

Constraints and coverage:

- Only needed for **full-SR** (`SR ∈ {1,2,3}`). minSR (`7,8`) does not have this gauge
  redundancy.

## Time integration — `RK`, `dt`

`RK` is the Runge–Kutta order of the time-stepping: `1` (Euler), `2`, or `4`.

- a **real** `dt` (e.g. `0.05`) → **imaginary-time** evolution — typically `RK 1`;
- a `dt` with a **`j`** suffix (e.g. `0.01j`) → **real-time** dynamics — typically `RK 4`.

## QR method — `qr_method`

The boundary-MPS contraction repeatedly orthogonalizes tensors with a batched QR decomposition.
`qr_method` selects which algorithm is used:

- **`chol`** / **`cholesky`** (default) — Cholesky-QR2 (`Qᵀ`-orthogonalize via two Cholesky
  factorizations). Fastest on GPU, but requires the input to be reasonably well conditioned.
- **`hh`** / **`householder`** / **`jnp`** — Householder QR via `jnp.linalg.qr` (`geqrf`+`orgqr`).
  More robust for ill-conditioned matrices, but several times slower.

Both variants use the convention that a matrix with rows ≤ columns is returned unchanged with an
identity `Q`. Prefer `chol` unless conditioning forces the Householder path; if you do switch to
Householder, use **jax ≥ 0.10.0** for the batched GPU kernel (see
[Installation](installation.md)).

