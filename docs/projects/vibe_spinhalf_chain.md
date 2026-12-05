# Spin-½ Heisenberg chain — agentically coded from scratch

!!! info "Reference"
    Worked example · folder `examples/spinhalf_chain` (`gs/` tensor-network run · `ED/` exact
    benchmarks) · ansatz `mps` (1D matrix product state)

This page is different from the others. The rest of the Projects section reproduces figures
from published papers; **this one shows how the repository itself is meant to be used** — a
new physics example built end-to-end from a single natural-language prompt, run on a GPU
cluster, and validated against an exact solution. It is the reference for *agentic coding* with
TensorMC.

## The task

A spin-½ antiferromagnetic Heisenberg chain,

\[
H \;=\; J\sum_{i} \mathbf{S}_i \cdot \mathbf{S}_{i+1}
   \;=\; J\sum_{i}\Bigl[ S^z_i S^z_{i+1} + \tfrac12\bigl(S^+_i S^-_{i+1} + S^-_i S^+_{i+1}\bigr)\Bigr],
\]

with **open boundaries**, \(L=20\) sites, in the \(M_z=0\) sector (\(M=L/2\) up-spins). Ground
state by imaginary-time VMC, with both full stochastic reconfiguration (`SR=3`) and minSR
(`SR=8`).

## The prompt

The entire example below was produced from this request, abridged with the cluster name omitted:

> *In `examples/spinhalf_chain`, do a ground state calculation of spin-1/2 quantum AFH chain …
> with open boundary condition and L=20 … at the Mz=0 sector. You can follow the example in
> `projects/03_2512.06768v5_tvmc/fig6_sf_drag/gs`. Note there are lots of PEPS arguments you do
> NOT need, such as `f`. Write the run.py and the sub file with Nb1024, SR3, reg0.01, Q0, D10.
> You should also launch a run with SR=8 (minSR) … keep the tensormc
> coding style and make the modification minimal. … writen an exact calculation of the ground
> state. You can consider using Bethe Ansatz …*

## How it was agentically coded

The instructive part is what the agent did with that prompt:

1. **Picked the right ansatz.** The suggested template (`fig6_sf_drag`) is a **2D PEPS**
   calculation, but a chain is **1D**. Instead of forcing PEPS onto a 1D problem, the agent
   found the repo's dormant 1D backend `networks/mps/batch.py` — "the reference 1D backend"
   that nothing had imported yet — and made this example its first consumer.
2. **Minimal, idiomatic diffs.** Two tiny backend fixes were enough to make that module match
   the shared driver (`vmc.compute_local`): `coupling_SzSz` rewritten for a true 1D chain, and
   `SL_env` returning the 5-tuple the driver unpacks. `gs/run.py` was adapted from the fig6
   driver with every PEPS-only argument (`f`, `U0`, `V`, `col`, two-column machinery) stripped
   out.
3. **Ran and debugged on GPUs.** Both runs used a separate JAX compilation cache per GPU.
   A first SR8 crash was traced to a stale `src/sr.py` that predated the backend-agnostic
   minSR change; updating that file fixed it.
4. **Validated with an independent exact benchmark.** `ED/bethe.py` is the requested
   Bethe-ansatz solver. The XXX chain is Bethe-ansatz solvable with **open** as well as periodic
   boundaries, so the open-chain Bethe-ansatz energy is the benchmark that *matches* the run;
   `ED/ed.py` (sparse Lanczos in the \(M_z=0\) sector) cross-checks it for both boundary
   conditions (agreement to 10 digits).

!!! tip "The agentic-coding recipe"
    **State the physics, not the plumbing** · **point at a template and say what to drop** ·
    **ask for an independent check**. Those three moves are what turned one paragraph into a
    working, validated feature with a two-line diff to the core library.

## Results

We compute the ground state at \(L=20\), OBC, \(M_z=0\), \(J=1\), with \(N_b=1024\) samples.

<figure markdown>
  ![VMC energy trajectory vs exact Bethe ansatz](img/spinhalf_chain_energy.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>

| Method | Setting | E₀ |
|---|---|---|
| Bethe ansatz | exact benchmark | −8.6824733344 |
| Exact diagonalization | cross-check | −8.6824733344 |
| VMC full SR (SR3) | D=10, Nb=1024 | −8.68145 |
| VMC minSR (SR8) | D=10, Nb=1024 | −8.68196 |
| VMC minSR (SR8) | D=20, Nb=1024 | −8.68236 |

VMC energies are means over the last 500 imaginary-time steps. Raising the bond dimension from
\(D=10\) to \(D=20\) tightens the minSR result to a relative error of \(\sim10^{-5}\) against the
exact OBC value.
