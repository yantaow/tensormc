# fig2 — Rydberg dipolar-XZ quench

!!! info "Reference"
    arXiv:[2607.05178v1](https://arxiv.org/abs/2607.05178v1), Fig. 2 · folder
    `tensormc/projects/07_2607.05178v1_longrange/fig2_dipolarXZ` · ansatz `peps` (bosonic)

## Hamiltonian

A 2D long-range spin model with all-to-all \(1/r^3\) dipolar interactions and a staggered,
time-dependent transverse field — the Rydberg adiabatic-preparation protocol realized by
[Chen *et al.*, *Nature* **616**, 691, 2023](https://www.nature.com/articles/s41586-023-05859-2).
In the code's **XZ** convention the Hamiltonian is

\[
H(t) \;=\; H_{XZ} + H_{Y}(t),\qquad
H_{XZ} \;=\; -\tfrac12\sum_{i<j}\frac{1}{r_{ij}^{3}}
      \bigl(\sigma^x_i\sigma^x_j + \sigma^z_i\sigma^z_j\bigr),
\]

\[
H_{Y}(t) \;=\; \delta(t)\sum_{i\in B} \frac{1+\sigma^y_i}{2},\qquad
\delta(t) \;=\; \delta_0\, e^{-t/\tau}.
\]

The lattice splits into two sublattices \(A,B\); the initial state is the classical Néel product
state along the field axis, \(|\psi(0)\rangle=\prod_{i\in A}|{\uparrow}_y\rangle\prod_{i\in
B}|{\downarrow}_y\rangle\). The **AFM** protocol takes \(\delta_0<0\) (here \(|\delta_0|=19.48\))
and evolves the same Néel state, following the highest-energy branch so that extended staggered
AFM correlations develop.

!!! note "XZ vs the paper's XY"
    The paper writes the model in an **XY** convention — off-diagonal coupling
    \(\sigma^x\sigma^x+\sigma^y\sigma^y\) with the field on \(\sigma^z\). For coding convenience,
    the code studies the equivalent XZ model, and places the field on \(\sigma^y\).

!!! warning "Decay time τ"
    The paper contains a typo for the decay time, printing \(\delta(t)=\delta_0 e^{-t/1.48}\); the
    value actually used is \(\tau=1.45\), and the run uses `--tau 1.45`.

## Setup

The evolution is a **two-step process**: p-tVMC starts from the Néel product state, then tVMC
takes over from where p-tVMC ends.

1. **Product-state initialization (p-tVMC), at \(t=0\).** Plain tVMC cannot start from a product
   state: at an exact product state the quantum geometric tensor has null directions, so the TDVP
   equations are singular. The first step therefore replaces the derivative update by a *projected*
   tVMC (p-tVMC) fidelity optimization — searching for the \(|\psi(\delta t)\rangle\) that maximizes
   the fidelity \(F=|\langle\psi_\theta|V|\psi(0)\rangle|^2\) with propagator \(V\) accurate to
   second order of \(dt\). This is an iterative variational optimization that drives the
   infidelity \(1-F\) to zero.
2. **Real-time dynamics (tVMC).** Once off the product state, standard tVMC takes over and
   integrates the protocol forward in physical time.

Common settings:

- 4×4 lattice, OBC, bond dimension \(D=4\), complex128, time step \(dt=0.02\).
- Step 1 (p-tVMC): `--Nb 4096`, learning rate `0.05`.
- Step 2 (tVMC): full SR (`--SR 3`) with \(Q=1\) gauge preconditioning, fourth-order Runge–Kutta
  (`--RK 4`), `--Nb 8192`, with two sample budgets \(N_s=11\) and \(N_s=21\) sequential sweeps
  per step to check sample-count robustness.

## Step 1 — product-state initialization (p-tVMC)

<figure markdown>
  ![p-tVMC infidelity vs optimization step](img/dipolarXZ_ptvmc_infidelity.png){ width="620" }
  <figcaption>Infidelity 1−F of the p-tVMC fidelity optimization at t=0 (4×4 AFM, D=4), driving the Néel product state onto the first evolved state at dt = 0.02.</figcaption>
</figure>


## Step 2 — real-time dynamics (tVMC)

<figure markdown>
  ![⟨H_XZ⟩(t) and sublattice magnetization: tVMC vs exact](img/dipolarXZ_tvmc_vs_ed.png){ width="900" }
  <figcaption>Left: interaction energy ⟨H_XZ⟩(t); the dotted line is the exact ground-state reference (top of the H_XZ spectrum = 11.162, the AFM target branch). Right: sublattice magnetization ⟨σ^y⟩ for the A and B sublattices. tVMC at D=4 (Ns=11 squares, Ns=21 circles) against the exact dynamics (black line).</figcaption>
</figure>


The tVMC trajectories reproduce the exact driven relaxation — the fast field-driven oscillations and
the sublattice splitting — with the two sample budgets indistinguishable. Both the \(N_s=11\) and
\(N_s=21\) runs complete the full protocol to \(t=10\), tracking the exact benchmark with only a
small energy undershoot developing past \(t\approx9\). As the
staggered field decays the energy relaxes onto the exact ground-state reference (dotted): since the
AFM protocol follows the highest-energy branch, this target is the top of the \(H_{XZ}\) spectrum,
i.e. the ground state of \(-H_{XZ}\), computed independently by `ED/ed_gs.py`.
