# fig4 — Triangular Hubbard, edge motion

!!! info "Reference"
    arXiv:[2608.02727v1](https://arxiv.org/abs/2608.02727v1), Fig. 4 · folder
    `tensormc/projects/04_2608.02727v1_trihubbard/fig4_edge_motion` · ansatz `fpeps` (`--model TriChern`, spinful)

## Hamiltonian

The Hamiltonian is the [fig2a](04_fig2a_gs.md) triangular-lattice Hubbard model
\(H_{\text{trihubbard}}\) plus a spin-resolved pinning field on the corner site \((0,0)\):

\[
H \;=\; H_{\text{trihubbard}} \;-\; u\, n_{0\uparrow} \;-\; d\, n_{0\downarrow},
\qquad u = 4.4,\ \ d = 3.6.
\]

We study the pinning dynamics with one additional electron:
\(M_\uparrow = 9,\ M_\downarrow = 8\) on 4×4.

## Two-step protocol

**Step 1 — pinned ground state.** Prepare the ground state of \(H\) above (\(U{=}13\), 4×4).

<figure markdown>
  ![Pinned GS: tVMC vs ED](img/tri_edge_gs_vmc_vs_ed.png){ width="720" }
  <figcaption>Step 1 — pinned ground state vs ED: energy, density, spin.</figcaption>
</figure>


**Step 2 — real-time dynamics.** Remove the pin and evolve in real time (`dt=0.01j`, RK4).
The released charge propagates along the edge. Under the now-unpinned Hamiltonian the
initial state has energy \(E_0(T{=}0) = -52.97572\), matched by tVMC.

<figure markdown>
  ![Density and spin snapshots](img/tri_edge_dyn_snapshots.png){ width="720" }
  <figcaption>tVMC (D=12) snapshots at t = 0, 1, 2, 3: number density ⟨n↑+n↓⟩ (top) and spin
  density S_z = ⟨n↑−n↓⟩/2 (bottom). The pinned corner (0,0) melts and the charge spreads
  across the lattice.</figcaption>
</figure>


<figure markdown>
  ![Edge-motion dynamics: tVMC vs ED](img/tri_edge_dyn_vmc_vs_ed.png){ width="900" }
  <figcaption>tVMC vs ED: (a) energy, (b) number density ⟨n↑+n↓⟩ and (c) spin
  density S_z = ⟨n↑−n↓⟩/2 at selected sites.</figcaption>
</figure>
