# fig2 — Fermi-surface metal

!!! info "Reference"
    arXiv:[2506.20106v3](https://arxiv.org/abs/2506.20106v3), Fig. 2 · folder
    `tensormc/projects/02_2506.20106v3_fpeps/fig2_free_fermion` · ansatz `fpeps` (`--model Fermi`)

## Hamiltonian

A plain square-lattice tight-binding model — uniform hopping, no on-site term — giving a
large Fermi surface at half filling:

\[
H \;=\; -\sum_{\langle ij\rangle} c_i^{\dagger} c_j .
\]

The lattice (\(10\times10\)) is at half filling (\(M = L_x L_y/2 = 50\) spinless fermions).
This is the **hardest** of the four cases: the gapless Fermi surface gives a large
entanglement and a high density of states near the ground state.

## Results

<figure markdown>
  ![Fermi energy trajectory](img/free_fermi_energy.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>


!!! note "Fermi-surface challenge"
    The poor \(D=4\) result is shown intentionally to illustrate the challenge that a Fermi
    surface poses for tensor network states.
