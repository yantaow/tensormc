# fig2 — sublattice band insulator

!!! info "Reference"
    arXiv:[2506.20106v3](https://arxiv.org/abs/2506.20106v3), Fig. 2 · folder
    `tensormc/projects/02_2506.20106v3_fpeps/fig2_free_fermion` · ansatz `fpeps` (`--model Insulator`)

## Hamiltonian

A sublattice band insulator on the square lattice: uniform nearest-neighbour hopping with a
staggered (checkerboard) on-site potential that opens a band gap. The \((2,2)\) unit cell
carries \(\mu_i = \pm 1\):

\[
H \;=\; \sum_{\langle ij\rangle} t_{ij}\, c_i^{\dagger} c_j \;+\; \sum_i \mu_i\, n_i,
\qquad t_h = t_v = -1,\quad
\mu_i = \pm 1\ \text{(checkerboard)} .
\]

The lattice (\(10\times10\)) is taken at half filling (\(M = L_x L_y/2 = 50\) spinless
fermions).

## Results

<figure markdown>
  ![Insulator energy trajectory](img/free_insulator_energy.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>
