# fig2 — Dirac semimetal

!!! info "Reference"
    arXiv:[2506.20106v3](https://arxiv.org/abs/2506.20106v3), Fig. 2 · folder
    `tensormc/projects/02_2506.20106v3_fpeps/fig2_free_fermion` · ansatz `fpeps` (`--model Dirac`)

## Hamiltonian

A π-flux Dirac semimetal on the square lattice — a two-site unit cell with staggered
vertical hopping so that each plaquette carries flux π:

\[
H \;=\; \sum_{\langle ij\rangle} t_{ij}\, c_i^{\dagger} c_j ,
\qquad t_h = -1,\quad
t_v = \pm 1\ \text{(alternating by column)} .
\]

With the \((2,1)\) unit cell the low-energy spectrum has Dirac cones. The lattice
(\(10\times10\)) is at half filling (\(M = L_x L_y/2 = 50\) spinless fermions).

## Results

<figure markdown>
  ![Dirac energy trajectory](img/free_dirac_energy.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>


!!! note "Entanglement of critical 2D systems"
    Unlike 1D, where criticality drives a logarithmic violation of the area law, a critical 2D
    system still obeys the area law: the entanglement entropy scales with the boundary length,
    and any logarithmic contribution is only an additive correction on top of the leading
    area-law term.
