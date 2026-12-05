# fig2 — Chern insulator

!!! info "Reference"
    arXiv:[2506.20106v3](https://arxiv.org/abs/2506.20106v3), Fig. 2 · folder
    `tensormc/projects/02_2506.20106v3_fpeps/fig2_free_fermion` · ansatz `fpeps` (`--model Chern`)

## Hamiltonian

A \(\phi = 2\pi/3\) Hofstadter model with Chern number 1 on the square lattice (three-site
unit cell), with a Peierls-phase vertical hopping and a uniform on-site offset:

\[
H \;=\; \sum_{\langle ij\rangle} t_{ij}\, c_i^{\dagger} c_j \;+\; \sum_i \mu\, n_i,
\qquad
t_h = -1,\quad
t_v = -\,e^{-2\pi i\,x/3},\quad
\mu = -\tfrac{1+\sqrt3}{2}.
\]

The lowest two of the three bands are filled, giving 2/3 filling of the full lattice
(\(M = 2 L_x L_y/3 = 96\) spinless fermions on the \(12\times12\) lattice).

## Results

<figure markdown>
  ![Chern energy trajectory](img/free_chern_energy.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>


!!! note "Chiral states and PEPS"
    Folklore says PEPS cannot represent chiral systems, yet in practice it seems to work fine.
    It is unclear what the translational symmetry of the PEPS ansatz constrains for such chiral
    states.
