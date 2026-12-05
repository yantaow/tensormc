# fig4 — Fermi–Hubbard

!!! info "Reference"
    arXiv:[2506.20106v3](https://arxiv.org/abs/2506.20106v3), Fig. 4 · folder
    `tensormc/projects/02_2506.20106v3_fpeps/fig4_hubbard` · ansatz `fpeps`

## Hamiltonian

The square-lattice Fermi–Hubbard model:

\[
H \;=\; -\sum_{\langle ij\rangle,\sigma} c_{i\sigma}^{\dagger} c_{j\sigma}
      \;+\; U\sum_{i} n_{i\uparrow} n_{i\downarrow},
\]

with on-site repulsion \(U\) (convention `I`, \(U\,n_\uparrow n_\downarrow\)), at half
filling (\(M_\uparrow = M_\downarrow = L_x L_y/2\)).

## Results

<figure markdown>
  ![Energy convergence](img/hubbard_energy.png){ width="600" }
  <figcaption>Raw energy E vs VMC step for the 4×4 model at U=8, half filling; the dashed line is the exact value E₀=−6.8084144664 from ED.</figcaption>
</figure>
