# fig4 — Z2 gauge theory + hardcore bosons

!!! info "Reference"
    arXiv:[2503.20566v3](https://arxiv.org/abs/2503.20566v3), Fig. 4 · folder
    `tensormc/projects/01_2503.20566v3_lgt/fig4_bosonZ2` · ansatz `gpeps` (`--model lgtBoson`, `p_dim=2`)

## Hamiltonian

Z2 gauge theory coupled to hardcore-boson matter — electric, magnetic, and a
gauge-invariant hopping:

\[
H \;=\; 4g\sum_{l} E_l
      \;-\; 2h\sum_{p} B_p
      \;-\; J\sum_{\langle ij\rangle}\bigl(b_i^{\dagger}\,U_{ij}\,b_j + \text{h.c.}\bigr),
\qquad b_x^{\dagger} b_x + \sum_{l\in x} E_l = 0 \bmod 2 .
\]

where \(U_{ij}\) is the Z2 link variable that makes the boson hopping gauge invariant.

## Results (4×4, M=8)

<figure markdown>
  ![Energy trajectory 4×4](img/bosonZ2_energy_4x4.png){ width="620" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>
