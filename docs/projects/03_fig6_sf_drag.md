# fig6 — Superfluid drag

!!! info "Reference"
    arXiv:[2512.06768v5](https://arxiv.org/abs/2512.06768v5), Fig. 6 · folder
    `tensormc/projects/03_2512.06768v5_tvmc/fig6_sf_drag` · ansatz `peps` (bosonic, `--model bose`)

## Hamiltonian

A hardcore-boson superfluid dragged by a moving impurity potential (real hopping, open
boundaries):

\[
H(t) \;=\; -\sum_{\langle ij\rangle}\bigl(b_i^{\dagger} b_j + \text{h.c.}\bigr)
        \;+\; \sum_i U_i(t)\, n_i ,
\qquad
U_i(t) \;=\; U_0\,\exp\!\left(-\frac{\lvert \mathbf{r}_i - \mathbf{R}(t)\rvert^2}{2\sigma^2}\right).
\]

The lattice holds \(M\) hardcore bosons at half filling (\(M=12\) on the 5×5).
The impurity is a **moving Gaussian potential** \(U_i(t)\) of width \(\sigma=1\), centered at
\(\mathbf{R}(t)=(x(t),\,(L_y{-}1)/2)\) with a ramp-then-linear trajectory \(x(t)\) starting near
the left edge; it enters through the on-site term. The ground state uses the static \(t=0\)
field; the dynamics recompute \(U_i(t)\) at each RK substep.

## Results (5×5, M=12, U₀=2, v=0.5)

<figure markdown>
  ![SF drag: density snapshots](img/sfdrag_snapshots.png){ width="700" }
  <figcaption>⟨nᵢ⟩ − 1/2 snapshots: the density dip (negative, dark) follows the moving impurity (red dot).</figcaption>
</figure>


<figure markdown>
  ![SF drag: tVMC vs ED](img/sfdrag_cmp.png){ width="700" }
  <figcaption>Energy and site-resolved ⟨nᵢ⟩(t), tVMC vs ED.</figcaption>
</figure>
