# fig4 — Ising lattice-gauge dynamics

!!! info "Reference"
    arXiv:[2512.06768v5](https://arxiv.org/abs/2512.06768v5), Fig. 4 · folder
    `tensormc/projects/03_2512.06768v5_tvmc/fig4_isingLgt` · ansatz `gpeps` (`--model lgtIsing`, `p_dim=2`)

## Hamiltonian

Z2 gauge theory coupled to an Ising / Higgs matter field:

\[
H \;=\; -\sum_i \sigma^z_i
      \;-\; \sum_p B_p
      \;-\; J\sum_l \sigma^x_{l-}\,X_l\,\sigma^x_{l+}
      \;-\; g\sum_l Z_l ,
\qquad \sigma^z_x \sum_{l\in x} Z_l = 1 ,
\]

where \(\sigma\) act on the matter sites, \(X_l,Z_l\) on the gauge links, and
\(\sigma^x_{l-}X_l\sigma^x_{l+}\) is the gauge-invariant matter hopping across link \(l\).
Fig. 4(a) is the **deconfined** regime \((J,g)=(0.1,0.1)\); 4(b) is the **Higgs** regime
\((J,g)=(0.5,0.1)\).

## Dynamics protocol

The quench applies a \(Z\)-string on the top (vertical) links across the middle row,
creating a **vison pair** at the string ends (rather than a single-corner kick). Code
\(D{=}3\) corresponds to paper \(D{=}6\) (\(D_{\text{lgt}}=N\!\cdot\!D\)). minSR
(`SR=8`, `Nb=1024`), `dt=0.01j`, RK4.

## Results (4×4, D=3)

<figure markdown>
  ![B_p snapshots](img/isinglgt_snapshots.png){ width="700" }
  <figcaption>Fig. 4(a): ⟨B_p⟩ snapshots — deconfined visons.</figcaption>
</figure>


<figure markdown>
  ![⟨B_p(t)⟩ tVMC vs ED, five inequivalent plaquette orbits plus energy](img/isinglgt_cmp_ed_6plaq.png){ width="680" }
  <figcaption>⟨B_p(t)⟩ over five plotted inequivalent plaquette orbits (4×4), tVMC vs ED, plus energy.</figcaption>
</figure>
