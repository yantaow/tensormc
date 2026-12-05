# fig2a — Triangular Hubbard, ground state

!!! info "Reference"
    arXiv:[2608.02727v1](https://arxiv.org/abs/2608.02727v1), Fig. 2(a) · folder
    `tensormc/projects/04_2608.02727v1_trihubbard/fig2a_gs` · ansatz `fpeps` (`--model TriChern`, spinful)

## Hamiltonian

Spinful Hubbard model on a **triangular lattice with π/2 flux per triangle**. The triangular
lattice is realized on a square grid: sites sit at integer positions \((x,y)\) with the usual
horizontal (\(t_h\)) and vertical (\(t_v\)) nearest-neighbor bonds, and the triangular
connectivity comes from adding one diagonal (\(t_d\), upper-right) bond per square plaquette.

\[
H_{\text{trihubbard}} \;=\; \sum_{\sigma}\sum_{\langle ij\rangle} t_{ij}\, c_{i\sigma}^{\dagger} c_{j\sigma}
      \;+\; U\sum_i \bigl(n_{i\uparrow}-\tfrac12\bigr)\bigl(n_{i\downarrow}-\tfrac12\bigr),
\]

The hoppings are

\[
\begin{aligned}
t_h &= -i\,(-1)^{y} &&:\ \text{hops from } (x,y) \to (x+1,y),\\
t_v &= -(-1)^{y}    &&:\ \text{hops from } (x,y) \to (x,y+1),\\
t_d &= -1           &&:\ \text{hops from } (x,y) \to (x+1,y+1)\ \text{(upper-right diagonal)},
\end{aligned}
\]

giving π/2 flux through each triangle.

## Results (4×4, U=13)

We compute the ground state at half-filling (\(M_\uparrow = M_\downarrow = L_x L_y/2 = 8\) on
4×4) with \(U=13\).

<figure markdown>
  ![VMC energy trajectory vs ED](img/tri_gs_vmc_vs_ed.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>


!!! note "Solver stability"
    minSR (`SR=8`) is stable only when the sample count stays well below \(N_p\) (large
    \(D\)). At small \(D\) use full-SR (`SR=3`) or a larger `reg` — see
    [Workflow](../developer/workflow.md).
