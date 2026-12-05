# fig5 — bosonic FQHE

!!! info "Reference"
    arXiv:[2512.06768v5](https://arxiv.org/abs/2512.06768v5), Fig. 5 · folder
    `tensormc/projects/03_2512.06768v5_tvmc/fig5_fqhe` · ansatz `peps` (bosonic, `--model Hof`)

## Hamiltonian

Hardcore bosons on a square lattice in a magnetic field (Hofstadter model, Landau gauge,
flux \(2\pi/q\) per plaquette):

\[
H \;=\; \sum_{\langle ij\rangle} t_{ij}\, b_i^{\dagger} b_j ,
\qquad
t_h = -1,\quad
t_v = -\,e^{-2\pi i\, x/q},
\]

with the hardcore constraint (at most one boson per site). The 4×4 benchmark uses
\(M=2\) hardcore bosons at flux denominator \(q=4\) (\(N_\phi = L_x L_y/q = 4\) flux quanta,
i.e. the bosonic \(\nu = 1/2\) Laughlin filling).

## Charge pumping (dynamics)

A time-dependent flux \(e^{i 2\pi t/T}\) is threaded through a middle plaquette over a
period \(T = 10\), pumping charge across the system (`dt=0.01j`, RK4).

## Results (4×4)

<figure markdown>
  ![Charge pump: tVMC vs ED](img/fqhe_tvmc_vs_ed.png){ width="680" }
  <figcaption>Full-cycle Hofstadter charge pump: energy and site-resolved ⟨nᵢ⟩(t) for five sites, tVMC vs ED.</figcaption>
</figure>
