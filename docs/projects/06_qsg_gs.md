# Column update

!!! info "Reference"
    arXiv:[2601.20608v1](https://arxiv.org/abs/2601.20608v1) · folder
    `tensormc/projects/06_2601.20608v1_ds/fig3` · ansatz `peps` (`--model QSG`)

This project demonstrates **column update** (`--ds 1`) — known as **row update** in
arXiv:2601.20608v1. Instead of updating every site with a Metropolis Markov chain (`--ds 0`), the
samples within a single column are drawn via direct sampling of the column MPS; moves *between*
columns are still Metropolis and retain a finite correlation time. Sampling each column
directly rather than through a chain is expected to improve the mixing time. The two samplers are
compared on a quantum spin glass ground state.

!!! note "Conserved charge"
    Direct sampling cannot preserve charge conservation in the sampling space, so the method is
    most useful for systems without definite charge.

## Hamiltonian

Transverse-field Ising spin glass with quenched random bonds on a square lattice, open
boundaries:

\[
H_{\text{QSG}} \;=\; -\sum_{\langle ij\rangle} J_{ij}\, Z_i Z_j \;-\; g \sum_i X_i ,
\]

where each coupling \(J_{ij} = \pm 1\) is drawn independently with probability \(1/2\). The bond
disorder is generated from a fixed seed (`Jseed`) that is independent of the Monte-Carlo `seed`,
so a given realization is reproducible and matches the exact-benchmark solver bond-for-bond.

## Results (5×5, D=3, g=0.5)

Ground-state energy for a single disorder realization (`Jseed=0`) at transverse field
\(g=0.5\), bond dimension \(D=3\), with full SR (`SR=3`), `Q=0`, `Nb=1024`. The exact benchmark
is \(E_0 = -33.8884\).

<figure markdown>
  ![Column update vs MC](img/qsg_gs_energy.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>


Both samplers reach the exact benchmark within stochastic error. The direct sampler settles onto
the converged plateau earlier in the descent, consistent with its shorter mixing time.

## Larger lattice (10×10, D=4, g=0.5)

The same comparison at 10×10, bond dimension \(D=4\), minSR (`SR=8`), `Q=0`, `Nb=4096`.

<figure markdown>
  ![Column update vs Metropolis, 10×10](img/qsg_gs_energy_10x10.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>


Here the advantage is more pronounced: column update converges faster and to a slightly lower
energy than Metropolis.

