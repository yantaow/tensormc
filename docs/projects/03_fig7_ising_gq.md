# fig7 — 2D Ising global quench

!!! info "Reference"
    arXiv:[2512.06768v5](https://arxiv.org/abs/2512.06768v5), Fig. 7 (Eq. 25) · folder
    `tensormc/projects/03_2512.06768v5_tvmc/fig7_ising_gq` · ansatz `peps` (bosonic)

## Hamiltonian

The 2D transverse-field Ising model:

\[
H \;=\; -\sum_{\langle ij\rangle} \sigma^z_i \sigma^z_j
      \;-\; h\sum_i \sigma^x_i .
\]

The protocol is a **global quench** of the field \(h:\infty \to h_c = 3.04438\) (the initial
state is the fully \(x\)-polarized product state \(|{+}x\rangle^{\otimes N}\)). The observable
is \(\langle\sigma^x\rangle\) of the central site.

## Results (5×5, D=5)

<figure markdown>
  ![⟨σ^x⟩(t) and energy: tVMC vs ED](img/isinggq_tvmc_vs_ed.png){ width="900" }
  <figcaption>Left: central-site ⟨σ^x⟩(t). Right: energy ⟨H⟩(t).</figcaption>
</figure>


!!! warning "Thermalization limits PEPS reachable times"
    This global quench drives the system toward thermalization, generating a large amount of
    entanglement as it evolves. The growing entanglement makes the state increasingly hard to
    represent with a finite-bond-dimension PEPS, so the accessible evolution time is limited.
