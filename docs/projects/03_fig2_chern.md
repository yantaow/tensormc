# fig2 — Chern-insulator quench

!!! info "Reference"
    arXiv:[2512.06768v5](https://arxiv.org/abs/2512.06768v5), Fig. 2 · folder
    `tensormc/projects/03_2512.06768v5_tvmc/fig2_chern` · ansatz `fpeps` (`--model Chern`)

## Hamiltonian

A free-fermion Chern-band model on the square lattice (three-site unit cell), with a
Peierls-phase vertical hopping and a uniform on-site offset:

\[
H \;=\; \sum_{\langle ij\rangle} t_{ij}\, c_i^{\dagger} c_j
      \;+\; \sum_i \mu\, n_i,
\qquad
t_v = -\,e^{-2\pi i\,x/3},\quad
t_h = -1,\quad
\mu = -\tfrac{1+\sqrt3}{2}.
\]

The system is at 2/3 filling of the full lattice (\(M = 2 L_x L_y/3\) spinless fermions).

## Dynamics protocol

Prepare the ground state with a pinning field — an attractive density pinning potential of
strength 1 at the upper-left corner — then remove the pin and evolve in real time.

## Results

<figure markdown>
  ![Density-deviation snapshots](img/chern_snapshots.png){ width="700" }
  <figcaption>Density excitation: n − n<sub>gs</sub></figcaption>
</figure>


<figure markdown>
  ![Site-wise ⟨n⟩(t): tVMC vs exact](img/chern_cmp_sites.png){ width="680" }
  <figcaption>Energy and site-resolved ⟨nᵢ⟩(t) for the five most active sites, tVMC (Q=1) vs the exact free-fermion benchmark.</figcaption>
</figure>


!!! warning "Q=1 is required for long-time stability"
    Long-time stability requires the `Q=1` gauge-redundancy preconditioner (`SR=3`,
    `reg=1e-8`): the un-preconditioned solve hits a singular \(S\) matrix and NaNs at
    \(T\approx 3\).
