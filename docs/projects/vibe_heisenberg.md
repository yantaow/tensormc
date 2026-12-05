# Spin-½ Heisenberg square lattice

!!! info "Reference"
    Worked example · folder `examples/heisenberg`
    (`gs/` tensor-network run) · ansatz `peps`
    (2D projected entangled pair state)

## Hamiltonian

The 2D spin-½ antiferromagnetic Heisenberg model on a square lattice,

\[
H \;=\; J\!\sum_{\langle ij\rangle}\mathbf{S}_i\cdot\mathbf{S}_j,
\]

with nearest-neighbor \(J=1\), **open boundaries**, \(8\times8\), in the \(M_z=0\) sector.

## The prompt

The request is abridged below, with the cluster name omitted.

> *In `examples/heisenberg`, do a ground state calculation in the `gs` folder for the 2D
> spin-1/2 quantum AFH with \(H=\sum_{ij}S_i\cdot S_j\), ij nearest neighbor. Open boundary
> condition and 8x8 … Mz=0 sector. You can follow the example in
> `projects/03_2512.06768v5_tvmc/fig6_sf_drag/gs`. Write the run.py and the sub file with
> Nb4096, SR8, reg0.01, Q0, D4, f3 … both col=1 and col=2 … keep the
> tensormc coding style and make the modification minimal. You can find the energy references
> from QMC in the e_ref file.*

## Results

The solid black line is the QMC reference total for the \(8\times8\) Heisenberg model (from
`../e_ref`).

<figure markdown>
  ![VMC energy trajectory vs QMC reference](img/heisenberg_energy.png){ width="600" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>

The minSR run converges to the QMC reference: the \(D=5\) tail sits essentially on the QMC line,
demonstrating that the nearest-neighbor square-lattice Heisenberg antiferromagnet is captured by
a modest-bond-dimension PEPS.
