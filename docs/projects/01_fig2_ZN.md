# fig2 — Pure ZN gauge theory

!!! info "Reference"
    arXiv:[2503.20566v3](https://arxiv.org/abs/2503.20566v3) · folder
    `tensormc/projects/01_2503.20566v3_lgt/fig2_ZN` · ansatz `gpeps` (`--model lgtZ2`, general \(N\))

## Hamiltonian

Pure ZN lattice gauge theory with an electric and a magnetic (plaquette) term:

\[
H \;=\; g\sum_{l} 2\!\left(1-\cos\tfrac{2\pi E_l}{N}\right)
    \;-\; h\sum_{p}\bigl(B_p + B_p^{\dagger}\bigr),
\qquad B_p = U U U^{\dagger} U^{\dagger} ,
\qquad \sum_{l\in x} E_l = 0 \bmod N .
\]

Here \(E_l\) is the electric-field operator on link \(l\) and \(B_p\) is the product of the
four link operators around plaquette \(p\). The physical Hilbert space is the gauge-invariant
(Gauss-law) sector; the active-link basis has dimension \(N^{(L_x-1)(L_y-1)}\).

## Results

<figure markdown>
  ![Energy trajectory 4×4 Z3](img/z3_energy_4x4.png){ width="620" }
  <figcaption>VMC energy trajectory</figcaption>
</figure>


!!! note "Gauge-PEPS conventions"
    **Bond dimension.** The bond dimension quoted as \(D\) is the bond dimension of the
    dense PEPS obtained *after* slicing the gauge PEPS by a gauge field configuration. The full
    gauge PEPS keeps the \(N\)-dimensional ZN gauge index on each virtual leg, so its bond
    dimension is \(D_{\text{peps}} = N\,D\). For example the 4×4 Z3 run above at \(D=2\)
    has \(D_{\text{peps}} = 3\times 2 = 6\). When comparing against bond dimensions reported
    elsewhere, check whether \(D\) or \(D_{\text{peps}}\) is meant.

    **Gauge group.** The gauge group \(\mathbb{Z}_N\) is selected at runtime by `sys.N = N`
    (set in every gauge `run.py`, right after `sys.M`). Internally `sys.N` controls the
    on-site gauge index dimension, so it must be set before the tensors are built.
