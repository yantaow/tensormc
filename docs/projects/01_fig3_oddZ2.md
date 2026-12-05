# fig3 — Odd Z2 pure gauge theory

!!! info "Reference"
    arXiv:[2503.20566v3](https://arxiv.org/abs/2503.20566v3), Fig. 3 · folder
    `tensormc/projects/01_2503.20566v3_lgt/fig3_oddZ2` · ansatz `gpeps`

## Hamiltonian

Pure Z2 gauge theory (electric + magnetic), in a static background charge \(Q_x=1\):

\[
H \;=\; 4g\sum_{l} E_l \;-\; 2h\sum_{p} B_p ,
\qquad B_p = U U U^\dagger U^\dagger ,
\qquad \sum_{l\in x} E_l = 1 \bmod 2 .
\]

The physical observable is \(\langle B_p\rangle\) at plaquette \(p\).

## Results (6×6)

<figure markdown>
  ![Odd-Z2 6×6 energy trajectories and ⟨B_p⟩ heatmaps](img/oddZ2_6x6_2x2.png){ width="720" }
  <figcaption>(a,b) VMC energy trajectory and (c,d) ⟨B_p⟩ for the 6×6 odd-Z2 gauge theory
  (Fig. 3 observable), at g/h = 0.4 and g/h = 0.8.</figcaption>
</figure>


!!! note "Translation symmetry breaking"
    The Hamiltonian is translationally invariant, but the odd-Z2 ground state spontaneously
    breaks translation symmetry: as \(g/h\) increases it undergoes a continuous transition from
    the uniform deconfined phase to a confined columnar/VBS phase at the critical coupling
    \((g/h)_c = 0.64(1)\) (consistent with the QMC value \(g_c \simeq 0.634\) for the dual
    fully-frustrated transverse-field Ising model). The \(g/h=0.4\) and \(g/h=0.8\) points shown
    above sit on either side of \((g/h)_c\).
