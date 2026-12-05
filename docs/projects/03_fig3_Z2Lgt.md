# fig3 — Z2 lattice-gauge dynamics

!!! info "Reference"
    arXiv:[2512.06768v5](https://arxiv.org/abs/2512.06768v5), Fig. 3 · folder
    `tensormc/projects/03_2512.06768v5_tvmc/fig3_Z2Lgt` · ansatz `gpeps` (`--model lgtZ2`)

## Hamiltonian

Pure Z2 lattice gauge theory (electric + magnetic):

\[
H \;=\; 4g\sum_{l} E_l \;-\; 2h\sum_{p} B_p ,
\qquad B_p = U U U^\dagger U^\dagger ,
\qquad \sum_{l\in x} E_l = 0 \bmod 2 .
\]

Couplings \((g,h)=(0.1,1)\).

## Dynamics protocol

The quench applies a local **kick** — a \(Z\) on the right link of plaquette \((0,0)\) —
which flips the sign of that plaquette's \(\langle B_p\rangle\) at \(t=0\); the per-plaquette
\(\langle B_p(t)\rangle\) is then tracked. Since \((g,h)=(0.1,1)\) places the system in the
deconfined phase, the vison excitation created by the kick is expected to propagate freely.

## Results (6×6, D=2)

Ground state (`--Bp 0`, no kick): minSR (`SR=8`, \(N_p>N_b\)) imaginary-time,
\(E=-38.5369\). Dynamics (`--Bp 1`): full-SR (`SR=3`, `Q=1`, `Nb=4096`\(>N_p\)),
`dt=0.02j`, RK2; the kicked \(\langle H\rangle=-34.646\) is conserved
(std 0.0025).

<figure markdown>
  ![⟨B_p⟩ snapshots](img/z2lgt_snapshots.png){ width="720" }
  <figcaption>⟨B_p⟩ snapshots at T=0, 1, 2, 2.98.</figcaption>
</figure>


<figure markdown>
  ![⟨B_p(t)⟩ and energy: tVMC vs ED](img/z2lgt_cmp_ed.png){ width="680" }
  <figcaption>Energy conservation and ⟨B_p(t)⟩ at selected plaquettes: tVMC vs ED.</figcaption>
</figure>
