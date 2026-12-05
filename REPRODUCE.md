# Reproduction status

Reproduction outputs were checked on 2026-10-01, with the completed Project 02 Fig. 2 Chern D=6 and Fig. 4 D=14 runs checked on 2026-10-03.
The table distinguishes completed calculations from accepted partial time windows.
Numerical limitations of partial runs are recorded below.

| Project | Completed or accepted results | Numerical limitations |
| --- | --- | --- |
| 01 — Lattice Gauge Theory | Fig. 2; Fig. 3 at `g=0.8` and `g=0.4`; website Fig. 4 4x4 and supplementary 3x3 benchmarks at D=2, 3, and 4 | None recorded |
| 02 — Fermionic PEPS | Fig. 2 insulator, Dirac, Chern, and Fermi D=4/D=6. Fig. 4 Hubbard D=10/D=12/D=14. | None recorded |
| 03 — Time-dependent VMC | Figs. 2–6 ground-state and dynamics runs; Fig. 7 accepted through `T=2.67` | Fig. 7 stopped at step 228/361 with a NaN |
| 04 — Triangular Hubbard | Fig. 2a D=4/D=8; Fig. 4 pinned ground states D=8/D=10/D=12; D=12, `Nb=2048` dynamics accepted through `T=3` | Dynamics stopped after step 608; a one-GPU attempt exhausted device memory |
| 05 — Square t–t′ Hubbard | Fig. S33 D=8/D=10/D=12 | None recorded |
| 06 — Column update / spin glass | 5x5 and 10x10 with both `ds=0` and `ds=1` | None recorded |
| 07 — Long-range systems | p-tVMC 1000/1000 and tVMC Ns=11/Ns=21 at 500/500 | None recorded |

## Website figures and reference data

Each website reproduction has an executable `sub_reproduce*` launcher. Project 01's supplementary 3x3 checks use the intentionally named `sub_benchmark_3x3_D*` launchers. Runs write `run.out*` and the corresponding `log*/avg.out` and `log*/ps.out`; generated output and checkpoint directories are not tracked. Explicitly bundled reproducibility inputs are retained.

Reference values used for the website figures are recorded below and in `e_ref`:

| Figure | Exact value or trajectory |
| --- | --- |
| Project 01 Fig. 2 Z3 | `E0=-5.344403283780307` |
| Project 01 Fig. 3 odd-Z2 | `E0(g=0.4)=-6.549025`; `E0(g=0.8)=28.622620` |
| Project 01 Fig. 4 boson-Z2 | `E0=-10.841287299103314` |
| Project 02 Fig. 2 free fermions | Insulator `-97.661`; Dirac `-90.611`; Chern `-242.022`; Fermi `-76.748` (Gaussian solver; rounded checks in `e_ref`) |
| Project 02 Fig. 4 Hubbard | `E0=-6.8084144664` |
| Project 03 Fig. 2 Chern quench | 200 rows, `T=0–9.95`, conserved `E=-59.0191675471` |
| Project 03 Fig. 3 Z2 LGT | 151 rows, `T=0–3`, `E≈-34.64316278` |
| Project 03 Fig. 4 Ising LGT | 1201 rows, `T=0–12`, `E≈-21.24056681` |
| Project 03 Fig. 5 FQHE | 1001 rows, `T=0–10`, `E: -4.9110683084 → -4.3426002081` |
| Project 03 Fig. 6 superfluid drag | 201 rows, `T=0–4`, `E: -17.6680352120 → -17.4108408674` |
| Project 03 Fig. 7 Ising quench | 361 rows, `T=0.4–4`, conserved `E≈-76.106844` |
| Project 04 Fig. 2a triangular Hubbard | `E0=-57.32634` |
| Project 04 Fig. 4 pinned ground state | `E0=-59.4096474` |
| Project 04 Fig. 4 edge dynamics | 51 rows, `T=0–5`, `E: -52.9757172 → -52.9739517` |
| Project 05 Fig. S33 | `E0=-10.0767562540` |
| Project 06 Fig. 3 QSG 5x5 | `E0=-33.8884429187` |
| Project 06 Fig. 3 QSG 10x10 | No exact reference used |
| Project 07 Fig. 2 dipolar-XZ | `Emax=11.1623883496`; 500-row trajectory over `T=0–9.98` |

The current website includes 27 project figures generated as PNG from the reproduction data and these references. The Project 02 Chern D=6 and Hubbard D=14 figures were regenerated from the completed outputs on 2026-10-03.

# Reproducing project 01

## Prerequisites

Use a CUDA-capable GPU, an installed conda, and the `jax0.11.0` environment with this repository's JAX/GPU dependencies. The launchers activate that environment, derive the repository root from their own paths, set `PYTHONPATH`, and run in their script directories. Set `CUDA_VISIBLE_DEVICES` externally to select a free GPU.

These runs require the gPEPS environment-scale fix: renormalization scales from compressed environments must be retained in Metropolis ratios and local-energy normalization.

## Commands

From the repository root:

```bash
export CUDA_VISIBLE_DEVICES=0
bash tensormc/projects/01_2503.20566v3_lgt/fig2_ZN/sub_reproduce
bash tensormc/projects/01_2503.20566v3_lgt/fig3_oddZ2/gs/sub_reproduce_g0.8
bash tensormc/projects/01_2503.20566v3_lgt/fig3_oddZ2/gs/sub_reproduce_g0.4
bash tensormc/projects/01_2503.20566v3_lgt/fig4_bosonZ2/sub_reproduce_D2
bash tensormc/projects/01_2503.20566v3_lgt/fig4_bosonZ2/sub_reproduce_D3
bash tensormc/projects/01_2503.20566v3_lgt/fig4_bosonZ2/sub_reproduce_D4
```

The physical and numerical CLI parameters follow the website launchers, with portable conda and repository setup and external GPU selection. Replace GPU 0 in the command example with a free device. The Fig3 `g=0.4` run uses the same website hyperparameters as the `g=0.8` run, with only `g` changed. The Fig4 reproduction commands run the website's 4x4, `M=8`, sampled configurations and write `run.out.4x4.D*` beside the launchers.

## Outputs and results

The completed Fig2, Fig3, and website Fig4 runs reached 2000/2000 steps. `run.out`, `run.out.g0.4`, `run.out.g0.8`, or `run.out.4x4.D*` is written beside its launcher; detailed values are in the generated `log*/avg.out`. Tail-300 energies below are arithmetic means of energy column 3 over steps 1700–1999.

| Run | Status | Tail-300 energy | Reference | Comparison |
| --- | --- | ---: | ---: | ---: |
| Fig2 Z3 4x4, D=2 | complete | -5.344362835588 | ED -5.344403283780 | +0.000040448192 |
| Fig3 odd-Z2 6x6, g=0.8, D=2 | complete | 28.623410198024 | ED 28.62262 | +0.000790198024 |
| Fig3 odd-Z2 6x6, g=0.4, D=2 | complete | -6.548775558999869 | ED -6.549025 | +0.000249441000131 |
| Fig4 boson-Z2 website 4x4, D=2 | complete | -10.832104376771 | — | — |
| Fig4 boson-Z2 website 4x4, D=3 | complete | -10.839521687391 | — | — |
| Fig4 boson-Z2 website 4x4, D=4 | complete | -10.840594387267 | — | — |

### Supplementary Fig4 3x3 exact benchmarks

These completed exact-sampling checks are supplementary benchmarks rather than website reproductions. Run them with `sub_benchmark_3x3_D2`, `sub_benchmark_3x3_D3`, and `sub_benchmark_3x3_D4`; they write `run.out.D*` beside the scripts.

| Run | Tail-300 energy | Reference | Comparison |
| --- | ---: | ---: | ---: |
| Fig4 boson-Z2 3x3, D=2 | -4.236335185455 | ED -4.236421545549 | +0.000086360094 |
| Fig4 boson-Z2 3x3, D=3 | -4.236421378060 | ED -4.236421545549 | +0.000000167489 |
| Fig4 boson-Z2 3x3, D=4 | -4.236421555296 | ED -4.236421545549 | -0.000000009747 |

The supplementary 3x3 total-energy reference is nine times the per-site value `-0.470713505061` in `e_ref`.

# Reproducing project 02

## Fig. 4 Hubbard model

These launchers reconstruct the website runs; the original launchers were not recovered. The selected scope is the 4x4 half-filled Hubbard model at `U=8`, bond dimensions `D=10,12,14`, and the plotted metric `(E-E0)/16`, with `E0=-6.8084144664` from exact diagonalization.

The website matrix supplies `model=Fermi`, `Mu=Md=-1`, `exact=0`, `f=4`, `Nb=4096` for D=10,12, `Nb=8192` for D=14, `SR=8`, `reg=.001`, `stps=8000`, `dt=.1`, double precision, and uniform-product restart. Unrecoverable choices use reconstruction defaults `col=1`, `biter=6`, `Ns=1`, `burn=0`, `pburn=40`, `qr=chol`, `RK=1`, `seed=1`, `verbose=1`, and `save=100`; save cadence does not affect the figure physics.

Run `sub_reproduce_D10`, `sub_reproduce_D12`, and `sub_reproduce_D14` in `tensormc/projects/02_2506.20106v3_fpeps/fig4_hubbard/`. They require an external `CUDA_VISIBLE_DEVICES` and write `run.out.D*`. D=10, D=12, and D=14 completed 8000/8000 steps with final sampled energies `-6.8081059674`, `-6.8072751735`, and `-6.8081854045`, respectively.

# Reproducing project 03

## Procedure

Use the `jax0.11.0` conda environment, select GPUs externally, and run each ground state before its dependent dynamics launcher. The portable `sub_reproduce*` launchers preserve the corresponding physical and numerical CLI parameters except for explicitly resolved website ambiguities and the release spelling `--biter`. All release calculations use double precision.

The reproduced website scope is Fig. 2, Fig. 3, Fig. 4 at 4x4 only, Fig. 5 at 4x4, Fig. 6 at 5x5, and Fig. 7 from the bundled `T=0.4` checkpoint. Fig. 4 uses `J=g=0.1`, `D=3`, and `p_dim=2`. Fig. 5 uses 4000 ground-state steps.

## Results

| Run | Completion | Final energy |
| --- | ---: | ---: |
| Fig2 Chern GS, 6x6 D=4 | 10000/10000 | -59.8973516861 +/- 0.0006014275 |
| Fig2 Chern dynamics | 1000/1000 | -58.9467474455 +/- 0.0071412088 |
| Fig3 Z2 LGT GS, 6x6 D=2 | 2000/2000 | -38.5369584723 +/- 0.0003930175 |
| Fig3 Z2 LGT dynamics | 150/150 | -34.6378790417 +/- 0.0031026852 |
| Fig4 Ising LGT GS, 4x4 D=3 | 2000/2000 | -25.2087117199 +/- 0.0003171981 |
| Fig4 Ising LGT dynamics | 1200/1200 | -21.0865605225 +/- 0.0343498322 |
| Fig5 FQHE GS, 4x4 M=2 D=4 | 4000/4000 | -4.9110683084 |
| Fig5 FQHE dynamics | 1001/1001 | -4.3418864402 +/- 0.0015390267 |
| Fig6 superfluid-drag GS, 5x5 D=4 | 3000/3000 | -17.6686603812 +/- 0.0003716802 |
| Fig6 superfluid-drag dynamics | 200/200 | -17.4003786602 +/- 0.0036762170 |

Fig. 6 requires the short-lattice scan fix in `peps.batch`: front/end boundaries are clamped and empty bulk scans are skipped.

Fig. 7 requires the `batch_ising` compressed-environment scale fix. The corrected run produced usable data through step 227 (`T=2.67`); its initial energy `-76.0828621083 +/- 0.0269628574` is consistent with the exact conserved value `-76.1095`. Its final retained energy is `-75.3254999216 +/- 0.0300684288`. The later NaN does not affect the required reproduction window, so this run is accepted as complete.

# Reproducing project 04

The Fig. 2a D=4 and D=8 ground states are complete; their proven launchers are `fig2a_gs/sub_reproduce_D4` and `fig2a_gs/sub_reproduce_D8`. The Fig. 4 edge-motion pinned ground states at D=8, D=10, and D=12 are complete; their D-sweep launcher is `fig4_edge_motion/gs/sub_reproduce_D8_D10_D12`. The D=12 run completed 6000/6000 steps with final sampled energy `-59.4068372063`; because checkpoints are saved every ten steps, the latest checkpoint is `k5990`. It was copied to `gs_D12.wf` with SHA-256 `44760ea69e98e6f2e62ba63693b530e02388d1cd36adbdbe0b59b9ad0981dadb`.

The website D=12, `Nb=2048` edge dynamics used `fig4_edge_motion/dynamics/sub_reproduce_D12_nb2048_2gpu`, which writes `run.out.D12.nb2048.2gpu`. Select two GPUs externally and provide the ground-state checkpoint before launching. The reproduction is accepted for the required window through `T=3`, not as a completed full trajectory. Through `T=3` it compares closely to the original `Nb=1024` trajectory: energy RMSE `0.03846`, density RMSE `0.00434`, and spin RMSE `0.01196`; energy drift is `+0.5812`, versus the original `+0.6166`. The run continued through step 608 (`T=6.08`) before stopping during the next RK stage. A separate one-GPU attempt failed with GPU memory exhaustion.

# Reproducing projects 05 and 06

Project 05 Fig. S33 can be reproduced with `figS33/sub_reproduce_D8_D10_D12`, which launches the website D=8, D=10, and D=12 runs. Project 06 Fig. 3 uses `fig3/sub_reproduce_5x5` and `fig3/sub_reproduce_10x10`; each launches the `ds=0` and `ds=1` website runs. Set `GPUS` or `CUDA_VISIBLE_DEVICES` to three comma-separated free devices for Project 05 and two for Project 06. These portable launchers preserve the physical and numerical parameters and output names of the successful `launch_*` files; legacy `mix` filenames are retained for compatibility, but all calculations use double precision.

# Reproducing project 07

Project 07 is located at `tensormc/projects/07_2607.05178v1_longrange/`. Run p-tVMC first, then the two tVMC sample budgets:

```bash
CUDA_VISIBLE_DEVICES=0 CONDA_ENV=jax0.11.0 \
  bash tensormc/projects/07_2607.05178v1_longrange/fig2_dipolarXZ/ptvmc/sub_reproduce
CUDA_VISIBLE_DEVICES=0 CONDA_ENV=jax0.11.0 NS_CASES=11 \
  bash tensormc/projects/07_2607.05178v1_longrange/fig2_dipolarXZ/tvmc/sub_reproduce
CUDA_VISIBLE_DEVICES=0 CONDA_ENV=jax0.11.0 NS_CASES=21 \
  bash tensormc/projects/07_2607.05178v1_longrange/fig2_dipolarXZ/tvmc/sub_reproduce
```

The p-tVMC run completed 1000/1000 steps with final infidelity approximately `1.49e-6` and staged `wfs/rydberg_4x4_D4_T0.02_AFM.npz`. After the `batch_ising` scale fix, both tVMC runs completed 500/500 steps: the final energies were `10.8375089540 +/- 0.0329075779` for `Ns=11` and `10.9211362873 +/- 0.0307027845` for `Ns=21`.

## Release validation

The release cleanup was checked on 2026-12-03 in the `jax0.11.0` environment:

- All 27 unit tests passed on CPU.
- `python -m compileall -q tensormc` passed.
- All 108 remaining Bash scripts passed `bash -n`.
- The 49 modified launchers were compared with saved copies by capturing, rather than executing, their Python commands. All 59 captured invocations retained their physical and numerical arguments after removing deprecated precision flags, and their current argument parsers accepted them.
- The free-fermion exact solver imported the release package from an unrelated working directory and returned bit-identical energies for all four models.
- The strict MkDocs build and the manuscript's BibTeX plus three final LaTeX passes passed. The manuscript had no unresolved references, citations, overfull boxes, or BibTeX warnings.

The historical reproduction results above were retained; no expensive VMC calculations were rerun during cleanup.
The CPU and launcher checks do not replace multi-GPU validation.
