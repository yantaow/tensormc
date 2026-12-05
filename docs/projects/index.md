# Projects — Overview

Each project under `tensormc/projects/` reproduces figures from a published paper. Every
project folder is self-contained — a `run.py`, a launcher, and an
independent exact benchmark. The pages below are organized one
per `fig**` folder, and each gives the model Hamiltonian, the run setup, and the result
figure.

The projects serve three purposes: (1) scientific reproducibility and validation; (2)
helping users understand the code; and (3) helping AI agents understand the code in
connection with the papers, so that other projects can be developed through agentic coding.

## Papers

| Project | Topic | arXiv | Ansatz |
|---|---|---|---|
| `01_..._lgt` | ZN lattice gauge theory | [2503.20566v3](https://arxiv.org/abs/2503.20566v3) | `gpeps` |
| `02_..._fpeps` | Fermionic PEPS VMC | [2506.20106v3](https://arxiv.org/abs/2506.20106v3) | `fpeps` |
| `03_..._tvmc` | Time-dependent VMC | [2512.06768v5](https://arxiv.org/abs/2512.06768v5) | `fpeps`/`gpeps`/`peps` |
| `04_..._trihubbard` | Triangular-lattice Hubbard | [2608.02727v1](https://arxiv.org/abs/2608.02727v1) | `fpeps` |
| `05_..._hubbard` | Square-lattice Hubbard | [2507.02644v2](https://arxiv.org/abs/2507.02644v2) | `fpeps` |
| `06_..._ds` | Column update | [2601.20608v1](https://arxiv.org/abs/2601.20608v1) | `peps` |
| `07_..._longrange` | Long-range systems | [2607.05178v1](https://arxiv.org/abs/2607.05178v1) | `peps` |

## Figure index

- **ZN LGT** ([2503.20566v3](https://arxiv.org/abs/2503.20566v3)):
  [fig2 pure ZN](01_fig2_ZN.md) ·
  [fig3 odd Z2](01_fig3_oddZ2.md) ·
  [fig4 Z2 + bosons](01_fig4_bosonZ2.md)
- **Fermionic PEPS** ([2506.20106v3](https://arxiv.org/abs/2506.20106v3)):
  fig2 Free fermion
  ([Insulator](02_fig2_free_insulator.md) ·
  [Dirac](02_fig2_free_dirac.md) ·
  [Chern](02_fig2_free_chern.md) ·
  [Fermi](02_fig2_free_fermi.md)) ·
  [fig4 Hubbard](02_fig4_hubbard.md)
- **tVMC** ([2512.06768v5](https://arxiv.org/abs/2512.06768v5)):
  [fig2 Chern](03_fig2_chern.md) ·
  [fig3 Z2 LGT](03_fig3_Z2Lgt.md) ·
  [fig4 Ising LGT](03_fig4_isingLgt.md) ·
  [fig5 FQHE](03_fig5_fqhe.md) ·
  [fig6 SF drag](03_fig6_sf_drag.md) ·
  [fig7 Ising quench](03_fig7_ising_gq.md)
- **Triangular Hubbard** ([2608.02727v1](https://arxiv.org/abs/2608.02727v1)):
  [fig2a GS](04_fig2a_gs.md) ·
  [fig4 edge motion](04_fig4_edge_motion.md)
- **Square Hubbard** ([2507.02644v2](https://arxiv.org/abs/2507.02644v2)):
  [figS33 t–t′ Hubbard](05_figS33.md)
- **Column update** ([2601.20608v1](https://arxiv.org/abs/2601.20608v1)):
  [fig3 Quantum spin glass](06_qsg_gs.md)
- **Long-range systems** ([2607.05178v1](https://arxiv.org/abs/2607.05178v1)):
  [fig2 Rydberg dipolar-XZ](07_fig2_dipolarXZ.md)
