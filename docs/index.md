# TensorMC

![TensorMC logo](assets/tensormc-logo.svg){ align=right width="140" }

**TensorMC** is a python tensor network Monte Carlo library for the ground states and
time evolution of strongly-correlated lattice models. It combines tensor network
states (TNS), particularly projected entangled pair states (PEPS), with variational Monte Carlo (VMC) sampling, runs on GPU through JAX
(`jit`, `vmap`, sharding), and ships with a set of paper-reproduction projects — each cross-checked
against an independent exact benchmark, which provide the learning material and context for AI agents.

---

## What TensorMC does

- **Variational ground states** of 2D lattice Hamiltonians via PEPS + Monte Carlo
  sampling and stochastic reconfiguration (natural-gradient) optimization.
- **Real-time and imaginary-time evolution** (tVMC) for quench dynamics and
  ground-state optimization.
- **Bosonic, fermionic, and gauge-invariant** ansatzes under one API.

## Ansatzes

| Module | Ansatz |
|---|---|
| `networks/mps`   | matrix product states |
| `networks/peps`  | dense (bosonic) PEPS |
| `networks/fpeps` | fermionic PEPS (Z2 charged, swap gates) |
| `networks/gpeps` | gauge-invariant PEPS for Abelian lattice gauge theory |

## Key features

- **GPU-native**: functions are `jax.jit`-compiled; multi-GPU via `mesh`/`shard`.
- **Batched sampling**: configurations are drawn in batched tensors, so Monte Carlo
  sampling runs many chains in parallel on the GPU.
- **Paper-reproduction projects**: each published figure ships with its `run.py`,
  launcher, and an independent exact benchmark — see [Projects](projects/index.md).

## Repository map

```
tensormc/
├── src/            core: vmc.py, sr.py, models.py, propagator.py, linalg.py, jax_custom.py
├── networks/       ansatzes: mps/, peps/, fpeps/, gpeps/
├── misc.py         host-side helpers (I/O, parsing, etc.)
├── misc_jax.py     jax utilities
├── examples/       worked examples: spinhalf_chain/ and heisenberg/ (run.py + launcher)
└── projects/       paper reproductions, each with run.py + launcher + exact benchmark
```

## Citation

If you use TensorMC, please cite the accompanying paper,
[arXiv:2612.08627](https://arxiv.org/abs/2612.08627), the performance paper
[arXiv:2612.36677](https://arxiv.org/abs/2612.36677) for the GPU performance techniques and
benchmarks, and the paper reproduced by any project you use (see [Projects](projects/index.md)):

```bibtex
@article{wu2026tensormc,
  title         = {TensorMC: a Python library for tensor network calculations with Monte Carlo methods},
  author        = {Wu, Yantao},
  year          = {2026},
  eprint        = {2612.08627},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.08627}
}

@article{chen2026gpu,
  title         = {GPU Infrastructure for Variational Monte Carlo of Tensor Network States},
  author        = {Chen, Jia-Lin and Hu, Jiahang and Yu, Jiajun and Xiang, Tao and Wu, Yantao},
  year          = {2026},
  eprint        = {2612.36677},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.36677}
}
```

## License

TensorMC is released under the
[GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0.html)
(GPLv3). See `LICENSE` in the repository root for the full text.
