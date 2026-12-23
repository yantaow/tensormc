# TensorMC

**TensorMC** is a JAX-based Python library for tensor network variational Monte Carlo (VMC) of strongly correlated lattice models.
It combines tensor network states, particularly projected entangled-pair states (PEPS), with batched Monte Carlo sampling on GPUs, and supports ground-state optimization and real-time evolution (tVMC).
Bosonic, fermionic, and gauge-invariant ansätze share a common VMC driver.

## Contents

```
tensormc/
├── src/            core: vmc.py, sr.py, models.py, propagator.py, linalg.py, jax_custom.py
├── networks/       ansätze: mps/, peps/, fpeps/, gpeps/
├── examples/       worked examples: spinhalf_chain/ and heisenberg/
└── projects/       paper reproductions, each with run.py, launcher, and an exact benchmark
docs/               documentation website (MkDocs)
paper/              SciPost Physics Codebases manuscript (paper/tensormc.pdf)
tests/              unit tests
```

## Installation

TensorMC is installed from a clone of the GitHub repository, which contains the library
together with the paper-reproduction projects and examples:

```bash
git clone https://github.com/yantaow/tensormc.git
conda create -n jax python=3.12.13
conda activate jax
pip install --upgrade "jax[cuda12]==0.11.0"   # or plain "jax" for CPU-only
pip install numpy==2.5.2 scipy==1.18.0 parse==1.22.1
export PYTHONPATH=$PYTHONPATH:/path/to/tensormc
```

See `docs/installation.md` for GPU and compilation-cache settings.

## Quick start

Each project and example is driven by a `run.py` with an `argparse` interface, for example:

```bash
cd tensormc/examples/spinhalf_chain/gs
python run.py --help
```

The documentation website is at https://yantaow.github.io/tensormc/. It is built from `docs/` with:

```bash
pip install mkdocs-material
mkdocs build --strict
```

## Tests

```bash
python -m unittest discover -s tests
```

## Citation

If you use TensorMC, please cite the accompanying paper, [arXiv:2612.08627](https://arxiv.org/abs/2612.08627), the performance paper [arXiv:2612.36677](https://arxiv.org/abs/2612.36677) for the GPU performance techniques and benchmarks, and the paper reproduced by any project you use, listed in `docs/projects/`:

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

The manuscript source and PDF are in `paper/`.

## Contributing

Contributions are welcome, including bug reports, documentation fixes, new models, and new paper-reproduction projects.

- Report bugs and request features through [GitHub Issues](https://github.com/yantaow/tensormc/issues). Include the command, the full error output, and your JAX, CUDA, and GPU versions.
- For code changes, fork the repository, create a branch, and open a pull request against `main` describing the change and how it was tested.
- Run `python -m compileall -q tensormc` and `python -m unittest discover -s tests` before submitting. For documentation changes, check that `mkdocs build --strict` passes.
- Match the style of the surrounding code; see `docs/developer/` for the code structure and conventions.
- A new project should be self-contained, with its own `run.py`, launcher, and an independent exact benchmark, and a documentation page under `docs/projects/`.
- For larger changes, please open an issue first to discuss the design.

By contributing, you agree that your contributions are licensed under the GNU General Public License v3.0.

## License

TensorMC is released under the GNU General Public License v3.0; see `LICENSE`.
