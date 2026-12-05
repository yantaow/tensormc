# Installation

TensorMC uses Python 3.12 with JAX.
GPU execution needs a CUDA-capable JAX build; CPU works for small batch size and testing.

## From GitHub

TensorMC is installed from a clone of the GitHub repository, which includes the library
together with the paper-reproduction projects and examples:

```bash
git clone https://github.com/yantaow/tensormc.git
```

Then set up the environment:

```bash
conda create -n jax python=3.12.13   # Python 3.12
conda activate jax   # or your conda environment with jax
pip install --upgrade "jax[cuda12]==0.11.0"   # or plain "jax" for CPU-only
pip install numpy==2.5.2 scipy==1.18.0 parse==1.22.1
```

!!! note "jax version"

    Use **jax >= 0.10.0** for better performance. Note that jax >= 0.10.0 requires
    **CUDA >= 12.8** (the bundled `[cuda12]` wheels ship it; a system CUDA install must be
    at least 12.8).

The package is imported by adding the repository root to `PYTHONPATH`:

```bash
export PYTHONPATH=$PYTHONPATH:/path/to/tensormc
```

## Running on GPU

The `[cuda12]` extra of `pip install "jax[cuda12]"` ships a complete CUDA runtime *inside* the
environment (under `site-packages/nvidia/`: cuBLAS, cuSOLVER, cuSPARSE, cuDNN, NCCL, `ptxas`, …).

Recommended XLA memory settings for long-running jobs:

```bash
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

If a **system CUDA** installation is used instead of the bundled `[cuda12]` wheels, set `$CUDA_HOME`
and `$LD_LIBRARY_PATH` properly (`export
LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CUDA_HOME/lib64:$CUDA_HOME/extras/CUPTI/lib64`).

## Notes

- **Compilation cache**: JAX compilation can save the JIT-compiled kernels to disk (e.g.
    `jax_cache/`) so later runs reuse them instead of recompiling. Setting a cache directory
    (`jax_compilation_cache_dir` / `JAX_COMPILATION_CACHE_DIR`) enables it; the flags below make
    caching more aggressive (cache every kernel regardless of compile time or size):

    ```python
    os.environ["JAX_COMPILATION_CACHE_DIR"] = os.path.expanduser("jax_cache")
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")
    ```

    Jobs compiling **at the same time** need **each its own** `JAX_COMPILATION_CACHE_DIR` to avoid
    collision.
