#!/bin/bash
# 4x4 t-t' Hubbard GS VMC, double precision, col=1.
# model Fermitt: -t NN - t' NNN; U n_up n_dn (conv I); OBC. U=8, t'=-0.2, Mu=Md=7.
# Scale up: D=8,10,12 (minSR SR=8; Np>>Nb=4096). ED total E0=-10.0767562540 (-0.62980/site).
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
cd "$SCRIPT_DIR"
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:?Set GPUS or CUDA_VISIBLE_DEVICES externally}}
IFS=, read -r -a GPU_IDS <<< "$GPUS"
[[ ${#GPU_IDS[@]} -eq 3 ]]
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export CUDA_MALLOC_ASYNC_RELEASE_THRESHOLD=0

launch () {
  local D=$1; local GPU=$2; local SR=$3; local reg=$4
  [[ -n "$GPU" && "$GPU" != *,* ]]
  CUDA_VISIBLE_DEVICES=$GPU \
  JAX_COMPILATION_CACHE_DIR="$SCRIPT_DIR/jax_cache_D${D}_mix" \
  nohup python3 -u ./run.py \
    --model     Fermitt \
    --tp        -0.2  \
    --Lx        4     \
    --Ly        4     \
    --Mu        7     \
    --Md        7     \
    --U         8     \
    --pin_up    0     \
    --pin_down  0     \
    --col       1     \
    --SR        $SR   \
    --Q         0     \
    --reg       $reg  \
    --D         $D    \
    --fL        3     \
    --fR        3     \
    --biter     6     \
    --Nb        4096  \
    --Ns        1     \
    --burn      0     \
    --pburn     40    \
    --stps      8000  \
    --dt        0.05  \
    --RK        1     \
    --seed      0     \
    --save      20    \
    --restart   uniformP  > run.out.D$D.mix 2>&1 &
  echo "launched D=$D (float64) on GPU $GPU (SR=$SR reg=$reg) pid $!"
}

launch 8  "${GPU_IDS[0]}" 8 1e-3
launch 10 "${GPU_IDS[1]}" 8 1e-3
launch 12 "${GPU_IDS[2]}" 8 1e-3
