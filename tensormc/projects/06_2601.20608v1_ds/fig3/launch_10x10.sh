#!/bin/bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../../../.." && pwd)
cd "$SCRIPT_DIR"
GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:?Set GPUS or CUDA_VISIBLE_DEVICES externally}}
IFS=, read -r -a GPU_IDS <<< "$GPUS"
[[ ${#GPU_IDS[@]} -eq 2 ]]
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export CUDA_MALLOC_ASYNC_RELEASE_THRESHOLD=0

launch () {
  local ds=$1; local GPU=$2
  [[ -n "$GPU" && "$GPU" != *,* ]]
  CUDA_VISIBLE_DEVICES=$GPU \
  JAX_COMPILATION_CACHE_DIR="$SCRIPT_DIR/jax_cache_10x10_ds${ds}" \
  nohup python3 -u ./run.py \
    --model QSG --Lx 10 --Ly 10 --g 0.5 --col 2 --SR 8 --Q 0 --reg 0.01 \
    --D 4 --f 3 --biter 6 --Nb 4096 --Ns 1 --burn 0 --pburn 100 --stps 2000 \
    --dt 0.05 --RK 1 --seed 0 --Jseed 0 --ds $ds --save 100 --restart uniformP \
    > "run.out.10x10.D4.f3.ds${ds}" 2>&1 &
  echo "launched 10x10 ds=$ds on GPU $GPU pid $!"
}

launch 0 "${GPU_IDS[0]}"
launch 1 "${GPU_IDS[1]}"
