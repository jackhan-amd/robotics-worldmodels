#!/bin/bash
set -euo pipefail
export RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
R="$1"; CASE="$2"
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export HF_HOME="$R/models/huggingface" HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
export TORCH_HOME="$R/models/torch-cache" XDG_CACHE_HOME="$R/cache" MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
export WORLD_BENCH_OUTPUT="$R/outputs/benchmark-${RUN_ID}/${CASE}"
mkdir -p "$WORLD_BENCH_OUTPUT/harness"
for script in bench_common.py benchmark.py bench_gpu.sh bench_cosmos.py bench_cosmos_worker.py; do
 if [ -f "$R/$script" ]; then cp "$R/$script" "$WORLD_BENCH_OUTPUT/harness/"; fi
done
export PATH="$R/envs/base/bin:$PATH"
export PYTHONPATH="$R${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$CASE" = vista* ]]; then export PYTHONPATH="$R/overlays/vista:$PYTHONPATH"; export MIOPEN_FIND_MODE=FAST; fi
if [[ "$CASE" = cosmos-* ]]; then
 export MIOPEN_FIND_MODE=FAST
 export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libstdc++.so.6)"):$R/compat:${LD_LIBRARY_PATH:-}"
 export PATH="$R/envs/cosmos312/bin:$PATH"
fi
hostname
rocm-smi --showuse --showmeminfo vram
if [[ "$CASE" = cosmos-* ]]; then
 python "$R/bench_cosmos.py" "$R" "${CASE#cosmos-}"
else
 python "$R/benchmark.py" "$R" "$CASE"
fi
