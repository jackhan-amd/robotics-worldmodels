#!/bin/bash
set -euo pipefail
R="$1"
CASE="$2"
test -O "$R"
export ROCR_VISIBLE_DEVICES=0
export HIP_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HOME="$R/models/huggingface"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
unset HF_TOKEN
export TORCH_HOME="$R/models/torch-cache"
export XDG_CACHE_HOME="$R/cache"
export MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
export PATH="$R/envs/base/bin:$PATH"
export PYTHONUNBUFFERED=1
if [ "$CASE" = vista ]; then export PYTHONPATH="$R/overlays/vista${PYTHONPATH:+:$PYTHONPATH}"; fi
if [ "$CASE" = cosmos ]; then
 export MIOPEN_FIND_MODE=FAST
 export PATH="$R/envs/cosmos312/bin:$PATH"
 if [ "${WORLD_MODEL_GPUS:-1}" = 8 ]; then unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; fi
 export LD_LIBRARY_PATH="$(dirname "$(g++ -print-file-name=libstdc++.so.6)"):$R/compat:${LD_LIBRARY_PATH:-}"
fi
date -u --iso-8601=seconds
hostname
rocm-smi --showuse --showmeminfo vram
python "$R/${CASE}_smoke.py" "$R"
