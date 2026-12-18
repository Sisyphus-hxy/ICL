#!/bin/bash
# ContextFlow demo-encoder representation probe — full pipeline.
#
# GPU mapping (see icl/AGENTS.md): nvidia-smi physical 0/1 are the two free
# RTX A6000 cards, addressed as CUDA_VISIBLE_DEVICES 5 and 6 respectively.
#
# Usage: bash contextflow_probe/run_all.sh [ENCODE_GPU] [DECODE_GPU] [STEPS]
set -e
cd "$(dirname "$0")/.."

ENC_GPU="${1:-5}"   # JAX latent extraction -> physical GPU 0 (A6000)
DEC_GPU="${2:-6}"   # torch decoder training -> physical GPU 1 (A6000)
STEPS="${3:-8000}"
PY=ContextFlow/.venv/bin/python
ROOT=contextflow_probe/outputs/demo_repr

export JAX_DEFAULT_MATMUL_PRECISION=float32

echo "=== [1/4] extract demo latents (CUDA_VISIBLE_DEVICES=$ENC_GPU) ==="
CUDA_VISIBLE_DEVICES=$ENC_GPU $PY contextflow_probe/encode_latents.py \
    --out "$ROOT/latents" --batch-size 8

echo "=== [2/4] representation probe (CPU) ==="
$PY contextflow_probe/probe_repr.py --latents "$ROOT/latents" --out "$ROOT/repr"

echo "=== [3/4] action-decoding probe (CUDA_VISIBLE_DEVICES=$DEC_GPU) ==="
CUDA_VISIBLE_DEVICES=$DEC_GPU $PY contextflow_probe/decoder.py \
    --latents "$ROOT/latents" --out "$ROOT/decode" --steps "$STEPS"

echo "=== [4/4] report ==="
$PY contextflow_probe/report.py --root "$ROOT"
