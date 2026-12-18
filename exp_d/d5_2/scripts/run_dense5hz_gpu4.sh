#!/usr/bin/env bash
set -euo pipefail

# Equal-5Hz Controlled Study — GPU 4 (RTX 6000D 84G, EGL=4) with cuDNN FlashAttention
# Arms:
#   1. d3_5hz  (Core 3x2 Matrix: D3-CellReuse frozen 5Hz sliding window, 1,472 med tok)
#   2. d43_5hz (Bonus: D4.3-Unified frozen 5Hz sliding window, 1,472 med tok)

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
EGL_ID=4
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_5hz_g4"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [Dense5Hz GPU4] Arm 1: d3_5hz / combination ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role train_and_eval --arm d3_5hz --benchmark combination \
  --seed 42 --micro-batch-size 256 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25 --overwrite

echo "=== [Dense5Hz GPU4] Arm 2: d43_5hz / combination ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role train_and_eval --arm d43_5hz --benchmark combination \
  --seed 42 --micro-batch-size 256 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25 --overwrite

touch "$LOGDIR/dense5hz_gpu4.done"
echo "=== [Dense5Hz GPU4] ALL DONE ==="
