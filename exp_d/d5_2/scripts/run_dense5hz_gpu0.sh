#!/usr/bin/env bash
set -euo pipefail

# Equal-5Hz Controlled Study — GPU 0 (RTX A6000 48G, EGL=0) with cuDNN FlashAttention
# Arm 1 (Core 3x2 Matrix): lam_5hz (LAM_Base frozen 5Hz sliding window, 1,472 med tok)

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
EGL_ID=0
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_5hz_g0"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [Dense5Hz GPU0] Exporting lam_base 5Hz cache ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role export --encoder lam_base --benchmark combination

echo "=== [Dense5Hz GPU0] Arm 1: lam_5hz / combination ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role train_and_eval --arm lam_5hz --benchmark combination \
  --seed 42 --micro-batch-size 128 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25 --overwrite

touch "$LOGDIR/dense5hz_gpu0.done"
echo "=== [Dense5Hz GPU0] ALL DONE ==="
