#!/usr/bin/env bash
set -euo pipefail

# 3x2 Matrix — GPU 6 (RTX PRO 6000 Blackwell 96G): train lam_5hz ONLY (with cuDNN FlashAttention)
# Closed-loop eval is handled on GPU 1 by run_dense5hz_eval_gpu1.sh.

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_5hz_g6_lam"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [Dense5Hz GPU6] Train ONLY: lam_5hz / combination ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role train --arm lam_5hz --benchmark combination \
  --seed 42 --micro-batch-size 256 --overwrite

touch "$LOGDIR/dense5hz_gpu6_lam_train.done"
echo "=== [Dense5Hz GPU6] lam_5hz train DONE ==="
