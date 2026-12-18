#!/usr/bin/env bash
set -euo pipefail

# Equal-1.25Hz Base + 5Hz Dual-Stream Study — GPU 6 (RTX PRO 6000 Blackwell 96G, EGL=6)
# Arms:
#   1. base_1_25hz    (Base Q4x4 4-frame mean-pool 1.25Hz, 384 med tok)
#   2. d3_5hz_rawctx  (D3-CellReuse [raw_dino_5hz, z_op_5hz] 1152D, 1,472 med tok)
#   3. d43_5hz_rawctx (D4.3-Unified [raw_dino_5hz, z_op_5hz] 1152D, 1,472 med tok)

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
EGL_ID=6
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_5hz_g6"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [Dense5Hz GPU6] Arm 1: base_1_25hz / combination ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role train_and_eval --arm base_1_25hz --benchmark combination \
  --seed 42 --micro-batch-size 256 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [Dense5Hz GPU6] Arm 2: d3_5hz_rawctx / combination ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role train_and_eval --arm d3_5hz_rawctx --benchmark combination \
  --seed 42 --micro-batch-size 256 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [Dense5Hz GPU6] Arm 3: d43_5hz_rawctx / combination ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role train_and_eval --arm d43_5hz_rawctx --benchmark combination \
  --seed 42 --micro-batch-size 256 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25

touch "$LOGDIR/dense5hz_gpu6.done"
echo "=== [Dense5Hz GPU6] ALL DONE ==="
