#!/usr/bin/env bash
set -euo pipefail

# Native-5Hz Pipeline — GPU 2 (RTX 6000D 84G, EGL=2)
# 1. Shared Stage-1 Bootstrap (0 -> 4,000)
# 2. Pretrain native5hz_lam (4,000 -> 16,000) + export Combo & Chain 5Hz caches
# 3. Downstream native5hz_lam Combination (20K + H=12 official N=1,000/CF/NoDemo)
# 4. Downstream native5hz_lam Goal Chain (32,178 + H=12 official N=1,000/CF/NoDemo)

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
EGL_ID=2
LOGDIR="$REPO/exp_d/d5_2/outputs/native_5hz/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_n5hz_g2"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [Native5Hz GPU2] 1/4: Shared Stage-1 Bootstrap (0 -> 4,000) ==="
"$PY" -u exp_d/d5_2/native5hz/pretrain.py \
  --stage stage1 --seed 42 --gpu-resident
touch "$LOGDIR/native5hz_stage1.done"

echo "=== [Native5Hz GPU2] 2/4: Pretrain native5hz_lam (4,000 -> 16,000) + Export ==="
"$PY" -u exp_d/d5_2/native5hz/pretrain.py \
  --stage variant --arm native5hz_lam --seed 42 --gpu-resident --export-after
touch "$LOGDIR/native5hz_lam_pretrain.done"

echo "=== [Native5Hz GPU2] 3/4: Downstream native5hz_lam / combination (train + eval H=12) ==="
"$PY" -u exp_d/d5_2/native5hz/run_downstream.py \
  --role train_and_eval --arm native5hz_lam --benchmark combination \
  --seed 42 --micro-batch-size 256 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25
touch "$LOGDIR/native5hz_lam_combo.done"

echo "=== [Native5Hz GPU2] 4/4: Downstream native5hz_lam / chain (train + eval H=12) ==="
"$PY" -u exp_d/d5_2/native5hz/run_downstream.py \
  --role train_and_eval --arm native5hz_lam --benchmark chain \
  --seed 42 --micro-batch-size 128 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25
touch "$LOGDIR/native5hz_lam_chain.done"

echo "=== [Native5Hz GPU2] ALL DONE ==="
