#!/usr/bin/env bash
set -euo pipefail

# Native-5Hz Pipeline — GPU 5 (RTX 6000D 84G, EGL=5)
# 1. Wait for Shared Stage-1 Bootstrap (GPU 2)
# 2. Pretrain native5hz_cell_reuse (4,000 -> 16,000) + export Combo & Chain 5Hz caches
# 3. Representation & Encoding Overhead Diagnostics (eval_repr.py for both arms)
# 4. Downstream native5hz_cell_reuse Combination (20K + H=12 official N=1,000/CF/NoDemo)
# 5. Downstream native5hz_cell_reuse Goal Chain (32,178 + H=12 official N=1,000/CF/NoDemo)

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
EGL_ID=5
LOGDIR="$REPO/exp_d/d5_2/outputs/native_5hz/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_n5hz_g5"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

S1_DONE="$LOGDIR/native5hz_stage1.done"
echo "=== [Native5Hz GPU5] Waiting for Shared Stage-1 ($S1_DONE) ==="
while [ ! -f "$S1_DONE" ]; do
  sleep 15
done

echo "=== [Native5Hz GPU5] 2/5: Pretrain native5hz_cell_reuse (4,000 -> 16,000) + Export ==="
"$PY" -u exp_d/d5_2/native5hz/pretrain.py \
  --stage variant --arm native5hz_cell_reuse --seed 42 --gpu-resident --export-after
touch "$LOGDIR/native5hz_cell_reuse_pretrain.done"

LAM_DONE="$LOGDIR/native5hz_lam_pretrain.done"
echo "=== [Native5Hz GPU5] Waiting for native5hz_lam pretrain before eval_repr ($LAM_DONE) ==="
while [ ! -f "$LAM_DONE" ]; do
  sleep 15
done

echo "=== [Native5Hz GPU5] 3/5: Encoder Repr, Frame Dynamics & Encoding Cost Diagnostics ==="
"$PY" -u exp_d/d5_2/native5hz/eval_repr.py --arms native5hz_lam native5hz_cell_reuse --seed 42
touch "$LOGDIR/native5hz_repr.done"

echo "=== [Native5Hz GPU5] 4/5: Downstream native5hz_cell_reuse / combination (train + eval H=12) ==="
"$PY" -u exp_d/d5_2/native5hz/run_downstream.py \
  --role train_and_eval --arm native5hz_cell_reuse --benchmark combination \
  --seed 42 --micro-batch-size 256 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25
touch "$LOGDIR/native5hz_cell_reuse_combo.done"

echo "=== [Native5Hz GPU5] 5/5: Downstream native5hz_cell_reuse / chain (train + eval H=12) ==="
"$PY" -u exp_d/d5_2/native5hz/run_downstream.py \
  --role train_and_eval --arm native5hz_cell_reuse --benchmark chain \
  --seed 42 --micro-batch-size 128 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25
touch "$LOGDIR/native5hz_cell_reuse_chain.done"

echo "=== [Native5Hz GPU5] ALL DONE ==="
