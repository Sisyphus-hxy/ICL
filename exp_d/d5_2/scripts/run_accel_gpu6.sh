#!/usr/bin/env bash
set -euo pipefail

# Accelerated Worker — GPU 6 (RTX PRO 6000 Blackwell 96G, EGL=6)
# Waits for Native5Hz-LAM pretraining+export (GPU 2), then runs Native5Hz-LAM Goal Chain in parallel with GPU 2 Combination

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
EGL_ID=6
LOGDIR="$REPO/exp_d/d5_2/outputs/native_5hz/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_accel_g6"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

LAM_DONE="$LOGDIR/native5hz_lam_pretrain.done"
echo "=== [Accel GPU6] Waiting for Native5Hz-LAM pretrain+export ($LAM_DONE) ==="
while [ ! -f "$LAM_DONE" ]; do
  sleep 15
done

echo "=== [Accel GPU6] Downstream native5hz_lam / chain (train + eval H=12) ==="
"$PY" -u exp_d/d5_2/native5hz/run_downstream.py \
  --role train_and_eval --arm native5hz_lam --benchmark chain \
  --seed 42 --micro-batch-size 128 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25
touch "$LOGDIR/native5hz_lam_chain.done"

echo "=== [Accel GPU6] ALL DONE ==="
