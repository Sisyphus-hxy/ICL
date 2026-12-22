#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU5="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
LOGDIR="$REPO/exp_d/d7_b/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d7b_gpu5"
export CUDA_VISIBLE_DEVICES="$GPU5"

ARM="d7b_32_compact"

if [ ! -f "$LOGDIR/pretrain_${ARM}.done" ]; then
  echo "=== [D7.B GPU5] Pretrain ${ARM} (32f, 1x32, 0.5x tok) 4K->16K (--gpu-resident) + Export ===" | tee "$LOGDIR/pretrain_${ARM}.log"
  "$PY" -u exp_d/d7_b/pretrain.py \
    --variant "$ARM" \
    --seed 42 \
    --gpu-resident \
    --total-steps 16000 \
    --stop-step 16000 \
    --eval-every 2000 \
    --log-every 200 2>&1 | tee -a "$LOGDIR/pretrain_${ARM}.log"
fi

if [ ! -f "$LOGDIR/combo_${ARM}.done" ]; then
  echo "=== [D7.B GPU5] ${ARM}: Combination 5% S5 37.54M Policy (20K steps) ===" | tee "$LOGDIR/combo_${ARM}.log"
  if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/combination/seed42/best.pt" ]; then
    "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
  fi
  echo "=== [D7.B GPU5] ${ARM}: Combination MuJoCo N=1,000 + CF + NoDemo (EGL=5) ===" | tee -a "$LOGDIR/combo_${ARM}.log"
  "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark combination --seed 42 --egl-id 5 --workers 10 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
  touch "$LOGDIR/combo_${ARM}.done"
fi

if [ ! -f "$LOGDIR/chain_${ARM}.done" ]; then
  echo "=== [D7.B GPU5] ${ARM}: Goal Chain 5% S5 37.54M Policy (32,178 steps) ===" | tee "$LOGDIR/chain_${ARM}.log"
  if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/chain/seed42/best.pt" ]; then
    "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
  fi
  echo "=== [D7.B GPU5] ${ARM}: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=5) ===" | tee -a "$LOGDIR/chain_${ARM}.log"
  "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark chain --seed 42 --egl-id 5 --workers 10 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
  touch "$LOGDIR/chain_${ARM}.done"
fi

echo "=== [D7.B GPU5] ${ARM} PRETRAIN + COMBO + CHAIN ALL DONE ==="
