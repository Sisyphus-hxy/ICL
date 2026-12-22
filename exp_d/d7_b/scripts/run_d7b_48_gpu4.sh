#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
LOGDIR="$REPO/exp_d/d7_b/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d7b_gpu4"
export CUDA_VISIBLE_DEVICES="$GPU4"

ARM="d7b_48"

if [ ! -f "$LOGDIR/pretrain_${ARM}.done" ]; then
  echo "=== [D7.B GPU4] Resuming ${ARM} (48f, 3x32) from step 8000 -> 16000 (--gpu-resident) + Export ===" | tee -a "$LOGDIR/pretrain_${ARM}.log"
  "$PY" -u exp_d/d7_b/pretrain.py \
    --variant "$ARM" \
    --seed 42 \
    --gpu-resident \
    --resume-full \
    --total-steps 16000 \
    --stop-step 16000 \
    --eval-every 2000 \
    --log-every 200 2>&1 | tee -a "$LOGDIR/pretrain_${ARM}.log"
fi

if [ ! -f "$LOGDIR/combo_${ARM}.done" ]; then
  echo "=== [D7.B GPU4] ${ARM}: Combination 5% S5 37.54M Policy (20K steps) ===" | tee "$LOGDIR/combo_${ARM}.log"
  if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/combination/seed42/best.pt" ]; then
    "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
  fi
  echo "=== [D7.B GPU4] ${ARM}: Combination MuJoCo N=1,000 + CF + NoDemo (EGL=4) ===" | tee -a "$LOGDIR/combo_${ARM}.log"
  "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark combination --seed 42 --egl-id 4 --workers 10 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
  touch "$LOGDIR/combo_${ARM}.done"
fi

if [ ! -f "$LOGDIR/chain_${ARM}.done" ]; then
  echo "=== [D7.B GPU4] ${ARM}: Goal Chain 5% S5 37.54M Policy (32,178 steps) ===" | tee "$LOGDIR/chain_${ARM}.log"
  if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/chain/seed42/best.pt" ]; then
    "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
  fi
  echo "=== [D7.B GPU4] ${ARM}: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=4) ===" | tee -a "$LOGDIR/chain_${ARM}.log"
  "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark chain --seed 42 --egl-id 4 --workers 10 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
  touch "$LOGDIR/chain_${ARM}.done"
fi

echo "=== [D7.B GPU4] ${ARM} PRETRAIN + COMBO + CHAIN ALL DONE ==="
