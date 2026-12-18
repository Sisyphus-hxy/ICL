#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU5="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
LOGDIR="$REPO/exp_d/d6/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU5"

echo "=== [D6 Arm B: d6_norm GPU5] Pretrain 4K->16K (Norm-Matched Reuse) ===" | tee "$LOGDIR/pretrain_d6_norm.log"
"$PY" -u exp_d/d6/pretrain.py \
  --variant d6_norm \
  --seed 42 \
  --gpu-resident \
  --total-steps 16000 \
  --stop-step 16000 \
  --eval-every 2000 \
  --log-every 200 2>&1 | tee -a "$LOGDIR/pretrain_d6_norm.log"

echo "=== [D6 Arm B: d6_norm GPU5] PRETRAIN + CHUNK EXPORT DONE ===" | tee -a "$LOGDIR/pretrain_d6_norm.log"
touch "$LOGDIR/pretrain_d6_norm.done"
