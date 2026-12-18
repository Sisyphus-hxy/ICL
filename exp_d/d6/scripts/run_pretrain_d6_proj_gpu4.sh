#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
LOGDIR="$REPO/exp_d/d6/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU4"

echo "=== [D6 Arm A: d6_proj GPU4] Pretrain 4K->16K (Conflict-Projected Reuse) ===" | tee "$LOGDIR/pretrain_d6_proj.log"
"$PY" -u exp_d/d6/pretrain.py \
  --variant d6_proj \
  --seed 42 \
  --gpu-resident \
  --total-steps 16000 \
  --stop-step 16000 \
  --eval-every 2000 \
  --log-every 200 2>&1 | tee -a "$LOGDIR/pretrain_d6_proj.log"

echo "=== [D6 Arm A: d6_proj GPU4] PRETRAIN + CHUNK EXPORT DONE ===" | tee -a "$LOGDIR/pretrain_d6_proj.log"
touch "$LOGDIR/pretrain_d6_proj.done"
