#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU3="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"
LOGDIR="$REPO/exp_d/d4_4/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU3"

echo "=== [D4.4 Arm A GPU3] Pretrain 12K steps (init=D2 E38-B, Relation Representation) ==="
"$PY" -u exp_d/d4_4/pretrain.py \
  --variant d44_arm_a \
  --seed 42 \
  --storage-device cuda:0 \
  --total-steps 12000 \
  --eval-every 2000 \
  --log-every 200 \
  --lambda-rel-geom 0.50 \
  --rel-geom-warmup-steps 500

echo "=== [D4.4 Arm A GPU3] PRETRAIN + CHUNK EXPORT DONE ==="
touch "$LOGDIR/d44_arm_a_pretrain.done"
