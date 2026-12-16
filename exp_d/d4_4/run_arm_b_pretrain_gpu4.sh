#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
LOGDIR="$REPO/exp_d/d4_4/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU4"

echo "=== [D4.4 Arm B GPU4] Pretrain 12K steps (init=D2 E38-B, Relation-Conditioned Reuse) ==="
"$PY" -u exp_d/d4_4/pretrain.py \
  --variant d44_arm_b \
  --seed 42 \
  --storage-device cuda:0 \
  --total-steps 12000 \
  --eval-every 2000 \
  --log-every 200 \
  --lambda-rel-geom 0.50 \
  --rel-geom-warmup-steps 500 \
  --w-rel-donor-aux 0.20 \
  --adapter-rank 16 \
  --adapter-passthrough 0.15

echo "=== [D4.4 Arm B GPU4] PRETRAIN + CHUNK EXPORT DONE ==="
touch "$LOGDIR/d44_arm_b_pretrain.done"
