#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU6="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
LOGDIR="$REPO/exp_d/d4_3/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU6"

echo "=== [D4.3-DINO-Vis GPU6] Step 1/3: Pretrain 12K steps (init=D4.1-Full, storage=cuda:0) ==="
"$PY" -u exp_d/d4_3/pretrain.py \
  --variant d43_dino_vis \
  --seed 42 \
  --storage-device cuda:0 \
  --total-steps 12000 \
  --eval-every 2000 \
  --log-every 200

echo "=== [D4.3-DINO-Vis GPU6] Step 2/3: Representation & Kinematic Probes ==="
"$PY" -u exp_d/d4_3/eval_repr.py --arms d43_dino_vis --seed 42

echo "=== [D4.3-DINO-Vis GPU6] Step 3/3: Oracle vs DINO vs Fixed Diagnostics ==="
"$PY" -u exp_d/d4_3/eval_oracle_diag.py --arm d43_dino_vis --seed 42 --max-clips 512

echo "=== [D4.3-DINO-Vis GPU6] PRETRAIN + OFFLINE EVAL ALL DONE ==="
touch "$LOGDIR/d43_dino_vis_pretrain.done"
