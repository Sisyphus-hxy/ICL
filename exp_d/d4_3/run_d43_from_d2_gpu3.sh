#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU3="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"
LOGDIR="$REPO/exp_d/d4_3/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU3"

echo "=== [D4.3-FromD2 GPU3] Step 1/3: Pretrain 12K steps from D2 E38-B + D4 Warmup (exact D4.1-Full start!) ==="
"$PY" -u exp_d/d4_3/pretrain.py \
  --variant d43_from_d2 \
  --init-from d2_e38b \
  --seed 42 \
  --storage-device cuda:0 \
  --total-steps 12000 \
  --eval-every 2000 \
  --log-every 200 \
  --corr-temp 0.04 \
  --corr-null-sim 0.25 \
  --corr-detrend-alpha 0.35 \
  --corr-spatial-prior 0.12 \
  --corr-top-m 3 \
  --no-corr-in-rel

echo "=== [D4.3-FromD2 GPU3] Step 2/3: Representation & Kinematic Probes ==="
"$PY" -u exp_d/d4_3/eval_repr.py --arms d43_from_d2 --seed 42

echo "=== [D4.3-FromD2 GPU3] Step 3/3: Oracle vs DINO vs Fixed Diagnostics ==="
"$PY" -u exp_d/d4_3/eval_oracle_diag.py --arm d43_from_d2 --seed 42 --max-clips 512

echo "=== [D4.3-FromD2 GPU3] PRETRAIN + OFFLINE EVAL ALL DONE ==="
touch "$LOGDIR/d43_from_d2_pretrain.done"
