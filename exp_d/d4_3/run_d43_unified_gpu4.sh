#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
LOGDIR="$REPO/exp_d/d4_3/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU4"

echo "=== [D4.3-Unified GPU4] Step 1/5: Pretrain 12K steps (init=D2 E38-B, Sharp Top-3 + consistent corr_in_rel=True) ==="
"$PY" -u exp_d/d4_3/pretrain.py \
  --variant d43_unified \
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
  --corr-top-m 3

echo "=== [D4.3-Unified GPU4] Step 2/5: Representation & Kinematic Probes ==="
"$PY" -u exp_d/d4_3/eval_repr.py --arms d43_unified --seed 42

echo "=== [D4.3-Unified GPU4] Step 3/5: Oracle vs DINO vs Fixed Diagnostics ==="
"$PY" -u exp_d/d4_3/eval_oracle_diag.py --arm d43_unified --seed 42 --max-clips 512

echo "=== [D4.3-Unified GPU4] PRETRAIN + OFFLINE EVAL ALL DONE ==="
touch "$LOGDIR/d43_unified_pretrain.done"
