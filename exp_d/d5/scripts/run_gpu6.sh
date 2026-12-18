#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
EGL_ID=6
LOGDIR="$REPO/exp_d/d5/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5 GPU6] 1/2: d5_base Combination (20K + N=1000 + 120-ep physics) ==="
"$PY" -u exp_d/d5/train_policy.py --variant d5_base --benchmark combination --seed 42 --micro-batch-size 128 --skip-parity
"$PY" -u exp_d/d5/eval_cl.py --role eval --variant d5_base --benchmark combination --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
"$PY" -u exp_d/d5/eval_wp_breakdown.py --role eval --model d5_base --egl-id "$EGL_ID" --workers 10
touch "$LOGDIR/d5_base_combo.done"

echo "=== [D5 GPU6] 2/2: d5_base Goal Chain (32,178 + N=1000) ==="
"$PY" -u exp_d/d5/train_policy.py --variant d5_base --benchmark chain --seed 42 --micro-batch-size 64 --skip-parity
"$PY" -u exp_d/d5/eval_cl.py --role eval --variant d5_base --benchmark chain --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
touch "$LOGDIR/d5_base_chain.done"

echo "=== [D5 GPU6] ALL ASSIGNED JOBS DONE ==="
touch "$LOGDIR/gpu6_all.done"
