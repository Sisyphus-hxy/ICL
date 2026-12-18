#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"
EGL_ID=3
LOGDIR="$REPO/exp_d/d5/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5 GPU3] 1/3: d5_e38b Combination (20K + N=1000 + 120-ep physics) ==="
"$PY" -u exp_d/d5/train_policy.py --variant d5_e38b --benchmark combination --seed 42 --micro-batch-size 256 --skip-parity
"$PY" -u exp_d/d5/eval_cl.py --role eval --variant d5_e38b --benchmark combination --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
"$PY" -u exp_d/d5/eval_wp_breakdown.py --role eval --model d5_e38b --egl-id "$EGL_ID" --workers 10
touch "$LOGDIR/d5_e38b_combo.done"

echo "=== [D5 GPU3] 2/3: d5_relation Combination (20K + N=1000 + 120-ep physics) ==="
"$PY" -u exp_d/d5/train_policy.py --variant d5_relation --benchmark combination --seed 42 --micro-batch-size 256 --skip-parity
"$PY" -u exp_d/d5/eval_cl.py --role eval --variant d5_relation --benchmark combination --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
"$PY" -u exp_d/d5/eval_wp_breakdown.py --role eval --model d5_relation --egl-id "$EGL_ID" --workers 10
touch "$LOGDIR/d5_relation_combo.done"

echo "=== [D5 GPU3] 3/3: d5_e38b Goal Chain (32,178 + N=1000) ==="
"$PY" -u exp_d/d5/train_policy.py --variant d5_e38b --benchmark chain --seed 42 --micro-batch-size 128 --skip-parity
"$PY" -u exp_d/d5/eval_cl.py --role eval --variant d5_e38b --benchmark chain --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
touch "$LOGDIR/d5_e38b_chain.done"

echo "=== [D5 GPU3] ALL ASSIGNED JOBS DONE ==="
touch "$LOGDIR/gpu3_all.done"
