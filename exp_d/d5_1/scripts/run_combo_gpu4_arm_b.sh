#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
EGL_ID=4
LOGDIR="$REPO/exp_d/d5_1/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d51_g4"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5.1 GPU4] Arm B (HighRes Skip Only) Combination: Train 20K + N=1000 + 120-ep Physics ==="
"$PY" -u exp_d/d5_1/train_policy.py --arm arm_b --benchmark combination --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_1/eval_cl.py --role eval --arm arm_b --benchmark combination --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
"$PY" -u exp_d/d5_1/eval_wp_breakdown.py --role eval --model arm_b --egl-id "$EGL_ID" --workers 10
touch "$LOGDIR/arm_b_combo.done"
echo "=== [D5.1 GPU4] Arm B Combination DONE ==="
