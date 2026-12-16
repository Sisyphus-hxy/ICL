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

echo "=== [D4.4 Arm B GPU3] Step 1/2: Goal Chain 5% S5 37.54M Policy (32,178 steps) ==="
"$PY" -u exp_d/d4_4/train_policy.py --variant d44_arm_b --benchmark chain --seed 42 --skip-parity

echo "=== [D4.4 Arm B GPU3] Step 2/2: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=3) ==="
"$PY" -u exp_d/d4_4/eval_cl.py --role eval --variant d44_arm_b --benchmark chain --seed 42 --egl-id 3 --workers 20 --shard-size 25

echo "=== [D4.4 Arm B GPU3] GOAL CHAIN DONE ==="
touch "$LOGDIR/d44_arm_b_chain.done"
