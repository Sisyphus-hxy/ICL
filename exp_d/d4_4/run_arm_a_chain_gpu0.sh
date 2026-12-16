#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU0="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
LOGDIR="$REPO/exp_d/d4_4/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="$GPU0"

echo "=== [D4.4 Arm A GPU0] Step 1/2: Goal Chain 5% S5 37.54M Policy (32,178 steps) ==="
"$PY" -u exp_d/d4_4/train_policy.py --variant d44_arm_a --benchmark chain --seed 42 --skip-parity

echo "=== [D4.4 Arm A GPU0] Step 2/2: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=0) ==="
"$PY" -u exp_d/d4_4/eval_cl.py --role eval --variant d44_arm_a --benchmark chain --seed 42 --egl-id 0 --workers 20 --shard-size 25

echo "=== [D4.4 Arm A GPU0] GOAL CHAIN DONE ==="
touch "$LOGDIR/d44_arm_a_chain.done"
