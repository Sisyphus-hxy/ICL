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

echo "=== [D4.3-Unified GPU4] Step 1/2: Goal Chain 5% S5 37.54M Policy (32,178 steps) ==="
"$PY" -u exp_d/d4_3/train_policy.py --variant d43_unified --benchmark chain --seed 42 --skip-parity

echo "=== [D4.3-Unified GPU4] Step 2/2: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=4) ==="
"$PY" -u exp_d/d4_3/eval_cl.py --role eval --variant d43_unified --benchmark chain --seed 42 --egl-id 4 --workers 20 --shard-size 25

echo "=== [D4.3-Unified GPU4] GOAL CHAIN POLICY + CL EVAL ALL DONE ==="
touch "$LOGDIR/d43_unified_chain.done"
