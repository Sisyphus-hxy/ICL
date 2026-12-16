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

echo "=== [D4.3-Sharp GPU6] Step 1/2: Goal Chain 5% S5 37.54M Policy (32,178 steps) ==="
"$PY" -u exp_d/d4_3/train_policy.py --variant d43_sharp --benchmark chain --seed 42 --skip-parity

echo "=== [D4.3-Sharp GPU6] Step 2/2: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=6) ==="
"$PY" -u exp_d/d4_3/eval_cl.py --role eval --variant d43_sharp --benchmark chain --seed 42 --egl-id 6 --workers 20 --shard-size 25

echo "=== [D4.3-Sharp GPU6] GOAL CHAIN POLICY + CL EVAL ALL DONE ==="
touch "$LOGDIR/d43_sharp_chain.done"
