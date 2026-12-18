#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
EGL_ID=6
LOGDIR="$REPO/exp_d/d5_1/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d51_g6_chain"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5.1 GPU6] Arm C (Demo-Conditioned Local Detail) Goal Chain: Train 32,178 + N=1000 + CF_DFR + NoDemo ==="
"$PY" -u exp_d/d5_1/train_policy.py --arm arm_c --benchmark chain --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_1/eval_cl.py --role eval --arm arm_c --benchmark chain --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
touch "$LOGDIR/arm_c_chain.done"
echo "=== [D5.1 GPU6] Arm C Goal Chain DONE ==="
