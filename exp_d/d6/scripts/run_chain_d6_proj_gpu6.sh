#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU6="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
LOGDIR="$REPO/exp_d/d6/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d6"
export CUDA_VISIBLE_DEVICES="$GPU6"

echo "=== [D6 Arm A: d6_proj GPU6] Step 1/2: Goal Chain 5% S5 37.54M Policy (32,178 steps) ===" | tee "$LOGDIR/chain_d6_proj.log"
"$PY" -u exp_d/d6/train_policy.py --variant d6_proj --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/chain_d6_proj.log"

echo "=== [D6 Arm A: d6_proj GPU6] Step 2/2: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee -a "$LOGDIR/chain_d6_proj.log"
"$PY" -u exp_d/d6/eval_cl.py --role run --variant d6_proj --benchmark chain --seed 42 --egl-id 6 --workers 16 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_d6_proj.log"

echo "=== [D6 Arm A: d6_proj GPU6] GOAL CHAIN DONE ===" | tee -a "$LOGDIR/chain_d6_proj.log"
touch "$LOGDIR/chain_d6_proj.done"
