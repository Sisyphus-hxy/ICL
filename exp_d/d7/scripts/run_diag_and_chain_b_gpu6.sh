#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU6="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
LOGDIR="$REPO/exp_d/d7/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d7"
export CUDA_VISIBLE_DEVICES="$GPU6"

echo "=== [D7 GPU6] Step 2/4: Full D6.3 Diagnostics + Part 3E Interaction Audit ===" | tee "$LOGDIR/diag_and_chain_gpu6.log"
"$PY" -u exp_d/d7/eval_d63_diag.py --arms d7_self_int d7_cross_int --seed 42 2>&1 | tee -a "$LOGDIR/diag_and_chain_gpu6.log"
touch "$LOGDIR/diag_done"

echo "=== [D7 GPU6] Step 3/4: Arm B (d7_cross_int) Goal Chain 5% S5 Policy (32,178 steps) ===" | tee -a "$LOGDIR/diag_and_chain_gpu6.log"
"$PY" -u exp_d/d7/train_policy.py --variant d7_cross_int --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/diag_and_chain_gpu6.log"

echo "=== [D7 GPU6] Step 4/4: Arm B (d7_cross_int) Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee -a "$LOGDIR/diag_and_chain_gpu6.log"
"$PY" -u exp_d/d7/eval_cl.py --role run --variant d7_cross_int --benchmark chain --seed 42 --egl-id 6 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/diag_and_chain_gpu6.log"

echo "=== [D7 GPU6] DIAG + ARM B CHAIN DONE ===" | tee -a "$LOGDIR/diag_and_chain_gpu6.log"
touch "$LOGDIR/chain_d7_cross_int.done"
