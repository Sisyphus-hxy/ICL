#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU0="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
LOGDIR="$REPO/exp_d/d7/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_raw125_chain"
export CUDA_VISIBLE_DEVICES="$GPU0"

echo "=== [Raw 1.25Hz base_1_25hz GPU0] Step 1/2: Goal Chain 5% S5 Policy (32,178 steps) ===" | tee "$LOGDIR/raw125_chain_gpu0.log"
"$PY" -u exp_d/d5_2/run_dense_5hz.py --role train --arm base_1_25hz --benchmark chain --seed 42 2>&1 | tee -a "$LOGDIR/raw125_chain_gpu0.log"
echo "=== [Raw 1.25Hz base_1_25hz GPU0] TRAIN DONE ===" | tee -a "$LOGDIR/raw125_chain_gpu0.log"
touch "$LOGDIR/raw125_chain_train.done"

echo "=== [Raw 1.25Hz base_1_25hz GPU0] Step 2/2: Goal Chain MuJoCo default + counterfactual (EGL=0) ===" | tee -a "$LOGDIR/raw125_chain_gpu0.log"
"$PY" -u exp_d/d5_2/run_dense_5hz.py --role eval --arm base_1_25hz --benchmark chain --seed 42 --protocols default counterfactual --egl-id 0 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/raw125_chain_gpu0.log"
echo "=== [Raw 1.25Hz base_1_25hz GPU0] EVAL (DEFAULT+CF) DONE ===" | tee -a "$LOGDIR/raw125_chain_gpu0.log"
touch "$LOGDIR/raw125_chain_eval_g0.done"
