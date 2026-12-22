#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU1="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
LOGDIR="$REPO/exp_d/d7/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_raw125_chain_g1"
export CUDA_VISIBLE_DEVICES="$GPU1"

echo "=== [Raw 1.25Hz base_1_25hz GPU1] Goal Chain MuJoCo shifted + no_demo (EGL=1) ===" | tee "$LOGDIR/raw125_chain_gpu1.log"
"$PY" -u exp_d/d5_2/run_dense_5hz.py --role eval --arm base_1_25hz --benchmark chain --seed 42 --protocols shifted no_demo --egl-id 1 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/raw125_chain_gpu1.log"
echo "=== [Raw 1.25Hz base_1_25hz GPU1] EVAL (SHIFTED+NODEMO) DONE ===" | tee -a "$LOGDIR/raw125_chain_gpu1.log"
touch "$LOGDIR/raw125_chain_eval_g1.done"
