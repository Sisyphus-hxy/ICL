#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU5="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
LOGDIR="$REPO/exp_d/d7/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d7"
export CUDA_VISIBLE_DEVICES="$GPU5"

echo "=== [D7 Arm A: d7_self_int GPU5] Goal Chain Shifted (500 eps, EGL=5) ===" | tee "$LOGDIR/chain_d7_self_int_shifted_gpu5.log"
"$PY" -u exp_d/d7/eval_cl.py --role run --variant d7_self_int --benchmark chain --seed 42 --protocols shifted --egl-id 5 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_d7_self_int_shifted_gpu5.log"
echo "=== [D7 Arm A: d7_self_int GPU5] SHIFTED DONE ===" | tee -a "$LOGDIR/chain_d7_self_int_shifted_gpu5.log"
touch "$LOGDIR/chain_d7_self_int_shifted.done"
