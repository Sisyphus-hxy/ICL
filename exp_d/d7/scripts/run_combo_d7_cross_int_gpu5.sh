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

echo "=== [D7 Arm B: d7_cross_int GPU5] Step 1/3: Combination 5% S5 37.54M Policy (20K steps) ===" | tee "$LOGDIR/combo_d7_cross_int.log"
"$PY" -u exp_d/d7/train_policy.py --variant d7_cross_int --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_d7_cross_int.log"

echo "=== [D7 Arm B: d7_cross_int GPU5] Step 2/3: Combination MuJoCo N=1,000 + CF + NoDemo (EGL=5) ===" | tee -a "$LOGDIR/combo_d7_cross_int.log"
"$PY" -u exp_d/d7/eval_cl.py --role run --variant d7_cross_int --benchmark combination --seed 42 --egl-id 5 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_d7_cross_int.log"

echo "=== [D7 Arm B: d7_cross_int GPU5] Step 3/3: Combination 120-Ep Stratified WP Breakdown (EGL=5) ===" | tee -a "$LOGDIR/combo_d7_cross_int.log"
"$PY" -u exp_d/d7/eval_wp_breakdown.py --role run --model d7_cross_int --egl-id 5 --workers 10 2>&1 | tee -a "$LOGDIR/combo_d7_cross_int.log"

echo "=== [D7 Arm B: d7_cross_int GPU5] COMBINATION + WP DONE ===" | tee -a "$LOGDIR/combo_d7_cross_int.log"
touch "$LOGDIR/combo_d7_cross_int.done"
