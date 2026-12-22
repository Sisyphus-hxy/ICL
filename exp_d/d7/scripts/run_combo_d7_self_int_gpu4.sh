#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
LOGDIR="$REPO/exp_d/d7/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d7"
export CUDA_VISIBLE_DEVICES="$GPU4"

echo "=== [D7 Arm A: d7_self_int GPU4] Step 1/3: Combination 5% S5 37.54M Policy (20K steps) ===" | tee "$LOGDIR/combo_d7_self_int.log"
"$PY" -u exp_d/d7/train_policy.py --variant d7_self_int --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_d7_self_int.log"

echo "=== [D7 Arm A: d7_self_int GPU4] Step 2/3: Combination MuJoCo N=1,000 + CF + NoDemo (EGL=4) ===" | tee -a "$LOGDIR/combo_d7_self_int.log"
"$PY" -u exp_d/d7/eval_cl.py --role run --variant d7_self_int --benchmark combination --seed 42 --egl-id 4 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_d7_self_int.log"

echo "=== [D7 Arm A: d7_self_int GPU4] Step 3/3: Combination 120-Ep Stratified WP Breakdown (EGL=4) ===" | tee -a "$LOGDIR/combo_d7_self_int.log"
"$PY" -u exp_d/d7/eval_wp_breakdown.py --role run --model d7_self_int --egl-id 4 --workers 10 2>&1 | tee -a "$LOGDIR/combo_d7_self_int.log"

echo "=== [D7 Arm A: d7_self_int GPU4] COMBINATION + WP DONE ===" | tee -a "$LOGDIR/combo_d7_self_int.log"
touch "$LOGDIR/combo_d7_self_int.done"
