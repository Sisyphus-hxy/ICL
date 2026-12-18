#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU4="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
LOGDIR="$REPO/exp_d/d6/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d6"
export CUDA_VISIBLE_DEVICES="$GPU4"

echo "=== [D6 Arm A: d6_proj GPU4] Step 1/3: Combination 5% S5 37.54M Policy (20K steps) ===" | tee "$LOGDIR/combo_d6_proj.log"
"$PY" -u exp_d/d6/train_policy.py --variant d6_proj --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_d6_proj.log"

echo "=== [D6 Arm A: d6_proj GPU4] Step 2/3: Combination MuJoCo N=1,000 + CF + NoDemo (EGL=4) ===" | tee -a "$LOGDIR/combo_d6_proj.log"
"$PY" -u exp_d/d6/eval_cl.py --role run --variant d6_proj --benchmark combination --seed 42 --egl-id 4 --workers 16 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_d6_proj.log"

echo "=== [D6 Arm A: d6_proj GPU4] Step 3/3: Combination 120-Ep Stratified WP Breakdown (EGL=4) ===" | tee -a "$LOGDIR/combo_d6_proj.log"
"$PY" -u exp_d/d6/eval_wp_breakdown.py --role run --model d6_proj --egl-id 4 --workers 10 2>&1 | tee -a "$LOGDIR/combo_d6_proj.log"

echo "=== [D6 Arm A: d6_proj GPU4] COMBINATION + WP DONE ===" | tee -a "$LOGDIR/combo_d6_proj.log"
touch "$LOGDIR/combo_d6_proj.done"
