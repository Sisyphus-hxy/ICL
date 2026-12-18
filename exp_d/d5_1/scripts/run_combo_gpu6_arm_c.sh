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
export MPLCONFIGDIR="/tmp/mpl_d51_g6"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5.1 GPU6] Arm C (Demo-Conditioned Local Detail) Combination: Train 20K + N=1000 + 120-ep Physics + Ablations ==="
"$PY" -u exp_d/d5_1/train_policy.py --arm arm_c --benchmark combination --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_1/eval_cl.py --role eval --arm arm_c --benchmark combination --seed 42 --egl-id "$EGL_ID" --workers 20 --shard-size 25
"$PY" -u exp_d/d5_1/eval_wp_breakdown.py --role eval --model arm_c --egl-id "$EGL_ID" --workers 10

echo "=== [D5.1 GPU6] Arm C Closed-Loop Ablation 1: disable_local_detail (N=500 paired: def+shf, nq=25) ==="
"$PY" -u exp_d/d5_1/eval_cl.py --role eval --arm arm_c --benchmark combination --seed 42 \
  --eval-root "$REPO/exp_d/d5_1/outputs/eval/arm_c_ablate_no_detail/combination/seed42" \
  --tag d5_1_arm_c_no_detail --protocols default shifted --n-queries 25 \
  --disable-local-detail --egl-id "$EGL_ID" --workers 20 --shard-size 25

echo "=== [D5.1 GPU6] Arm C Closed-Loop Ablation 2: shuffle_local_query=cell (N=500 paired: def+shf, nq=25) ==="
"$PY" -u exp_d/d5_1/eval_cl.py --role eval --arm arm_c --benchmark combination --seed 42 \
  --eval-root "$REPO/exp_d/d5_1/outputs/eval/arm_c_ablate_shuffle_q/combination/seed42" \
  --tag d5_1_arm_c_shuffle_q --protocols default shifted --n-queries 25 \
  --shuffle-local-query cell --egl-id "$EGL_ID" --workers 20 --shard-size 25

touch "$LOGDIR/arm_c_combo.done"
echo "=== [D5.1 GPU6] Arm C Combination DONE ==="
