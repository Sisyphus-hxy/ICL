#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"
EGL_ID=3
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_g3"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5.2 GPU3] Step 1: Base (Q4x4) Uniform Combo + H=12 Eval ==="
"$PY" -u exp_d/d5_2/train_policy.py --model base_q4 --benchmark combination --sampling uniform --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a --model base_q4 --benchmark combination --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [D5.2 GPU3] Step 2: Base (Q4x4) Uniform Chain + H=12 Eval ==="
"$PY" -u exp_d/d5_2/train_policy.py --model base_q4 --benchmark chain --sampling uniform --seed 42 --micro-batch-size 128
"$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a --model base_q4 --benchmark chain --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [D5.2 GPU3] Step 3: Base (Q4x4) Event-Balanced Combo + H=12 Eval ==="
"$PY" -u exp_d/d5_2/train_policy.py --model base_q4 --benchmark combination --sampling event_balanced --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b --model base_q4 --benchmark combination --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [D5.2 GPU3] Step 4: Base (Q4x4) Event-Balanced Chain + H=12 Eval ==="
"$PY" -u exp_d/d5_2/train_policy.py --model base_q4 --benchmark chain --sampling event_balanced --seed 42 --micro-batch-size 128
"$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b --model base_q4 --benchmark chain --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [D5.2 GPU3] Step 5: D5.1-C Event-Balanced Combo + H=12 Eval ==="
"$PY" -u exp_d/d5_2/train_policy.py --model d51_c --benchmark combination --sampling event_balanced --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b --model d51_c --benchmark combination --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [D5.2 GPU3] Step 6: D5.1-C Event-Balanced Chain + H=12 Eval ==="
"$PY" -u exp_d/d5_2/train_policy.py --model d51_c --benchmark chain --sampling event_balanced --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b --model d51_c --benchmark chain --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25

echo "=== [D5.2 GPU3] Step 7: LAM_Base Event-Balanced Chain + H=12 Eval ==="
"$PY" -u exp_d/d5_2/train_policy.py --model lam_base --benchmark chain --sampling event_balanced --seed 42 --micro-batch-size 256
"$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b --model lam_base --benchmark chain --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25

touch "$LOGDIR/gpu3_train_b_part1.done"
echo "=== [D5.2 GPU3] ALL Part 1 Training & Evals DONE ==="
