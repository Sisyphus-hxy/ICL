#!/usr/bin/env bash
set -euo pipefail

# 3x2 Matrix Closed-Loop Eval — GPU 1 (RTX A6000 48G, EGL=1)
# Evaluates all 3 new 3x2 cells sequentially as soon as each finishes training:
#   1. base_1_25hz (ready now)
#   2. d3_5hz      (waits for GPU 4 final.pt)
#   3. lam_5hz     (waits for GPU 6 train_summary.json)

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
EGL_ID=1
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_5hz_eval_g1"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [Dense5Hz Eval GPU1] 1/3: base_1_25hz / combination H=12 ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role eval --arm base_1_25hz --benchmark combination \
  --seed 42 --exec-horizon 12 --egl-id "$EGL_ID" --workers 16 --shard-size 25

D3_FINAL="$REPO/exp_d/d5_2/outputs/dense_5hz/policies/d3_5hz/combination/seed42/final.pt"
echo "=== [Dense5Hz Eval GPU1] Waiting for d3_5hz final.pt ($D3_FINAL) ==="
while [ ! -f "$D3_FINAL" ]; do
  sleep 15
done
sleep 5

echo "=== [Dense5Hz Eval GPU1] 2/3: d3_5hz / combination H=12 ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role eval --arm d3_5hz --benchmark combination \
  --seed 42 --exec-horizon 12 --egl-id "$EGL_ID" --workers 16 --shard-size 25

LAM_DONE="$REPO/exp_d/d5_2/outputs/logs/dense5hz_gpu6_lam_train.done"
echo "=== [Dense5Hz Eval GPU1] Waiting for lam_5hz train completion ($LAM_DONE) ==="
while [ ! -f "$LAM_DONE" ]; do
  sleep 15
done

echo "=== [Dense5Hz Eval GPU1] 3/3: lam_5hz / combination H=12 ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role eval --arm lam_5hz --benchmark combination \
  --seed 42 --exec-horizon 12 --egl-id "$EGL_ID" --workers 16 --shard-size 25

touch "$LOGDIR/dense5hz_eval_gpu1.done"
echo "=== [Dense5Hz Eval GPU1] ALL 3x2 EVALS DONE ==="
