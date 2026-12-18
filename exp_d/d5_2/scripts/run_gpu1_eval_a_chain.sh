#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
EGL_ID=1
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_g1"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5.2 GPU1] Part A Goal Chain Execution Horizon Sweep (H=8, H=4) ==="
for MODEL in lam_base d2_e38b d3_cell_reuse d43_unified d44_arm_a d51_c; do
  for H in 8 4; do
    "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a \
      --model "$MODEL" --benchmark chain --exec-horizon "$H" \
      --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
  done
done

BASE_CKPT="$REPO/exp_d/d5_2/outputs/policies/uniform/base_q4/chain/seed42/best.pt"
BASE_DONE="$REPO/exp_d/d5_2/outputs/policies/uniform/base_q4/chain/seed42/train_summary.json"
echo "=== [D5.2 GPU1] Waiting for base_q4 Uniform Chain checkpoint if still training ==="
while [ ! -f "$BASE_DONE" ] || [ ! -f "$BASE_CKPT" ]; do
  sleep 30
done

for H in 8 4; do
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a \
    --model base_q4 --benchmark chain --exec-horizon "$H" \
    --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
done

touch "$LOGDIR/gpu1_eval_a_chain.done"
echo "=== [D5.2 GPU1] ALL Part A Chain Evals DONE ==="
