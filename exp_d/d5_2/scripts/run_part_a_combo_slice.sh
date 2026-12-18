#!/usr/bin/env bash
set -euo pipefail

# Usage: bash exp_d/d5_2/scripts/run_part_a_combo_slice.sh <GPU_ID: 1|3|4> <MODEL1> [MODEL2 ...]
GPU_ID="$1"
shift
MODELS=("$@")

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

case "$GPU_ID" in
  1) GPU_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"; EGL_ID=1 ;;
  3) GPU_UUID="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"; EGL_ID=3 ;;
  4) GPU_UUID="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"; EGL_ID=4 ;;
  *) echo "Unsupported GPU_ID=$GPU_ID (GPU 0 disabled; use 1, 3, or 4)"; exit 1 ;;
esac

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_g${GPU_ID}_a"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5.2 GPU${GPU_ID}] Part A Combination Slice: ${MODELS[*]} ==="
for MODEL in "${MODELS[@]}"; do
  if [ "$MODEL" = "base_q4" ]; then
    BASE_DONE="$REPO/exp_d/d5_2/outputs/policies/uniform/base_q4/combination/seed42/train_summary.json"
    while [ ! -f "$BASE_DONE" ]; do
      sleep 30
    done
  fi
  for H in 8 4; do
    "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a \
      --model "$MODEL" --benchmark combination --exec-horizon "$H" \
      --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
  done
done

touch "$LOGDIR/gpu${GPU_ID}_part_a_combo_slice.done"
echo "=== [D5.2 GPU${GPU_ID}] Part A Combination Slice DONE ==="
