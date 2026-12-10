#!/usr/bin/env bash
set -euo pipefail
GPU_UUID="$1"
BENCH="$2"
RUN_TAG="$3"
SEED="$4"
ENC_CKPT="$5"
OUT_DIR="$6"
STEPS="$7"

REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$REPO_ROOT/exp"

"$PY" -u "$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py" \
  --role train --benchmark "$BENCH" --run-tag "$RUN_TAG" --seed "$SEED" \
  --encoder-ckpt "$ENC_CKPT" --output-dir "$OUT_DIR" \
  --total-steps "$STEPS" --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done
