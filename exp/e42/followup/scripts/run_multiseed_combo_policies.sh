#!/usr/bin/env bash
set -euo pipefail

GPU_UUID="$1"
EGL_ID="$2"
SEED="$3"

REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POLICY_SCRIPT="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
ENC_BASE="$REPO_ROOT/exp/e42/followup/multiseed/encoders"
POL_BASE="$REPO_ROOT/exp/e42/followup/multiseed/policies/combination"
EVAL_BASE="$REPO_ROOT/exp/e42/followup/multiseed/closed_loop/combination"

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [Multi-Seed Combination Policies] SEED=$SEED GPU=$GPU_UUID EGL=$EGL_ID START $(date) ==="

for ARM in combo_relreuse_w6h5 combo_noreuse_v2_w6; do
  ENC_CKPT="$ENC_BASE/${ARM}/seed_${SEED}/last_ema.pt"
  POL_DIR="$POL_BASE/${ARM}/seed_${SEED}"
  EVAL_DIR="$EVAL_BASE/${ARM}/seed_${SEED}"

  echo "--- Training policy: combination/${ARM} seed=${SEED} ---"
  "$PY" -u "$POLICY_SCRIPT" \
    --role train \
    --benchmark combination \
    --run-tag "${ARM}_s${SEED}" \
    --seed "$SEED" \
    --encoder-ckpt "$ENC_CKPT" \
    --output-dir "$POL_DIR" \
    --total-steps 20000 \
    --s5-splice-prob 0.0 \
    --vis-skip-drop 0.0 \
    --skip-if-done

  echo "--- Evaluating closed-loop: combination/${ARM} seed=${SEED} ---"
  "$PY" -u "$POLICY_SCRIPT" \
    --role eval \
    --benchmark combination \
    --run-tag "${ARM}_s${SEED}" \
    --seed "$SEED" \
    --checkpoint "$POL_DIR/best.pt" \
    --eval-root "$EVAL_DIR" \
    --protocols default shifted \
    --egl-id "$EGL_ID" \
    --workers 20 \
    --shard-size 25 \
    --max-batch 24
done

echo "=== [Multi-Seed Combination Policies] SEED=$SEED DONE $(date) ==="
