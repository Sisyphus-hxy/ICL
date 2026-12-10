#!/usr/bin/env bash
set -euo pipefail

GPU_UUID="$1"
EGL_ID="$2"
SEED="$3"

REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POLICY_SCRIPT="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
ENC_BASE="$REPO_ROOT/exp/e42/followup/multiseed/encoders"
POL_BASE="$REPO_ROOT/exp/e42/followup/multiseed/policies/chain"
EVAL_BASE="$REPO_ROOT/exp/e42/followup/multiseed/closed_loop/chain"

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [Multi-Seed Goal Chain Policies] SEED=$SEED GPU=$GPU_UUID EGL=$EGL_ID START $(date) ==="

for ARM in chain_relreuse_w4h3 chain_noreuse_w4h3; do
  ENC_CKPT="$ENC_BASE/${ARM}/seed_${SEED}/last_ema.pt"
  POL_DIR="$POL_BASE/${ARM}/seed_${SEED}"
  EVAL_DIR="$EVAL_BASE/${ARM}/seed_${SEED}"

  echo "--- Training policy: chain/${ARM} seed=${SEED} ---"
  "$PY" -u "$POLICY_SCRIPT" \
    --role train \
    --benchmark chain \
    --run-tag "${ARM}_s${SEED}" \
    --seed "$SEED" \
    --encoder-ckpt "$ENC_CKPT" \
    --output-dir "$POL_DIR" \
    --total-steps 32178 \
    --s5-splice-prob 0.0 \
    --vis-skip-drop 0.0 \
    --skip-if-done

  echo "--- Evaluating closed-loop: chain/${ARM} seed=${SEED} ---"
  "$PY" -u "$POLICY_SCRIPT" \
    --role eval \
    --benchmark chain \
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

echo "=== [Multi-Seed Goal Chain Policies] SEED=$SEED DONE $(date) ==="
