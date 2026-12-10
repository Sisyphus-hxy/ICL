#!/usr/bin/env bash
set -euo pipefail

# Cross-Domain / Cross-Embodiment Reuse Audit runner (4 controlled modes on LIBERO + RLBench + DROID)
GPU_UUID="$1"
EGL_ID="$2"
SLOT="$3"  # 0 = (same_domain, mixed_global); 1 = (cross_domain, noreuse)

REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
PRETRAIN="$REPO_ROOT/exp/e42/followup/scripts/pretrain_wholevid_crossdomain.py"
POLICY="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
E34D_CKPT="$REPO_ROOT/exp/e34/phase_c/outputs/encoders/D_multi_domainmean/seed_42/last_ema.pt"

CD_BASE="$REPO_ROOT/exp/e42/followup/cross_embodiment"

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$REPO_ROOT/exp"

if [ "$SLOT" = "0" ]; then
  MODES=("same_domain" "mixed_global")
else
  MODES=("cross_domain" "noreuse")
fi

echo "=== [Cross-Domain Audit SLOT=$SLOT] MODES=${MODES[*]} GPU=$GPU_UUID EGL=$EGL_ID START $(date) ==="

for MODE in "${MODES[@]}"; do
  ENC_DIR="$CD_BASE/encoders/${MODE}/seed_42"
  echo "--- Pretraining cross-domain encoder: ${MODE} ---"
  "$PY" -u "$PRETRAIN" \
    --donor-mode "$MODE" \
    --init-ckpt "$E34D_CKPT" \
    --seed 42 \
    --lookahead-window 4 \
    --num-horizons 3 \
    --q-cand 2048 \
    --top-k-donors 16 \
    --total-steps 16000 \
    --output-dir "$ENC_DIR" \
    --skip-if-done

  # Downstream LIBERO Combination (5% S5)
  echo "--- Training & Evaluating Combination policy: ${MODE} ---"
  "$PY" -u "$POLICY" --role train --benchmark combination --run-tag "cd_${MODE}" --seed 42 \
    --encoder-ckpt "$ENC_DIR/last_ema.pt" \
    --output-dir "$CD_BASE/policies/combination/${MODE}/seed_42" \
    --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done

  "$PY" -u "$POLICY" --role eval --benchmark combination --run-tag "cd_${MODE}" --seed 42 \
    --checkpoint "$CD_BASE/policies/combination/${MODE}/seed_42/best.pt" \
    --eval-root "$CD_BASE/closed_loop/combination/${MODE}/seed_42" \
    --protocols default shifted \
    --egl-id "$EGL_ID" --workers 20 --shard-size 25 --max-batch 24

  # Downstream LIBERO Goal Chain (5% S5)
  echo "--- Training & Evaluating Goal Chain policy: ${MODE} ---"
  "$PY" -u "$POLICY" --role train --benchmark chain --run-tag "cd_${MODE}" --seed 42 \
    --encoder-ckpt "$ENC_DIR/last_ema.pt" \
    --output-dir "$CD_BASE/policies/chain/${MODE}/seed_42" \
    --total-steps 32178 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done

  "$PY" -u "$POLICY" --role eval --benchmark chain --run-tag "cd_${MODE}" --seed 42 \
    --checkpoint "$CD_BASE/policies/chain/${MODE}/seed_42/best.pt" \
    --eval-root "$CD_BASE/closed_loop/chain/${MODE}/seed_42" \
    --protocols default shifted \
    --egl-id "$EGL_ID" --workers 20 --shard-size 25 --max-batch 24
done

echo "=== [Cross-Domain Audit SLOT=$SLOT] DONE $(date) ==="
