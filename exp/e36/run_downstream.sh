#!/usr/bin/env bash
set -euo pipefail

SEED="${1:-42}"
GPU_SLOT="${2:-1}"
WS_ROOT="/data2/huangxiangyun/project/icl"
PY="$WS_ROOT/bpp/env/bpp-sm120/bin/python"
E36_OUT="$WS_ROOT/exp/e36/outputs"
RUN_NAME="e36_lam_warm_reuse_dom"

if [[ "$GPU_SLOT" == "0" ]]; then
  GPU_UUID="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
  EGL_ID="0"
else
  GPU_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
  EGL_ID="1"
fi

export PYTHONPATH="$WS_ROOT/exp"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

ENC="$E36_OUT/encoders/$RUN_NAME/seed_${SEED}/last_ema.pt"

echo "=== [E36 Downstream Seed $SEED] GPU=$GPU_UUID EGL=$EGL_ID ==="

echo "=== [1/4] Combination 5% BC ==="
"$PY" -u -m e34.train_policy \
  --benchmark combination \
  --run-tag "e36_${RUN_NAME}" \
  --arch-key X_Res_Vis \
  --encoder-ckpt "$ENC" \
  --encoder-seed "$SEED" \
  --policy-seed "$SEED" \
  --output-dir "$E36_OUT/policies/combination/$RUN_NAME/seed_${SEED}" \
  --skip-if-done

echo "=== [2/4] Combination 5% Closed-Loop SR ==="
POL="$E36_OUT/policies/combination/$RUN_NAME/seed_${SEED}/best.pt"
"$PY" -u -m e34.eval_policy \
  --benchmark combination \
  --run-tag "$RUN_NAME" \
  --seed "$SEED" \
  --checkpoint "$POL" \
  --eval-root "$E36_OUT/closed_loop/combination" \
  --egl-id "$EGL_ID" \
  --workers 16 \
  --shard-size 25 \
  --max-batch 24

echo "=== [3/4] RLBench-18 5% Offline BC + Val/Test Eval ==="
"$PY" -u -m e34.train_policy \
  --benchmark rlbench \
  --run-tag "e36_${RUN_NAME}" \
  --arch-key X_Res_Vis \
  --encoder-ckpt "$ENC" \
  --encoder-seed "$SEED" \
  --policy-seed "$SEED" \
  --output-dir "$E36_OUT/policies/rlbench/$RUN_NAME/seed_${SEED}" \
  --skip-if-done

"$PY" -u -m e36.eval_rlbench_bc --seed "$SEED"

echo "=== [4/4] Goal Chain 5% Offline BC ==="
"$PY" -u -m e34.train_policy \
  --benchmark chain \
  --run-tag "e36_${RUN_NAME}" \
  --arch-key X_Res_Vis \
  --encoder-ckpt "$ENC" \
  --encoder-seed "$SEED" \
  --policy-seed "$SEED" \
  --output-dir "$E36_OUT/policies/chain/$RUN_NAME/seed_${SEED}" \
  --skip-if-done

echo "=== [E36 Downstream Seed $SEED ALL DONE] ==="
