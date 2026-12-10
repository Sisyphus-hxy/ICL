#!/usr/bin/env bash
set -euo pipefail

SEED="${1:-42}"
WS_ROOT="/data2/huangxiangyun/project/icl"
PY="$WS_ROOT/bpp/env/bpp-sm120/bin/python"
E35_OUT="$WS_ROOT/exp/e35/outputs"
GPU_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
EGL_ID="1"

export PYTHONPATH="$WS_ROOT/exp"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

TARGET_GROUPS=("A_multi_lam_reuse" "B_multi_reuse_dom")

echo "=== [E35 Downstream Seed $SEED] GPU=$GPU_UUID EGL=$EGL_ID ==="

# 1. Combination 5% BC (Primary Downstream Metric)
for G in "${TARGET_GROUPS[@]}"; do
  ENC="$E35_OUT/encoders/$G/seed_${SEED}/last_ema.pt"
  echo "=== [1/4] Combination 5% BC: $G (seed $SEED) ==="
  "$PY" -u -m e34.train_policy \
    --benchmark combination \
    --run-tag "e35_${G}" \
    --arch-key X_Res_Vis \
    --encoder-ckpt "$ENC" \
    --encoder-seed "$SEED" \
    --policy-seed "$SEED" \
    --output-dir "$E35_OUT/policies/combination/$G/seed_${SEED}" \
    --skip-if-done
done

# 2. Combination 5% Closed-Loop SR (default 500, shifted 500, counterfactual 200, no_demo 200)
for G in "${TARGET_GROUPS[@]}"; do
  POL="$E35_OUT/policies/combination/$G/seed_${SEED}/best.pt"
  echo "=== [2/4] Combination 5% Closed-Loop SR: $G (seed $SEED) ==="
  "$PY" -u -m e34.eval_policy \
    --benchmark combination \
    --run-tag "$G" \
    --seed "$SEED" \
    --checkpoint "$POL" \
    --eval-root "$E35_OUT/closed_loop/combination" \
    --egl-id "$EGL_ID" \
    --workers 16 \
    --shard-size 25 \
    --max-batch 24
done

# 3. RLBench-18 5% Offline BC + Val/Test Eval
for G in "${TARGET_GROUPS[@]}"; do
  ENC="$E35_OUT/encoders/$G/seed_${SEED}/last_ema.pt"
  echo "=== [3/4] RLBench-18 5% Offline BC: $G (seed $SEED) ==="
  "$PY" -u -m e34.train_policy \
    --benchmark rlbench \
    --run-tag "e35_${G}" \
    --arch-key X_Res_Vis \
    --encoder-ckpt "$ENC" \
    --encoder-seed "$SEED" \
    --policy-seed "$SEED" \
    --output-dir "$E35_OUT/policies/rlbench/$G/seed_${SEED}" \
    --skip-if-done
done

"$PY" -u -m e35.eval_rlbench_bc --seed "$SEED"

# 4. Goal Chain 5% Offline BC
for G in "${TARGET_GROUPS[@]}"; do
  ENC="$E35_OUT/encoders/$G/seed_${SEED}/last_ema.pt"
  echo "=== [4/4] Goal Chain 5% Offline BC: $G (seed $SEED) ==="
  "$PY" -u -m e34.train_policy \
    --benchmark chain \
    --run-tag "e35_${G}" \
    --arch-key X_Res_Vis \
    --encoder-ckpt "$ENC" \
    --encoder-seed "$SEED" \
    --policy-seed "$SEED" \
    --output-dir "$E35_OUT/policies/chain/$G/seed_${SEED}" \
    --skip-if-done
done

echo "=== [E35 Downstream Seed $SEED ALL DONE] ==="
