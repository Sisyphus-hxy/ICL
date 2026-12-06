#!/usr/bin/env bash
set -euo pipefail

GPU_UUID="$1"
shift
TARGET_GROUPS=("$@")

WS_ROOT="/data2/huangxiangyun/project/icl"
PY="$WS_ROOT/bpp/env/bpp-sm120/bin/python"
PC_OUT="$WS_ROOT/exp/e34/phase_c/outputs"

export PYTHONPATH="$WS_ROOT/exp"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

echo "[PhaseC BC Queue] gpu=$GPU_UUID groups=${TARGET_GROUPS[*]}"

for G in "${TARGET_GROUPS[@]}"; do
  ENC="$PC_OUT/encoders/$G/seed_42/last_ema.pt"
  if [[ ! -f "$ENC" ]]; then
    ENC="$PC_OUT/encoders/$G/seed_42/best.pt"
  fi
  echo "=== [BC] RLBench-18 5% : $G ==="
  "$PY" -u -m e34.train_policy \
    --benchmark rlbench \
    --run-tag "$G" \
    --arch-key X_Res_Vis \
    --encoder-ckpt "$ENC" \
    --encoder-seed 42 \
    --policy-seed 42 \
    --output-dir "$PC_OUT/policies/rlbench/policies/$G/seed_42" \
    --skip-if-done
done

"$PY" -u -m e34.phase_c.eval_rlbench_bc_phase_c --groups "${TARGET_GROUPS[@]}"
"$PY" -u -m e34.phase_c.run_rlbench_heldout_phase_c --groups "${TARGET_GROUPS[@]}"

for G in "${TARGET_GROUPS[@]}"; do
  ENC="$PC_OUT/encoders/$G/seed_42/last_ema.pt"
  if [[ ! -f "$ENC" ]]; then
    ENC="$PC_OUT/encoders/$G/seed_42/best.pt"
  fi
  echo "=== [BC] Combination 5% : $G ==="
  "$PY" -u -m e34.train_policy \
    --benchmark combination \
    --run-tag "$G" \
    --arch-key X_Res_Vis \
    --encoder-ckpt "$ENC" \
    --encoder-seed 42 \
    --policy-seed 42 \
    --output-dir "$PC_OUT/policies/combination/policies/$G/seed_42" \
    --skip-if-done
done

for G in "${TARGET_GROUPS[@]}"; do
  ENC="$PC_OUT/encoders/$G/seed_42/last_ema.pt"
  if [[ ! -f "$ENC" ]]; then
    ENC="$PC_OUT/encoders/$G/seed_42/best.pt"
  fi
  echo "=== [BC] Goal Chain 5% : $G ==="
  "$PY" -u -m e34.train_policy \
    --benchmark chain \
    --run-tag "$G" \
    --arch-key X_Res_Vis \
    --encoder-ckpt "$ENC" \
    --encoder-seed 42 \
    --policy-seed 42 \
    --output-dir "$PC_OUT/policies/chain/policies/$G/seed_42" \
    --skip-if-done
done

echo "[PhaseC BC Queue DONE] gpu=$GPU_UUID groups=${TARGET_GROUPS[*]}"
