#!/usr/bin/env bash
set -euo pipefail

# Horizon Ablation runner (fixed Base = Rel-Reuse-v2 seed_42, fixed seed = 42, 16K pretrain, 5% S5)
# Splits work across GPU 0 (slot 0) and GPU 1 (slot 1).
GPU_UUID="$1"
EGL_ID="$2"
SLOT="$3"  # 0 or 1

REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
PRETRAIN="$REPO_ROOT/exp/e42/pretrain_wholevid_reuse.py"
POLICY="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
RELV2_CKPT="$REPO_ROOT/exp/e42/outputs/encoders/rel_reuse_v2/seed_42/last_ema.pt"

H_ENC="$REPO_ROOT/exp/e42/followup/horizon_ablation/encoders"
H_POL="$REPO_ROOT/exp/e42/followup/horizon_ablation/policies"
H_EVAL="$REPO_ROOT/exp/e42/followup/horizon_ablation/closed_loop"

EXISTING_ENC="$REPO_ROOT/exp/e42/outputs/encoders"

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [Horizon Ablation SLOT=$SLOT] GPU=$GPU_UUID EGL=$EGL_ID START $(date) ==="

train_and_eval_combo() {
  local TAG="$1"
  local ENC_CKPT="$2"
  "$PY" -u "$POLICY" --role train --benchmark combination --run-tag "habl_${TAG}" --seed 42 \
    --encoder-ckpt "$ENC_CKPT" --output-dir "$H_POL/combination/${TAG}/seed_42" \
    --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done
  "$PY" -u "$POLICY" --role eval --benchmark combination --run-tag "habl_${TAG}" --seed 42 \
    --checkpoint "$H_POL/combination/${TAG}/seed_42/best.pt" \
    --eval-root "$H_EVAL/combination/${TAG}/seed_42" \
    --protocols default shifted \
    --egl-id "$EGL_ID" --workers 20 --shard-size 25 --max-batch 24
}

train_and_eval_chain() {
  local TAG="$1"
  local ENC_CKPT="$2"
  "$PY" -u "$POLICY" --role train --benchmark chain --run-tag "habl_${TAG}" --seed 42 \
    --encoder-ckpt "$ENC_CKPT" --output-dir "$H_POL/chain/${TAG}/seed_42" \
    --total-steps 32178 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done
  "$PY" -u "$POLICY" --role eval --benchmark chain --run-tag "habl_${TAG}" --seed 42 \
    --checkpoint "$H_POL/chain/${TAG}/seed_42/best.pt" \
    --eval-root "$H_EVAL/chain/${TAG}/seed_42" \
    --protocols default shifted \
    --egl-id "$EGL_ID" --workers 20 --shard-size 25 --max-batch 24
}

if [ "$SLOT" = "0" ]; then
  # 1. Pretrain matched NoReuse A (W=4, H=3) & NoReuse C (W=6, H=5) on Rel-Reuse-v2 base
  "$PY" -u "$PRETRAIN" --run-tag "habl_noreuse_w4h3" --mode noreuse --seed 42 \
    --init-ckpt "$RELV2_CKPT" --lookahead-window 4 --num-horizons 3 --total-steps 16000 \
    --output-dir "$H_ENC/noreuse_w4h3/seed_42" --skip-if-done

  "$PY" -u "$PRETRAIN" --run-tag "habl_noreuse_w6h5" --mode noreuse --seed 42 \
    --init-ckpt "$RELV2_CKPT" --lookahead-window 6 --num-horizons 5 --total-steps 16000 \
    --output-dir "$H_ENC/noreuse_w6h5/seed_42" --skip-if-done

  # 2. Combination: matched NoReuse A (W4H3) & NoReuse C (W6H5)
  train_and_eval_combo "noreuse_w4h3" "$H_ENC/noreuse_w4h3/seed_42/last_ema.pt"
  train_and_eval_combo "noreuse_w6h5" "$H_ENC/noreuse_w6h5/seed_42/last_ema.pt"

  # 3. Goal Chain validation (fixed Rel-Reuse-v2 base): matched NoReuse A (W4H3) & NoReuse C (W6H5)
  train_and_eval_chain "noreuse_w4h3" "$H_ENC/noreuse_w4h3/seed_42/last_ema.pt"
  train_and_eval_chain "noreuse_w6h5" "$H_ENC/noreuse_w6h5/seed_42/last_ema.pt"
else
  # 1. Pretrain matched NoReuse D (W=4, H=5) on Rel-Reuse-v2 base
  "$PY" -u "$PRETRAIN" --run-tag "habl_noreuse_w4h5" --mode noreuse --seed 42 \
    --init-ckpt "$RELV2_CKPT" --lookahead-window 4 --num-horizons 5 --total-steps 16000 \
    --output-dir "$H_ENC/noreuse_w4h5/seed_42" --skip-if-done

  # 2. Combination: matched NoReuse D (W4H5)
  train_and_eval_combo "noreuse_w4h5" "$H_ENC/noreuse_w4h5/seed_42/last_ema.pt"

  # 3. Goal Chain validation (fixed Rel-Reuse-v2 base):
  #    - RelReuse A (W4H3, v4_w4)
  #    - RelReuse B (W6H3, v2)
  #    - RelReuse D (W4H5, v5_w4h5 — buffer violation negative control)
  #    (RelReuse C W6H5 = existing chain_wholevid_relreuse_v3_h5_vanilla5!)
  train_and_eval_chain "relreuse_w4h3" "$EXISTING_ENC/wholevid_relreuse_v4_w4/seed_42/last_ema.pt"
  train_and_eval_chain "relreuse_w6h3" "$EXISTING_ENC/wholevid_relreuse_v2/seed_42/last_ema.pt"
  train_and_eval_chain "relreuse_w4h5" "$EXISTING_ENC/wholevid_relreuse_v5_w4h5/seed_42/last_ema.pt"
fi

echo "=== [Horizon Ablation SLOT=$SLOT] DONE $(date) ==="
