#!/usr/bin/env bash
set -euo pipefail

# Wave 2 policy training on GPU 2 (2 concurrent Combination slots = ~22 GB total, leaving >20 GB headroom!)
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POL="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
H_ENC="$REPO_ROOT/exp/e42/followup/horizon_ablation/encoders"
H_POL="$REPO_ROOT/exp/e42/followup/horizon_ablation/policies"
CD_ENC="$REPO_ROOT/exp/e42/followup/cross_embodiment/encoders"
CD_POL="$REPO_ROOT/exp/e42/followup/cross_embodiment/policies"
LOG="$REPO_ROOT/exp/e42/followup/logs"

export CUDA_VISIBLE_DEVICES="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [GPU 2 Policy Wave 2: H-Abl Combo D + Cross-Domain Combos] START $(date) ==="

# Slot A: habl_noreuse_w4h5 -> cd_cross_domain -> cd_noreuse (all Combination, ~11 GB)
(
  "$PY" -u "$POL" --role train --benchmark combination --run-tag "habl_noreuse_w4h5" --seed 42 \
    --encoder-ckpt "$H_ENC/noreuse_w4h5/seed_42/last_ema.pt" \
    --output-dir "$H_POL/combination/noreuse_w4h5/seed_42" \
    --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
    > "$LOG/pol_habl_combo_noreuse_w4h5_gpu2.log" 2>&1

  "$PY" -u "$POL" --role train --benchmark combination --run-tag "cd_cross_domain" --seed 42 \
    --encoder-ckpt "$CD_ENC/cross_domain/seed_42/last_ema.pt" \
    --output-dir "$CD_POL/combination/cross_domain/seed_42" \
    --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
    > "$LOG/pol_cd_combo_cross_domain_gpu2.log" 2>&1

  "$PY" -u "$POL" --role train --benchmark combination --run-tag "cd_noreuse" --seed 42 \
    --encoder-ckpt "$CD_ENC/noreuse/seed_42/last_ema.pt" \
    --output-dir "$CD_POL/combination/noreuse/seed_42" \
    --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
    > "$LOG/pol_cd_combo_noreuse_gpu2.log" 2>&1
) &
PID_A=$!
sleep 12

# Slot B: cd_same_domain -> cd_mixed_global (all Combination, ~11 GB)
(
  "$PY" -u "$POL" --role train --benchmark combination --run-tag "cd_same_domain" --seed 42 \
    --encoder-ckpt "$CD_ENC/same_domain/seed_42/last_ema.pt" \
    --output-dir "$CD_POL/combination/same_domain/seed_42" \
    --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
    > "$LOG/pol_cd_combo_same_domain_gpu2.log" 2>&1

  "$PY" -u "$POL" --role train --benchmark combination --run-tag "cd_mixed_global" --seed 42 \
    --encoder-ckpt "$CD_ENC/mixed_global/seed_42/last_ema.pt" \
    --output-dir "$CD_POL/combination/mixed_global/seed_42" \
    --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
    > "$LOG/pol_cd_combo_mixed_global_gpu2.log" 2>&1
) &
PID_B=$!

FAIL=0
wait "$PID_A" || FAIL=1
wait "$PID_B" || FAIL=1
echo "=== [GPU 2 Policy Wave 2] DONE fail=$FAIL $(date) ==="
exit $FAIL
