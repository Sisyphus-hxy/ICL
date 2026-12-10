#!/usr/bin/env bash
set -euo pipefail

# GPU 1 (49 GB): Train seed-202 Chain RelReuse (~19 GB) + Horizon Ablation Combo NoReuse (~10 GB)
# safely alongside task-90 (~6.4 GB -> ~35.4 GB / 49 GB), then s202 Combo policies once encoders ready!
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POL="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
MS_ENC="$REPO_ROOT/exp/e42/followup/multiseed/encoders"
MS_POL="$REPO_ROOT/exp/e42/followup/multiseed/policies"
H_ENC="$REPO_ROOT/exp/e42/followup/horizon_ablation/encoders"
H_POL="$REPO_ROOT/exp/e42/followup/horizon_ablation/policies"
LOG="$REPO_ROOT/exp/e42/followup/logs"

export CUDA_VISIBLE_DEVICES="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [GPU 1 Policy Training Wave 1] START $(date) ==="

# 1 Chain (~19 GB) + 1 Combo (~10 GB) alongside task-90 (~6.4 GB) = ~35.4 GB / 49 GB
"$PY" -u "$POL" --role train --benchmark chain --run-tag "chain_relreuse_w4h3_s202" --seed 202 \
  --encoder-ckpt "$MS_ENC/chain_relreuse_w4h3/seed_202/last_ema.pt" \
  --output-dir "$MS_POL/chain/chain_relreuse_w4h3/seed_202" \
  --total-steps 32178 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_ms_chain_relreuse_s202_gpu1.log" 2>&1 &
PID_CH=$!
sleep 10

"$PY" -u "$POL" --role train --benchmark combination --run-tag "habl_noreuse_w4h3" --seed 42 \
  --encoder-ckpt "$H_ENC/noreuse_w4h3/seed_42/last_ema.pt" \
  --output-dir "$H_POL/combination/noreuse_w4h3/seed_42" \
  --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_habl_combo_noreuse_w4h3_gpu1.log" 2>&1 &
PID_C1=$!

FAIL=0
wait "$PID_C1" || FAIL=1
echo "=== [GPU 1] habl_noreuse_w4h3 combo DONE $(date); starting habl_noreuse_w6h5 & habl_noreuse_w4h5 ==="

"$PY" -u "$POL" --role train --benchmark combination --run-tag "habl_noreuse_w6h5" --seed 42 \
  --encoder-ckpt "$H_ENC/noreuse_w6h5/seed_42/last_ema.pt" \
  --output-dir "$H_POL/combination/noreuse_w6h5/seed_42" \
  --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_habl_combo_noreuse_w6h5_gpu1.log" 2>&1 &
PID_C2=$!

wait "$PID_C2" || FAIL=1
wait "$PID_CH" || FAIL=1
echo "=== [GPU 1 Policy Training Wave 1] DONE fail=$FAIL $(date) ==="
exit $FAIL
