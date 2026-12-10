#!/usr/bin/env bash
set -euo pipefail

# GPU 2 (85 GB): Train all 4 seed-101 Multi-Seed policies in parallel (~58 GB peak / 85 GB)
# Then immediately train seed-202 Chain NoReuse + Horizon Ablation Combo NoReuse policies!
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POL="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
MS_ENC="$REPO_ROOT/exp/e42/followup/multiseed/encoders"
MS_POL="$REPO_ROOT/exp/e42/followup/multiseed/policies"
LOG="$REPO_ROOT/exp/e42/followup/logs"

export CUDA_VISIBLE_DEVICES="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [GPU 2 Multi-Seed Policy Training Wave 1] START $(date) ==="

# 4 parallel Multi-Seed s101 policies (2 Combo ~20GB + 2 Chain ~38GB = ~58GB / 85GB)
"$PY" -u "$POL" --role train --benchmark combination --run-tag "combo_relreuse_w6h5_s101" --seed 101 \
  --encoder-ckpt "$MS_ENC/combo_relreuse_w6h5/seed_101/last_ema.pt" \
  --output-dir "$MS_POL/combination/combo_relreuse_w6h5/seed_101" \
  --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_ms_combo_relreuse_s101_gpu2.log" 2>&1 &
PID_C1=$!
sleep 10

"$PY" -u "$POL" --role train --benchmark combination --run-tag "combo_noreuse_v2_w6_s101" --seed 101 \
  --encoder-ckpt "$MS_ENC/combo_noreuse_v2_w6/seed_101/last_ema.pt" \
  --output-dir "$MS_POL/combination/combo_noreuse_v2_w6/seed_101" \
  --total-steps 20000 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_ms_combo_noreuse_s101_gpu2.log" 2>&1 &
PID_C2=$!
sleep 10

"$PY" -u "$POL" --role train --benchmark chain --run-tag "chain_relreuse_w4h3_s101" --seed 101 \
  --encoder-ckpt "$MS_ENC/chain_relreuse_w4h3/seed_101/last_ema.pt" \
  --output-dir "$MS_POL/chain/chain_relreuse_w4h3/seed_101" \
  --total-steps 32178 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_ms_chain_relreuse_s101_gpu2.log" 2>&1 &
PID_H1=$!
sleep 10

"$PY" -u "$POL" --role train --benchmark chain --run-tag "chain_noreuse_w4h3_s101" --seed 101 \
  --encoder-ckpt "$MS_ENC/chain_noreuse_w4h3/seed_101/last_ema.pt" \
  --output-dir "$MS_POL/chain/chain_noreuse_w4h3/seed_101" \
  --total-steps 32178 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_ms_chain_noreuse_s101_gpu2.log" 2>&1 &
PID_H2=$!

FAIL=0
wait "$PID_C1" || FAIL=1
wait "$PID_C2" || FAIL=1
echo "=== [GPU 2] s101 Combination policies DONE $(date); launching s202 Chain NoReuse ==="

"$PY" -u "$POL" --role train --benchmark chain --run-tag "chain_noreuse_w4h3_s202" --seed 202 \
  --encoder-ckpt "$MS_ENC/chain_noreuse_w4h3/seed_202/last_ema.pt" \
  --output-dir "$MS_POL/chain/chain_noreuse_w4h3/seed_202" \
  --total-steps 32178 --s5-splice-prob 0.0 --vis-skip-drop 0.0 --skip-if-done \
  > "$LOG/pol_ms_chain_noreuse_s202_gpu2.log" 2>&1 &
PID_H3=$!

wait "$PID_H1" || FAIL=1
wait "$PID_H2" || FAIL=1
wait "$PID_H3" || FAIL=1
echo "=== [GPU 2 Multi-Seed Policy Training Wave 1] DONE fail=$FAIL $(date) ==="
exit $FAIL
