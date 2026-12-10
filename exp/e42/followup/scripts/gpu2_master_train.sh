#!/usr/bin/env bash
set -euo pipefail

# Low-RAM 2-Slot Parallel Policy Training on GPU 2 ONLY (RTX 6000D 85 GB, peak ~42 GB VRAM, low host RAM)
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POL="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"

MS_ENC="$REPO_ROOT/exp/e42/followup/multiseed/encoders"
MS_POL="$REPO_ROOT/exp/e42/followup/multiseed/policies"
H_ENC="$REPO_ROOT/exp/e42/followup/horizon_ablation/encoders"
H_POL="$REPO_ROOT/exp/e42/followup/horizon_ablation/policies"
CD_ENC="$REPO_ROOT/exp/e42/followup/cross_embodiment/encoders"
CD_POL="$REPO_ROOT/exp/e42/followup/cross_embodiment/policies"
EX_ENC="$REPO_ROOT/exp/e42/outputs/encoders"
LOG="$REPO_ROOT/exp/e42/followup/logs"

export CUDA_VISIBLE_DEVICES="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
export PYTHONPATH="$REPO_ROOT/exp"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLCONFIGDIR="/tmp/mpl_cache_e42"
mkdir -p "$MPLCONFIGDIR"

train_full() {
  local BENCH="$1"
  local TAG="$2"
  local SEED="$3"
  local ENC="$4"
  local OUT="$5"
  local STEPS="$6"
  local LOGF="$7"
  if [ -f "$OUT/last_ema.pt" ] && [ -f "$OUT/best.pt" ]; then
    echo "[SKIP DONE] $BENCH/$TAG -> $OUT"
    return 0
  fi
  echo "[START] $BENCH/$TAG (seed=$SEED, steps=$STEPS) $(date)"
  "$PY" -u "$POL" --role train --benchmark "$BENCH" --run-tag "$TAG" --seed "$SEED" \
    --encoder-ckpt "$ENC" --output-dir "$OUT" \
    --total-steps "$STEPS" --s5-splice-prob 0.0 --vis-skip-drop 0.0 \
    > "$LOGF" 2>&1
  echo "[DONE] $BENCH/$TAG $(date)"
}

echo "=== [GPU 2 Low-RAM 2-Slot Master Training] START $(date) ==="

# Slot 1: Priority 1 Multi-Seed s202 Chain -> Horizon Chain -> Cross-Domain Chain
(
  train_full chain "chain_noreuse_w4h3_s202" 202 "$MS_ENC/chain_noreuse_w4h3/seed_202/last_ema.pt" "$MS_POL/chain/chain_noreuse_w4h3/seed_202" 32178 "$LOG/pol_ms_chain_noreuse_s202_v3.log"
  train_full chain "habl_relreuse_w4h3" 42 "$EX_ENC/wholevid_relreuse_v4_w4/seed_42/last_ema.pt" "$H_POL/chain/relreuse_w4h3/seed_42" 32178 "$LOG/pol_habl_chain_relreuse_w4h3.log"
  train_full chain "habl_noreuse_w4h3" 42 "$H_ENC/noreuse_w4h3/seed_42/last_ema.pt" "$H_POL/chain/noreuse_w4h3/seed_42" 32178 "$LOG/pol_habl_chain_noreuse_w4h3.log"
  train_full chain "habl_relreuse_w4h5" 42 "$EX_ENC/wholevid_relreuse_v5_w4h5/seed_42/last_ema.pt" "$H_POL/chain/relreuse_w4h5/seed_42" 32178 "$LOG/pol_habl_chain_relreuse_w4h5.log"
  train_full chain "cd_same_domain" 42 "$CD_ENC/same_domain/seed_42/last_ema.pt" "$CD_POL/chain/same_domain/seed_42" 32178 "$LOG/pol_cd_chain_same_domain.log"
  train_full chain "cd_mixed_global" 42 "$CD_ENC/mixed_global/seed_42/last_ema.pt" "$CD_POL/chain/mixed_global/seed_42" 32178 "$LOG/pol_cd_chain_mixed_global.log"
) &
P1=$!

# Stagger 45s so Slot 1 finishes reading 11GB numpy into GPU VRAM & frees host RAM before Slot 2 starts!
sleep 45

# Slot 2: Horizon Combos -> Cross-Domain Combos -> remaining Horizon & Cross-Domain Chains
(
  train_full combination "habl_noreuse_w6h5" 42 "$H_ENC/noreuse_w6h5/seed_42/last_ema.pt" "$H_POL/combination/noreuse_w6h5/seed_42" 20000 "$LOG/pol_habl_combo_noreuse_w6h5_v3.log"
  train_full combination "habl_noreuse_w4h5" 42 "$H_ENC/noreuse_w4h5/seed_42/last_ema.pt" "$H_POL/combination/noreuse_w4h5/seed_42" 20000 "$LOG/pol_habl_combo_noreuse_w4h5_v3.log"
  train_full combination "cd_cross_domain" 42 "$CD_ENC/cross_domain/seed_42/last_ema.pt" "$CD_POL/combination/cross_domain/seed_42" 20000 "$LOG/pol_cd_combo_cross_domain_v3.log"
  train_full combination "cd_mixed_global" 42 "$CD_ENC/mixed_global/seed_42/last_ema.pt" "$CD_POL/combination/mixed_global/seed_42" 20000 "$LOG/pol_cd_combo_mixed_global_v3.log"
  train_full combination "cd_noreuse" 42 "$CD_ENC/noreuse/seed_42/last_ema.pt" "$CD_POL/combination/noreuse/seed_42" 20000 "$LOG/pol_cd_combo_noreuse_v3.log"
  train_full chain "habl_relreuse_w6h3" 42 "$EX_ENC/wholevid_relreuse_v2/seed_42/last_ema.pt" "$H_POL/chain/relreuse_w6h3/seed_42" 32178 "$LOG/pol_habl_chain_relreuse_w6h3.log"
  train_full chain "habl_noreuse_w6h5" 42 "$H_ENC/noreuse_w6h5/seed_42/last_ema.pt" "$H_POL/chain/noreuse_w6h5/seed_42" 32178 "$LOG/pol_habl_chain_noreuse_w6h5.log"
  train_full chain "cd_cross_domain" 42 "$CD_ENC/cross_domain/seed_42/last_ema.pt" "$CD_POL/chain/cross_domain/seed_42" 32178 "$LOG/pol_cd_chain_cross_domain.log"
  train_full chain "cd_noreuse" 42 "$CD_ENC/noreuse/seed_42/last_ema.pt" "$CD_POL/chain/noreuse/seed_42" 32178 "$LOG/pol_cd_chain_noreuse.log"
) &
P2=$!

FAIL=0
wait "$P1" || FAIL=1
wait "$P2" || FAIL=1
echo "=== [GPU 2 Low-RAM 2-Slot Master Training] ALL DONE fail=$FAIL $(date) ==="
exit $FAIL
