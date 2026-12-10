#!/usr/bin/env bash
set -euo pipefail

# Runs 7 disjoint encoders concurrently on GPU 2 (RTX 6000D 85GB; total ~45 GB / 85 GB VRAM)
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
PRETRAIN="$REPO_ROOT/exp/e42/pretrain_wholevid_reuse.py"
CD_PRETRAIN="$REPO_ROOT/exp/e42/followup/scripts/pretrain_wholevid_crossdomain.py"
E34D_CKPT="$REPO_ROOT/exp/e34/phase_c/outputs/encoders/D_multi_domainmean/seed_42/last_ema.pt"
RELV2_CKPT="$REPO_ROOT/exp/e42/outputs/encoders/rel_reuse_v2/seed_42/last_ema.pt"
MS_OUT="$REPO_ROOT/exp/e42/followup/multiseed/encoders"
LOG_DIR="$REPO_ROOT/exp/e42/followup/logs"

export CUDA_VISIBLE_DEVICES="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
export PYTHONPATH="$REPO_ROOT/exp"

PIDS=()

# Multi-Seed seed 101 (all 4 encoders)
"$PY" -u "$PRETRAIN" --run-tag "chain_relreuse_w4h3" --mode relreuse --seed 101 \
  --init-ckpt "$E34D_CKPT" --lookahead-window 4 --num-horizons 3 --total-steps 16000 \
  --output-dir "$MS_OUT/chain_relreuse_w4h3/seed_101" --skip-if-done \
  > "$LOG_DIR/enc_ms_chain_relreuse_s101_gpu2.log" 2>&1 &
PIDS+=($!)
sleep 12

"$PY" -u "$PRETRAIN" --run-tag "chain_noreuse_w4h3" --mode noreuse --seed 101 \
  --init-ckpt "$E34D_CKPT" --lookahead-window 4 --num-horizons 3 --total-steps 16000 \
  --output-dir "$MS_OUT/chain_noreuse_w4h3/seed_101" --skip-if-done \
  > "$LOG_DIR/enc_ms_chain_noreuse_s101_gpu2.log" 2>&1 &
PIDS+=($!)
sleep 12

"$PY" -u "$PRETRAIN" --run-tag "combo_relreuse_w6h5" --mode relreuse --seed 101 \
  --init-ckpt "$RELV2_CKPT" --lookahead-window 6 --num-horizons 5 --total-steps 16000 \
  --output-dir "$MS_OUT/combo_relreuse_w6h5/seed_101" --skip-if-done \
  > "$LOG_DIR/enc_ms_combo_relreuse_s101_gpu2.log" 2>&1 &
PIDS+=($!)
sleep 12

"$PY" -u "$PRETRAIN" --run-tag "combo_noreuse_v2_w6" --mode noreuse --seed 101 \
  --init-ckpt "$RELV2_CKPT" --lookahead-window 6 --num-horizons 3 --total-steps 16000 \
  --output-dir "$MS_OUT/combo_noreuse_v2_w6/seed_101" --skip-if-done \
  > "$LOG_DIR/enc_ms_combo_noreuse_s101_gpu2.log" 2>&1 &
PIDS+=($!)
sleep 12

# Horizon Ablation matched NoReuse D (W=4, H=5)
"$PY" -u "$PRETRAIN" --run-tag "habl_noreuse_w4h5" --mode noreuse --seed 42 \
  --init-ckpt "$RELV2_CKPT" --lookahead-window 4 --num-horizons 5 --total-steps 16000 \
  --output-dir "$REPO_ROOT/exp/e42/followup/horizon_ablation/encoders/noreuse_w4h5/seed_42" --skip-if-done \
  > "$LOG_DIR/enc_habl_noreuse_w4h5_gpu2.log" 2>&1 &
PIDS+=($!)
sleep 12

# Cross-Domain Audit: cross_domain & mixed_global
"$PY" -u "$CD_PRETRAIN" --donor-mode cross_domain --init-ckpt "$E34D_CKPT" --seed 42 \
  --lookahead-window 4 --num-horizons 3 --q-cand 2048 --top-k-donors 16 --total-steps 16000 \
  --output-dir "$REPO_ROOT/exp/e42/followup/cross_embodiment/encoders/cross_domain/seed_42" --skip-if-done \
  > "$LOG_DIR/enc_cd_cross_domain_gpu2.log" 2>&1 &
PIDS+=($!)
sleep 12

"$PY" -u "$CD_PRETRAIN" --donor-mode mixed_global --init-ckpt "$E34D_CKPT" --seed 42 \
  --lookahead-window 4 --num-horizons 3 --q-cand 2048 --top-k-donors 16 --total-steps 16000 \
  --output-dir "$REPO_ROOT/exp/e42/followup/cross_embodiment/encoders/mixed_global/seed_42" --skip-if-done \
  > "$LOG_DIR/enc_cd_mixed_global_gpu2.log" 2>&1 &
PIDS+=($!)

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
echo "=== [GPU 2 parallel encoders] DONE fail=$FAIL $(date) ==="
exit $FAIL
