#!/usr/bin/env bash
set -euo pipefail

# Runs 4 disjoint encoders concurrently on GPU 1 alongside task-90 (total ~32 GB / 49 GB VRAM)
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
PRETRAIN="$REPO_ROOT/exp/e42/pretrain_wholevid_reuse.py"
CD_PRETRAIN="$REPO_ROOT/exp/e42/followup/scripts/pretrain_wholevid_crossdomain.py"
E34D_CKPT="$REPO_ROOT/exp/e34/phase_c/outputs/encoders/D_multi_domainmean/seed_42/last_ema.pt"
RELV2_CKPT="$REPO_ROOT/exp/e42/outputs/encoders/rel_reuse_v2/seed_42/last_ema.pt"
LOG_DIR="$REPO_ROOT/exp/e42/followup/logs"

export CUDA_VISIBLE_DEVICES="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
export PYTHONPATH="$REPO_ROOT/exp"

PIDS=()

"$PY" -u "$PRETRAIN" --run-tag "habl_noreuse_w4h3" --mode noreuse --seed 42 \
  --init-ckpt "$RELV2_CKPT" --lookahead-window 4 --num-horizons 3 --total-steps 16000 \
  --output-dir "$REPO_ROOT/exp/e42/followup/horizon_ablation/encoders/noreuse_w4h3/seed_42" --skip-if-done \
  > "$LOG_DIR/enc_habl_noreuse_w4h3_gpu1.log" 2>&1 &
PIDS+=($!)
sleep 12

"$PY" -u "$PRETRAIN" --run-tag "habl_noreuse_w6h5" --mode noreuse --seed 42 \
  --init-ckpt "$RELV2_CKPT" --lookahead-window 6 --num-horizons 5 --total-steps 16000 \
  --output-dir "$REPO_ROOT/exp/e42/followup/horizon_ablation/encoders/noreuse_w6h5/seed_42" --skip-if-done \
  > "$LOG_DIR/enc_habl_noreuse_w6h5_gpu1.log" 2>&1 &
PIDS+=($!)
sleep 12

"$PY" -u "$CD_PRETRAIN" --donor-mode noreuse --init-ckpt "$E34D_CKPT" --seed 42 \
  --lookahead-window 4 --num-horizons 3 --q-cand 2048 --top-k-donors 16 --total-steps 16000 \
  --output-dir "$REPO_ROOT/exp/e42/followup/cross_embodiment/encoders/noreuse/seed_42" --skip-if-done \
  > "$LOG_DIR/enc_cd_noreuse_gpu1.log" 2>&1 &
PIDS+=($!)
sleep 12

"$PY" -u "$CD_PRETRAIN" --donor-mode same_domain --init-ckpt "$E34D_CKPT" --seed 42 \
  --lookahead-window 4 --num-horizons 3 --q-cand 2048 --top-k-donors 16 --total-steps 16000 \
  --output-dir "$REPO_ROOT/exp/e42/followup/cross_embodiment/encoders/same_domain/seed_42" --skip-if-done \
  > "$LOG_DIR/enc_cd_same_domain_gpu1.log" 2>&1 &
PIDS+=($!)

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
echo "=== [GPU 1 parallel encoders] DONE fail=$FAIL $(date) ==="
exit $FAIL
