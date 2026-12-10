#!/usr/bin/env bash
set -euo pipefail

# Master Closed-Loop Eval Queue on GPU 2 ONLY (EGL=2, default + shifted ONLY, ~8 GB VRAM)
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POL="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
MS_POL="$REPO_ROOT/exp/e42/followup/multiseed/policies"
MS_EV="$REPO_ROOT/exp/e42/followup/multiseed/closed_loop"
H_POL="$REPO_ROOT/exp/e42/followup/horizon_ablation/policies"
H_EV="$REPO_ROOT/exp/e42/followup/horizon_ablation/closed_loop"
CD_POL="$REPO_ROOT/exp/e42/followup/cross_embodiment/policies"
CD_EV="$REPO_ROOT/exp/e42/followup/cross_embodiment/closed_loop"

export CUDA_VISIBLE_DEVICES="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
export PYTHONPATH="$REPO_ROOT/exp"
export MPLCONFIGDIR="/tmp/mpl_cache_e42"
mkdir -p "$MPLCONFIGDIR"

eval_if_ready() {
  local BENCH="$1"
  local TAG="$2"
  local SEED="$3"
  local POL_DIR="$4"
  local EV_DIR="$5"
  if [ ! -f "$POL_DIR/last_ema.pt" ] || [ ! -f "$POL_DIR/best.pt" ]; then
    return 1
  fi
  if [ -f "$EV_DIR/default/test_summary.json" ] && [ -f "$EV_DIR/shifted/test_summary.json" ]; then
    return 0
  fi
  echo "=== [GPU2 EVAL] $BENCH / $TAG (seed=$SEED) START $(date) ==="
  for ATTEMPT in 1 2 3; do
    if "$PY" -u "$POL" --role eval --benchmark "$BENCH" --run-tag "$TAG" --seed "$SEED" \
      --checkpoint "$POL_DIR/best.pt" \
      --eval-root "$EV_DIR" \
      --protocols default shifted \
      --egl-id 2 --workers 8 --shard-size 25 --max-batch 24; then
      break
    fi
    echo "=== [GPU2 EVAL RETRY $ATTEMPT] $BENCH / $TAG failed, retrying in 15s $(date) ==="
    sleep 15
  done
  echo "=== [GPU2 EVAL] $BENCH / $TAG DONE $(date) ==="
  return 0
}

echo "=== [GPU 2 Master Eval Daemon] START $(date) ==="
# Run rounds until all local policies are evaluated (exits once all 19 local target evals are done)
TARGETS=(
  # Priority 1: Multi-Seed (8 policies)
  "combination|combo_relreuse_w6h5_s101|101|$MS_POL/combination/combo_relreuse_w6h5/seed_101|$MS_EV/combination/combo_relreuse_w6h5/seed_101"
  "combination|combo_noreuse_v2_w6_s101|101|$MS_POL/combination/combo_noreuse_v2_w6/seed_101|$MS_EV/combination/combo_noreuse_v2_w6/seed_101"
  "combination|combo_relreuse_w6h5_s202|202|$MS_POL/combination/combo_relreuse_w6h5/seed_202|$MS_EV/combination/combo_relreuse_w6h5/seed_202"
  "combination|combo_noreuse_v2_w6_s202|202|$MS_POL/combination/combo_noreuse_v2_w6/seed_202|$MS_EV/combination/combo_noreuse_v2_w6/seed_202"
  "chain|chain_relreuse_w4h3_s101|101|$MS_POL/chain/chain_relreuse_w4h3/seed_101|$MS_EV/chain/chain_relreuse_w4h3/seed_101"
  "chain|chain_noreuse_w4h3_s101|101|$MS_POL/chain/chain_noreuse_w4h3/seed_101|$MS_EV/chain/chain_noreuse_w4h3/seed_101"
  "chain|chain_relreuse_w4h3_s202|202|$MS_POL/chain/chain_relreuse_w4h3/seed_202|$MS_EV/chain/chain_relreuse_w4h3/seed_202"
  "chain|chain_noreuse_w4h3_s202|202|$MS_POL/chain/chain_noreuse_w4h3/seed_202|$MS_EV/chain/chain_noreuse_w4h3/seed_202"
  # Priority 2: Horizon Ablation (3 Combo + 5 Chain = 8 policies)
  "combination|habl_noreuse_w4h3|42|$H_POL/combination/noreuse_w4h3/seed_42|$H_EV/combination/noreuse_w4h3/seed_42"
  "combination|habl_noreuse_w6h5|42|$H_POL/combination/noreuse_w6h5/seed_42|$H_EV/combination/noreuse_w6h5/seed_42"
  "combination|habl_noreuse_w4h5|42|$H_POL/combination/noreuse_w4h5/seed_42|$H_EV/combination/noreuse_w4h5/seed_42"
  "chain|habl_relreuse_w4h3|42|$H_POL/chain/relreuse_w4h3/seed_42|$H_EV/chain/relreuse_w4h3/seed_42"
  "chain|habl_noreuse_w4h3|42|$H_POL/chain/noreuse_w4h3/seed_42|$H_EV/chain/noreuse_w4h3/seed_42"
  "chain|habl_relreuse_w6h3|42|$H_POL/chain/relreuse_w6h3/seed_42|$H_EV/chain/relreuse_w6h3/seed_42"
  "chain|habl_relreuse_w4h5|42|$H_POL/chain/relreuse_w4h5/seed_42|$H_EV/chain/relreuse_w4h5/seed_42"
  "chain|habl_noreuse_w6h5|42|$H_POL/chain/noreuse_w6h5/seed_42|$H_EV/chain/noreuse_w6h5/seed_42"
  # Priority 3: Cross-Domain (4 Combo + 4 Chain = 8 policies; Chain policies pulled from Colab HF)
  "combination|cd_same_domain|42|$CD_POL/combination/same_domain/seed_42|$CD_EV/combination/same_domain/seed_42"
  "combination|cd_cross_domain|42|$CD_POL/combination/cross_domain/seed_42|$CD_EV/combination/cross_domain/seed_42"
  "combination|cd_mixed_global|42|$CD_POL/combination/mixed_global/seed_42|$CD_EV/combination/mixed_global/seed_42"
  "combination|cd_noreuse|42|$CD_POL/combination/noreuse/seed_42|$CD_EV/combination/noreuse/seed_42"
  "chain|cd_same_domain|42|$CD_POL/chain/same_domain/seed_42|$CD_EV/chain/same_domain/seed_42"
  "chain|cd_cross_domain|42|$CD_POL/chain/cross_domain/seed_42|$CD_EV/chain/cross_domain/seed_42"
  "chain|cd_mixed_global|42|$CD_POL/chain/mixed_global/seed_42|$CD_EV/chain/mixed_global/seed_42"
  "chain|cd_noreuse|42|$CD_POL/chain/noreuse/seed_42|$CD_EV/chain/noreuse/seed_42"
)

while true; do
  PENDING=0
  DID_WORK=0
  for item in "${TARGETS[@]}"; do
    IFS='|' read -r BENCH TAG SEED POL_DIR EV_DIR <<< "$item"
    if [ -f "$EV_DIR/default/test_summary.json" ] && [ -f "$EV_DIR/shifted/test_summary.json" ]; then
      continue
    fi
    PENDING=$((PENDING + 1))
    if [ -f "$POL_DIR/last_ema.pt" ] && [ -f "$POL_DIR/best.pt" ]; then
      eval_if_ready "$BENCH" "$TAG" "$SEED" "$POL_DIR" "$EV_DIR"
      DID_WORK=1
    fi
  done
  if [ "$PENDING" -eq 0 ]; then
    echo "=== [GPU 2 Master Eval] ALL 24 TARGET EVALS COMPLETED $(date) ==="
    break
  fi
  if [ "$DID_WORK" -eq 0 ]; then
    sleep 60
  fi
done
