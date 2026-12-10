#!/usr/bin/env bash
set -euo pipefail

# Evaluates all 4 seed-101 Multi-Seed policies + Horizon Ablation noreuse_w4h3 Combination (GPU 2, EGL=2)
REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
POL="$REPO_ROOT/exp/e42/train_eval_wholevid_policy.py"
MS_POL="$REPO_ROOT/exp/e42/followup/multiseed/policies"
MS_EV="$REPO_ROOT/exp/e42/followup/multiseed/closed_loop"
H_POL="$REPO_ROOT/exp/e42/followup/horizon_ablation/policies"
H_EV="$REPO_ROOT/exp/e42/followup/horizon_ablation/closed_loop"

export CUDA_VISIBLE_DEVICES="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [GPU 2 Closed-Loop Eval Queue: Multi-Seed s101 + H-Abl] START $(date) ==="

"$PY" -u "$POL" --role eval --benchmark combination --run-tag "combo_relreuse_w6h5_s101" --seed 101 \
  --checkpoint "$MS_POL/combination/combo_relreuse_w6h5/seed_101/best.pt" \
  --eval-root "$MS_EV/combination/combo_relreuse_w6h5/seed_101" \
  --protocols default shifted \
  --egl-id 2 --workers 16 --shard-size 25 --max-batch 24

"$PY" -u "$POL" --role eval --benchmark combination --run-tag "combo_noreuse_v2_w6_s101" --seed 101 \
  --checkpoint "$MS_POL/combination/combo_noreuse_v2_w6/seed_101/best.pt" \
  --eval-root "$MS_EV/combination/combo_noreuse_v2_w6/seed_101" \
  --protocols default shifted \
  --egl-id 2 --workers 16 --shard-size 25 --max-batch 24

"$PY" -u "$POL" --role eval --benchmark chain --run-tag "chain_relreuse_w4h3_s101" --seed 101 \
  --checkpoint "$MS_POL/chain/chain_relreuse_w4h3/seed_101/best.pt" \
  --eval-root "$MS_EV/chain/chain_relreuse_w4h3/seed_101" \
  --protocols default shifted \
  --egl-id 2 --workers 16 --shard-size 25 --max-batch 24

"$PY" -u "$POL" --role eval --benchmark chain --run-tag "chain_noreuse_w4h3_s101" --seed 101 \
  --checkpoint "$MS_POL/chain/chain_noreuse_w4h3/seed_101/best.pt" \
  --eval-root "$MS_EV/chain/chain_noreuse_w4h3/seed_101" \
  --protocols default shifted \
  --egl-id 2 --workers 16 --shard-size 25 --max-batch 24

"$PY" -u "$POL" --role eval --benchmark combination --run-tag "habl_noreuse_w4h3" --seed 42 \
  --checkpoint "$H_POL/combination/noreuse_w4h3/seed_42/best.pt" \
  --eval-root "$H_EV/combination/noreuse_w4h3/seed_42" \
  --protocols default shifted \
  --egl-id 2 --workers 16 --shard-size 25 --max-batch 24

echo "=== [GPU 2 Closed-Loop Eval Queue: Multi-Seed s101 + H-Abl] DONE $(date) ==="
