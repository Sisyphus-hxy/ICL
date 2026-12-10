#!/usr/bin/env bash
set -euo pipefail

GPU_UUID="$1"
SEED="$2"

REPO_ROOT="/data2/huangxiangyun/project/icl"
PY="$REPO_ROOT/bpp/env/bpp-sm120/bin/python"
PRETRAIN="$REPO_ROOT/exp/e42/pretrain_wholevid_reuse.py"
OUT_BASE="$REPO_ROOT/exp/e42/followup/multiseed/encoders"

E34D_CKPT="$REPO_ROOT/exp/e34/phase_c/outputs/encoders/D_multi_domainmean/seed_42/last_ema.pt"
RELV2_CKPT="$REPO_ROOT/exp/e42/outputs/encoders/rel_reuse_v2/seed_42/last_ema.pt"

export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONPATH="$REPO_ROOT/exp"

echo "=== [Multi-Seed Encoders] SEED=$SEED GPU=$GPU_UUID START $(date) ==="

# 1. Goal Chain pair: WholeVid-RelReuse (W=4, H=3, E34-D base)
"$PY" -u "$PRETRAIN" \
  --run-tag "chain_relreuse_w4h3" \
  --mode relreuse \
  --seed "$SEED" \
  --init-ckpt "$E34D_CKPT" \
  --lookahead-window 4 \
  --num-horizons 3 \
  --total-steps 16000 \
  --output-dir "$OUT_BASE/chain_relreuse_w4h3/seed_${SEED}" \
  --skip-if-done

# 2. Goal Chain pair: WholeVid-NoReuse (W=4, H=3, E34-D base)
"$PY" -u "$PRETRAIN" \
  --run-tag "chain_noreuse_w4h3" \
  --mode noreuse \
  --seed "$SEED" \
  --init-ckpt "$E34D_CKPT" \
  --lookahead-window 4 \
  --num-horizons 3 \
  --total-steps 16000 \
  --output-dir "$OUT_BASE/chain_noreuse_w4h3/seed_${SEED}" \
  --skip-if-done

# 3. Combination pair: WholeVid-RelReuse (W=6, H=5, Rel-Reuse-v2 base)
"$PY" -u "$PRETRAIN" \
  --run-tag "combo_relreuse_w6h5" \
  --mode relreuse \
  --seed "$SEED" \
  --init-ckpt "$RELV2_CKPT" \
  --lookahead-window 6 \
  --num-horizons 5 \
  --total-steps 16000 \
  --output-dir "$OUT_BASE/combo_relreuse_w6h5/seed_${SEED}" \
  --skip-if-done

# 4. Combination pair: WholeVid-NoReuse-v2 (W=6, H=3, Rel-Reuse-v2 base — exact match to seed 42)
"$PY" -u "$PRETRAIN" \
  --run-tag "combo_noreuse_v2_w6" \
  --mode noreuse \
  --seed "$SEED" \
  --init-ckpt "$RELV2_CKPT" \
  --lookahead-window 6 \
  --num-horizons 3 \
  --total-steps 16000 \
  --output-dir "$OUT_BASE/combo_noreuse_v2_w6/seed_${SEED}" \
  --skip-if-done

echo "=== [Multi-Seed Encoders] SEED=$SEED DONE $(date) ==="
