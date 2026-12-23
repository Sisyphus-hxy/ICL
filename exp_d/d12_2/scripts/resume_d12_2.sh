#!/usr/bin/env bash
# D12.2 — Minimal NoReuse Ablation: Resume / Finish Script (Phase 3 + Phase 4)
#
# Already completed (auto-skipped if files exist):
#   - Phase 0 : Audit (`outputs/phase0/phase0_audit.json`)
#   - Phase 1 : Pretrain D12.2-NoReuse 4K->16K (`outputs/pretrain/d12_2_noreuse/seed42/encoder_ema.pt`)
#   - Phase 2a: Export ungated & gated caches (`outputs/caches/d12_2_noreuse/chunk_cache_{ungated,gated}_32x768.pt`)
#   - Phase 2b: repr_stats, d61, d63, cell_region (`outputs/diagnostics/{repr_stats,d61,d63,cell_region}/`)
#
# Usage:
#   bash exp_d/d12_2/scripts/resume_d12_2.sh [MODE] [GPU_SPEC] [EGL_ID] [WORKERS]
#
# Examples:
#   bash exp_d/d12_2/scripts/resume_d12_2.sh all   0 0 16        # Finish Combo + Chain + Eval + 0E/0F + Analyze
#   bash exp_d/d12_2/scripts/resume_d12_2.sh combo 0 0 16        # Train + Eval Combination only
#   bash exp_d/d12_2/scripts/resume_d12_2.sh chain 1 1 16        # Train + Eval Goal Chain only
#   bash exp_d/d12_2/scripts/resume_d12_2.sh post  0 0 16        # Run 0E-KV + 0F + Phase 4 analysis only
#
# Environment overrides:
#   REPO_ROOT (default: auto-detected from script location)
#   PY        (default: $REPO_ROOT/bpp/env/bpp-sm120/bin/python)
#   SHARD_SIZE (default: 25)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$DEFAULT_REPO}"

MODE="${1:-all}"
GPU_SPEC="${2:-0}"
EGL_ID="${3:-0}"
WORKERS="${4:-16}"
SHARD_SIZE="${SHARD_SIZE:-25}"
PY="${PY:-${REPO_ROOT}/bpp/env/bpp-sm120/bin/python}"

cd "$REPO_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_SPEC"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"

echo "[D12.2 Resume] START mode=${MODE} GPU=${CUDA_VISIBLE_DEVICES} EGL=${EGL_ID} workers=${WORKERS} $(date -Iseconds)"
echo "[D12.2 Resume] REPO_ROOT=${REPO_ROOT} | PY=${PY}"

# Sanity-check required completed Phase 1/2 artifacts
REQ_FILES=(
  "exp_d/d12_2/outputs/pretrain/d12_2_noreuse/seed42/encoder_ema.pt"
  "exp_d/d12_2/outputs/caches/d12_2_noreuse/chunk_cache_gated_32x768.pt"
)
for f in "${REQ_FILES[@]}"; do
  if [ ! -f "$f" ]; then
    echo "[ERROR] Missing required artifact: $f" >&2
    exit 1
  fi
done

run_combo() {
  echo "[D12.2] Phase 3a: Train Combination policy (noreuse_gated, seed=42)..."
  "$PY" -u exp_d/d12_2/train_policy.py --benchmark combination --seed 42
  echo "[D12.2] Phase 3c: Eval Combination (N=1000 + CF + NoDemo, EGL=${EGL_ID})..."
  "$PY" -u exp_d/d12_2/eval_cl.py --role eval --benchmark combination --seed 42 \
    --egl-id "$EGL_ID" --workers "$WORKERS" --shard-size "$SHARD_SIZE"
}

run_chain() {
  echo "[D12.2] Phase 3b: Train Goal Chain policy (noreuse_gated, seed=42)..."
  "$PY" -u exp_d/d12_2/train_policy.py --benchmark chain --seed 42
  echo "[D12.2] Phase 3d: Eval Goal Chain (N=1000 + CF + NoDemo, EGL=${EGL_ID})..."
  "$PY" -u exp_d/d12_2/eval_cl.py --role eval --benchmark chain --seed 42 \
    --egl-id "$EGL_ID" --workers "$WORKERS" --shard-size "$SHARD_SIZE"
}

run_post() {
  echo "[D12.2] Phase 3e: Policy diagnostics (0E-KV & 0F)..."
  "$PY" -u exp_d/d12_2/run_diagnostics.py --stages phase0e phase0f
  echo "[D12.2] Phase 4: Core attribution stats & CSV/JSON export..."
  "$PY" -u exp_d/d12_2/analyze_d12_2.py
}

case "$MODE" in
  all)
    run_combo
    run_chain
    run_post
    ;;
  combo)
    run_combo
    ;;
  chain)
    run_chain
    ;;
  post)
    run_post
    ;;
  *)
    echo "Unknown mode: $MODE (expected: all | combo | chain | post)" >&2
    exit 1
    ;;
esac

echo "[D12.2 Resume] DONE mode=${MODE} $(date -Iseconds)"
