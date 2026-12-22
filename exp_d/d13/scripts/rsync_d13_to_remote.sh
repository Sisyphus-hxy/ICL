#!/usr/bin/env bash
# Sync strictly necessary D13 code, pretrained checkpoints, chunk caches, portable DROID val pack,
# and historical seed=42 baseline/diagnostic files to a remote GPU server via rsync.
#
# Default destination:
#   buaahuangxiangyun@10.132.26.166:/data4/buaahuangxiangyun/project/icl
#
# Modes / flags:
#   (default)              Sync Code (~15 MB) + D13 outputs & droid_val_packs (~9.5 GB)
#                          + Necessary historical s42 baselines/S5 metadata/diag caches (~5.7 GB)
#                          Total ~= 15.2 GB (skips 674 GB raw DROID cache & 59 GB LIBERO cache).
#   --d13-only             Sync ONLY Code (~15 MB) + D13 outputs & droid_val_packs (~9.5 GB).
#                          Use this if the remote already has historical baselines & LIBERO cache.
#   --with-libero-cache    Also sync LIBERO 4x4 patch cache (~59 GB, excludes unused *_cls.npy).
#                          Use this if the remote does NOT yet have caches/dinov2_reg_b14_s4_p4x4_liberogen.
#   --with-milestones      Also sync intermediate encoder_ema.pt milestones (~2.0 GB; skips 1.2 GB optimizer ckpts).
#   --results-only         Sync ONLY completed downstream diagnostics JSONs, policy best.pt/meta,
#                          and completed eval/ results (~305 MB; skips 1.3 GB d63 model caches & last_ema.pt).
#   --dry-run              Preview exact files & transfer size without sending anything.
#   --dest USER@HOST:PATH  Override remote destination.
#
# Examples:
#   bash exp_d/d13/scripts/rsync_d13_to_remote.sh --dry-run
#   bash exp_d/d13/scripts/rsync_d13_to_remote.sh
#   bash exp_d/d13/scripts/rsync_d13_to_remote.sh --results-only
#   bash exp_d/d13/scripts/rsync_d13_to_remote.sh --with-libero-cache
#   bash exp_d/d13/scripts/rsync_d13_to_remote.sh --d13-only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

REMOTE_HOST="${D13_REMOTE_HOST:-buaahuangxiangyun@10.132.26.166}"
REMOTE_ROOT="${D13_REMOTE_ROOT:-/data4/buaahuangxiangyun/project/icl}"
DEST="${REMOTE_HOST}:${REMOTE_ROOT}"

D13_ONLY=0
WITH_LIBERO_CACHE=0
WITH_MILESTONES=0
RESULTS_ONLY=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --d13-only)          D13_ONLY=1; shift ;;
    --with-libero-cache) WITH_LIBERO_CACHE=1; shift ;;
    --with-milestones)   WITH_MILESTONES=1; shift ;;
    --results-only)      RESULTS_ONLY=1; shift ;;
    --dry-run|-n)        DRY_RUN=1; shift ;;
    --dest)              DEST="$2"; REMOTE_HOST="${DEST%%:*}"; REMOTE_ROOT="${DEST#*:}"; shift 2 ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

cd "${REPO_ROOT}"

# Fast pre-flight check for required D13 pretrained artifacts
REQUIRED_D13=(
  "exp_d/d13/outputs/audit/data_and_budget_audit.json"
  "exp_d/d13/outputs/audit/droid30k_split_manifest.json"
  "exp_d/d13/outputs/audit/droid_val_packs.pt"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/encoder_ema.pt"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/chunk_cache_32x768.pt"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/latest_full.pt"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/encoder_ema.pt"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/chunk_cache_32x768.pt"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/latest_full.pt"
)

MISSING=0
for f in "${REQUIRED_D13[@]}"; do
  if [[ ! -f "$f" ]]; then
    echo "[MISSING] $f" >&2
    MISSING=1
  fi
done
if [[ "${MISSING}" -ne 0 ]]; then
  echo "ERROR: Required D13 artifacts above are not ready yet (wait for D13-LAM export / droid_val_packs.pt)." >&2
  exit 1
fi

RSYNC_COMMON=(
  -avR
  --partial
  --human-readable
  --info=progress2
)
if [[ "${DRY_RUN}" -eq 1 ]]; then
  RSYNC_COMMON+=(--dry-run --stats)
  echo "=== [DRY RUN] Previewing transfer -> ${DEST} ==="
else
  echo "=== Syncing D13 necessary files -> ${DEST} ==="
  ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_ROOT}'"
fi

if [[ "${RESULTS_ONLY}" -eq 1 ]]; then
  echo ""
  echo "[Results-Only] Syncing completed diagnostics JSONs, policy best.pt/meta & eval/ (~305 MB)"
  RES_PATHS=()
  for p in exp_d/d13/outputs/diagnostics exp_d/d13/outputs/policies exp_d/d13/outputs/eval; do
    [[ -d "$p" ]] && RES_PATHS+=("$p")
  done
  rsync "${RSYNC_COMMON[@]}" \
    --exclude='d63/model_*.pt' \
    --exclude='last_ema.pt' \
    --exclude='*.sock' \
    "${RES_PATHS[@]}" \
    "${DEST}/"
  echo ""
  echo "=== DONE (--results-only) ==="
  exit 0
fi

# ---------------------------------------------------------------------------
# 1. Code (~15 MB): strictly .py/.sh/.md under exp_d/ and exp/, excluding all outputs/caches
# ---------------------------------------------------------------------------
echo ""
echo "[1/4] Code (exp_d/ & exp/ scripts only, excluding outputs/ and __pycache__/)"
rsync "${RSYNC_COMMON[@]}" \
  --include='*/' \
  --include='*.py' \
  --include='*.sh' \
  --include='*.md' \
  --exclude='outputs/***' \
  --exclude='__pycache__/***' \
  --exclude='*.pyc' \
  --exclude='*' \
  exp_d exp \
  "${DEST}/"

# ---------------------------------------------------------------------------
# 2. D13 Pretrained Checkpoints, Exported Chunk Caches & Portable DROID Val Pack (~9.5 GB)
# ---------------------------------------------------------------------------
echo ""
echo "[2/4] D13 Pretrain Checkpoints, Chunk Caches, Audit & Portable DROID Val Pack (~9.5 GB)"
D13_FILES=(
  "exp_d/d13/outputs/audit/data_and_budget_audit.json"
  "exp_d/d13/outputs/audit/droid30k_split_manifest.json"
  "exp_d/d13/outputs/audit/droid_val_packs.pt"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/encoder_ema.pt"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/chunk_cache_32x768.pt"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/latest_full.pt"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/config.json"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/metrics.json"
  "exp_d/d13/outputs/pretrain/d13_reuse/seed42/health_gate.json"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/encoder_ema.pt"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/chunk_cache_32x768.pt"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/latest_full.pt"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/config.json"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/metrics.json"
  "exp_d/d13/outputs/pretrain/d13_lam/seed42/health_gate.json"
  "exp_d/d13/outputs/pretrain/stage1_shared/seed42/config.json"
  "exp_d/d13/outputs/pretrain/stage1_shared/seed42/metrics.json"
  "exp_d/d13/outputs/pretrain/stage1_shared/seed42/milestones/step_016000/encoder_ema.pt"
  "exp_d/d13/outputs/logs/step2_stage1.log"
  "exp_d/d13/outputs/logs/step3_health_d13_reuse.log"
  "exp_d/d13/outputs/logs/step3_health_d13_lam.log"
  "exp_d/d13/outputs/logs/step4_full_d13_reuse.log"
  "exp_d/d13/outputs/logs/step4_full_d13_lam.log"
)

if [[ "${WITH_MILESTONES}" -eq 1 ]]; then
  while IFS= read -r mf; do
    D13_FILES+=("$mf")
  done < <(find exp_d/d13/outputs/pretrain/d13_reuse/seed42/milestones \
                exp_d/d13/outputs/pretrain/d13_lam/seed42/milestones \
                -name 'encoder_ema.pt' 2>/dev/null | sort)
fi

EXISTING_D13=()
for p in "${D13_FILES[@]}"; do
  [[ -e "$p" ]] && EXISTING_D13+=("$p")
done
rsync "${RSYNC_COMMON[@]}" "${EXISTING_D13[@]}" "${DEST}/"

# Also sync any completed lightweight downstream diagnostics JSONs, policy best.pt/meta & eval/
RES_PATHS=()
for p in exp_d/d13/outputs/diagnostics exp_d/d13/outputs/policies exp_d/d13/outputs/eval; do
  [[ -d "$p" ]] && RES_PATHS+=("$p")
done
if [[ "${#RES_PATHS[@]}" -gt 0 ]]; then
  echo ""
  echo "[2b/4] Completed downstream diagnostics JSONs, policy best.pt/meta & eval/"
  rsync "${RSYNC_COMMON[@]}" \
    --exclude='d63/model_*.pt' \
    --exclude='last_ema.pt' \
    --exclude='*.sock' \
    "${RES_PATHS[@]}" \
    "${DEST}/"
fi

# ---------------------------------------------------------------------------
# 3. Strictly Necessary Historical s42 Baselines, S5 Actions & Diagnostic Metadata (~5.7 GB)
# ---------------------------------------------------------------------------
if [[ "${D13_ONLY}" -eq 0 ]]; then
  echo ""
  echo "[3/4] Historical s42 Baselines, LIBERO S5 Actions/Meta, Diagnostic Caches & DINOv2 (~5.7 GB)"
  HIST_FILES=(
    # Historical s42 official LIBERO closed-loop eval results (81 MB total, for 5-model paired stats)
    "exp_d/d5_2/outputs/dense_5hz/eval/h12/base_1_25hz/combination/seed42"
    "exp_d/d5_2/outputs/dense_5hz/eval/h12/base_1_25hz/chain/seed42"
    "exp_d/d2/outputs/eval/dino32_base/combination/seed42"
    "exp_d/d2/outputs/eval/dino32_base/chain/seed42"
    "exp_d/d3/outputs/eval/d3_cell_reuse/combination/seed42"
    "exp_d/d3/outputs/eval/d3_cell_reuse/chain/seed42"
    # Historical s42 encoders (2.4 GB total, for matched LIBERO+DROID multi_domain diagnostic)
    "exp_d/d2/outputs/pretrain/dino32_base/seed42/encoder_ema.pt"
    "exp_d/d2/outputs/pretrain/dino32_base/seed42/config.json"
    "exp_d/d2/outputs/pretrain/dino32_base/seed42/metrics.json"
    "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt"
    "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/latest_full.pt"
    "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/config.json"
    "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/metrics.json"
    # Lightweight LIBERO S5 split & 20Hz actions (202 MB total; skips multi-GB CLIP features)
    "exp/e30/outputs/cache/combination/actions_10d.npy"
    "exp/e30/outputs/cache/combination/episodes.json"
    "exp/e30/outputs/cache/combination/ep_lengths.npy"
    "exp/e30/outputs/cache/combination/frame_offsets.npy"
    "exp/e30/outputs/cache/combination/meta.json"
    "exp/e30/outputs/cache/combination/s5_split.json"
    "exp/e5/outputs/cache/action_offsets.npy"
    "exp/e5/outputs/cache/actions_10d.npy"
    "exp/e5/outputs/cache/cache_meta.json"
    "exp/e5/outputs/cache/episodes.json"
    "exp/e22/outputs/action_subsets_manifest.json"
    # Diagnostic reference files for libero_repr, d61, d63, d12 (~2.8 GB)
    "exp_d/d2/outputs/repr/chain_val_kinematics_e500_s42.npz"
    "exp/e34/outputs/repr_eval/combo_test_kinematics.npz"
    "exp_d/d6_1/outputs/gt/combo_fine_gt.pkl"
    "exp_d/d6_1/outputs/diag1_encoder_probe/encoder_probe_summary.json"
    "exp_d/d6_3/outputs/cache/shared_meta.pt"
    "exp_d/d6_3/outputs/cache/balanced_pools.pt"
    "exp_d/d6_3/outputs/cache/task_taxonomy_audit.json"
    "exp_d/d12/outputs/d12_summary.json"
    "exp_d/d12/outputs/phase0"
    # Frozen DINOv2 Reg-B/14 weights (331 MB, needed for online MuJoCo eval_cl.py)
    "dinov2/model/dinov2-with-registers-base"
    # LIBERO s4 manifest & shard metadata JSONs only (56 MB)
    "caches/dinov2_reg_b14_s4_liberogen/episodes_manifest.json"
  )
  for mf in caches/dinov2_reg_b14_s4_liberogen/shards/*_meta.json; do
    [[ -f "$mf" ]] && HIST_FILES+=("$mf")
  done

  EXISTING_HIST=()
  for p in "${HIST_FILES[@]}"; do
    [[ -e "$p" ]] && EXISTING_HIST+=("$p")
  done
  rsync "${RSYNC_COMMON[@]}" "${EXISTING_HIST[@]}" "${DEST}/"
else
  echo ""
  echo "[3/4] Skipping historical baselines & S5 metadata (--d13-only)."
fi

# ---------------------------------------------------------------------------
# 4. Optional: LIBERO 4x4 Patch Cache (~59 GB; skips unused *_cls.npy)
# ---------------------------------------------------------------------------
if [[ "${WITH_LIBERO_CACHE}" -eq 1 ]]; then
  echo ""
  echo "[4/4] LIBERO 4x4 Patch Cache (~59 GB, patches + manifests only; skipping *_cls.npy)"
  LIB_FILES=(
    "caches/dinov2_reg_b14_s4_p4x4_liberogen/episodes_manifest.json"
    "caches/dinov2_reg_b14_s4_p4x4_liberogen/meta.json"
    "caches/dinov2_reg_b14_s4_p4x4_liberogen/verification_report.json"
  )
  for f in caches/dinov2_reg_b14_s4_p4x4_liberogen/shards/*_patches.npy \
           caches/dinov2_reg_b14_s4_p4x4_liberogen/shards/*_meta.json; do
    [[ -f "$f" ]] && LIB_FILES+=("$f")
  done
  rsync "${RSYNC_COMMON[@]}" "${LIB_FILES[@]}" "${DEST}/"
else
  echo ""
  echo "[4/4] Skipping 59 GB LIBERO 4x4 cache (pass --with-libero-cache if remote doesn't have caches/dinov2_reg_b14_s4_p4x4_liberogen)."
fi

echo ""
echo "=== DONE ==="
echo "On remote (${REMOTE_HOST}:${REMOTE_ROOT}), run downstream diagnostics + 5% S5 policy + N=1,000 MuJoCo eval + report:"
echo "  cd ${REMOTE_ROOT}"
echo "  # Adjust D13_PYTHON_BIN / E29_LIBERO_PYTHON if your remote venv paths differ, and pass 2 GPU UUIDs + EGL IDs:"
echo "  bash exp_d/d13/scripts/run_d13_downstream.sh <GPU_UUID_A> <EGL_A> <GPU_UUID_B> <EGL_B>"
echo "  \${D13_PYTHON_BIN:-bpp/env/bpp-sm120/bin/python} -u -m exp_d.d13.analyze_and_report --seed 42"
