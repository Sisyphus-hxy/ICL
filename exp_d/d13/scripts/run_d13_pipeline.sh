#!/usr/bin/env bash
# D13 End-to-End Orchestration Pipeline (tmux-ready; exits cleanly on completion).
#
# Usage:
#   bash exp_d/d13/scripts/run_d13_pipeline.sh \
#     <GPU_UUID_A> <EGL_A> <GPU_UUID_B> <EGL_B> [DROID_CACHE_DIR]
#
# Example (using physical GPUs 2 & 5 RTX 6000D, 85 GiB VRAM each):
#   tmux new-session -d -s d13_main \
#     "bash exp_d/d13/scripts/run_d13_pipeline.sh \
#       GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 2 \
#       GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5 5 \
#       /data2/huangxiangyun/project/icl/caches/dinov2_reg_b14_s3_p4x4_droid30k; exit"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PY="${D13_PYTHON_BIN:-${REPO_ROOT}/bpp/env/bpp-sm120/bin/python}"
GPU_A="${1:?Missing GPU_UUID_A}"
EGL_A="${2:?Missing EGL_A}"
GPU_B="${3:?Missing GPU_UUID_B}"
EGL_B="${4:?Missing EGL_B}"
DROID_CACHE="${5:-${D13_DROID_CACHE_DIR:-}}"

SEED="${D13_SEED:-42}"
SAMPLING_MODE="${D13_SAMPLING_MODE:-balanced}"
P_LIBERO="${D13_P_LIBERO:-0.50}"
Y_RMS_MODE="${D13_Y_RMS_MODE:-per_domain}"
DROID_STORAGE="${D13_DROID_STORAGE:-auto}"
LIBERO_STORAGE="${D13_LIBERO_STORAGE:-auto}"
DROID_SLAB_DEVICE="${D13_DROID_SLAB_DEVICE:-auto}"
DROID_SLAB_GB_A="${D13_DROID_SLAB_GB_A:-13.5}"
DROID_SLAB_GB_B="${D13_DROID_SLAB_GB_B:-15.0}"
DROID_SLAB_REFRESH="${D13_DROID_SLAB_REFRESH_STEPS:-384}"
LOG_DIR="${REPO_ROOT}/exp_d/d13/outputs/logs"
mkdir -p "${LOG_DIR}/matplotlib"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
export MPLCONFIGDIR="${LOG_DIR}/matplotlib"

DROID_ARG=()
if [[ -n "${DROID_CACHE}" ]]; then
  DROID_ARG=(--droid-cache-dir "${DROID_CACHE}")
fi

echo "=== [D13 Step 1] Data & Budget Audit ==="
"${PY}" -u -m exp_d.d13.audit_data \
  --sampling-mode "${SAMPLING_MODE}" \
  --p-libero "${P_LIBERO}" \
  "${DROID_ARG[@]}" | tee "${LOG_DIR}/step1_audit.log"

echo "=== [D13 Step 2] Shared Multi-Source Stage-1 LAM Bootstrap (GPU B: ${GPU_B}) ==="
CUDA_VISIBLE_DEVICES="${GPU_B}" "${PY}" -u -m exp_d.d13.pretrain \
  --stage stage1 \
  --seed "${SEED}" \
  --sampling-mode "${SAMPLING_MODE}" \
  --p-libero "${P_LIBERO}" \
  --y-rms-mode "${Y_RMS_MODE}" \
  --libero-storage "${LIBERO_STORAGE}" \
  --droid-storage "${DROID_STORAGE}" \
  --droid-slab-device "${DROID_SLAB_DEVICE}" \
  --droid-slab-gb "${DROID_SLAB_GB_B}" \
  --droid-slab-refresh-steps "${DROID_SLAB_REFRESH}" \
  "${DROID_ARG[@]}" 2>&1 | tee "${LOG_DIR}/step2_stage1.log"

echo "=== [D13 Step 3] Parallel Short-Run Health Check: D13-LAM (GPU A) & D13-Reuse (GPU B) ==="
CUDA_VISIBLE_DEVICES="${GPU_A}" "${PY}" -u -m exp_d.d13.pretrain \
  --stage variant --variant d13_lam --phase health_check \
  --seed "${SEED}" --sampling-mode "${SAMPLING_MODE}" --p-libero "${P_LIBERO}" \
  --y-rms-mode "${Y_RMS_MODE}" --libero-storage "${LIBERO_STORAGE}" --droid-storage "${DROID_STORAGE}" \
  --droid-slab-device "${DROID_SLAB_DEVICE}" --droid-slab-gb "${DROID_SLAB_GB_A}" \
  --droid-slab-refresh-steps "${DROID_SLAB_REFRESH}" \
  "${DROID_ARG[@]}" > "${LOG_DIR}/step3_health_d13_lam.log" 2>&1 &
PID_A=$!

CUDA_VISIBLE_DEVICES="${GPU_B}" "${PY}" -u -m exp_d.d13.pretrain \
  --stage variant --variant d13_reuse --phase health_check \
  --seed "${SEED}" --sampling-mode "${SAMPLING_MODE}" --p-libero "${P_LIBERO}" \
  --y-rms-mode "${Y_RMS_MODE}" --libero-storage "${LIBERO_STORAGE}" --droid-storage "${DROID_STORAGE}" \
  --droid-slab-device "${DROID_SLAB_DEVICE}" --droid-slab-gb "${DROID_SLAB_GB_B}" \
  --droid-slab-refresh-steps "${DROID_SLAB_REFRESH}" \
  "${DROID_ARG[@]}" > "${LOG_DIR}/step3_health_d13_reuse.log" 2>&1 &
PID_B=$!

wait "${PID_A}"
wait "${PID_B}"

# Verify both health gates passed before running full scaled budget
"${PY}" -c "
import json, pathlib, sys
for v in ('d13_lam', 'd13_reuse'):
    g = json.loads((pathlib.Path('${REPO_ROOT}/exp_d/d13/outputs/pretrain') / v / 'seed${SEED}' / 'health_gate.json').read_text())
    print(v, 'health_gate:', g)
    if not g['passed']:
        sys.exit(f'Health gate FAILED for {v}: {g}')
"

echo "=== [D13 Step 4] Parallel Full Scaled Pretraining: D13-LAM (GPU A) & D13-Reuse (GPU B) ==="
CUDA_VISIBLE_DEVICES="${GPU_A}" "${PY}" -u -m exp_d.d13.pretrain \
  --stage variant --variant d13_lam --phase full \
  --seed "${SEED}" --sampling-mode "${SAMPLING_MODE}" --p-libero "${P_LIBERO}" \
  --y-rms-mode "${Y_RMS_MODE}" --libero-storage "${LIBERO_STORAGE}" --droid-storage "${DROID_STORAGE}" \
  --droid-slab-device "${DROID_SLAB_DEVICE}" --droid-slab-gb "${DROID_SLAB_GB_A}" \
  --droid-slab-refresh-steps "${DROID_SLAB_REFRESH}" \
  "${DROID_ARG[@]}" > "${LOG_DIR}/step4_full_d13_lam.log" 2>&1 &
PID_A=$!

CUDA_VISIBLE_DEVICES="${GPU_B}" "${PY}" -u -m exp_d.d13.pretrain \
  --stage variant --variant d13_reuse --phase full \
  --seed "${SEED}" --sampling-mode "${SAMPLING_MODE}" --p-libero "${P_LIBERO}" \
  --y-rms-mode "${Y_RMS_MODE}" --libero-storage "${LIBERO_STORAGE}" --droid-storage "${DROID_STORAGE}" \
  --droid-slab-device "${DROID_SLAB_DEVICE}" --droid-slab-gb "${DROID_SLAB_GB_B}" \
  --droid-slab-refresh-steps "${DROID_SLAB_REFRESH}" \
  "${DROID_ARG[@]}" > "${LOG_DIR}/step4_full_d13_reuse.log" 2>&1 &
PID_B=$!

wait "${PID_A}"
wait "${PID_B}"

echo "=== [D13 Step 5] Parallel Frozen Representation Diagnostics + Downstream Policies & Closed-Loop Eval ==="
bash "${REPO_ROOT}/exp_d/d13/scripts/run_d13_downstream.sh" \
  "${GPU_A}" "${EGL_A}" "${GPU_B}" "${EGL_B}" "${DROID_CACHE}"

echo "=== [D13 Step 6] Final Aggregation, Statistics, Figures & REPORT.md ==="
"${PY}" -u -m exp_d.d13.analyze_and_report --seed "${SEED}" 2>&1 | tee "${LOG_DIR}/step6_report.log"
echo "=== [D13 PIPELINE COMPLETE] ==="
