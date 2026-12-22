#!/usr/bin/env bash
# D13 Downstream Diagnostics, 5% S5 Policy Training & Official N=1,000 Closed-Loop Evaluation.
# Runs D13-LAM on GPU A and D13-Reuse on GPU B strictly in parallel.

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
WORKERS="${D13_EVAL_WORKERS:-10}"
LOG_DIR="${REPO_ROOT}/exp_d/d13/outputs/logs"
mkdir -p "${LOG_DIR}/matplotlib"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
export MPLCONFIGDIR="${LOG_DIR}/matplotlib"

DROID_ARG=()
if [[ -n "${DROID_CACHE}" ]]; then
  DROID_ARG=(--droid-cache-dir "${DROID_CACHE}")
fi

_run_arm() {
  local MODEL="$1"
  local GPU="$2"
  local EGL="$3"

  echo "[D13 Downstream:${MODEL}] Pre-policy frozen diagnostics (multi_domain, libero_repr, d61, d63)"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u -m exp_d.d13.eval_diagnostics \
    --models "${MODEL}" \
    --stages multi_domain libero_repr d61 d63 \
    --seed "${SEED}" \
    "${DROID_ARG[@]}"

  for BM in combination chain; do
    echo "[D13 Downstream:${MODEL}/${BM}] Training 37.54M D2CompactPolicy (seed=${SEED}, 5% S5)"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u -m exp_d.d13.train_policy \
      --model "${MODEL}" --benchmark "${BM}" --seed "${SEED}"

    echo "[D13 Downstream:${MODEL}/${BM}] Official MuJoCo N=1,000 + CF + NoDemo (EGL=${EGL})"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u -m exp_d.d13.eval_cl \
      --role eval --model "${MODEL}" --benchmark "${BM}" --seed "${SEED}" \
      --egl-id "${EGL}" --workers "${WORKERS}"
  done

  echo "[D13 Downstream:${MODEL}] Post-policy Phase 0E-KV & Phase 0F diagnostics"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PY}" -u -m exp_d.d13.eval_diagnostics \
    --models "${MODEL}" \
    --stages phase0e phase0f \
    --seed "${SEED}" \
    "${DROID_ARG[@]}"
}

_run_arm d13_lam "${GPU_A}" "${EGL_A}" > "${LOG_DIR}/downstream_d13_lam.log" 2>&1 &
PID_A=$!

_run_arm d13_reuse "${GPU_B}" "${EGL_B}" > "${LOG_DIR}/downstream_d13_reuse.log" 2>&1 &
PID_B=$!

wait "${PID_A}"
wait "${PID_B}"

# Also run multi_domain diagnostic on historical LIBERO-only baselines for matched LIBERO+DROID comparison
CUDA_VISIBLE_DEVICES="${GPU_A}" "${PY}" -u -m exp_d.d13.eval_diagnostics \
  --models lam_base d3_cell_reuse \
  --stages multi_domain \
  --seed "${SEED}" \
  "${DROID_ARG[@]}" > "${LOG_DIR}/diag_baselines_multi_domain.log" 2>&1
