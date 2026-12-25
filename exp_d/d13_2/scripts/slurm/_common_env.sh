#!/usr/bin/env bash
# Shared environment, EGL auto-detection, and parallel 2-protocol LIBERO eval launcher
# (Default 500 + Shifted 500 ONLY; no CF, no NoDemo) for D13.2 Slurm single-GPU jobs.

set -euo pipefail

unset LD_LIBRARY_PATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
if [[ -d "${REPO_ROOT}/exp_d/d13_2/outputs/logs/.pylibs" ]]; then
  export MSGPACK_PUREPYTHON="${MSGPACK_PUREPYTHON:-1}"
  export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/exp_d/d13_2/outputs/logs/.pylibs"
fi
if [[ -x "${REPO_ROOT}/env/train/e4_chain/bin/python" ]]; then
  export PY="${D13_2_PYTHON_BIN:-${REPO_ROOT}/env/train/e4_chain/bin/python}"
  export LIBERO_PY="${E29_LIBERO_PYTHON:-${REPO_ROOT}/env/libero/.conda/bin/python}"
  export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/env/libero/config}"
else
  export PY="${D13_2_PYTHON_BIN:-${REPO_ROOT}/bpp/env/bpp-sm120/bin/python}"
  export LIBERO_PY="${E29_LIBERO_PYTHON:-${REPO_ROOT}/bpp/env/bpp-sm120/bin/python}"
fi
export E29_LIBERO_PYTHON="${LIBERO_PY}"
export D13_PYTHON_BIN="${PY}"
export D13_2_PYTHON_BIN="${PY}"
export D13_DROID_CACHE_DIR="${D13_DROID_CACHE_DIR:-${REPO_ROOT}/caches/dinov2_reg_b14_s3_p4x4_droid}"
export MPLCONFIGDIR="${REPO_ROOT}/exp_d/d13_2/outputs/logs/matplotlib"
export SLURM_LOG_DIR="${REPO_ROOT}/exp_d/d13_2/outputs/logs/slurm"

mkdir -p "${MPLCONFIGDIR}" "${SLURM_LOG_DIR}"
cd "${REPO_ROOT}"

resolve_gpu_uuid_and_egl() {
  local SPEC="$1"
  nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v target="${SPEC}" '
    $1 == target || $2 == target { print $1, $2; found=1; exit }
    END { if (!found) exit 1 }
  '
}

print_job_header() {
  local LABEL="$1"
  echo "========================================================================"
  echo "[D13.2 Slurm] ${LABEL} | $(date '+%F %T %Z')"
  echo "  Host          : $(hostname)"
  echo "  SLURM_JOB_ID  : ${SLURM_JOB_ID:-none}"
  echo "  CUDA_VISIBLE  : ${CUDA_VISIBLE_DEVICES:-unset}"
  echo "  CPUs / Mem    : ${SLURM_CPUS_PER_TASK:-unset} / ${SLURM_MEM_PER_NODE:-unset} MB"
  nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
  echo "========================================================================"
}

detect_egl_id() {
  if [[ -n "${D13_2_EGL_ID:-}" ]]; then
    echo "${D13_2_EGL_ID}"
    return 0
  fi
  local EID
  EID="$(CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl "${LIBERO_PY}" -c '
import ctypes
from OpenGL import EGL
from OpenGL.EGL.EXT.device_base import eglQueryDevicesEXT, eglQueryDeviceStringEXT
devs = (EGL.EGLDeviceEXT * 16)()
num = EGL.EGLint()
eglQueryDevicesEXT(16, devs, ctypes.byref(num))
found = 0
for i in range(num.value):
    exts = eglQueryDeviceStringEXT(devs[i], EGL.EGL_EXTENSIONS)
    if exts and b"EGL_NV_device_cuda" in exts:
        found = i
        break
print(found)
' 2>/dev/null | tail -n 1 || echo 0)"
  if [[ ! "${EID}" =~ ^[0-9]+$ ]]; then
    EID=0
  fi
  echo "${EID}"
}

ensure_libero_cfg_once() {
  "${PY}" -c "from e20.run_eval_suite import _ensure_libero_cfg; print('[D13.2] libero_cfg:', _ensure_libero_cfg())"
}

run_2proto_libero_eval_parallel() {
  # Default (500) + Shifted (500) concurrently on single GPU (NO CF, NO NoDemo!)
  local MODEL="$1"
  local BM="$2"
  local SEED="$3"
  local EGL_ID="$4"
  local W_DEF="${5:-12}"
  local W_SHF="${6:-12}"

  ensure_libero_cfg_once

  local TAG="${MODEL}_${BM}_s${SEED}"
  echo "[D13.2 EvalParallel] Launching Default + Shifted for ${TAG} (EGL=${EGL_ID}, workers=${W_DEF}/${W_SHF}) @ $(date '+%T')"

  local LOG_DEF="${SLURM_LOG_DIR}/${TAG}_default_${SLURM_JOB_ID:-local}.log"
  local LOG_SHF="${SLURM_LOG_DIR}/${TAG}_shifted_${SLURM_JOB_ID:-local}.log"

  "${PY}" -u -m exp_d.d13_2.eval_cl \
    --role eval --model "${MODEL}" --benchmark "${BM}" --seed "${SEED}" \
    --protocols default --egl-id "${EGL_ID}" --workers "${W_DEF}" --shard-size 10 --max-batch 32 \
    > "${LOG_DEF}" 2>&1 &
  local PID_DEF=$!
  sleep 4

  "${PY}" -u -m exp_d.d13_2.eval_cl \
    --role eval --model "${MODEL}" --benchmark "${BM}" --seed "${SEED}" \
    --protocols shifted --egl-id "${EGL_ID}" --workers "${W_SHF}" --shard-size 10 --max-batch 32 \
    > "${LOG_SHF}" 2>&1 &
  local PID_SHF=$!

  local RC_DEF=0
  local RC_SHF=0
  wait "${PID_DEF}" || RC_DEF=$?
  wait "${PID_SHF}" || RC_SHF=$?

  if [[ "${RC_DEF}" -ne 0 ]]; then
    echo "[D13.2 EvalParallel ERROR] default failed (rc=${RC_DEF}), tail ${LOG_DEF}:" >&2
    tail -n 30 "${LOG_DEF}" >&2 || true
    return "${RC_DEF}"
  fi
  if [[ "${RC_SHF}" -ne 0 ]]; then
    echo "[D13.2 EvalParallel ERROR] shifted failed (rc=${RC_SHF}), tail ${LOG_SHF}:" >&2
    tail -n 30 "${LOG_SHF}" >&2 || true
    return "${RC_SHF}"
  fi
  echo "[D13.2 EvalParallel] Default + Shifted COMPLETE for ${TAG} @ $(date '+%T')"
}
