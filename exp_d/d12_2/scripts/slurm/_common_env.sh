#!/usr/bin/env bash
# Shared environment, EGL auto-detection, and parallel 4-protocol eval launcher
# for D12.2 Slurm single-GPU jobs (< 1 day).

set -euo pipefail

unset LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export REPO_ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
export PY="${REPO_ROOT}/env/train/e4_chain/bin/python"
export LIBERO_PY="${REPO_ROOT}/env/libero/.conda/bin/python"
export E29_LIBERO_PYTHON="${LIBERO_PY}"
export LIBERO_CONFIG_PATH="${REPO_ROOT}/env/libero/config"
export MPLCONFIGDIR="${REPO_ROOT}/exp_d/d12_2/outputs/logs/matplotlib"
export SLURM_LOG_DIR="${REPO_ROOT}/exp_d/d12_2/outputs/logs/slurm"

mkdir -p "${MPLCONFIGDIR}" "${SLURM_LOG_DIR}"
cd "${REPO_ROOT}"

print_job_header() {
  local LABEL="$1"
  echo "========================================================================"
  echo "[D12.2 Slurm] ${LABEL} | $(date '+%F %T %Z')"
  echo "  Host          : $(hostname)"
  echo "  SLURM_JOB_ID  : ${SLURM_JOB_ID:-none}"
  echo "  CUDA_VISIBLE  : ${CUDA_VISIBLE_DEVICES:-unset}"
  echo "  SLURM_STEP_GPU: ${SLURM_STEP_GPUS:-unset}"
  echo "  CPUs / Mem    : ${SLURM_CPUS_PER_TASK:-unset} / ${SLURM_MEM_PER_NODE:-unset} MB"
  nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
  echo "========================================================================"
}

detect_egl_id() {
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
  "${PY}" -c "from e20.run_eval_suite import _ensure_libero_cfg; print('[D12.2] libero_cfg:', _ensure_libero_cfg())"
}

run_4proto_eval_parallel() {
  # Usage:
  #   run_4proto_eval_parallel <BENCHMARK> <SEED> <EGL_ID> <W_DEF> <W_SHF> <W_CF> <W_ND>
  local BM="$1"
  local SEED="$2"
  local EGL_ID="$3"
  local W_DEF="$4"
  local W_SHF="$5"
  local W_CF="$6"
  local W_ND="$7"

  ensure_libero_cfg_once

  local CF_SHARD=5
  local CF_BATCH=24
  if [[ "${BM}" == "chain" ]]; then
    CF_SHARD=10
    CF_BATCH=32
  fi

  echo "[D12.2 EvalParallel] Launching 4 protocols concurrently for noreuse_gated/${BM}/s${SEED} (EGL=${EGL_ID}, workers=${W_DEF}/${W_SHF}/${W_CF}/${W_ND}) @ $(date '+%T')"

  local PIDS=()
  local NAMES=()

  _launch_one() {
    local PROTO="$1"
    local W="$2"
    local SHARD="$3"
    local MB="$4"
    local LOG="${SLURM_LOG_DIR}/noreuse_${BM}_s${SEED}_${PROTO}_${SLURM_JOB_ID:-local}.log"
    "${PY}" -u exp_d/d12_2/eval_cl.py \
      --role eval \
      --benchmark "${BM}" \
      --seed "${SEED}" \
      --protocols "${PROTO}" \
      --egl-id "${EGL_ID}" \
      --workers "${W}" \
      --shard-size "${SHARD}" \
      --max-batch "${MB}" > "${LOG}" 2>&1 &
    PIDS+=("$!")
    NAMES+=("${PROTO}")
    echo "  -> started ${PROTO} (pid=$!, workers=${W}, shard=${SHARD}, max_batch=${MB}, log=${LOG})"
  }

  _launch_one default        "${W_DEF}" 10 32
  sleep 4
  _launch_one shifted        "${W_SHF}" 10 32
  sleep 4
  _launch_one counterfactual "${W_CF}"  "${CF_SHARD}" "${CF_BATCH}"
  sleep 4
  _launch_one no_demo        "${W_ND}"  5 24

  local FAILED=0
  for i in "${!PIDS[@]}"; do
    local PID="${PIDS[$i]}"
    local NM="${NAMES[$i]}"
    if wait "${PID}"; then
      echo "  [OK] noreuse_gated/${BM}/${NM} finished @ $(date '+%T')"
    else
      local RC=$?
      echo "  [FAIL] noreuse_gated/${BM}/${NM} exited with code ${RC} @ $(date '+%T')" >&2
      FAILED=1
    fi
  done

  if [[ "${FAILED}" -ne 0 ]]; then
    echo "[D12.2 EvalParallel] ERROR: one or more protocols failed for ${BM}" >&2
    return 1
  fi
  echo "[D12.2 EvalParallel] ALL 4 protocols DONE for noreuse_gated/${BM}/s${SEED} @ $(date '+%T')"
}
