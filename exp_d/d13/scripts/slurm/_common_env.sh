#!/usr/bin/env bash
# Shared environment, EGL auto-detection, parallel 4-protocol eval launcher,
# and atomic 16K milestone chunk-cache exporter for D13 Slurm jobs on 166.

set -euo pipefail

# Never let base Conda/system LD_LIBRARY_PATH override PyTorch cu128 libs
unset LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

export REPO_ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
export PY="${REPO_ROOT}/env/train/e4_chain/bin/python"
export LIBERO_PY="${REPO_ROOT}/env/libero/.conda/bin/python"
export E29_LIBERO_PYTHON="${LIBERO_PY}"
export D13_PYTHON_BIN="${PY}"
export D13_DROID_CACHE_DIR="${REPO_ROOT}/caches/dinov2_reg_b14_s3_p4x4_droid"
export LIBERO_CONFIG_PATH="${REPO_ROOT}/env/libero/config"
export MPLCONFIGDIR="${REPO_ROOT}/exp_d/d13/outputs/logs/matplotlib"
export SLURM_LOG_DIR="${REPO_ROOT}/exp_d/d13/outputs/logs/slurm"

mkdir -p "${MPLCONFIGDIR}" "${SLURM_LOG_DIR}"
cd "${REPO_ROOT}"

print_job_header() {
  local LABEL="$1"
  echo "========================================================================"
  echo "[D13 Slurm] ${LABEL} | $(date '+%F %T %Z')"
  echo "  Host          : $(hostname)"
  echo "  SLURM_JOB_ID  : ${SLURM_JOB_ID:-none}"
  echo "  CUDA_VISIBLE  : ${CUDA_VISIBLE_DEVICES:-unset}"
  echo "  SLURM_STEP_GPU: ${SLURM_STEP_GPUS:-unset}"
  echo "  CPUs / Mem    : ${SLURM_CPUS_PER_TASK:-unset} / ${SLURM_MEM_PER_NODE:-unset} MB"
  nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
  echo "========================================================================"
}

detect_egl_id() {
  # Under Slurm cgroup ConstrainDevices=yes, only the allocated GPU exposes EGL_NV_device_cuda.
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

ensure_step16k_export() {
  local SEED="${1:-42}"
  local LOCK_FILE="${REPO_ROOT}/exp_d/d13/outputs/pretrain/.step16k_s${SEED}_export.lock"
  local MS_DIR="${REPO_ROOT}/exp_d/d13/outputs/pretrain/d13_lam/seed${SEED}/milestones/step_016000"
  local S1_DIR="${REPO_ROOT}/exp_d/d13/outputs/pretrain/stage1_shared/seed${SEED}/milestones/step_016000"

  (
    flock -x 200
    mkdir -p "${MS_DIR}"
    if [[ ! -e "${MS_DIR}/encoder_ema.pt" ]]; then
      ln -sf "${S1_DIR}/encoder_ema.pt" "${MS_DIR}/encoder_ema.pt"
    fi
    if [[ ! -e "${MS_DIR}/latest_full.pt" && -f "${S1_DIR}/latest_full.pt" ]]; then
      ln -sf "${S1_DIR}/latest_full.pt" "${MS_DIR}/latest_full.pt"
    fi
    if [[ -f "${MS_DIR}/chunk_cache_32x768.pt" ]]; then
      echo "[D13 16K Export] Already exists: ${MS_DIR}/chunk_cache_32x768.pt"
      exit 0
    fi
    echo "[D13 16K Export] Exporting frozen chunk cache for stage1 step_016000 -> ${MS_DIR}/chunk_cache_32x768.pt"
    "${PY}" -u -c "
from pathlib import Path
import torch
from exp_d.d3.pretrain import export_frozen_chunk_cache
from exp_d.d13 import LIBERO_P4X4_CACHE_DIR, LIBERO_S4_CACHE_DIR
from exp_d.d13.model import load_d13_frozen_encoder

ms_dir = Path('${MS_DIR}')
dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
enc, pl = load_d13_frozen_encoder(ms_dir / 'encoder_ema.pt', device=dev)
info = export_frozen_chunk_cache(
    enc,
    ms_dir / 'chunk_cache_32x768.pt',
    dev,
    p4x4_cache_dir=LIBERO_P4X4_CACHE_DIR,
    s4_cache_dir=LIBERO_S4_CACHE_DIR,
)
print('[D13 16K Export DONE]', info, flush=True)
"
  ) 200>"${LOCK_FILE}"
}

run_4proto_eval_parallel() {
  # Usage:
  #   run_4proto_eval_parallel <MODEL> <BENCHMARK> <SEED> <EGL_ID> <W_DEF> <W_SHF> <W_CF> <W_ND> [MILESTONE]
  local MODEL="$1"
  local BM="$2"
  local SEED="$3"
  local EGL_ID="$4"
  local W_DEF="$5"
  local W_SHF="$6"
  local W_CF="$7"
  local W_ND="$8"
  local MILESTONE="${9:-}"

  local TAG="${MODEL}_${BM}_s${SEED}"
  local MS_ARGS=()
  if [[ -n "${MILESTONE}" ]]; then
    TAG="${MODEL}_${MILESTONE}_${BM}_s${SEED}"
    MS_ARGS=(--milestone "${MILESTONE}")
  fi

  local CF_SHARD=5
  local CF_BATCH=24
  if [[ "${BM}" == "chain" ]]; then
    CF_SHARD=10
    CF_BATCH=32
  fi

  echo "[D13 EvalParallel] Launching 4 protocols concurrently for ${TAG} (EGL=${EGL_ID}, workers=${W_DEF}/${W_SHF}/${W_CF}/${W_ND}) @ $(date '+%T')"

  local PIDS=()
  local NAMES=()

  _launch_one() {
    local PROTO="$1"
    local W="$2"
    local SHARD="$3"
    local MB="$4"
    local LOG="${SLURM_LOG_DIR}/${TAG}_${PROTO}_${SLURM_JOB_ID:-local}.log"
    "${PY}" -u -m exp_d.d13.eval_cl \
      --role eval \
      --model "${MODEL}" \
      --benchmark "${BM}" \
      --seed "${SEED}" \
      --protocols "${PROTO}" \
      --egl-id "${EGL_ID}" \
      --workers "${W}" \
      --shard-size "${SHARD}" \
      --max-batch "${MB}" \
      "${MS_ARGS[@]}" > "${LOG}" 2>&1 &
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
      echo "  [OK] ${TAG}/${NM} finished @ $(date '+%T')"
    else
      local RC=$?
      echo "  [FAIL] ${TAG}/${NM} exited with code ${RC} @ $(date '+%T')" >&2
      FAILED=1
    fi
  done

  if [[ "${FAILED}" -ne 0 ]]; then
    echo "[D13 EvalParallel] ERROR: one or more protocols failed for ${TAG}" >&2
    return 1
  fi
  echo "[D13 EvalParallel] ALL 4 protocols DONE for ${TAG} @ $(date '+%T')"
}
