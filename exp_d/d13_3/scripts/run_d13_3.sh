#!/usr/bin/env bash
# D13.3 Portable Runner on Server 165 (Physical GPUs 2 & 3: RTX 6000D x2).
# Usage:
#   bash exp_d/d13_3/scripts/run_d13_3.sh pretrain [2,3]
#   bash exp_d/d13_3/scripts/run_d13_3.sh diag <PHYS_GPU> [stages...]
#   bash exp_d/d13_3/scripts/run_d13_3.sh libero <PHYS_GPU> <combination|chain> [workers_each]
#   bash exp_d/d13_3/scripts/run_d13_3.sh robolab <PHYS_GPU> [base_port] [protocols]
#   bash exp_d/d13_3/scripts/run_d13_3.sh report

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

unset LD_LIBRARY_PATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
if [[ -d "${REPO_ROOT}/exp_d/d13_2/outputs/logs/.pylibs" ]]; then
  export MSGPACK_PUREPYTHON="${MSGPACK_PUREPYTHON:-1}"
  export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/exp_d/d13_2/outputs/logs/.pylibs"
fi

if [[ -x "${REPO_ROOT}/env/train/e4_chain/bin/python" ]]; then
  export PY="${D13_3_PYTHON_BIN:-${REPO_ROOT}/env/train/e4_chain/bin/python}"
  export LIBERO_PY="${E29_LIBERO_PYTHON:-${REPO_ROOT}/env/libero/.conda/bin/python}"
  export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/env/libero/config}"
else
  export PY="${D13_3_PYTHON_BIN:-${REPO_ROOT}/bpp/env/bpp-sm120/bin/python}"
  export LIBERO_PY="${E29_LIBERO_PYTHON:-${REPO_ROOT}/bpp/env/bpp-sm120/bin/python}"
fi
export E29_LIBERO_PYTHON="${LIBERO_PY}"
export D13_PYTHON_BIN="${PY}"
export D13_2_PYTHON_BIN="${PY}"
export D13_3_PYTHON_BIN="${PY}"
export D13_DROID_CACHE_DIR="${D13_DROID_CACHE_DIR:-${REPO_ROOT}/caches/dinov2_reg_b14_s3_p4x4_droid}"
export MPLCONFIGDIR="${REPO_ROOT}/exp_d/d13_3/outputs/logs/matplotlib"
export LOG_DIR="${REPO_ROOT}/exp_d/d13_3/outputs/logs"
mkdir -p "${MPLCONFIGDIR}" "${LOG_DIR}"

resolve_gpu_uuid() {
  local SPEC="$1"
  nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v target="${SPEC}" '
    $1 == target || $2 == target { print $1, $2; found=1; exit }
    END { if (!found) exit 1 }
  '
}

MODE="${1:?Usage: $0 <pretrain|diag|libero|robolab|report> [args...]}"
shift

case "${MODE}" in
  pretrain)
    GPU_A="${1:-2}"
    GPU_B="${2:-3}"
    read -r PHYS_A UUID_A < <(resolve_gpu_uuid "${GPU_A}")
    read -r PHYS_B UUID_B < <(resolve_gpu_uuid "${GPU_B}")
    export CUDA_VISIBLE_DEVICES="${UUID_A},${UUID_B}"
    echo "=== [D13.3 Pretrain] 2-GPU Domain-Parallel DDP: Rank0=LIBERO(phys=${PHYS_A},${UUID_A}) Rank1=DROID(phys=${PHYS_B},${UUID_B}) @ $(date '+%F %T') ==="
    "${PY}" -u -m exp_d.d13_3.pretrain \
      --seed 42 \
      --nproc 2 \
      --droid-cache-dir "${D13_DROID_CACHE_DIR}" \
      --libero-storage gpu \
      --droid-storage slab \
      --droid-slab-gb 24.0 \
      --droid-slab-refresh-steps 1400 \
      --droid-slab-device cuda \
      --log-every 100 \
      --eval-every 1000
    ;;

  diag)
    GPU="${1:-2}"
    shift || true
    STAGES="${*:-all}"
    read -r PHYS_GPU GPU_UUID < <(resolve_gpu_uuid "${GPU}")
    export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
    echo "=== [D13.3 Phase 2 Diagnostics] phys=${PHYS_GPU} (${GPU_UUID}) stages=${STAGES} @ $(date '+%F %T') ==="
    "${PY}" -u -m exp_d.d13_3.diagnostics \
      --stages ${STAGES} \
      --seed 42 \
      --droid-cache-dir "${D13_DROID_CACHE_DIR}"
    ;;

  libero)
    GPU="${1:?Pass physical GPU id (2 or 3)}"
    BM="${2:?Pass benchmark (combination|chain)}"
    W_EACH="${3:-12}"
    read -r PHYS_GPU GPU_UUID < <(resolve_gpu_uuid "${GPU}")
    export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
    echo "=== [D13.3 LIBERO] phys=${PHYS_GPU} (${GPU_UUID}) bm=${BM} workers=${W_EACH}/${W_EACH} @ $(date '+%F %T') ==="
    "${PY}" -u -m exp_d.d13_3.train_policy --benchmark "${BM}" --seed 42

    "${PY}" -c "from e20.run_eval_suite import _ensure_libero_cfg; print('[D13.3] libero_cfg:', _ensure_libero_cfg())"
    LOG_DEF="${LOG_DIR}/libero_${BM}_default_gpu${PHYS_GPU}.log"
    LOG_SHF="${LOG_DIR}/libero_${BM}_shifted_gpu${PHYS_GPU}.log"
    "${PY}" -u -m exp_d.d13_3.eval_cl \
      --role eval --benchmark "${BM}" --seed 42 \
      --protocols default --egl-id "${PHYS_GPU}" --workers "${W_EACH}" --shard-size 10 --max-batch 32 \
      > "${LOG_DEF}" 2>&1 &
    PID_DEF=$!
    sleep 4
    "${PY}" -u -m exp_d.d13_3.eval_cl \
      --role eval --benchmark "${BM}" --seed 42 \
      --protocols shifted --egl-id "${PHYS_GPU}" --workers "${W_EACH}" --shard-size 10 --max-batch 32 \
      > "${LOG_SHF}" 2>&1 &
    PID_SHF=$!
    RC_DEF=0; RC_SHF=0
    wait "${PID_DEF}" || RC_DEF=$?
    wait "${PID_SHF}" || RC_SHF=$?
    [[ "${RC_DEF}" -eq 0 ]] || { tail -n 30 "${LOG_DEF}" >&2 || true; exit "${RC_DEF}"; }
    [[ "${RC_SHF}" -eq 0 ]] || { tail -n 30 "${LOG_SHF}" >&2 || true; exit "${RC_SHF}"; }
    echo "=== [D13.3 LIBERO DONE] bm=${BM} @ $(date '+%F %T') ==="
    ;;

  robolab)
    GPU="${1:?Pass physical GPU id (2 or 3)}"
    BASE_PORT="${2:-18620}"
    PROTOS_OVERRIDE="${3:-default shifted real_demo}"
    read -r PHYS_GPU GPU_UUID < <(resolve_gpu_uuid "${GPU}")
    export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
    echo "=== [D13.3 RoboLab] phys=${PHYS_GPU} (${GPU_UUID}) port=${BASE_PORT} protos=(${PROTOS_OVERRIDE}) @ $(date '+%F %T') ==="

    "${PY}" -u -m exp_d.d13_3.robolab_encode_and_eval \
      --cmd encode --seed 42 --droid-cache-dir "${D13_DROID_CACHE_DIR}"
    "${PY}" -u -m exp_d.d13_3.robolab_encode_and_eval \
      --cmd train --seed 42 --total-steps 20000

    read -r -a PROTOS <<< "${PROTOS_OVERRIDE}"
    for idx in "${!PROTOS[@]}"; do
      PROTO="${PROTOS[$idx]}"
      PORT=$((BASE_PORT + idx))
      RUNS=3
      [[ "${PROTO}" == "real_demo" ]] && RUNS=2
      OUT_DIR="${REPO_ROOT}/exp_d/d13_3/outputs/robolab/eval/d13_3/seed42/${PROTO}"
      if [[ -f "${OUT_DIR}/test_summary.json" && -f "${OUT_DIR}/rollout_results.csv" ]]; then
        echo "[D13.3 RoboLabEval] Skipping completed d13_3/${PROTO}"
        continue
      fi
      mkdir -p "${OUT_DIR}"
      SRV_LOG="${LOG_DIR}/rl_srv_d13_3_${PROTO}_gpu${PHYS_GPU}.log"
      CLI_LOG="${LOG_DIR}/rl_cli_d13_3_${PROTO}_gpu${PHYS_GPU}.log"
      echo "=== RoboLab Eval d13_3/${PROTO} (ws://127.0.0.1:${PORT}, runs=${RUNS}, phys_gpu=${PHYS_GPU}) @ $(date '+%T') ==="

      "${PY}" -u -m exp_d.d13_3.robolab_encode_and_eval \
        --cmd serve --prompt-mode "${PROTO}" --seed 42 \
        --host 127.0.0.1 --port "${PORT}" > "${SRV_LOG}" 2>&1 &
      SRV_PID=$!

      READY=0
      for _ in $(seq 1 240); do
        if ! kill -0 "${SRV_PID}" 2>/dev/null; then
          tail -n 30 "${SRV_LOG}" >&2 || true
          exit 1
        fi
        if "${PY}" -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', ${PORT})); s.close()" 2>/dev/null; then
          READY=1; break
        fi
        sleep 0.5
      done
      [[ "${READY}" -eq 1 ]] || { kill "${SRV_PID}" 2>/dev/null || true; exit 1; }

      CLI_RC=0
      (
        set -euo pipefail
        export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab_env/src/RoboLab:${REPO_ROOT}/exp"
        bash "${REPO_ROOT}/robolab_env/run.sh" --gpu "${PHYS_GPU}" \
          "${REPO_ROOT}/exp_d/d13/robolab/eval_client.py" \
          --model d13_3 --prompt-mode "${PROTO}" \
          --host 127.0.0.1 --port "${PORT}" \
          --num-envs 8 --num-runs "${RUNS}" \
          --renderer pathtracing --pt-spp 2 --pt-max-bounces 2 \
          --init-pose-noise 0.06 --init-yaw-deg 30.0 \
          --seed 42 --output-dir "${OUT_DIR}"
      ) > "${CLI_LOG}" 2>&1 || CLI_RC=$?

      kill "${SRV_PID}" 2>/dev/null || true
      wait "${SRV_PID}" 2>/dev/null || true
      if [[ "${CLI_RC}" -ne 0 ]]; then
        tail -n 30 "${CLI_LOG}" >&2 || true
        exit "${CLI_RC}"
      fi
      echo "[D13.3 RoboLabEval DONE] d13_3/${PROTO} @ $(date '+%T')"
    done
    ;;

  report)
    "${PY}" -u -m exp_d.d13_3.analyze_and_report --seed 42
    ;;

  *)
    echo "Unknown mode: ${MODE}" >&2
    exit 1
    ;;
esac
