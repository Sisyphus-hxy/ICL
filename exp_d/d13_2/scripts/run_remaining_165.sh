#!/usr/bin/env bash
# Portable D13.2 Phase 3 / Phase 4 / Phase 5 runner for server 165 (direct GPU, no Slurm required).
# Usage examples (from <REPO_ROOT>):
#   bash exp_d/d13_2/scripts/run_remaining_165.sh diag        0
#   bash exp_d/d13_2/scripts/run_remaining_165.sh libero      0 d13_2_lam combination
#   bash exp_d/d13_2/scripts/run_remaining_165.sh robolab     0 d13_2_lam 18400
#   bash exp_d/d13_2/scripts/run_remaining_165.sh report
#
# Notes:
#   - Automatically resolves REPO_ROOT relative to this script.
#   - Skips any already-completed policy training, encoding, or eval protocol cleanly.
#   - Never runs CF or NoDemo closed-loop evaluations (Default + Shifted [+ Real-DROID] only).
#   - Use distinct RoboLab base ports when running multiple RoboLab arms in parallel
#     (e.g., lam=18400, a=18420, b=18440, c=18460, d=18480).

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/slurm/_common_env.sh"

MODE="${1:?Usage: $0 <diag|libero|robolab|report> [args...]}"
shift

case "${MODE}" in
  diag)
    GPU="${1:-2}"
    STAGES="${2:-all}"
    read -r PHYS_GPU GPU_UUID < <(resolve_gpu_uuid_and_egl "${GPU}")
    export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
    print_job_header "D13.2 Phase 3 Diagnostics (phys_gpu=${PHYS_GPU}, uuid=${GPU_UUID}, stages=${STAGES})"
    "${PY}" -u -m exp_d.d13_2.diagnostics \
      --models d13_2_lam d13_2_a d13_2_b d13_2_c d13_2_d \
      --stages ${STAGES} \
      --seed 42 \
      --droid-cache-dir "${D13_DROID_CACHE_DIR}"
    ;;

  libero)
    GPU="${1:?Pass physical GPU id or UUID}"
    MODEL="${2:?Pass model (d13_2_lam|d13_2_a|d13_2_b|d13_2_c|d13_2_d)}"
    BM="${3:?Pass benchmark (combination|chain)}"
    W_EACH="${4:-12}"
    read -r PHYS_GPU GPU_UUID < <(resolve_gpu_uuid_and_egl "${GPU}")
    export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
    export D13_2_EGL_ID="${PHYS_GPU}"
    print_job_header "D13.2 LIBERO Train + Official Eval (phys_gpu=${PHYS_GPU}, uuid=${GPU_UUID}): ${MODEL}/${BM}"
    EGL_ID="$(detect_egl_id)"
    echo "[D13.2 LIBERO] Using EGL_ID=${EGL_ID} (phys_gpu=${PHYS_GPU})"
    "${PY}" -u -m exp_d.d13_2.train_policy --model "${MODEL}" --benchmark "${BM}" --seed 42
    run_2proto_libero_eval_parallel "${MODEL}" "${BM}" 42 "${EGL_ID}" "${W_EACH}" "${W_EACH}"
    ;;

  robolab)
    GPU="${1:?Pass physical GPU id or UUID}"
    MODEL="${2:?Pass model (d13_2_lam|d13_2_a|d13_2_b|d13_2_c|d13_2_d)}"
    BASE_PORT="${3:-18400}"
    read -r PHYS_GPU GPU_UUID < <(resolve_gpu_uuid_and_egl "${GPU}")
    export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
    print_job_header "D13.2 RoboLab Encode + Train + Eval (phys_gpu=${PHYS_GPU}, uuid=${GPU_UUID}, port=${BASE_PORT}): ${MODEL}"

    "${PY}" -u -m exp_d.d13_2.robolab_encode_and_eval \
      --cmd encode --model "${MODEL}" --seed 42 --droid-cache-dir "${D13_DROID_CACHE_DIR}"
    "${PY}" -u -m exp_d.d13_2.robolab_encode_and_eval \
      --cmd train --model "${MODEL}" --seed 42 --total-steps 20000

    PROTOS=(default shifted real_demo)
    for idx in "${!PROTOS[@]}"; do
      PROTO="${PROTOS[$idx]}"
      PORT=$((BASE_PORT + idx))
      RUNS=3
      [[ "${PROTO}" == "real_demo" ]] && RUNS=2
      OUT_DIR="${REPO_ROOT}/exp_d/d13_2/outputs/robolab/eval/${MODEL}/seed42/${PROTO}"
      if [[ -f "${OUT_DIR}/test_summary.json" && -f "${OUT_DIR}/rollout_results.csv" ]]; then
        echo "[D13.2 RoboLabEval] Skipping completed ${MODEL}/${PROTO}"
        continue
      fi
      mkdir -p "${OUT_DIR}"
      SRV_LOG="${SLURM_LOG_DIR}/rl_srv_${MODEL}_${PROTO}_gpu${PHYS_GPU}.log"
      CLI_LOG="${SLURM_LOG_DIR}/rl_cli_${MODEL}_${PROTO}_gpu${PHYS_GPU}.log"
      echo "=== RoboLab Eval ${MODEL}/${PROTO} (ws://127.0.0.1:${PORT}, runs=${RUNS}, phys_gpu=${PHYS_GPU}) @ $(date '+%T') ==="

      "${PY}" -u -m exp_d.d13_2.robolab_encode_and_eval \
        --cmd serve --model "${MODEL}" --prompt-mode "${PROTO}" --seed 42 \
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
      if [[ -f "${REPO_ROOT}/robolab/env_setup.sh" ]]; then
        (
          set -euo pipefail
          source "${REPO_ROOT}/robolab/env_setup.sh"
          unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
          export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab:${REPO_ROOT}/exp"
          python -u "${REPO_ROOT}/exp_d/d13/robolab/eval_client.py" \
            --model "${MODEL}" --prompt-mode "${PROTO}" \
            --host 127.0.0.1 --port "${PORT}" \
            --num-envs 8 --num-runs "${RUNS}" \
            --init-pose-noise 0.06 --init-yaw-deg 30.0 \
            --seed 42 --output-dir "${OUT_DIR}"
        ) > "${CLI_LOG}" 2>&1 || CLI_RC=$?
      else
        (
          set -euo pipefail
          export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab_env/src/RoboLab:${REPO_ROOT}/exp"
          bash "${REPO_ROOT}/robolab_env/run.sh" --gpu "${PHYS_GPU}" \
            "${REPO_ROOT}/exp_d/d13/robolab/eval_client.py" \
            --model "${MODEL}" --prompt-mode "${PROTO}" \
            --host 127.0.0.1 --port "${PORT}" \
            --num-envs 8 --num-runs "${RUNS}" \
            --renderer pathtracing --pt-spp 2 --pt-max-bounces 2 \
            --init-pose-noise 0.06 --init-yaw-deg 30.0 \
            --seed 42 --output-dir "${OUT_DIR}"
        ) > "${CLI_LOG}" 2>&1 || CLI_RC=$?
      fi

      kill "${SRV_PID}" 2>/dev/null || true
      wait "${SRV_PID}" 2>/dev/null || true
      if [[ "${CLI_RC}" -ne 0 ]]; then
        tail -n 30 "${CLI_LOG}" >&2 || true
        exit "${CLI_RC}"
      fi
      echo "[D13.2 RoboLabEval DONE] ${MODEL}/${PROTO} @ $(date '+%T')"
    done
    ;;

  robolab_hist)
    GPU="${1:?Pass physical GPU id or UUID}"
    MODEL="${2:?Pass historical model (raw_125hz|lam_base|d3_cell_reuse|d13_lam|d13_reuse)}"
    BASE_PORT="${3:-18500}"
    PROTOS_OVERRIDE="${4:-default shifted real_demo}"
    read -r PHYS_GPU GPU_UUID < <(resolve_gpu_uuid_and_egl "${GPU}")
    export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
    print_job_header "D13.2 Historical RoboLab Re-Eval on Isaac Sim 6.0.1 (phys_gpu=${PHYS_GPU}, port=${BASE_PORT}): ${MODEL}"

    read -r -a PROTOS <<< "${PROTOS_OVERRIDE}"
    for idx in "${!PROTOS[@]}"; do
      PROTO="${PROTOS[$idx]}"
      PORT=$((BASE_PORT + idx))
      RUNS=3
      [[ "${PROTO}" == "real_demo" ]] && RUNS=2
      OUT_DIR="${REPO_ROOT}/exp_d/d13_2/outputs/robolab/eval_hist_isaac6/${MODEL}/seed42/${PROTO}"
      if [[ -f "${OUT_DIR}/test_summary.json" && -f "${OUT_DIR}/rollout_results.csv" ]]; then
        echo "[D13.2 HistRoboLab] Skipping completed ${MODEL}/${PROTO}"
        continue
      fi
      mkdir -p "${OUT_DIR}"
      SRV_LOG="${SLURM_LOG_DIR}/rl_hist_srv_${MODEL}_${PROTO}_gpu${PHYS_GPU}.log"
      CLI_LOG="${SLURM_LOG_DIR}/rl_hist_cli_${MODEL}_${PROTO}_gpu${PHYS_GPU}.log"
      echo "=== Hist RoboLab Isaac6 Eval ${MODEL}/${PROTO} (ws://127.0.0.1:${PORT}, runs=${RUNS}, phys_gpu=${PHYS_GPU}) @ $(date '+%T') ==="

      "${PY}" -u -m exp_d.d13.robolab.policy_server \
        --model "${MODEL}" --prompt-mode "${PROTO}" --seed 42 \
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
          --model "${MODEL}" --prompt-mode "${PROTO}" \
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
      echo "[D13.2 HistRoboLab DONE] ${MODEL}/${PROTO} @ $(date '+%T')"
    done
    ;;

  report)
    "${PY}" -u -m exp_d.d13_2.analyze_and_report --seed 42
    ;;

  *)
    echo "Unknown mode: ${MODE}" >&2
    exit 1
    ;;
esac
