#!/usr/bin/env bash
#SBATCH --job-name=d13_rl_tr_ev
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.err

set -euo pipefail
unset LD_LIBRARY_PATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

export REPO_ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp:${REPO_ROOT}/robolab"
export PY_TRAIN="${REPO_ROOT}/env/train/e4_chain/bin/python"
export PY_SIM="${REPO_ROOT}/robolab/.venv/bin/python"
export MPLCONFIGDIR="${REPO_ROOT}/exp_d/d13/robolab/outputs/logs/matplotlib"
export LOG_DIR="${REPO_ROOT}/exp_d/d13/robolab/outputs/logs"
mkdir -p "${MPLCONFIGDIR}" "${LOG_DIR}"
cd "${REPO_ROOT}"

MODELS_STR="${ROBOLAB_MODELS:?Set ROBOLAB_MODELS env var (space-separated)}"
BASE_PORT="${ROBOLAB_BASE_PORT:-18200}"
SEED="${ROBOLAB_SEED:-42}"
TOTAL_STEPS="${ROBOLAB_TRAIN_STEPS:-20000}"
EVAL_NUM_ENVS="${ROBOLAB_EVAL_NUM_ENVS:-8}"
EVAL_NUM_RUNS="${ROBOLAB_EVAL_NUM_RUNS:-3}"
EVAL_NOISE_M="${ROBOLAB_EVAL_NOISE_M:-0.06}"
EVAL_YAW_DEG="${ROBOLAB_EVAL_YAW_DEG:-30.0}"
TRAIN_PER_TASK="${ROBOLAB_TRAIN_PER_TASK:-30}"
VAL_PER_TASK="${ROBOLAB_VAL_PER_TASK:-10}"

read -r -a MODEL_ARR <<< "${MODELS_STR}"
echo "=== [RoboLab Train+Eval Arm] $(date '+%F %T') | Job=${SLURM_JOB_ID:-local} | models=${MODEL_ARR[*]} | port_base=${BASE_PORT} ==="
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv

# 1. Atomically encode p4x4 bank + ALL 5 model chunk caches + real DROID prompts once (flock across parallel arms)
LOCK_FILE="${REPO_ROOT}/exp_d/d13/robolab/outputs/chunk_caches/.encode_dataset.lock"
REAL_STAMP="${REPO_ROOT}/exp_d/d13/robolab/outputs/real_prompts/.real_prompts_v2_synced"
mkdir -p "$(dirname "${LOCK_FILE}")" "$(dirname "${REAL_STAMP}")"
(
  flock -x 200
  "${PY_TRAIN}" -u -m exp_d.d13.robolab.encode_dataset \
    --seed "${SEED}" \
    --train-per-task "${TRAIN_PER_TASK}" \
    --val-per-task "${VAL_PER_TASK}"
  if [[ ! -f "${REAL_STAMP}" ]]; then
    "${PY_TRAIN}" -u -m exp_d.d13.robolab.real_droid_prompts \
      --seed "${SEED}" \
      --overwrite
    touch "${REAL_STAMP}"
  fi
) 200>"${LOCK_FILE}"

# Helper: run full 5-protocol RoboLab closed-loop eval for one trained model via WebSocket bridge
run_model_eval_5proto() {
  local MK="$1"
  local PORT_OFF="$2"
  local PROTOS=(default shifted counterfactual no_demo real_demo)

  for idx in "${!PROTOS[@]}"; do
    local PROTO="${PROTOS[$idx]}"
    local PORT=$((BASE_PORT + PORT_OFF * 10 + idx))
    local RUNS="${EVAL_NUM_RUNS}"
    if [[ "${PROTO}" == "no_demo" || "${PROTO}" == "real_demo" ]]; then
      RUNS=2
    fi

    local OUT_DIR="${REPO_ROOT}/exp_d/d13/robolab/outputs/eval/${MK}/seed${SEED}/${PROTO}"
    if [[ -f "${OUT_DIR}/test_summary.json" && -f "${OUT_DIR}/rollout_results.csv" ]]; then
      echo "[ArmEval] Skipping completed ${MK}/${PROTO}"
      continue
    fi

    echo "[ArmEval] Starting ${MK}/${PROTO} (ws://127.0.0.1:${PORT}, num_envs=${EVAL_NUM_ENVS}, runs=${RUNS}) @ $(date '+%T')"
    local SRV_LOG="${LOG_DIR}/srv_${MK}_${PROTO}_${SLURM_JOB_ID:-local}.log"
    local CLI_LOG="${LOG_DIR}/cli_${MK}_${PROTO}_${SLURM_JOB_ID:-local}.log"

    "${PY_TRAIN}" -u -m exp_d.d13.robolab.policy_server \
      --model "${MK}" \
      --prompt-mode "${PROTO}" \
      --seed "${SEED}" \
      --host 127.0.0.1 \
      --port "${PORT}" > "${SRV_LOG}" 2>&1 &
    local SRV_PID=$!

    # Wait until server TCP port is listening (up to 120s)
    local READY=0
    for _ in $(seq 1 240); do
      if ! kill -0 "${SRV_PID}" 2>/dev/null; then
        echo "[ArmEval ERROR] Server died early for ${MK}/${PROTO}; tail ${SRV_LOG}:" >&2
        tail -n 30 "${SRV_LOG}" >&2 || true
        return 1
      fi
      if "${PY_TRAIN}" -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', ${PORT})); s.close()" 2>/dev/null; then
        READY=1
        break
      fi
      sleep 0.5
    done
    if [[ "${READY}" -ne 1 ]]; then
      kill "${SRV_PID}" 2>/dev/null || true
      echo "[ArmEval ERROR] Server timed out listening on port ${PORT}" >&2
      return 1
    fi

    # Launch RoboLab Isaac Sim client in robolab/.venv
    local CLI_RC=0
    (
      set -euo pipefail
      source "${REPO_ROOT}/robolab/env_setup.sh"
      unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
      export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab:${REPO_ROOT}/exp"
      python -u "${REPO_ROOT}/exp_d/d13/robolab/eval_client.py" \
        --model "${MK}" \
        --prompt-mode "${PROTO}" \
        --host 127.0.0.1 \
        --port "${PORT}" \
        --num-envs "${EVAL_NUM_ENVS}" \
        --num-runs "${RUNS}" \
        --init-pose-noise "${EVAL_NOISE_M}" \
        --init-yaw-deg "${EVAL_YAW_DEG}" \
        --seed "${SEED}" \
        --save-sample-video
    ) > "${CLI_LOG}" 2>&1 || CLI_RC=$?

    kill "${SRV_PID}" 2>/dev/null || true
    wait "${SRV_PID}" 2>/dev/null || true

    if [[ "${CLI_RC}" -ne 0 ]]; then
      echo "[ArmEval ERROR] Client failed for ${MK}/${PROTO} (rc=${CLI_RC}); tail ${CLI_LOG}:" >&2
      tail -n 30 "${CLI_LOG}" >&2 || true
      return "${CLI_RC}"
    fi
    echo "[ArmEval DONE] ${MK}/${PROTO} @ $(date '+%T')"
  done
}

# 2. Pipeline-overlap training of model i+1 with 5-protocol RoboLab eval of model i on the SAME GPU!
#    Keeps the 96GB Blackwell saturated (~25GB VRAM peak, <=12 CPUs) without idle gaps.
N_MODELS=${#MODEL_ARR[@]}
echo "=== [Step 1] Training ${MODEL_ARR[0]} (solo) @ $(date '+%T') ==="
"${PY_TRAIN}" -u -m exp_d.d13.robolab.train_policy \
  --model "${MODEL_ARR[0]}" --seed "${SEED}" --total-steps "${TOTAL_STEPS}"

for ((i=0; i<N_MODELS; i++)); do
  CUR_M="${MODEL_ARR[$i]}"
  if (( i + 1 < N_MODELS )); then
    NXT_M="${MODEL_ARR[$((i+1))]}"
    echo "=== [Overlap] Eval ${CUR_M} (5-proto) || Train ${NXT_M} on same GPU @ $(date '+%T') ==="
    run_model_eval_5proto "${CUR_M}" "${i}" &
    PID_EV=$!

    "${PY_TRAIN}" -u -m exp_d.d13.robolab.train_policy \
      --model "${NXT_M}" --seed "${SEED}" --total-steps "${TOTAL_STEPS}" \
      > "${LOG_DIR}/train_${NXT_M}_${SLURM_JOB_ID:-local}.log" 2>&1 &
    PID_TR=$!

    RC_EV=0
    RC_TR=0
    wait "${PID_EV}" || RC_EV=$?
    wait "${PID_TR}" || RC_TR=$?
    if [[ "${RC_EV}" -ne 0 ]]; then
      echo "[Arm ERROR] Eval failed for ${CUR_M} (rc=${RC_EV})" >&2
      exit "${RC_EV}"
    fi
    if [[ "${RC_TR}" -ne 0 ]]; then
      echo "[Arm ERROR] Train failed for ${NXT_M} (rc=${RC_TR})" >&2
      exit "${RC_TR}"
    fi
  else
    echo "=== [Final Eval] Eval ${CUR_M} (5-proto) @ $(date '+%T') ==="
    run_model_eval_5proto "${CUR_M}" "${i}"
  fi
done

echo "=== [RoboLab Train+Eval Arm ALL DONE] $(date '+%F %T') ==="
