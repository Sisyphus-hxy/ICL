#!/usr/bin/env bash
#SBATCH --job-name=d13_rl_d3cB
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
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
export LOG_DIR="${REPO_ROOT}/exp_d/d13/robolab/outputs/logs"
cd "${REPO_ROOT}"

MK="d3_cell_reuse"
SEED="42"
BASE_PORT="18400"
EVAL_NUM_ENVS="8"
PROTOS=(real_demo no_demo counterfactual)

echo "=== [RoboLab GPU-1 Assist for ${MK}] $(date '+%F %T') | Job=${SLURM_JOB_ID:-local} | protos=${PROTOS[*]} ==="
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv

for idx in "${!PROTOS[@]}"; do
  PROTO="${PROTOS[$idx]}"
  PORT=$((BASE_PORT + idx))
  RUNS=3
  if [[ "${PROTO}" == "no_demo" || "${PROTO}" == "real_demo" ]]; then
    RUNS=2
  fi
  OUT_DIR="${REPO_ROOT}/exp_d/d13/robolab/outputs/eval/${MK}/seed${SEED}/${PROTO}"
  if [[ -f "${OUT_DIR}/test_summary.json" && -f "${OUT_DIR}/rollout_results.csv" ]]; then
    echo "[AssistEval] Skipping completed ${MK}/${PROTO}"
    continue
  fi

  echo "[AssistEval] Starting ${MK}/${PROTO} (ws://127.0.0.1:${PORT}, num_envs=${EVAL_NUM_ENVS}, runs=${RUNS}) @ $(date '+%T')"
  SRV_LOG="${LOG_DIR}/srv_${MK}_${PROTO}_${SLURM_JOB_ID:-local}.log"
  CLI_LOG="${LOG_DIR}/cli_${MK}_${PROTO}_${SLURM_JOB_ID:-local}.log"

  "${PY_TRAIN}" -u -m exp_d.d13.robolab.policy_server \
    --model "${MK}" \
    --prompt-mode "${PROTO}" \
    --seed "${SEED}" \
    --host 127.0.0.1 \
    --port "${PORT}" > "${SRV_LOG}" 2>&1 &
  SRV_PID=$!

  READY=0
  for _ in $(seq 1 240); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      echo "[AssistEval ERROR] Server died early for ${MK}/${PROTO}" >&2
      tail -n 30 "${SRV_LOG}" >&2 || true
      exit 1
    fi
    if "${PY_TRAIN}" -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', ${PORT})); s.close()" 2>/dev/null; then
      READY=1
      break
    fi
    sleep 0.5
  done
  if [[ "${READY}" -ne 1 ]]; then
    kill "${SRV_PID}" 2>/dev/null || true
    echo "[AssistEval ERROR] Server timed out on port ${PORT}" >&2
    exit 1
  fi

  CLI_RC=0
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
      --init-pose-noise 0.06 \
      --init-yaw-deg 30.0 \
      --seed "${SEED}" \
      --save-sample-video
  ) > "${CLI_LOG}" 2>&1 || CLI_RC=$?

  kill "${SRV_PID}" 2>/dev/null || true
  wait "${SRV_PID}" 2>/dev/null || true
  if [[ "${CLI_RC}" -ne 0 ]]; then
    echo "[AssistEval ERROR] Client failed for ${MK}/${PROTO} (rc=${CLI_RC})" >&2
    tail -n 30 "${CLI_LOG}" >&2 || true
    exit "${CLI_RC}"
  fi
  echo "[AssistEval DONE] ${MK}/${PROTO} @ $(date '+%T')"
done

echo "=== [RoboLab GPU-1 Assist ALL DONE] $(date '+%F %T') ==="
