#!/usr/bin/env bash
#SBATCH --job-name=d13_2_rl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d13_2/scripts/slurm/_common_env.sh

MODEL="${D13_2_MODEL:?Set D13_2_MODEL env var}"
BASE_PORT="${D13_2_BASE_PORT:-18400}"
SEED="${D13_2_SEED:-42}"

print_job_header "D13.2 RoboLab Encode + Train (38.47M) + Eval (Def240+Shf240+Real160): ${MODEL}"

# 1. Encode RoboLab sim demos & real DROID prompts with D13.2 frozen encoder
echo "=== [1/3] Encode RoboLab chunks & real prompts (${MODEL}) @ $(date '+%T') ==="
"${PY}" -u -m exp_d.d13_2.robolab_encode_and_eval \
  --cmd encode --model "${MODEL}" --seed "${SEED}" --droid-cache-dir "${D13_DROID_CACHE_DIR}"

# 2. Train exact 38.47M DroidCompactPolicy (20K steps, 300 demos)
echo "=== [2/3] Train RoboLab policy (${MODEL}) @ $(date '+%T') ==="
"${PY}" -u -m exp_d.d13_2.robolab_encode_and_eval \
  --cmd train --model "${MODEL}" --seed "${SEED}" --total-steps 20000

# 3. Closed-loop Isaac Sim 5.0 eval: Default (240) + Shifted (240) + Real-DROID (160) ONLY
PROTOS=(default shifted real_demo)
for idx in "${!PROTOS[@]}"; do
  PROTO="${PROTOS[$idx]}"
  PORT=$((BASE_PORT + idx))
  RUNS=3
  if [[ "${PROTO}" == "real_demo" ]]; then
    RUNS=2
  fi
  OUT_DIR="${REPO_ROOT}/exp_d/d13_2/outputs/robolab/eval/${MODEL}/seed${SEED}/${PROTO}"
  if [[ -f "${OUT_DIR}/test_summary.json" && -f "${OUT_DIR}/rollout_results.csv" ]]; then
    echo "[D13.2 RoboLabEval] Skipping completed ${MODEL}/${PROTO}"
    continue
  fi
  mkdir -p "${OUT_DIR}"

  SRV_LOG="${SLURM_LOG_DIR}/rl_srv_${MODEL}_${PROTO}_${SLURM_JOB_ID:-local}.log"
  CLI_LOG="${SLURM_LOG_DIR}/rl_cli_${MODEL}_${PROTO}_${SLURM_JOB_ID:-local}.log"
  echo "=== [3/3] RoboLab Eval ${MODEL}/${PROTO} (ws://127.0.0.1:${PORT}, runs=${RUNS}) @ $(date '+%T') ==="

  "${PY}" -u -m exp_d.d13_2.robolab_encode_and_eval \
    --cmd serve --model "${MODEL}" --prompt-mode "${PROTO}" --seed "${SEED}" \
    --host 127.0.0.1 --port "${PORT}" > "${SRV_LOG}" 2>&1 &
  SRV_PID=$!

  READY=0
  for _ in $(seq 1 240); do
    if ! kill -0 "${SRV_PID}" 2>/dev/null; then
      echo "[D13.2 RoboLabEval ERROR] Server died early; tail ${SRV_LOG}:" >&2
      tail -n 30 "${SRV_LOG}" >&2 || true
      exit 1
    fi
    if "${PY}" -c "import socket; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1', ${PORT})); s.close()" 2>/dev/null; then
      READY=1
      break
    fi
    sleep 0.5
  done
  if [[ "${READY}" -ne 1 ]]; then
    kill "${SRV_PID}" 2>/dev/null || true
    echo "[D13.2 RoboLabEval ERROR] Server timed out on port ${PORT}" >&2
    exit 1
  fi

  CLI_RC=0
  (
    set -euo pipefail
    source "${REPO_ROOT}/robolab/env_setup.sh"
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab:${REPO_ROOT}/exp"
    python -u "${REPO_ROOT}/exp_d/d13/robolab/eval_client.py" \
      --model "${MODEL}" \
      --prompt-mode "${PROTO}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --num-envs 8 \
      --num-runs "${RUNS}" \
      --init-pose-noise 0.06 \
      --init-yaw-deg 30.0 \
      --seed "${SEED}" \
      --output-dir "${OUT_DIR}"
  ) > "${CLI_LOG}" 2>&1 || CLI_RC=$?

  kill "${SRV_PID}" 2>/dev/null || true
  wait "${SRV_PID}" 2>/dev/null || true

  if [[ "${CLI_RC}" -ne 0 ]]; then
    echo "[D13.2 RoboLabEval ERROR] Client failed for ${MODEL}/${PROTO} (rc=${CLI_RC}); tail ${CLI_LOG}:" >&2
    tail -n 30 "${CLI_LOG}" >&2 || true
    exit "${CLI_RC}"
  fi
  echo "[D13.2 RoboLabEval DONE] ${MODEL}/${PROTO} @ $(date '+%T')"
done

echo "=== [D13.2 RoboLab ${MODEL} ALL COMPLETE] $(date '+%F %T') ==="
