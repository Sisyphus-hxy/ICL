#!/usr/bin/env bash
#SBATCH --job-name=d13_rl_collect
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/robolab/env_setup.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export REPO_ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab:${REPO_ROOT}/exp"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

TASKS_STR="${ROBOLAB_TASKS:?Set ROBOLAB_TASKS env var (space-separated task names)}"
NUM_ENVS="${ROBOLAB_NUM_ENVS:-10}"
TARGET_SUCC="${ROBOLAB_TARGET_SUCC:-50}"
MAX_BATCHES="${ROBOLAB_MAX_BATCHES:-16}"
NOISE_M="${ROBOLAB_NOISE_M:-0.05}"
YAW_DEG="${ROBOLAB_YAW_DEG:-25.0}"
FLANGE_Z="${ROBOLAB_FLANGE_Z:-0.157}"
SEED_BASE="${ROBOLAB_SEED_BASE:-100}"

read -r -a TASK_ARR <<< "${TASKS_STR}"
echo "=== [RoboLab Demo Collection] $(date '+%F %T') | Job=${SLURM_JOB_ID:-local} | tasks=${#TASK_ARR[@]} ==="
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv

python -u exp_d/d13/robolab/collect_demos.py \
  --tasks "${TASK_ARR[@]}" \
  --num-envs "${NUM_ENVS}" \
  --target-successes "${TARGET_SUCC}" \
  --max-batches "${MAX_BATCHES}" \
  --init-pose-noise "${NOISE_M}" \
  --init-yaw-deg "${YAW_DEG}" \
  --flange-z "${FLANGE_Z}" \
  --seed-base "${SEED_BASE}" \
  --max-steps 230

echo "=== [RoboLab Demo Collection DONE] $(date '+%F %T') ==="
