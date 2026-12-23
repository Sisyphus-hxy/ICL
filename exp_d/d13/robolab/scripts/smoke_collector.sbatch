#!/usr/bin/env bash
#SBATCH --job-name=d13_rl_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/robolab/env_setup.sh
export REPO_ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab:${REPO_ROOT}/exp"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

echo "=== [RoboLab Collector Smoke Check] $(date '+%F %T') | Job=${SLURM_JOB_ID:-local} ==="
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv

python -u exp_d/d13/robolab/collect_demos.py \
  --smoke-check \
  --num-envs 8 \
  --init-pose-noise 0.06 \
  --init-yaw-deg 30.0 \
  --max-steps 220

echo "=== [RoboLab Collector Smoke Check DONE] $(date '+%F %T') ==="
