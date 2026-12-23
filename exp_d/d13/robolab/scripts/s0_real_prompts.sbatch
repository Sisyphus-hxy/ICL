#!/usr/bin/env bash
#SBATCH --job-name=d13_rl_realp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.err

set -euo pipefail
unset LD_LIBRARY_PATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export REPO_ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
export D13_DROID_CACHE_DIR="${REPO_ROOT}/caches/dinov2_reg_b14_s3_p4x4_droid"
cd "${REPO_ROOT}"

echo "=== [RoboLab Real DROID Prompt Curation & 5-Model Encoding] $(date '+%F %T') ==="
env/train/e4_chain/bin/python -u -m exp_d.d13.robolab.real_droid_prompts \
  --droid-cache-dir "${D13_DROID_CACHE_DIR}" \
  --prompts-per-task 5 \
  --seed 42
echo "=== [RoboLab Real DROID Prompts DONE] $(date '+%F %T') ==="
