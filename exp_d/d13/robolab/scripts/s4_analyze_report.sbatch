#!/usr/bin/env bash
#SBATCH --job-name=d13_rl_report
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/robolab/outputs/logs/%x_%j.err

set -euo pipefail
unset LD_LIBRARY_PATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export REPO_ROOT="/data4/buaahuangxiangyun/project/icl"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"
export MPLCONFIGDIR="${REPO_ROOT}/exp_d/d13/robolab/outputs/logs/matplotlib"
cd "${REPO_ROOT}"

env/train/e4_chain/bin/python -u -m exp_d.d13.robolab.analyze_robolab --seed 42
echo "=== [RoboLab Report DONE] $(date '+%F %T') ==="
