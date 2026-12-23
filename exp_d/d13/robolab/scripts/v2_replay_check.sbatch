#!/usr/bin/env bash
#SBATCH --job-name=d13_rl_v2chk
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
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

echo "=== [Step 1] Re-curate & encode sharper Real DROID prompts ==="
env/train/e4_chain/bin/python -u -m exp_d.d13.robolab.real_droid_prompts \
  --droid-cache-dir "${D13_DROID_CACHE_DIR}" \
  --prompts-per-task 5 \
  --seed 42 \
  --overwrite

echo "=== [Step 2] Verify v2 grasp geometry + JointPos open-loop replay ==="
source "${REPO_ROOT}/robolab/env_setup.sh"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/robolab:${REPO_ROOT}/exp"
python -u exp_d/d13/robolab/collect_demos.py \
  --tasks MustardInLeftBinTask FoodPacking1BoxesTask BananaInBowlTask RubiksCubeTask \
  --num-envs 8 \
  --target-successes 4 \
  --max-batches 2 \
  --init-pose-noise 0.0 \
  --flange-z 0.157 \
  --output-dir exp_d/d13/robolab/outputs/v2_replay_check \
  --verify-jointpos-replay \
  --overwrite

echo "=== [v2 + Replay Check DONE] $(date '+%F %T') ==="
