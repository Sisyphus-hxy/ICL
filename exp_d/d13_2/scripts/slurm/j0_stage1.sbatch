#!/usr/bin/env bash
#SBATCH --job-name=d13_2_s1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d13_2/scripts/slurm/_common_env.sh

print_job_header "D13.2 Shared Mixed-Batch Stage 1 (0 -> 4,000 steps, seed=42)"

"${PY}" -u -m exp_d.d13_2.pretrain \
  --stage stage1 \
  --seed 42 \
  --droid-cache-dir "${D13_DROID_CACHE_DIR}" \
  --libero-storage auto \
  --droid-storage slab \
  --droid-slab-gb 22.0 \
  --droid-slab-device auto \
  --droid-slab-refresh-steps 2000 \
  --total-steps 32000 \
  --stage1-steps 4000 \
  --stage2-end 8000 \
  --log-every 200 \
  --eval-every 2000

echo "=== [D13.2 Stage 1 COMPLETE] $(date '+%F %T') ==="
