#!/usr/bin/env bash
#SBATCH --job-name=d13_2_diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d13_2/scripts/slurm/_common_env.sh

STAGES="${D13_2_DIAG_STAGES:-all}"
MODELS="${D13_2_DIAG_MODELS:-d13_2_lam d13_2_a d13_2_b d13_2_c d13_2_d}"
print_job_header "D13.2 Phase 3 Diagnostics (stages=${STAGES}, models=${MODELS})"

"${PY}" -u -m exp_d.d13_2.diagnostics \
  --models ${MODELS} \
  --stages ${STAGES} \
  --seed 42 \
  --droid-cache-dir "${D13_DROID_CACHE_DIR}"

echo "=== [D13.2 Phase 3 Diagnostics COMPLETE] $(date '+%F %T') ==="
