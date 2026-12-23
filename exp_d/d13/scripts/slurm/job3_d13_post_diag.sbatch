#!/usr/bin/env bash
#SBATCH --job-name=d13_post_diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d13/scripts/slurm/_common_env.sh

SEED=42
print_job_header "D13 Post-Policy Diagnostics (Phase 0E-KV, Phase 0F) & Report Aggregation"

echo "=== [Job3 Step 1] Phase 0E-KV & Phase 0F (all available models: baselines + d13_lam [+ d13_reuse if synced]) ==="
"${PY}" -u -m exp_d.d13.eval_diagnostics \
  --models lam_base d3_cell_reuse d13_lam d13_reuse \
  --stages phase0e phase0f \
  --seed "${SEED}" \
  --droid-cache-dir "${D13_DROID_CACHE_DIR}"

echo "=== [Job3 Step 2] Phase 0E-KV & Phase 0F for d13_lam @ step_016000 ==="
"${PY}" -u -m exp_d.d13.eval_diagnostics \
  --models d13_lam \
  --milestone step_016000 \
  --stages phase0e phase0f \
  --seed "${SEED}" \
  --droid-cache-dir "${D13_DROID_CACHE_DIR}"

echo "=== [Job3 Step 3] Final Aggregation, Paired Stats, Figures & REPORT.md ==="
"${PY}" -u -m exp_d.d13.analyze_and_report --seed "${SEED}"

echo "=== [Job3 COMPLETE] @ $(date '+%F %T') ==="
