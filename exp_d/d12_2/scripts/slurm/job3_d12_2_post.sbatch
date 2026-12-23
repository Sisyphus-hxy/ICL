#!/usr/bin/env bash
#SBATCH --job-name=d12_2_post
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d12_2/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d12_2/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d12_2/scripts/slurm/_common_env.sh

print_job_header "D12.2 Phase 3e (0E-KV & 0F Diagnostics) + Phase 4 (Core Attribution Stats)"

echo "=== [Job3 Phase 3e] Running 0E-KV & 0F diagnostics @ $(date '+%T') ==="
"${PY}" -u exp_d/d12_2/run_diagnostics.py --stages phase0e phase0f
echo "=== [Job3 Phase 3e DONE] @ $(date '+%T') ==="

echo "=== [Job3 Phase 4] Running core attribution analysis @ $(date '+%T') ==="
"${PY}" -u exp_d/d12_2/analyze_d12_2.py
echo "=== [Job3 Phase 4 DONE] @ $(date '+%F %T') ==="
