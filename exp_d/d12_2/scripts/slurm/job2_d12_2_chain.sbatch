#!/usr/bin/env bash
#SBATCH --job-name=d12_2_chain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d12_2/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d12_2/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d12_2/scripts/slurm/_common_env.sh

SEED=42
print_job_header "D12.2-NoReuse Goal Chain Policy Train (32,178) + Official Eval (N=1000+CF+NoDemo)"

EGL_ID="$(detect_egl_id)"
echo "[Job2 Chain] Auto-detected EGL_ID=${EGL_ID}"

echo "=== [Job2 Phase 3b] Train Goal Chain policy (noreuse_gated, seed=${SEED}) @ $(date '+%T') ==="
"${PY}" -u exp_d/d12_2/train_policy.py --benchmark chain --seed "${SEED}"
echo "=== [Job2 Phase 3b DONE] @ $(date '+%T') ==="

echo "=== [Job2 Phase 3d] Official 4-protocol MuJoCo eval (Goal Chain, EGL=${EGL_ID}) @ $(date '+%T') ==="
run_4proto_eval_parallel chain "${SEED}" "${EGL_ID}" 10 10 10 6
echo "=== [Job2 Goal Chain ALL COMPLETE] @ $(date '+%F %T') ==="
