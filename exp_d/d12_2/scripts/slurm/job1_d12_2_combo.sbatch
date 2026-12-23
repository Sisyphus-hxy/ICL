#!/usr/bin/env bash
#SBATCH --job-name=d12_2_combo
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
print_job_header "D12.2-NoReuse Combination Policy Train (20K) + Official Eval (N=1000+CF+NoDemo)"

EGL_ID="$(detect_egl_id)"
echo "[Job1 Combo] Auto-detected EGL_ID=${EGL_ID}"

echo "=== [Job1 Phase 3a] Train Combination policy (noreuse_gated, seed=${SEED}) @ $(date '+%T') ==="
"${PY}" -u exp_d/d12_2/train_policy.py --benchmark combination --seed "${SEED}"
echo "=== [Job1 Phase 3a DONE] @ $(date '+%T') ==="

echo "=== [Job1 Phase 3c] Official 4-protocol MuJoCo eval (Combination, EGL=${EGL_ID}) @ $(date '+%T') ==="
run_4proto_eval_parallel combination "${SEED}" "${EGL_ID}" 12 12 6 6
echo "=== [Job1 Combination ALL COMPLETE] @ $(date '+%F %T') ==="
