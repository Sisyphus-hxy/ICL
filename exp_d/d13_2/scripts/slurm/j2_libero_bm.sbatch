#!/usr/bin/env bash
#SBATCH --job-name=d13_2_lib
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=28
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13_2/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d13_2/scripts/slurm/_common_env.sh

MODEL="${D13_2_MODEL:?Set D13_2_MODEL env var}"
BM="${D13_2_BENCHMARK:?Set D13_2_BENCHMARK env var (combination|chain)}"
SEED="${D13_2_SEED:-42}"

print_job_header "D13.2 LIBERO Policy Train + Official Eval (N=1000 Def+Shf): ${MODEL} / ${BM}"

EGL_ID="$(detect_egl_id)"
echo "[D13.2 LIBERO] Auto-detected EGL_ID=${EGL_ID}"

echo "=== [1/2] Train ${MODEL} / ${BM} (5% S5, 37.54M D2CompactPolicy) @ $(date '+%T') ==="
"${PY}" -u -m exp_d.d13_2.train_policy \
  --model "${MODEL}" --benchmark "${BM}" --seed "${SEED}"

echo "=== [2/2] Eval ${MODEL} / ${BM} (Default 500 + Shifted 500) @ $(date '+%T') ==="
run_2proto_libero_eval_parallel "${MODEL}" "${BM}" "${SEED}" "${EGL_ID}" 12 12

echo "=== [D13.2 LIBERO ${MODEL}/${BM} COMPLETE] $(date '+%F %T') ==="
