#!/usr/bin/env bash
#SBATCH --job-name=e44_pol_tr
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/pol_train_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/pol_train_%x_%j.log

set -euo pipefail
BENCH="${1:?Usage: sbatch train_xalam_policy.sbatch <combination|chain> <run_tag>}"
RUN_TAG="${2:?Usage: sbatch train_xalam_policy.sbatch <combination|chain> <run_tag>}"

ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e44_xalam/outputs/logs" "$ROOT/exp/e44_xalam/outputs/policies_pure5"
cd "$ROOT/exp"

echo "=== E44 XALAM S5 Policy Training | bench=$BENCH | tag=$RUN_TAG | job=${SLURM_JOB_ID:-local} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e44_xalam.train_eval_xalam_policy \
  --role train \
  --benchmark "$BENCH" \
  --run-tag "$RUN_TAG" \
  --seed 42 \
  --encoder-ckpt "$ROOT/exp/e44_xalam/outputs/encoders/$RUN_TAG/seed_42/last_ema.pt" \
  --output-dir "$ROOT/exp/e44_xalam/outputs/policies_pure5/${BENCH}_${RUN_TAG}" \
  --skip-if-done

echo "=== DONE E44 XALAM S5 Policy Training (${BENCH}_${RUN_TAG}) ==="
