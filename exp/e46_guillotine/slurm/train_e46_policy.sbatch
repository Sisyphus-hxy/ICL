#!/usr/bin/env bash
#SBATCH --job-name=e46_tr
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=22G
#SBATCH --time=01:05:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e46_guillotine/outputs/logs/pol_train_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e46_guillotine/outputs/logs/pol_train_%x_%j.log

set -euo pipefail
BENCH="${1:?Usage: sbatch train_e46_policy.sbatch <combination|chain> <run_tag>}"
RUN_TAG="${2:?Usage: sbatch train_e46_policy.sbatch <combination|chain> <run_tag>}"

ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e46_guillotine/outputs/logs" "$ROOT/exp/e46_guillotine/outputs/policies_pure5"
cd "$ROOT/exp"

echo "=== E46 S5 Policy Training | bench=$BENCH | tag=$RUN_TAG | job=${SLURM_JOB_ID:-local} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e46_guillotine.train_eval_e46_policy \
  --role train \
  --benchmark "$BENCH" \
  --run-tag "$RUN_TAG" \
  --seed 42 \
  --encoder-ckpt "$ROOT/exp/e46_guillotine/outputs/encoders/$RUN_TAG/seed_42/last_ema.pt" \
  --output-dir "$ROOT/exp/e46_guillotine/outputs/policies_pure5/${BENCH}_${RUN_TAG}" \
  --skip-if-done

echo "=== DONE E46 S5 Policy Training (${BENCH}_${RUN_TAG}) ==="
