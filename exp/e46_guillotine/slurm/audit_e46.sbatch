#!/usr/bin/env bash
#SBATCH --job-name=e46_aud
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e46_guillotine/outputs/logs/audit_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e46_guillotine/outputs/logs/audit_%x_%j.log

set -euo pipefail
RUN_TAG="${1:?Usage: sbatch audit_e46.sbatch <run_tag>}"

ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e46_guillotine/outputs/logs" "$ROOT/exp/e46_guillotine/outputs/audit"
cd "$ROOT/exp"

echo "=== E46 Offline Space Audit | tag=$RUN_TAG | job=${SLURM_JOB_ID:-local} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e46_guillotine.audit_e46 \
  --name "$RUN_TAG" \
  --ckpt "$ROOT/exp/e46_guillotine/outputs/encoders/$RUN_TAG/seed_42/last_ema.pt" \
  --output "$ROOT/exp/e46_guillotine/outputs/audit/${RUN_TAG}_audit.json" \
  --n-perm 500 \
  --seed 42

echo "=== DONE E46 Audit ($RUN_TAG) ==="
