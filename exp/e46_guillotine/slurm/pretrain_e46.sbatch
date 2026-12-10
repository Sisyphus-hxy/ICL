#!/usr/bin/env bash
#SBATCH --job-name=e46_pre
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=18G
#SBATCH --time=00:35:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e46_guillotine/outputs/logs/pretrain_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e46_guillotine/outputs/logs/pretrain_%x_%j.log

set -euo pipefail
ARM="${1:?Usage: sbatch pretrain_e46.sbatch <singlevid_relbase_w4|guillotine_relbase_w4|guillotine_e34d_w4> <run_tag>}"
RUN_TAG="${2:?Usage: sbatch pretrain_e46.sbatch <arm> <run_tag>}"
shift 2

ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e46_guillotine/outputs/logs" "$ROOT/exp/e46_guillotine/outputs/encoders/$RUN_TAG/seed_42" "$ROOT/exp/e46_guillotine/outputs/audit"
cd "$ROOT/exp"

echo "=== E46 Pretraining + Mandatory Offline Audit | arm=$ARM | tag=$RUN_TAG | job=${SLURM_JOB_ID:-local} | gpu=${CUDA_VISIBLE_DEVICES:-unset} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e46_guillotine.pretrain_e46 \
  --arm "$ARM" \
  --run-tag "$RUN_TAG" \
  --seed 42 \
  --output-dir "$ROOT/exp/e46_guillotine/outputs/encoders/$RUN_TAG/seed_42" \
  --lookahead-window 4 \
  --num-horizons 3 \
  --total-steps 16000 \
  --eval-every 4000 \
  --skip-if-done \
  "$@"

"$E4_PYTHON" -u -m e46_guillotine.audit_e46 \
  --name "$RUN_TAG" \
  --ckpt "$ROOT/exp/e46_guillotine/outputs/encoders/$RUN_TAG/seed_42/last_ema.pt" \
  --output "$ROOT/exp/e46_guillotine/outputs/audit/${RUN_TAG}_audit.json" \
  --n-perm 500 \
  --seed 42

echo "=== DONE E46 Pretraining + Audit ($RUN_TAG) ==="
