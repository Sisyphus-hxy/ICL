#!/usr/bin/env bash
#SBATCH --job-name=e45_pre
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=18G
#SBATCH --time=00:45:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e45_subspace/outputs/logs/pretrain_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e45_subspace/outputs/logs/pretrain_%x_%j.log

set -euo pipefail
ARM="${1:?Usage: sbatch pretrain_e45.sbatch <ctrl_e34d_singlevid|subspace_w4|subspace_bgate_w6> <run_tag>}"
RUN_TAG="${2:?Usage: sbatch pretrain_e45.sbatch <arm> <run_tag>}"
shift 2

ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e45_subspace/outputs/logs" "$ROOT/exp/e45_subspace/outputs/encoders/$RUN_TAG/seed_42"
cd "$ROOT/exp"

echo "=== E45 Pretraining | arm=$ARM | tag=$RUN_TAG | job=${SLURM_JOB_ID:-local} | gpu=${CUDA_VISIBLE_DEVICES:-unset} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e45_subspace.pretrain_e45 \
  --arm "$ARM" \
  --run-tag "$RUN_TAG" \
  --seed 42 \
  --output-dir "$ROOT/exp/e45_subspace/outputs/encoders/$RUN_TAG/seed_42" \
  --total-steps 16000 \
  --eval-every 4000 \
  --skip-if-done \
  "$@"

echo "=== DONE E45 Pretraining ($RUN_TAG) ==="
