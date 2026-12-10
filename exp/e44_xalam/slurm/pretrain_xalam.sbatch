#!/usr/bin/env bash
#SBATCH --job-name=e44_xalam_pre
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/pretrain_%x_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/pretrain_%x_%j.log

set -euo pipefail
ARM="${1:?Usage: sbatch pretrain_xalam.sbatch <single|cross> <run_tag>}"
RUN_TAG="${2:?Usage: sbatch pretrain_xalam.sbatch <single|cross> <run_tag>}"

ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e44_xalam/outputs/logs" "$ROOT/exp/e44_xalam/outputs/encoders/$RUN_TAG/seed_42"
cd "$ROOT/exp"

echo "=== E44 XALAM Pretraining | arm=$ARM | tag=$RUN_TAG | job=${SLURM_JOB_ID:-local} | gpu=${CUDA_VISIBLE_DEVICES:-unset} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e44_xalam.pretrain_xalam \
  --arm "$ARM" \
  --run-tag "$RUN_TAG" \
  --seed 42 \
  --output-dir "$ROOT/exp/e44_xalam/outputs/encoders/$RUN_TAG/seed_42" \
  --total-steps 16000 \
  --log-every 1000 \
  --skip-if-done

echo "=== DONE E44 XALAM Pretraining ($RUN_TAG) ==="
