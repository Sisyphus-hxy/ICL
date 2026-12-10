#!/usr/bin/env bash
#SBATCH --job-name=e43_ci_ch_tr
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/e43_chain_train_%j.log
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e44_xalam/outputs/logs/e43_chain_train_%j.log

set -euo pipefail
ROOT="/data4/buaahuangxiangyun/project/icl"
source "$ROOT/env/train/common.sh"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$ROOT/exp/e44_xalam/outputs/logs" "$ROOT/exp/e43/outputs/policies_pure5"
cd "$ROOT/exp"

echo "=== E43-Ctrl-SingleVidCI Goal Chain S5=700 Training | job=${SLURM_JOB_ID:-local} | gpu=${CUDA_VISIBLE_DEVICES:-unset} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

"$E4_PYTHON" -u -m e43.train_eval_wholevid_policy \
  --role train \
  --benchmark chain \
  --run-tag ctrl_singlevid_ci \
  --seed 42 \
  --encoder-ckpt "$ROOT/exp/e43/outputs/encoders/ctrl_singlevid_ci/seed_42/last_ema.pt" \
  --output-dir "$ROOT/exp/e43/outputs/policies_pure5/chain_ctrl_singlevid_ci" \
  --skip-if-done

echo "=== DONE E43-Ctrl-SingleVidCI Goal Chain S5 Training ==="
