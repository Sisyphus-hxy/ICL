#!/usr/bin/env bash
#SBATCH --job-name=e29_pre
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/encoders/slurm_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/encoders/slurm_%j.err

set -euo pipefail
SEED="${1:-42}"
ROOT="/data4/buaahuangxiangyun/project/icl"
PY="$ROOT/env/train/e4_chain/bin/python"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

mkdir -p "$ROOT/exp/e29/outputs/encoders"
cd "$ROOT/exp"

IFS=',' read -r -a GPU_ARR <<< "$CUDA_VISIBLE_DEVICES"
GPU0="${GPU_ARR[0]}"
GPU1="${GPU_ARR[1]}"
echo "=== E29 Full 2x2 Pretraining (32,184 steps, seed=$SEED, s5_all) | GPUs: $GPU0, $GPU1 ==="
nvidia-smi -L

COMMON_ARGS="--seed $SEED --s5-split s5_all --total-steps 32184 --eval-every 4023 --lambda-vid 0.25 --lambda-reuse 0.25 --lambda-compat 0.15 --lambda-reg 0.015 --max-skew-alpha 0.06 --compat-every 2 --gpu-resident-cache --skip-if-done"

# Wave 1: A_base (GPU0) & B_reuse (GPU1)
CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.pretrain --cell A_base $COMMON_ARGS &
PID0=$!
CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.pretrain --cell B_reuse $COMMON_ARGS &
PID1=$!
wait "$PID0"
wait "$PID1"

# Wave 2: C_compat (GPU0) & D_joint (GPU1)
CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.pretrain --cell C_compat $COMMON_ARGS &
PID0=$!
CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.pretrain --cell D_joint $COMMON_ARGS &
PID1=$!
wait "$PID0"
wait "$PID1"

echo "=== E29 Full 2x2 Pretraining (seed=$SEED) COMPLETE ==="
