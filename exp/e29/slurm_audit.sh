#!/usr/bin/env bash
#SBATCH --job-name=e29_audit
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/audit/slurm_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/audit/slurm_%j.err

set -euo pipefail
ROOT="/data4/buaahuangxiangyun/project/icl"
PY="$ROOT/env/train/e4_chain/bin/python"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

mkdir -p "$ROOT/exp/e29/outputs/audit" "$ROOT/exp/e29/outputs/cache"
cd "$ROOT/exp"

echo "=== Host: $(hostname) | Slurm GPUs: $CUDA_VISIBLE_DEVICES ==="
IFS=',' read -r -a GPU_ARR <<< "$CUDA_VISIBLE_DEVICES"
GPU0="${GPU_ARR[0]}"
GPU1="${GPU_ARR[1]}"
nvidia-smi -L

# 1. Build S5 leak-free compatibility cache once on GPU0
CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.compat_data

# 2. Run 8 gradient + weight audit configs across 2 GPUs in parallel
CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.audit_gradients --steps 2000 --seed 42 --gpu-resident-cache --shard-idx 0 --num-shards 2 &
PID0=$!
CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.audit_gradients --steps 2000 --seed 42 --gpu-resident-cache --shard-idx 1 --num-shards 2 &
PID1=$!

wait "$PID0"
wait "$PID1"
echo "=== E29 Audit Finished ==="
