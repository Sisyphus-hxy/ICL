#!/usr/bin/env bash
#SBATCH --job-name=e29_repr
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/eval_repr/slurm_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/eval_repr/slurm_%j.err

set -euo pipefail
SEEDS="${*:-42 101 202}"
ROOT="/data4/buaahuangxiangyun/project/icl"
PY="$ROOT/env/train/e4_chain/bin/python"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

mkdir -p "$ROOT/exp/e29/outputs/eval_repr"
cd "$ROOT/exp"

IFS=',' read -r -a GPU_ARR <<< "$CUDA_VISIBLE_DEVICES"
GPU0="${GPU_ARR[0]}"
GPU1="${GPU_ARR[1]}"
echo "=== E29 8-Axis Representation Evaluation (seeds=$SEEDS) | GPUs: $GPU0, $GPU1 ==="

CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.eval_representation --seeds $SEEDS --shard-idx 0 --num-shards 2 --skip-if-done &
PID0=$!
CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.eval_representation --seeds $SEEDS --shard-idx 1 --num-shards 2 --skip-if-done &
PID1=$!
wait "$PID0"
wait "$PID1"

echo "=== E29 8-Axis Representation Evaluation COMPLETE ==="
