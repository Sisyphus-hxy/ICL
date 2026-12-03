#!/usr/bin/env bash
#SBATCH --job-name=e29_memo
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/downstream/slurm_memonly_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/downstream/slurm_memonly_%j.err

set -euo pipefail
ROOT="/data4/buaahuangxiangyun/project/icl"
PY="$ROOT/env/train/e4_chain/bin/python"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

mkdir -p "$ROOT/exp/e29/outputs/downstream/memory_only"
cd "$ROOT/exp"

IFS=',' read -r -a GPU_ARR <<< "$CUDA_VISIBLE_DEVICES"
GPU0="${GPU_ARR[0]}"
GPU1="${GPU_ARR[1]}"
echo "=== E29 E28-Style Memory-Only Supplement (seeds 42 101 202) | GPUs: $GPU0, $GPU1 ==="

CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.eval_memory_only --cells A_base B_reuse --seeds 42 101 202 --steps 3000 &
PID0=$!
CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.eval_memory_only --cells C_compat D_joint --seeds 42 101 202 --steps 3000 &
PID1=$!
wait "$PID0"
wait "$PID1"

echo "=== E29 Memory-Only Supplement COMPLETE ==="
