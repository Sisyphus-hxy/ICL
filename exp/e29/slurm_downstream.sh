#!/usr/bin/env bash
#SBATCH --job-name=e29_down
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:2
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/downstream/slurm_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp/e29/outputs/downstream/slurm_%j.err

set -euo pipefail
SEED="${1:-42}"
ROOT="/data4/buaahuangxiangyun/project/icl"
PY="$ROOT/env/train/e4_chain/bin/python"
export PYTHONPATH="$ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

mkdir -p "$ROOT/exp/e29/outputs/downstream"
cd "$ROOT/exp"

IFS=',' read -r -a GPU_ARR <<< "$CUDA_VISIBLE_DEVICES"
GPU0="${GPU_ARR[0]}"
GPU1="${GPU_ARR[1]}"
echo "=== E29 Downstream 5% Policy Validation (seed=$SEED) | GPUs: $GPU0, $GPU1 ==="

run_cell() {
  local CELL="$1"
  local GPU="$2"
  echo ">>> [GPU $GPU] Training unmodified X_Res_Vis (5% S5) for $CELL (seed=$SEED)..."
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m e29.train_downstream \
    --cell "$CELL" --encoder-seed "$SEED" --policy-seed "$SEED" --pool-tag s5 --skip-if-done
  echo ">>> [GPU $GPU] Closed-loop 5-protocol LIBERO eval for $CELL (seed=$SEED)..."
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m e29.eval_downstream \
    --cell "$CELL" --seed "$SEED" --pool-tag s5 --egl-id "$GPU" --workers 20 --shard-size 25
}

# Wave 1: A_base (GPU0) & B_reuse (GPU1)
run_cell A_base "$GPU0" &
PID0=$!
run_cell B_reuse "$GPU1" &
PID1=$!
wait "$PID0"
wait "$PID1"

# Wave 2: C_compat (GPU0) & D_joint (GPU1)
run_cell C_compat "$GPU0" &
PID0=$!
run_cell D_joint "$GPU1" &
PID1=$!
wait "$PID0"
wait "$PID1"

echo "=== E29 Downstream Validation (seed=$SEED) COMPLETE ==="
