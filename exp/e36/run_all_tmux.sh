#!/usr/bin/env bash
set -euo pipefail

SEED="${1:-42}"
WS_ROOT="/data2/huangxiangyun/project/icl"
PY="$WS_ROOT/bpp/env/bpp-sm120/bin/python"
E36_OUT="$WS_ROOT/exp/e36/outputs"
GPU0_UUID="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
GPU1_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"

mkdir -p "$E36_OUT"
LOG_FILE="$E36_OUT/e36_pipeline_s${SEED}.log"

export PYTHONPATH="$WS_ROOT/exp"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

{
  echo "============================================================"
  echo "[E36 Pipeline] Started at $(date '+%Y-%m-%d %H:%M:%S')"
  echo "[E36 Pipeline] Step 1/2: 3-Stage Pretraining on GPU 0 ($GPU0_UUID)"
  echo "============================================================"

  CUDA_VISIBLE_DEVICES="$GPU0_UUID" "$PY" -u -m e36.pretrain \
    --seed "$SEED" \
    --eval-every 500

  echo "============================================================"
  echo "[E36 Pipeline] Pretraining DONE at $(date '+%Y-%m-%d %H:%M:%S')"
  echo "[E36 Pipeline] Step 2/2: Parallel Dual-GPU Evaluation (GPU 0 + GPU 1)"
  echo "============================================================"

  (
    CUDA_VISIBLE_DEVICES="$GPU0_UUID" "$PY" -u -m e36.eval_repr --seed "$SEED" --include-stage1
    CUDA_VISIBLE_DEVICES="$GPU0_UUID" "$PY" -u -m e36.eval_donor_necessity --seed "$SEED"
  ) > "$E36_OUT/eval_gpu0_s${SEED}.log" 2>&1 &
  PID_GPU0=$!

  bash "$WS_ROOT/exp/e36/run_downstream.sh" "$SEED" 1 > "$E36_OUT/eval_gpu1_s${SEED}.log" 2>&1 &
  PID_GPU1=$!

  echo "[E36 Pipeline] GPU 0 eval PID=$PID_GPU0 | GPU 1 downstream PID=$PID_GPU1"
  wait "$PID_GPU0"
  echo "[E36 Pipeline] GPU 0 Repr + Donor Necessity DONE at $(date '+%Y-%m-%d %H:%M:%S')"
  wait "$PID_GPU1"
  echo "[E36 Pipeline] GPU 1 Downstream BC + Closed-Loop DONE at $(date '+%Y-%m-%d %H:%M:%S')"

  echo "============================================================"
  echo "[E36 Pipeline] ALL DONE at $(date '+%Y-%m-%d %H:%M:%S')"
  echo "============================================================"
} 2>&1 | tee "$LOG_FILE"
