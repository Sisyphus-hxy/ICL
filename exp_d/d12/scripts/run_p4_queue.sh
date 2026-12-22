#!/usr/bin/env bash
set -euo pipefail
# Run a sequence of Phase 4 distilled policy trainings + immediate 0E/0F offline diagnostics.
GPU_UUID="$1"
RUN_TAG="$2"
TEACHER_MODE="$3"
LAMBDA_CORR="$4"
shift 4
# Remaining args: "model:benchmark:seed"

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d12/outputs/logs /tmp/mpl_d12
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d12
export OMP_NUM_THREADS=4

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"

for item in "$@"; do
    IFS=':' read -r MODEL BM SEED <<< "$item"
    LOG="exp_d/d12/outputs/logs/p4_${RUN_TAG}_${MODEL}_${BM}_s${SEED}.log"
    echo "[$(date '+%F %T')] START Phase4 ${RUN_TAG} ${MODEL}/${BM}/s${SEED} on ${GPU_UUID}" | tee -a "$LOG"
    "$PY" -u -m exp_d.d12.phase4_distill \
        --mode train \
        --model "$MODEL" \
        --benchmark "$BM" \
        --seed "$SEED" \
        --teacher-mode "$TEACHER_MODE" \
        --lambda-corr "$LAMBDA_CORR" \
        --tau 0.05 \
        --run-tag "$RUN_TAG" \
        >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] DONE Phase4 TRAIN ${RUN_TAG} ${MODEL}/${BM}/s${SEED}" | tee -a "$LOG"

    DLOG="exp_d/d12/outputs/logs/p4_diag_${RUN_TAG}_${MODEL}_${BM}_s${SEED}.log"
    "$PY" -u -m exp_d.d12.phase4_diag \
        --run-tag "$RUN_TAG" \
        --models "$MODEL" \
        --benchmarks "$BM" \
        --seed "$SEED" \
        >> "$DLOG" 2>&1
    echo "[$(date '+%F %T')] DONE Phase4 DIAG ${RUN_TAG} ${MODEL}/${BM}/s${SEED}" | tee -a "$DLOG"
done
