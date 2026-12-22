#!/usr/bin/env bash
set -euo pipefail
# Run one Phase 1 (model, benchmark, seed) item: train policy -> official N=1000+CF+NoDemo eval.
GPU_UUID="$1"
EGL_ID="$2"
MODEL="$3"
BENCHMARK="$4"
SEED="$5"
WORKERS="${6:-10}"

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d12/outputs/logs /tmp/mpl_d12
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d12
export OMP_NUM_THREADS=4

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"
TR_LOG="exp_d/d12/outputs/logs/p1_train_${MODEL}_${BENCHMARK}_s${SEED}.log"
EV_LOG="exp_d/d12/outputs/logs/p1_eval_${MODEL}_${BENCHMARK}_s${SEED}.log"

echo "[$(date '+%F %T')] START TRAIN ${MODEL}/${BENCHMARK}/s${SEED} on ${GPU_UUID}" | tee -a "$TR_LOG"
"$PY" -u -m exp_d.d12.train_policy \
    --model "$MODEL" \
    --benchmark "$BENCHMARK" \
    --seed "$SEED" \
    >> "$TR_LOG" 2>&1
echo "[$(date '+%F %T')] DONE TRAIN ${MODEL}/${BENCHMARK}/s${SEED}" | tee -a "$TR_LOG"

export OMP_NUM_THREADS=2
echo "[$(date '+%F %T')] START EVAL ${MODEL}/${BENCHMARK}/s${SEED} on ${GPU_UUID} (EGL=${EGL_ID}, W=${WORKERS})" | tee -a "$EV_LOG"
"$PY" -u -m exp_d.d12.eval_cl \
    --role eval \
    --model "$MODEL" \
    --benchmark "$BENCHMARK" \
    --seed "$SEED" \
    --egl-id "$EGL_ID" \
    --workers "$WORKERS" \
    >> "$EV_LOG" 2>&1
echo "[$(date '+%F %T')] DONE EVAL ${MODEL}/${BENCHMARK}/s${SEED}" | tee -a "$EV_LOG"
