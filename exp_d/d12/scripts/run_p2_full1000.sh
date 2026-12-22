#!/usr/bin/env bash
set -euo pipefail
# Run a sequence of Phase 2 full1000 and/or replay120 jobs on one GPU.
# Usage: run_p2_full1000.sh <GPU_UUID> <EGL_ID> <WORKERS> <mode:model:bm:seed:H> ...
#   mode in {full1000, replay120}
GPU_UUID="$1"
EGL_ID="$2"
WORKERS="$3"
shift 3

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d12/outputs/logs /tmp/mpl_d12
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d12
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"

for item in "$@"; do
    IFS=':' read -r MODE MODEL BM SEED H <<< "$item"
    LOG="exp_d/d12/outputs/logs/p2_${MODE}_${MODEL}_${BM}_s${SEED}_h${H}.log"
    echo "[$(date '+%F %T')] START Phase2 ${MODE} ${MODEL}/${BM}/s${SEED} H=${H} on ${GPU_UUID} (EGL=${EGL_ID})" | tee -a "$LOG"
    if [ "$MODE" = "full1000" ]; then
        "$PY" -u -m exp_d.d12.phase2_h_exec \
            --role full1000 \
            --model "$MODEL" \
            --benchmark "$BM" \
            --seed "$SEED" \
            --exec-horizon "$H" \
            --protocols default shifted \
            --egl-id "$EGL_ID" \
            --workers "$WORKERS" \
            --shard-size 25 \
            >> "$LOG" 2>&1
    else
        "$PY" -u -m exp_d.d12.phase2_h_exec \
            --role replay120 \
            --model "$MODEL" \
            --benchmark "$BM" \
            --seed "$SEED" \
            --exec-horizon "$H" \
            --egl-id "$EGL_ID" \
            --workers "$WORKERS" \
            >> "$LOG" 2>&1
    fi
    echo "[$(date '+%F %T')] DONE Phase2 ${MODE} ${MODEL}/${BM}/s${SEED} H=${H}" | tee -a "$LOG"
done
