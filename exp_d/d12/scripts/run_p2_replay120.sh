#!/usr/bin/env bash
set -euo pipefail
GPU_UUID="$1"
EGL_ID="$2"
WORKERS="$3"
shift 3
# Remaining args: pairs of "model:H" e.g. d3_cell_reuse:12 d3_cell_reuse:6 ...

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d12/outputs/logs /tmp/mpl_d12
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d12
export OMP_NUM_THREADS=2

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"

for item in "$@"; do
    MODEL="${item%%:*}"
    H="${item##*:}"
    LOG="exp_d/d12/outputs/logs/p2_replay120_${MODEL}_h${H}.log"
    echo "[$(date '+%F %T')] START Phase2 Replay120 ${MODEL} H=${H} on ${GPU_UUID} (EGL=${EGL_ID})" | tee -a "$LOG"
    "$PY" -u -m exp_d.d12.phase2_h_exec \
        --role replay120 \
        --model "$MODEL" \
        --benchmark combination \
        --seed 42 \
        --exec-horizon "$H" \
        --egl-id "$EGL_ID" \
        --workers "$WORKERS" \
        >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] DONE Phase2 Replay120 ${MODEL} H=${H}" | tee -a "$LOG"
done
