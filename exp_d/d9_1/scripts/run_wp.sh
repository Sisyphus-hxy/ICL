#!/usr/bin/env bash
set -euo pipefail
GPU_UUID="$1"
EGL_ID="$2"
VARIANT="$3"
WORKERS="${4:-16}"

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d9_1/outputs/logs /tmp/mpl_d91
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d91
export OMP_NUM_THREADS=2

exec /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python -u -m exp_d.d9_1.eval_wp_breakdown \
    --role eval \
    --model "$VARIANT" \
    --egl-id "$EGL_ID" \
    --workers "$WORKERS" \
    > "exp_d/d9_1/outputs/logs/wp_${VARIANT}_s42.log" 2>&1
