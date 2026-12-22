#!/usr/bin/env bash
set -euo pipefail
GPU_UUID="$1"
EGL_ID="$2"
VARIANT="$3"
BENCHMARK="$4"
WORKERS="${5:-12}"
SEED="${6:-42}"

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d11/outputs/logs /tmp/mpl_d11
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d11
export OMP_NUM_THREADS=2

exec /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python -u -m exp_d.d11.eval_cl \
    --role eval \
    --variant "$VARIANT" \
    --benchmark "$BENCHMARK" \
    --seed "$SEED" \
    --egl-id "$EGL_ID" \
    --workers "$WORKERS" \
    > "exp_d/d11/outputs/logs/eval_cl_${VARIANT}_${BENCHMARK}_s${SEED}.log" 2>&1
