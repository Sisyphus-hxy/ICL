#!/usr/bin/env bash
set -euo pipefail
GPU_UUID="$1"
shift

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d8_1/outputs/logs /tmp/mpl_d81
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d81
export OMP_NUM_THREADS=4

exec /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python -u -m exp_d.d8_1.eval_diagnostics \
    "$@" \
    > "exp_d/d8_1/outputs/logs/diag_s42.log" 2>&1
