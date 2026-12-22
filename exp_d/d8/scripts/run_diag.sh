#!/usr/bin/env bash
set -euo pipefail
GPU_UUID="$1"
shift
VARIANTS=("$@")

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d8/outputs/logs /tmp/mpl_d8
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d8
export OMP_NUM_THREADS=4

exec /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python -u -m exp_d.d8.eval_d61_d63_diag \
    --variants "${VARIANTS[@]}" \
    --seed 42 \
    > "exp_d/d8/outputs/logs/diag_d61_d63.log" 2>&1
