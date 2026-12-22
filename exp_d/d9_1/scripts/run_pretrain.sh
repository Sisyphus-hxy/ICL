#!/usr/bin/env bash
set -euo pipefail
GPU_UUID="$1"
VARIANT="$2"
shift 2

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d9_1/outputs/logs /tmp/mpl_d91
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d91
export OMP_NUM_THREADS=4

exec /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python -u -m exp_d.d9_1.pretrain \
    --variant "$VARIANT" \
    --seed 42 \
    --total-steps 16000 \
    --stop-step 16000 \
    --eval-every 2000 \
    --log-every 200 \
    --gpu-resident \
    --resume \
    "$@" \
    >> "exp_d/d9_1/outputs/logs/pretrain_${VARIANT}_s42.log" 2>&1
