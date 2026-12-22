#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d8/outputs/logs /tmp/mpl_d8
export CUDA_VISIBLE_DEVICES=GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d8
export OMP_NUM_THREADS=4

exec /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python -u -m exp_d.d8.pretrain \
    --variant d8_aligned \
    --seed 42 \
    --total-steps 16000 \
    --stop-step 16000 \
    --eval-every 2000 \
    --log-every 200 \
    --gpu-resident \
    --resume \
    >> exp_d/d8/outputs/logs/pretrain_d8_aligned.log 2>&1
