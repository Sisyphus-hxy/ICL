#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d8/outputs/logs /tmp/mpl_d8
export CUDA_VISIBLE_DEVICES=GPU-129d1a29-e94e-1067-e547-41ef6ea6df69
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d8
export OMP_NUM_THREADS=4

exec /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python -u -m exp_d.d8.pretrain \
    --variant d8_lam \
    --seed 42 \
    --total-steps 16000 \
    --stop-step 16000 \
    --eval-every 2000 \
    --log-every 200 \
    --gpu-resident \
    > exp_d/d8/outputs/logs/pretrain_d8_lam.log 2>&1
