#!/usr/bin/env bash
set -euo pipefail

cd /data2/huangxiangyun/project/icl
export CUDA_VISIBLE_DEVICES=GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff
export PYTHONPATH=/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp
PY=bpp/env/bpp-sm120/bin/python
EGL=6
ARM=arm_c_d3_ungated

echo "[GPU6] START ${ARM} $(date -Iseconds)"

echo "[GPU6] 1/4 Train combination..."
$PY -u exp_d/d12_1/train_policy.py --arm $ARM --benchmark combination --seed 42

echo "[GPU6] 2/4 Train chain..."
$PY -u exp_d/d12_1/train_policy.py --arm $ARM --benchmark chain --seed 42

echo "[GPU6] 3/4 Eval combination (N=1000 + CF + NoDemo)..."
$PY -u exp_d/d12_1/eval_cl.py --role eval --arm $ARM --benchmark combination --seed 42 --egl-id $EGL --workers 16 --shard-size 25

echo "[GPU6] 4/4 Eval chain (N=1000 + CF + NoDemo)..."
$PY -u exp_d/d12_1/eval_cl.py --role eval --arm $ARM --benchmark chain --seed 42 --egl-id $EGL --workers 16 --shard-size 25

echo "[GPU6] DONE ${ARM} $(date -Iseconds)"
