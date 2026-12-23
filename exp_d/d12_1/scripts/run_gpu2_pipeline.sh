#!/usr/bin/env bash
set -euo pipefail

cd /data2/huangxiangyun/project/icl
export CUDA_VISIBLE_DEVICES=GPU-925a799e-d7db-61b5-8d1e-2e97919fba76
export PYTHONPATH=/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp
PY=bpp/env/bpp-sm120/bin/python
EGL=2
ARM=arm_b_lam_gated

echo "[GPU2] START ${ARM} $(date -Iseconds)"

echo "[GPU2] 1/4 Train combination..."
$PY -u exp_d/d12_1/train_policy.py --arm $ARM --benchmark combination --seed 42

echo "[GPU2] 2/4 Train chain..."
$PY -u exp_d/d12_1/train_policy.py --arm $ARM --benchmark chain --seed 42

echo "[GPU2] 3/4 Eval combination (N=1000 + CF + NoDemo)..."
$PY -u exp_d/d12_1/eval_cl.py --role eval --arm $ARM --benchmark combination --seed 42 --egl-id $EGL --workers 16 --shard-size 25

echo "[GPU2] 4/4 Eval chain (N=1000 + CF + NoDemo)..."
$PY -u exp_d/d12_1/eval_cl.py --role eval --arm $ARM --benchmark chain --seed 42 --egl-id $EGL --workers 16 --shard-size 25

echo "[GPU2] DONE ${ARM} $(date -Iseconds)"
