#!/usr/bin/env bash
set -euo pipefail

cd /data2/huangxiangyun/project/icl
export CUDA_VISIBLE_DEVICES=GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp
PY=bpp/env/bpp-sm120/bin/python
EGL=5

echo "[D12.2 GPU5] START Chain $(date -Iseconds)"

echo "[D12.2 GPU5] Phase 3b: Train Goal Chain policy (noreuse_gated, seed=42)..."
$PY -u exp_d/d12_2/train_policy.py --benchmark chain --seed 42

echo "[D12.2 GPU5] Phase 3d: Eval Goal Chain (N=1000 + CF + NoDemo, EGL=$EGL)..."
$PY -u exp_d/d12_2/eval_cl.py --role eval --benchmark chain --seed 42 --egl-id $EGL --workers 12 --shard-size 25

echo "[D12.2 GPU5] ALL DONE Chain $(date -Iseconds)"
