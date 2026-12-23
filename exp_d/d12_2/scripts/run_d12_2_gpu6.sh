#!/usr/bin/env bash
set -euo pipefail

cd /data2/huangxiangyun/project/icl
export CUDA_VISIBLE_DEVICES=GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff
export PYTHONPATH=/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp
PY=bpp/env/bpp-sm120/bin/python
EGL=6

echo "[D12.2 GPU6] START $(date -Iseconds)"

echo "[D12.2 GPU6] Phase 1: Pretrain D12.2-NoReuse (4K -> 16K, B=256, gpu-resident)..."
$PY -u exp_d/d12_2/pretrain_noreuse.py --seed 42 --gpu-resident --log-every 200 --eval-every 2000

echo "[D12.2 GPU6] Phase 2a: Export ungated & gated caches + verify exact D3 E0 masks..."
$PY -u exp_d/d12_2/export_and_verify.py

echo "[D12.2 GPU6] Phase 2b: Representation / D6.1 / D6.3 / cell_region diagnostics..."
$PY -u exp_d/d12_2/run_diagnostics.py --stages repr_stats d61 d63 cell_region

echo "[D12.2 GPU6] Phase 3a: Train Combination policy (noreuse_gated, seed=42)..."
$PY -u exp_d/d12_2/train_policy.py --benchmark combination --seed 42

echo "[D12.2 GPU6] Phase 3b: Train Goal Chain policy (noreuse_gated, seed=42)..."
$PY -u exp_d/d12_2/train_policy.py --benchmark chain --seed 42

echo "[D12.2 GPU6] Phase 3c: Eval Combination (N=1000 + CF + NoDemo)..."
$PY -u exp_d/d12_2/eval_cl.py --role eval --benchmark combination --seed 42 --egl-id $EGL --workers 16 --shard-size 25

echo "[D12.2 GPU6] Phase 3d: Eval Goal Chain (N=1000 + CF + NoDemo)..."
$PY -u exp_d/d12_2/eval_cl.py --role eval --benchmark chain --seed 42 --egl-id $EGL --workers 16 --shard-size 25

echo "[D12.2 GPU6] Phase 3e: Policy-level diagnostics (0E-KV & 0F)..."
$PY -u exp_d/d12_2/run_diagnostics.py --stages phase0e phase0f

echo "[D12.2 GPU6] Phase 4: Attribution stats & CSV/JSON export..."
$PY -u exp_d/d12_2/analyze_d12_2.py

echo "[D12.2 GPU6] ALL DONE $(date -Iseconds)"
