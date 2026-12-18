#!/bin/bash
# V-JEPA 2.1 frozen representation probe — full pipeline.
#
# GPU note (see icl/AGENTS.md): nvidia-smi physical 1 = the free RTX A6000 =
# CUDA_VISIBLE_DEVICES 6. If that card is busy pick any other by physical
# index mapping; only feature extraction touches the GPU, evals are CPU.
#
# Usage: bash vjepa_probe/run_all.sh [CUDA_VISIBLE_DEVICES]
set -e
cd "$(dirname "$0")/.."
PY=bpp/env/bpp/bin/python
GPU="${1:-6}"

echo "=== [0/5] model check ==="
ls -lh vjepa_probe/checkpoints/vjepa2_1_vitb_dist_vitG_384.pt

echo "=== [1/5] extract frozen features (CUDA_VISIBLE_DEVICES=$GPU) ==="
CUDA_VISIBLE_DEVICES=$GPU $PY vjepa_probe/extract_features.py \
    --episodes-per-task 24 --out vjepa_probe/outputs/features

echo "=== [2/5] temporal alignment ==="
$PY vjepa_probe/eval_temporal.py

echo "=== [3/5] behavior discrimination ==="
$PY vjepa_probe/eval_behavior.py

echo "=== [4/5] layout robustness ==="
$PY vjepa_probe/eval_layout.py

echo "=== [5/5] report ==="
$PY vjepa_probe/report.py
