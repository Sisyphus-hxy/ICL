#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU6="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
LOGDIR="$REPO/exp_d/d7_b/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d7b"
export CUDA_VISIBLE_DEVICES="$GPU6"

echo "=== [D7.B GPU6] Phase 1: 3-Way Parallel Shared-RAM Pretrain (d7b_24, d7b_32, d7b_48) 4K->16K + Export ===" | tee "$LOGDIR/parallel_priority.log"
"$PY" -u exp_d/d7_b/run_parallel_pretrain.py \
  --variants d7b_24 d7b_32 d7b_48 \
  --seed 42 \
  --total-steps 16000 \
  --stop-step 16000 \
  --eval-every 2000 \
  --log-every 200 2>&1 | tee -a "$LOGDIR/parallel_priority.log"
touch "$LOGDIR/phase1_priority_pretrain.done"
echo "=== [D7.B GPU6] Phase 1 DONE ===" | tee -a "$LOGDIR/parallel_priority.log"
