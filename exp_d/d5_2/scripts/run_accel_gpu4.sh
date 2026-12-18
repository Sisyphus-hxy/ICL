#!/usr/bin/env bash
set -euo pipefail

# Accelerated Worker — GPU 4 (RTX 6000D 84G, EGL=4)
# 1. Immediately run lam_5hz Combination H=12 [shifted, counterfactual, no_demo] in parallel with GPU 1 ([default])
# 2. Once Native5Hz-CellReuse pretraining+export finishes (GPU 5), run Native5Hz-CellReuse Goal Chain in parallel with GPU 5 Combination

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
EGL_ID=4
LOGDIR="$REPO/exp_d/d5_2/outputs/native_5hz/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_accel_g4"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [Accel GPU4] 1/2: lam_5hz Combination H=12 [shifted, counterfactual, no_demo] ==="
"$PY" -u exp_d/d5_2/run_dense_5hz.py \
  --role eval --arm lam_5hz --benchmark combination \
  --seed 42 --exec-horizon 12 --protocols shifted counterfactual no_demo \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25
touch "$LOGDIR/lam_5hz_g4_rest.done"

CR_DONE="$LOGDIR/native5hz_cell_reuse_pretrain.done"
echo "=== [Accel GPU4] Waiting for Native5Hz-CellReuse pretrain+export ($CR_DONE) ==="
while [ ! -f "$CR_DONE" ]; do
  sleep 15
done

echo "=== [Accel GPU4] 2/2: Downstream native5hz_cell_reuse / chain (train + eval H=12) ==="
"$PY" -u exp_d/d5_2/native5hz/run_downstream.py \
  --role train_and_eval --arm native5hz_cell_reuse --benchmark chain \
  --seed 42 --micro-batch-size 128 --exec-horizon 12 \
  --egl-id "$EGL_ID" --workers 16 --shard-size 25
touch "$LOGDIR/native5hz_cell_reuse_chain.done"

echo "=== [Accel GPU4] ALL DONE ==="
