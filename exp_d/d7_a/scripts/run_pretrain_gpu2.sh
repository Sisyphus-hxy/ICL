#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU2="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
LOGDIR="$REPO/exp_d/d7_a/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d7a"
export CUDA_VISIBLE_DEVICES="$GPU2"

echo "=== [D7.A GPU2] Step 1/2: Pretrain d7a_w1 (W=1, 8 s4-f, 1.6s) 4K->16K + Chunk Export ===" | tee "$LOGDIR/pretrain_d7a_w1.log"
"$PY" -u exp_d/d7_a/pretrain.py \
  --variant d7a_w1 \
  --seed 42 \
  --gpu-resident \
  --total-steps 16000 \
  --stop-step 16000 \
  --eval-every 2000 \
  --log-every 200 2>&1 | tee -a "$LOGDIR/pretrain_d7a_w1.log"
echo "=== [D7.A GPU2] d7a_w1 PRETRAIN + EXPORT DONE ===" | tee -a "$LOGDIR/pretrain_d7a_w1.log"
touch "$LOGDIR/pretrain_d7a_w1.done"

echo "=== [D7.A GPU2] Step 2/2: Pretrain d7a_w2 (W=2, 12 s4-f, 2.4s) 4K->16K + Chunk Export ===" | tee "$LOGDIR/pretrain_d7a_w2.log"
"$PY" -u exp_d/d7_a/pretrain.py \
  --variant d7a_w2 \
  --seed 42 \
  --gpu-resident \
  --total-steps 16000 \
  --stop-step 16000 \
  --eval-every 2000 \
  --log-every 200 2>&1 | tee -a "$LOGDIR/pretrain_d7a_w2.log"
echo "=== [D7.A GPU2] d7a_w2 PRETRAIN + EXPORT DONE ===" | tee -a "$LOGDIR/pretrain_d7a_w2.log"
touch "$LOGDIR/pretrain_d7a_w2.done"
