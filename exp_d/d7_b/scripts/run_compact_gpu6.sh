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

ARM="d7b_32_compact"

if [ ! -f "$LOGDIR/pretrain_${ARM}.done" ]; then
  echo "=== [D7.B GPU6] Phase 4: Pretrain ${ARM} (32f, 1x32, 0.5x tok) 4K->16K (--gpu-resident) + Export ===" | tee "$LOGDIR/pretrain_${ARM}.log"
  "$PY" -u exp_d/d7_b/pretrain.py \
    --variant "$ARM" \
    --seed 42 \
    --gpu-resident \
    --total-steps 16000 \
    --stop-step 16000 \
    --eval-every 2000 \
    --log-every 200 2>&1 | tee -a "$LOGDIR/pretrain_${ARM}.log"
fi

if [ ! -f "$LOGDIR/diag_${ARM}.done" ]; then
  echo "=== [D7.B GPU6] ${ARM}: Full Diagnostics ===" | tee "$LOGDIR/diag_${ARM}.log"
  "$PY" -u exp_d/d7_b/eval_diagnostics.py \
    --arms "$ARM" \
    --stages offline intra_group native_reuse d63_container d61 \
    --seed 42 2>&1 | tee -a "$LOGDIR/diag_${ARM}.log"
  touch "$LOGDIR/diag_${ARM}.done"
fi

if [ ! -f "$LOGDIR/combo_${ARM}.done" ]; then
  echo "=== [D7.B GPU6] ${ARM}: Combination Policy + MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee "$LOGDIR/combo_${ARM}.log"
  if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/combination/seed42/best.pt" ]; then
    "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
  fi
  "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark combination --seed 42 --egl-id 6 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
  touch "$LOGDIR/combo_${ARM}.done"
fi

if [ ! -f "$LOGDIR/chain_${ARM}.done" ]; then
  echo "=== [D7.B GPU6] ${ARM}: Goal Chain Policy + MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee "$LOGDIR/chain_${ARM}.log"
  if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/chain/seed42/best.pt" ]; then
    "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
  fi
  "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark chain --seed 42 --egl-id 6 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
  touch "$LOGDIR/chain_${ARM}.done"
fi

"$PY" -u exp_d/d7_b/analyze_and_report.py --seed 42 2>&1 | tee "$LOGDIR/analyze_all.log"
touch "$LOGDIR/all_done"
echo "=== [D7.B GPU6] ALL 4 ARMS (24, 32, 48, 32-Compact) COMPLETE ==="
