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
export MPLCONFIGDIR="/tmp/mpl_d7b_gpu6"
export CUDA_VISIBLE_DEVICES="$GPU6"

echo "=== [D7.B GPU6 Post] Waiting for d7b_24 & d7b_32 pretrains to finish on GPU 6... ===" | tee "$LOGDIR/post_gpu6.log"
while [ ! -f "$LOGDIR/pretrain_d7b_24.done" ] || [ ! -f "$LOGDIR/pretrain_d7b_32.done" ]; do
  sleep 15
done
# Give parent process 10s to release shared memory cleanly
sleep 10
echo "=== [D7.B GPU6 Post] d7b_24 & d7b_32 pretrains DONE! Starting diagnostics... ===" | tee -a "$LOGDIR/post_gpu6.log"

if [ ! -f "$LOGDIR/diag_24_32.done" ]; then
  "$PY" -u exp_d/d7_b/eval_diagnostics.py \
    --arms d7b_24 d7b_32 \
    --stages offline intra_group native_reuse d63_container d61 \
    --seed 42 2>&1 | tee "$LOGDIR/diag_24_32.log"
  touch "$LOGDIR/diag_24_32.done"
fi

for ARM in d7b_24 d7b_32; do
  if [ ! -f "$LOGDIR/combo_${ARM}.done" ]; then
    echo "=== [D7.B GPU6] ${ARM}: Combination Policy + MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee "$LOGDIR/combo_${ARM}.log"
    if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/combination/seed42/best.pt" ]; then
      "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
    fi
    "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark combination --seed 42 --egl-id 6 --workers 10 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
    touch "$LOGDIR/combo_${ARM}.done"
  fi

  if [ ! -f "$LOGDIR/chain_${ARM}.done" ]; then
    echo "=== [D7.B GPU6] ${ARM}: Goal Chain Policy + MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee "$LOGDIR/chain_${ARM}.log"
    if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/chain/seed42/best.pt" ]; then
      "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
    fi
    "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark chain --seed 42 --egl-id 6 --workers 10 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
    touch "$LOGDIR/chain_${ARM}.done"
  fi
done

echo "=== [D7.B GPU6 Post] Waiting for d7b_48 & d7b_32_compact pretrains before diagnostics... ===" | tee -a "$LOGDIR/post_gpu6.log"
while [ ! -f "$LOGDIR/pretrain_d7b_48.done" ] || [ ! -f "$LOGDIR/pretrain_d7b_32_compact.done" ]; do
  sleep 15
done

if [ ! -f "$LOGDIR/diag_48_compact.done" ]; then
  "$PY" -u exp_d/d7_b/eval_diagnostics.py \
    --arms d7b_48 d7b_32_compact \
    --stages offline intra_group native_reuse d63_container d61 \
    --seed 42 2>&1 | tee "$LOGDIR/diag_48_compact.log"
  touch "$LOGDIR/diag_48_compact.done"
fi

echo "=== [D7.B GPU6 Post] Waiting for d7b_48 & d7b_32_compact closed-loop evals before final summary... ===" | tee -a "$LOGDIR/post_gpu6.log"
while [ ! -f "$LOGDIR/chain_d7b_48.done" ] || [ ! -f "$LOGDIR/chain_d7b_32_compact.done" ]; do
  sleep 15
done

"$PY" -u exp_d/d7_b/analyze_and_report.py --seed 42 2>&1 | tee "$LOGDIR/analyze_all.log"
touch "$LOGDIR/all_done"
echo "=== [D7.B ALL 4 ARMS ON GPU 4/5/6 COMPLETE] ===" | tee -a "$LOGDIR/post_gpu6.log"
