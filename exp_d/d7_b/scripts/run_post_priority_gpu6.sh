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

if [ ! -f "$LOGDIR/diag_priority.done" ]; then
  echo "=== [D7.B GPU6] Phase 2: Full Diagnostics (Offline + IntraGroup + NativeReuse + D6.3/Container + D6.1) for d7b_24 d7b_32 d7b_48 ===" | tee "$LOGDIR/diag_priority.log"
  "$PY" -u exp_d/d7_b/eval_diagnostics.py \
    --arms d7b_24 d7b_32 d7b_48 \
    --stages offline intra_group native_reuse d63_container d61 \
    --seed 42 2>&1 | tee -a "$LOGDIR/diag_priority.log"
  touch "$LOGDIR/diag_priority.done"
fi

for ARM in d7b_24 d7b_32 d7b_48; do
  if [ ! -f "$LOGDIR/combo_${ARM}.done" ]; then
    echo "=== [D7.B GPU6] ${ARM}: Combination 5% S5 37.54M Policy (20K steps) ===" | tee "$LOGDIR/combo_${ARM}.log"
    if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/combination/seed42/best.pt" ]; then
      "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
    fi
    echo "=== [D7.B GPU6] ${ARM}: Combination MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee -a "$LOGDIR/combo_${ARM}.log"
    "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark combination --seed 42 --egl-id 6 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
    touch "$LOGDIR/combo_${ARM}.done"
  fi

  if [ ! -f "$LOGDIR/chain_${ARM}.done" ]; then
    echo "=== [D7.B GPU6] ${ARM}: Goal Chain 5% S5 37.54M Policy (32,178 steps) ===" | tee "$LOGDIR/chain_${ARM}.log"
    if [ ! -f "$REPO/exp_d/d7_b/outputs/policies/${ARM}/chain/seed42/best.pt" ]; then
      "$PY" -u exp_d/d7_b/train_policy.py --variant "$ARM" --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
    fi
    echo "=== [D7.B GPU6] ${ARM}: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=6) ===" | tee -a "$LOGDIR/chain_${ARM}.log"
    "$PY" -u exp_d/d7_b/eval_cl.py --role run --variant "$ARM" --benchmark chain --seed 42 --egl-id 6 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
    touch "$LOGDIR/chain_${ARM}.done"
  fi
done

"$PY" -u exp_d/d7_b/analyze_and_report.py --seed 42 2>&1 | tee "$LOGDIR/analyze_priority.log"
touch "$LOGDIR/phase2_3_priority_done"
echo "=== [D7.B GPU6] Priority 3 Arms ALL DONE ==="
