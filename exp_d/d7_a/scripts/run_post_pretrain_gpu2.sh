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

echo "=== [D7.A Post-Pretrain GPU2] Step 1/5: Full Diagnostics (Offline + D6.3 + Container + D6.1 + Masked Hist) ===" | tee "$LOGDIR/diagnostics.log"
"$PY" -u exp_d/d7_a/eval_diagnostics.py --arms d7a_w1 d7a_w2 --stages offline d63 container d61 --seed 42 2>&1 | tee -a "$LOGDIR/diagnostics.log"
touch "$LOGDIR/diagnostics.done"

for ARM in d7a_w1 d7a_w2; do
  echo "=== [D7.A Post-Pretrain GPU2] ${ARM}: Combination 5% S5 37.54M Policy (20K steps) ===" | tee "$LOGDIR/combo_${ARM}.log"
  "$PY" -u exp_d/d7_a/train_policy.py --variant "$ARM" --benchmark combination --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"

  echo "=== [D7.A Post-Pretrain GPU2] ${ARM}: Combination MuJoCo N=1,000 + CF + NoDemo (EGL=2) ===" | tee -a "$LOGDIR/combo_${ARM}.log"
  "$PY" -u exp_d/d7_a/eval_cl.py --role run --variant "$ARM" --benchmark combination --seed 42 --egl-id 2 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/combo_${ARM}.log"
  touch "$LOGDIR/combo_${ARM}.done"

  echo "=== [D7.A Post-Pretrain GPU2] ${ARM}: Goal Chain 5% S5 37.54M Policy (32,178 steps) ===" | tee "$LOGDIR/chain_${ARM}.log"
  "$PY" -u exp_d/d7_a/train_policy.py --variant "$ARM" --benchmark chain --seed 42 --skip-parity 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"

  echo "=== [D7.A Post-Pretrain GPU2] ${ARM}: Goal Chain MuJoCo N=1,000 + CF + NoDemo (EGL=2) ===" | tee -a "$LOGDIR/chain_${ARM}.log"
  "$PY" -u exp_d/d7_a/eval_cl.py --role run --variant "$ARM" --benchmark chain --seed 42 --egl-id 2 --workers 14 --shard-size 25 2>&1 | tee -a "$LOGDIR/chain_${ARM}.log"
  touch "$LOGDIR/chain_${ARM}.done"
done

echo "=== [D7.A Post-Pretrain GPU2] Step 5/5: Unified Statistical Analysis ===" | tee "$LOGDIR/analyze.log"
"$PY" -u exp_d/d7_a/analyze_and_report.py --seed 42 2>&1 | tee -a "$LOGDIR/analyze.log"
touch "$LOGDIR/all_done"
echo "=== [D7.A ALL DONE] ===" | tee -a "$LOGDIR/analyze.log"
