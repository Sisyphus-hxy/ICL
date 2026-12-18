#!/usr/bin/env bash
set -euo pipefail

# Phase 1 GPU 0 (RTX A6000, EGL=0): D5.2-A Goal Chain Execution Horizon Sweep (H=8, H=4)
# Migrated from GPU 1; resumes automatically from existing per-layout result.json files.

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
EGL_ID=0
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_p1_g0"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

run_a_chain() {
  local MODEL="$1"
  local H="$2"
  echo "=== [D5.2 Phase1 GPU0] Part-A Chain ${MODEL} H=${H} ==="
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a \
    --model "$MODEL" --benchmark chain --exec-horizon "$H" \
    --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
}

# Finish in-progress d2_e38b H=4 (default already done, shifted resumes seamlessly)
run_a_chain d2_e38b 4

# Core Phase 1 models on Goal Chain (H=8, H=4)
for MODEL in d3_cell_reuse d44_arm_a d51_c; do
  run_a_chain "$MODEL" 8
  run_a_chain "$MODEL" 4
done

# Base (Q4x4) Uniform Chain (wait if still training on GPU 3)
BASE_CHAIN_DONE="$REPO/exp_d/d5_2/outputs/policies/uniform/base_q4/chain/seed42/train_summary.json"
while [ ! -f "$BASE_CHAIN_DONE" ]; do
  sleep 30
done
run_a_chain base_q4 8
run_a_chain base_q4 4

touch "$LOGDIR/phase1_gpu0_chain.done"
echo "=== [D5.2 Phase1 GPU0] ALL Phase 1 Chain Part-A Evals DONE ==="
