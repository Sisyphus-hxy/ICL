#!/usr/bin/env bash
set -euo pipefail

# Phase 1 GPU 6 (RTX PRO 6000 Blackwell 96GB, EGL=6):
#   1. Part A Combination Horizon Sweep (reverse order vs GPU 4 to avoid any overlap):
#      base_q4 H=8/4 -> d51_c H=8/4 -> d44_arm_a H=8/4 -> d3_cell_reuse H=8/4
#   2. base_q4 Event-Balanced Combination (finishes before GPU 3 exits base_q4 Uniform Chain!)
#   3. Goal Chain Event-Balanced (reverse order vs GPU 4):
#      d51_c Chain EB -> d44_arm_a Chain EB -> d3_cell_reuse Chain EB

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
EGL_ID=6
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_p1_g6"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

run_a_combo() {
  local MODEL="$1"
  local H="$2"
  echo "=== [D5.2 Phase1 GPU6] Part-A Combo ${MODEL} H=${H} ==="
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a \
    --model "$MODEL" --benchmark combination --exec-horizon "$H" \
    --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
}

run_eb() {
  local MODEL="$1"
  local BM="$2"
  echo "=== [D5.2 Phase1 GPU6] EB ${MODEL} / ${BM} ==="
  "$PY" -u exp_d/d5_2/train_policy.py --model "$MODEL" --benchmark "$BM" --sampling event_balanced --seed 42 --micro-batch-size 256
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b \
    --model "$MODEL" --benchmark "$BM" --exec-horizon 12 \
    --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
}

# 1. Part-A Combination for base_q4 & d51_c first (zero overlap with GPU 4)
run_a_combo base_q4 8
run_a_combo base_q4 4
run_a_combo d51_c 8
run_a_combo d51_c 4

# 2. Complete base_q4 Event-Balanced Combination so Combination Core-5 B-matrix finishes early
run_eb base_q4 combination

# 3. Remaining Part-A Combination (skips any already finished by GPU 4)
run_a_combo d44_arm_a 8
run_a_combo d44_arm_a 4
run_a_combo d3_cell_reuse 8
run_a_combo d3_cell_reuse 4

# 4. Goal Chain Event-Balanced (reverse order vs GPU 4: d51_c first on 96GB Blackwell!)
run_eb d51_c chain
run_eb d44_arm_a chain
run_eb d3_cell_reuse chain

touch "$LOGDIR/phase1_gpu6.done"
echo "=== [D5.2 Phase1 GPU6] ALL Phase 1 Jobs DONE ==="
