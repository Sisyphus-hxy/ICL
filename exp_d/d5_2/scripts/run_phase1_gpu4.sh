#!/usr/bin/env bash
set -euo pipefail

# Phase 1 GPU 4 (RTX 6000D):
#   Stage 1 (Combination Complete Core-5 Trend):
#     - Event-Balanced H=12: d3_cell_reuse, d44_arm_a, d51_c (lam_base already done; base_q4 on GPU 3)
#     - Part A Horizon H=8/H=4 (replacing retired GPU 0): lam_base H=4, d3_cell_reuse, d44_arm_a, d51_c, base_q4
#   Stage 2 (Goal Chain Event-Balanced Core-5):
#     - Event-Balanced H=12: lam_base, d3_cell_reuse, d44_arm_a, d51_c (base_q4 on GPU 3)

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
EGL_ID=4
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_p1_g4"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

run_eb() {
  local MODEL="$1"
  local BM="$2"
  echo "=== [D5.2 Phase1 GPU4] EB ${MODEL} / ${BM} ==="
  "$PY" -u exp_d/d5_2/train_policy.py --model "$MODEL" --benchmark "$BM" --sampling event_balanced --seed 42 --micro-batch-size 256
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b --model "$MODEL" --benchmark "$BM" --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
}

run_a_combo() {
  local MODEL="$1"
  local H="$2"
  echo "=== [D5.2 Phase1 GPU4] Part-A Combo ${MODEL} H=${H} ==="
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a --model "$MODEL" --benchmark combination --exec-horizon "$H" --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
}

# Stage 1A: Core Combination Event-Balanced
run_eb d3_cell_reuse combination
run_eb d44_arm_a combination
run_eb d51_c combination

# Stage 1B: Core Combination Part-A Horizon Sweep (H=8, H=4)
run_a_combo lam_base 4
for MODEL in d3_cell_reuse d44_arm_a d51_c; do
  run_a_combo "$MODEL" 8
  run_a_combo "$MODEL" 4
done

BASE_COMBO_DONE="$REPO/exp_d/d5_2/outputs/policies/uniform/base_q4/combination/seed42/train_summary.json"
if [ -f "$BASE_COMBO_DONE" ]; then
  run_a_combo base_q4 8
  run_a_combo base_q4 4
fi

# Stage 2: Core Goal Chain Event-Balanced
run_eb lam_base chain
run_eb d3_cell_reuse chain
run_eb d44_arm_a chain
run_eb d51_c chain

# Catch base_q4 Combo Part-A if it was not ready earlier
if [ -f "$BASE_COMBO_DONE" ]; then
  run_a_combo base_q4 8
  run_a_combo base_q4 4
fi

touch "$LOGDIR/phase1_gpu4.done"
echo "=== [D5.2 Phase1 GPU4] ALL Phase 1 Jobs DONE ==="
