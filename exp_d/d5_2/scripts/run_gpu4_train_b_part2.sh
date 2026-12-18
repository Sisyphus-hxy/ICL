#!/usr/bin/env bash
set -euo pipefail

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
EGL_ID=4
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_g4"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

echo "=== [D5.2 GPU4] Part B Q4x4 Event-Balanced Training & H=12 Evals ==="

run_eb() {
  local MODEL="$1"
  local BM="$2"
  echo "=== [D5.2 GPU4] ${MODEL} / ${BM} (Event-Balanced) ==="
  "$PY" -u exp_d/d5_2/train_policy.py --model "$MODEL" --benchmark "$BM" --sampling event_balanced --seed 42 --micro-batch-size 256
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part b --model "$MODEL" --benchmark "$BM" --exec-horizon 12 --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
}

run_eb lam_base combination
run_eb d2_e38b combination
run_eb d2_e38b chain
run_eb d3_cell_reuse combination
run_eb d3_cell_reuse chain
run_eb d43_unified combination
run_eb d43_unified chain
run_eb d44_arm_a combination
run_eb d44_arm_a chain

touch "$LOGDIR/gpu4_train_b_part2.done"
echo "=== [D5.2 GPU4] ALL Part 2 Training & Evals DONE ==="
