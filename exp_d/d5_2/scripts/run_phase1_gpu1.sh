#!/usr/bin/env bash
set -euo pipefail

# Phase 1 GPU 1 (RTX A6000): D5.2-A Execution Horizon (H=8, H=4) for Core 5 Models
# Covers BOTH Combination and Goal Chain cleanly (resumes/skips any completed protocols).

REPO="/data2/huangxiangyun/project/icl"
PY="$REPO/bpp/env/bpp-sm120/bin/python"
GPU_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
EGL_ID=1
LOGDIR="$REPO/exp_d/d5_2/outputs/logs"
mkdir -p "$LOGDIR"

cd "$REPO"
export PYTHONPATH="$REPO:$REPO/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="/tmp/mpl_d52_p1_g1"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"

run_a() {
  local MODEL="$1"
  local BM="$2"
  local H="$3"
  "$PY" -u exp_d/d5_2/eval_cl.py --role eval --exp-part a \
    --model "$MODEL" --benchmark "$BM" --exec-horizon "$H" \
    --seed 42 --egl-id "$EGL_ID" --workers 16 --shard-size 25
}

echo "=== [D5.2 Phase1 GPU1] Part A Horizon Sweep (Core 5: lam_base, d3_cell_reuse, d44_arm_a, d51_c, base_q4) ==="
# Finish lam_base first (Combo H=8 & Chain H=8 already done)
run_a lam_base chain 4
run_a lam_base combination 4

# Core pretrained encoders: Combo + Chain (H=8 then H=4)
for MODEL in d3_cell_reuse d44_arm_a d51_c; do
  run_a "$MODEL" combination 8
  run_a "$MODEL" combination 4
  run_a "$MODEL" chain 8
  run_a "$MODEL" chain 4
done

# Base (Q4x4) Combo (wait if still training)
BASE_COMBO_DONE="$REPO/exp_d/d5_2/outputs/policies/uniform/base_q4/combination/seed42/train_summary.json"
while [ ! -f "$BASE_COMBO_DONE" ]; do sleep 30; done
run_a base_q4 combination 8
run_a base_q4 combination 4

# Base (Q4x4) Chain (wait if still training)
BASE_CHAIN_DONE="$REPO/exp_d/d5_2/outputs/policies/uniform/base_q4/chain/seed42/train_summary.json"
while [ ! -f "$BASE_CHAIN_DONE" ]; do sleep 30; done
run_a base_q4 chain 8
run_a base_q4 chain 4

touch "$LOGDIR/phase1_gpu1.done"
echo "=== [D5.2 Phase1 GPU1] ALL Phase 1 Part A Evals DONE ==="
