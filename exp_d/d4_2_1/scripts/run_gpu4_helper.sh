#!/usr/bin/env bash
# GPU 4 parallel helper: waits for Round-2 pretrains to finish and immediately offloads
# Goal Chain policy training + MuJoCo CL evaluation in parallel with GPU 3 / GPU 6.
set -euo pipefail

GPU_UUID="GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
EGL_ID="4"

cd /data2/huangxiangyun/project/icl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
export PYTHONPATH="/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp"

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"
LOGDIR="/data2/huangxiangyun/project/icl/exp_d/d4_2_1/outputs/logs"
mkdir -p "$LOGDIR"

run_chain_for() {
  local VARIANT="$1"
  echo "=== [GPU 4 Helper] Waiting for ${VARIANT}_pretrain.done ==="
  while [ ! -f "${LOGDIR}/${VARIANT}_pretrain.done" ]; do
    sleep 15
  done
  echo "=== [GPU 4 Helper] Launching ${VARIANT} Goal Chain Policy (32,178 steps) ==="
  $PY -u exp_d/d4_2_1/train_policy.py --variant "${VARIANT}" --benchmark chain --seed 42 --skip-parity \
    2>&1 | tee "${LOGDIR}/${VARIANT}_policy_chain_gpu4.log"
  touch "${LOGDIR}/${VARIANT}_policy_chain.done"

  echo "=== [GPU 4 Helper] Launching ${VARIANT} Goal Chain CL Eval (N=1,000 + CF + NoDemo) ==="
  $PY -u exp_d/d4_2_1/eval_cl.py \
    --role eval --variant "${VARIANT}" --benchmark chain --seed 42 \
    --egl-id "${EGL_ID}" --workers 16 --shard-size 25 --max-batch 24 \
    2>&1 | tee "${LOGDIR}/${VARIANT}_eval_chain_gpu4.log"
  touch "${LOGDIR}/${VARIANT}_eval_chain.done"
}

# Stage 1: offload d421_tan_m045 Goal Chain as soon as GPU 3 finishes pretrain (~23:29)
run_chain_for "d421_tan_m045"

# Stage 2: offload d421_tan_m030 Goal Chain (skipped cleanly if already claimed by GPU 6)
run_chain_for "d421_tan_m030"

echo "=== [GPU 4 Helper] ALL SCHEDULED CHAIN PARALLEL WORK DONE! ==="
