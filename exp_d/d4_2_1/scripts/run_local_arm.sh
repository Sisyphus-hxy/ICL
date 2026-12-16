#!/usr/bin/env bash
# Run a full D4.2.1 arm end-to-end on a local RTX 6000D GPU (pretrain -> offline diag -> policies -> MuJoCo CL eval).
set -euo pipefail

VARIANT="${1:?Usage: $0 <variant> <gpu_uuid> <egl_id> [storage_device]}"
GPU_UUID="${2:?Missing GPU UUID}"
EGL_ID="${3:?Missing EGL ID}"
STORAGE_DEV="${4:-cuda}"

cd /data2/huangxiangyun/project/icl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
export PYTHONPATH="/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp"

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"
LOGDIR="/data2/huangxiangyun/project/icl/exp_d/d4_2_1/outputs/logs"
mkdir -p "$LOGDIR"

echo "=== [D4.2.1 Local:${VARIANT} @ ${GPU_UUID} EGL=${EGL_ID}] Step 1/6: Pretrain (12K steps, storage=${STORAGE_DEV}) ==="
$PY -u exp_d/d4_2_1/pretrain.py \
  --variant "${VARIANT}" \
  --seed 42 \
  --storage-device "${STORAGE_DEV}" \
  2>&1 | tee "${LOGDIR}/${VARIANT}_pretrain.log"
touch "${LOGDIR}/${VARIANT}_pretrain.done"

echo "=== [D4.2.1 Local:${VARIANT}] Step 2/6: Offline Repr & Graph Diagnostics ==="
$PY -u exp_d/d4_2_1/eval_repr.py --arms "${VARIANT}" --seed 42 2>&1 | tee "${LOGDIR}/${VARIANT}_repr.log"
$PY -u exp_d/d4_2_1/eval_graph_diag.py --arms "${VARIANT}" --seed 42 2>&1 | tee "${LOGDIR}/${VARIANT}_diag.log"
touch "${LOGDIR}/${VARIANT}_offline.done"

echo "=== [D4.2.1 Local:${VARIANT}] Step 3/6: Train Combination 5% S5 Policy (20K steps) ==="
$PY -u exp_d/d4_2_1/train_policy.py --variant "${VARIANT}" --benchmark combination --seed 42 --skip-parity \
  2>&1 | tee "${LOGDIR}/${VARIANT}_policy_combo.log"
touch "${LOGDIR}/${VARIANT}_policy_combo.done"

echo "=== [D4.2.1 Local:${VARIANT}] Step 4/6: Train Goal Chain 5% S5 Policy (32,178 steps) ==="
$PY -u exp_d/d4_2_1/train_policy.py --variant "${VARIANT}" --benchmark chain --seed 42 --skip-parity \
  2>&1 | tee "${LOGDIR}/${VARIANT}_policy_chain.log"
touch "${LOGDIR}/${VARIANT}_policy_chain.done"

echo "=== [D4.2.1 Local:${VARIANT}] Step 5/6: MuJoCo Closed-Loop Eval — Combination (N=1,000 + CF + NoDemo) ==="
$PY -u exp_d/d4_2_1/eval_cl.py \
  --role eval --variant "${VARIANT}" --benchmark combination --seed 42 \
  --egl-id "${EGL_ID}" --workers 16 --shard-size 25 --max-batch 24 \
  2>&1 | tee "${LOGDIR}/${VARIANT}_eval_combo.log"
touch "${LOGDIR}/${VARIANT}_eval_combo.done"

echo "=== [D4.2.1 Local:${VARIANT}] Step 6/6: MuJoCo Closed-Loop Eval — Goal Chain (N=1,000 + CF + NoDemo) ==="
$PY -u exp_d/d4_2_1/eval_cl.py \
  --role eval --variant "${VARIANT}" --benchmark chain --seed 42 \
  --egl-id "${EGL_ID}" --workers 16 --shard-size 25 --max-batch 24 \
  2>&1 | tee "${LOGDIR}/${VARIANT}_eval_chain.log"
touch "${LOGDIR}/${VARIANT}_all.done"

echo "=== [D4.2.1 Local:${VARIANT}] ALL 6 STAGES COMPLETED SUCCESSFULLY! ==="
