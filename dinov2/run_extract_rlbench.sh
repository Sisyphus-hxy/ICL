#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/huangxiangyun/project/icl"
PYTHON="${ROOT}/bpp/env/bpp-sm120/bin/python"
CACHE_DIR="${1:-${ROOT}/caches/dinov2_reg_b14_s1_p4x4_rlbench}"
LOG_DIR="${CACHE_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Physical GPU 6 (RTX PRO 6000 Blackwell Server Edition, 97.9 GB)
GPU6_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
NUM_SHARDS="${WORKERS:-4}"

echo "[1/3] Pre-flight scan of RLBench PerAct archives..."
"${PYTHON}" -u "${ROOT}/dinov2/extract_rlbench.py" \
  --cache-dir "${CACHE_DIR}" \
  --stride 1 \
  --pre-flight-only

echo "[2/3] Launching ${NUM_SHARDS} shards on GPU 6 (${GPU6_UUID})..."
pids=()
for sid in $(seq 0 $((NUM_SHARDS - 1))); do
  CUDA_VISIBLE_DEVICES="${GPU6_UUID}" "${PYTHON}" -u "${ROOT}/dinov2/extract_rlbench.py" \
    --cache-dir "${CACHE_DIR}" \
    --num-shards "${NUM_SHARDS}" \
    --shard-id "${sid}" \
    --batch-size 512 \
    --decode-workers 4 \
    > "${LOG_DIR}/shard_${sid}.log" 2>&1 &
  pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if (( failed != 0 )); then
  echo "ERROR: One or more shards failed! Check ${LOG_DIR}/shard_*.log" >&2
  exit 1
fi

echo "[3/3] Finalizing meta.json and verifying..."
"${PYTHON}" -u "${ROOT}/dinov2/extract_rlbench.py" \
  --cache-dir "${CACHE_DIR}" \
  --num-shards "${NUM_SHARDS}" \
  --finalize
