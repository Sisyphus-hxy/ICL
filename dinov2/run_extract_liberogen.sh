#!/usr/bin/env bash
set -euo pipefail

ROOT="/data2/huangxiangyun/project/icl"
PYTHON="${ROOT}/bpp/env/bpp-sm120/bin/python"
CACHE_DIR="${1:-${ROOT}/caches/dinov2_reg_b14_s4_liberogen}"
LOG_DIR="${CACHE_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Physical GPU 3 (RTX 6000D, verified against GEMINI.md)
GPU3_UUID="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"
WORKERS="${WORKERS:-6}"

echo "[1/4] Pre-flight check & unified manifest generation..."
"${PYTHON}" -u "${ROOT}/dinov2/extract_liberogen.py" --cache-dir "${CACHE_DIR}" --pre-flight-only

run_benchmark_shards() {
  local bm="$1"
  local num_shards="$2"
  local pids=()
  echo "[Extract] Launching ${num_shards} workers for benchmark=${bm} on GPU 3 (${GPU3_UUID})..."
  for sid in $(seq 0 $((num_shards - 1))); do
    CUDA_VISIBLE_DEVICES="${GPU3_UUID}" "${PYTHON}" -u "${ROOT}/dinov2/extract_liberogen.py" \
      --cache-dir "${CACHE_DIR}" \
      --benchmark "${bm}" \
      --num-shards "${num_shards}" \
      --shard-id "${sid}" \
      --batch-size 512 \
      > "${LOG_DIR}/${bm}_shard_${sid}.log" 2>&1 &
    pids+=($!)
  done

  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if (( failed != 0 )); then
    echo "ERROR: One or more ${bm} shards failed! Check ${LOG_DIR}/${bm}_shard_*.log" >&2
    exit 1
  fi
  echo "[Extract] All ${num_shards} shards for ${bm} completed."
}

echo "[2/4] Extracting LIBERO-Gen Combination (${WORKERS} shards on GPU 3)..."
run_benchmark_shards "combination" "${WORKERS}"

echo "[3/4] Extracting LIBERO-Gen Chain (${WORKERS} shards on GPU 3)..."
run_benchmark_shards "chain" "${WORKERS}"

echo "[4/4] Finalizing meta.json and verifying 20 random episodes..."
"${PYTHON}" -u "${ROOT}/dinov2/extract_liberogen.py" \
  --cache-dir "${CACHE_DIR}" \
  --finalize \
  --num-shards-combo "${WORKERS}" \
  --num-shards-chain "${WORKERS}" \
  --verify
