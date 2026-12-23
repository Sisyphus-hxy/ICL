#!/usr/bin/env bash
set -euo pipefail

ROOT="/data4/buaahuangxiangyun/project/icl"
PYTHON="${PYTHON:-/home/buaahuangxiangyun/miniconda3/envs/route2step_py310/bin/python}"
DATASET_DIR="${DATASET_DIR:-${ROOT}/datasets/droid_1.0.1}"
STRIDE="${STRIDE:-3}"
CAMERAS="${CAMERAS:-exterior_1_left,exterior_2_left,wrist_left}"
NUM_SHARDS="${NUM_SHARDS:-16}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
BATCH_SIZE="${BATCH_SIZE:-512}"
DECODE_THREADS="${DECODE_THREADS:-2}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Comma-separated GPU UUIDs (default: physical GPU 4 RTX PRO 6000 Blackwell on this host).
# Example multi-GPU: GPU_UUIDS="GPU-45104686-2ba3-85c5-cada-4db36f08c1bb,GPU-a1ced624-4f4d-5dd1-628f-a7d70635acae"
GPU_UUIDS="${GPU_UUIDS:-GPU-45104686-2ba3-85c5-cada-4db36f08c1bb}"

CACHE_DIR="${1:-${ROOT}/caches/dinov2_reg_b14_s${STRIDE}_p4x4_droid}"
LOG_DIR="${CACHE_DIR}/logs"

unset LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "${LOG_DIR}" "${CACHE_DIR}/shards"
cd "${ROOT}"

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_UUIDS}"
NUM_GPUS="${#GPU_ARRAY[@]}"
TOTAL_SLOTS=$((NUM_GPUS * WORKERS_PER_GPU))

echo "=== DINOv2-reg 4x4 DROID v1.0.1 Extraction ==="
echo "Date            : $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Dataset Dir     : ${DATASET_DIR}"
echo "Cache Dir       : ${CACHE_DIR}"
echo "Stride / FPS    : stride=${STRIDE} (15Hz / ${STRIDE})"
echo "Cameras         : ${CAMERAS}"
echo "Shards          : ${NUM_SHARDS}"
echo "GPUs            : ${NUM_GPUS} (${GPU_UUIDS})"
echo "Workers / GPU   : ${WORKERS_PER_GPU} (total concurrent slots=${TOTAL_SLOTS})"
echo "Batch / Threads : batch_size=${BATCH_SIZE}, decode_threads=${DECODE_THREADS}/cam"

echo "[0/4] CUDA bf16 compute pre-check on each assigned GPU..."
for gpu_id in "${GPU_ARRAY[@]}"; do
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON}" -u -c '
import torch
assert torch.cuda.is_available(), "CUDA not available"
props = torch.cuda.get_device_properties(0)
x = torch.randn(32, 32, device="cuda:0", dtype=torch.bfloat16)
y = (x @ x).float().sum().item()
print(f"CUDA OK: {props.name} (sm_{props.major}{props.minor}, {props.total_memory / 1e9:.1f} GB), check={y:.2f}")
'
done

echo "[1/4] Pre-flight scan & manifest generation..."
# shellcheck disable=SC2086
"${PYTHON}" -u "${ROOT}/dinov2/extract_droid.py" \
  --dataset-dir "${DATASET_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --stride "${STRIDE}" \
  --cameras "${CAMERAS}" \
  --pre-flight-only \
  ${EXTRA_ARGS}

# Remove stale tmp memmaps from any aborted prior runs
find "${CACHE_DIR}/shards" -maxdepth 1 -name ".*.tmp.npy" -delete 2>/dev/null || true

echo "[2/4] Extracting ${NUM_SHARDS} shards across ${TOTAL_SLOTS} worker slots..."
run_slot() {
  local slot_idx="$1"
  local gpu_idx=$((slot_idx % NUM_GPUS))
  local gpu_uuid="${GPU_ARRAY[$gpu_idx]}"
  for ((sid = slot_idx; sid < NUM_SHARDS; sid += TOTAL_SLOTS)); do
    local log_file="${LOG_DIR}/droid_shard_$(printf '%02d' "${sid}")_of_$(printf '%02d' "${NUM_SHARDS}").log"
    echo "[Slot ${slot_idx} -> GPU ${gpu_uuid}] Starting shard ${sid}/${NUM_SHARDS} (log: ${log_file})"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${gpu_uuid}" "${PYTHON}" -u "${ROOT}/dinov2/extract_droid.py" \
      --dataset-dir "${DATASET_DIR}" \
      --cache-dir "${CACHE_DIR}" \
      --stride "${STRIDE}" \
      --cameras "${CAMERAS}" \
      --num-shards "${NUM_SHARDS}" \
      --shard-id "${sid}" \
      --batch-size "${BATCH_SIZE}" \
      --decode-threads "${DECODE_THREADS}" \
      ${EXTRA_ARGS} \
      > "${log_file}" 2>&1
    echo "[Slot ${slot_idx}] Finished shard ${sid}/${NUM_SHARDS}: $(tail -n 1 "${log_file}" 2>/dev/null || true)"
  done
}

pids=()
for ((slot = 0; slot < TOTAL_SLOTS; slot++)); do
  run_slot "${slot}" &
  pids+=($!)
  sleep 1
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if (( failed != 0 )); then
  echo "ERROR: One or more DROID shards failed! Inspect ${LOG_DIR}/droid_shard_*.log" >&2
  exit 1
fi

echo "[3/4] Finalizing meta.json and verifying all shards (including re-decode parity)..."
CUDA_VISIBLE_DEVICES="${GPU_ARRAY[0]}" "${PYTHON}" -u "${ROOT}/dinov2/extract_droid.py" \
  --dataset-dir "${DATASET_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --stride "${STRIDE}" \
  --cameras "${CAMERAS}" \
  --num-shards "${NUM_SHARDS}" \
  --finalize \
  --verify-reencode

echo "[4/4] DONE DINOv2-reg 4x4 DROID Extraction ($(date '+%Y-%m-%d %H:%M:%S %Z'))"
