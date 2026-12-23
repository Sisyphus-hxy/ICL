#!/usr/bin/env bash
set -euo pipefail

ROOT="/data4/buaahuangxiangyun/project/icl"
PYTHON="${PYTHON:-/home/buaahuangxiangyun/miniconda3/envs/route2step_py310/bin/python}"
OUTPUT_DIR="${1:-${ROOT}/datasets/droid_1.0.1}"
WORKERS="${WORKERS:-8}"
SOURCE="${SOURCE:-auto}"
LOG_FILE="${OUTPUT_DIR}/download.log"

mkdir -p "${OUTPUT_DIR}"
echo "=== DROID v1.0.1 Mirror Download ($(date '+%Y-%m-%d %H:%M:%S %Z')) ===" | tee -a "${LOG_FILE}"
echo "Output Dir : ${OUTPUT_DIR}" | tee -a "${LOG_FILE}"
echo "Source     : ${SOURCE} (primary: ModelScope, fallback: hf-mirror.com)" | tee -a "${LOG_FILE}"
echo "Workers    : ${WORKERS}" | tee -a "${LOG_FILE}"

"${PYTHON}" -u "${ROOT}/dinov2/download_droid_mirror.py" \
  --output-dir "${OUTPUT_DIR}" \
  --source "${SOURCE}" \
  --only all \
  --workers "${WORKERS}" \
  2>&1 | tee -a "${LOG_FILE}"
