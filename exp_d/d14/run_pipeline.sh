#!/usr/bin/env bash
# D14 — RLBench Cross-Benchmark Transfer Full Automated Pipeline (GPU 0 + GPU 1 Parallel)
# Runs Phase 0 -> Phase 1 (Encode + Train 6 policies on GPU0/1) -> Phase 2 (6x450 RLBench CL eval on GPU0/1) -> Phase 3 (Report).
# Fully resumable at every phase, checkpoint, and test episode.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

unset LD_LIBRARY_PATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/exp"

PY="${REPO_ROOT}/bpp/env/bpp-sm120/bin/python"
RLB_RUN="${REPO_ROOT}/rlbench_env/run.sh"
LOG_DIR="${REPO_ROOT}/exp_d/d14/outputs/logs"
mkdir -p "${LOG_DIR}"

# Explicitly verified host RTX A6000 UUIDs (Physical GPU 0 & GPU 1)
GPU0_UUID="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
GPU1_UUID="GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"

echo "========================================================================"
echo "[D14 Pipeline] Start: $(date '+%F %T %Z')"
echo "  GPU 0: ${GPU0_UUID} (RTX A6000 48GB)"
echo "  GPU 1: ${GPU1_UUID} (RTX A6000 48GB)"
echo "========================================================================"

# ----------------------------------------------------------------------------
# PHASE 0: Live missing-variation prompts + 18-task expert replay + 5Hz Bank
# ----------------------------------------------------------------------------
echo "[D14] >>> Phase 0a: CoppeliaSim live missing-var prompts & 18-task expert replay..."
CUDA_VISIBLE_DEVICES="" bash "${RLB_RUN}" --xvfb python -u -m exp_d.d14.phase0_prepare --step sim \
  2>&1 | tee "${LOG_DIR}/phase0_sim.log"

echo "[D14] >>> Phase 0b: DINOv2 4x4 parity & 5Hz bank assembly (GPU 0)..."
CUDA_VISIBLE_DEVICES="${GPU0_UUID}" "${PY}" -u -m exp_d.d14.phase0_prepare --step bank \
  2>&1 | tee "${LOG_DIR}/phase0_bank.log"

# ----------------------------------------------------------------------------
# PHASE 1a: Encode all 6 frozen Behavior Encoders in 2 parallel GPU streams
# ----------------------------------------------------------------------------
echo "[D14] >>> Phase 1a: Encoding 6 frozen encoder chunk caches (GPU 0 + GPU 1 parallel)..."
CUDA_VISIBLE_DEVICES="${GPU0_UUID}" "${PY}" -u -m exp_d.d14.encode_chunks \
  --models raw_125hz lam_base d3_cell_reuse --seed 42 \
  > "${LOG_DIR}/encode_gpu0.log" 2>&1 &
PID_E0=$!

CUDA_VISIBLE_DEVICES="${GPU1_UUID}" "${PY}" -u -m exp_d.d14.encode_chunks \
  --models d13_2_lam d13_2_a d13_2_d --seed 42 \
  > "${LOG_DIR}/encode_gpu1.log" 2>&1 &
PID_E1=$!

wait "${PID_E0}"
wait "${PID_E1}"
echo "[D14] Phase 1a encoding complete @ $(date '+%T')"

# ----------------------------------------------------------------------------
# PHASE 1b: Train all 6 RLBench multi-task policies (2 concurrent on GPU0 + GPU1)
# ----------------------------------------------------------------------------
echo "[D14] >>> Phase 1b: Training 6 RLBench policies (GPU 0 + GPU 1 parallel, 20K steps each)..."
run_train_stream() {
  local GPU_UUID="$1"
  local STREAM_NAME="$2"
  shift 2
  for MK in "$@"; do
    echo "[D14 Train:${STREAM_NAME}] Starting ${MK} on ${GPU_UUID} @ $(date '+%T')"
    CUDA_VISIBLE_DEVICES="${GPU_UUID}" "${PY}" -u -m exp_d.d14.train_policy \
      --model "${MK}" --seed 42 \
      > "${LOG_DIR}/train_${MK}.log" 2>&1
    echo "[D14 Train:${STREAM_NAME}] Finished ${MK} @ $(date '+%T')"
  done
}

run_train_stream "${GPU0_UUID}" "GPU0" raw_125hz lam_base d3_cell_reuse &
PID_T0=$!
run_train_stream "${GPU1_UUID}" "GPU1" d13_2_lam d13_2_a d13_2_d &
PID_T1=$!

wait "${PID_T0}"
wait "${PID_T1}"
echo "[D14] Phase 1b all 6 policies trained @ $(date '+%T')"

# ----------------------------------------------------------------------------
# PHASE 2: Closed-loop RLBench-18 eval (450 eps/model, 2 models parallel on GPU0 + GPU1)
# Using 6 headless CoppeliaSim workers per model (= 12 total, ~14 GB RAM)
# ----------------------------------------------------------------------------
echo "[D14] >>> Phase 2: Closed-loop RLBench-18 evaluation (6 x 450 = 2,700 eps, GPU 0 + GPU 1 parallel)..."
run_eval_stream() {
  local GPU_UUID="$1"
  local STREAM_NAME="$2"
  shift 2
  for MK in "$@"; do
    echo "[D14 Eval:${STREAM_NAME}] Starting ${MK} on ${GPU_UUID} (6 workers) @ $(date '+%T')"
    CUDA_VISIBLE_DEVICES="${GPU_UUID}" "${PY}" -u -m exp_d.d14.eval_rlbench_cl \
      --role driver --model "${MK}" --seed 42 --workers 6 --max-batch 16 \
      > "${LOG_DIR}/eval_${MK}.log" 2>&1
    echo "[D14 Eval:${STREAM_NAME}] Finished ${MK} @ $(date '+%T')"
  done
}

run_eval_stream "${GPU0_UUID}" "GPU0" raw_125hz lam_base d3_cell_reuse &
PID_V0=$!
run_eval_stream "${GPU1_UUID}" "GPU1" d13_2_lam d13_2_a d13_2_d &
PID_V1=$!

wait "${PID_V0}"
wait "${PID_V1}"
echo "[D14] Phase 2 all 6 models evaluated @ $(date '+%T')"

# ----------------------------------------------------------------------------
# PHASE 3: Cross-Benchmark Unified Analysis, Figures & REPORT.md
# ----------------------------------------------------------------------------
echo "[D14] >>> Phase 3: Generating unified cross-benchmark tables, figures & REPORT.md..."
"${PY}" -u -m exp_d.d14.analyze_and_report --seed 42 \
  2>&1 | tee "${LOG_DIR}/phase3_report.log"

echo "========================================================================"
echo "[D14 Pipeline] ALL PHASES COMPLETE @ $(date '+%F %T %Z')"
echo "========================================================================"
