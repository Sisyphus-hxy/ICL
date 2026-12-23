#!/usr/bin/env bash
#SBATCH --job-name=d13_lam_combo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d13/scripts/slurm/_common_env.sh

SEED=42
print_job_header "D13-LAM Combination (79.3K) + Diagnostics (d61/d63) + 16K Control Combination"

EGL_ID="$(detect_egl_id)"
echo "[Job1] Auto-detected EGL_ID=${EGL_ID}"

# ---------------------------------------------------------------------------
# Phase 1: Train D13-LAM (79.3K) Combination 5% S5 Policy (solo on GPU)
# ---------------------------------------------------------------------------
echo "=== [Job1 Phase 1] Train d13_lam / combination (seed=${SEED}) @ $(date '+%T') ==="
"${PY}" -u -m exp_d.d13.train_policy \
  --model d13_lam --benchmark combination --seed "${SEED}"
echo "=== [Job1 Phase 1 DONE] @ $(date '+%T') ==="

# ---------------------------------------------------------------------------
# Phase 2: GPU-Packed Overlap
#   Stream A: 4 parallel official MuJoCo eval protocols for d13_lam / combination (36 workers)
#   Stream B: d61 & d63 frozen diagnostics + 16K chunk export + 16K Combination policy training
# ---------------------------------------------------------------------------
echo "=== [Job1 Phase 2] Parallel d13_lam/combo 4-proto eval + overlapped d61/d63 & 16K combo train @ $(date '+%T') ==="

run_4proto_eval_parallel d13_lam combination "${SEED}" "${EGL_ID}" 12 12 6 6 &
PID_EVAL_MAIN=$!

(
  set -euo pipefail
  echo "[Job1 StreamB] Running d61 & d63 diagnostics for d13_lam & d13_reuse @ $(date '+%T')"
  "${PY}" -u -m exp_d.d13.eval_diagnostics \
    --models d13_lam d13_reuse \
    --stages d61 d63 \
    --seed "${SEED}" \
    --droid-cache-dir "${D13_DROID_CACHE_DIR}" \
    > "${SLURM_LOG_DIR}/diag_d61_d63_${SLURM_JOB_ID}.log" 2>&1
  echo "[Job1 StreamB] d61 & d63 DONE @ $(date '+%T')"

  ensure_step16k_export "${SEED}"

  echo "[Job1 StreamB] Training d13_lam @ step_016000 / combination @ $(date '+%T')"
  "${PY}" -u -m exp_d.d13.train_policy \
    --model d13_lam --milestone step_016000 --benchmark combination --seed "${SEED}" \
    > "${SLURM_LOG_DIR}/train_d13_lam_16k_combo_${SLURM_JOB_ID}.log" 2>&1
  echo "[Job1 StreamB] d13_lam @ step_016000 / combination train DONE @ $(date '+%T')"
) &
PID_STREAM_B=$!

RC_MAIN=0
RC_B=0
wait "${PID_EVAL_MAIN}" || RC_MAIN=$?
wait "${PID_STREAM_B}"  || RC_B=$?

if [[ "${RC_MAIN}" -ne 0 ]]; then
  echo "[Job1 ERROR] Main d13_lam / combination eval failed (rc=${RC_MAIN})" >&2
  exit "${RC_MAIN}"
fi
echo "=== [Job1 Main d13_lam / combination 100% COMPLETE] @ $(date '+%T') ==="

if [[ "${RC_B}" -ne 0 ]]; then
  echo "[Job1 ERROR] Stream B (d61/d63 + 16K combo train) failed (rc=${RC_B})" >&2
  exit "${RC_B}"
fi

# ---------------------------------------------------------------------------
# Phase 3: GPU-Packed Overlap for 16K Combination Eval + 16K Frozen Diagnostics
# ---------------------------------------------------------------------------
echo "=== [Job1 Phase 3] Parallel d13_lam@16K / combination eval + 16K frozen diagnostics @ $(date '+%T') ==="

run_4proto_eval_parallel d13_lam combination "${SEED}" "${EGL_ID}" 12 12 6 6 step_016000 &
PID_EVAL_16K=$!

(
  set -euo pipefail
  "${PY}" -u -m exp_d.d13.eval_diagnostics \
    --models d13_lam \
    --milestone step_016000 \
    --stages multi_domain libero_repr d61 d63 \
    --seed "${SEED}" \
    --droid-cache-dir "${D13_DROID_CACHE_DIR}" \
    > "${SLURM_LOG_DIR}/diag_16k_frozen_${SLURM_JOB_ID}.log" 2>&1
  echo "[Job1 StreamB3] 16K frozen diagnostics DONE @ $(date '+%T')"
) &
PID_DIAG_16K=$!

RC_E16=0
RC_D16=0
wait "${PID_EVAL_16K}" || RC_E16=$?
wait "${PID_DIAG_16K}" || RC_D16=$?

if [[ "${RC_E16}" -ne 0 ]]; then
  echo "[Job1 ERROR] 16K combination eval failed (rc=${RC_E16})" >&2
  exit "${RC_E16}"
fi
if [[ "${RC_D16}" -ne 0 ]]; then
  echo "[Job1 WARN] 16K frozen diagnostics exited rc=${RC_D16} (check diag_16k_frozen_${SLURM_JOB_ID}.log)" >&2
fi

echo "=== [Job1 ALL PHASES COMPLETE] @ $(date '+%F %T') ==="
