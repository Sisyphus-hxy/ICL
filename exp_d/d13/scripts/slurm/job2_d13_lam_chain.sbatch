#!/usr/bin/env bash
#SBATCH --job-name=d13_lam_chain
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
print_job_header "D13-LAM Goal Chain (79.3K) + 16K Control Goal Chain"

EGL_ID="$(detect_egl_id)"
echo "[Job2] Auto-detected EGL_ID=${EGL_ID}"

# ---------------------------------------------------------------------------
# Phase 1: Train D13-LAM (79.3K) Goal Chain 5% S5 Policy (solo on GPU)
# ---------------------------------------------------------------------------
echo "=== [Job2 Phase 1] Train d13_lam / chain (seed=${SEED}) @ $(date '+%T') ==="
"${PY}" -u -m exp_d.d13.train_policy \
  --model d13_lam --benchmark chain --seed "${SEED}"
echo "=== [Job2 Phase 1 DONE] @ $(date '+%T') ==="

# ---------------------------------------------------------------------------
# Phase 2: GPU-Packed Overlap
#   Stream A: 4 parallel official MuJoCo eval protocols for d13_lam / chain (36 workers)
#   Stream B: ensure 16K chunk cache + train d13_lam @ step_016000 / chain policy
# ---------------------------------------------------------------------------
echo "=== [Job2 Phase 2] Parallel d13_lam/chain 4-proto eval + overlapped 16K chain train @ $(date '+%T') ==="

run_4proto_eval_parallel d13_lam chain "${SEED}" "${EGL_ID}" 10 10 10 6 &
PID_EVAL_MAIN=$!

(
  set -euo pipefail
  ensure_step16k_export "${SEED}"

  echo "[Job2 StreamB] Training d13_lam @ step_016000 / chain @ $(date '+%T')"
  "${PY}" -u -m exp_d.d13.train_policy \
    --model d13_lam --milestone step_016000 --benchmark chain --seed "${SEED}" \
    > "${SLURM_LOG_DIR}/train_d13_lam_16k_chain_${SLURM_JOB_ID}.log" 2>&1
  echo "[Job2 StreamB] d13_lam @ step_016000 / chain train DONE @ $(date '+%T')"
) &
PID_STREAM_B=$!

RC_MAIN=0
RC_B=0
wait "${PID_EVAL_MAIN}" || RC_MAIN=$?
wait "${PID_STREAM_B}"  || RC_B=$?

if [[ "${RC_MAIN}" -ne 0 ]]; then
  echo "[Job2 ERROR] Main d13_lam / chain eval failed (rc=${RC_MAIN})" >&2
  exit "${RC_MAIN}"
fi
echo "=== [Job2 Main d13_lam / chain 100% COMPLETE] @ $(date '+%T') ==="

if [[ "${RC_B}" -ne 0 ]]; then
  echo "[Job2 ERROR] Stream B (16K chain train) failed (rc=${RC_B})" >&2
  exit "${RC_B}"
fi

# ---------------------------------------------------------------------------
# Phase 3: Parallel 4-Protocol Official MuJoCo Eval for 16K Goal Chain
# ---------------------------------------------------------------------------
echo "=== [Job2 Phase 3] Parallel d13_lam@16K / chain 4-proto eval @ $(date '+%T') ==="
run_4proto_eval_parallel d13_lam chain "${SEED}" "${EGL_ID}" 10 10 10 6 step_016000

echo "=== [Job2 ALL PHASES COMPLETE] @ $(date '+%F %T') ==="
