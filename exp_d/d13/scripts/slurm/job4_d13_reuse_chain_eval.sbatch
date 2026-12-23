#!/usr/bin/env bash
#SBATCH --job-name=d13_reu_ch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/data4/buaahuangxiangyun/project/icl/exp_d/d13/outputs/logs/slurm/%x_%j.out
#SBATCH --error=/data4/buaahuangxiangyun/project/icl/exp_d/d13/outputs/logs/slurm/%x_%j.err

set -euo pipefail
source /data4/buaahuangxiangyun/project/icl/exp_d/d13/scripts/slurm/_common_env.sh

SEED="${D13_SEED:-42}"
MODEL="${D13_MODEL:-d13_reuse}"
BM="${D13_BENCHMARK:-chain}"
SPEC_STR="${D13_PROTO_SPECS:?Set D13_PROTO_SPECS e.g. 'default:6 shifted:6'}"

print_job_header "D13 ${MODEL} / ${BM} Eval (${SPEC_STR}, total workers <= 12)"
EGL_ID="$(detect_egl_id)"
echo "[EvalJob] Auto-detected EGL_ID=${EGL_ID}"

read -r -a SPECS <<< "${SPEC_STR}"
PIDS=()
NAMES=()

for sp in "${SPECS[@]}"; do
  PROTO="${sp%%:*}"
  W="${sp##*:}"
  SHARD=10
  MB=32
  if [[ "${PROTO}" == "no_demo" ]]; then
    SHARD=5
    MB=24
  fi
  LOG="${SLURM_LOG_DIR}/${MODEL}_${BM}_s${SEED}_${PROTO}_${SLURM_JOB_ID:-local}.log"
  "${PY}" -u -m exp_d.d13.eval_cl \
    --role eval \
    --model "${MODEL}" \
    --benchmark "${BM}" \
    --seed "${SEED}" \
    --protocols "${PROTO}" \
    --egl-id "${EGL_ID}" \
    --workers "${W}" \
    --shard-size "${SHARD}" \
    --max-batch "${MB}" > "${LOG}" 2>&1 &
  PIDS+=("$!")
  NAMES+=("${PROTO}")
  echo "  -> started ${PROTO} (pid=$!, workers=${W}, shard=${SHARD}, max_batch=${MB}, log=${LOG})"
  sleep 4
done

FAILED=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "  [OK] ${MODEL}/${BM}/${NAMES[$i]} finished @ $(date '+%T')"
  else
    RC=$?
    echo "  [FAIL] ${MODEL}/${BM}/${NAMES[$i]} exited with code ${RC} @ $(date '+%T')" >&2
    FAILED=1
  fi
done

if [[ "${FAILED}" -ne 0 ]]; then
  exit 1
fi
echo "=== [D13 ${MODEL}/${BM} (${SPEC_STR}) ALL DONE] @ $(date '+%F %T') ==="
