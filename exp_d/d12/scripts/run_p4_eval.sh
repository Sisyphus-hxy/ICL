#!/usr/bin/env bash
set -euo pipefail
# Official N=1,000 + CF + NoDemo closed-loop evaluator for Phase 4 distilled policies.
# Usage: run_p4_eval.sh <GPU_UUID> <EGL_ID> <WORKERS> <RUN_TAG> <model:bm:seed> ...
GPU_UUID="$1"
EGL_ID="$2"
WORKERS="$3"
RUN_TAG="$4"
shift 4

cd /data2/huangxiangyun/project/icl
mkdir -p exp_d/d12/outputs/logs /tmp/mpl_d12
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=/tmp/mpl_d12
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"

for item in "$@"; do
    IFS=':' read -r MODEL BM SEED <<< "$item"
    CKPT="/data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase4/policies/${RUN_TAG}/${MODEL}/${BM}/seed${SEED}/best.pt"
    EVROOT="/data2/huangxiangyun/project/icl/exp_d/d12/outputs/phase4/eval/${RUN_TAG}/${MODEL}/${BM}/seed${SEED}"
    LOG="exp_d/d12/outputs/logs/p4_eval_${RUN_TAG}_${MODEL}_${BM}_s${SEED}.log"
    if [ ! -f "$CKPT" ]; then
        echo "[$(date '+%F %T')] SKIP missing ckpt $CKPT" | tee -a "$LOG"
        continue
    fi
    echo "[$(date '+%F %T')] START Phase4 EVAL ${RUN_TAG} ${MODEL}/${BM}/s${SEED} on ${GPU_UUID} (EGL=${EGL_ID})" | tee -a "$LOG"
    "$PY" -u -m exp_d.d12.eval_cl \
        --role eval \
        --model "$MODEL" \
        --benchmark "$BM" \
        --seed "$SEED" \
        --checkpoint "$CKPT" \
        --eval-root "$EVROOT" \
        --protocols default shifted counterfactual no_demo \
        --egl-id "$EGL_ID" \
        --workers "$WORKERS" \
        --shard-size 25 \
        >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] DONE Phase4 EVAL ${RUN_TAG} ${MODEL}/${BM}/s${SEED}" | tee -a "$LOG"
done
