#!/usr/bin/env bash
set -euo pipefail

BENCH="$1"      # chain | combination
RUN_TAG="$2"    # e.g. B_mean
SEED="$3"       # 42 | 101 | 202
GPU_UUID="$4"   # GPU-...
EGL_ID="$5"     # 2 | 3
ENC_CKPT="$6"   # path to frozen encoder .pt
POL_DIR="$7"    # output dir for policy
EVAL_DIR="$8"   # output dir for CL eval

WS_ROOT="/data2/huangxiangyun/project/icl"
PY="$WS_ROOT/bpp/env/bpp-sm120/bin/python"

export PYTHONPATH="$WS_ROOT/exp"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1

echo "[PhaseA Worker] bench=$BENCH tag=$RUN_TAG seed=$SEED gpu=$GPU_UUID egl=$EGL_ID"

"$PY" -u -m e34.train_policy \
  --benchmark "$BENCH" \
  --run-tag "$RUN_TAG" \
  --arch-key X_Res_Vis \
  --encoder-ckpt "$ENC_CKPT" \
  --encoder-seed "$SEED" \
  --policy-seed "$SEED" \
  --output-dir "$POL_DIR" \
  --skip-if-done

"$PY" -u -m e34.eval_policy \
  --benchmark "$BENCH" \
  --run-tag "$RUN_TAG" \
  --seed "$SEED" \
  --checkpoint "$POL_DIR/best.pt" \
  --eval-root "$EVAL_DIR" \
  --egl-id "$EGL_ID" \
  --protocols default shifted counterfactual no_demo \
  --workers 20 \
  --shard-size 25 \
  --max-batch 24

echo "[PhaseA Worker DONE] bench=$BENCH tag=$RUN_TAG seed=$SEED"
