#!/usr/bin/env bash
# Portable 2-GPU local runner for E29 on any Linux GPU server (supports both bpp/env and env/train).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WS_ROOT="$(cd "$EXP_ROOT/.." && pwd)"

if [[ -n "${E29_TRAIN_PYTHON:-}" ]]; then
  PY="$E29_TRAIN_PYTHON"
elif [[ -x "$WS_ROOT/env/train/e4_chain/bin/python" ]]; then
  PY="$WS_ROOT/env/train/e4_chain/bin/python"
elif [[ -x "$WS_ROOT/bpp/env/bpp-sm120/bin/python" ]]; then
  PY="$WS_ROOT/bpp/env/bpp-sm120/bin/python"
elif [[ -x "$WS_ROOT/bpp/env/bpp/bin/python" ]]; then
  PY="$WS_ROOT/bpp/env/bpp/bin/python"
else
  PY="$(command -v python3)"
fi

GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
export PYTHONPATH="$EXP_ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

cd "$EXP_ROOT"
cmd="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi

COMMON_PRE="--lambda-vid 0.25 --lambda-reuse 0.25 --lambda-compat 0.15 --lambda-reg 0.015 --max-skew-alpha 0.06 --compat-every 2 --gpu-resident-cache --skip-if-done"

case "$cmd" in
  test)
    exec "$PY" -m unittest discover -s e29/tests -v "$@"
    ;;
  cache)
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.compat_data "$@"
    ;;
  audit)
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.compat_data
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.audit_gradients --steps 2000 --seed 42 --gpu-resident-cache --shard-idx 0 --num-shards 2 &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.audit_gradients --steps 2000 --seed 42 --gpu-resident-cache --shard-idx 1 --num-shards 2 &
    P1=$!
    wait "$P0" "$P1"
    ;;
  pilot)
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.compat_data
    P_ARGS="--pilot --seed 42 --s5-split cal_train --total-steps 8046 --eval-every 4023 --eval-cal-val $COMMON_PRE"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.pretrain --cell A_base $P_ARGS &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.pretrain --cell B_reuse $P_ARGS &
    P1=$!
    wait "$P0" "$P1"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.pretrain --cell C_compat $P_ARGS &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.pretrain --cell D_joint $P_ARGS &
    P1=$!
    wait "$P0" "$P1"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.eval_representation --pilot --seeds 42 --shard-idx 0 --num-shards 2 --skip-if-done &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.eval_representation --pilot --seeds 42 --shard-idx 1 --num-shards 2 --skip-if-done &
    P1=$!
    wait "$P0" "$P1"
    ;;
  pretrain)
    SEED="${1:-42}"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.compat_data
    F_ARGS="--seed $SEED --s5-split s5_all --total-steps 32184 --eval-every 4023 $COMMON_PRE"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.pretrain --cell A_base $F_ARGS &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.pretrain --cell B_reuse $F_ARGS &
    P1=$!
    wait "$P0" "$P1"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.pretrain --cell C_compat $F_ARGS &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.pretrain --cell D_joint $F_ARGS &
    P1=$!
    wait "$P0" "$P1"
    ;;
  eval-repr)
    SEEDS="${*:-42 101 202}"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.eval_representation --seeds $SEEDS --shard-idx 0 --num-shards 2 --skip-if-done &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.eval_representation --seeds $SEEDS --shard-idx 1 --num-shards 2 --skip-if-done &
    P1=$!
    wait "$P0" "$P1"
    ;;
  downstream)
    SEED="${1:-42}"
    EGL0="${EGL0:-0}"
    EGL1="${EGL1:-1}"
    run_c() {
      local C="$1" G="$2" E="$3"
      CUDA_VISIBLE_DEVICES="$G" "$PY" -u -m e29.train_downstream --cell "$C" --encoder-seed "$SEED" --policy-seed "$SEED" --pool-tag s5 --skip-if-done
      CUDA_VISIBLE_DEVICES="$G" "$PY" -u -m e29.eval_downstream --cell "$C" --seed "$SEED" --pool-tag s5 --egl-id "$E" --workers 20 --shard-size 25
    }
    run_c A_base "$GPU0" "$EGL0" & P0=$!
    run_c B_reuse "$GPU1" "$EGL1" & P1=$!
    wait "$P0" "$P1"
    run_c C_compat "$GPU0" "$EGL0" & P0=$!
    run_c D_joint "$GPU1" "$EGL1" & P1=$!
    wait "$P0" "$P1"
    ;;
  mem-only)
    SEEDS="${*:-42 101 202}"
    CUDA_VISIBLE_DEVICES="$GPU0" "$PY" -u -m e29.eval_memory_only --cells A_base B_reuse --seeds $SEEDS --steps 3000 &
    P0=$!
    CUDA_VISIBLE_DEVICES="$GPU1" "$PY" -u -m e29.eval_memory_only --cells C_compat D_joint --seeds $SEEDS --steps 3000 &
    P1=$!
    wait "$P0" "$P1"
    ;;
  report)
    "$PY" -u -m e29.analyze_and_report "$@"
    ;;
  *)
    echo "Usage: GPU0=<id/uuid> GPU1=<id/uuid> bash exp/e29/run_e29_local.sh {test|cache|audit|pilot|pretrain [seed]|eval-repr [seeds]|downstream [seed]|mem-only [seeds]|report}" >&2
    exit 2
    ;;
esac
