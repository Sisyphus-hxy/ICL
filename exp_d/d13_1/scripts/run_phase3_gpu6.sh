#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
export CUDA_VISIBLE_DEVICES=GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYTHONPATH=/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp
export MPLCONFIGDIR=/tmp/mpl_d13_1
export OMP_NUM_THREADS=4
PY=/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python
LOG=exp_d/d13_1/outputs/logs/phase3_gpu6.log
mkdir -p "$(dirname "$LOG")" /tmp/mpl_d13_1

{
  echo "[$(date '+%F %T')] === GPU 6 START: Arm D (combo + chain) + Arm E (combo + chain) + RoboLab Train D & E ==="
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_libero --arm arm_d_d3_d13e0 --benchmark combination --seed 42
  OMP_NUM_THREADS=2 "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd eval_libero --arm arm_d_d3_d13e0 --benchmark combination --seed 42 --egl-id 6 --workers 8 --shard-size 10 --max-batch 32
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_libero --arm arm_e_d13_d13e0_pc4 --benchmark combination --seed 42
  OMP_NUM_THREADS=2 "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd eval_libero --arm arm_e_d13_d13e0_pc4 --benchmark combination --seed 42 --egl-id 6 --workers 8 --shard-size 10 --max-batch 32
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_libero --arm arm_d_d3_d13e0 --benchmark chain --seed 42
  OMP_NUM_THREADS=2 "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd eval_libero --arm arm_d_d3_d13e0 --benchmark chain --seed 42 --egl-id 6 --workers 8 --shard-size 10 --max-batch 32
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_libero --arm arm_e_d13_d13e0_pc4 --benchmark chain --seed 42
  OMP_NUM_THREADS=2 "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd eval_libero --arm arm_e_d13_d13e0_pc4 --benchmark chain --seed 42 --egl-id 6 --workers 8 --shard-size 10 --max-batch 32
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_robolab --arm arm_d_d3_d13e0 --seed 42 --robolab-steps 20000
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_robolab --arm arm_e_d13_d13e0_pc4 --seed 42 --robolab-steps 20000
  echo "[$(date '+%F %T')] === GPU 6 ALL DONE ==="
} 2>&1 | tee "$LOG"
