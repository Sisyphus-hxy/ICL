#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
export CUDA_VISIBLE_DEVICES=GPU-925a799e-d7db-61b5-8d1e-2e97919fba76
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYTHONPATH=/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp
export MPLCONFIGDIR=/tmp/mpl_d13_1
export OMP_NUM_THREADS=4
PY=/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python
LOG=exp_d/d13_1/outputs/logs/phase3_gpu2.log
mkdir -p "$(dirname "$LOG")" /tmp/mpl_d13_1

{
  echo "[$(date '+%F %T')] === GPU 2 START: Arm C (combo + chain) + Arm C RoboLab Train ==="
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_libero --arm arm_c_d13_d3e0 --benchmark combination --seed 42
  OMP_NUM_THREADS=2 "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd eval_libero --arm arm_c_d13_d3e0 --benchmark combination --seed 42 --egl-id 2 --workers 8 --shard-size 10 --max-batch 32
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_libero --arm arm_c_d13_d3e0 --benchmark chain --seed 42
  OMP_NUM_THREADS=2 "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd eval_libero --arm arm_c_d13_d3e0 --benchmark chain --seed 42 --egl-id 2 --workers 8 --shard-size 10 --max-batch 32
  "$PY" -u -m exp_d.d13_1.phase3_train_and_eval --cmd train_robolab --arm arm_c_d13_d3e0 --seed 42 --robolab-steps 20000
  echo "[$(date '+%F %T')] === GPU 2 ALL DONE ==="
} 2>&1 | tee "$LOG"
