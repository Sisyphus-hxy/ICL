#!/usr/bin/env bash
set -euo pipefail

cd /data2/huangxiangyun/project/icl
export PYTHONPATH="/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp:/data2/huangxiangyun/project/icl/exp_d/d13_2/outputs/logs/.pylibs"
export MSGPACK_PUREPYTHON=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/data2/huangxiangyun/project/icl/exp_d/d15/outputs/logs/matplotlib"
mkdir -p "${MPLCONFIGDIR}"

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"
LOG="/data2/huangxiangyun/project/icl/exp_d/d15/outputs/logs/orchestrator.log"

rm -f /data2/huangxiangyun/project/icl/exp_d/d15/outputs/DONE /data2/huangxiangyun/project/icl/exp_d/d15/outputs/FAILED

if "${PY}" -u -m exp_d.d15.run_all --gpus 3 4 2 5 0 1 --phases 1 2 3 --max-robolab-eval 3 --libero-workers 14 >> "${LOG}" 2>&1; then
  date '+%F %T' > /data2/huangxiangyun/project/icl/exp_d/d15/outputs/DONE
else
  rc=$?
  echo "FAILED rc=${rc} at $(date '+%F %T')" > /data2/huangxiangyun/project/icl/exp_d/d15/outputs/FAILED
  exit "${rc}"
fi
