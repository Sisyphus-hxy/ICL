#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
EGL_ID="2"

bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d3_cell_reuse chain 43 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d3_cell_reuse combination 44 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" lam_base chain 43 10
