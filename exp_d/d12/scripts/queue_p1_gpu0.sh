#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
EGL_ID="0"

bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d3_cell_reuse combination 43 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d11_indep combination 43 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" lam_base combination 43 10
