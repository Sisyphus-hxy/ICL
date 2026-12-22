#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"
EGL_ID="6"

bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d3_cell_reuse chain 44 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d11_indep chain 44 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" lam_base combination 44 10
