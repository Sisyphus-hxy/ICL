#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
EGL_ID="5"

bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d11_indep chain 43 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" d11_indep combination 44 10
bash exp_d/d12/scripts/run_p1_item.sh "$GPU_UUID" "$EGL_ID" lam_base chain 44 10
