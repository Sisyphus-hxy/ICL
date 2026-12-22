#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
EGL_ID="5"

bash exp_d/d11/scripts/run_eval_cl.sh "$GPU_UUID" "$EGL_ID" d11_indep combination 12 42
bash exp_d/d11/scripts/run_wp.sh "$GPU_UUID" "$EGL_ID" d11_indep 8
