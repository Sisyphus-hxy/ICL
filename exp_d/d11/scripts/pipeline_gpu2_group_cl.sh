#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
EGL_ID="2"

bash exp_d/d11/scripts/run_eval_cl.sh "$GPU_UUID" "$EGL_ID" d11_group combination 12 42
bash exp_d/d11/scripts/run_eval_cl.sh "$GPU_UUID" "$EGL_ID" d11_group chain 12 42
bash exp_d/d11/scripts/run_wp.sh "$GPU_UUID" "$EGL_ID" d11_group 8
