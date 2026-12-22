#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"

bash exp_d/d11/scripts/run_policy.sh "$GPU_UUID" d11_indep combination 42
bash exp_d/d11/scripts/run_policy.sh "$GPU_UUID" d11_indep chain 42
