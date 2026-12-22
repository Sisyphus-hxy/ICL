#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
GPU_UUID="GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"

bash exp_d/d11/scripts/run_diag.sh "$GPU_UUID" indep_offline --arms d11_indep --stages offline d63 container d61 --seed 42
bash exp_d/d11/scripts/run_diag.sh "$GPU_UUID" fewshot_reader --arms d11_indep d11_group --stages fewshot_reader --seed 42
