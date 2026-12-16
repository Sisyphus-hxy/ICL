#!/usr/bin/env bash
set -euo pipefail
cd /data2/huangxiangyun/project/icl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="GPU-94ebe998-3475-f4c4-c93f-f942851c0230"
PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"
LOGDIR="/data2/huangxiangyun/project/icl/exp_d/d4_2/outputs/logs"
mkdir -p "$LOGDIR"

echo "[D4.2-L @ GPU3] Step 1: Pretrain d42_l (12K steps, GPU-resident 53.7GB pool)"
$PY -u exp_d/d4_2/pretrain.py \
  --variant d42_l \
  --seed 42 \
  --storage-device cuda

echo "[D4.2-L @ GPU3] Step 2: Offline repr & graph diagnostics"
$PY -u exp_d/d4_2/eval_repr.py --arms d42_l --seed 42
$PY -u exp_d/d4_2/eval_graph_diag.py --arms d42_l --seed 42

echo "[D4.2-L @ GPU3] PRETRAIN + OFFLINE DIAG DONE!"
touch "$LOGDIR/d42_l_pretrain.done"
