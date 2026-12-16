#!/usr/bin/env bash
# Finish a Colab-pretrained D4.2.1 arm locally (export chunk cache -> train Goal Chain policy -> MuJoCo CL evals).
set -euo pipefail

VARIANT="${1:?Usage: $0 <variant> <gpu_uuid> <egl_id>}"
GPU_UUID="${2:?Missing GPU UUID}"
EGL_ID="${3:?Missing EGL ID}"

cd /data2/huangxiangyun/project/icl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${GPU_UUID}"
export PYTHONPATH="/data2/huangxiangyun/project/icl:/data2/huangxiangyun/project/icl/exp"

PY="/data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python"
LOGDIR="/data2/huangxiangyun/project/icl/exp_d/d4_2_1/outputs/logs"
mkdir -p "$LOGDIR"

CACHE_PATH="/data2/huangxiangyun/project/icl/exp_d/d4_2_1/outputs/pretrain/${VARIANT}/seed42/chunk_cache_32x768.pt"
if [[ ! -f "$CACHE_PATH" ]]; then
  echo "=== [D4.2.1 LocalFinish:${VARIANT}] Step 1/4: Export chunk_cache_32x768.pt locally (~40s) ==="
  $PY -u - "${VARIANT}" <<'PYEOF'
import sys
from pathlib import Path
import torch
sys.path.insert(0, ".")
sys.path.insert(0, "exp")
from exp_d.d2.model import D2SpatialBehaviorEncoder
from exp_d.d2.pretrain import export_frozen_chunk_cache
from exp_d.d4_2_1 import DINO_DIM, DINOV2_P4X4_CACHE_DIR, DINOV2_S4_CACHE_DIR, ENC_NUM_ST_LAYERS, variant_pretrain_dir

var = sys.argv[1]
pre_dir = variant_pretrain_dir(var, 42)
enc_pl = torch.load(pre_dir / "encoder_ema.pt", map_location="cpu", weights_only=False)
enc_eval = D2SpatialBehaviorEncoder(embed_dim=DINO_DIM, num_st_layers=ENC_NUM_ST_LAYERS, dropout=0.0)
enc_eval.load_state_dict(enc_pl["encoder_state_dict"], strict=True)
export_frozen_chunk_cache(
    enc_eval, pre_dir / "chunk_cache_32x768.pt", torch.device("cuda:0"),
    p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR,
)
PYEOF
fi

echo "=== [D4.2.1 LocalFinish:${VARIANT}] Step 2/4: Train Goal Chain 5% S5 Policy (32,178 steps) ==="
$PY -u exp_d/d4_2_1/train_policy.py --variant "${VARIANT}" --benchmark chain --seed 42 --skip-parity \
  2>&1 | tee "${LOGDIR}/${VARIANT}_policy_chain.log"
touch "${LOGDIR}/${VARIANT}_policy_chain.done"

echo "=== [D4.2.1 LocalFinish:${VARIANT}] Step 3/4: MuJoCo Closed-Loop Eval — Combination (N=1,000 + CF + NoDemo) ==="
$PY -u exp_d/d4_2_1/eval_cl.py \
  --role eval --variant "${VARIANT}" --benchmark combination --seed 42 \
  --egl-id "${EGL_ID}" --workers 16 --shard-size 25 --max-batch 24 \
  2>&1 | tee "${LOGDIR}/${VARIANT}_eval_combo.log"
touch "${LOGDIR}/${VARIANT}_eval_combo.done"

echo "=== [D4.2.1 LocalFinish:${VARIANT}] Step 4/4: MuJoCo Closed-Loop Eval — Goal Chain (N=1,000 + CF + NoDemo) ==="
$PY -u exp_d/d4_2_1/eval_cl.py \
  --role eval --variant "${VARIANT}" --benchmark chain --seed 42 \
  --egl-id "${EGL_ID}" --workers 16 --shard-size 25 --max-batch 24 \
  2>&1 | tee "${LOGDIR}/${VARIANT}_eval_chain.log"
touch "${LOGDIR}/${VARIANT}_all.done"

echo "=== [D4.2.1 LocalFinish:${VARIANT}] ALL DONE! ==="
