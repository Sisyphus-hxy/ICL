#!/usr/bin/env bash
# On Colab dex2: export frozen chunk_cache_32x768.pt from a compact encoder-only checkpoint,
# train the 5% S5 Goal Chain policy, and upload best.pt + metrics.json to HF.
set -euo pipefail

VARIANT="${1:?Usage: $0 <variant>}"

cd /content/icl
export PYTHONPATH="/content/icl:/content/icl/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [Colab Chain:${VARIANT}] Step 1/3: Export chunk_cache_32x768.pt from encoder_ema.pt ==="
python3 -u - "${VARIANT}" <<'PYEOF'
import sys, time
from pathlib import Path
import torch

var = sys.argv[1]
pre_dir = Path(f"/content/icl/exp_d/d4_2_1/outputs/pretrain/{var}/seed42")
enc_ckpt = pre_dir / "encoder_ema.pt"
cache_path = pre_dir / "chunk_cache_32x768.pt"

from exp_d.d2.model import D2SpatialBehaviorEncoder
from exp_d.d2.pretrain import export_frozen_chunk_cache

t0 = time.monotonic()
device = torch.device("cuda:0")
pl = torch.load(enc_ckpt, map_location="cpu", weights_only=False)
enc = D2SpatialBehaviorEncoder().to(device)
enc.load_state_dict(pl["encoder_state_dict"], strict=True)
enc.eval()
info = export_frozen_chunk_cache(
    enc, cache_path, device,
    p4x4_cache_dir=Path("/content/icl/caches/dinov2_reg_b14_s4_p4x4_liberogen"),
)
print(f"[Export] {cache_path} done in {time.monotonic()-t0:.1f}s: {info}", flush=True)
PYEOF

echo "=== [Colab Chain:${VARIANT}] Step 2/3: Train Goal Chain 5% S5 Policy (32,178 steps) ==="
python3 -u exp_d/d4_2_1/train_policy.py --variant "${VARIANT}" --benchmark chain --seed 42 --skip-parity

echo "=== [Colab Chain:${VARIANT}] Step 3/3: Push policy_chain artifacts to HF ==="
python3 -u - "${VARIANT}" <<'PYEOF'
import sys, time
from pathlib import Path
from huggingface_hub import HfApi

var = sys.argv[1]
t0 = time.monotonic()
api = HfApi()
base = Path(f"/content/icl/exp_d/d4_2_1/outputs/policies/{var}/chain/seed42")
for fname in ("metrics.json", "best.pt", "config.json", "reader_diagnostics.json", "val_gate.json"):
    fp = base / fname
    if fp.is_file():
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=f"d421_ckpts/{var}/policy_chain/{fname}",
            repo_id="XiangyunHuang/icl",
            repo_type="dataset",
        )
        print(f"Uploaded policy_chain/{fname} ({time.monotonic()-t0:.1f}s)", flush=True)
PYEOF
touch "/content/${VARIANT}_policy_chain_colab.done"
echo "=== [Colab Chain:${VARIANT}] ALL DONE! ==="
