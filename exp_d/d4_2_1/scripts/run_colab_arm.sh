#!/usr/bin/env bash
# Run a D4.2.1 arm on Colab A100 (pretrain -> combo policy -> chain policy -> upload artifacts to HF).
set -euo pipefail

VARIANT="${1:?Usage: $0 <variant> [storage_device]}"
STORAGE_DEV="${2:-cpu}"

cd /content/icl
export PYTHONPATH="/content/icl:/content/icl/exp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [Colab D4.2.1:${VARIANT}] Step 1/4: Pretrain (12K steps, storage=${STORAGE_DEV}) ==="
python3 -u exp_d/d4_2_1/pretrain.py \
  --variant "${VARIANT}" \
  --seed 42 \
  --p4x4-cache-dir /content/icl/caches/dinov2_reg_b14_s4_p4x4_liberogen \
  --s4-cache-dir /content/icl/caches/dinov2_reg_b14_s4_p4x4_liberogen \
  --stage-cache /content/icl/exp_d/d4_2/outputs/stage_pseudo/stage_pseudo_labels.npz \
  --stage-meta /content/icl/exp_d/d4_2_1/outputs/stage_pseudo/ep_stage_boundary_meta.npz \
  --storage-device "${STORAGE_DEV}"
touch "/content/${VARIANT}_pretrain.done"

echo "=== [Colab D4.2.1:${VARIANT}] Pushing pretrain artifacts to HF ==="
python3 -u - "${VARIANT}" <<'PYEOF'
import sys, time
from pathlib import Path
from huggingface_hub import HfApi

var = sys.argv[1]
t0 = time.monotonic()
api = HfApi()
base = Path(f"/content/icl/exp_d/d4_2_1/outputs/pretrain/{var}/seed42")
for fname in ("config.json", "metrics.json", "encoder_ema.pt"):
    fp = base / fname
    if fp.is_file():
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=f"d421_ckpts/{var}/pretrain/{fname}",
            repo_id="XiangyunHuang/icl",
            repo_type="dataset",
        )
        print(f"Uploaded pretrain/{fname} ({time.monotonic()-t0:.1f}s)", flush=True)
PYEOF
touch "/content/${VARIANT}_push_pretrain.done"

echo "=== [Colab D4.2.1:${VARIANT}] Step 2/4: Train Combination 5% S5 Policy (20K steps) ==="
python3 -u exp_d/d4_2_1/train_policy.py --variant "${VARIANT}" --benchmark combination --seed 42 --skip-parity
touch "/content/${VARIANT}_policy_combo.done"

python3 -u - "${VARIANT}" <<'PYEOF'
import sys, time
from pathlib import Path
from huggingface_hub import HfApi

var = sys.argv[1]
t0 = time.monotonic()
api = HfApi()
base = Path(f"/content/icl/exp_d/d4_2_1/outputs/policies/{var}/combination/seed42")
for fname in ("metrics.json", "best.pt"):
    fp = base / fname
    if fp.is_file():
        api.upload_file(
            path_or_fileobj=str(fp),
            path_in_repo=f"d421_ckpts/{var}/policy_combination/{fname}",
            repo_id="XiangyunHuang/icl",
            repo_type="dataset",
        )
        print(f"Uploaded policy_combination/{fname} ({time.monotonic()-t0:.1f}s)", flush=True)
PYEOF
touch "/content/${VARIANT}_push_combo.done"

echo "=== [Colab D4.2.1:${VARIANT}] Step 3/4: Train Goal Chain 5% S5 Policy (32,178 steps) ==="
python3 -u exp_d/d4_2_1/train_policy.py --variant "${VARIANT}" --benchmark chain --seed 42 --skip-parity
touch "/content/${VARIANT}_policy_chain.done"

python3 -u - "${VARIANT}" <<'PYEOF'
import sys, time
from pathlib import Path
from huggingface_hub import HfApi

var = sys.argv[1]
t0 = time.monotonic()
api = HfApi()
base = Path(f"/content/icl/exp_d/d4_2_1/outputs/policies/{var}/chain/seed42")
for fname in ("metrics.json", "best.pt"):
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
touch "/content/${VARIANT}_all.done"
echo "=== [Colab D4.2.1:${VARIANT}] ALL DONE! ==="
