#!/usr/bin/env python3
"""Pull a Colab-trained D4.2.1 arm's pretrain & policy artifacts from HF `XiangyunHuang/icl/d421_ckpts/`."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
# Direct download via hf-mirror.com without consuming proxy traffic
for _k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(_k, None)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "exp"))

from exp_d.d4_2_1 import ensure_dirs, variant_policy_dir, variant_pretrain_dir


def download_file(repo_path: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    cached = hf_hub_download(
        repo_id="XiangyunHuang/icl",
        repo_type="dataset",
        filename=repo_path,
        force_download=True,
    )
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(cached, tmp)
    tmp.replace(dst)
    print(f"[PullHF] {repo_path} -> {dst} ({dst.stat().st_size/1e6:.1f} MB in {time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parts", nargs="+", default=["pretrain", "combination", "chain"], choices=("pretrain", "combination", "chain"))
    args = p.parse_args()

    v = args.variant
    if "pretrain" in args.parts:
        pre_dir = variant_pretrain_dir(v, args.seed)
        for fn in ("config.json", "metrics.json", "encoder_ema.pt"):
            download_file(f"d421_ckpts/{v}/pretrain/{fn}", pre_dir / fn)
    if "combination" in args.parts:
        pol_dir = variant_policy_dir(v, "combination", args.seed)
        for fn in ("metrics.json", "best.pt"):
            download_file(f"d421_ckpts/{v}/policy_combination/{fn}", pol_dir / fn)
    if "chain" in args.parts:
        pol_dir = variant_policy_dir(v, "chain", args.seed)
        for fn in ("metrics.json", "best.pt"):
            download_file(f"d421_ckpts/{v}/policy_chain/{fn}", pol_dir / fn)
    print(f"[PullHF] Done pulling {v} ({args.parts})", flush=True)


if __name__ == "__main__":
    main()
