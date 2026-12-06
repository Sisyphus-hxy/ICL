"""E36 Donor Necessity & Cross-Video Dependency Audit (reuses E35 protocol)."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

import torch

import e35.eval_donor_necessity as e35_dn
from e5.train import atomic_write_json

from . import E36_DONOR_DIR, RUN_NAME, encoder_ckpt, ensure_dirs


def main() -> None:
    ensure_dirs()
    e35_dn.E35_DONOR_DIR = E36_DONOR_DIR

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-per-ds", type=int, default=512)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_ds = e35_dn.load_heldout_clips_for_donor_audit(n_per_ds=args.n_per_ds, seed=35042)

    tag = f"{RUN_NAME}_s{args.seed}"
    out_p = E36_DONOR_DIR / f"donor_necessity_{tag}.json"
    if (not args.force) and out_p.is_file():
        print(f"[E36 DonorNecessity] Reusing cached {out_p}", flush=True)
        res = json.loads(out_p.read_text())
    else:
        ckpt = encoder_ckpt(args.seed)
        assert ckpt.is_file(), f"Missing E36 encoder checkpoint: {ckpt}"
        res = e35_dn.evaluate_donor_necessity_for_model(tag, ckpt, raw_ds, device, seed=args.seed)

    summary: Dict[str, Any] = {tag: res}
    atomic_write_json(summary, E36_DONOR_DIR / f"donor_necessity_summary_s{args.seed}.json")
    print(f"\n[E36 DonorNecessity DONE] -> {E36_DONOR_DIR / f'donor_necessity_summary_s{args.seed}.json'}", flush=True)


if __name__ == "__main__":
    main()
