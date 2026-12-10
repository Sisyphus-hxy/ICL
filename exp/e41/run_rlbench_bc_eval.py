#!/usr/bin/env python3
"""Evaluate one E41 5% RLBench-18 policy on held-out val + isolated PerAct test (2048 DDIM)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e34.eval_rlbench_bc import eval_one_rlbench_policy
from e41 import E41_POLICIES_DIR, VARIANT_SPECS, ensure_dirs


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ddim-samples", type=int, default=2048)
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()

    out_p = E41_POLICIES_DIR / "rlbench" / "5pct" / f"rlbench_bc_eval_{args.variant}_s{args.seed}.json"
    if args.skip_if_done and out_p.is_file():
        print(f"[E41 RLB-BC] Skipping completed {out_p}", flush=True)
        return

    ckpt = E41_POLICIES_DIR / "rlbench" / "5pct" / args.variant / f"seed_{args.seed}" / "best.pt"
    assert ckpt.is_file(), f"Missing RLBench policy checkpoint: {ckpt}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = eval_one_rlbench_policy(f"e41_{args.variant}_s{args.seed}", ckpt, dev, ddim_samples=args.ddim_samples)
    atomic_write_json({args.variant: res}, out_p)
    print(f"[E41 RLB-BC DONE] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
