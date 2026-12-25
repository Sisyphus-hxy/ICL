#!/usr/bin/env python3
"""D13.2 LIBERO Downstream Policy Trainer (Unmodified 37.54M D2CompactPolicy, 5% S5, seed=42).

Uses each D13.2 variant's single strictly frozen Encoder chunk cache (`chunk_cache_32x768.pt`)
for BOTH LIBERO Combination (20,000 steps) and LIBERO Goal Chain (32,178 steps).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d2.train_policy as d2_tp
from exp_d.d13_2 import (
    BENCHMARKS,
    D13_2_VARIANTS,
    DEFAULT_SEED,
    ensure_dirs,
    resolve_model_artifacts,
    variant_policy_dir,
)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=D13_2_VARIANTS)
    p.add_argument("--benchmark", type=str, required=True, choices=BENCHMARKS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    art = resolve_model_artifacts(args.model, seed=args.seed)
    out_dir = args.output_dir or variant_policy_dir(args.model, args.benchmark, args.seed)
    done_marker = (out_dir / "best.pt").is_file() and (
        (out_dir / "val_gate.json").is_file() or (out_dir / "train_summary.json").is_file()
    )
    if done_marker and not args.overwrite:
        print(f"[D13.2 Policy] Skipping completed {args.model}/{args.benchmark}/s{args.seed} ({out_dir})", flush=True)
        return

    chunk_cache = Path(art["chunk_cache"])
    encoder_ckpt = Path(art["encoder_ckpt"])
    assert chunk_cache.is_file(), f"Missing frozen chunk cache: {chunk_cache}"
    assert encoder_ckpt.is_file(), f"Missing frozen encoder ckpt: {encoder_ckpt}"

    d2_tp.VARIANT_SPECS = {args.model: art}
    d2_tp.variant_pretrain_dir = lambda v, s=42: encoder_ckpt.parent
    d2_tp.variant_policy_dir = lambda v, bm, s: out_dir

    sys.argv = [
        "train_policy.py",
        "--variant", args.model,
        "--benchmark", args.benchmark,
        "--seed", str(int(args.seed)),
        "--chunk-cache", str(chunk_cache),
        "--encoder-ckpt", str(encoder_ckpt),
        "--output-dir", str(out_dir),
        "--skip-parity",
    ]
    d2_tp.main()


if __name__ == "__main__":
    main()
