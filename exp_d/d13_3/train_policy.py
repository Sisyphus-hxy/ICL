#!/usr/bin/env python3
"""D13.3 Phase 3 — LIBERO Downstream Policy Trainer (Unmodified 37.54M D2CompactPolicy, 5% S5, seed=42)."""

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
from exp_d.d13_3 import (
    BENCHMARKS,
    DEFAULT_SEED,
    VARIANT_KEY,
    d13_3_policy_dir,
    ensure_dirs,
    resolve_model_artifacts,
)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=BENCHMARKS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    art = resolve_model_artifacts(VARIANT_KEY, seed=args.seed)
    out_dir = args.output_dir or d13_3_policy_dir(args.benchmark, args.seed)
    done_marker = (out_dir / "best.pt").is_file() and (
        (out_dir / "val_gate.json").is_file() or (out_dir / "train_summary.json").is_file()
    )
    if done_marker and not args.overwrite:
        print(f"[D13.3 Policy] Skipping completed {VARIANT_KEY}/{args.benchmark}/s{args.seed} ({out_dir})", flush=True)
        return

    chunk_cache = Path(art["chunk_cache"])
    encoder_ckpt = Path(art["encoder_ckpt"])
    assert chunk_cache.is_file(), f"Missing frozen chunk cache: {chunk_cache}"
    assert encoder_ckpt.is_file(), f"Missing frozen encoder ckpt: {encoder_ckpt}"

    d2_tp.VARIANT_SPECS = {VARIANT_KEY: art}
    d2_tp.variant_pretrain_dir = lambda v, s=42: encoder_ckpt.parent
    d2_tp.variant_policy_dir = lambda v, bm, s: out_dir

    sys.argv = [
        "train_policy.py",
        "--variant", VARIANT_KEY,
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
