#!/usr/bin/env python3
"""D13 LIBERO Downstream Policy Trainer (Unmodified 37.54M D2CompactPolicy, seed=42, 5% S5).

Strictly inherits D12 original downstream protocol:
  - Frozen Behavior Encoder (SINGLE shared checkpoint for both Combination & Goal Chain,
    zero per-benchmark fine-tuning of Encoder!).
  - Unmodified 37,539,051-parameter `D2CompactPolicy` (`Q4x4`, `H_pred=16`, `H_exec=12`).
  - Official 5% S5 splits (`Combination 20,000 steps`, `Goal Chain 32,178 steps`),
    identical validation seed (`12345`), uniform sampling, pure Diffusion loss.
  - Supports `d13_lam`, `d13_reuse`, optional milestones (`--milestone step_016000` for
    data-vs-compute separation), and historical baseline backfill if ever needed.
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
from exp_d.d13 import (
    ALL_FIVE_MODELS,
    BENCHMARKS,
    D13_VARIANT_SPECS,
    DEFAULT_SEED,
    HISTORICAL_BASELINES,
    ensure_dirs,
    resolve_model_artifacts,
    variant_policy_dir,
)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=ALL_FIVE_MODELS)
    p.add_argument("--benchmark", type=str, required=True, choices=BENCHMARKS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--milestone", type=str, default=None, help="Optional pretrain milestone e.g. step_016000")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    art = resolve_model_artifacts(
        args.model,
        seed=args.seed,
        milestone=(args.milestone if args.model in D13_VARIANT_SPECS else None),
    )

    if args.model in HISTORICAL_BASELINES and args.output_dir is None:
        hist_ckpt = Path(art["s42_policy"][args.benchmark])
        if hist_ckpt.is_file() and not args.overwrite:
            print(f"[D13 Policy] Reusing verified historical seed=42 policy: {hist_ckpt}", flush=True)
            return
        raise RuntimeError(
            f"Historical baseline {args.model}/{args.benchmark} missing at {hist_ckpt}; "
            "pass explicit --output-dir if intending to backfill."
        )

    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else variant_policy_dir(args.model, args.benchmark, args.seed, milestone=args.milestone)
    )
    done_marker = (out_dir / "best.pt").is_file() and (
        (out_dir / "val_gate.json").is_file() or (out_dir / "train_summary.json").is_file()
    )
    if done_marker and not args.overwrite:
        print(f"[D13 Policy] Skipping completed {args.model}/{args.benchmark}/s{args.seed} ({out_dir})", flush=True)
        return

    chunk_cache = Path(art["chunk_cache"])
    encoder_ckpt = Path(art["encoder_ckpt"])
    assert chunk_cache.is_file(), f"Missing frozen chunk cache: {chunk_cache}"
    assert encoder_ckpt.is_file(), f"Missing frozen encoder ckpt: {encoder_ckpt}"

    # Register D13 variant into unmodified D2 trainer without modifying exp_d/d2/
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
