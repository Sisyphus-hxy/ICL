#!/usr/bin/env python3
"""D12 Phase 1 Multi-Seed Downstream Policy Trainer (unmodified 37.54M D2CompactPolicy).

Reuses frozen seed=42 Encoder checkpoints & chunk caches, strictly fixing 5% S5 splits,
validation order/noise (`val_seed=12345`), training budget (20K Combo / 32,178 Chain),
and checkpoint selection (`best_val_cross_mse10`), varying ONLY downstream policy init,
training batch sampling, and training RNG via `--seed`.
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
from exp_d.d12 import (
    ALL_MODELS,
    MODEL_SPECS,
    ensure_dirs,
    phase1_policy_dir,
)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=ALL_MODELS)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    assert int(args.seed) != 42 or args.output_dir is not None, (
        "Refusing to overwrite historical seed=42 policy directory; pass --output-dir if deliberate."
    )
    out_dir = args.output_dir if args.output_dir is not None else phase1_policy_dir(args.model, args.benchmark, args.seed)
    done_marker = (out_dir / "best.pt").is_file() and (
        (out_dir / "val_gate.json").is_file() or (out_dir / "train_summary.json").is_file()
    )
    if done_marker and not args.overwrite:
        print(f"[D12 Train] Skipping completed {args.model}/{args.benchmark}/seed{args.seed} ({out_dir})", flush=True)
        return

    if args.model == "raw_125hz":
        # Reuse D5.2's exact base_1_25hz trainer with 100% identical defaults to seed=42
        import exp_d.d5_2.run_dense_5hz as d52_dense

        sys.argv = [
            "run_dense_5hz.py",
            "--role",
            "train",
            "--arm",
            "base_1_25hz",
            "--benchmark",
            args.benchmark,
            "--seed",
            str(int(args.seed)),
            "--out-dir",
            str(out_dir),
        ]
        if args.overwrite:
            sys.argv.append("--overwrite")
        d52_dense.main()
        return

    spec = MODEL_SPECS[args.model]
    chunk_cache = Path(spec["chunk_cache"])
    encoder_ckpt = Path(spec["encoder_ckpt"])
    assert chunk_cache.is_file(), f"Missing frozen chunk cache: {chunk_cache}"
    assert encoder_ckpt.is_file(), f"Missing frozen encoder ckpt: {encoder_ckpt}"

    # Register D12 model key into d2.train_policy and invoke unmodified D2 trainer
    d2_tp.VARIANT_SPECS = {k: v for k, v in MODEL_SPECS.items() if k != "raw_125hz"}
    d2_tp.variant_pretrain_dir = lambda v, s=42: Path(MODEL_SPECS[v]["encoder_ckpt"]).parent
    d2_tp.variant_policy_dir = lambda v, bm, s: phase1_policy_dir(v, bm, s)

    sys.argv = [
        "train_policy.py",
        "--variant",
        args.model,
        "--benchmark",
        args.benchmark,
        "--seed",
        str(int(args.seed)),
        "--chunk-cache",
        str(chunk_cache),
        "--encoder-ckpt",
        str(encoder_ckpt),
        "--output-dir",
        str(out_dir),
        "--skip-parity",
    ]
    d2_tp.main()


if __name__ == "__main__":
    main()
