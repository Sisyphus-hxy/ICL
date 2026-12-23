#!/usr/bin/env python3
"""D12.1 Phase 2 Downstream Policy Trainer (unmodified 37.54M D2CompactPolicy, seed=42).

Strictly reuses D12 / D2 main protocol (`exp_d.d2.train_policy`):
  - 5% S5 splits (369 Combo / 700 Chain), exact validation set (`val_seed=12345`),
  - Training budget: 20,000 steps (Combo) / 32,178 steps (Chain), batch_size=256,
  - Checkpoint selection: `best_val_cross_mse10`,
  - Refuses to train/overwrite historical Arms A/D.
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
from exp_d.d12_1 import ARM_SPECS, NEW_ARMS, SEED, ensure_dirs


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=str, required=True, choices=NEW_ARMS)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    spec = ARM_SPECS[args.arm]
    out_dir = Path(spec["policy"][args.benchmark]).parent
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[D12.1 Train] Skipping completed {args.arm}/{args.benchmark}/s{args.seed} ({out_dir})", flush=True)
        return

    chunk_cache = Path(spec["chunk_cache"])
    encoder_ckpt = Path(spec["encoder_ckpt"])
    assert chunk_cache.is_file(), f"Missing frozen chunk cache: {chunk_cache}"
    assert encoder_ckpt.is_file(), f"Missing frozen encoder ckpt: {encoder_ckpt}"

    d2_tp.VARIANT_SPECS = {k: {"label": v["label"]} for k, v in ARM_SPECS.items()}
    d2_tp.variant_pretrain_dir = lambda v, s=42: Path(ARM_SPECS[v]["encoder_ckpt"]).parent
    d2_tp.variant_policy_dir = lambda v, bm, s=42: Path(ARM_SPECS[v]["policy"][bm]).parent

    sys.argv = [
        "train_policy.py",
        "--variant",
        args.arm,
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
