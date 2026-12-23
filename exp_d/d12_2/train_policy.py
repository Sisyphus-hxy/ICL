#!/usr/bin/env python3
"""D12.2 Phase 3 Downstream Policy Trainer (unmodified 37.54M D2CompactPolicy, seed=42).

Strictly reuses D12.1 / D2 main protocol (`exp_d.d2.train_policy`):
  - Only trains D12.2-NoReuse (gated with frozen D3 E0 Top-8 bg_floor=0.05) on Combination & Goal Chain.
  - 5% S5 splits (369 Combo / 700 Chain), exact validation set (`val_seed=12345`),
  - Training budget: 20,000 steps (Combo) / 32,178 steps (Chain), batch_size=256,
  - Checkpoint selection: `best_val_cross_mse10`.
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
from exp_d.d12_2 import (
    D12_2_POLICIES_DIR,
    NOREUSE_CHUNK_CACHE_ON,
    NOREUSE_ENCODER_CKPT,
    SEED,
    ensure_dirs,
)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = D12_2_POLICIES_DIR / args.benchmark / f"seed{args.seed}"
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[D12.2 Train] Skipping completed noreuse_gated/{args.benchmark}/s{args.seed} ({out_dir})", flush=True)
        return

    assert NOREUSE_CHUNK_CACHE_ON.is_file(), f"Missing gated chunk cache: {NOREUSE_CHUNK_CACHE_ON}"
    assert NOREUSE_ENCODER_CKPT.is_file(), f"Missing encoder ckpt: {NOREUSE_ENCODER_CKPT}"

    d2_tp.VARIANT_SPECS = {"d12_2_noreuse": {"label": "D12.2-NoReuse (D3 E0 Gate On)"}}
    d2_tp.variant_pretrain_dir = lambda v, s=42: NOREUSE_ENCODER_CKPT.parent
    d2_tp.variant_policy_dir = lambda v, bm, s=42: D12_2_POLICIES_DIR / bm / f"seed{s}"

    sys.argv = [
        "train_policy.py",
        "--variant",
        "d12_2_noreuse",
        "--benchmark",
        args.benchmark,
        "--seed",
        str(int(args.seed)),
        "--chunk-cache",
        str(NOREUSE_CHUNK_CACHE_ON),
        "--encoder-ckpt",
        str(NOREUSE_ENCODER_CKPT),
        "--output-dir",
        str(out_dir),
        "--skip-parity",
    ]
    d2_tp.main()


if __name__ == "__main__":
    main()
