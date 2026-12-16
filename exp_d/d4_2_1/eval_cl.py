#!/usr/bin/env python3
"""D4.2.1 MuJoCo Closed-Loop Evaluation Harness (Combination Unseen-10 & Goal Chain, N=1,000)."""

from __future__ import annotations

import argparse
import fcntl
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d4_2.eval_cl as d42_ec
from exp_d.d4_2_1 import (
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def main() -> None:
    ensure_dirs()
    pre_p = argparse.ArgumentParser(add_help=False)
    pre_p.add_argument("--role", type=str, default=None)
    pre_p.add_argument("--variant", type=str, default=None)
    pre_p.add_argument("--benchmark", type=str, default=None)
    pre_p.add_argument("--seed", type=int, default=42)
    pre_args, _ = pre_p.parse_known_args()

    lock_fp = None
    if pre_args.role == "eval" and pre_args.variant and pre_args.benchmark:
        pol_dir = variant_policy_dir(pre_args.variant, pre_args.benchmark, pre_args.seed)
        if not ((pol_dir / "best.pt").is_file() and (pol_dir / "metrics.json").is_file()):
            print(
                f"[D4.2.1 eval_cl] Policy {pre_args.variant}/{pre_args.benchmark}/seed{pre_args.seed} "
                f"is not finalized yet (best.pt + metrics.json required); skipping.",
                flush=True,
            )
            return
        out_dir = variant_eval_dir(pre_args.variant, pre_args.benchmark, pre_args.seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        lock_fp = open(out_dir / ".eval.lock", "w")
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                f"[D4.2.1 eval_cl] {pre_args.variant}/{pre_args.benchmark}/seed{pre_args.seed} "
                f"is actively locked by another GPU worker; skipping.",
                flush=True,
            )
            lock_fp.close()
            return
        if all((out_dir / proto / "summary.json").is_file() for proto in ("default", "shifted", "counterfactual", "no_demo")):
            print(
                f"[D4.2.1 eval_cl] {pre_args.variant}/{pre_args.benchmark}/seed{pre_args.seed} "
                f"already completed (all 4 protocol summaries exist); skipping.",
                flush=True,
            )
            lock_fp.close()
            return

    d42_ec.VARIANT_SPECS = VARIANT_SPECS
    d42_ec.variant_pretrain_dir = variant_pretrain_dir
    d42_ec.variant_policy_dir = variant_policy_dir
    d42_ec.variant_eval_dir = variant_eval_dir
    # Ensure server subprocess invokes THIS wrapper so VARIANT_SPECS & paths stay patched!
    d42_ec.__file__ = str(Path(__file__).resolve())
    try:
        d42_ec.main()
    finally:
        if lock_fp is not None:
            lock_fp.close()


if __name__ == "__main__":
    main()
