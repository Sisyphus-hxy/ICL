#!/usr/bin/env python3
"""D4.2.1 Downstream 37.54M Compact Policy Trainer (5% S5, strictly unmodified D2 Policy/Reader)."""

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

import exp_d.d2.train_policy as d2_tp
from exp_d.d4_2_1 import VARIANT_SPECS, ensure_dirs, variant_policy_dir, variant_pretrain_dir


def main() -> None:
    ensure_dirs()
    pre_p = argparse.ArgumentParser(add_help=False)
    pre_p.add_argument("--variant", type=str, default=None)
    pre_p.add_argument("--benchmark", type=str, default=None)
    pre_p.add_argument("--seed", type=int, default=42)
    pre_args, _ = pre_p.parse_known_args()

    lock_fp = None
    if pre_args.variant and pre_args.benchmark:
        out_dir = variant_policy_dir(pre_args.variant, pre_args.benchmark, pre_args.seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        lock_fp = open(out_dir / ".train.lock", "w")
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                f"[D4.2.1 train_policy] {pre_args.variant}/{pre_args.benchmark}/seed{pre_args.seed} "
                f"is actively locked by another GPU worker; skipping.",
                flush=True,
            )
            lock_fp.close()
            return
        if (out_dir / ".remote_running").is_file():
            print(
                f"[D4.2.1 train_policy] {pre_args.variant}/{pre_args.benchmark}/seed{pre_args.seed} "
                f"is actively running on remote Colab (.remote_running present); skipping.",
                flush=True,
            )
            lock_fp.close()
            return
        if (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
            print(
                f"[D4.2.1 train_policy] {pre_args.variant}/{pre_args.benchmark}/seed{pre_args.seed} "
                f"already completed (best.pt + metrics.json exist); skipping.",
                flush=True,
            )
            lock_fp.close()
            return

    d2_tp.VARIANT_SPECS = VARIANT_SPECS
    d2_tp.variant_pretrain_dir = variant_pretrain_dir
    d2_tp.variant_policy_dir = variant_policy_dir
    try:
        d2_tp.main()
    finally:
        if lock_fp is not None:
            lock_fp.close()


if __name__ == "__main__":
    main()
