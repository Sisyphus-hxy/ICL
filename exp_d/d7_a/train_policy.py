#!/usr/bin/env python3
"""D7.A Downstream 37.54M Compact Policy Trainer (Q4x4, 5% S5, H=12, Uniform; zero policy changes)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d2.train_policy as d2_tp
from exp_d.d7_a import VARIANT_SPECS, ensure_dirs, variant_policy_dir, variant_pretrain_dir


def main() -> None:
    ensure_dirs()
    d2_tp.VARIANT_SPECS = VARIANT_SPECS
    d2_tp.variant_pretrain_dir = variant_pretrain_dir
    d2_tp.variant_policy_dir = variant_policy_dir
    d2_tp.main()


if __name__ == "__main__":
    main()
