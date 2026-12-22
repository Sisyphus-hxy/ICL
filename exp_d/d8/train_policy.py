#!/usr/bin/env python3
"""D8 Downstream 37.54M Compact Policy Trainer (Q4x4, 5% S5, H=12, Uniform, unmodified Policy/Reader)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d2.train_policy as d2_tp
from exp_d.d8 import VARIANT_SPECS, ensure_dirs, variant_policy_dir, variant_pretrain_dir
from exp_d.d8.downstream_bank import D8FrozenSegmentS5Bank


def main() -> None:
    ensure_dirs()
    d2_tp.VARIANT_SPECS = VARIANT_SPECS
    d2_tp.variant_pretrain_dir = variant_pretrain_dir
    d2_tp.variant_policy_dir = variant_policy_dir
    # Swap only the S5 data bank so variable-N `(N, 32, 768)` caches load cleanly into unmodified 37.54M D2CompactPolicy
    d2_tp.D2FrozenChunkS5Bank = D8FrozenSegmentS5Bank
    d2_tp.main()


if __name__ == "__main__":
    main()
