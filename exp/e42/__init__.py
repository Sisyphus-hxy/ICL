"""E42 — Reuse-Guided Hindsight Action Transfer (Reuse-HAT) for Low-Data Closed-Loop Manipulation.

Breaks the low-action-budget closed-loop SR ceiling on LIBERO Spatial Combination (5% = 369 eps)
and LIBERO Goal Chain (5% = 700 eps) with STRICT ZERO DATA LEAKAGE:
  - Action supervision comes EXCLUSIVELY from the official 5% S5 subsets.
  - All U95 GT actions are masked to NaN upon loading (physically inaccessible).
  - Unmodified `X_Res_Vis` (156.1M) downstream policy & exact official closed-loop evaluators.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E42_ROOT = Path(__file__).resolve().parent
E42_OUTPUT_DIR = E42_ROOT / "outputs"

E42_IDM_DIR = E42_OUTPUT_DIR / "idm"
E42_PSEUDO_DIR = E42_OUTPUT_DIR / "pseudo_actions"
E42_POLICIES_DIR = E42_OUTPUT_DIR / "policies"
E42_CLOSED_LOOP_DIR = E42_OUTPUT_DIR / "closed_loop"
E42_FIGURES_DIR = E42_OUTPUT_DIR / "figures"

# Verified frozen encoder checkpoints (read-only)
ENCODER_CKPTS: Dict[str, Path] = {
    "e34_d": REPO_ROOT / "e34" / "phase_c" / "outputs" / "encoders" / "D_multi_domainmean" / "seed_42" / "last_ema.pt",
    "e34_c_noreuse": REPO_ROOT / "e34" / "phase_c" / "outputs" / "encoders" / "C_multi_noreuse" / "seed_42" / "last_ema.pt",
    "e41_group_router": REPO_ROOT / "e41" / "outputs" / "encoders" / "group_router" / "seed_42" / "last_ema.pt",
    "e41_no_reuse": REPO_ROOT / "e41" / "outputs" / "encoders" / "no_reuse" / "seed_42" / "last_ema.pt",
}

GPU_UUIDS = {
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",
}


def ensure_dirs() -> None:
    for d in (
        E42_OUTPUT_DIR,
        E42_IDM_DIR,
        E42_PSEUDO_DIR,
        E42_POLICIES_DIR,
        E42_CLOSED_LOOP_DIR,
        E42_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
