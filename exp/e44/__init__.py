"""E44 — Dynamic Boundary Gating and Ordered Operator Slots for Pure Video Representations.

Strict pure-representation protocol (identical to E42):
  - Pretraining uses unlabeled videos only (no GT actions, no IDM/pseudo-actions, no task/layout labels).
  - Downstream policy training uses unmodified 156.1M X_Res_Vis on strict 5% S5 actions
    (369 eps Spatial Combination / 700 eps Goal Chain), stride=16.
  - Closed-loop evaluation uses e30.eval_combination_cl (seed_base=2000) and
    e21.eval_closed_loop (seed_base=1000).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_EXP = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_EXP.parent
E44_ROOT = Path(__file__).resolve().parent
E44_OUTPUT_DIR = E44_ROOT / "outputs"

E44_ENCODERS_DIR = E44_OUTPUT_DIR / "encoders"
E44_AUDIT_DIR = E44_OUTPUT_DIR / "audit"
E44_POLICIES_DIR = E44_OUTPUT_DIR / "policies_pure5"
E44_CLOSED_LOOP_DIR = E44_OUTPUT_DIR / "closed_loop_pure5"
E44_FIGURES_DIR = E44_OUTPUT_DIR / "figures"

BASE_ENCODER_CKPTS: Dict[str, Path] = {
    "e34_d": REPO_EXP / "e34/phase_c/outputs/encoders/D_multi_domainmean/seed_42/last_ema.pt",
    "rel_reuse_v2": REPO_EXP / "e42/outputs/encoders/rel_reuse_v2/seed_42/last_ema.pt",
    "wholevid_noreuse_v2": REPO_EXP / "e42/outputs/encoders/wholevid_noreuse_v2/seed_42/last_ema.pt",
    "wholevid_relreuse_v1": REPO_EXP / "e42/outputs/encoders/wholevid_relreuse/seed_42/last_ema.pt",
    "wholevid_relreuse_v3": REPO_EXP / "e42/outputs/encoders/wholevid_relreuse_v3_h5/seed_42/last_ema.pt",
}


def ensure_dirs() -> None:
    for d in (
        E44_OUTPUT_DIR,
        E44_ENCODERS_DIR,
        E44_AUDIT_DIR,
        E44_POLICIES_DIR,
        E44_CLOSED_LOOP_DIR,
        E44_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
