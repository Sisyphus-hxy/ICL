"""E43 — Symmetric Cross-Demo Exchange & Conditional Prefix Erasure for Pure Video Representations.

Strict Pure-Representation Protocol:
  - Pretraining uses unlabeled videos ONLY (zero GT actions, zero IDM/pseudo-actions, zero task/layout labels).
  - Downstream policy training & evaluation remain bit-identical to E42:
      * Unmodified 156.1M X_Res_Vis
      * Strict 5% S5 action supervision (369 eps Combination; 700 eps Goal Chain), stride=16
      * Official MuJoCo harnesses (e30.eval_combination_cl seed_base=2000; e21.eval_closed_loop seed_base=1000)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E43_ROOT = Path(__file__).resolve().parent
E43_OUTPUT_DIR = E43_ROOT / "outputs"

E43_AUDIT_DIR = E43_OUTPUT_DIR / "audit"
E43_ENCODERS_DIR = E43_OUTPUT_DIR / "encoders"
E43_POLICIES_DIR = E43_OUTPUT_DIR / "policies_pure5"
E43_CLOSED_LOOP_DIR = E43_OUTPUT_DIR / "closed_loop_pure5"
E43_FIGURES_DIR = E43_OUTPUT_DIR / "figures"
E43_LOGS_DIR = E43_OUTPUT_DIR / "logs"

# Existing read-only E34/E42 encoder checkpoints for Phase 0 audit & initialization
BASE_ENCODER_CKPTS: Dict[str, Path] = {
    "e34_d": REPO_ROOT / "e34" / "phase_c" / "outputs" / "encoders" / "D_multi_domainmean" / "seed_42" / "last_ema.pt",
    "rel_reuse_v2": REPO_ROOT / "e42" / "outputs" / "encoders" / "rel_reuse_v2" / "seed_42" / "last_ema.pt",
    "wholevid_noreuse_w4": REPO_ROOT / "e42" / "outputs" / "encoders" / "wholevid_noreuse" / "seed_42" / "last_ema.pt",
    "wholevid_noreuse_v2_w6": REPO_ROOT / "e42" / "outputs" / "encoders" / "wholevid_noreuse_v2" / "seed_42" / "last_ema.pt",
    "wholevid_relreuse_v1": REPO_ROOT / "e42" / "outputs" / "encoders" / "wholevid_relreuse" / "seed_42" / "last_ema.pt",
    "wholevid_relreuse_v3": REPO_ROOT / "e42" / "outputs" / "encoders" / "wholevid_relreuse_v3_h5" / "seed_42" / "last_ema.pt",
}

GPU4_UUID = "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
GPU4_EGL_ID = 4


def ensure_dirs() -> None:
    for d in (
        E43_OUTPUT_DIR,
        E43_AUDIT_DIR,
        E43_ENCODERS_DIR,
        E43_POLICIES_DIR,
        E43_CLOSED_LOOP_DIR,
        E43_FIGURES_DIR,
        E43_LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
