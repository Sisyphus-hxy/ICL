"""E44 Minimal Experiment — Cross-Demo Algebraic Operators with TC-SIGReg (`e44_xalam`).

Isolated in `exp/e44_xalam` to preserve the git-tracked `exp/e44` (Dynamic Boundary Gating)
experiment while implementing the full XALAM architecture, pretraining, offline algebraic gate,
E43 leakage audit, unmodified 156.1M X_Res_Vis S5 downstream policy training, and official
MuJoCo closed-loop evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E44_XALAM_ROOT = Path(__file__).resolve().parent
E44_OUTPUT_DIR = E44_XALAM_ROOT / "outputs"

E44_ENCODERS_DIR = E44_OUTPUT_DIR / "encoders"
E44_AUDIT_DIR = E44_OUTPUT_DIR / "audit"
E44_POLICIES_DIR = E44_OUTPUT_DIR / "policies_pure5"
E44_CLOSED_LOOP_DIR = E44_OUTPUT_DIR / "closed_loop_pure5"
E44_LOGS_DIR = E44_OUTPUT_DIR / "logs"

E34_D_CKPT = (
    REPO_ROOT
    / "e34"
    / "phase_c"
    / "outputs"
    / "encoders"
    / "D_multi_domainmean"
    / "seed_42"
    / "last_ema.pt"
)

E43_CTRL_CKPT = (
    REPO_ROOT
    / "e43"
    / "outputs"
    / "encoders"
    / "ctrl_singlevid_ci"
    / "seed_42"
    / "last_ema.pt"
)

REF_CL_DIRS: Dict[str, Dict[str, Path]] = {
    "combination": {
        "E34-D": REPO_ROOT / "e34/phase_c/outputs/closed_loop/combination/eval/D_multi_domainmean/seed_42",
        "E42 WholeVid-RelReuse v1": REPO_ROOT / "e42/outputs/closed_loop_pure5/combination_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3": REPO_ROOT / "e42/outputs/closed_loop_pure5/combination_wholevid_relreuse_v3_h5_vanilla5",
        "E43-Ctrl-SingleVidCI": REPO_ROOT / "e43/outputs/closed_loop_pure5/combination_ctrl_singlevid_ci",
    },
    "chain": {
        "E34-D": REPO_ROOT / "e34/phase_c/outputs/closed_loop/chain/eval/D_multi_domainmean/seed_42",
        "E42 WholeVid-RelReuse v1": REPO_ROOT / "e42/outputs/closed_loop_pure5/chain_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3": REPO_ROOT / "e42/outputs/closed_loop_pure5/chain_wholevid_relreuse_v3_h5_vanilla5",
        "E43-Ctrl-SingleVidCI": REPO_ROOT / "e43/outputs/closed_loop_pure5/chain_ctrl_singlevid_ci",
    },
}


def ensure_dirs() -> None:
    for d in (
        E44_OUTPUT_DIR,
        E44_ENCODERS_DIR,
        E44_AUDIT_DIR,
        E44_POLICIES_DIR,
        E44_CLOSED_LOOP_DIR,
        E44_LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
