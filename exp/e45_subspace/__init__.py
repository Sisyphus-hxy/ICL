"""E45 — Subspace-Decoupled Cross-Demo Reuse & Unconditional Prefix Orthogonality on Residual WholeVid.

Isolated in `exp/e45_subspace` (forked from `exp/e42`, reusing `exp/e43/audit_leakage_e43.py`
and boundary-gate helpers from git-tracked `exp/e44`).

Protocol:
  - Single seed (`seed=42`), no multi-seed sweeps, no vision backbone re-extraction.
  - Pretraining uses unlabeled videos only (3 datasets, 21,885 train eps; zero actions,
    zero task/layout labels).
  - Residual `WholeVidBehaviorEncoder` (`z_op = z_op_loc + T_traj(...)`, zero-initialized
    residual output, `z_ctx` untouched).
  - Downstream policy training & evaluation identical to E42/E43: unmodified 156.1M
    `X_Res_Vis`, strict 5% `S5` split (`369` Combination / `700` Goal Chain), `stride=16`,
    `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`)
    over `N=1,000` aligned `default + shifted` episodes + `counterfactual` + `no_demo`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_EXP = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_EXP.parent
E45_ROOT = Path(__file__).resolve().parent
E45_OUTPUT_DIR = E45_ROOT / "outputs"

E45_ENCODERS_DIR = E45_OUTPUT_DIR / "encoders"
E45_AUDIT_DIR = E45_OUTPUT_DIR / "audit"
E45_POLICIES_DIR = E45_OUTPUT_DIR / "policies_pure5"
E45_CLOSED_LOOP_DIR = E45_OUTPUT_DIR / "closed_loop_pure5"
E45_LOGS_DIR = E45_OUTPUT_DIR / "logs"


def resolve_local_base_ckpt(key: str) -> Path:
    """Resolve frozen 16-frame local base checkpoint on the active machine.

    For `rel_reuse_v2`, checks the original E42 path first; if absent on this host,
    falls back to `e43/outputs/encoders/ctrl_singlevid_ci/seed_42/last_ema.pt`, which
    stores the exact frozen `Rel-Reuse-v2` `local_encoder` state_dict (`enable_top_lora=False`).
    """
    if key == "e34_d":
        p = REPO_EXP / "e34/phase_c/outputs/encoders/D_multi_domainmean/seed_42/last_ema.pt"
        if not p.is_file():
            raise FileNotFoundError(f"Missing E34-D local base checkpoint: {p}")
        return p
    if key == "rel_reuse_v2":
        direct = REPO_EXP / "e42/outputs/encoders/rel_reuse_v2/seed_42/last_ema.pt"
        if direct.is_file():
            return direct
        fallback = REPO_EXP / "e43/outputs/encoders/ctrl_singlevid_ci/seed_42/last_ema.pt"
        if fallback.is_file():
            return fallback
        raise FileNotFoundError(f"Missing Rel-Reuse-v2 local base checkpoint: {direct} or {fallback}")
    raise KeyError(f"Unknown local base key: {key!r}")


REF_CL_DIRS: Dict[str, Dict[str, Path]] = {
    "combination": {
        "E34-D": REPO_EXP / "e34/phase_c/outputs/closed_loop/combination/eval/D_multi_domainmean/seed_42",
        "E42 WholeVid-RelReuse v1 (W=4)": REPO_EXP / "e42/outputs/closed_loop_pure5/combination_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3 (W=6)": REPO_EXP / "e42/outputs/closed_loop_pure5/combination_wholevid_relreuse_v3_h5_vanilla5",
        "E43-Ctrl-SingleVidCI": REPO_EXP / "e43/outputs/closed_loop_pure5/combination_ctrl_singlevid_ci",
    },
    "chain": {
        "E34-D": REPO_EXP / "e34/phase_c/outputs/closed_loop/chain/eval/D_multi_domainmean/seed_42",
        "E42 WholeVid-RelReuse v1 (W=4)": REPO_EXP / "e42/outputs/closed_loop_pure5/chain_wholevid_relreuse_vanilla5",
        "E42 WholeVid-RelReuse v3 (W=6)": REPO_EXP / "e42/outputs/closed_loop_pure5/chain_wholevid_relreuse_v3_h5_vanilla5",
        "E43-Ctrl-SingleVidCI": REPO_EXP / "e43/outputs/closed_loop_pure5/chain_ctrl_singlevid_ci",
    },
}

E43_AUDIT_DIR = REPO_EXP / "e43/outputs/audit"


def ensure_dirs() -> None:
    for d in (
        E45_OUTPUT_DIR,
        E45_ENCODERS_DIR,
        E45_AUDIT_DIR,
        E45_POLICIES_DIR,
        E45_CLOSED_LOOP_DIR,
        E45_LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
