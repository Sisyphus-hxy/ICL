"""E46 — Guillotine-Projected Cross-Demo Reuse & Full-Space Prefix Orthogonality at Unified Horizon (W=4, H=3).

Isolated in `exp/e46_guillotine` (forked from `exp/e42`, reusing `exp/e43/audit_leakage_e43.py`).

Protocol:
  - Single seed (`seed=42`), no multi-seed sweeps, no vision backbone re-extraction.
  - Pretraining uses unlabeled videos only (3 datasets, 21,885 train eps; zero actions,
    zero task/layout labels).
  - Exported `WholeVidBehaviorEncoder` has identical architecture, parameter count, and
    `(M, 16, 2, 768) -> (M, 4, 768)` interface to E42 (`z_op = z_op_loc + T_traj(...)`,
    zero-init residual, `z_ctx` untouched). Throwaway nonlinear projector `g_phi` is
    discarded at export (zero extra inference parameters).
  - Downstream policy training & evaluation identical to E42/E43/E45: unmodified 156.1M
    `X_Res_Vis`, strict 5% `S5` split (`369` Combination / `700` Goal Chain), `stride=16`,
    `e30.eval_combination_cl` (`seed_base=2000`) and `e21.eval_closed_loop` (`seed_base=1000`)
    over `N=1,000` aligned `default + shifted` episodes + `counterfactual` + `no_demo`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

REPO_EXP = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_EXP.parent
E46_ROOT = Path(__file__).resolve().parent
E46_OUTPUT_DIR = E46_ROOT / "outputs"

E46_ENCODERS_DIR = E46_OUTPUT_DIR / "encoders"
E46_AUDIT_DIR = E46_OUTPUT_DIR / "audit"
E46_POLICIES_DIR = E46_OUTPUT_DIR / "policies_pure5"
E46_CLOSED_LOOP_DIR = E46_OUTPUT_DIR / "closed_loop_pure5"
E46_LOGS_DIR = E46_OUTPUT_DIR / "logs"

# Updated E46 Hard Compute Gate thresholds
GATE_ERANK_MIN = 90.0
GATE_PICK_AT1_MIN = 95.0
GATE_CIRCE_TRANS_MAX = 0.32


def resolve_local_base_ckpt(key: str) -> Path:
    """Resolve frozen 16-frame local base checkpoint on the active workspace.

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
        "E43-Ctrl-SingleVidCI (W=6)": REPO_EXP / "e43/outputs/closed_loop_pure5/combination_ctrl_singlevid_ci",
        "e45_ctrl_e34d_singlevid": REPO_EXP / "e45_subspace/outputs/closed_loop_pure5/combination_e45_ctrl_e34d_singlevid",
        "e45_subspace_w4": REPO_EXP / "e45_subspace/outputs/closed_loop_pure5/combination_e45_subspace_w4",
    },
    "chain": {
        "E34-D": REPO_EXP / "e34/phase_c/outputs/closed_loop/chain/eval/D_multi_domainmean/seed_42",
        "E42 WholeVid-RelReuse v1 (W=4)": REPO_EXP / "e42/outputs/closed_loop_pure5/chain_wholevid_relreuse_vanilla5",
        "E43-Ctrl-SingleVidCI (W=6)": REPO_EXP / "e43/outputs/closed_loop_pure5/chain_ctrl_singlevid_ci",
        "e45_ctrl_e34d_singlevid": REPO_EXP / "e45_subspace/outputs/closed_loop_pure5/chain_e45_ctrl_e34d_singlevid",
        "e45_subspace_w4": REPO_EXP / "e45_subspace/outputs/closed_loop_pure5/chain_e45_subspace_w4",
    },
}

E43_AUDIT_DIR = REPO_EXP / "e43/outputs/audit"
E45_AUDIT_DIR = REPO_EXP / "e45_subspace/outputs/audit"
E45_POLICIES_DIR = REPO_EXP / "e45_subspace/outputs/policies_pure5"


def ensure_dirs() -> None:
    for d in (
        E46_OUTPUT_DIR,
        E46_ENCODERS_DIR,
        E46_AUDIT_DIR,
        E46_POLICIES_DIR,
        E46_CLOSED_LOOP_DIR,
        E46_LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
