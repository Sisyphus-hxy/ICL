"""E33 — Behavioral Latent Geometry Regularization.

Investigates three global geometric regularizers applied strictly to `z_op` (4x384=1536D)
on top of the exact E29 `B_reuse` baseline (42.55M LocalBehaviorEncoder, Cross-Demo Reuse
with lambda_reuse=0.25, Op/Res split, frozen CLIP cache, identical init & data stream):

  - Group A (`B_reuse` / `A_reuse`): Original E29 `B_reuse` (no added geometry reg)
  - Group B (`B_mean`)             : `B_reuse` + Mean Centering (`||mean(z_op_norm)||^2`)
  - Group C (`C_unif`)             : `B_reuse` + Hyperspherical Uniformity (`log E[exp(-t ||z_i-z_j||^2)]`)
  - Group D (`D_vicreg`)           : `B_reuse` + Full-1536D VICReg Variance / Covariance Regularization

E29 `A_base` (Reuse OFF) and `B_reuse` (Reuse ON) checkpoints (seeds 42/101/202) are reused
directly as baselines/references. Regularization weights are calibrated via gradient-scale
auditing and selected strictly on the independent calibration split `S5_cal_val` (zero
`val_v100` or `libero_unseen` leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from e29 import (
    CV_GEO_CCA_CKPT,
    DEFAULT_DENSE_CACHE_DIR,
    DEFAULT_SEEDS,
    E5_CACHE_DIR,
    E29_ENCODERS_DIR,
    FULL_PRETRAIN_STEPS,
    MOTION_CACHE_DIR,
    OP_DIM,
    Z_OP_DIM,
)
from e32 import (
    E32_CACHE_DIR,
    E32_EMB_DIR,
    E32_METRICS_DIR,
    E32_PAIRS_DIR,
)

EXP_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = EXP_ROOT.parent
E33_ROOT = Path(__file__).resolve().parent
E33_OUTPUTS = E33_ROOT / "outputs"
E33_AUDIT_DIR = E33_OUTPUTS / "audit"
E33_ENCODERS_DIR = E33_OUTPUTS / "encoders"
E33_EMB_DIR = E33_OUTPUTS / "embeddings"
E33_METRICS_DIR = E33_OUTPUTS / "metrics"
E33_FIGURES_DIR = E33_OUTPUTS / "figures"

SEEDS: Tuple[int, ...] = DEFAULT_SEEDS  # (42, 101, 202)
REPRS: Tuple[str, ...] = ("z_op", "z_full", "z_res")


@dataclass(frozen=True)
class E33GroupSpec:
    key: str
    short_label: str
    display_name: str
    reg_type: str  # "none_base", "none", "mean_centering", "uniformity", "vicreg"
    use_reuse: bool
    is_e29_ref: bool


GROUP_SPECS: Dict[str, E33GroupSpec] = {
    "A_base": E33GroupSpec(
        key="A_base",
        short_label="Ref (A_base)",
        display_name="Ref: E29 A_base (Reuse OFF)",
        reg_type="none_base",
        use_reuse=False,
        is_e29_ref=True,
    ),
    "B_reuse": E33GroupSpec(
        key="B_reuse",
        short_label="A (B_reuse)",
        display_name="Group A: Original B_reuse",
        reg_type="none",
        use_reuse=True,
        is_e29_ref=True,
    ),
    "B_mean": E33GroupSpec(
        key="B_mean",
        short_label="B (+Mean)",
        display_name="Group B: B_reuse + Mean Centering",
        reg_type="mean_centering",
        use_reuse=True,
        is_e29_ref=False,
    ),
    "C_unif": E33GroupSpec(
        key="C_unif",
        short_label="C (+Unif)",
        display_name="Group C: B_reuse + Uniformity",
        reg_type="uniformity",
        use_reuse=True,
        is_e29_ref=False,
    ),
    "D_vicreg": E33GroupSpec(
        key="D_vicreg",
        short_label="D (+VICReg)",
        display_name="Group D: B_reuse + VICReg",
        reg_type="vicreg",
        use_reuse=True,
        is_e29_ref=False,
    ),
}

# Ordered groups for tables and plots
ALL_GROUPS: Tuple[str, ...] = ("A_base", "B_reuse", "B_mean", "C_unif", "D_vicreg")
TRAIN_GROUPS: Tuple[str, ...] = ("B_mean", "C_unif", "D_vicreg")
MAIN_GROUPS: Tuple[str, ...] = ("B_reuse", "B_mean", "C_unif", "D_vicreg")


def encoder_run_dir(group_key: str, seed: int) -> Path:
    spec = GROUP_SPECS[group_key]
    if spec.is_e29_ref:
        return E29_ENCODERS_DIR / group_key / f"seed_{int(seed)}"
    return E33_ENCODERS_DIR / group_key / f"seed_{int(seed)}"


def ckpt_path(group_key: str, seed: int) -> Path:
    p = encoder_run_dir(group_key, seed) / "last_ema.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {group_key}/seed_{seed}: {p}")
    return p


def embedding_path(group_key: str, seed: int) -> Path:
    spec = GROUP_SPECS[group_key]
    if spec.is_e29_ref:
        return E32_EMB_DIR / f"{group_key}_seed_{int(seed)}.pt"
    return E33_EMB_DIR / f"{group_key}_seed_{int(seed)}.pt"


def ensure_dirs() -> None:
    for d in (
        E33_AUDIT_DIR,
        E33_ENCODERS_DIR,
        E33_EMB_DIR,
        E33_METRICS_DIR,
        E33_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


__all__ = [
    "ALL_GROUPS",
    "CV_GEO_CCA_CKPT",
    "DEFAULT_DENSE_CACHE_DIR",
    "E5_CACHE_DIR",
    "E29_ENCODERS_DIR",
    "E32_CACHE_DIR",
    "E32_EMB_DIR",
    "E32_METRICS_DIR",
    "E32_PAIRS_DIR",
    "E33_AUDIT_DIR",
    "E33_EMB_DIR",
    "E33_ENCODERS_DIR",
    "E33_FIGURES_DIR",
    "E33_METRICS_DIR",
    "E33_OUTPUTS",
    "E33_ROOT",
    "EXP_ROOT",
    "FULL_PRETRAIN_STEPS",
    "GROUP_SPECS",
    "MAIN_GROUPS",
    "MOTION_CACHE_DIR",
    "OP_DIM",
    "REPRS",
    "SEEDS",
    "TRAIN_GROUPS",
    "WORKSPACE_ROOT",
    "Z_OP_DIM",
    "ckpt_path",
    "embedding_path",
    "encoder_run_dir",
    "ensure_dirs",
]
