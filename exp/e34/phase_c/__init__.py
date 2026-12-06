"""E34 Phase C — Cross-Dataset Reuse & Domain Geometry Ablation.

Ablates two orthogonal mechanisms on top of E34's 3-dataset unlabeled video pretraining
(21,885 train trajectories: 13,995 Chain + 6,090 Combination + 1,800 RLBench; batch 86/86/84;
initialized from E29 B_reuse Seed 42; 32,184 steps; unmodified 42.55M LocalBehaviorEncoder):

  - A (`A_multi_reuse`):       Full Cross-Dataset Reuse, No Mean Centering
  - B (`B_multi_within`):      Within-Dataset Donor Reuse only, No Mean Centering
  - C (`C_multi_noreuse`):     Reuse OFF during multi-dataset pretraining, No Mean Centering
  - D (`D_multi_domainmean`):  Full Cross-Dataset Reuse + Per-Domain Mean Centering (calibrated lambda)

Directly reuses E34 Phase B's `E34_multi_B_mean` (Full Cross-Dataset Reuse + Global Mean Centering,
lambda_mean=0.15) without retraining, plus E29 `B_reuse` (Init) and E33 `B_mean` (Chain-only) references.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from e34 import (
    E34_OUTPUT_DIR,
    E34_ROOT,
    FULL_PRETRAIN_STEPS,
    LOCAL_WINDOW_LEN,
    OP_DIM,
    Z_OP_DIM,
    e29_breuse_ckpt,
    e33_bmean_ckpt,
    e34_multi_encoder_ckpt,
)

PHASE_C_ROOT = Path(__file__).resolve().parent
PHASE_C_OUTPUT_DIR = PHASE_C_ROOT / "outputs"
PHASE_C_CALIB_DIR = PHASE_C_OUTPUT_DIR / "calibration"
PHASE_C_ENCODERS_DIR = PHASE_C_OUTPUT_DIR / "encoders"
PHASE_C_REPR_DIR = PHASE_C_OUTPUT_DIR / "repr_eval"
PHASE_C_POLICIES_DIR = PHASE_C_OUTPUT_DIR / "policies"
PHASE_C_CL_DIR = PHASE_C_OUTPUT_DIR / "closed_loop"
PHASE_C_FIGURES_DIR = PHASE_C_OUTPUT_DIR / "figures"

# Assigned Physical GPUs 0 & 1 (verified against GEMINI.md & nvidia-smi)
PHASE_C_GPU_SPECS: Dict[int, Dict[str, object]] = {
    0: {
        "uuid": "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",
        "cuda_default_idx": 5,
        "egl_id": 0,
        "name": "NVIDIA RTX A6000",
    },
    1: {
        "uuid": "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",
        "cuda_default_idx": 6,
        "egl_id": 1,
        "name": "NVIDIA RTX A6000",
    },
}

PHASE_C_GROUPS: Tuple[str, ...] = (
    "A_multi_reuse",
    "B_multi_within",
    "C_multi_noreuse",
    "D_multi_domainmean",
)

ALL_MULTI_GROUPS: Tuple[str, ...] = (
    "A_multi_reuse",
    "B_multi_within",
    "C_multi_noreuse",
    "D_multi_domainmean",
    "E34_multi_B_mean",
)


def phase_c_encoder_dir(group: str, seed: int = 42) -> Path:
    return PHASE_C_ENCODERS_DIR / group / f"seed_{int(seed)}"


def _pick_ckpt(run_dir: Path) -> Path:
    for name in ("last_ema.pt", "best.pt"):
        p = run_dir / name
        if p.is_file():
            return p
    return run_dir / "last_ema.pt"


def phase_c_encoder_ckpt(group: str, seed: int = 42) -> Path:
    if group == "E34_multi_B_mean":
        return _pick_ckpt(E34_OUTPUT_DIR / "encoders" / "E34_multi_B_mean" / f"seed_{int(seed)}")
    if group == "E33_B_mean":
        return _pick_ckpt(E34_ROOT.parent / "e33" / "outputs" / "encoders" / "B_mean" / f"seed_{int(seed)}")
    if group == "E29_B_reuse":
        return _pick_ckpt(E34_ROOT.parent / "e29" / "outputs" / "encoders" / "B_reuse" / f"seed_{int(seed)}")
    return _pick_ckpt(phase_c_encoder_dir(group, seed))


def ensure_phase_c_dirs() -> None:
    for d in (
        PHASE_C_OUTPUT_DIR,
        PHASE_C_CALIB_DIR,
        PHASE_C_ENCODERS_DIR,
        PHASE_C_REPR_DIR,
        PHASE_C_POLICIES_DIR,
        PHASE_C_CL_DIR,
        PHASE_C_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
