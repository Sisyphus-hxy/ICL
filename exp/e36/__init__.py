"""E36 — LAM Warm-start -> Reuse-Dominant.

Three-stage continuous pretraining (32,184 steps, Seed 42, random init, no Global Mean Centering):
  - Stage 1 (0 - 4,000):      LAM Bootstrap: L = L_LAM + 0.25 * L_CVGeo (Reuse/Routing/Cycle/Equiv OFF)
  - Stage 2 (4,000 - 6,000):  Transition:    w_lam: 1.0 -> 0.0, w_reuse: 0.25 -> 1.0 (full L_reuse w/ self=0.50), w_cvgeo = 0.25
  - Stage 3 (6,000 - 32,184): Reuse-Dominant: L = 0.25 * L_CVGeo + 1.0 * L_reuse (LAM OFF, self_weight=0.0, zero single-video future prediction)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E36_ROOT = Path(__file__).resolve().parent
E36_OUTPUT_DIR = E36_ROOT / "outputs"

E36_ENCODERS_DIR = E36_OUTPUT_DIR / "encoders"
E36_REPR_DIR = E36_OUTPUT_DIR / "repr_eval"
E36_DONOR_DIR = E36_OUTPUT_DIR / "donor_necessity"
E36_POLICIES_DIR = E36_OUTPUT_DIR / "policies"
E36_CLOSED_LOOP_DIR = E36_OUTPUT_DIR / "closed_loop"
E36_FIGURES_DIR = E36_OUTPUT_DIR / "figures"

# Architecture & training constants (exact match to E29/E30/E34/E35)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
BEHAVIOR_STRIDE = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536
FULL_PRETRAIN_STEPS = 32184

STAGE1_END = 4000
STAGE2_END = 6000

RUN_NAME = "e36_lam_warm_reuse_dom"

# Physical GPUs 0 & 1 (NVIDIA RTX A6000, verified against GEMINI.md)
GPU0_SPEC: Dict[str, object] = {
    "physical_idx": 0,
    "uuid": "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",
    "cuda_default_idx": 5,
    "egl_id": 0,
    "name": "NVIDIA RTX A6000",
}

GPU1_SPEC: Dict[str, object] = {
    "physical_idx": 1,
    "uuid": "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",
    "cuda_default_idx": 6,
    "egl_id": 1,
    "name": "NVIDIA RTX A6000",
}


def _resolve_python(env_var: str, candidates: Tuple[Path, ...]) -> Path:
    override = os.environ.get(env_var)
    if override:
        return Path(override)
    for c in candidates:
        if c.is_file():
            return c
    return Path(sys.executable)


TRAIN_PYTHON = _resolve_python(
    "E36_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)


def encoder_dir(seed: int = 42) -> Path:
    return E36_ENCODERS_DIR / RUN_NAME / f"seed_{int(seed)}"


def encoder_ckpt(seed: int = 42) -> Path:
    return encoder_dir(seed) / "last_ema.pt"


def policy_dir(benchmark: str, seed: int = 42) -> Path:
    return E36_POLICIES_DIR / str(benchmark) / RUN_NAME / f"seed_{int(seed)}"


def ensure_dirs() -> None:
    for d in (
        E36_OUTPUT_DIR,
        E36_ENCODERS_DIR,
        E36_REPR_DIR,
        E36_DONOR_DIR,
        E36_POLICIES_DIR,
        E36_CLOSED_LOOP_DIR,
        E36_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
