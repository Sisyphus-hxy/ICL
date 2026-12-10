"""E35 — Multi-Dataset LAM-Free Reuse.

Core Research Question:
  Can Cross-Demonstration Reuse independently learn transferable behavioral
  representations from heterogeneous unlabeled robot videos, without
  single-video predictive supervision (LAM)?

Two Controlled Groups (identical random init per seed, identical 86/86/84 data
stream, identical donor pool, optimizer, and 32,184-step budget; NO Global Mean
Centering; preserving Compact Manifold, Op/Res Split, and CV-Geo):
  - A (`A_multi_lam_reuse`):  L = L_LAM + 0.25 * L_CVGeo + 0.25 * L_reuse
  - B (`B_multi_reuse_dom`):  L = 0.25 * L_CVGeo + 1.0 * L_reuse
      (completely removes LAM self-dynamics / future prediction, including
       removing `l_self` inside `L_reuse` so ZERO single-video future prediction
       backpropagates into `LocalBehaviorEncoder`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E35_ROOT = Path(__file__).resolve().parent
E35_OUTPUT_DIR = E35_ROOT / "outputs"

E35_ENCODERS_DIR = E35_OUTPUT_DIR / "encoders"
E35_REPR_DIR = E35_OUTPUT_DIR / "repr_eval"
E35_DONOR_DIR = E35_OUTPUT_DIR / "donor_necessity"
E35_POLICIES_DIR = E35_OUTPUT_DIR / "policies"
E35_CLOSED_LOOP_DIR = E35_OUTPUT_DIR / "closed_loop"
E35_FIGURES_DIR = E35_OUTPUT_DIR / "figures"

# Architecture & training constants (exact match to E29/E30/E34)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
BEHAVIOR_STRIDE = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536
FULL_PRETRAIN_STEPS = 32184

E35_GROUPS: Tuple[str, ...] = (
    "A_multi_lam_reuse",
    "B_multi_reuse_dom",
)

GROUP_LABELS: Dict[str, str] = {
    "A_multi_lam_reuse": "A: Multi-LAM + Reuse (1.0 LAM + 0.25 CVGeo + 0.25 Reuse)",
    "B_multi_reuse_dom": "B: Multi-Reuse-Dominant (0.25 CVGeo + 1.0 Reuse, LAM-Free)",
}

# Assigned Physical GPU 1 (NVIDIA RTX A6000, verified against GEMINI.md)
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
    "E35_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)


def encoder_dir(group: str, seed: int = 42) -> Path:
    return E35_ENCODERS_DIR / str(group) / f"seed_{int(seed)}"


def encoder_ckpt(group: str, seed: int = 42) -> Path:
    return encoder_dir(group, seed) / "last_ema.pt"


def policy_dir(benchmark: str, group: str, seed: int = 42) -> Path:
    return E35_POLICIES_DIR / str(benchmark) / str(group) / f"seed_{int(seed)}"


def ensure_dirs() -> None:
    for d in (
        E35_OUTPUT_DIR,
        E35_ENCODERS_DIR,
        E35_REPR_DIR,
        E35_DONOR_DIR,
        E35_POLICIES_DIR,
        E35_CLOSED_LOOP_DIR,
        E35_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
