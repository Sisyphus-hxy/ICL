"""E29 — Transferability-Aligned Behavioral Representation Learning.

Trains a general-purpose upstream Behavior Encoder (`LocalBehaviorEncoder`, 42.55M params,
outputting `(M, 4, 768)` behavior tokens 100% compatible with E20/E21/E22/E24/E28 policies)
from all 13,995 unlabeled LIBERO videos + strictly 5% sparse action labels (`S5`, 700 eps).

Core 2x2 Factorial Design (Unified Init, CV-Geo, Video Data, Capacity, Budget & Optimizer):
  - A (`A_base`)   : Cross-Demo Reuse OFF, Sparse Behavior Compatibility OFF
  - B (`B_reuse`)  : Cross-Demo Reuse ON,  Sparse Behavior Compatibility OFF
  - C (`C_compat`) : Cross-Demo Reuse OFF, Sparse Behavior Compatibility ON
  - D (`D_joint`)  : Cross-Demo Reuse ON,  Sparse Behavior Compatibility ON

Strict Scientific Discipline & Zero-Leakage Guarantees:
  - U95 (13,295 videos) uses ONLY RGB + self-supervised CV-Geo optical flow:
    ZERO GT actions, ZERO Task ID, ZERO Layout ID.
  - S5 (700 episodes, 5%) is the sole source of action/proprio compatibility supervision;
    even on S5, compatibility pairs are mined purely from actions, proprio, episode ID,
    and initial visual similarity (ZERO Task ID, ZERO Layout ID, ZERO pretrained G2 weights!).
  - Held-out Val (1,555 episodes) and 10 unseen Goal-Chain test tasks are NEVER touched
    during encoder pretraining, compatibility mining, or hyperparameter selection.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e16 import MOTION_CACHE_DIR
from e18 import CV_GEO_DIR
from e23.audit_and_cache import CAL_SPLIT_PATH

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E29_ROOT = Path(__file__).resolve().parent
E29_OUTPUT_DIR = E29_ROOT / "outputs"

E29_CACHE_DIR = E29_OUTPUT_DIR / "cache"
E29_AUDIT_DIR = E29_OUTPUT_DIR / "audit"
E29_PILOT_DIR = E29_OUTPUT_DIR / "pilot"
E29_ENCODERS_DIR = E29_OUTPUT_DIR / "encoders"
E29_EVAL_REPR_DIR = E29_OUTPUT_DIR / "eval_repr"
E29_DOWNSTREAM_DIR = E29_OUTPUT_DIR / "downstream"
E29_FIGURES_DIR = E29_OUTPUT_DIR / "figures"

def _resolve_python(env_var: str, candidates: Tuple[Path, ...]) -> Path:
    override = os.environ.get(env_var)
    if override:
        return Path(override)
    for c in candidates:
        if c.is_file():
            return c
    return Path(sys.executable)


TRAIN_PYTHON = _resolve_python(
    "E29_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "env" / "train" / "e4_chain" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)
LIBERO_PYTHON = _resolve_python(
    "E29_LIBERO_PYTHON",
    (
        WORKSPACE_ROOT / "env" / "libero" / ".conda" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)

CV_GEO_CCA_CKPT = CV_GEO_DIR / "cv_geo_cca.pt"
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 4 * 384 = 1536
COMPAT_PROJ_DIM = 256
COMPAT_ADAPTER_DIM = 128
COMPAT_SKEW_RANK = 32

FULL_PRETRAIN_STEPS = 32184
PILOT_PRETRAIN_STEPS = 8046
DEFAULT_SEEDS: Tuple[int, ...] = (42, 101, 202)


@dataclass(frozen=True)
class E29CellSpec:
    key: str
    short_label: str
    display_name: str
    use_reuse: bool
    use_compat: bool


CELL_SPECS: Dict[str, E29CellSpec] = {
    "A_base": E29CellSpec(
        key="A_base",
        short_label="A",
        display_name="A: Base (Reuse OFF, Compat OFF)",
        use_reuse=False,
        use_compat=False,
    ),
    "B_reuse": E29CellSpec(
        key="B_reuse",
        short_label="B",
        display_name="B: Reuse (Reuse ON, Compat OFF)",
        use_reuse=True,
        use_compat=False,
    ),
    "C_compat": E29CellSpec(
        key="C_compat",
        short_label="C",
        display_name="C: Compat (Reuse OFF, Compat ON)",
        use_reuse=False,
        use_compat=True,
    ),
    "D_joint": E29CellSpec(
        key="D_joint",
        short_label="D",
        display_name="D: Joint (Reuse ON, Compat ON)",
        use_reuse=True,
        use_compat=True,
    ),
}

CELL_ORDER: Tuple[str, ...] = ("A_base", "B_reuse", "C_compat", "D_joint")


def encoder_run_dir(cell_key: str, seed: int, *, pilot: bool = False) -> Path:
    root = E29_PILOT_DIR if pilot else E29_ENCODERS_DIR
    return root / cell_key / f"seed_{int(seed)}"


def downstream_policy_dir(cell_key: str, seed: int, *, pool_tag: str = "s5") -> Path:
    return E29_DOWNSTREAM_DIR / "policies" / pool_tag / cell_key / f"seed_{int(seed)}"


def downstream_eval_dir(cell_key: str, seed: int, *, pool_tag: str = "s5") -> Path:
    return E29_DOWNSTREAM_DIR / "eval" / pool_tag / cell_key / f"seed_{int(seed)}"


__all__ = [
    "CAL_SPLIT_PATH",
    "CELL_ORDER",
    "CELL_SPECS",
    "COMPAT_ADAPTER_DIM",
    "COMPAT_PROJ_DIM",
    "COMPAT_SKEW_RANK",
    "CV_GEO_CCA_CKPT",
    "DEFAULT_DENSE_CACHE_DIR",
    "DEFAULT_SEEDS",
    "E5_CACHE_DIR",
    "E29CellSpec",
    "E29_AUDIT_DIR",
    "E29_CACHE_DIR",
    "E29_DOWNSTREAM_DIR",
    "E29_ENCODERS_DIR",
    "E29_EVAL_REPR_DIR",
    "E29_FIGURES_DIR",
    "E29_OUTPUT_DIR",
    "E29_PILOT_DIR",
    "E29_ROOT",
    "EMBED_DIM",
    "FULL_PRETRAIN_STEPS",
    "LIBERO_PYTHON",
    "LOCAL_WINDOW_LEN",
    "MOTION_CACHE_DIR",
    "NUM_BEHAVIOR_TOKENS",
    "NUM_HEADS",
    "OP_DIM",
    "PILOT_PRETRAIN_STEPS",
    "REPO_ROOT",
    "TRAIN_PYTHON",
    "WORKSPACE_ROOT",
    "Z_OP_DIM",
    "downstream_eval_dir",
    "downstream_policy_dir",
    "encoder_run_dir",
]
