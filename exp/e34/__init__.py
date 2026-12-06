"""E34 — Multi-Dataset Behavior Encoder & 5% Policy Transfer.

Phase A:
  Closed-loop 3-seed validation (42 / 101 / 202) of E33 Group B (`B_mean`,
  `B_reuse + Mean Centering`, lambda_reuse=0.25, lambda_mean=0.15) on:
    - LIBERO Goal Chain (5% action supervision = 700 eps)
    - LIBERO Spatial Combination (5% action supervision = 369 eps)
  Using strictly frozen encoder + unmodified `X_Res_Vis` (156.1M), reusing
  E29/E30 `A_base` & `B_reuse` baselines.

Phase B:
  1. Complete data audit across LIBERO Goal Chain, LIBERO Spatial Combination,
     and RLBench-18 PerAct (including exact overlap between E18's 810 RGB-D cache
     and the 1,800 official PerAct train demos).
  2. Multi-dataset shared Encoder pretraining (`E34_multi_B_mean`, Seed 42):
     - Initialized from E29 `B_reuse` Seed 42 (`last_ema.pt`).
     - Exact E33-B objective: LAM + 0.25*CVGeo + 0.25*Reuse + 0.15*MeanCentering.
     - Unchanged 42.55M `LocalBehaviorEncoder`, 4x768 token interface, frozen CLIP ViT-B/16,
       RGB-only inputs (no Depth), 32,184 steps, dataset-balanced sampling with cross-dataset
       donor relations, ZERO GT actions / Task IDs / Layout IDs / manual pairs.
  3. 3-dataset representation & cross-dataset retrieval analysis comparing
     E33 `B_mean` Chain-only (Seed 42) vs E34 Multi-Dataset `B_mean` (Seed 42).
  4. Fixed 5% downstream policy transfer (`X_Res_Vis`, frozen encoder) on
     Chain (700 eps), Combination (369 eps), and RLBench-18 (90 eps, plus matched
     5% `BPP_Scratch` baseline and historical E30 Chain-only comparison).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E34_ROOT = Path(__file__).resolve().parent
E34_OUTPUT_DIR = E34_ROOT / "outputs"

E34_AUDIT_DIR = E34_OUTPUT_DIR / "audit"
E34_CACHE_DIR = E34_OUTPUT_DIR / "cache"
E34_PHASE_A_DIR = E34_OUTPUT_DIR / "phase_a"
E34_ENCODERS_DIR = E34_OUTPUT_DIR / "encoders"
E34_REPR_DIR = E34_OUTPUT_DIR / "repr_eval"
E34_PHASE_B_POL_DIR = E34_OUTPUT_DIR / "phase_b_policies"
E34_FIGURES_DIR = E34_OUTPUT_DIR / "figures"

# Existing upstream artifacts (reused, never overwritten)
E5_CACHE_DIR = REPO_ROOT / "e5" / "outputs" / "cache"
E9_DENSE_CACHE_DIR = REPO_ROOT / "e9" / "outputs" / "dense_clip_cache"
E16_MOTION_CACHE_DIR = REPO_ROOT / "e16" / "outputs" / "video_motion_cache"
E18_CV_GEO_CCA_CKPT = REPO_ROOT / "e18" / "outputs" / "cv_geo_encoder" / "cv_geo_cca.pt"
E18_RLBENCH_CACHE_DIR = REPO_ROOT / "e18" / "outputs" / "generalization_cache" / "rlbench_18"
E29_OUTPUT_DIR = REPO_ROOT / "e29" / "outputs"
E29_ENCODERS_DIR = E29_OUTPUT_DIR / "encoders"
E30_OUTPUT_DIR = REPO_ROOT / "e30" / "outputs"
E30_COMBO_CACHE_DIR = E30_OUTPUT_DIR / "cache" / "combination"
E30_RLBENCH_CACHE_DIR = E30_OUTPUT_DIR / "cache" / "rlbench"
E32_CACHE_DIR = REPO_ROOT / "e32" / "outputs" / "cache"
E32_PAIRS_DIR = REPO_ROOT / "e32" / "outputs" / "pairs"
E33_ENCODERS_DIR = REPO_ROOT / "e33" / "outputs" / "encoders"
E33_METRICS_DIR = REPO_ROOT / "e33" / "outputs" / "metrics"

# Raw dataset paths
LIBERO_DATA_ROOT = WORKSPACE_ROOT / "bpp" / "datasets" / "libero"
LIBERO_COVERAGE_ROOT = WORKSPACE_ROOT / "bpp" / "datasets" / "libero_coverage"
RLBENCH_PERACT_ROOT = WORKSPACE_ROOT / "datasets" / "rlbench" / "peract"
RLBENCH_ARCHIVE_ROOT = RLBENCH_PERACT_ROOT / "archives"

# Architecture & training constants (exact match to E29/E30/E33)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
BEHAVIOR_STRIDE = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536
FULL_PRETRAIN_STEPS = 32184
SEEDS: Tuple[int, ...] = (42, 101, 202)

# Assigned Physical GPUs 2 & 3 (verified against GEMINI.md)
GPU_SPECS: Dict[int, Dict[str, object]] = {
    2: {
        "uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
        "cuda_default_idx": 1,
        "egl_id": 2,
        "name": "NVIDIA RTX 6000D",
    },
    3: {
        "uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
        "cuda_default_idx": 2,
        "egl_id": 3,
        "name": "NVIDIA RTX 6000D",
    },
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
    "E34_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)
LIBERO_PYTHON = _resolve_python(
    "E34_LIBERO_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)


def e33_bmean_ckpt(seed: int) -> Path:
    p = E33_ENCODERS_DIR / "B_mean" / f"seed_{int(seed)}" / "last_ema.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing E33 B_mean checkpoint: {p}")
    return p


def e29_breuse_ckpt(seed: int = 42) -> Path:
    p = E29_ENCODERS_DIR / "B_reuse" / f"seed_{int(seed)}" / "last_ema.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing E29 B_reuse checkpoint: {p}")
    return p


def e34_multi_encoder_dir(seed: int = 42) -> Path:
    return E34_ENCODERS_DIR / "E34_multi_B_mean" / f"seed_{int(seed)}"


def e34_multi_encoder_ckpt(seed: int = 42) -> Path:
    return e34_multi_encoder_dir(seed) / "last_ema.pt"


def ensure_dirs() -> None:
    for d in (
        E34_OUTPUT_DIR,
        E34_AUDIT_DIR,
        E34_CACHE_DIR,
        E34_PHASE_A_DIR,
        E34_ENCODERS_DIR,
        E34_REPR_DIR,
        E34_PHASE_B_POL_DIR,
        E34_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
