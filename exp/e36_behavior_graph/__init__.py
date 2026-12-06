"""E36 Factorized Behavior Space & Multi-Relation kNN Graph Diagnostics.

Offline-only geometric, retrieval, hard-negative, and linear-subspace analysis
of the frozen E36 encoder (`outputs/encoders/e36_lam_warm_reuse_dom/seed_42/last_ema.pt`).
Never modifies any checkpoint and never trains the encoder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

EXP_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = EXP_ROOT.parent
DIAG_ROOT = Path(__file__).resolve().parent
OUT_ROOT = DIAG_ROOT / "outputs"
CACHE_DIR = OUT_ROOT / "cache"
METRICS_DIR = OUT_ROOT / "metrics"
FIGURES_DIR = OUT_ROOT / "figures"

E36_SEED42_DIR = EXP_ROOT / "e36" / "outputs" / "encoders" / "e36_lam_warm_reuse_dom" / "seed_42"
E36_FINAL_CKPT = E36_SEED42_DIR / "last_ema.pt"
E36_STAGE1_CKPT = E36_SEED42_DIR / "stage1_4000.pt"
E36_STAGE2_CKPT = E36_SEED42_DIR / "stage2_6000.pt"

OP_DIM = 384
NUM_TOKENS = 4
Z_OP_DIM = NUM_TOKENS * OP_DIM  # 1536

DATASETS: Tuple[str, ...] = ("chain", "combination", "rlbench")
ALL_DATASETS: Tuple[str, ...] = ("chain", "combination", "rlbench", "libero_unseen")

# Physical GPUs 0 & 1 (NVIDIA RTX A6000)
GPU0_UUID = "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
GPU1_UUID = "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"

UNIFIED_STAGE_NAMES: Tuple[str, ...] = (
    "Approach",        # 0
    "Grasp",           # 1
    "Lift",            # 2
    "Transport",       # 3
    "Place_Down",      # 4
    "Release_Retreat", # 5
)

CHAIN_STAGE8_NAMES: Tuple[str, ...] = (
    "Approach",        # 0
    "Grasp",           # 1
    "Lift",            # 2
    "Transport",       # 3
    "Lower_Place",     # 4
    "Release",         # 5
    "Articulate_Push", # 6
    "Retract_Free",    # 7
)

CHAIN_CONTACT7_NAMES: Tuple[str, ...] = (
    "open_free",        # 0
    "grasp_onto_obj",   # 1
    "grasp_empty",      # 2
    "close_holding",    # 3
    "close_empty_push", # 4
    "release_from_obj", # 5
    "release_empty",    # 6
)

MOTION_DIR7_NAMES: Tuple[str, ...] = (
    "static",
    "+x",
    "-x",
    "+y",
    "-y",
    "+z (up)",
    "-z (down)",
)

REPR_MODES: Tuple[str, ...] = ("raw", "global_centered", "domain_centered")
FACTORS: Tuple[str, ...] = ("motion", "interaction", "phase")


def ensure_dirs() -> None:
    for d in (OUT_ROOT, CACHE_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
