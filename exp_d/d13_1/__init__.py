"""D13.1 — Multi-Source Representation Diagnosis & Foreground Routing.

Strictly isolates all new scripts, caches, policies, evals, diagnostics, figures,
and reports under `exp_d/d13_1/` without modifying or overwriting any prior experiment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
D13_1_ROOT = Path(__file__).resolve().parent
D13_1_OUT_DIR = D13_1_ROOT / "outputs"

PHASE0_DIR = D13_1_OUT_DIR / "phase0_audit"
PHASE1_DIR = D13_1_OUT_DIR / "phase1_repr"
PHASE2_DIR = D13_1_OUT_DIR / "phase2_active_cell"
PHASE3_DIR = D13_1_OUT_DIR / "phase3_swap"
PHASE3_CACHES_DIR = PHASE3_DIR / "chunk_caches"
PHASE3_POLICIES_DIR = PHASE3_DIR / "policies"
PHASE3_EVAL_DIR = PHASE3_DIR / "eval"
PHASE3_DIAG_DIR = PHASE3_DIR / "diagnostics"
PHASE3_ROBOLAB_DIR = PHASE3_DIR / "robolab"
PHASE4_DIR = D13_1_OUT_DIR / "phase4_cross_reuse"
FIGURES_DIR = D13_1_OUT_DIR / "figures"
TABLES_DIR = D13_1_OUT_DIR / "tables"
LOGS_DIR = D13_1_OUT_DIR / "logs"

GPU_2_UUID = "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"  # RTX 6000D, EGL=2
GPU_6_UUID = "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff"  # RTX PRO 6000 Blackwell, EGL=6

DEFAULT_SEED = 42

# E0 counterfactual swap arms (Phase 3)
SWAP_ARMS: Dict[str, Dict[str, Any]] = {
    "arm_a_d3_d3e0": {
        "arm": "A",
        "label": "D3 + D3-E0 (baseline)",
        "behavior_model": "d3_cell_reuse",
        "anchor_model": "d3_cell_reuse",
        "mask_mode": "global_top8",
        "is_baseline": True,
    },
    "arm_b_d13_d13e0": {
        "arm": "B",
        "label": "D13-Reuse + D13-E0 (baseline)",
        "behavior_model": "d13_reuse",
        "anchor_model": "d13_reuse",
        "mask_mode": "global_top8",
        "is_baseline": True,
    },
    "arm_c_d13_d3e0": {
        "arm": "C",
        "label": "D13-Reuse + D3-E0 (global Top-8)",
        "behavior_model": "d13_reuse",
        "anchor_model": "d3_cell_reuse",
        "mask_mode": "global_top8",
        "is_baseline": False,
    },
    "arm_d_d3_d13e0": {
        "arm": "D",
        "label": "D3 + D13-E0 (global Top-8)",
        "behavior_model": "d3_cell_reuse",
        "anchor_model": "d13_reuse",
        "mask_mode": "global_top8",
        "is_baseline": False,
    },
    "arm_e_d13_d13e0_pc4": {
        "arm": "E",
        "label": "D13-Reuse + D13-E0 (per-cam Top-4)",
        "behavior_model": "d13_reuse",
        "anchor_model": "d13_reuse",
        "mask_mode": "per_cam_top4",
        "is_baseline": False,
    },
}


def ensure_d13_1_dirs() -> None:
    for d in (
        PHASE0_DIR,
        PHASE1_DIR,
        PHASE2_DIR,
        PHASE3_CACHES_DIR,
        PHASE3_POLICIES_DIR,
        PHASE3_EVAL_DIR,
        PHASE3_DIAG_DIR,
        PHASE3_ROBOLAB_DIR,
        PHASE4_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
