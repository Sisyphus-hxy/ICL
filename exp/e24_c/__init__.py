"""E24-C — Mechanism Validation of Behavior-Level Demonstration Augmentation.

Investigates the causal mechanisms behind E24-B1's closed-loop gains:
  1. Audit of `e24/phase_b_retrieval.py` (metadata usage, trajectory/frame duplication, test-time isolation)
     + No-Metadata retrieval control (`B1_nometa`).
  2. Offline Behavioral Compatibility Diagnostics on Val (1,555 episodes, offline-only):
     - Same-scene vs cross-scene behavior matching quality.
     - Same-behavior/different-scene vs similar-scene/different-behavior separation.
     - 16-frame action MAE, normalized D_act, grasp/release phase agreement, Top-K accuracy,
       and behavior-type transfer breakdown.
  3. Controlled Closed-Loop Ablations (frozen E19 G2 Full / G2-NoReuse, X_Res_Vis, 5% S5 = 700 eps,
     32,178 steps, K=8, identical +768 param Reader extension, seed=42, physical GPU 0):
     - B3_noreuse_retrieval : Retrieval via G2-NoReuse, Policy fixed to G2 Full.
     - B4_clip_visual_retrieval : Retrieval via raw CLIP visual features, Policy fixed to G2 Full.
     - B5_temporal_shuffle  : Same B1 retrieved clips with randomly shuffled time slots.
     - B1_nometa            : G2 Full retrieval without task_id / layout_id metadata filtering.
"""

from __future__ import annotations

from pathlib import Path

from e24 import (
    ACTION_BUDGET_PCT,
    DEFAULT_SEED,
    E24_EVAL_DIR,
    E24_OUTPUT_DIR,
    E24_PHASE_A_DIR,
    E24_PHASE_B_DIR,
    E24_POLICIES_DIR,
    E24_TABLES_DIR,
    FIXED_DONOR_K,
    GPU_EGL_IDS,
    GPU_UUIDS,
    REPO_ROOT,
)

E24_C_ROOT = Path(__file__).resolve().parent
E24_C_OUTPUT_DIR = E24_C_ROOT / "outputs"
E24_C_TABLES_DIR = E24_C_OUTPUT_DIR / "tables"
E24_C_POLICIES_DIR = E24_C_OUTPUT_DIR / "policies"
E24_C_EVAL_DIR = E24_C_OUTPUT_DIR / "eval"
E24_C_DIAG_DIR = E24_C_OUTPUT_DIR / "diagnostics"
E24_C_FIGURES_DIR = E24_C_OUTPUT_DIR / "figures"

LOCAL_TOP_K = 8

__all__ = [
    "ACTION_BUDGET_PCT",
    "DEFAULT_SEED",
    "E24_C_DIAG_DIR",
    "E24_C_EVAL_DIR",
    "E24_C_FIGURES_DIR",
    "E24_C_OUTPUT_DIR",
    "E24_C_POLICIES_DIR",
    "E24_C_ROOT",
    "E24_C_TABLES_DIR",
    "E24_EVAL_DIR",
    "E24_OUTPUT_DIR",
    "E24_PHASE_A_DIR",
    "E24_PHASE_B_DIR",
    "E24_POLICIES_DIR",
    "E24_TABLES_DIR",
    "FIXED_DONOR_K",
    "GPU_EGL_IDS",
    "GPU_UUIDS",
    "LOCAL_TOP_K",
    "REPO_ROOT",
]
