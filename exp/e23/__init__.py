"""E23 — Sparse Action-Anchored Cross-Demo Relation Learning.

Core Hypothesis:
  Can sparse action labels (5% = 700 episodes, zero task_id, zero manual pairing)
  calibrate the B->A behavior relation learned by frozen self-supervised encoders
  (E22 G2 Full vs G2-NoReuse) from unpaired videos, and translate improved cross-scene
  donor retrieval into low-label closed-loop 1-shot ICL gains?

Strict Anti-Leakage Discipline:
  1. Frozen E22 encoders (`e19_g2`, `g2_no_reuse`) are NEVER modified or fine-tuned.
  2. Relation calibration R_theta(z_i, z_j) and No-Match threshold selection access ONLY
     the 5% labeled training subset S_5% (700 episodes, exact E22 subset_seed=2201) with
     an internal 80/20 episode split (S5_cal_train=560, S5_cal_val=140).
  3. ZERO task_id usage in R_theta training, threshold selection, or donor retrieval.
  4. The remaining 95% hidden action labels (U_95% = 13,295 eps) and validation actions
     (1,555 eps) are strictly isolated to offline evaluation (`eval_phase1_offline.py`).
  5. Phase 2 closed-loop ICL uses identical X_Res_Vis architecture, 32,178 steps,
     S_5% action-supervised queries (700 eps), and single seed=42 across all conditions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
E23_ROOT = Path(__file__).resolve().parent
E23_OUTPUT_DIR = E23_ROOT / "outputs"
E23_CACHE_DIR = E23_OUTPUT_DIR / ".cache"
E23_PHASE1_DIR = E23_OUTPUT_DIR / "phase1_offline"
E23_SCORERS_DIR = E23_PHASE1_DIR / "scorers"
E23_RETRIEVAL_DIR = E23_PHASE1_DIR / "retrieval"
E23_PHASE2_DIR = E23_OUTPUT_DIR / "phase2_closed_loop"
E23_POLICIES_DIR = E23_PHASE2_DIR / "policies"
E23_EVAL_DIR = E23_PHASE2_DIR / "eval"
E23_FIGURES_DIR = E23_OUTPUT_DIR / "figures"

# Full server physical GPU -> UUID & EGL table per GEMINI.md (strictly verified by UUID)
GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # NVIDIA RTX A6000 (48 GB), EGL 0
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # NVIDIA RTX A6000 (48 GB), EGL 1
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",  # NVIDIA RTX 6000D (85 GB), EGL 2 (user's shared card)
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",  # NVIDIA RTX 6000D (85 GB), EGL 3
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",  # NVIDIA RTX 6000D (85 GB), EGL 4
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",  # NVIDIA RTX 6000D (85 GB), EGL 5
    6: "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",  # NVIDIA RTX PRO 6000 Blackwell (98 GB), EGL 6
}
GPU_EGL_IDS: Dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}
ASSIGNED_GPUS: Tuple[int, ...] = (2, 0, 1, 3, 5)

# Frozen encoder checkpoints reused directly from E22 (zero modification)
ENCODER_KEYS: Tuple[str, ...] = ("e19_g2", "g2_no_reuse")
ENCODER_DISPLAY: Dict[str, str] = {
    "e19_g2": "G2 Full",
    "g2_no_reuse": "G2-NoReuse",
}

# Reused E22/E21 shared constants
EMBED_DIM = 768
OP_DIM = 384
NUM_BEHAVIOR_TOKENS = 4
LOCAL_WINDOW_LEN = 16
ACTION_HORIZON = 16
ACTION_DIM_10D = 10
ACTION_BUDGET_PCT = 5
DEFAULT_SEED = 42
CAL_SPLIT_SEED = 2301
CAL_VAL_FRAC = 0.20  # 140 cal-val episodes, 560 cal-train episodes inside S_5%
