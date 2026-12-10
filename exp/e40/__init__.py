"""E40 — Cross-View Behavior Reuse.

Redesigns behavior self-supervision based on E39 diagnostic findings:
  - Core Goal: Extract reusable behavior representations from different visual viewpoints
    of the SAME real behavior (synchronized DROID Left/Right external cameras, strictly
    removing the shared Wrist camera), rather than predicting future windows.
  - Cross-View Consistency (CVC):
      Constrains z_L ≈ z_R directly on final 1536D z_op with anti-collapse (symmetric
      InfoNCE with same-episode time-mismatched hard negatives + explicit within-episode
      temporal contrast + delta consistency + VICReg).
  - Cross-View Reuse (CVR):
      P(c_R, z_L, tau) -> target_R(tau) and P(c_L, z_R, tau) -> target_L(tau)
      for tau in {4, 8, 15}, where c_R = V_R[:, 0] (initial frame ONLY, zero target video
      leakage) and target_R(tau) uses frozen visual features with strict stop-gradient.
  - 2x2 Controlled Ablation (unified Stage-1 4K E0 init, old Future Reuse & Metric OFF,
    base LAM + anti-collapse preserved identically across all 4 variants):
      * e40_base : CVC=False, CVR=False (Baseline)
      * e40_a    : CVC=True,  CVR=False (E40-A)
      * e40_b    : CVC=True,  CVR=True  (E40-B)
      * e40_c    : CVC=False, CVR=True  (E40-C)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E40_ROOT = Path(__file__).resolve().parent
E40_OUTPUT_DIR = E40_ROOT / "outputs"

E40_ENCODERS_DIR = E40_OUTPUT_DIR / "encoders"
E40_EVAL_DIR = E40_OUTPUT_DIR / "eval"
E40_DIAG_EVAL_DIR = E40_EVAL_DIR / "diag_8k"
E40_FULL_EVAL_DIR = E40_EVAL_DIR / "full_24k"
E40_POLICIES_DIR = E40_OUTPUT_DIR / "policies"
E40_CLOSED_LOOP_DIR = E40_OUTPUT_DIR / "closed_loop"
E40_FIGURES_DIR = E40_OUTPUT_DIR / "figures"

# Read-only reference checkpoints (NEVER mutated by E40!)
E37_STAGE1_CKPT = (
    REPO_ROOT / "e37" / "outputs" / "encoders" / "e37_full_metric" / "seed_42" / "stage1_4000.pt"
)
E37_STAGE1_EMA_CKPT = (
    REPO_ROOT / "e37" / "outputs" / "encoders" / "e37_full_metric" / "seed_42" / "stage1_4000_ema.pt"
)
E37_0X_8K_CKPT = (
    REPO_ROOT / "e38" / "outputs" / "encoders" / "e37_0x" / "seed_42" / "step_8000_ema.pt"
)
E37_0X_24K_CKPT = (
    REPO_ROOT / "e37" / "outputs" / "encoders" / "e37_ablation_lam_reuse" / "seed_42" / "last_ema.pt"
)
E38_B_8K_CKPT = (
    REPO_ROOT / "e38" / "outputs" / "encoders" / "e38_b" / "seed_42" / "step_8000_ema.pt"
)
E38_B_24K_CKPT = (
    REPO_ROOT / "e38" / "outputs" / "encoders" / "e38_b" / "seed_42" / "last_ema.pt"
)
EXPECTED_E0_SHA256 = "e0f56fbaf623d537"

# Architecture & protocol constants (100% compatible with E37/E38/E39/downstream policies)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536
CVR_TAUS: Tuple[int, ...] = (4, 8, 15)

STAGE1_START = 4000
DIAG_STOP_STEP = 8000
FULL_STOP_STEP = 24000

VARIANT_SPECS: Dict[str, Dict[str, object]] = {
    "e40_base": {
        "label": "E40-Base (LAM+Reg)",
        "short_label": "Baseline",
        "use_cvc": False,
        "use_cvr": False,
    },
    "e40_a": {
        "label": "E40-A (+CVC)",
        "short_label": "E40-A",
        "use_cvc": True,
        "use_cvr": False,
    },
    "e40_b": {
        "label": "E40-B (+CVC+CVR)",
        "short_label": "E40-B",
        "use_cvc": True,
        "use_cvr": True,
    },
    "e40_c": {
        "label": "E40-C (+CVR)",
        "short_label": "E40-C",
        "use_cvc": False,
        "use_cvr": True,
    },
}
VARIANT_ORDER: Tuple[str, ...] = ("e40_base", "e40_a", "e40_b", "e40_c")

# Physical GPUs 2, 3, 4 (NVIDIA RTX 6000D x3, verified against GEMINI.md)
GPU_SPECS: Dict[int, Dict[str, object]] = {
    2: {
        "physical_idx": 2,
        "uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
        "cuda_default_idx": 1,
        "egl_id": 2,
        "name": "NVIDIA RTX 6000D",
    },
    3: {
        "physical_idx": 3,
        "uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
        "cuda_default_idx": 2,
        "egl_id": 3,
        "name": "NVIDIA RTX 6000D",
    },
    4: {
        "physical_idx": 4,
        "uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
        "cuda_default_idx": 3,
        "egl_id": 4,
        "name": "NVIDIA RTX 6000D",
    },
}


def encoder_dir(variant: str, seed: int = 42) -> Path:
    return E40_ENCODERS_DIR / str(variant) / f"seed_{int(seed)}"


def encoder_ckpt(variant: str, step_tag: str = "step_8000_ema", seed: int = 42) -> Path:
    return encoder_dir(variant, seed) / f"{step_tag}.pt"


def ensure_dirs() -> None:
    for d in (
        E40_OUTPUT_DIR,
        E40_ENCODERS_DIR,
        E40_EVAL_DIR,
        E40_DIAG_EVAL_DIR,
        E40_FULL_EVAL_DIR,
        E40_POLICIES_DIR,
        E40_CLOSED_LOOP_DIR,
        E40_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
