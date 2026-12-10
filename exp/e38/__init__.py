"""E38 — Context-Conditioned Dynamic Reuse.

Builds cleanly on E37 (ZERO modifications to exp/e37 code or checkpoints!) with:
  - Dynamic Representation:
      c_t = sg(E_0(S(V_t)))                  [1536D Static-Twin Context from frozen E0]
      d_t = E_theta(V_t) - 0.5 * c_t         [1536D Dynamic Latent for Router & Donor]
  - Future Dynamic Target:
      y_t = sg(E_0(V_{t+16}) - 0.5 * E_0(S(V_{t+16})))  [1536D non-overlapping future target]
  - 2x2 Controlled Ablation (Stage 1 4K E0 handoff, Metric Loss OFF, no Camera Dropout/Multi-Head):
      * e37_0x : Dynamic Input = False, Dynamic Target = False
      * e38_a  : Dynamic Input = True,  Dynamic Target = False
      * e38_b  : Dynamic Input = False, Dynamic Target = True
      * e38_c  : Dynamic Input = True,  Dynamic Target = True
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E38_ROOT = Path(__file__).resolve().parent
E38_OUTPUT_DIR = E38_ROOT / "outputs"

E38_TARGET_AUDIT_DIR = E38_OUTPUT_DIR / "target_audit"
E38_ENCODERS_DIR = E38_OUTPUT_DIR / "encoders"
E38_EDGE_AUDIT_DIR = E38_OUTPUT_DIR / "edge_audit"
E38_REPR_DIR = E38_OUTPUT_DIR / "repr_eval"
E38_POLICIES_DIR = E38_OUTPUT_DIR / "policies"
E38_CLOSED_LOOP_DIR = E38_OUTPUT_DIR / "closed_loop"
E38_FIGURES_DIR = E38_OUTPUT_DIR / "figures"

# Read-only reference paths to E37 artifacts (NEVER mutated by E38!)
E37_STAGE1_CKPT = (
    REPO_ROOT / "e37" / "outputs" / "encoders" / "e37_full_metric" / "seed_42" / "stage1_4000.pt"
)
E37_STAGE1_EMA_CKPT = (
    REPO_ROOT / "e37" / "outputs" / "encoders" / "e37_full_metric" / "seed_42" / "stage1_4000_ema.pt"
)
E37_0X_24K_CKPT = (
    REPO_ROOT / "e37" / "outputs" / "encoders" / "e37_ablation_lam_reuse" / "seed_42" / "last_ema.pt"
)
EXPECTED_E0_SHA256 = "e0f56fbaf623d537"

# Architecture & protocol constants (exact E37 match)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
FUTURE_HORIZON = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536
STATIC_ALPHA = 0.5

STAGE1_END = 4000
STAGE2_END = 6000
DIAG_STEPS = 8000
FULL_PRETRAIN_STEPS = 24000

# 2x2 Ablation matrix specifications
VARIANT_SPECS: Dict[str, Dict[str, object]] = {
    "e37_0x": {
        "label": "E37 0x (Baseline)",
        "dynamic_input": False,
        "dynamic_target": False,
        "static_alpha": 0.0,
    },
    "e38_a": {
        "label": "E38-A (Dyn Input)",
        "dynamic_input": True,
        "dynamic_target": False,
        "static_alpha": STATIC_ALPHA,
    },
    "e38_b": {
        "label": "E38-B (Dyn Target)",
        "dynamic_input": False,
        "dynamic_target": True,
        "static_alpha": STATIC_ALPHA,
    },
    "e38_c": {
        "label": "E38-C (Dyn Input + Target)",
        "dynamic_input": True,
        "dynamic_target": True,
        "static_alpha": STATIC_ALPHA,
    },
}
VARIANT_ORDER: Tuple[str, ...] = ("e37_0x", "e38_a", "e38_b", "e38_c")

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
    return E38_ENCODERS_DIR / str(variant) / f"seed_{int(seed)}"


def encoder_ckpt(variant: str, step_tag: str = "last_ema", seed: int = 42) -> Path:
    if variant == "e37_0x" and step_tag == "last_ema" and int(seed) == 42:
        return E37_0X_24K_CKPT
    return encoder_dir(variant, seed) / f"{step_tag}.pt"


def ensure_dirs() -> None:
    for d in (
        E38_OUTPUT_DIR,
        E38_TARGET_AUDIT_DIR,
        E38_ENCODERS_DIR,
        E38_EDGE_AUDIT_DIR,
        E38_REPR_DIR,
        E38_POLICIES_DIR,
        E38_CLOSED_LOOP_DIR,
        E38_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
