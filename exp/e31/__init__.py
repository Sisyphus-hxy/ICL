"""E31 — Target-Domain Action Efficiency Scaling on LIBERO-Gen Spatial Combination.

Tests whether Chain-pretrained frozen Behavior Encoders (`A_base` vs `B_reuse`, E29 3 paired
seeds 42/101/202) reduce action-labeling requirements on a new benchmark (LIBERO-Gen Spatial
Combination) compared to End-to-End Scratch (`C_e2e_scratch` = E22 `BPP_Scratch`, 154.3M)
and a matched architecture control (`D_rand_xres` = frozen random-init `LocalBehaviorEncoder`
+ `X_Res_Vis`, 156.1M).

Strict Experimental Discipline:
  - ZERO retraining of E29 encoders; ZERO Combination videos in upstream pretraining.
  - ZERO modifications to `X_Res_Vis` (156.1M) or `BPP_Scratch` (154.3M) policy architectures.
  - ZERO Compatibility loss, Reranker, or Memory Adapter.
  - Exact reuse of E30 Combination dataset, train/val/test split, S5 action normalizer,
    closed-loop evaluation protocol (`default` 500, `shifted` 500, `counterfactual` 200,
    `no_demo` 200), and verified E30 5% A_base/B_reuse runs (bit-identical config).
  - Strictly nested, task-stratified action-label subsets: S_5 ⊂ S_10 ⊂ S_25 ⊂ S_50 ⊂ S_100.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E31_ROOT = Path(__file__).resolve().parent
E31_OUTPUT_DIR = E31_ROOT / "outputs"

E31_AUDIT_DIR = E31_OUTPUT_DIR / "audit"
E31_ENCODERS_DIR = E31_OUTPUT_DIR / "encoders"
E31_POLICIES_DIR = E31_OUTPUT_DIR / "policies"
E31_EVAL_DIR = E31_OUTPUT_DIR / "eval"
E31_FIGURES_DIR = E31_OUTPUT_DIR / "figures"
E31_LOGS_DIR = E31_OUTPUT_DIR / "logs"

# Reuse E30 Combination cache, E29 encoders, and verified E30 5% A/B runs
E30_COMBO_CACHE_DIR = REPO_ROOT / "e30" / "outputs" / "cache" / "combination"
E30_COMBO_POLICIES_DIR = REPO_ROOT / "e30" / "outputs" / "combination" / "policies"
E30_COMBO_EVAL_DIR = REPO_ROOT / "e30" / "outputs" / "combination" / "eval"
E29_ENCODERS_DIR = REPO_ROOT / "e29" / "outputs" / "encoders"

# Action-label budgets (percent of nominal 164*45=7,380; 100% = all 6,090 available train eps)
BUDGETS_PCT: Tuple[int, ...] = (5, 10, 25, 50, 100)
SEEDS: Tuple[int, ...] = (42, 101, 202)
SUBSET_SEED: int = 3101

PRIMARY_GROUPS: Tuple[str, ...] = ("A_base", "B_reuse", "C_e2e_scratch")
CONTROL_GROUPS: Tuple[str, ...] = ("D_rand_xres",)
ALL_GROUPS: Tuple[str, ...] = PRIMARY_GROUPS + CONTROL_GROUPS

# Shared architecture constants (identical to E21/E22/E29/E30)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
BEHAVIOR_STRIDE = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_QUERY_TOKENS = 4
NUM_HEADS = 8
ACTION_HORIZON = 16
ACTION_DIM_10D = 10

# Unified optimization protocol — 100% bit-identical to E30's verified 5% A_base & B_reuse runs
TOTAL_STEPS = 20000
VAL_EVERY_STEPS = 2000
DEFAULT_BATCH_SIZE = 256
DEFAULT_LR = 1.5e-4
DEFAULT_MIN_LR = 1e-5
DEFAULT_WARMUP_STEPS = 500
DEFAULT_BETA1 = 0.9
DEFAULT_BETA2 = 0.95
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_EMA_DECAY = 0.999
DEFAULT_SELF_RATIO = 0.025
DEFAULT_DROPOUT = 0.1

# Physical GPU 2 & 3 mapping (verified in GEMINI.md)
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


@dataclass(frozen=True)
class E31GroupSpec:
    group_key: str
    display_name: str
    short_name: str
    arch_key: str
    uses_behavior_encoder: bool
    uses_chain_pretraining: bool
    uses_reuse: bool
    is_primary: bool


GROUP_SPECS: Dict[str, E31GroupSpec] = {
    "A_base": E31GroupSpec(
        group_key="A_base",
        display_name="A: Frozen Base Encoder (E29) + X_Res_Vis",
        short_name="A: Base (Frozen)",
        arch_key="X_Res_Vis",
        uses_behavior_encoder=True,
        uses_chain_pretraining=True,
        uses_reuse=False,
        is_primary=True,
    ),
    "B_reuse": E31GroupSpec(
        group_key="B_reuse",
        display_name="B: Frozen Reuse Encoder (E29) + X_Res_Vis",
        short_name="B: Reuse (Frozen)",
        arch_key="X_Res_Vis",
        uses_behavior_encoder=True,
        uses_chain_pretraining=True,
        uses_reuse=True,
        is_primary=True,
    ),
    "C_e2e_scratch": E31GroupSpec(
        group_key="C_e2e_scratch",
        display_name="C: End-to-End Scratch (BPP_Scratch, 154.3M)",
        short_name="C: E2E Scratch",
        arch_key="BPP_Scratch",
        uses_behavior_encoder=False,
        uses_chain_pretraining=False,
        uses_reuse=False,
        is_primary=True,
    ),
    "D_rand_xres": E31GroupSpec(
        group_key="D_rand_xres",
        display_name="D: Matched Random-Init Encoder + X_Res_Vis (Control, 156.1M)",
        short_name="D: Rand-Init X_Res_Vis",
        arch_key="X_Res_Vis",
        uses_behavior_encoder=True,
        uses_chain_pretraining=False,
        uses_reuse=False,
        is_primary=False,
    ),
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
    "E31_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)


def budget_tag(pct: int) -> str:
    return f"pct{int(pct):03d}"


def encoder_ckpt_for(group: str, seed: int) -> Optional[Path]:
    if group in ("A_base", "B_reuse"):
        p = E29_ENCODERS_DIR / group / f"seed_{int(seed)}" / "last_ema.pt"
        if not p.is_file():
            raise FileNotFoundError(f"Missing E29 encoder checkpoint: {p}")
        return p
    if group == "D_rand_xres":
        return E31_ENCODERS_DIR / "D_rand_xres" / f"seed_{int(seed)}" / "init.pt"
    if group == "C_e2e_scratch":
        return None
    raise KeyError(f"Unknown E31 group={group!r}")


def is_e30_reused(group: str, pct: int) -> bool:
    """5% A_base and B_reuse are bit-identical to E30 Combination runs and directly reused."""
    return int(pct) == 5 and group in ("A_base", "B_reuse")


def policy_dir_for(group: str, pct: int, seed: int) -> Path:
    if is_e30_reused(group, pct):
        return E30_COMBO_POLICIES_DIR / group / f"seed_{int(seed)}"
    return E31_POLICIES_DIR / group / budget_tag(pct) / f"seed_{int(seed)}"


def eval_dir_for(group: str, pct: int, seed: int) -> Path:
    if is_e30_reused(group, pct):
        return E30_COMBO_EVAL_DIR / group / f"seed_{int(seed)}"
    return E31_EVAL_DIR / group / budget_tag(pct) / f"seed_{int(seed)}"
