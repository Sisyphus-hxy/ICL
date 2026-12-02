"""E22 — Upstream Behavior Knowledge vs Downstream Action Supervision.

Tests whether E19 G2 genuinely learns transferable behavior knowledge during unlabeled
pure-video pretraining and reduces downstream robot action-labeling requirements:
  - Exp 1 (P0): Action Label Efficiency Scaling across 5%, 10%, 25%, 50%, 100%
    nested task-stratified action-label budgets (6 models, fixed 32,178 steps, X_Res_Vis / BPP_Scratch).
  - Exp 2 (P0): Relational Pretraining Causal Ablation isolating Cross-Demonstration Reuse
    (G2 Full vs G2-NoCrossDemoReuse vs CompactLAM vs Pure LAM, plus G2-Min diagnostic).
  - Exp 3 (P0): Cross-Expert Behavior Representation Analysis on strictly test-only
    same-task, same-initial-state Teleop vs Oracle-GT execution pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
E22_ROOT = Path(__file__).resolve().parent
E22_OUTPUT_DIR = E22_ROOT / "outputs"
E22_CACHE_DIR = E22_OUTPUT_DIR / ".cache"
E22_ENCODERS_DIR = E22_OUTPUT_DIR / "encoders"
E22_POLICIES_DIR = E22_OUTPUT_DIR / "policies"
E22_EVAL_DIR = E22_OUTPUT_DIR / "eval"
E22_EXP3_DIR = E22_OUTPUT_DIR / "exp3_cross_expert"
E22_FIGURES_DIR = E22_OUTPUT_DIR / "figures"

# Strictly assigned physical GPUs selected by UUID per GEMINI.md
GPU_UUIDS: Dict[int, str] = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # NVIDIA RTX A6000 (48 GB), EGL 0
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # NVIDIA RTX A6000 (48 GB), EGL 1
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",  # NVIDIA RTX 6000D (85 GB), EGL 2
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",  # NVIDIA RTX 6000D (85 GB), EGL 4
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",  # NVIDIA RTX 6000D (85 GB), EGL 5
    6: "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",  # NVIDIA RTX PRO 6000 Blackwell (98 GB), EGL 6
}
GPU_EGL_IDS: Dict[int, int] = {0: 0, 1: 1, 2: 2, 4: 4, 5: 5, 6: 6}

# Shared architectural & training constants (100% matched to E21 X_Res_Vis / BPP_Scratch)
EMBED_DIM = 768
NUM_HEADS = 8
LOCAL_WINDOW_LEN = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_QUERY_TOKENS = 4
BEHAVIOR_STRIDE = 16
ACTION_HORIZON = 16
EXEC_HORIZON = 12
ACTION_DIM_10D = 10

# Fixed downstream optimization budget (6 equivalent full epochs at bs=256 = 32,178 steps)
FIXED_TOTAL_STEPS = 32178
STEPS_PER_FULL_EPOCH = 5363
VAL_EVERY_STEPS = 2681  # 0.5 equivalent epoch -> 12 validation checkpoints per run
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

# Action-label budgets (percent integers -> canonical directory keys)
# Note: 1% (~0.45 eps/task across 311 tasks) cannot sustain task coverage or >=2 eps/task
# cross-demo pairing, so it is intentionally excluded from the primary scaling curve.
ACTION_BUDGETS_PCT: Tuple[int, ...] = (5, 10, 25, 50, 100)
SUBSET_SEED = 2201
DEFAULT_POLICY_SEED = 42
DEFAULT_ENCODER_SEED = 42


@dataclass(frozen=True)
class E22MethodSpec:
    """Unified specification of every method evaluated in E22."""

    method_key: str
    display_name: str
    short_name: str
    arch_key: str  # "X_Res_Vis" for frozen encoders, "BPP_Scratch" for end-to-end
    encoder_ckpt: Optional[str]  # relative to REPO_ROOT; None for BPP_Scratch
    encoder_seed: Optional[int]
    uses_video_pretraining: bool
    uses_compact_manifold: bool
    uses_cv_geo: bool
    uses_cross_demo_reuse: bool
    uses_cycle_equiv: bool
    # Existing verified 100% seed42 E21 run (arch_key, model_key) if bit-identical
    e21_reuse_100_key: Optional[Tuple[str, str]] = None


E22_METHODS: Dict[str, E22MethodSpec] = {
    "e19_g2": E22MethodSpec(
        method_key="e19_g2",
        display_name="E19 G2 (CV-Geo URBE, Frozen)",
        short_name="G2 Full",
        arch_key="X_Res_Vis",
        encoder_ckpt="e18/outputs/p2_g2_crossview_geo/last_ema.pt",
        encoder_seed=42,
        uses_video_pretraining=True,
        uses_compact_manifold=True,
        uses_cv_geo=True,
        uses_cross_demo_reuse=True,
        uses_cycle_equiv=True,
        e21_reuse_100_key=("X_Res_Vis", "e19_g2"),
    ),
    "g2_no_reuse": E22MethodSpec(
        method_key="g2_no_reuse",
        display_name="G2-NoCrossDemoReuse (CV-Geo CompactLAM, Frozen)",
        short_name="G2-NoReuse",
        arch_key="X_Res_Vis",
        encoder_ckpt="e22/outputs/encoders/g2_no_reuse_s42/last_ema.pt",
        encoder_seed=42,
        uses_video_pretraining=True,
        uses_compact_manifold=True,
        uses_cv_geo=True,
        uses_cross_demo_reuse=False,
        uses_cycle_equiv=False,
    ),
    "a0_compact_lam": E22MethodSpec(
        method_key="a0_compact_lam",
        display_name="CompactLAM (A0, Frozen)",
        short_name="CompactLAM",
        arch_key="X_Res_Vis",
        encoder_ckpt="e18/outputs/p1_a0_compact_lam_s42/last_ema.pt",
        encoder_seed=42,
        uses_video_pretraining=True,
        uses_compact_manifold=True,
        uses_cv_geo=False,
        uses_cross_demo_reuse=False,
        uses_cycle_equiv=False,
        e21_reuse_100_key=("X_Res_Vis", "a0_compact_lam"),
    ),
    "e16_d1_pure_lam": E22MethodSpec(
        method_key="e16_d1_pure_lam",
        display_name="Pure LAM (E16-D1, Frozen)",
        short_name="Pure LAM",
        arch_key="X_Res_Vis",
        encoder_ckpt="e16/outputs/e16_d1_lam/last_ema.pt",
        encoder_seed=42,
        uses_video_pretraining=True,
        uses_compact_manifold=False,
        uses_cv_geo=False,
        uses_cross_demo_reuse=False,
        uses_cycle_equiv=False,
        e21_reuse_100_key=("X_Res_Vis", "e16_d1_pure_lam"),
    ),
    "random_init": E22MethodSpec(
        method_key="random_init",
        display_name="Random-Init Behavior Encoder (Frozen)",
        short_name="Random-Init",
        arch_key="X_Res_Vis",
        encoder_ckpt="e22/outputs/encoders/random_init_s42/last_ema.pt",
        encoder_seed=42,
        uses_video_pretraining=False,
        uses_compact_manifold=False,
        uses_cv_geo=False,
        uses_cross_demo_reuse=False,
        uses_cycle_equiv=False,
    ),
    "bpp_scratch": E22MethodSpec(
        method_key="bpp_scratch",
        display_name="BPP-Scratch (End-to-End, 154.3M)",
        short_name="BPP-Scratch",
        arch_key="BPP_Scratch",
        encoder_ckpt=None,
        encoder_seed=None,
        uses_video_pretraining=False,
        uses_compact_manifold=False,
        uses_cv_geo=False,
        uses_cross_demo_reuse=False,
        uses_cycle_equiv=False,
        e21_reuse_100_key=("BPP_Scratch", "e19_g2"),
    ),
    # Diagnostic causal intermediate for Exp 2 & Exp 3: G2 with Cross-Demo Reuse ONLY (no Cycle/Equiv)
    "g2_min_nocycle": E22MethodSpec(
        method_key="g2_min_nocycle",
        display_name="G2-Min (CV-Geo + Pure Reuse, No Cycle/Equiv)",
        short_name="G2-Min",
        arch_key="X_Res_Vis",
        encoder_ckpt="e19/outputs/p2_g2_min_nocycle/last_ema.pt",
        encoder_seed=42,
        uses_video_pretraining=True,
        uses_compact_manifold=True,
        uses_cv_geo=True,
        uses_cross_demo_reuse=True,
        uses_cycle_equiv=False,
    ),
    # 2x2 Factorial cell (Reuse OFF, Cycle+Equiv ON): CV-Geo + Self-FDM + Cycle + Equiv, ZERO B->A Reuse
    "g2_noreuse_cyceq": E22MethodSpec(
        method_key="g2_noreuse_cyceq",
        display_name="NoReuse+CycleEquiv (CV-Geo + Cycle/Equiv, No B->A Reuse)",
        short_name="NoReuse+CycEq",
        arch_key="X_Res_Vis",
        encoder_ckpt="e22/outputs/encoders/g2_noreuse_cyceq_s42/last_ema.pt",
        encoder_seed=42,
        uses_video_pretraining=True,
        uses_compact_manifold=True,
        uses_cv_geo=True,
        uses_cross_demo_reuse=False,
        uses_cycle_equiv=True,
    ),
}

EXP1_METHOD_KEYS: List[str] = [
    "e19_g2",
    "g2_no_reuse",
    "a0_compact_lam",
    "e16_d1_pure_lam",
    "random_init",
    "bpp_scratch",
]

EXP2_METHOD_KEYS: List[str] = [
    "e19_g2",
    "g2_min_nocycle",
    "g2_noreuse_cyceq",
    "g2_no_reuse",
    "a0_compact_lam",
    "e16_d1_pure_lam",
]

FACTORIAL_2X2_KEYS: List[str] = [
    "g2_no_reuse",       # (Reuse=0, CycEq=0)
    "g2_noreuse_cyceq",  # (Reuse=0, CycEq=1)
    "g2_min_nocycle",    # (Reuse=1, CycEq=0)
    "e19_g2",            # (Reuse=1, CycEq=1)
]

EXP3_ENCODER_KEYS: List[str] = [
    "e19_g2",
    "g2_min_nocycle",
    "g2_noreuse_cyceq",
    "g2_no_reuse",
    "a0_compact_lam",
    "e16_d1_pure_lam",
    "random_init",
]


def budget_tag(pct: int) -> str:
    return f"pct{int(pct):03d}"


def policy_dir_for(method_key: str, pct: int, seed: int = DEFAULT_POLICY_SEED) -> Path:
    return E22_POLICIES_DIR / method_key / budget_tag(pct) / f"seed{int(seed)}"


def eval_dir_for(method_key: str, pct: int, seed: int = DEFAULT_POLICY_SEED) -> Path:
    return E22_EVAL_DIR / method_key / budget_tag(pct) / f"seed{int(seed)}"
