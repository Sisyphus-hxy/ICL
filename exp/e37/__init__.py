"""E37 — Self-Supervised In-Context Behavioral Metric Learning.

60K RGB-only multi-source pretraining (DROID 50,000 + LIBERO Gen 8,200 + RLBench 1,800)
with:
  - Single shared 42.55M LocalBehaviorEncoder preserving exact E36 1536D z_op (4 x 384) interface
  - ZERO CLIP Δv target for LAM or Reuse; ZERO external teachers (DINO/VGGT/CoTracker)
  - ZERO action, robot state, task ID, language, depth, pose, or contact inputs/supervision
  - 3-Stage Continuous Training (NO optimizer reset across stages):
      * Stage 1 (0 - 4K):    Self-generated Latent Dynamics LAM Bootstrap -> freeze Fixed Anchor E0
      * Stage 2 (4K - 6K):   Reuse Transition (w_lam: 1.0->0.1, w_reuse: 0.25->1.0, Anchor Loss ramp)
      * Stage 3 (6K - end):  Reuse-Dominant + Anchor Loss + Anti-Collapse + Implicit Behavioral Metric Learning
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E37_ROOT = Path(__file__).resolve().parent
E37_OUTPUT_DIR = E37_ROOT / "outputs"

E37_CACHE_DIR = E37_OUTPUT_DIR / "cache"
E37_DROID_CACHE_DIR = E37_CACHE_DIR / "droid_50k"
E37_MANIFEST_DIR = E37_OUTPUT_DIR / "manifest"
E37_ENCODERS_DIR = E37_OUTPUT_DIR / "encoders"
E37_REPR_DIR = E37_OUTPUT_DIR / "repr_eval"
E37_POLICIES_DIR = E37_OUTPUT_DIR / "policies"
E37_CLOSED_LOOP_DIR = E37_OUTPUT_DIR / "closed_loop"
E37_FIGURES_DIR = E37_OUTPUT_DIR / "figures"

DROID_ROOT = WORKSPACE_ROOT / "datasets" / "droid_1.0.1"
DROID_CLIP_CACHE_DIR = DROID_ROOT / "clip_cache"

# Architecture constants (strictly matching E36 1536D z_op interface)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
FUTURE_HORIZON = 16  # Non-overlapping future window [t+16, t+32), matches BEHAVIOR_STRIDE=16
BEHAVIOR_STRIDE = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536

# Dataset size targets (strictly 60,000 train samples)
TOTAL_TRAIN_SAMPLES = 60_000
DROID_TARGET_SAMPLES = 50_000
LIBERO_CHAIN_RATIO = 5714.0 / 8200.0  # Default 5,714 Chain / 2,486 Combination when RLBench=1,800

# 3-Stage schedule constants
STAGE1_END = 4000
STAGE2_END = 6000
FULL_PRETRAIN_STEPS = 24000  # 4K S1 + 2K S2 + 18K S3 (or configurable via CLI)

# Ablation & main run names
RUN_FULL = "e37_full_metric"
RUN_LAM_ONLY = "e37_ablation_lam_only"
RUN_LAM_REUSE = "e37_ablation_lam_reuse"
RUN_NO_ANCHOR = "e37_ablation_no_anchor"
ALL_RUN_NAMES = (RUN_FULL, RUN_LAM_ONLY, RUN_LAM_REUSE, RUN_NO_ANCHOR)

# Physical GPUs 0 & 1 (NVIDIA RTX A6000 x2, verified against GEMINI.md)
GPU0_SPEC: Dict[str, object] = {
    "physical_idx": 0,
    "uuid": "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",
    "cuda_default_idx": 5,
    "egl_id": 0,
    "name": "NVIDIA RTX A6000",
}

GPU1_SPEC: Dict[str, object] = {
    "physical_idx": 1,
    "uuid": "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",
    "cuda_default_idx": 6,
    "egl_id": 1,
    "name": "NVIDIA RTX A6000",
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
    "E37_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)

PARQUET_PYTHON = _resolve_python(
    "E37_PARQUET_PYTHON",
    (
        WORKSPACE_ROOT / "ContextFlow" / ".venv" / "bin" / "python",
        WORKSPACE_ROOT / "openpi" / ".venv" / "bin" / "python",
    ),
)


def encoder_dir(run_name: str = RUN_FULL, seed: int = 42) -> Path:
    return E37_ENCODERS_DIR / str(run_name) / f"seed_{int(seed)}"


def encoder_ckpt(run_name: str = RUN_FULL, seed: int = 42) -> Path:
    return encoder_dir(run_name, seed) / "last_ema.pt"


def policy_dir(benchmark: str, budget_tag: str, run_name: str = RUN_FULL, seed: int = 42) -> Path:
    return E37_POLICIES_DIR / str(benchmark) / str(budget_tag) / str(run_name) / f"seed_{int(seed)}"


def ensure_dirs() -> None:
    for d in (
        E37_OUTPUT_DIR,
        E37_CACHE_DIR,
        E37_DROID_CACHE_DIR,
        E37_MANIFEST_DIR,
        E37_ENCODERS_DIR,
        E37_REPR_DIR,
        E37_POLICIES_DIR,
        E37_CLOSED_LOOP_DIR,
        E37_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
