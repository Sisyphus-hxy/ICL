"""E41 — Task-Constrained Cross-Demo Reuse.

Builds cleanly on E38-B (`dynamic_input=False`, `dynamic_target=True`, `alpha=0.5`,
Metric Loss strictly OFF, zero modifications to `exp/e38/` or `exp/e37/`) using ONLY
the 3 manipulation datasets (LIBERO Chain + LIBERO Combination + RLBench-18; DROID excluded).

Core modification — Reuse candidate pool:
    D_i = { j | task_j = task_i, episode_j != episode_i }

5 controlled ablation arms branching from the bit-identical 3-dataset Stage-1 4K checkpoint
(`stage1_4000.pt`), sharing identical encoder init, task-grouped batch stream (`B=256`,
16 tasks x 16 clips/task = 144 Chain + 64 Combo + 48 RLBench), steps, effective donor count
(`K=8`), and loss scale:
  - `no_reuse`      : Cross-demo Reuse OFF (continuous Base LAM)
  - `global_router` : 3-dataset E38-B (full-batch cross-episode Router Top-K)
  - `group_random`  : Same-task cross-episode uniform Random K donors + random Top-1
  - `group_router`  : Same-task cross-episode E38-B Router Top-K (Core Method)
  - `group_cos`     : Same-task cross-episode Cosine Top-K (lightweight control)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E41_ROOT = Path(__file__).resolve().parent
E41_OUTPUT_DIR = E41_ROOT / "outputs"

E41_AUDIT_DIR = E41_OUTPUT_DIR / "task_audit"
E41_ENCODERS_DIR = E41_OUTPUT_DIR / "encoders"
E41_EVAL_DIR = E41_OUTPUT_DIR / "eval"
E41_POLICIES_DIR = E41_OUTPUT_DIR / "policies"
E41_CLOSED_LOOP_DIR = E41_OUTPUT_DIR / "closed_loop"
E41_FIGURES_DIR = E41_OUTPUT_DIR / "figures"

# Architecture & protocol constants (exact E38-B match)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
FUTURE_HORIZON = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
Z_OP_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536
STATIC_ALPHA = 0.5

# Task-grouped batching: 16 tasks x 16 clips/task = 256 global batch
# Proportional to 3-dataset 10,000 train episodes:
#   Chain 5,714 (57.14%) -> 9 tasks x 16 = 144 (56.25%)
#   Combo 2,486 (24.86%) -> 4 tasks x 16 =  64 (25.00%)
#   RLBench 1,800 (18.00%) -> 3 tasks x 16 = 48 (18.75%)
DATASET_NAMES: Tuple[str, ...] = ("libero_chain", "libero_combination", "rlbench")
TASKS_PER_BATCH: Tuple[int, int, int] = (9, 4, 3)
CLIPS_PER_TASK = 16
GLOBAL_BATCH_SIZE = sum(TASKS_PER_BATCH) * CLIPS_PER_TASK  # 256
# Effective Top-K donor count matched across ALL Reuse arms (<= min |D_i| = 8 even for train_cov2!)
TOP_K_DONORS = 8

STAGE1_END = 4000
STAGE2_END = 6000
DIAG_STEPS = 8000
FULL_PRETRAIN_STEPS = 24000

VARIANT_SPECS: Dict[str, Dict[str, object]] = {
    "no_reuse": {
        "label": "No-Reuse (Base LAM)",
        "reuse_mode": "none",
        "use_reuse": False,
        "group_constrained": False,
    },
    "global_router": {
        "label": "Global-Router (3DS E38-B)",
        "reuse_mode": "global_router",
        "use_reuse": True,
        "group_constrained": False,
    },
    "group_random": {
        "label": "Group-Random",
        "reuse_mode": "group_random",
        "use_reuse": True,
        "group_constrained": True,
    },
    "group_router": {
        "label": "Group-Router (Core)",
        "reuse_mode": "group_router",
        "use_reuse": True,
        "group_constrained": True,
    },
    "group_cos": {
        "label": "Group-Cos (Top-K)",
        "reuse_mode": "group_cos",
        "use_reuse": True,
        "group_constrained": True,
    },
}
VARIANT_ORDER: Tuple[str, ...] = (
    "no_reuse",
    "global_router",
    "group_random",
    "group_router",
    "group_cos",
)

# Physical GPUs 4 & 5 assigned for E41 (verified against GEMINI.md & nvidia-smi)
GPU_SPECS: Dict[int, Dict[str, object]] = {
    4: {
        "physical_idx": 4,
        "uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
        "cuda_default_idx": 3,
        "egl_id": 4,
        "name": "NVIDIA RTX 6000D",
    },
    5: {
        "physical_idx": 5,
        "uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",
        "cuda_default_idx": 4,
        "egl_id": 5,
        "name": "NVIDIA RTX 6000D",
    },
}


def stage1_dir(seed: int = 42) -> Path:
    return E41_ENCODERS_DIR / "stage1_shared" / f"seed_{int(seed)}"


def stage1_ckpt(seed: int = 42) -> Path:
    return stage1_dir(seed) / f"stage1_{STAGE1_END}.pt"


def encoder_dir(variant: str, seed: int = 42) -> Path:
    return E41_ENCODERS_DIR / str(variant) / f"seed_{int(seed)}"


def encoder_ckpt(variant: str, step_tag: str = "last_ema", seed: int = 42) -> Path:
    return encoder_dir(variant, seed) / f"{step_tag}.pt"


def ensure_dirs() -> None:
    for d in (
        E41_OUTPUT_DIR,
        E41_AUDIT_DIR,
        E41_ENCODERS_DIR,
        E41_EVAL_DIR,
        E41_POLICIES_DIR,
        E41_CLOSED_LOOP_DIR,
        E41_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
