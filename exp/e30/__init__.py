"""E30 — Cross-Benchmark Transfer of Behavioral Encoder.

Evaluates whether E29's frozen Reuse-only Behavior Encoder (`B_reuse`, Reuse ON, Compat OFF)
transfers better than G2 Base (`A_base`, Reuse OFF, Compat OFF) to two out-of-benchmark
downstream settings WITHOUT modifying the encoder, WITHOUT Compatibility loss, WITHOUT
E26/E27 Reranker or E28 Memory Adapter, and WITHOUT reusing any BPP Chain/Combination
policy weights:

  - Benchmark A: LIBERO-Gen Spatial Combination
      * Train: 164 tasks (`libero_spatial_selected_combinations_inverse_view`), 5% stratified S5
      * Test : 10 unseen Pick-Place combination tasks (`libero_spatial_selected_combinations_view`)
  - Benchmark B: RLBench-18 (PerAct 18 tasks, cross-simulator CoppeliaSim)
      * Train: 18 tasks (`train` split), 5% stratified S5 (90 episodes = 5/task)
      * Val  : 18 tasks (`val` split, 270 episodes)
      * Test : 18 tasks (`test` split, closed-loop CoppeliaSim evaluation)

Strictly frozen E29 `LocalBehaviorEncoder` checkpoints (`seed_42`, `seed_101`, `seed_202`)
preserving the exact `(M, 4, 768)` behavior token interface.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
E30_ROOT = Path(__file__).resolve().parent
E30_OUTPUT_DIR = E30_ROOT / "outputs"

E30_AUDIT_DIR = E30_OUTPUT_DIR / "audit"
E30_CACHE_DIR = E30_OUTPUT_DIR / "cache"
E30_PROBES_DIR = E30_OUTPUT_DIR / "probes"
E30_COMBO_DIR = E30_OUTPUT_DIR / "combination"
E30_RLBENCH_DIR = E30_OUTPUT_DIR / "rlbench"
E30_FIGURES_DIR = E30_OUTPUT_DIR / "figures"

# E29 frozen encoder checkpoints (3 paired seeds, A_base vs B_reuse only)
E29_ENCODERS_DIR = REPO_ROOT / "e29" / "outputs" / "encoders"
E29_EVAL_REPR_DIR = REPO_ROOT / "e29" / "outputs" / "eval_repr"
E18_RLBENCH_CACHE_DIR = REPO_ROOT / "e18" / "outputs" / "generalization_cache" / "rlbench_18"

CELLS: Tuple[str, ...] = ("A_base", "B_reuse")
SEEDS: Tuple[int, ...] = (42, 101, 202)

# Benchmark A: LIBERO-Gen Spatial Combination paths
LIBERO_DATA_ROOT = WORKSPACE_ROOT / "bpp" / "datasets" / "libero"
LIBERO_COVERAGE_ROOT = WORKSPACE_ROOT / "bpp" / "datasets" / "libero_coverage"
COMBO_TRAIN_SPLIT = "libero_spatial_selected_combinations_inverse_view"
COMBO_TEST_SPLIT = "libero_spatial_selected_combinations_view"
COMBO_BDDL_DIR = (
    WORKSPACE_ROOT
    / "bpp/src/behavior_prompting/train_network/env/libero/bddl_files"
    / COMBO_TEST_SPLIT
)
COMBO_INIT_DIR = (
    WORKSPACE_ROOT
    / "bpp/src/behavior_prompting/train_network/env/libero/init_files"
    / COMBO_TEST_SPLIT
)
COMBO_TRAIN_BDDL_DIR = (
    WORKSPACE_ROOT
    / "bpp/src/behavior_prompting/train_network/env/libero/bddl_files"
    / COMBO_TRAIN_SPLIT
)
CHAIN_TEST_BDDL_DIR = (
    WORKSPACE_ROOT
    / "bpp/src/behavior_prompting/train_network/env/libero/bddl_files"
    / "libero_goal_chain_selected_view"
)

# Benchmark B: RLBench-18 paths
RLBENCH_ARCHIVE_ROOT = WORKSPACE_ROOT / "datasets" / "rlbench" / "peract" / "archives"
RLBENCH_RUN_SH = WORKSPACE_ROOT / "rlbench_env" / "run.sh"
RLBENCH_PYTHON = WORKSPACE_ROOT / "rlbench_env" / "env" / "bin" / "python"

# Architecture constants (identical to E21/E24/E29)
EMBED_DIM = 768
LOCAL_WINDOW_LEN = 16
BEHAVIOR_STRIDE = 16
NUM_BEHAVIOR_TOKENS = 4
NUM_QUERY_TOKENS = 4
NUM_HEADS = 8
OP_DIM = 384
ACTION_HORIZON = 16
ACTION_DIM_10D = 10
ACTION_DIM_7D = 7
FIXED_DONOR_K = 8

# Physical GPU 3, 4, 5 UUID & EGL mapping (verified in GEMINI.md)
GPU_SPECS: Dict[int, Dict[str, object]] = {
    3: {
        "uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
        "cuda_default_idx": 2,
        "egl_id": 3,
        "name": "RTX 6000D",
    },
    4: {
        "uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
        "cuda_default_idx": 3,
        "egl_id": 4,
        "name": "RTX 6000D",
    },
    5: {
        "uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",
        "cuda_default_idx": 4,
        "egl_id": 5,
        "name": "RTX 6000D",
    },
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
    "E30_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)
LIBERO_PYTHON = _resolve_python(
    "E30_LIBERO_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)


def e29_encoder_ckpt(cell: str, seed: int) -> Path:
    if cell not in CELLS:
        raise ValueError(f"E30 only evaluates {CELLS}, got {cell!r}")
    p = E29_ENCODERS_DIR / cell / f"seed_{int(seed)}" / "last_ema.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing E29 encoder checkpoint: {p}")
    return p


def combo_policy_dir(cell: str, seed: int) -> Path:
    return E30_COMBO_DIR / "policies" / cell / f"seed_{int(seed)}"


def combo_eval_dir(cell: str, seed: int) -> Path:
    return E30_COMBO_DIR / "eval" / cell / f"seed_{int(seed)}"


def rlbench_policy_dir(cell: str, seed: int) -> Path:
    return E30_RLBENCH_DIR / "policies" / cell / f"seed_{int(seed)}"


def rlbench_eval_dir(cell: str, seed: int) -> Path:
    return E30_RLBENCH_DIR / "eval" / cell / f"seed_{int(seed)}"


def get_combo_test_tasks() -> list[str]:
    tasks = sorted(p.stem for p in COMBO_BDDL_DIR.glob("*.bddl"))
    if len(tasks) != 10:
        raise RuntimeError(f"Expected 10 Combination test tasks in {COMBO_BDDL_DIR}, found {len(tasks)}")
    return tasks
