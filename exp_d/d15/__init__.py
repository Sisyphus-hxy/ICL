"""D15 — Action-Label Efficiency of Frozen Behavior Encoders (`exp_d/d15/`).

Evaluates whether purely visual, action-free Behavior Encoder pretraining (`D13.2-A`) achieves
matching closed-loop success rates with fewer downstream action-labeled trajectories than:
  1. `raw_125hz`  : Pure DINOv2 1.25Hz (4-frame mean-pooled 4x4 patches, 32x768)
  2. `d13_2_lam`  : D13.2-LAM (Mixed LIBERO+DROID30K Pure LAM 32K, frozen 32x768)
  3. `d13_2_a`    : D13.2-A / Ours (Mixed Same-Domain Active-Cell Reuse 32K, frozen 32x768)

Strict protocol invariants:
  - All seed=42; zero encoder/policy/loss modifications; zero hyperparameter sweeping.
  - Strictly nested task-stratified action-label budgets:
      * LIBERO Combination : 5% (369) ⊂ 10% (738) ⊂ 20% (1,476)
      * LIBERO Goal Chain  : 5% (700) ⊂ 10% (1,400) ⊂ 20% (2,799)
      * RoboLab Sim        : 5 demos/task (50) ⊂ 10 demos/task (100) ⊂ 30 demos/task (300)
  - All 3 models share bit-identical trajectory IDs, pairing pools, validation splits, test
    initial states, prompts, training schedules, and validation selection rules.
  - Action/proprio normalizers fitted strictly on the budget's training trajectories only.
  - Reuses 9 verified historical runs (LIBERO 5% S5 + RoboLab 30 demos/task on Isaac Sim 6.0.1)
    and runs 18 new trainings + closed-loop evaluations (9 Phase 1 + 9 Phase 2), totaling 27 runs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_VAL_DDIM_SAMPLES,
    DEFAULT_VAL_SEED,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    EXEC_HORIZON,
    EXP_ROOT,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
    UNET_DOWN_DIMS,
)
from exp_d.d0_2_slim4x4 import CHAIN_CLIP_CACHE_DIR, CHAIN_SUBSET_MANIFEST
from exp_d.d5_2 import D52_OUTPUT_DIR
from exp_d.d13 import EXPECTED_POLICY_TRAINABLE_PARAMS
from exp_d.d13.robolab import (
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_CACHE_DIR as D13_ROBOLAB_CACHE_DIR,
    ROBOLAB_EXEC_HORIZON,
    ROBOLAB_POLICY_DIR as D13_ROBOLAB_POLICY_DIR,
    ROBOLAB_PROPRIO_DIM,
    ROBOLAB_STRIDE_5HZ,
)
from exp_d.d13_2 import (
    D13_2_EVAL_DIR,
    D13_2_POLICY_DIR,
    D13_2_PRETRAIN_DIR,
    D13_2_ROBOLAB_CACHE_DIR,
    D13_2_ROBOLAB_EVAL_DIR,
    D13_2_ROBOLAB_POLICY_DIR,
)

# ---------------------------------------------------------------------------
# Isolated Output Paths under exp_d/d15/
# ---------------------------------------------------------------------------
D15_ROOT = Path(__file__).resolve().parent
D15_OUTPUT_DIR = D15_ROOT / "outputs"
D15_MANIFEST_DIR = D15_OUTPUT_DIR / "manifests"
D15_CACHE_DIR = D15_OUTPUT_DIR / "caches"
D15_POLICY_DIR = D15_OUTPUT_DIR / "policies"
D15_EVAL_DIR = D15_OUTPUT_DIR / "eval"
D15_TABLES_DIR = D15_OUTPUT_DIR / "tables"
D15_FIGURES_DIR = D15_OUTPUT_DIR / "figures"
D15_LOG_DIR = D15_OUTPUT_DIR / "logs"

PYTHON_BIN = Path(
    os.environ.get(
        "D15_PYTHON_BIN",
        str(
            REPO_ROOT / "env" / "train" / "e4_chain" / "bin" / "python"
            if (REPO_ROOT / "env" / "train" / "e4_chain" / "bin" / "python").is_file()
            else REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"
        ),
    )
)
ROBOLAB_RUN_SH = REPO_ROOT / "robolab_env" / "run.sh"
SHARED_ROBOLAB_P4X4_BANK = D13_ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt"
SHARED_ROBOLAB_MANIFEST = D13_ROBOLAB_CACHE_DIR / "dataset_manifest.json"

EXPECTED_DROID_POLICY_PARAMS: int = 38_472_425

# ---------------------------------------------------------------------------
# Three Frozen Models
# ---------------------------------------------------------------------------
D15_MODELS: Tuple[str, ...] = ("raw_125hz", "d13_2_lam", "d13_2_a")

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "raw_125hz": {
        "label": "Pure DINO 1.25Hz",
        "short": "Pure DINO",
        "color": "#718096",
        "marker": "s",
        "encoder_ckpt": None,
        "d13_2_libero_chunk_cache": None,
        "robolab_chunk_cache": D13_ROBOLAB_CACHE_DIR / "raw_125hz_s42_chunks_32x768.pt",
    },
    "d13_2_lam": {
        "label": "D13.2-LAM (Mixed LAM)",
        "short": "D13.2-LAM",
        "color": "#e53e3e",
        "marker": "^",
        "encoder_ckpt": D13_2_PRETRAIN_DIR / "d13_2_lam" / "seed42" / "encoder_ema.pt",
        "d13_2_libero_chunk_cache": D13_2_PRETRAIN_DIR / "d13_2_lam" / "seed42" / "chunk_cache_32x768.pt",
        "robolab_chunk_cache": D13_2_ROBOLAB_CACHE_DIR / "d13_2_lam_s42_chunks_32x768.pt",
    },
    "d13_2_a": {
        "label": "D13.2-A (Ours)",
        "short": "Ours (D13.2-A)",
        "color": "#2b6cb0",
        "marker": "o",
        "encoder_ckpt": D13_2_PRETRAIN_DIR / "d13_2_a" / "seed42" / "encoder_ema.pt",
        "d13_2_libero_chunk_cache": D13_2_PRETRAIN_DIR / "d13_2_a" / "seed42" / "chunk_cache_32x768.pt",
        "robolab_chunk_cache": D13_2_ROBOLAB_CACHE_DIR / "d13_2_a_s42_chunks_32x768.pt",
    },
}

# ---------------------------------------------------------------------------
# Benchmark & Budget Registry (27 total cells = 9 historical + 9 Phase 1 + 9 Phase 2)
# ---------------------------------------------------------------------------
BENCHMARKS: Tuple[str, ...] = ("combination", "chain", "robolab")
LIBERO_BENCHMARKS: Tuple[str, ...] = ("combination", "chain")
EVAL_PROTOCOLS: Tuple[str, ...] = ("default", "shifted")

# Budget schedules: scale total_steps for larger data to avoid undertraining while preserving
# checkpoints at original training steps, and use denser validation on smaller RoboLab budgets
# so val-MSE early stopping prevents overfitting identically across all 3 models.
BUDGET_SPECS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "combination": {
        "pct005": {
            "label": "5%",
            "phase": 0,
            "is_historical": True,
            "target_episodes": 369,
            "nominal_pct": 5.0,
            "total_steps": COMBO_TOTAL_STEPS,  # 20,000
            "orig_steps": COMBO_TOTAL_STEPS,
            "val_every": COMBO_VAL_EVERY,  # 2,000
        },
        "pct010": {
            "label": "10%",
            "phase": 1,
            "is_historical": False,
            "target_episodes": 738,
            "nominal_pct": 10.0,
            "total_steps": 30_000,  # 1.5x orig -> ~227 passes
            "orig_steps": COMBO_TOTAL_STEPS,
            "val_every": 2_000,
        },
        "pct020": {
            "label": "20%",
            "phase": 2,
            "is_historical": False,
            "target_episodes": 1_476,
            "nominal_pct": 20.0,
            "total_steps": 40_000,  # 2.0x orig -> ~152 passes
            "orig_steps": COMBO_TOTAL_STEPS,
            "val_every": 2_000,
        },
    },
    "chain": {
        "pct005": {
            "label": "5%",
            "phase": 0,
            "is_historical": True,
            "target_episodes": 700,
            "nominal_pct": 5.0,
            "total_steps": CHAIN_TOTAL_STEPS,  # 32,178
            "orig_steps": CHAIN_TOTAL_STEPS,
            "val_every": CHAIN_VAL_EVERY,  # 2,681
        },
        "pct010": {
            "label": "10%",
            "phase": 1,
            "is_historical": False,
            "target_episodes": 1_400,
            "nominal_pct": 10.0,
            "total_steps": 48_267,  # 1.5x orig -> ~151 passes
            "orig_steps": CHAIN_TOTAL_STEPS,
            "val_every": CHAIN_VAL_EVERY,  # 2,681 (+ explicit eval at 32,178)
        },
        "pct020": {
            "label": "20%",
            "phase": 2,
            "is_historical": False,
            "target_episodes": 2_799,
            "nominal_pct": 20.0,
            "total_steps": 64_356,  # 2.0x orig -> ~101 passes
            "orig_steps": CHAIN_TOTAL_STEPS,
            "val_every": CHAIN_VAL_EVERY,  # 2,681 (+ explicit eval at 32,178)
        },
    },
    "robolab": {
        "d05": {
            "label": "5 demos/task",
            "phase": 2,
            "is_historical": False,
            "demos_per_task": 5,
            "target_episodes": 50,
            "total_steps": 20_000,
            "orig_steps": 20_000,
            "val_every": 1_000,  # dense val early-stopping prevents low-data overfitting
        },
        "d10": {
            "label": "10 demos/task",
            "phase": 1,
            "is_historical": False,
            "demos_per_task": 10,
            "target_episodes": 100,
            "total_steps": 20_000,
            "orig_steps": 20_000,
            "val_every": 1_000,
        },
        "d30": {
            "label": "30 demos/task",
            "phase": 0,
            "is_historical": True,
            "demos_per_task": 30,
            "target_episodes": 300,
            "total_steps": 20_000,
            "orig_steps": 20_000,
            "val_every": 2_000,
        },
    },
}

BUDGET_ORDER: Dict[str, Tuple[str, ...]] = {
    "combination": ("pct005", "pct010", "pct020"),
    "chain": ("pct005", "pct010", "pct020"),
    "robolab": ("d05", "d10", "d30"),
}

COMBO_SPLIT_SEED: int = 15001
ROBOLAB_SPLIT_SEED: int = 15002


def ensure_dirs() -> None:
    for d in (
        D15_OUTPUT_DIR,
        D15_MANIFEST_DIR,
        D15_CACHE_DIR,
        D15_POLICY_DIR,
        D15_EVAL_DIR,
        D15_TABLES_DIR,
        D15_FIGURES_DIR,
        D15_LOG_DIR,
        D15_LOG_DIR / "matplotlib",
    ):
        d.mkdir(parents=True, exist_ok=True)


def d15_libero_chunk_cache_path(model: str, seed: int = DEFAULT_SEED) -> Path:
    return D15_CACHE_DIR / f"{model}_s{seed}_libero_upto20pct_32x768.pt"


def split_manifest_path(benchmark: str) -> Path:
    return D15_MANIFEST_DIR / f"{benchmark}_splits.json"


def policy_dir(benchmark: str, budget: str, model: str, seed: int = DEFAULT_SEED) -> Path:
    """Resolve policy directory (historical read-only path for Phase 0; D15 path for Phase 1/2)."""
    spec = BUDGET_SPECS[benchmark][budget]
    if spec["is_historical"]:
        if benchmark in ("combination", "chain"):
            if model == "raw_125hz":
                return D52_OUTPUT_DIR / "dense_5hz" / "policies" / "base_1_25hz" / benchmark / f"seed{seed}"
            return D13_2_POLICY_DIR / model / benchmark / f"seed{seed}"
        # RoboLab 30 demos/task
        if model == "raw_125hz":
            return D13_ROBOLAB_POLICY_DIR / "raw_125hz" / f"seed{seed}"
        return D13_2_ROBOLAB_POLICY_DIR / model / f"seed{seed}"
    return D15_POLICY_DIR / benchmark / budget / model / f"seed{seed}"


def eval_dir(benchmark: str, budget: str, model: str, seed: int = DEFAULT_SEED) -> Path:
    """Resolve closed-loop eval directory (historical read-only path for Phase 0; D15 path for Phase 1/2)."""
    spec = BUDGET_SPECS[benchmark][budget]
    if spec["is_historical"]:
        if benchmark in ("combination", "chain"):
            if model == "raw_125hz":
                return D52_OUTPUT_DIR / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / benchmark / f"seed{seed}"
            return D13_2_EVAL_DIR / model / benchmark / f"seed{seed}"
        # RoboLab 30 demos/task on Isaac Sim 6.0.1 ONLY!
        if model == "raw_125hz":
            return D13_2_ROBOLAB_EVAL_DIR.parent / "eval_hist_isaac6" / "raw_125hz" / f"seed{seed}"
        return D13_2_ROBOLAB_EVAL_DIR / model / f"seed{seed}"
    return D15_EVAL_DIR / benchmark / budget / model / f"seed{seed}"
