"""D13.2 — Unified Multi-Dataset Behavior Encoder with Cross-Domain Reuse (`exp_d/d13_2/`).

Controlled 5-arm mixed-batch pretraining study on LIBERO + DROID 30K (32,000 steps, seed=42):
  - `d13_2_lam` : Mixed Batch (88 Chain + 40 Combo + 128 DROID), Pure LAM to 32K, ungated export
  - `d13_2_a`   : Mixed Batch, Same-Domain Reuse, Native 4K E0 Top-8 saliency
  - `d13_2_b`   : Mixed Batch, Global Cross-Domain Reuse, Native 4K E0 Top-8 saliency
  - `d13_2_c`   : Mixed Batch, Same-Domain Reuse, DINO adj-frame diff Top-2(cam0)+Top-6(cam1)
  - `d13_2_d`   : Mixed Batch, Global Cross-Domain Reuse, DINO adj-frame diff Top-2(cam0)+Top-6(cam1)

Strict invariants:
  - Frozen DINOv2 Reg-B/14 4x4 patches (`2 cams x 16 patches x 768D`), 0.80s behavior chunks
    (LIBERO 20Hz stride=4, DROID 15Hz stride=3 -> 5.0Hz, 4 subframes, 1.25Hz chunks).
  - Unmodified 42.57M (`42,573,312`) `D2SpatialBehaviorEncoder`, `W=0`, `32x768`, shared across
    all domains (zero Dataset ID Embedding, zero domain-specific heads, zero external teachers,
    zero action/task supervision).
  - Per-domain `target_y_rms` normalization keyed by Query domain.
  - All 5 branches strictly share the exact same 4K Stage-1 init, frozen 4K Anchor E0,
    per-domain `target_y_rms`, and deterministic mixed-batch sampling sequence.
  - Single frozen encoder checkpoint evaluated across LIBERO Combination (N=1,000),
    LIBERO Goal Chain (N=1,000), and RoboLab (Default 240 + Shifted 240 + Real-DROID 160).
    NO Counterfactual and NO NoDemo closed-loop evaluations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ANCHOR_GRAD_RATIO_TARGET,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_FFN_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXEC_HORIZON,
    EXP_ROOT,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    REPO_ROOT,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d13 import (
    D13_AUDIT_DIR,
    DROID_EP_ID_BASE,
    DROID_RAW_FPS,
    DROID_RAW_STRIDE,
    EXPECTED_ENCODER_PARAMS,
    EXPECTED_POLICY_TRAINABLE_PARAMS,
    HISTORICAL_BASELINES as D13_HISTORICAL_BASELINES,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_RAW_FPS,
    LIBERO_RAW_STRIDE,
    LIBERO_S4_CACHE_DIR,
    TARGET_CHUNK_HZ,
    TARGET_DT_SEC,
    TARGET_SAMPLED_HZ,
    TARGET_WINDOW_SEC,
    resolve_droid_cache_dir,
    resolve_model_artifacts as resolve_d13_model_artifacts,
)
from exp_d.d13.robolab import (
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_CACHE_DIR as D13_ROBOLAB_CACHE_DIR,
    ROBOLAB_DEMO_DIR as D13_ROBOLAB_DEMO_DIR,
    ROBOLAB_EVAL_DIR as D13_ROBOLAB_EVAL_DIR,
    ROBOLAB_EXEC_HORIZON,
    ROBOLAB_POLICY_DIR as D13_ROBOLAB_POLICY_DIR,
    ROBOLAB_PROPRIO_DIM,
    ROBOLAB_REAL_PROMPT_DIR as D13_ROBOLAB_REAL_PROMPT_DIR,
    ROBOLAB_STRIDE_5HZ,
    robolab_eval_dir as d13_robolab_eval_dir,
    robolab_policy_dir as d13_robolab_policy_dir,
)

# ---------------------------------------------------------------------------
# Isolated Output Paths under exp_d/d13_2/
# ---------------------------------------------------------------------------
D13_2_ROOT = Path(__file__).resolve().parent
D13_2_OUTPUT_DIR = D13_2_ROOT / "outputs"
D13_2_AUDIT_DIR = D13_2_OUTPUT_DIR / "audit"
D13_2_PRETRAIN_DIR = D13_2_OUTPUT_DIR / "pretrain"
D13_2_DIAG_DIR = D13_2_OUTPUT_DIR / "diagnostics"
D13_2_POLICY_DIR = D13_2_OUTPUT_DIR / "policies"
D13_2_EVAL_DIR = D13_2_OUTPUT_DIR / "eval"
D13_2_ROBOLAB_DIR = D13_2_OUTPUT_DIR / "robolab"
D13_2_ROBOLAB_CACHE_DIR = D13_2_ROBOLAB_DIR / "chunk_caches"
D13_2_ROBOLAB_REAL_PROMPT_DIR = D13_2_ROBOLAB_DIR / "real_prompts"
D13_2_ROBOLAB_POLICY_DIR = D13_2_ROBOLAB_DIR / "policies"
D13_2_ROBOLAB_EVAL_DIR = D13_2_ROBOLAB_DIR / "eval"
D13_2_TABLES_DIR = D13_2_OUTPUT_DIR / "tables"
D13_2_FIGURES_DIR = D13_2_OUTPUT_DIR / "figures"
D13_2_LOG_DIR = D13_2_OUTPUT_DIR / "logs"

PYTHON_BIN = Path(
    os.environ.get("D13_2_PYTHON_BIN", str(REPO_ROOT / "env" / "train" / "e4_chain" / "bin" / "python"))
)

# ---------------------------------------------------------------------------
# Phase 0 & Phase 1 Locked Training Protocol Constants
# ---------------------------------------------------------------------------
TOTAL_STEPS: int = 32_000
STAGE1_END: int = 4_000
STAGE2_END: int = 8_000
WARMUP_STEPS: int = int(round(PRETRAIN_WARMUP_PROPORTION * TOTAL_STEPS))  # 1,600
ANCHOR_CALIB_STEPS: Tuple[int, ...] = (4_250, 5_000, 8_500)
MILESTONE_STEPS: Tuple[int, ...] = (2_000, 4_000, 8_000, 16_000, 24_000, 32_000)

# Mixed Batch Composition (Global B = 256, 1:1 LIBERO:DROID)
MIXED_CHAIN_PER_BATCH: int = 88
MIXED_COMBO_PER_BATCH: int = 40
MIXED_LIBERO_PER_BATCH: int = MIXED_CHAIN_PER_BATCH + MIXED_COMBO_PER_BATCH  # 128
MIXED_DROID_PER_BATCH: int = 128
assert MIXED_LIBERO_PER_BATCH + MIXED_DROID_PER_BATCH == PRETRAIN_BATCH_SIZE == 256

# Domain & Source ID conventions (used ONLY for batch accounting, y_rms lookup, A/C mask & diagnostics)
DOMAIN_LIBERO: int = 0
DOMAIN_DROID: int = 1
SOURCE_LIBERO_CHAIN: int = 0
SOURCE_LIBERO_COMBO: int = 1
SOURCE_DROID: int = 2

# DINO Top-2+6 Active-Cell Selection Constants
DINO_TOP_K_CAM0: int = 2
DINO_TOP_K_CAM1: int = 6
assert DINO_TOP_K_CAM0 + DINO_TOP_K_CAM1 == TOP_K_ACTIVE_CELLS == 8

BENCHMARKS: Tuple[str, ...] = ("combination", "chain")
LIBERO_EVAL_PROTOCOLS: Tuple[str, ...] = ("default", "shifted")
ROBOLAB_EVAL_PROTOCOLS: Tuple[str, ...] = ("default", "shifted", "real_demo")

# ---------------------------------------------------------------------------
# Phase 2: Five-Experiment Matrix
# ---------------------------------------------------------------------------
D13_2_VARIANTS: Tuple[str, ...] = (
    "d13_2_lam",
    "d13_2_a",
    "d13_2_b",
    "d13_2_c",
    "d13_2_d",
)

D13_2_VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d13_2_lam": {
        "label": "D13.2-LAM (Mixed 32K, Pure LAM)",
        "short": "D13.2-LAM",
        "batch_mode": "mixed",
        "reuse_active": False,
        "active_cell_reuse": False,
        "routing_scope": "none",
        "saliency_mode": "none",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d13_2_a": {
        "label": "D13.2-A (Mixed, Same-Dom Reuse, E0 Native)",
        "short": "D13.2-A",
        "batch_mode": "mixed",
        "reuse_active": True,
        "active_cell_reuse": True,
        "routing_scope": "same_domain",
        "saliency_mode": "e0_native",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d13_2_b": {
        "label": "D13.2-B (Mixed, Global Reuse, E0 Native)",
        "short": "D13.2-B",
        "batch_mode": "mixed",
        "reuse_active": True,
        "active_cell_reuse": True,
        "routing_scope": "global",
        "saliency_mode": "e0_native",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d13_2_c": {
        "label": "D13.2-C (Mixed, Same-Dom Reuse, DINO Top-2+6)",
        "short": "D13.2-C",
        "batch_mode": "mixed",
        "reuse_active": True,
        "active_cell_reuse": True,
        "routing_scope": "same_domain",
        "saliency_mode": "dino_top2_6",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d13_2_d": {
        "label": "D13.2-D (Mixed, Global Reuse, DINO Top-2+6)",
        "short": "D13.2-D",
        "batch_mode": "mixed",
        "reuse_active": True,
        "active_cell_reuse": True,
        "routing_scope": "global",
        "saliency_mode": "dino_top2_6",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
}

HISTORICAL_FIVE_MODELS: Tuple[str, ...] = (
    "raw_125hz",
    "lam_base",
    "d3_cell_reuse",
    "d13_lam",
    "d13_reuse",
)

ALL_TEN_MODELS: Tuple[str, ...] = HISTORICAL_FIVE_MODELS + D13_2_VARIANTS


def ensure_dirs() -> None:
    for d in (
        D13_2_OUTPUT_DIR,
        D13_2_AUDIT_DIR,
        D13_2_PRETRAIN_DIR,
        D13_2_DIAG_DIR,
        D13_2_POLICY_DIR,
        D13_2_EVAL_DIR,
        D13_2_ROBOLAB_DIR,
        D13_2_ROBOLAB_CACHE_DIR,
        D13_2_ROBOLAB_REAL_PROMPT_DIR,
        D13_2_ROBOLAB_POLICY_DIR,
        D13_2_ROBOLAB_EVAL_DIR,
        D13_2_TABLES_DIR,
        D13_2_FIGURES_DIR,
        D13_2_LOG_DIR,
        D13_2_LOG_DIR / "slurm",
        D13_2_LOG_DIR / "matplotlib",
    ):
        d.mkdir(parents=True, exist_ok=True)


def stage1_dir(seed: int = DEFAULT_SEED) -> Path:
    return D13_2_PRETRAIN_DIR / "stage1_shared" / f"seed{seed}"


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED, milestone: Optional[str] = None) -> Path:
    base = D13_2_PRETRAIN_DIR / variant / f"seed{seed}"
    return (base / "milestones" / milestone) if milestone else base


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D13_2_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D13_2_EVAL_DIR / variant / benchmark / f"seed{seed}"


def robolab_chunk_cache_path(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key in HISTORICAL_FIVE_MODELS:
        return D13_ROBOLAB_CACHE_DIR / f"{model_key}_s{seed}_chunks_32x768.pt"
    return D13_2_ROBOLAB_CACHE_DIR / f"{model_key}_s{seed}_chunks_32x768.pt"


def robolab_real_prompts_path(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key in HISTORICAL_FIVE_MODELS:
        return D13_ROBOLAB_REAL_PROMPT_DIR / f"{model_key}_s{seed}_real_prompts_32x768.pt"
    return D13_2_ROBOLAB_REAL_PROMPT_DIR / f"{model_key}_s{seed}_real_prompts_32x768.pt"


def robolab_policy_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key in HISTORICAL_FIVE_MODELS:
        return d13_robolab_policy_dir(model_key, seed)
    return D13_2_ROBOLAB_POLICY_DIR / model_key / f"seed{seed}"


def robolab_eval_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    if model_key in HISTORICAL_FIVE_MODELS:
        return d13_robolab_eval_dir(model_key, seed)
    return D13_2_ROBOLAB_EVAL_DIR / model_key / f"seed{seed}"


def resolve_model_artifacts(model_key: str, seed: int = DEFAULT_SEED, milestone: Optional[str] = None) -> Dict[str, Any]:
    """Unified artifact resolver covering all 5 historical baselines + 5 new D13.2 variants."""
    if model_key in HISTORICAL_FIVE_MODELS:
        art = dict(resolve_d13_model_artifacts(model_key, seed=seed, milestone=milestone))
        art["robolab_chunk_cache"] = robolab_chunk_cache_path(model_key, seed)
        art["robolab_real_prompts"] = robolab_real_prompts_path(model_key, seed)
        art["robolab_policy"] = robolab_policy_dir(model_key, seed) / "best.pt"
        art["robolab_eval"] = robolab_eval_dir(model_key, seed)
        return art

    if model_key in D13_2_VARIANT_SPECS:
        spec = D13_2_VARIANT_SPECS[model_key]
        pre_dir = variant_pretrain_dir(model_key, seed, milestone=milestone)
        label = f"{spec['label']} @{milestone}" if milestone else spec["label"]
        short = f"{spec['short']}@{milestone}" if milestone else spec["short"]
        return {
            "label": label,
            "short": short,
            "data_regime": "libero_plus_droid30k_mixed_32k",
            "routing_scope": spec["routing_scope"],
            "saliency_mode": spec["saliency_mode"],
            "reuse_active": spec["reuse_active"],
            "encoder_ckpt": pre_dir / "encoder_ema.pt",
            "full_ckpt": pre_dir / "latest_full.pt",
            "chunk_cache": pre_dir / "chunk_cache_32x768.pt",
            "s42_policy": {
                bm: variant_policy_dir(model_key, bm, seed) / "best.pt"
                for bm in BENCHMARKS
            },
            "s42_eval": {
                bm: variant_eval_dir(model_key, bm, seed)
                for bm in BENCHMARKS
            },
            "robolab_chunk_cache": robolab_chunk_cache_path(model_key, seed),
            "robolab_real_prompts": robolab_real_prompts_path(model_key, seed),
            "robolab_policy": robolab_policy_dir(model_key, seed) / "best.pt",
            "robolab_eval": robolab_eval_dir(model_key, seed),
        }

    raise KeyError(f"Unknown model_key={model_key!r} (seed={seed}, milestone={milestone})")
