"""D13 — Universal Behavior Encoder: LIBERO + DROID 30K (`exp_d/d13/`).

Independent multi-source self-supervised Behavior Encoder scaling study comparing:
  - `d13_lam`   : LIBERO + DROID 30K, original LAM_Base (`D2BehaviorModel`, Reuse OFF)
  - `d13_reuse` : LIBERO + DROID 30K, original D3-CellReuse (`D3BehaviorModel`, Active-Cell
                  Top-8, Global Router K=16, Per-Cell FiLM, export bg_floor=0.05)

Strict invariants inherited from D2 / D3 / D12:
  - Frozen DINOv2 Reg-B/14, 4x4 spatial patches (`2 cams x 16 patches x 768D`).
  - Original 42.57M (`42,573,312`) `D2SpatialBehaviorEncoder` shared across all domains.
  - `W = 0`, 0.80s behavior window, 4 sampled frames @ 5.0 Hz (`dt = 0.20s`), 1.25 Hz chunks.
  - Unified dual-view `32 x 768` (`[z_ctx (384D), z_op (384D)]`) export interface.
  - Purely visual self-supervised pretraining (zero actions, language, task IDs, or robot state).
  - Shared multi-source Stage-1 LAM initialization and multi-source frozen Anchor `E0`.
  - Unmodified 37.54M (`37,539,051`) `D2CompactPolicy` (`seed=42`, 5% S5, `H_pred=16`, `H_exec=12`)
    and official LIBERO Combination + Goal Chain `N=1,000 + CF + NoDemo` protocols.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ANCHOR_GRAD_RATIO_TARGET,
    CHAIN_CLIPS_PER_BATCH,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
    D2_EVAL_DIR,
    D2_POLICY_DIR,
    D2_PRETRAIN_DIR,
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
    FULL_PRETRAIN_STEPS as BASE_LIBERO_TOTAL_STEPS,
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
    STAGE1_END as BASE_LIBERO_STAGE1_STEPS,
    STAGE2_END as BASE_LIBERO_STAGE2_STEPS,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D3_EVAL_DIR,
    D3_POLICY_DIR,
    D3_PRETRAIN_DIR,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d5_2 import D52_OUTPUT_DIR

D13_ROOT = Path(__file__).resolve().parent
D13_OUTPUT_DIR = D13_ROOT / "outputs"
D13_AUDIT_DIR = D13_OUTPUT_DIR / "audit"
D13_PRETRAIN_DIR = D13_OUTPUT_DIR / "pretrain"
D13_DIAG_DIR = D13_OUTPUT_DIR / "diagnostics"
D13_POLICY_DIR = D13_OUTPUT_DIR / "policies"
D13_EVAL_DIR = D13_OUTPUT_DIR / "eval"
D13_TABLES_DIR = D13_OUTPUT_DIR / "tables"
D13_FIGURES_DIR = D13_OUTPUT_DIR / "figures"
D13_LOG_DIR = D13_OUTPUT_DIR / "logs"

# Environment-overridable paths (cache & runtime env can be pointed cleanly once ready)
PYTHON_BIN = Path(
    os.environ.get("D13_PYTHON_BIN", str(REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"))
)
LIBERO_P4X4_CACHE_DIR = Path(os.environ.get("D13_LIBERO_P4X4_DIR", str(DINOV2_P4X4_CACHE_DIR)))
LIBERO_S4_CACHE_DIR = Path(os.environ.get("D13_LIBERO_S4_DIR", str(DINOV2_S4_CACHE_DIR)))
DROID_RAW_ROOT = Path(os.environ.get("D13_DROID_RAW_ROOT", str(REPO_ROOT / "datasets" / "droid_1.0.1")))

# Candidate default locations for the prepared DROID 30K DINOv2 4x4 patch cache
DROID_CACHE_CANDIDATES: Tuple[Path, ...] = (
    REPO_ROOT / "caches" / "dinov2_reg_b14_s3_p4x4_droid30k",
    REPO_ROOT / "caches" / "dinov2_reg_b14_s3_p4x4_droid_30k",
    REPO_ROOT / "caches" / "dinov2_reg_b14_p4x4_droid30k",
    REPO_ROOT / "caches" / "dinov2_reg_b14_p4x4_droid_30k",
    REPO_ROOT / "caches" / "dinov2_reg_b14_s3_p4x4_droid",
    REPO_ROOT / "caches" / "droid_30k_dinov2_p4x4",
    REPO_ROOT / "caches" / "droid30k_dinov2_p4x4",
)


def resolve_droid_cache_dir(explicit: Optional[Path] = None) -> Path:
    """Resolve DROID 30K DINOv2 4x4 cache directory from CLI arg, env var, or `caches/*droid*`."""
    if explicit is not None:
        return Path(explicit)
    env_p = os.environ.get("D13_DROID_CACHE_DIR", "").strip()
    if env_p:
        return Path(env_p)
    for cand in DROID_CACHE_CANDIDATES:
        if cand.is_dir():
            return cand
    caches_root = REPO_ROOT / "caches"
    if caches_root.is_dir():
        matches = sorted(
            p for p in caches_root.iterdir()
            if p.is_dir() and "droid" in p.name.lower() and "4x4" in p.name.lower()
        )
        if matches:
            return matches[0]
        matches_any = sorted(
            p for p in caches_root.iterdir() if p.is_dir() and "droid" in p.name.lower()
        )
        if matches_any:
            return matches_any[0]
    return DROID_CACHE_CANDIDATES[0]


# Physical time alignment contract (shared across LIBERO 20 FPS and DROID 15 FPS)
TARGET_WINDOW_SEC: float = 0.80
TARGET_SAMPLED_HZ: float = 5.0
TARGET_DT_SEC: float = 1.0 / TARGET_SAMPLED_HZ  # 0.20s between consecutive sampled frames
TARGET_CHUNK_HZ: float = 1.25  # 4 sampled frames = 0.80s -> 1.25 Hz
LIBERO_RAW_FPS: float = 20.0
LIBERO_RAW_STRIDE: int = 4     # 20 / 4 = 5.0 Hz
DROID_RAW_FPS: float = 15.0
DROID_RAW_STRIDE: int = 3      # 15 / 3 = 5.0 Hz

# Globally disjoint episode ID namespaces (guarantees zero cross-domain or cross-view ep_id collision)
# LIBERO Combination uses 0.., Chain uses 100_000..; DROID physical episodes start at 10_000_000.
DROID_EP_ID_BASE: int = 10_000_000
EXPECTED_ENCODER_PARAMS: int = 42_573_312
EXPECTED_POLICY_TRAINABLE_PARAMS: int = 37_539_051

# Verified host GPU UUID & NVIDIA EGL mapping (from GEMINI.md)
HOST_GPU_MAP: Dict[int, Dict[str, Any]] = {
    0: {"uuid": "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43", "cuda": 5, "egl": 0, "name": "RTX A6000", "vram_gb": 48},
    1: {"uuid": "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272", "cuda": 6, "egl": 1, "name": "RTX A6000", "vram_gb": 48},
    2: {"uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76", "cuda": 1, "egl": 2, "name": "RTX 6000D", "vram_gb": 85},
    3: {"uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230", "cuda": 2, "egl": 3, "name": "RTX 6000D", "vram_gb": 85},
    4: {"uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69", "cuda": 3, "egl": 4, "name": "RTX 6000D", "vram_gb": 85},
    5: {"uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5", "cuda": 4, "egl": 5, "name": "RTX 6000D", "vram_gb": 85},
    6: {"uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff", "cuda": 0, "egl": 6, "name": "RTX PRO 6000 Blackwell", "vram_gb": 96},
}

BENCHMARKS: Tuple[str, ...] = ("combination", "chain")
DOMAINS: Tuple[str, ...] = ("libero", "droid")

# New D13 variants (strictly inheriting D2 LAM_Base and D3-CellReuse)
D13_VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d13_lam": {
        "label": "D13-LAM (LIBERO+DROID30K)",
        "short": "D13-LAM",
        "reuse_active": False,
        "active_cell_reuse": False,
        "struct_code": False,
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d13_reuse": {
        "label": "D13-Reuse (LIBERO+DROID30K)",
        "short": "D13-Reuse",
        "reuse_active": True,
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
}

# Historical seed=42 read-only baseline references (exact D12 protocol match)
HISTORICAL_BASELINES: Dict[str, Dict[str, Any]] = {
    "raw_125hz": {
        "label": "Pure DINO 1.25Hz",
        "short": "Pure DINO",
        "data_regime": "none_frozen_dino",
        "encoder_ckpt": None,
        "chunk_cache": None,
        "s42_policy": {
            "combination": D52_OUTPUT_DIR / "dense_5hz" / "policies" / "base_1_25hz" / "combination" / "seed42" / "best.pt",
            "chain": D52_OUTPUT_DIR / "dense_5hz" / "policies" / "base_1_25hz" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D52_OUTPUT_DIR / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "combination" / "seed42",
            "chain": D52_OUTPUT_DIR / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "chain" / "seed42",
        },
    },
    "lam_base": {
        "label": "LAM_Base (LIBERO-only)",
        "short": "LAM_Base",
        "data_regime": "libero_only_16k",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt",
        "chunk_cache": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "chunk_cache_32x768.pt",
        "s42_policy": {
            "combination": D2_POLICY_DIR / "dino32_base" / "combination" / "seed42" / "best.pt",
            "chain": D2_POLICY_DIR / "dino32_base" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D2_EVAL_DIR / "dino32_base" / "combination" / "seed42",
            "chain": D2_EVAL_DIR / "dino32_base" / "chain" / "seed42",
        },
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse (LIBERO-only)",
        "short": "D3-Reuse",
        "data_regime": "libero_only_16k",
        "encoder_ckpt": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "encoder_ema.pt",
        "chunk_cache": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "chunk_cache_32x768.pt",
        "s42_policy": {
            "combination": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
            "chain": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
            "chain": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
        },
    },
}

ALL_FIVE_MODELS: Tuple[str, ...] = (
    "raw_125hz",
    "lam_base",
    "d3_cell_reuse",
    "d13_lam",
    "d13_reuse",
)


def ensure_dirs() -> None:
    for d in (
        D13_OUTPUT_DIR,
        D13_AUDIT_DIR,
        D13_PRETRAIN_DIR,
        D13_DIAG_DIR,
        D13_POLICY_DIR,
        D13_EVAL_DIR,
        D13_TABLES_DIR,
        D13_FIGURES_DIR,
        D13_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def stage1_dir(seed: int = DEFAULT_SEED) -> Path:
    return D13_PRETRAIN_DIR / "stage1_shared" / f"seed{seed}"


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED, milestone: Optional[str] = None) -> Path:
    base = D13_PRETRAIN_DIR / variant / f"seed{seed}"
    return (base / "milestones" / milestone) if milestone else base


def variant_policy_dir(
    variant: str,
    benchmark: str,
    seed: int = DEFAULT_SEED,
    milestone: Optional[str] = None,
) -> Path:
    tag = f"{variant}_{milestone}" if milestone else variant
    return D13_POLICY_DIR / tag / benchmark / f"seed{seed}"


def variant_eval_dir(
    variant: str,
    benchmark: str,
    seed: int = DEFAULT_SEED,
    milestone: Optional[str] = None,
) -> Path:
    tag = f"{variant}_{milestone}" if milestone else variant
    return D13_EVAL_DIR / tag / benchmark / f"seed{seed}"


def resolve_model_artifacts(model_key: str, seed: int = DEFAULT_SEED, milestone: Optional[str] = None) -> Dict[str, Any]:
    """Unified artifact resolver for both historical baselines and new D13 variants."""
    if model_key in HISTORICAL_BASELINES and milestone is None and int(seed) == 42:
        return dict(HISTORICAL_BASELINES[model_key])
    if model_key in D13_VARIANT_SPECS:
        spec = D13_VARIANT_SPECS[model_key]
        pre_dir = variant_pretrain_dir(model_key, seed, milestone=milestone)
        label = f"{spec['label']} @{milestone}" if milestone else spec["label"]
        short = f"{spec['short']}@{milestone}" if milestone else spec["short"]
        return {
            "label": label,
            "short": short,
            "data_regime": f"libero_plus_droid30k_{milestone or 'full'}",
            "encoder_ckpt": pre_dir / "encoder_ema.pt",
            "full_ckpt": pre_dir / "latest_full.pt",
            "chunk_cache": pre_dir / "chunk_cache_32x768.pt",
            "s42_policy": {
                bm: variant_policy_dir(model_key, bm, seed, milestone=milestone) / "best.pt"
                for bm in BENCHMARKS
            },
            "s42_eval": {
                bm: variant_eval_dir(model_key, bm, seed, milestone=milestone)
                for bm in BENCHMARKS
            },
        }
    raise KeyError(f"Unknown model_key={model_key!r} (seed={seed}, milestone={milestone})")
