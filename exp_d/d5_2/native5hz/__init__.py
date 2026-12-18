"""Native-5Hz Behavior Encoder Pretraining & Evaluation (`exp_d/d5_2/native5hz/`).

Two strictly controlled Native-5Hz encoder arms (no extra arms; existing sliding-window runs untouched):
  1. `native5hz_lam`        : Plain LAM (Reuse OFF), non-overlapping Native-5Hz `(4, 32, 768)` output
  2. `native5hz_cell_reuse` : Full D3-CellReuse (`top_k_active_cells=8, bg_floor=0.05, K=16`), Native-5Hz output

Architecture delta vs D2/D3:
  - Frozen DINOv2 4x4, stride-4, W=0, chunk input `(4, 32, 768)` unchanged.
  - Same 4-layer Pre-LN Spatio-Temporal Transformer; cancels 4->1 temporal aggregation on export path.
  - Frame-shared 1-layer Spatial Refinement + LayerNorm outputs `(4, 32, 768)` with `[z_ctx, z_op]` per frame.
  - Non-overlapping window export produces `(L_s4, 32, 768)` matching Raw DINO 5Hz token density exactly.
  - Pretraining temporally aggregates per-frame outputs to `(32, 768)` for chunk-level LAM / Anchor / CellReuse,
    plus a lightweight per-frame dynamic reconstruction auxiliary head (each frame's `z_op` independently
    predicts that frame's DINO deviation from chunk temporal mean; discarded on export).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d3 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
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
    FULL_PRETRAIN_STEPS,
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
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d5_2 import D52_OUTPUT_DIR

NATIVE5HZ_ROOT = Path(__file__).resolve().parent
NATIVE5HZ_OUTPUT_DIR = D52_OUTPUT_DIR / "native_5hz"
NATIVE5HZ_PRETRAIN_DIR = NATIVE5HZ_OUTPUT_DIR / "pretrain"
NATIVE5HZ_CACHE_DIR = NATIVE5HZ_OUTPUT_DIR / "cache_5hz"
NATIVE5HZ_POLICY_DIR = NATIVE5HZ_OUTPUT_DIR / "policies"
NATIVE5HZ_EVAL_DIR = NATIVE5HZ_OUTPUT_DIR / "eval"
NATIVE5HZ_REPR_DIR = NATIVE5HZ_OUTPUT_DIR / "repr"
NATIVE5HZ_LOG_DIR = NATIVE5HZ_OUTPUT_DIR / "logs"

# Lightweight per-frame dynamic reconstruction auxiliary weight (shared identically by both arms)
LAMBDA_FRAME_DYN = 0.25

NATIVE5HZ_ARMS: Dict[str, Dict[str, Any]] = {
    "native5hz_lam": {
        "label": "Native5Hz-LAM",
        "reuse_enabled": False,
        "active_cell_reuse": False,
        "top_k_active_cells": NUM_SPATIAL_TOKENS,
        "top_k_donors": CELL_TOP_K_DONORS,
    },
    "native5hz_cell_reuse": {
        "label": "Native5Hz-CellReuse",
        "reuse_enabled": True,
        "active_cell_reuse": True,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "top_k_donors": CELL_TOP_K_DONORS,
    },
}


def ensure_native5hz_dirs() -> None:
    for d in (
        NATIVE5HZ_OUTPUT_DIR,
        NATIVE5HZ_PRETRAIN_DIR,
        NATIVE5HZ_CACHE_DIR,
        NATIVE5HZ_POLICY_DIR,
        NATIVE5HZ_EVAL_DIR,
        NATIVE5HZ_REPR_DIR,
        NATIVE5HZ_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def stage1_dir(seed: int = DEFAULT_SEED) -> Path:
    return NATIVE5HZ_PRETRAIN_DIR / "stage1_shared" / f"seed{seed}"


def arm_pretrain_dir(arm: str, seed: int = DEFAULT_SEED) -> Path:
    return NATIVE5HZ_PRETRAIN_DIR / arm / f"seed{seed}"


def arm_5hz_cache_path(arm: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return NATIVE5HZ_CACHE_DIR / f"{arm}_{benchmark}_seed{seed}_native5hz_32x768.pt"


def arm_policy_dir(arm: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return NATIVE5HZ_POLICY_DIR / arm / benchmark / f"seed{seed}"


def arm_eval_dir(
    arm: str,
    benchmark: str,
    exec_horizon: int = EXEC_HORIZON,
    seed: int = DEFAULT_SEED,
) -> Path:
    return NATIVE5HZ_EVAL_DIR / f"h{exec_horizon}" / arm / benchmark / f"seed{seed}"
