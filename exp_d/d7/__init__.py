"""D7 — Interaction-Aware Cross-Demonstration Reuse (`exp_d/d7/`).

Strictly locked on `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`):
  - Fixed DINOv2 Reg-B/14 4x4 Patch Cache (`caches/dinov2_reg_b14_s4_p4x4_liberogen`, stride-4).
  - Fixed `D2SpatialBehaviorEncoder` (42.57M), W=0, 1.25Hz, 32x768 (`[z_ctx (384D), z_op (384D)]`).
  - Retains Active-Cell Reuse (`K_act=8, bg_floor=0.05`), Global Router (`K=16`), FiLM Predictor
    (`forward_pred`), LAM, Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`), and dynamic target `tgt_reuse`.
  - Branches from shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`) to 16K steps (`B=256`, random).
  - Downstream locked: 37.54M `D2CompactPolicy`, Q4x4, 5% S5, H=12, Uniform, pure Diffusion Loss.
  - Pure video self-supervision: zero task, stage, action, object labels, or Oracle in training.

Minimal Experimental Matrix:
  - Baseline (`d3_cell_reuse`): Historical D3-CellReuse (read-only).
  - Arm A (`d7_self_int`)     : D3 + Self Interaction Prediction (aux self-supervision control).
  - Arm B (`d7_cross_int`)    : D3 + Cross-Demo Interaction Reuse (full D7: per-donor interaction
                                loss weighted by router probs, training Router + Donor Encoder).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
    ANCHOR_GRAD_RATIO_TARGET,
    CHAIN_CLIPS_PER_BATCH,
    CHAIN_SUBSET_MANIFEST,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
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
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXEC_HORIZON,
    EXP_ROOT,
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
    REPO_ROOT,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D2_E38B_PRETRAIN_DIR,
    D2_STAGE1_CKPT,
    D3_EVAL_DIR,
    D3_POLICY_DIR,
    D3_PRETRAIN_DIR,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d4_1 import D41_EVAL_DIR, D41_POLICY_DIR, D41_PRETRAIN_DIR
from exp_d.d6 import D6_EVAL_DIR, D6_POLICY_DIR, D6_PRETRAIN_DIR

D7_ROOT = Path(__file__).resolve().parent
D7_OUTPUT_DIR = D7_ROOT / "outputs"
D7_PHASE0_DIR = D7_OUTPUT_DIR / "phase0"
D7_PRETRAIN_DIR = D7_OUTPUT_DIR / "pretrain"
D7_POLICY_DIR = D7_OUTPUT_DIR / "policies"
D7_EVAL_DIR = D7_OUTPUT_DIR / "eval"
D7_REPR_DIR = D7_OUTPUT_DIR / "repr"
D7_DIAG_DIR = D7_OUTPUT_DIR / "diagnostics"
D7_LOG_DIR = D7_OUTPUT_DIR / "logs"

# Assigned physical GPUs 4, 5, 6 (UUIDs + NVIDIA EGL IDs verified on host)
D7_GPU_SPECS: Dict[int, Dict[str, Any]] = {
    4: {
        "phys_id": 4,
        "uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
        "egl_id": 4,
        "name": "RTX 6000D",
    },
    5: {
        "phys_id": 5,
        "uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",
        "egl_id": 5,
        "name": "RTX 6000D",
    },
    6: {
        "phys_id": 6,
        "uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",
        "egl_id": 6,
        "name": "RTX PRO 6000 Blackwell Server Edition",
    },
}

# Historical baselines (strictly read-only)
D3_CELL_REUSE_PRETRAIN_DIR = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42"
LAM_BASE_PRETRAIN_DIR = D2_PRETRAIN_DIR / "dino32_base" / "seed42"
RAW_125HZ_EVAL_COMBO_DIR = (
    REPO_ROOT / "exp_d" / "d5_2" / "outputs" / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "combination" / "seed42"
)
RAW_125HZ_EVAL_CHAIN_DIR = (
    REPO_ROOT / "exp_d" / "d5_2" / "outputs" / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "chain" / "seed42"
)
RAW_5HZ_EVAL_COMBO_DIR = (
    REPO_ROOT / "exp_d" / "d5_2" / "outputs" / "eval_a_horizon" / "h12" / "base_q4" / "combination" / "seed42"
)
RAW_5HZ_EVAL_CHAIN_DIR = (
    REPO_ROOT / "exp_d" / "d5_2" / "outputs" / "eval_a_horizon" / "h12" / "base_q4" / "chain" / "seed42"
)

BASELINE_MODELS: Dict[str, Dict[str, Any]] = {
    "raw_125hz": {
        "label": "Raw 1.25Hz",
        "family": "raw",
        "combo_eval_dir": RAW_125HZ_EVAL_COMBO_DIR,
        "chain_eval_dir": RAW_125HZ_EVAL_CHAIN_DIR,
    },
    "raw_5hz": {
        "label": "Raw 5Hz",
        "family": "raw",
        "combo_eval_dir": RAW_5HZ_EVAL_COMBO_DIR,
        "chain_eval_dir": RAW_5HZ_EVAL_CHAIN_DIR,
    },
    "lam_base": {
        "label": "LAM_Base",
        "family": "d2",
        "encoder_ckpt": LAM_BASE_PRETRAIN_DIR / "encoder_ema.pt",
        "chunk_cache": LAM_BASE_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D2_POLICY_DIR / "dino32_base" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D2_POLICY_DIR / "dino32_base" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D2_EVAL_DIR / "dino32_base" / "combination" / "seed42",
        "chain_eval_dir": D2_EVAL_DIR / "dino32_base" / "chain" / "seed42",
    },
    "d2_e38b": {
        "label": "D2 E38-B",
        "family": "d2",
        "encoder_ckpt": D2_E38B_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D2_E38B_PRETRAIN_DIR / "latest_full.pt",
        "chunk_cache": D2_E38B_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D2_POLICY_DIR / "dino32_e38b" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D2_POLICY_DIR / "dino32_e38b" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "combination" / "seed42",
        "chain_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "chain" / "seed42",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "family": "d3",
        "encoder_ckpt": D3_CELL_REUSE_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt",
        "chunk_cache": D3_CELL_REUSE_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
        "chain_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
    },
    "d41_full": {
        "label": "D4.1-Full",
        "family": "d41",
        "encoder_ckpt": D41_PRETRAIN_DIR / "d41_full" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D41_PRETRAIN_DIR / "d41_full" / "seed42" / "encoder_ema.pt",
        "combo_policy_ckpt": D41_POLICY_DIR / "d41_full" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D41_POLICY_DIR / "d41_full" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D41_EVAL_DIR / "d41_full" / "combination" / "seed42",
        "chain_eval_dir": D41_EVAL_DIR / "d41_full" / "chain" / "seed42",
    },
    "d6_proj": {
        "label": "D6-Proj",
        "family": "d6",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_proj" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D6_PRETRAIN_DIR / "d6_proj" / "seed42" / "latest_full.pt",
        "combo_policy_ckpt": D6_POLICY_DIR / "d6_proj" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D6_POLICY_DIR / "d6_proj" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_proj" / "combination" / "seed42",
        "chain_eval_dir": D6_EVAL_DIR / "d6_proj" / "chain" / "seed42",
    },
    "d6_norm": {
        "label": "D6-Norm",
        "family": "d6",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "latest_full.pt",
        "combo_policy_ckpt": D6_POLICY_DIR / "d6_norm" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D6_POLICY_DIR / "d6_norm" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_norm" / "combination" / "seed42",
        "chain_eval_dir": D6_EVAL_DIR / "d6_norm" / "chain" / "seed42",
    },
}

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d7_self_int": {
        "label": "D7-ArmA-SelfInt",
        "int_mode": "self",
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d7_cross_int": {
        "label": "D7-ArmB-CrossInt",
        "int_mode": "cross",
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
}


def ensure_dirs() -> None:
    for d in (
        D7_OUTPUT_DIR,
        D7_PHASE0_DIR,
        D7_PRETRAIN_DIR,
        D7_POLICY_DIR,
        D7_EVAL_DIR,
        D7_REPR_DIR,
        D7_DIAG_DIR,
        D7_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D7_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D7_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D7_EVAL_DIR / variant / benchmark / f"seed{seed}"
