"""D7.B — Full-Window Behavior Unit Span Expansion on D3-CellReuse (`exp_d/d7_b/`).

Studies how the temporal span of non-overlapping behavior units affects cross-demo reuse quality,
semantic accuracy, and fine-grained execution capability at matched downstream token budgets.

Experimental configurations (all branching from shared D2 Stage-1 4K checkpoint `stage1_4000.pt`,
frozen Anchor E0 sha=`7da3f4dfc0de06bb`, `target_y_rms=0.725292`, 12K Reuse training 4K->16K):
  - D3-CellReuse (baseline, read-only): 16 orig frames (L=4 s4-f, 0.8s), G=1 -> 1x32 = 32 tokens (40.0 tok/s, 1.00x)
  - `d7b_24`         : 24 orig frames (L=6 s4-f,  1.2s), G=2 (3 s4-f/grp) -> 2x32 = 64 tokens (53.3 tok/s, 1.33x)
  - `d7b_32`         : 32 orig frames (L=8 s4-f,  1.6s), G=2 (4 s4-f/grp) -> 2x32 = 64 tokens (40.0 tok/s, 1.00x)
  - `d7b_48`         : 48 orig frames (L=12 s4-f, 2.4s), G=3 (4 s4-f/grp) -> 3x32 = 96 tokens (40.0 tok/s, 1.00x)
  - `d7b_32_compact` : 32 orig frames (L=8 s4-f,  1.6s), G=1 (8 s4-f/grp) -> 1x32 = 32 tokens (20.0 tok/s, 0.50x)

Key invariants:
  1. DINOv2 Reg-B/14, stride=4 (5 Hz), dual-view 4x4 spatial grid (32 cells) unchanged.
  2. Full-window joint Spatio-Temporal Transformer (Stage A, cuDNN FlashAttention), followed by
     chronological equal-split per-cell temporal aggregation (Stage B) & spatial refine (Stage C),
     emitting `(B, G, 32, 768)` while preserving local temporal order.
  3. Active-Cell Reuse pairs complete windows: all `G` temporal groups share the same donor
     candidates and routing weights `W` computed from 2D-detrended concatenated window descriptors.
  4. Sequential temporal FiLM Predictor consumes donor segment payloads `[d_0, ..., d_{G-1}]` in
     strict chronological order (no simple averaging that erases order).
  5. Prediction target is strictly the next 16 original frames (4 s4-frames) IMMEDIATELY AFTER
     the full window ends (`[k+L .. k+L+3]`), preserving the exact original prediction gap with
     zero future leakage. Query context remains strictly window frame-0 static `E_0(V_{k:k+1}).z_op`.
  6. Original LAM + Reuse + Anchor + AntiCollapse objectives only (NO D7 interaction loss, NO extra
     labels, NO downstream policy changes — locked 37.54M D2CompactPolicy, Q4x4, S5 5%, H=12).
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
    ENC_FFN_DIM,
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

D7B_ROOT = Path(__file__).resolve().parent
D7B_OUTPUT_DIR = D7B_ROOT / "outputs"
D7B_PRETRAIN_DIR = D7B_OUTPUT_DIR / "pretrain"
D7B_POLICY_DIR = D7B_OUTPUT_DIR / "policies"
D7B_EVAL_DIR = D7B_OUTPUT_DIR / "eval"
D7B_REPR_DIR = D7B_OUTPUT_DIR / "repr"
D7B_DIAG_DIR = D7B_OUTPUT_DIR / "diagnostics"
D7B_LOG_DIR = D7B_OUTPUT_DIR / "logs"

# Assigned GPU: physical GPU 6 (RTX PRO 6000 Blackwell Server Edition, 96 GiB, EGL=6)
D7B_GPU_SPEC: Dict[str, Any] = {
    "phys_id": 6,
    "uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",
    "egl_id": 6,
    "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
}
D7B_TRAIN_GPU_SPEC = D7B_GPU_SPEC
D7B_EVAL_GPU_SPEC = D7B_GPU_SPEC

# Historical baselines (strictly read-only)
D3_CELL_REUSE_PRETRAIN_DIR = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42"
LAM_BASE_PRETRAIN_DIR = D2_PRETRAIN_DIR / "dino32_base" / "seed42"
RAW_125HZ_EVAL_COMBO_DIR = (
    REPO_ROOT / "exp_d" / "d5_2" / "outputs" / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "combination" / "seed42"
)
RAW_5HZ_EVAL_COMBO_DIR = REPO_ROOT / "exp_d" / "d0_2_slim4x4" / "outputs" / "eval" / "combination" / "seed42"
RAW_5HZ_EVAL_CHAIN_DIR = REPO_ROOT / "exp_d" / "d0_2_slim4x4" / "outputs" / "eval" / "chain" / "seed42"

BASELINE_MODELS: Dict[str, Dict[str, Any]] = {
    "raw_125hz": {
        "label": "Raw 1.25Hz",
        "family": "raw",
        "window_frames_orig": 16,
        "window_frames_s4": 4,
        "num_groups": 1,
        "tokens_per_sec": 40.0,
        "combo_eval_dir": RAW_125HZ_EVAL_COMBO_DIR,
        "chain_eval_dir": None,
    },
    "raw_5hz": {
        "label": "Raw 5Hz",
        "family": "raw",
        "window_frames_orig": 4,
        "window_frames_s4": 1,
        "num_groups": 1,
        "tokens_per_sec": 160.0,
        "combo_eval_dir": RAW_5HZ_EVAL_COMBO_DIR,
        "chain_eval_dir": RAW_5HZ_EVAL_CHAIN_DIR,
    },
    "lam_base": {
        "label": "LAM_Base",
        "family": "d2",
        "window_frames_orig": 16,
        "window_frames_s4": 4,
        "num_groups": 1,
        "tokens_per_sec": 40.0,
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
        "window_frames_orig": 16,
        "window_frames_s4": 4,
        "num_groups": 1,
        "tokens_per_sec": 40.0,
        "encoder_ckpt": D2_E38B_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D2_E38B_PRETRAIN_DIR / "latest_full.pt",
        "chunk_cache": D2_E38B_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D2_POLICY_DIR / "dino32_e38b" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D2_POLICY_DIR / "dino32_e38b" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "combination" / "seed42",
        "chain_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "chain" / "seed42",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse (16f, 1x32)",
        "family": "d3",
        "window_frames_orig": 16,
        "window_frames_s4": 4,
        "num_groups": 1,
        "tokens_per_sec": 40.0,
        "encoder_ckpt": D3_CELL_REUSE_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt",
        "chunk_cache": D3_CELL_REUSE_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
        "chain_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
    },
}

PRIORITY_VARIANTS = ("d7b_24", "d7b_32", "d7b_48")
ALL_VARIANTS = ("d7b_24", "d7b_32", "d7b_48", "d7b_32_compact")

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d7b_24": {
        "label": "D7.B-24 (24f, 2x32)",
        "window_frames_orig": 24,
        "window_frames_s4": 6,
        "num_groups": 2,
        "frames_per_group": 3,
        "window_sec": 1.2,
        "tokens_per_window": 2 * NUM_SPATIAL_TOKENS,
        "tokens_per_sec": round(2 * NUM_SPATIAL_TOKENS / 1.2, 2),
        "token_budget_ratio_vs_d3": round((2 / 1.2) / (1 / 0.8), 4),
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d7b_32": {
        "label": "D7.B-32 (32f, 2x32)",
        "window_frames_orig": 32,
        "window_frames_s4": 8,
        "num_groups": 2,
        "frames_per_group": 4,
        "window_sec": 1.6,
        "tokens_per_window": 2 * NUM_SPATIAL_TOKENS,
        "tokens_per_sec": round(2 * NUM_SPATIAL_TOKENS / 1.6, 2),
        "token_budget_ratio_vs_d3": round((2 / 1.6) / (1 / 0.8), 4),
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d7b_48": {
        "label": "D7.B-48 (48f, 3x32)",
        "window_frames_orig": 48,
        "window_frames_s4": 12,
        "num_groups": 3,
        "frames_per_group": 4,
        "window_sec": 2.4,
        "tokens_per_window": 3 * NUM_SPATIAL_TOKENS,
        "tokens_per_sec": round(3 * NUM_SPATIAL_TOKENS / 2.4, 2),
        "token_budget_ratio_vs_d3": round((3 / 2.4) / (1 / 0.8), 4),
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d7b_32_compact": {
        "label": "D7.B-32-Compact (32f, 1x32)",
        "window_frames_orig": 32,
        "window_frames_s4": 8,
        "num_groups": 1,
        "frames_per_group": 8,
        "window_sec": 1.6,
        "tokens_per_window": NUM_SPATIAL_TOKENS,
        "tokens_per_sec": round(NUM_SPATIAL_TOKENS / 1.6, 2),
        "token_budget_ratio_vs_d3": round((1 / 1.6) / (1 / 0.8), 4),
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
}


def ensure_dirs() -> None:
    for d in (
        D7B_OUTPUT_DIR,
        D7B_PRETRAIN_DIR,
        D7B_POLICY_DIR,
        D7B_EVAL_DIR,
        D7B_REPR_DIR,
        D7B_DIAG_DIR,
        D7B_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D7B_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D7B_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D7B_EVAL_DIR / variant / benchmark / f"seed{seed}"
