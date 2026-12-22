"""D7.A — Historical Context Window Expansion on D3-CellReuse (`exp_d/d7_a/`).

Strictly locked on `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`), expanding ONLY
the Behavior Encoder's temporal receptive field while keeping reuse granularity, export rate,
predict target, frozen Anchor E0, LAM, Router, CellReuse, loss weights, and downstream budget fixed:

  - W=0 (baseline): current 16 orig frames (4 s4-frames, 0.8s) -> reuses historical `d3_cell_reuse`
  - W=1 (`d7a_w1`): prev 16 + current 16 orig frames (8 s4-frames, 1.6s)
  - W=2 (`d7a_w2`): prev 32 + current 16 orig frames (12 s4-frames, 2.4s)

Key invariants:
  - History frames participate in the 4-layer Spatio-Temporal Transformer (`st_transformer`);
    per-cell temporal aggregation (`temporal_pool`) operates STRICTLY on the current 4 frames.
  - Exports 32x768 tokens at 1.25 Hz (non-overlapping current chunks), identical to D3.
  - Strict causal episode-bounded history with padding mask when insufficient (no cross-episode,
    no future frame leakage).
  - Pretraining and frozen export share identical history construction.
  - `forward_pred` Query context strictly remains frame-0 static `E_0(V_{t:t+1}).z_op`.
  - Branches from shared D2 Stage-1 4K checkpoint (`stage1_4000.pt`, E0 sha=`7da3f4dfc0de06bb`),
    trains 4K -> 16K (12K steps), NO D7 interaction loss, NO stage/GT supervision.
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

D7A_ROOT = Path(__file__).resolve().parent
D7A_OUTPUT_DIR = D7A_ROOT / "outputs"
D7A_PRETRAIN_DIR = D7A_OUTPUT_DIR / "pretrain"
D7A_POLICY_DIR = D7A_OUTPUT_DIR / "policies"
D7A_EVAL_DIR = D7A_OUTPUT_DIR / "eval"
D7A_REPR_DIR = D7A_OUTPUT_DIR / "repr"
D7A_DIAG_DIR = D7A_OUTPUT_DIR / "diagnostics"
D7A_LOG_DIR = D7A_OUTPUT_DIR / "logs"

# Assigned physical GPU 2 (UUID + NVIDIA EGL ID verified on host)
D7A_GPU_SPEC: Dict[str, Any] = {
    "phys_id": 2,
    "uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
    "egl_id": 2,
    "name": "NVIDIA RTX 6000D",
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
        "history_chunks": 0,
        "combo_eval_dir": RAW_125HZ_EVAL_COMBO_DIR,
        "chain_eval_dir": RAW_125HZ_EVAL_CHAIN_DIR,
    },
    "raw_5hz": {
        "label": "Raw 5Hz",
        "family": "raw",
        "history_chunks": 0,
        "combo_eval_dir": RAW_5HZ_EVAL_COMBO_DIR,
        "chain_eval_dir": RAW_5HZ_EVAL_CHAIN_DIR,
    },
    "lam_base": {
        "label": "LAM_Base",
        "family": "d2",
        "history_chunks": 0,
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
        "history_chunks": 0,
        "encoder_ckpt": D2_E38B_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D2_E38B_PRETRAIN_DIR / "latest_full.pt",
        "chunk_cache": D2_E38B_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D2_POLICY_DIR / "dino32_e38b" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D2_POLICY_DIR / "dino32_e38b" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "combination" / "seed42",
        "chain_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "chain" / "seed42",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse (W=0)",
        "family": "d3",
        "history_chunks": 0,
        "encoder_ckpt": D3_CELL_REUSE_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt",
        "chunk_cache": D3_CELL_REUSE_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
        "chain_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
    },
}

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d7a_w1": {
        "label": "D7.A-W1 (1.6s)",
        "history_chunks": 1,
        "window_frames_s4": CHUNK_FRAMES_S4 * 2,  # 8 s4-frames (prev 16 + curr 16 = 32 orig frames)
        "window_sec": 1.6,
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
    },
    "d7a_w2": {
        "label": "D7.A-W2 (2.4s)",
        "history_chunks": 2,
        "window_frames_s4": CHUNK_FRAMES_S4 * 3,  # 12 s4-frames (prev 32 + curr 16 = 48 orig frames)
        "window_sec": 2.4,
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
        D7A_OUTPUT_DIR,
        D7A_PRETRAIN_DIR,
        D7A_POLICY_DIR,
        D7A_EVAL_DIR,
        D7A_REPR_DIR,
        D7A_DIAG_DIR,
        D7A_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D7A_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D7A_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D7A_EVAL_DIR / variant / benchmark / f"seed{seed}"
