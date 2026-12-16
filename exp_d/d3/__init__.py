"""D3 — Factorized Spatial Interaction Reuse (`exp_d/d3/`).

Strictly locked on the D2 DINO-32 base:
  - Fixed DINOv2 Reg-B/14 4x4 Patch Cache (`caches/dinov2_reg_b14_s4_p4x4_liberogen`, stride-4).
  - Fixed DINO-32 spatially-anchored encoder (`D2SpatialBehaviorEncoder`, ~42.57M params).
  - Fixed 37.54M downstream Compact Policy (`D2CompactPolicy`, zero Policy/Reader changes).
  - Fixed 32-token output interface `(B, 32, 768)` organized as `[z_ctx (384D), z_op (384D)]`.
  - Fixed W=0 (each chunk encoded independently), shared D2 Stage-1 Bootstrap (`stage1_4000.pt`),
    random episode sampling, Global Router (`K=16`), zero action/task labels, zero metric loss.

Controlled 2x2 Matrix:
  - `d2_e38b` (existing) : Active Cell Reuse OFF, FSQ + Geometry Residual OFF
  - `d3_cell_reuse`      : Active Cell Reuse ON,  FSQ + Geometry Residual OFF
  - `d3_struct_code`     : Active Cell Reuse OFF, FSQ + Geometry Residual ON
  - `d3_full`            : Active Cell Reuse ON,  FSQ + Geometry Residual ON
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from exp_d.d2 import (
    ANCHOR_GRAD_RATIO_TARGET,
    ASSIGNED_EGL_IDS,
    ASSIGNED_GPU_IDS,
    ASSIGNED_GPU_UUIDS,
    CHAIN_CLIPS_PER_BATCH,
    CHAIN_SUBSET_MANIFEST,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    COMBO_CLIPS_PER_BATCH,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    CTX_DIM,
    D2_PRETRAIN_DIR,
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
    DINOV2_MODEL_DIR,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_FFN_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXEC_HORIZON,
    EXP_ROOT,
    FULL_PRETRAIN_STEPS,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    GLOBAL_COND_DIM,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_QUERY_TOKENS_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    QUERY_FRAMES,
    QUERY_VIEWS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    REPO_ROOT,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)

D3_ROOT = Path(__file__).resolve().parent
D3_OUTPUT_DIR = D3_ROOT / "outputs"
D3_PRETRAIN_DIR = D3_OUTPUT_DIR / "pretrain"
D3_POLICY_DIR = D3_OUTPUT_DIR / "policies"
D3_EVAL_DIR = D3_OUTPUT_DIR / "eval"
D3_REPR_DIR = D3_OUTPUT_DIR / "repr"
D3_DIAG_DIR = D3_OUTPUT_DIR / "diagnostics"

# Shared D2 Stage-1 Bootstrap checkpoint (4,000 steps, frozen E0 sha=7da3f4dfc0de06bb)
D2_STAGE1_CKPT = D2_PRETRAIN_DIR / "stage1_shared" / "seed42" / "stage1_4000.pt"
D2_E38B_PRETRAIN_DIR = D2_PRETRAIN_DIR / "dino32_e38b" / "seed42"

# D3-CellReuse fixed hyperparameters
TOP_K_ACTIVE_CELLS = 8
BG_SALIENCY_FLOOR = 0.05  # Soft Saliency Gate attenuation for stationary background cells
CELL_TOP_K_DONORS = 16

# D3-StructCode fixed hyperparameters (z_op = [z_proto (192D), z_geom (192D)])
PROTO_DIM = OP_DIM // 2  # 192
GEOM_DIM = OP_DIM // 2   # 192
FSQ_LEVELS: Tuple[int, ...] = (8, 5, 5, 5)  # 1,000 shared discrete prototypes, 0 codebook params

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
    "d3_struct_code": {
        "label": "D3-StructCode",
        "active_cell_reuse": False,
        "struct_code": True,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": NUM_SPATIAL_TOKENS,
    },
    "d3_full": {
        "label": "D3-Full",
        "active_cell_reuse": True,
        "struct_code": True,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
}


def ensure_dirs() -> None:
    for d in (
        D3_OUTPUT_DIR,
        D3_PRETRAIN_DIR,
        D3_POLICY_DIR,
        D3_EVAL_DIR,
        D3_REPR_DIR,
        D3_DIAG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D3_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D3_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D3_EVAL_DIR / variant / benchmark / f"seed{seed}"
