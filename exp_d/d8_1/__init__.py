"""D8.1 — Long-Range Context-Assisted Cross-Demo Pairing on Fixed-16 D3-CellReuse (`exp_d/d8_1/`).

Core research objective:
  Test whether long-range purely-visual behavior context (up to 48 raw frames = 12 s4-frames,
  strictly causal up to the end of each fixed-16 local chunk) and optional parameter-free
  monotonic temporal alignment (DTW) improve cross-demo donor selection during pretraining,
  enhancing fixed-16 cross-demo Reuse while avoiding D8's temporal compression & fine kinematic loss.

Strict locked base (`D3-CellReuse`):
  - Fixed 16-frame input (`4 s4-frames`, stride=4, `W=0`), `D2SpatialBehaviorEncoder` (`42.57M` params).
  - Unmodified `32x768` (`1.25Hz`) non-overlapping export & full demo token budget.
  - Unmodified LAM, Active-Cell Reuse (`K_act=8`, `bg_floor=0.05`, `Router K=16`), `forward_pred`,
    Fixed Anchor `E0` (`stage1_4000.pt`, `sha=7da3f4dfc0de06bb`), `t+16` target, and all loss weights.
  - ZERO extra trainable parameters, ZERO extra prediction branches, ZERO auxiliary losses.
  - Strictly causal D4.2 boundary detection & frozen-DINO temporal-change context: zero future leakage.
  - Context matching completely discarded at export; downstream strictly `37.54M` Diffusion (`Q4x4`, `5% S5`, `H=12`).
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
    COND_PROJ_DIM,
    CTX_DIM,
    D2_EVAL_DIR,
    D2_POLICY_DIR,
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
from exp_d.d7_a import BASELINE_MODELS

D81_ROOT = Path(__file__).resolve().parent
D81_OUTPUT_DIR = D81_ROOT / "outputs"
D81_CACHE_DIR = D81_OUTPUT_DIR / "cache"
D81_PHASE0_DIR = D81_OUTPUT_DIR / "phase0"
D81_PRETRAIN_DIR = D81_OUTPUT_DIR / "pretrain"
D81_POLICY_DIR = D81_OUTPUT_DIR / "policies"
D81_EVAL_DIR = D81_OUTPUT_DIR / "eval"
D81_DIAG_DIR = D81_OUTPUT_DIR / "diagnostics"
D81_LOG_DIR = D81_OUTPUT_DIR / "logs"

# Assigned GPUs for D8.1: physical GPUs 4, 5, 6 (verified UUIDs & NVIDIA EGL IDs)
D81_GPU_SPECS: Dict[int, Dict[str, Any]] = {
    4: {
        "phys_id": 4,
        "uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
        "egl_id": 4,
        "name": "NVIDIA RTX 6000D",
    },
    5: {
        "phys_id": 5,
        "uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",
        "egl_id": 5,
        "name": "NVIDIA RTX 6000D",
    },
    6: {
        "phys_id": 6,
        "uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",
        "egl_id": 6,
        "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    },
}

# Verified D3-CellReuse invariants (explicitly asserted)
assert TOP_K_ACTIVE_CELLS == 8, f"Expected D3 K_act=8, got {TOP_K_ACTIVE_CELLS}"
assert abs(BG_SALIENCY_FLOOR - 0.05) < 1e-9, f"Expected D3 bg_floor=0.05, got {BG_SALIENCY_FLOOR}"
assert CELL_TOP_K_DONORS == 16, f"Expected D3 Router K=16, got {CELL_TOP_K_DONORS}"
assert CHUNK_FRAMES_S4 == 4, f"Expected fixed-16 (4 s4-frames), got {CHUNK_FRAMES_S4}"

# Verified D8 D4.2 (`d42_mid_cap12`) visual boundary detector parameters
D42_CAUSAL_PARAMS: Dict[str, Any] = {
    "w_cam0": 0.325,
    "w_cam1": 0.325,
    "w_dwell": 0.350,
    "scales": (2, 3, 4),
    "z_thresh": 0.15,
    "min_dist": 4,
    "margin": 4,
    "max_peaks": 16,
    "max_seg_s4": 12,  # 12 s4-frames = 48 raw frames @ 20Hz = 2.4s
    "min_seg_s4": 3,
}

MAX_CTX_FRAMES_S4 = 12  # Maximum causal context span: 12 s4-frames = 48 raw frames
MIN_CTX_FRAMES_S4 = 6   # Minimum causal context span (>= 24 raw frames = +8f before curr) for context re-ranking
MIN_BND_CONF = 0.45     # Minimum D4.2 boundary confidence below which context falls back to pure D3

DEFAULT_CAUSAL_CTX_CACHE = D81_CACHE_DIR / "causal_d42_context_all.npz"

# Historical baselines (read-only)
D3_CELL_REUSE_PRETRAIN_DIR = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42"
LAM_BASE_PRETRAIN_DIR = D2_PRETRAIN_DIR / "dino32_base" / "seed42"

# D8.1 experimental arms (both strictly share D3-CellReuse encoder, predictor, export & loss weights)
VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d81_context": {
        "label": "D8.1-Context",
        "arm": "A",
        "context_mode": "context",
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
        "max_ctx_s4": MAX_CTX_FRAMES_S4,
        "min_ctx_s4": MIN_CTX_FRAMES_S4,
        "min_bnd_conf": MIN_BND_CONF,
        "shortlist_m": 96,
        "rerank_beta": 0.75,
        "soft_beta": 0.0,
        "sigma_floor": 0.01,
        "feat_mode": "cam0_2x2_cam1_4x4",
    },
    "d81_aligned": {
        "label": "D8.1-Aligned",
        "arm": "B",
        "context_mode": "aligned",
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "bg_floor": BG_SALIENCY_FLOOR,
        "max_ctx_s4": MAX_CTX_FRAMES_S4,
        "min_ctx_s4": MIN_CTX_FRAMES_S4,
        "min_bnd_conf": MIN_BND_CONF,
        "shortlist_m": 96,
        "rerank_beta": 0.75,
        "soft_beta": 0.0,
        "sigma_floor": 0.01,
        "feat_mode": "cam0_2x2_cam1_4x4",
        "dtw_start_slack": 0,
    },
}


def ensure_dirs() -> None:
    for d in (
        D81_OUTPUT_DIR,
        D81_CACHE_DIR,
        D81_PHASE0_DIR,
        D81_PRETRAIN_DIR,
        D81_POLICY_DIR,
        D81_EVAL_DIR,
        D81_DIAG_DIR,
        D81_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D81_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D81_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D81_EVAL_DIR / variant / benchmark / f"seed{seed}"
