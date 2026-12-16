"""Stage 0 (`exp_d/d0_2_fix`): Interface Scale Alignment & Per-Head QK-RMSNorm Fix for D0_2 (~44.68M).

Fixes `D0_2`'s input scale mismatch (`demo_in_norm` std ~ 1.09 vs `D0_1` ~ 0.09) and `Sink=0.992`
saturation while preserving strict architectural compatibility with Stage 1 (`D1`) frozen `std ~ 1.0`
demo features:
  1. `reader_in_proj`: retains `demo_in_norm (LayerNorm)` to unify Scratch & frozen D1 variance, and
     multiplies the demo output by a learnable scalar `alpha_m` initialized to `0.1`.
  2. `ReferenceReader` cross-attention: applies per-head `QK-RMSNorm` (`head_dim = 48`, learnable
     `weight` initialized to `1.0`) to split-head `Q` and `K` prior to dot-product attention.
  3. Unbound query-side positional embeddings: `(frame, cam, 4x4)` positional embeddings on the
     query branch are parameterized independently from `AnchorPromptPooler4x4` so freezing the demo
     encoder in `D1` never freezes any query-side parameter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from exp_d.d0_2_slim4x4 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_CLIP_CACHE_DIR,
    CHAIN_SUBSET_MANIFEST,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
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
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    DINOV2_MODEL_DIR,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    EXEC_HORIZON,
    EXP_ROOT,
    GLOBAL_COND_DIM,
    GPU_EGL_IDS,
    GPU_UUIDS,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_QUERY_TOKENS_4X4,
    POOLER_DIM,
    POOLER_HEADS,
    QUERY_FRAMES,
    QUERY_VIEWS,
    READER_DIM,
    READER_FFN_DIM,
    READER_HEADS,
    READER_LAYERS,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
    TGT_GRID,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)

D02_FIX_ROOT = Path(__file__).resolve().parent
D02_FIX_OUTPUT_DIR = D02_FIX_ROOT / "outputs"

# Assigned physical GPUs 0 & 1 (RTX A6000)
ASSIGNED_GPU_IDS: Tuple[int, int] = (0, 1)
ASSIGNED_GPU_UUIDS: Dict[int, str] = {i: GPU_UUIDS[i] for i in ASSIGNED_GPU_IDS}
ASSIGNED_EGL_IDS: Dict[int, int] = {i: GPU_EGL_IDS[i] for i in ASSIGNED_GPU_IDS}

# Stage 0 fix defaults
DEFAULT_ALPHA_M_INIT = 0.1
READER_HEAD_DIM = READER_DIM // READER_HEADS  # 48

# Stage 0 Health Gate thresholds
STAGE0_SINK_HEALTHY_MAX = 0.55
STAGE0_SINK_HARD_FAIL = 0.70
STAGE0_WRONG_CROSS_MIN = 1.35
D02_ORIG_COMBO_SR_PCT = 31.2
STAGE0_CHAIN_RERUN_GAIN_PP = 3.0
