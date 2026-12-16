"""Stage 1 (`exp_d/d1_4x4_parity`): Time-Reversal Parity Decomposition & Cross-Demo Operator Reuse Pretraining.

Strictly locks Stage 0's gated `44.7M` downstream architecture (`FixedSlimSpatialBPPPolicy` with
`alpha_m` + per-head `QK-RMSNorm` + unbound query positional embeddings) and pure diffusion loss
`L_diff` (no `L_align`). Pretrains `ParityAnchorPromptPooler4x4` on 100% unlabeled LIBERO-Gen
train videos (Combination + Chain train splits, zero actions, zero task labels), freezes and
exports `(4, 768)` chunk caches, and evaluates two strictly controlled arms:
  - Arm 1 (`d1_4x4_parity_single`): `L_vic + L_self_dyn + L_inv_dyn`
  - Arm 2 (`d1_4x4_parity_cross`) : Arm 1 + `L_x_reuse + 0.1 * L_proj_nce` (disposable `g_phi` discarded at export)
"""

from __future__ import annotations

from pathlib import Path

from exp_d.d0_2_fix import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ASSIGNED_EGL_IDS,
    ASSIGNED_GPU_IDS,
    ASSIGNED_GPU_UUIDS,
    CHAIN_CLIP_CACHE_DIR,
    CHAIN_SUBSET_MANIFEST,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    D02_FIX_OUTPUT_DIR,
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
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    DINOV2_MODEL_DIR,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    EXEC_HORIZON,
    EXP_ROOT,
    GLOBAL_COND_DIM,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_QUERY_TOKENS_4X4,
    POOLER_DIM,
    POOLER_HEADS,
    QUERY_FRAMES,
    QUERY_VIEWS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)

D1_ROOT = Path(__file__).resolve().parent
D1_OUTPUT_DIR = D1_ROOT / "outputs"

# Arm names
ARM1_NAME = "d1_4x4_parity_single"
ARM2_NAME = "d1_4x4_parity_cross"

# Parity encoder & auxiliary head dimensions
PARITY_HALF_DIM = DINO_DIM // 2  # 384 (z_ctx: 384, z_op: 384 -> concat p_m: 768)
Z_FLAT_DIM = DEMO_LATENT_SLOTS * PARITY_HALF_DIM  # 4 * 384 = 1536
PROJ_HIDDEN_DIM = 1536
PROJ_OUT_DIM = 256
DYN_HIDDEN_DIM = 1536

# Unlabeled pretraining protocol (16K steps, B=256 trajs x 2 adjacent chunks = N=512 chunks/step)
PRETRAIN_TOTAL_STEPS = 16000
PRETRAIN_BATCH_TRAJS = 256
PRETRAIN_LR = 3e-4
PRETRAIN_MIN_LR = 1e-5
PRETRAIN_WARMUP_STEPS = 500
PRETRAIN_EMA_DECAY = 0.999
PRETRAIN_GRAD_CLIP = 1.0
PRETRAIN_WEIGHT_DECAY = 0.01

# Loss coefficients
LAMBDA_VAR = 1.0
LAMBDA_COV = 0.04
LAMBDA_SELF_DYN = 1.0
LAMBDA_INV_DYN = 1.0
LAMBDA_X_REUSE = 1.0
LAMBDA_NEG_MARGIN = 0.5
LAMBDA_PROJ_NCE = 0.1

# Arm 2 FIFO queue & cross-demo reuse constants
QUEUE_SIZE = 4096
TOP_K_BORROW = 8
RETR_TEMP = 0.1
NEG_MAX_COS_Q = 0.2
NEG_MARGIN = 0.05

# Mandatory offline gates
GATE_MAX_PARITY_ERR = 1e-4
GATE_MIN_EVAL_STD = 0.80
GATE_MIN_ERANK_OP = 60.0
GATE_DOWNSTREAM_VAL_SINK_MAX = 0.55
GATE_DOWNSTREAM_WRONG_CROSS_MIN = 1.25
