"""D4.1 — Spatially Preserving Relational Reuse (`exp_d/d4_1/`).

Core Principle: Edge decides WHO to reuse; Payload decides WHAT to reuse.
  - Strictly locked on D2 E38-B base:
      * DINOv2 Reg-B/14 4x4 Patch Cache (`stride-4`), `D2SpatialBehaviorEncoder` (42.57M).
      * Fixed `32 x 768` token interface `[z_ctx (384D), z_op (384D)]`.
      * Fixed W=0, E37 LAM, Fixed Anchor E0 (`sha=7da3f4dfc0de06bb`), Future Dynamic Target.
      * Initialized from D2 E38-B best checkpoint (`encoder_ema.pt`, including full `reuse_module`)
        + D4 gate-verified `bilinear_warmup_3000.pt` (`BilinearDynamicsPredictor`, r=32).
      * Fixed random sampling (`B=256`, Chain 176 + Combo 80, NO E41 Task-Stratified Sampling).
      * Fixed 37.54M Compact Policy (`D2CompactPolicy`, ReferenceReader strictly unmodified).
      * Fixed official 5% S5 splits, training budget, and MuJoCo N=1,000 evaluation protocol.

Minimal Controlled Matrix:
  - `d2_e38b`   (existing D2 baseline): B^2 Graph OFF, D2 Spatial FiLM ON, RelDistill OFF
  - `d41_graph` (D4.1-Graph)          : B^2 Graph ON,  D2 Spatial FiLM ON, RelDistill OFF
  - `d41_full`  (D4.1-Full)           : B^2 Graph ON,  D2 Spatial FiLM ON, Spatial RelDistill ON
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
    D2_REPR_DIR,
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
from exp_d.d4 import (
    BILINEAR_BAL_WEIGHT,
    BILINEAR_CTX_HIDDEN,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    BILINEAR_U_BOTTLENECK,
    BILINEAR_V_HIDDEN,
    D2_E38B_ENCODER_EMA_CKPT,
    D2_E38B_PRETRAIN_DIR,
    D4_WARMUP_STEPS,
    warmup_dir as d4_warmup_dir,
)

D41_ROOT = Path(__file__).resolve().parent
D41_OUTPUT_DIR = D41_ROOT / "outputs"
D41_PRETRAIN_DIR = D41_OUTPUT_DIR / "pretrain"
D41_POLICY_DIR = D41_OUTPUT_DIR / "policies"
D41_EVAL_DIR = D41_OUTPUT_DIR / "eval"
D41_REPR_DIR = D41_OUTPUT_DIR / "repr"
D41_DIAG_DIR = D41_OUTPUT_DIR / "diagnostics"
D41_LOG_DIR = D41_OUTPUT_DIR / "logs"

# Preserved read-only D4 warmed-up Bilinear Predictor checkpoint (exact same frozen D2 E38-B base)
D4_WARMUP_CKPT = d4_warmup_dir(DEFAULT_SEED) / f"bilinear_warmup_{D4_WARMUP_STEPS}.pt"

# Assigned GPUs for D4.1 (Physical GPUs 4 & 5 ONLY: RTX 6000D)
D41_GPU_UUIDS = {
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",  # Physical 4, EGL 4
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",  # Physical 5, EGL 5
}

# D4.1 Hybrid Edge & Spatial Relational Distillation hyperparameters
HYBRID_TOP_K = 16                # Exact D2 E38-B K=16
HYBRID_GAMMA_DYN = 3.0           # Empirically calibrated s_hyb = s_beh + 3.0 * sg(u_ij)
HYBRID_NULL_PRIOR_RATIO = 0.25   # Shift-invariant Null prior ratio relative to Top-K mean behavior score (u_null=0)
HYBRID_TOP1_WEIGHT = 0.40        # Exact D2 E38-B Top-1 straight-through reuse weight
HYBRID_NULL_WEIGHT = 0.25        # Exact D2 E38-B Null baseline weight
HYBRID_BAL_WEIGHT = 0.05         # Exact D2 E38-B column-balance weight

SPATIAL_REL_TOK_DIM = 64         # Per-spatial-token Q/K dimension (32 independent spatial cells!)
SPATIAL_REL_INIT_TAU_Z = 0.08    # Student temperature
SPATIAL_REL_LAMBDA = 0.03        # Gentle distillation weight (~0.30x of reuse grad norm)
SPATIAL_REL_WARMUP_STEPS = 1000  # Linear warmup over first 1K steps

# Pretraining budget (identical 12K steps to D4 & D2 4K->16K)
D41_TRAIN_STEPS = 12000
D41_ENC_LR = 1e-4
D41_HEAD_LR = 2e-4
D41_W_LAM = 0.10
D41_W_REUSE = 1.00
D41_W_BILIN = 1.00               # Trains bilinear_pred ONLY (z_op strictly detached!)
D41_EMA_INTERNAL_DECAY = 0.996

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d41_graph": {
        "label": "D4.1-Graph",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": False,
        "sampling": "random",
    },
    "d41_full": {
        "label": "D4.1-Full",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": True,
        "sampling": "random",
    },
}


def ensure_dirs() -> None:
    for d in (
        D41_OUTPUT_DIR,
        D41_PRETRAIN_DIR,
        D41_POLICY_DIR,
        D41_EVAL_DIR,
        D41_REPR_DIR,
        D41_DIAG_DIR,
        D41_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D41_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D41_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D41_EVAL_DIR / variant / benchmark / f"seed{seed}"
