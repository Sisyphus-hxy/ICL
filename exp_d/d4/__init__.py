"""D4 — Pairwise Dynamics Graph & Relational Representation Distillation (`exp_d/d4/`).

Strictly locked on the D2 E38-B base:
  - Fixed DINOv2 Reg-B/14 4x4 Patch Cache (`caches/dinov2_reg_b14_s4_p4x4_liberogen`, stride-4).
  - Fixed DINO-32 spatially-anchored encoder (`D2SpatialBehaviorEncoder`, 42.57M params).
  - Fixed 32-token x 768D output interface `[z_ctx (384D), z_op (384D)]`.
  - Fixed W=0, original E37 LAM + Fixed Anchor E0 (sha=7da3f4dfc0de06bb) + Future Dynamic Target.
  - Initialized from D2 E38-B best checkpoint (`exp_d/d2/outputs/pretrain/dino32_e38b/seed42/encoder_ema.pt`).
  - Fixed random episode sampling (`B=256`, no E41 Task-Stratified Sampling).
  - Fixed 37.54M Compact Policy (`D2CompactPolicy`, ReferenceReader strictly unmodified).
  - Fixed 5% S5 action supervision & original training budget; zero action/task labels, CLIP,
    external teacher, FSQ, Sinkhorn, Graph Diffusion, P^2, or metric loss.

Minimal Controlled Matrix:
  - `dino32_e38b` (existing D2 baseline): Pairwise Dynamics Graph OFF, Relational Distillation OFF
  - `d4_bilinear`                       : Pairwise Dynamics Graph ON,  Relational Distillation OFF
  - `d4_dyngraph`                       : Pairwise Dynamics Graph ON,  Relational Distillation ON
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

D4_ROOT = Path(__file__).resolve().parent
D4_OUTPUT_DIR = D4_ROOT / "outputs"
D4_PRETRAIN_DIR = D4_OUTPUT_DIR / "pretrain"
D4_POLICY_DIR = D4_OUTPUT_DIR / "policies"
D4_EVAL_DIR = D4_OUTPUT_DIR / "eval"
D4_REPR_DIR = D4_OUTPUT_DIR / "repr"
D4_DIAG_DIR = D4_OUTPUT_DIR / "diagnostics"

# Preserved D2 E38-B best checkpoint (read-only initialization source)
D2_E38B_PRETRAIN_DIR = D2_PRETRAIN_DIR / "dino32_e38b" / "seed42"
D2_E38B_ENCODER_EMA_CKPT = D2_E38B_PRETRAIN_DIR / "encoder_ema.pt"

# Assigned GPUs for D4 (Physical GPU 4 & 5: RTX 6000D)
D4_GPU_IDS = (4, 5)
D4_EGL_IDS = (4, 5)
D4_GPU_UUIDS = (
    "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",  # Physical 4: RTX 6000D
    "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",  # Physical 5: RTX 6000D
)

# D4 Bilinear Dynamics Graph & Relational Distillation hyperparameters
BILINEAR_RANK = 32
BILINEAR_CTX_HIDDEN = 512
BILINEAR_U_BOTTLENECK = 256
BILINEAR_V_HIDDEN = 512
BILINEAR_TAU_U = 0.04          # Temperature for P^dyn = softmax(u_ij / tau_u) with Null
BILINEAR_NULL_MARGIN = 0.00    # Exact zero-utility Null candidate (u_{i, null} = 0)
BILINEAR_SELF_PRED_WEIGHT = 0.50
BILINEAR_NULL_WEIGHT = 1.00
BILINEAR_BAL_WEIGHT = 0.05

RELDISTILL_PROJ_DIM = 256
RELDISTILL_INIT_TAU_Z = 0.10
RELDISTILL_LAMBDA = 0.05       # Calibrated so ||grad_enc(w_rel*L_rel)|| ~ 1.0x ||grad_enc(L_pair)||
RELDISTILL_WARMUP_STEPS = 1000

# Pretraining budget: 3K frozen-encoder Bilinear Predictor Warmup Gate (500 b_net pre-calib + 2500 full)
# + 12K joint training (same 12K budget as D2 4K->16K)
D4_WARMUP_STEPS = 3000
D4_NULL_PRECALIB_STEPS = 500
D4_TRAIN_STEPS = 12000
D4_ENC_LR = 1e-4
D4_HEAD_LR = 2e-4
D4_W_LAM = 0.10
D4_W_PAIR = 1.00
D4_EMA_INTERNAL_DECAY = 0.996

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d4_bilinear": {
        "label": "D4-Bilinear",
        "pairwise_graph": True,
        "rel_distill": False,
        "sampling": "random",
    },
    "d4_dyngraph": {
        "label": "D4-DynGraph",
        "pairwise_graph": True,
        "rel_distill": True,
        "sampling": "random",
    },
}


def ensure_dirs() -> None:
    for d in (
        D4_OUTPUT_DIR,
        D4_PRETRAIN_DIR,
        D4_POLICY_DIR,
        D4_EVAL_DIR,
        D4_REPR_DIR,
        D4_DIAG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def warmup_dir(seed: int = DEFAULT_SEED) -> Path:
    return D4_PRETRAIN_DIR / "bilinear_warmup" / f"seed{seed}"


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D4_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D4_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D4_EVAL_DIR / variant / benchmark / f"seed{seed}"
