"""D4.3 — Object- and Goal-Anchored Cross-Demonstration Correspondence (`exp_d/d4_3/`).

Strictly locked to D2 / D4.1-Full base:
  - Frozen DINOv2 Reg-B/14 4x4 patch cache (`stride-4`), fixed 4x4 grid (16 tokens/cam, 32 total).
  - Preserves full 32x384 Spatial Payload and 32x768 Encoder output interface.
  - Preserves D2SpatialFuturePredictor, E37 LAM, Fixed Anchor E0 (`sha=7da3f4dfc0de06bb`),
    B^2 Bilinear Dynamics Judge, and Spatial RelDistill.
  - Strictly unmodified 37.54M D2CompactPolicy, Diffusion, ReferenceReader, 5% S5 splits,
    and MuJoCo N=1,000 evaluation protocol.
  - Independent directory `exp_d/d4_3/`; zero modifications to D2, D4, D4.1, D4.2, D4.2.1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d4_1 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BILINEAR_BAL_WEIGHT,
    BILINEAR_CTX_HIDDEN,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    BILINEAR_U_BOTTLENECK,
    BILINEAR_V_HIDDEN,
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
    D2_E38B_ENCODER_EMA_CKPT,
    D41_EMA_INTERNAL_DECAY,
    D41_ENC_LR,
    D41_HEAD_LR,
    D41_PRETRAIN_DIR,
    D41_TRAIN_STEPS,
    D41_W_BILIN,
    D41_W_LAM,
    D41_W_REUSE,
    D4_WARMUP_CKPT,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    EXP_ROOT,
    HYBRID_BAL_WEIGHT,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_NULL_WEIGHT,
    HYBRID_TOP1_WEIGHT,
    HYBRID_TOP_K,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_WEIGHT_DECAY,
    REPO_ROOT,
    SPATIAL_REL_INIT_TAU_Z,
    SPATIAL_REL_LAMBDA,
    SPATIAL_REL_TOK_DIM,
    SPATIAL_REL_WARMUP_STEPS,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)

D43_ROOT = Path(__file__).resolve().parent
D43_OUTPUT_DIR = D43_ROOT / "outputs"
D43_PRETRAIN_DIR = D43_OUTPUT_DIR / "pretrain"
D43_POLICY_DIR = D43_OUTPUT_DIR / "policies"
D43_EVAL_DIR = D43_OUTPUT_DIR / "eval"
D43_REPR_DIR = D43_OUTPUT_DIR / "repr"
D43_DIAG_DIR = D43_OUTPUT_DIR / "diagnostics"
D43_ORACLE_DIR = D43_OUTPUT_DIR / "oracle"
D43_LOG_DIR = D43_OUTPUT_DIR / "logs"

# Round 1 Initialization: D4.1-Full EMA checkpoint (preserved read-only)
D41_FULL_ENCODER_EMA_CKPT = D41_PRETRAIN_DIR / "d41_full" / f"seed{DEFAULT_SEED}" / "encoder_ema.pt"

# Default D4.3-A Spatial Correspondence hyperparameters (calibrated on offline Oracle benchmark)
CORR_TEMP = 0.10                  # Softmax temperature over 16 donor cells + 1 Null candidate
CORR_NULL_SIM = 0.30              # Null candidate threshold in similarity space
CORR_W_APP = 1.00                 # Frozen stop-grad DINO appearance similarity weight
CORR_W_DELTA = 0.60               # Frozen stop-grad DINO signed temporal delta similarity weight (Source vs Goal role!)
CORR_W_ACT_PENALTY = 0.45         # Activity-level mismatch penalty |m_q - m_d| (active anchor vs idle distractor)
CORR_W_TEMPORAL_PHASE = 0.25      # Early-vs-late motion phase consistency (Source early vs Goal late)
CORR_CENTER_VIEW = True           # Per-view spatial mean centering of frozen DINO patches before cosine
CORR_DETREND_CELL_ALPHA = 0.70    # Unsupervised per-cell batch mean removal (strips static ViT pos/background bias)
CORR_MIN_ACTIVE_BLEND = 0.15      # Minimum temporal-delta gate when cells have low motion

# Pretraining budget: identical to D4.1-Full (12K steps, B=256 random sampling)
D43_TRAIN_STEPS = D41_TRAIN_STEPS  # 12,000
D43_ENC_LR = D41_ENC_LR            # 1e-4
D43_HEAD_LR = D41_HEAD_LR          # 2e-4

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d43_dino": {
        "label": "D4.3-DINO",
        "corr_mode": "dino_role",
        "rel_distill": True,
        "sampling": "random",
        "init_from": "d41_full",
    },
    "d43_dino_vis": {
        "label": "D4.3-DINO-VisOnly",
        "corr_mode": "dino_vis",
        "rel_distill": True,
        "sampling": "random",
        "init_from": "d41_full",
    },
    "d43_sharp": {
        "label": "D4.3-DINO-Sharp",
        "corr_mode": "dino_role",
        "rel_distill": True,
        "sampling": "random",
        "init_from": "d41_full",
    },
    "d43_from_d2": {
        "label": "D4.3-FromD2 (同起点12K)",
        "corr_mode": "dino_role",
        "rel_distill": True,
        "sampling": "random",
        "init_from": "d2_e38b",
    },
    "d43_unified": {
        "label": "D4.3-Unified (同起点+Sharp+一致Rel)",
        "corr_mode": "dino_role",
        "rel_distill": True,
        "sampling": "random",
        "init_from": "d2_e38b",
    },
}


def ensure_dirs() -> None:
    for d in (
        D43_OUTPUT_DIR,
        D43_PRETRAIN_DIR,
        D43_POLICY_DIR,
        D43_EVAL_DIR,
        D43_REPR_DIR,
        D43_DIAG_DIR,
        D43_ORACLE_DIR,
        D43_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D43_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D43_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D43_EVAL_DIR / variant / benchmark / f"seed{seed}"
