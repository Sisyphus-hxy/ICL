"""D4.2 — Phase-aware Behavioral Correspondence Learning (`exp_d/d4_2/`).

Strictly locks the D4.1-Full / D2 E38-B base architecture & downstream protocol:
  - Frozen DINOv2 Reg-B/14 4x4 Patch Cache (`stride-4`), 42.57M `D2SpatialBehaviorEncoder`.
  - `32 x 768 = [z_ctx (384D), z_op (384D)]` spatial payload interface, `W=0`.
  - E37 LAM + permanently frozen Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`).
  - Original `t+16` Future Dynamic Target + B^2 Relational Graph (`BilinearDynamicsPredictor`
    strictly on `z_op.detach()`) + D2 32x384 Spatial FiLM Reuse + 32-token Spatial RelDistill.
  - Unmodified 37.54M `D2CompactPolicy`, 5% S5 splits, MuJoCo `N=1,000` closed-loop protocol.

Controlled 4-Arm Matrix (identical init from D2 E38-B 16K, identical +12K = 28K budget,
identical random sampling stream `B=256`):
  - `d2_continue`: D2 E38-B 16K continued +12K with original D2 objective (budget control).
  - `d41_full`   : Existing D4.1-Full 28K baseline (read-only preserved).
  - `d42_l`      : Phase 1 — D4.1-Full + Unsupervised Stage-level Target `L_stage`.
  - `d42_ln`     : Phase 2 — D4.2-L + Process Counterfactual Margin Ranking Loss `L_cf`.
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
    D2_EVAL_DIR,
    D2_POLICY_DIR,
    D2_PRETRAIN_DIR,
    D2_REPR_DIR,
    D41_DIAG_DIR,
    D41_EMA_INTERNAL_DECAY,
    D41_ENC_LR,
    D41_EVAL_DIR,
    D41_HEAD_LR,
    D41_POLICY_DIR,
    D41_PRETRAIN_DIR,
    D41_REPR_DIR,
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

D42_ROOT = Path(__file__).resolve().parent
D42_OUTPUT_DIR = D42_ROOT / "outputs"
D42_STAGE_DIR = D42_OUTPUT_DIR / "stage_pseudo"
D42_PRETRAIN_DIR = D42_OUTPUT_DIR / "pretrain"
D42_POLICY_DIR = D42_OUTPUT_DIR / "policies"
D42_EVAL_DIR = D42_OUTPUT_DIR / "eval"
D42_REPR_DIR = D42_OUTPUT_DIR / "repr"
D42_DIAG_DIR = D42_OUTPUT_DIR / "diagnostics"
D42_LOG_DIR = D42_OUTPUT_DIR / "logs"

STAGE_PSEUDO_CACHE_PATH = D42_STAGE_DIR / "stage_pseudo_labels.npz"
STAGE_VALIDATION_PATH = D42_STAGE_DIR / "stage_boundary_validation.json"

# Existing read-only D4.1-Full baseline paths
D41_FULL_PRETRAIN_DIR = D41_PRETRAIN_DIR / "d41_full" / f"seed{DEFAULT_SEED}"
D41_FULL_ENCODER_EMA_CKPT = D41_FULL_PRETRAIN_DIR / "encoder_ema.pt"

# Local GPU UUID mapping (RTX A6000 0/1 for CL eval; RTX 6000D 3/4/5 for train + CL eval)
LOCAL_GPU_UUIDS = {
    0: "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43",  # Physical 0, RTX A6000, EGL 0
    1: "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272",  # Physical 1, RTX A6000, EGL 1
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",  # Physical 3, RTX 6000D, EGL 3
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",  # Physical 4, RTX 6000D, EGL 4
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",  # Physical 5, RTX 6000D, EGL 5
}

# Unsupervised visual stage boundary detector parameters (strictly video-only, ZERO labels/Task IDs)
STAGE_WEIGHT_TURN_CAM0 = 0.325
STAGE_WEIGHT_TURN_CAM1 = 0.325
STAGE_WEIGHT_DWELL = 0.350
STAGE_TURN_SCALES = (2, 3, 4)
STAGE_Z_THRESH = 0.45
STAGE_MIN_DIST = 5            # >= 20 frames @ 20Hz (1.0s) between boundaries
STAGE_MARGIN = 4              # ignore first/last 4 s4-frames for interior peaks
STAGE_MAX_PEAKS = 8
STAGE_MIN_END_OFFSET = 8      # k_end >= k + 8 => k_stage_start = k_end - 3 >= k + 5 (strictly > t+16!)
STAGE_MAX_END_OFFSET = 27     # k_stage_start <= k + 24 (<= 96 frames @ 20Hz = 4.8s)
STAGE_TERMINAL_CONF = 0.85

# D4.2-L Stage-level supervision hyperparameters
D42_STAGE_LAMBDA = 0.35
D42_STAGE_WARMUP_STEPS = 1000
D42_STAGE_TOP1_WEIGHT = 0.40
D42_STAGE_NULL_WEIGHT = 0.25

# D4.2-LN Process Counterfactual Margin Ranking Loss hyperparameters (Phase 2)
D42_CF_LAMBDA = 0.08
D42_CF_WARMUP_STEPS = 1000
D42_CF_MARGIN = 0.30              # Calibrated EMA prediction-error margin (activates hardest ~18-50% triplets)
D42_CF_COS_MARGIN = 0.22          # Calibrated 32-token spatial cosine mismatch margin (activates hardest ~22-58%)
D42_CF_COS_WEIGHT = 1.00          # Equal balance between EMA prediction error & 32-token spatial match error
D42_CF_POS_MIN_U = 0.05           # Positive donor must have positive EMA dynamics utility
D42_CF_COMPAT_U_MAX = 0.05        # Exclude false negatives with EMA utility > 0.05
D42_CF_COMPAT_TGT_COS_MAX = 0.45  # Exclude false negatives with local/stage target cosine > 0.45

# Pretraining budget (strictly aligned with D4.1-Full: +12K steps from D2 E38-B 16K = 28K total)
D42_TRAIN_STEPS = D41_TRAIN_STEPS  # 12000
D42_ENC_LR = D41_ENC_LR            # 1e-4
D42_HEAD_LR = D41_HEAD_LR          # 2e-4
D42_W_LAM = D41_W_LAM              # 0.10
D42_W_REUSE = D41_W_REUSE          # 1.00
D42_W_BILIN = D41_W_BILIN          # 1.00
D42_EMA_INTERNAL_DECAY = D41_EMA_INTERNAL_DECAY  # 0.996

# D4.2-L v2 (High-Confidence, Horizon-Conditioned Stage + Phase-Aware B^2 Utility)
D42_LV2_STAGE_LAMBDA = 0.12
D42_LV2_MIN_CONF = 0.72
D42_LV2_MAX_HORIZON_S4 = 14
D42_LV2_STAGE_U_BETA = 0.35
D42_LV2_STAGE_U_WARMUP_STEPS = 1500

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d2_continue": {
        "label": "D2-Continue",
        "mode": "d2_continue",
        "pairwise_graph": False,
        "spatial_film": True,
        "rel_distill": False,
        "stage_target": False,
        "stage_bilinear": False,
        "stage_horizon_cond": False,
        "process_cf": False,
        "sampling": "random",
    },
    "d42_l": {
        "label": "D4.2-L (v1)",
        "mode": "d42",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": True,
        "stage_target": True,
        "stage_bilinear": False,
        "stage_horizon_cond": False,
        "process_cf": False,
        "sampling": "random",
    },
    "d42_l_v2": {
        "label": "D4.2-L (HiConf+PhaseB2)",
        "mode": "d42",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": True,
        "stage_target": True,
        "stage_bilinear": True,
        "stage_horizon_cond": True,
        "stage_min_conf": D42_LV2_MIN_CONF,
        "stage_max_horizon_s4": D42_LV2_MAX_HORIZON_S4,
        "lambda_stage_default": D42_LV2_STAGE_LAMBDA,
        "stage_u_beta": D42_LV2_STAGE_U_BETA,
        "process_cf": False,
        "sampling": "random",
    },
    "d42_l_v3": {
        "label": "D4.2-L (EdgeFirst-PhaseB2)",
        "mode": "d42",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": True,
        "stage_target": True,
        "stage_bilinear": True,
        "stage_horizon_cond": True,
        "stage_min_conf": D42_LV2_MIN_CONF,
        "stage_max_horizon_s4": D42_LV2_MAX_HORIZON_S4,
        "lambda_stage_default": 0.05,
        "stage_u_beta": 0.75,
        "process_cf": False,
        "sampling": "random",
    },
    "d42_ln": {
        "label": "D4.2-LN",
        "mode": "d42",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": True,
        "stage_target": True,
        "stage_bilinear": True,
        "stage_horizon_cond": True,
        "stage_min_conf": D42_LV2_MIN_CONF,
        "stage_max_horizon_s4": D42_LV2_MAX_HORIZON_S4,
        "lambda_stage_default": D42_LV2_STAGE_LAMBDA,
        "stage_u_beta": D42_LV2_STAGE_U_BETA,
        "process_cf": True,
        "sampling": "random",
    },
    "d42_ln_s0": {
        "label": "D4.2-LN (CrispB2+StrongCF)",
        "mode": "d42",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": True,
        "stage_target": True,
        "stage_bilinear": False,
        "stage_horizon_cond": True,
        "stage_min_conf": D42_LV2_MIN_CONF,
        "stage_max_horizon_s4": D42_LV2_MAX_HORIZON_S4,
        "lambda_stage_default": 0.08,
        "stage_u_beta": 0.0,
        "lambda_cf_default": 0.14,
        "cf_cos_margin_default": 0.25,
        "process_cf": True,
        "sampling": "random",
    },
    "d42_ln_lite": {
        "label": "D4.2-LN (HighRank-BalancedCF)",
        "mode": "d42",
        "pairwise_graph": True,
        "spatial_film": True,
        "rel_distill": True,
        "stage_target": True,
        "stage_bilinear": False,
        "stage_horizon_cond": True,
        "stage_min_conf": D42_LV2_MIN_CONF,
        "stage_max_horizon_s4": D42_LV2_MAX_HORIZON_S4,
        "lambda_stage_default": 0.05,
        "stage_u_beta": 0.0,
        "lambda_cf_default": 0.06,
        "cf_cos_margin_default": 0.18,
        "cf_cos_weight_default": 0.50,
        "process_cf": True,
        "sampling": "random",
    },
}


def ensure_dirs() -> None:
    for d in (
        D42_OUTPUT_DIR,
        D42_STAGE_DIR,
        D42_PRETRAIN_DIR,
        D42_POLICY_DIR,
        D42_EVAL_DIR,
        D42_REPR_DIR,
        D42_DIAG_DIR,
        D42_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    if variant == "d41_full":
        return D41_PRETRAIN_DIR / "d41_full" / f"seed{seed}"
    return D42_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    if variant == "d41_full":
        return D41_POLICY_DIR / "d41_full" / benchmark / f"seed{seed}"
    return D42_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    if variant == "d41_full":
        return D41_EVAL_DIR / "d41_full" / benchmark / f"seed{seed}"
    return D42_EVAL_DIR / variant / benchmark / f"seed{seed}"
