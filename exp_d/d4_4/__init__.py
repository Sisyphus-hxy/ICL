"""D4.4 — Relational Cross-Demo Reuse (`exp_d/d4_4/`).

Strictly locked to D2 / D4.1-Full / D4.3-Unified base:
  - Frozen DINOv2 Reg-B/14 4x4 patch cache (`stride-4`), W=0, fixed 4x4 grid (16 tokens/cam, 32 total).
  - Exact 42,573,312-param `D2SpatialBehaviorEncoder` (`32x384` `z_op`, `32x768 = [z_ctx, z_op]` export).
  - Pure video self-supervised pretraining: ZERO actions, ZERO task labels, ZERO Oracle training signals.
  - Same future prediction horizon (`clip_fut = k_curr + 4`, Fixed Anchor `E0` `sha=7da3f4dfc0de06bb`).
  - All auxiliary modules (relation projection head, low-rank relation-conditioned donor adapter,
    bilinear dynamics judge, spatial relational distillation) are used ONLY during pretraining and
    discarded at export.
  - Strictly unmodified 37.54M `D2CompactPolicy` + Diffusion + `FactorizedQKNormReferenceReader`,
    5% S5 splits, and MuJoCo N=1,000 + CF + NoDemo closed-loop protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d4_3 import (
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
    CORR_CENTER_VIEW,
    CORR_W_ACT_PENALTY,
    CORR_W_APP,
    CORR_W_DELTA,
    CORR_W_TEMPORAL_PHASE,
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

D44_ROOT = Path(__file__).resolve().parent
D44_OUTPUT_DIR = D44_ROOT / "outputs"
D44_PHASE0_DIR = D44_OUTPUT_DIR / "phase0"
D44_PRETRAIN_DIR = D44_OUTPUT_DIR / "pretrain"
D44_POLICY_DIR = D44_OUTPUT_DIR / "policies"
D44_EVAL_DIR = D44_OUTPUT_DIR / "eval"
D44_REPR_DIR = D44_OUTPUT_DIR / "repr"
D44_DIAG_DIR = D44_OUTPUT_DIR / "diagnostics"
D44_LOG_DIR = D44_OUTPUT_DIR / "logs"

# Locked sparse Top-3 correspondence config from D4.3-Unified
D44_CORR_TEMP = 0.04
D44_CORR_NULL_SIM = 0.25
D44_CORR_DETREND_ALPHA = 0.35
D44_CORR_SPATIAL_PRIOR = 0.12
D44_CORR_TOP_M = 3

# Pretraining budget: identical to D4.1-Full & D4.3-Unified (from D2 E38-B 16K, +12K steps)
D44_TRAIN_STEPS = D41_TRAIN_STEPS  # 12,000
D44_ENC_LR = D41_ENC_LR            # 1e-4
D44_HEAD_LR = D41_HEAD_LR          # 2e-4

# Default relation head & adapter hyperparameters (lightweight, discardable)
D44_REL_SUBSPACE_DIM = 48
D44_LAMBDA_REL_GEOM = 0.50
D44_REL_GEOM_WARMUP_STEPS = 500
D44_ADAPTER_RANK = 16
D44_ADAPTER_DROPOUT = 0.10
D44_ADAPTER_PASSTHROUGH_PROB = 0.15  # Stochastic identity pass-through so encoder stays strong without adapter

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d44_arm_a": {
        "label": "D4.4 Arm A (Relation Repr)",
        "arm": "arm_a",
        "corr_mode": "dino_role",
        "rel_distill": True,
        "relation_head": True,
        "relation_adapter": False,
        "sampling": "random",
        "init_from": "d2_e38b",
    },
    "d44_arm_b": {
        "label": "D4.4 Arm B (Relation-Cond Reuse)",
        "arm": "arm_b",
        "corr_mode": "dino_role",
        "rel_distill": True,
        "relation_head": True,
        "relation_adapter": True,
        "sampling": "random",
        "init_from": "d2_e38b",
    },
}

BASELINE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "d2_e38b": {
        "label": "D2 E38-B",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42/encoder_ema.pt",
        "pretrain_dir": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_e38b/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_e38b/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_e38b/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_e38b/chain/seed42",
        },
        "corr_cfg": {"mode": "fixed"},
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "family": "d3",
        "encoder_ckpt": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt",
        "pretrain_dir": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d3/outputs/policies/d3_cell_reuse/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d3/outputs/policies/d3_cell_reuse/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d3/outputs/eval/d3_cell_reuse/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d3/outputs/eval/d3_cell_reuse/chain/seed42",
        },
        "corr_cfg": {"mode": "fixed"},
    },
    "d41_full": {
        "label": "D4.1-Full",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_1/outputs/pretrain/d41_full/seed42/encoder_ema.pt",
        "pretrain_dir": REPO_ROOT / "exp_d/d4_1/outputs/pretrain/d41_full/seed42",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d4_1/outputs/policies/d41_full/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_1/outputs/policies/d41_full/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d4_1/outputs/eval/d41_full/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_1/outputs/eval/d41_full/chain/seed42",
        },
        "corr_cfg": {"mode": "fixed"},
    },
    "d43_unified": {
        "label": "D4.3-Unified",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42/encoder_ema.pt",
        "pretrain_dir": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d4_3/outputs/policies/d43_unified/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_3/outputs/policies/d43_unified/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d4_3/outputs/eval/d43_unified/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_3/outputs/eval/d43_unified/chain/seed42",
        },
        "corr_cfg": {
            "mode": "dino_role",
            "temp": D44_CORR_TEMP,
            "null_sim": D44_CORR_NULL_SIM,
            "detrend_cell_alpha": D44_CORR_DETREND_ALPHA,
            "spatial_prior": D44_CORR_SPATIAL_PRIOR,
            "top_m": D44_CORR_TOP_M,
        },
    },
}


def ensure_dirs() -> None:
    for d in (
        D44_OUTPUT_DIR,
        D44_PHASE0_DIR,
        D44_PRETRAIN_DIR,
        D44_POLICY_DIR,
        D44_EVAL_DIR,
        D44_REPR_DIR,
        D44_DIAG_DIR,
        D44_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D44_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D44_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D44_EVAL_DIR / variant / benchmark / f"seed{seed}"
