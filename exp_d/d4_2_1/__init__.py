"""D4.2.1 — Rank-Preserving Process Discrimination (`exp_d/d4_2_1/`).

Strictly locks the D4.2-L v3 / D4.1-Full / D2 E38-B architecture & downstream protocol:
  - Frozen DINOv2 Reg-B/14 4x4 Patch Cache (`stride-4`), 42.57M `D2SpatialBehaviorEncoder`.
  - `32 x 768 = [z_ctx (384D), z_op (384D)]` spatial payload interface, `W=0`.
  - E37 LAM + permanently frozen Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`).
  - Original `t+16` + high-confidence (`>=0.72`, `hor<=14`) horizon-conditioned Stage Target.
  - B^2 Relational Graph (`bilinear_pred` strictly on `z_op.detach()`) + 32x384 Spatial FiLM Reuse
    + unchanged 32-token Spatial RelDistill (`lambda_rel=0.03`).
  - Unmodified 37.54M `D2CompactPolicy`, Diffusion, `ReferenceReader`, 5% S5 splits, MuJoCo `N=1,000` eval.

Three surgical pretraining-only modifications over D4.2:
  A. Pure prediction-error counterfactual ranking (`w_cos = 0.0`):
       `L_cf = max(0, m_pred + e(i, j^+) - e(i, j^-))` through frozen EMA FiLM predictors;
       eliminates 32-token spherical cosine repulsion that compressed `32x384` effective rank.
  B. Stage routing conditioning (`stage_route_mask`):
       Combination single-stage episodes strictly keep `beta = 0`; stage dynamics affinity
       `beta * c * u_stage` is enabled ONLY for long-horizon multi-stage episodes with
       `>= 3` high-confidence (`conf >= 0.72`) interior visual stage boundaries.
  C. Divergence-gated `neg_obj` counterfactual filtering:
       Preserves D4.2's double false-negative filter (`u <= 0.05`, `tgt_loc_cos <= 0.45`, `~st_compat`)
       for all CF types, and restricts `neg_obj` to clips that have entered the post-grasp goal-divergence
       stage (`stage_id >= 1`) with high-confidence stage-endpoint divergence (`both_st_val & tgt_st_cos <= 0.25`)
       and high-confidence dynamics incompatibility (`u_loc <= -0.10`, `u_eff <= -0.10`, `tgt_loc_cos <= 0.25`,
       `ctx_sim >= 0.50`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d4_2 import (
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
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    D2_E38B_ENCODER_EMA_CKPT,
    D4_WARMUP_CKPT,
    D41_DIAG_DIR,
    D41_EVAL_DIR,
    D41_FULL_ENCODER_EMA_CKPT,
    D41_POLICY_DIR,
    D41_PRETRAIN_DIR,
    D41_REPR_DIR,
    D42_CF_COMPAT_TGT_COS_MAX,
    D42_CF_COMPAT_U_MAX,
    D42_CF_COS_MARGIN,
    D42_CF_LAMBDA,
    D42_CF_POS_MIN_U,
    D42_CF_WARMUP_STEPS,
    D42_DIAG_DIR,
    D42_EMA_INTERNAL_DECAY,
    D42_ENC_LR,
    D42_EVAL_DIR,
    D42_HEAD_LR,
    D42_LV2_MAX_HORIZON_S4,
    D42_LV2_MIN_CONF,
    D42_LV2_STAGE_U_WARMUP_STEPS,
    D42_POLICY_DIR,
    D42_PRETRAIN_DIR,
    D42_REPR_DIR,
    D42_STAGE_NULL_WEIGHT,
    D42_STAGE_TOP1_WEIGHT,
    D42_STAGE_WARMUP_STEPS,
    D42_TRAIN_STEPS,
    D42_W_BILIN,
    D42_W_LAM,
    D42_W_REUSE,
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
    LOCAL_GPU_UUIDS,
    NUM_SPATIAL_TOKENS,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_WEIGHT_DECAY,
    REPO_ROOT,
    SPATIAL_REL_LAMBDA,
    SPATIAL_REL_WARMUP_STEPS,
    STAGE_PSEUDO_CACHE_PATH,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)

D421_ROOT = Path(__file__).resolve().parent
D421_OUTPUT_DIR = D421_ROOT / "outputs"
D421_STAGE_DIR = D421_OUTPUT_DIR / "stage_pseudo"
D421_PRETRAIN_DIR = D421_OUTPUT_DIR / "pretrain"
D421_POLICY_DIR = D421_OUTPUT_DIR / "policies"
D421_EVAL_DIR = D421_OUTPUT_DIR / "eval"
D421_REPR_DIR = D421_OUTPUT_DIR / "repr"
D421_DIAG_DIR = D421_OUTPUT_DIR / "diagnostics"
D421_LOG_DIR = D421_OUTPUT_DIR / "logs"

# Read-only D4.2 stage pseudo-label cache + new D4.2.1 per-episode high-confidence boundary metadata
STAGE_BOUNDARY_META_PATH = D421_STAGE_DIR / "ep_stage_boundary_meta.npz"

# Rank-protection reference benchmarks (separate Chain vs Combination, NEVER a single shared threshold)
# (1) During pretraining val_packs (512 clips/bm):
RANK_REF_VAL = {
    "d41_full": {"chain_erank": 179.14, "combo_erank": 143.91, "chain_aniso": 0.2106, "combo_aniso": 0.2610},
    "d42_l_v3": {"chain_erank": 179.18, "combo_erank": 143.78, "chain_aniso": 0.2114, "combo_aniso": 0.2628},
}
# (2) Held-out graph diagnostics (N=1,024 clips/bm):
RANK_REF_DIAG = {
    "d41_full": {"chain_erank": 182.72, "combo_erank": 137.32, "chain_aniso": 0.2114, "combo_aniso": 0.2809},
    "d42_l_v3": {"chain_erank": 182.73, "combo_erank": 137.11, "chain_aniso": 0.2123, "combo_aniso": 0.2818},
}

# D4.2.1 Core Modification defaults
D421_STAGE_LAMBDA = 0.05                 # Locked to D4.2-L v3 (g_stage/g_local ~ 0.06x)
D421_STAGE_U_BETA = 0.75                 # Locked to D4.2-L v3, strictly gated by stage_route_mask
D421_ROUTE_MIN_HI_BND = 3                # >= 3 high-confidence (conf >= 0.72) interior boundaries
D421_ROUTE_HI_CONF_THRESH = D42_LV2_MIN_CONF  # 0.72
D421_CF_LAMBDA = D42_CF_LAMBDA           # 0.08 (gives g_cf/g_local ~ 0.14x / 0.21x / 0.25x for m=0.30/0.45/0.55)
D421_CF_COS_WEIGHT = 0.0                 # Strictly ZERO cosine repulsion!

# Modification C (`neg_obj` divergence-stage + high-confidence incompatibility filter)
D421_CF_OBJ_MIN_STAGE_ID = 1             # Post-grasp / goal-divergence stage (>= 1)
D421_CF_OBJ_U_MAX = -0.10                # Strictly negative EMA local & phase dynamics utility
D421_CF_OBJ_LOC_COS_MAX = 0.25           # Divergent local t+16 E0 dynamic targets
D421_CF_OBJ_STAGE_COS_MAX = 0.25         # Divergent high-confidence stage-endpoint E0 targets
D421_CF_OBJ_MIN_CTX_SIM = 0.50           # Meaningful static object/scene visual overlap

_BASE_D421: Dict[str, Any] = {
    "mode": "d421",
    "pairwise_graph": True,
    "spatial_film": True,
    "rel_distill": True,
    "stage_target": True,
    "stage_bilinear": True,
    "stage_horizon_cond": True,
    "stage_min_conf": D42_LV2_MIN_CONF,
    "stage_max_horizon_s4": D42_LV2_MAX_HORIZON_S4,
    "lambda_stage_default": D421_STAGE_LAMBDA,
    "stage_u_beta": D421_STAGE_U_BETA,
    "stage_route_cond": True,
    "stage_route_min_hi_bnd": D421_ROUTE_MIN_HI_BND,
    "cf_cos_weight_default": D421_CF_COS_WEIGHT,
    "cf_obj_div_filter": True,
    "lambda_cf_default": D421_CF_LAMBDA,
    "sampling": "random",
}

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    # Ablation B only: Conditional Stage Routing (Combo beta=0, Chain n_hi>=3 beta=0.75), NO CF
    "d421_cond_b": {
        **_BASE_D421,
        "label": "D4.2.1-CondB (NoCF)",
        "process_cf": False,
        "lambda_cf_default": 0.0,
        "cf_margin_default": 0.0,
    },
    # Full D4.2.1 (A + B + C) margin sweep: m_pred = 0.30 / 0.45 / 0.55
    "d421_m030": {
        **_BASE_D421,
        "label": "D4.2.1 (m=0.30)",
        "process_cf": True,
        "cf_margin_default": 0.30,
    },
    "d421_m045": {
        **_BASE_D421,
        "label": "D4.2.1 (m=0.45)",
        "process_cf": True,
        "cf_margin_default": 0.45,
    },
    "d421_m055": {
        **_BASE_D421,
        "label": "D4.2.1 (m=0.55)",
        "process_cf": True,
        "cf_margin_default": 0.55,
    },
    # Optional Round-2 targeted ablations (no extra code changes needed if launched!)
    "d421_m045_b0": {
        **_BASE_D421,
        "label": "D4.2.1 (m=0.45, beta=0)",
        "stage_bilinear": False,
        "stage_u_beta": 0.0,
        "stage_route_cond": False,
        "process_cf": True,
        "cf_margin_default": 0.45,
    },
    "d421_m045_noobjfilt": {
        **_BASE_D421,
        "label": "D4.2.1 (m=0.45, UnfiltObj)",
        "process_cf": True,
        "cf_margin_default": 0.45,
        "cf_obj_div_filter": False,
    },
    "d421_m055_lam12": {
        **_BASE_D421,
        "label": "D4.2.1 (m=0.55, lam=0.12)",
        "process_cf": True,
        "cf_margin_default": 0.55,
        "lambda_cf_default": 0.12,
    },
    # Round-2 Rank-Locked Tangent-Projected Pure-Pred CF (zero radial norm inflation, lam_cf=0.04)
    "d421_tan_m030": {
        **_BASE_D421,
        "label": "D4.2.1-Tan (m=0.30, lam=0.04)",
        "process_cf": True,
        "cf_margin_default": 0.30,
        "lambda_cf_default": 0.04,
        "cf_tangent_proj": True,
    },
    "d421_tan_m045": {
        **_BASE_D421,
        "label": "D4.2.1-Tan (m=0.45, lam=0.04)",
        "process_cf": True,
        "cf_margin_default": 0.45,
        "lambda_cf_default": 0.04,
        "cf_tangent_proj": True,
    },
    "d421_tan_m055": {
        **_BASE_D421,
        "label": "D4.2.1-Tan (m=0.55, lam=0.025)",
        "process_cf": True,
        "cf_margin_default": 0.55,
        "lambda_cf_default": 0.025,
        "cf_tangent_proj": True,
    },
}

# Read-only reference arms from D4.1 and D4.2
READONLY_REF_ARMS = ("d41_full", "d42_l_v3", "d42_ln_lite")


def ensure_dirs() -> None:
    for d in (
        D421_OUTPUT_DIR,
        D421_STAGE_DIR,
        D421_PRETRAIN_DIR,
        D421_POLICY_DIR,
        D421_EVAL_DIR,
        D421_REPR_DIR,
        D421_DIAG_DIR,
        D421_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    if variant == "d41_full":
        return D41_PRETRAIN_DIR / "d41_full" / f"seed{seed}"
    if variant in ("d2_continue", "d42_l", "d42_l_v2", "d42_l_v3", "d42_ln", "d42_ln_s0", "d42_ln_lite"):
        return D42_PRETRAIN_DIR / variant / f"seed{seed}"
    return D421_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    if variant == "d41_full":
        return D41_POLICY_DIR / "d41_full" / benchmark / f"seed{seed}"
    if variant in ("d2_continue", "d42_l", "d42_l_v2", "d42_l_v3", "d42_ln", "d42_ln_s0", "d42_ln_lite"):
        return D42_POLICY_DIR / variant / benchmark / f"seed{seed}"
    return D421_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    if variant == "d41_full":
        return D41_EVAL_DIR / "d41_full" / benchmark / f"seed{seed}"
    if variant in ("d2_continue", "d42_l", "d42_l_v2", "d42_l_v3", "d42_ln", "d42_ln_s0", "d42_ln_lite"):
        return D42_EVAL_DIR / variant / benchmark / f"seed{seed}"
    return D421_EVAL_DIR / variant / benchmark / f"seed{seed}"
