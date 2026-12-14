"""D2 — DINO Spatial Behavior Encoder with E-Series Reuse (`exp_d/d2/`).

Core architecture & controlled progression:
  - Fixed DINOv2 Reg-B/14 4x4 patch cache (`caches/dinov2_reg_b14_s4_p4x4_liberogen`, stride-4).
  - Spatially-anchored 32-token Behavior Encoder:
      * 2 Cameras x 4 x 4 Spatial Grid = 32 Tokens (`(B, 32, 768)`).
      * Each token aggregates the 4 stride-4 frames (= 16 frames @ 20Hz) at its spatial cell.
      * Preserves Camera ID, Spatial Position, and Temporal Information.
      * 768D output organized as `[z_ctx (384D), z_op (384D)]` per token.
  - E37/E38-B/E41 self-supervised pretraining (strictly in DINO feature space, zero CLIP E0,
    zero external teacher, Metric Loss OFF, Dynamic Input OFF, Cycle/Equiv OFF):
      * Shared Stage-1 LAM Bootstrap (`0 -> 4,000` steps) -> freeze DINO Fixed Anchor `E0`.
      * `dino32_base`     : Reuse OFF (continuous Base LAM, `4K -> 16K`).
      * `dino32_e38b`     : E38-B Future Dynamic Target `y_t = sg[E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))]`
                            + E38-B Reuse Predictor & Global Router (`K=16`) + Fixed Anchor `E0`
                            (random episode sampling, zero task IDs).
      * `dino32_e38b_e41` : E38-B + E41 Task-Stratified Sampling (`16 tasks x 16 clips = 256`,
                            Task ID used ONLY in data sampler, NEVER fed to Encoder or Router)
                            + Global Router (`K=8`, all cross-episode candidates, NO hard task mask).
  - Downstream Policy: Fixed ~40M Compact Policy (`D2CompactPolicy`, preserving D1's fixed
    interface: `demo_in_norm`, learnable `alpha_m`, per-head `QK-RMSNorm`, unbound query pos embs,
    pure `L_diff`), adapted ONLY for the 32-token-per-chunk memory sequence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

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
    EXEC_HORIZON,
    EXP_ROOT,
    GLOBAL_COND_DIM,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_QUERY_TOKENS_4X4,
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

D2_ROOT = Path(__file__).resolve().parent
D2_OUTPUT_DIR = D2_ROOT / "outputs"
D2_PRETRAIN_DIR = D2_OUTPUT_DIR / "pretrain"
D2_POLICY_DIR = D2_OUTPUT_DIR / "policies"
D2_EVAL_DIR = D2_OUTPUT_DIR / "eval"
D2_REPR_DIR = D2_OUTPUT_DIR / "repr"

# Spatially-anchored 32-token Behavior Encoder dimensions
NUM_SPATIAL_TOKENS = NUM_CAMERAS * NUM_PATCHES_4X4  # 2 * 16 = 32
CTX_DIM = DINO_DIM // 2  # 384 (z_ctx per token)
OP_DIM = DINO_DIM // 2   # 384 (z_op per token)
ENC_NUM_ST_LAYERS = 4    # 4 Spatio-Temporal Transformer layers over (4 x 32 = 128) tokens
ENC_NUM_HEADS = 8
ENC_FFN_DIM = 4 * DINO_DIM  # 3072
ENC_DROPOUT = 0.10

# E37 / E38-B / E41 Pretraining hyperparameters
STAGE1_END = 4000
STAGE2_END = 8000
FULL_PRETRAIN_STEPS = 16000
PRETRAIN_BATCH_SIZE = 256
# Dataset split inside B=256 proportional to LIBERO-Gen train episodes (Chain 13995 / Combo 6090 -> 69.7% / 30.3%):
#   11 Chain tasks x 16 = 176 (68.75%) + 5 Combo tasks x 16 = 80 (31.25%) = 256
CHAIN_TASKS_PER_BATCH = 11
COMBO_TASKS_PER_BATCH = 5
CLIPS_PER_TASK = 16
CHAIN_CLIPS_PER_BATCH = CHAIN_TASKS_PER_BATCH * CLIPS_PER_TASK  # 176
COMBO_CLIPS_PER_BATCH = COMBO_TASKS_PER_BATCH * CLIPS_PER_TASK  # 80

PRETRAIN_LR = 2e-4
PRETRAIN_WEIGHT_DECAY = 0.01
PRETRAIN_GRAD_CLIP = 1.0
PRETRAIN_EMA_DECAY = 0.999
PRETRAIN_WARMUP_PROPORTION = 0.05
STATIC_ALPHA = 0.50
ANCHOR_GRAD_RATIO_TARGET = 0.25
LAMBDA_ANCHOR_INIT = 0.25
LAMBDA_REG = 0.05
STATE_DIM = 256

# Controlled variants
VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "dino32_base": {
        "label": "DINO-32 Base",
        "sampling": "random",
        "reuse_active": False,
        "top_k_donors": 16,
    },
    "dino32_e38b": {
        "label": "DINO-32 E38-B",
        "sampling": "random",
        "reuse_active": True,
        "top_k_donors": 16,
    },
    "dino32_e38b_e41": {
        "label": "DINO-32 E38-B + E41",
        "sampling": "task_stratified",
        "reuse_active": True,
        "top_k_donors": 8,
    },
}

# Downstream gates (matching D1)
GATE_DOWNSTREAM_VAL_SINK_MAX = 0.55
GATE_DOWNSTREAM_WRONG_CROSS_MIN = 1.25

# Existing D1 baseline paths (reused for DINO-4 Base without retraining)
D1_OUTPUT_DIR = REPO_ROOT / "exp_d" / "d1_4x4_parity" / "outputs"
D1_SINGLE_NAME = "d1_4x4_parity_single"
D1_SUMMARY_JSON = D1_OUTPUT_DIR / "d1_summary.json"
D1_SINGLE_ENCODER_CKPT = D1_OUTPUT_DIR / "pretrain" / D1_SINGLE_NAME / "seed42" / "encoder_ema.pt"


def ensure_dirs() -> None:
    for d in (D2_OUTPUT_DIR, D2_PRETRAIN_DIR, D2_POLICY_DIR, D2_EVAL_DIR, D2_REPR_DIR):
        d.mkdir(parents=True, exist_ok=True)


def stage1_dir(seed: int = DEFAULT_SEED) -> Path:
    return D2_PRETRAIN_DIR / "stage1_shared" / f"seed{seed}"


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D2_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D2_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D2_EVAL_DIR / variant / benchmark / f"seed{seed}"
