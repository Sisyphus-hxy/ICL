"""D5 — Asymmetric Resolution Robot ICL (`exp_d/d5/`).

Core experimental protocol:
  - Demo side: Frozen dual-camera 4x4 DINOv2 Reg-B/14 features, stride=4, W=0.
  - Query side: Upgraded uniformly to dual-camera raw 16x16 DINOv2 Reg-B/14 patch features
    (`2 frames x 2 cams x 256 patches = 1,024` query tokens), preserving dense spatial
    information without average-pooling back to 4x4.
  - Downstream Policy (`D5AsymmetricPolicy`, ~38.37M trainable): Reuses D2's exact query/demo
    input projections, 4-layer `FactorizedQKNormReferenceReader`, and unmodified 27.34M
    `ConditionalUnet1D`, adapting spatial positional embeddings via 2D bicubic interpolation
    (`4x4 -> 16x16`) and upgrading `SlimSpatialVisualSkipConditioner` to a single position-
    preserving sub-patch `Conv2d(C, 12, kernel_size=4, stride=4)` per view (`global_cond=1536`).
  - Four experimental arms (identical Query 16x16, downstream architecture, init, 5% S5 splits,
    training budget, seed=42, pure L_diff; ZERO encoder re-pretraining):
      1. `d5_base`       : Raw frozen 4x4 DINO Demo patch features (`L_s4 x 32` tokens), no
                           Behavior Encoder, no extra demo pretraining.
      2. `d5_e38b`       : Frozen D2 E38-B Behavior Encoder (`M x 32` tokens, 32x768 cache).
      3. `d5_cell_reuse` : Frozen D3-CellReuse Behavior Encoder (`M x 32` tokens, 32x768 cache).
      4. `d5_relation`   : Frozen D4.4 Arm A Behavior Encoder (`M x 32` tokens, 32x768 cache).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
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
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    GLOBAL_COND_DIM,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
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

D5_ROOT = Path(__file__).resolve().parent
D5_CACHE_DIR = D5_ROOT / "cache" / "dinov2_reg_b14_s4_p16x16"
D5_OUTPUT_DIR = D5_ROOT / "outputs"
D5_POLICY_DIR = D5_OUTPUT_DIR / "policies"
D5_EVAL_DIR = D5_OUTPUT_DIR / "eval"
D5_DIAG_DIR = D5_OUTPUT_DIR / "diagnostics"
D5_LOG_DIR = D5_OUTPUT_DIR / "logs"

# 16x16 dense query spatial grid constants
SRC_GRID_16 = 16
BASE_GRID_4 = 4
NUM_PATCHES_16X16 = SRC_GRID_16 * SRC_GRID_16  # 256
NUM_QUERY_TOKENS_16X16 = QUERY_VIEWS * NUM_PATCHES_16X16  # 4 * 256 = 1,024

# Assigned physical GPUs (3, 4, 6) and their verified UUIDs / EGL IDs
D5_GPU_INFO: Dict[int, Dict[str, Any]] = {
    3: {
        "name": "NVIDIA RTX 6000D",
        "uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
        "egl_id": 3,
    },
    4: {
        "name": "NVIDIA RTX 6000D",
        "uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
        "egl_id": 4,
    },
    6: {
        "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",
        "egl_id": 6,
    },
}

# Four D5 experimental arms
VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d5_base": {
        "label": "D5-Base (Raw 4x4 DINO Demo)",
        "short_label": "D5-Base",
        "demo_mode": "raw_s4",
        "encoder_family": "none",
        "encoder_ckpt": None,
        "chunk_cache": None,
        "hist_4x4_key": None,
    },
    "d5_e38b": {
        "label": "D5-E38B (Frozen D2 E38-B)",
        "short_label": "D5-E38B",
        "demo_mode": "chunk_32",
        "encoder_family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42/chunk_cache_32x768.pt",
        "hist_4x4_key": "d2_e38b",
    },
    "d5_cell_reuse": {
        "label": "D5-CellReuse (Frozen D3-CellReuse)",
        "short_label": "D5-CellReuse",
        "demo_mode": "chunk_32",
        "encoder_family": "d3",
        "encoder_ckpt": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/chunk_cache_32x768.pt",
        "hist_4x4_key": "d3_cell_reuse",
    },
    "d5_relation": {
        "label": "D5-Relation (Frozen D4.4 Arm A)",
        "short_label": "D5-Relation",
        "demo_mode": "chunk_32",
        "encoder_family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_4/outputs/pretrain/d44_arm_a/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_4/outputs/pretrain/d44_arm_a/seed42/chunk_cache_32x768.pt",
        "hist_4x4_key": "d44_arm_a",
    },
}

# Historical Query 4x4 baselines for exact paired comparison
HISTORICAL_4X4_REGISTRY: Dict[str, Dict[str, Any]] = {
    "d2_base": {
        "label": "D2 DINO-32 Base (Q4x4)",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_base/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_base/seed42/chunk_cache_32x768.pt",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_base/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_base/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_base/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_base/chain/seed42",
        },
    },
    "d2_e38b": {
        "label": "D2 E38-B (Q4x4)",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d2/outputs/pretrain/dino32_e38b/seed42/chunk_cache_32x768.pt",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_e38b/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_e38b/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_e38b/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_e38b/chain/seed42",
        },
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse (Q4x4)",
        "family": "d3",
        "encoder_ckpt": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/chunk_cache_32x768.pt",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d3/outputs/policies/d3_cell_reuse/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d3/outputs/policies/d3_cell_reuse/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d3/outputs/eval/d3_cell_reuse/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d3/outputs/eval/d3_cell_reuse/chain/seed42",
        },
    },
    "d44_arm_a": {
        "label": "D4.4 Arm A (Q4x4)",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_4/outputs/pretrain/d44_arm_a/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_4/outputs/pretrain/d44_arm_a/seed42/chunk_cache_32x768.pt",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d4_4/outputs/policies/d44_arm_a/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_4/outputs/policies/d44_arm_a/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d4_4/outputs/eval/d44_arm_a/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_4/outputs/eval/d44_arm_a/chain/seed42",
        },
    },
    "d43_unified": {
        "label": "D4.3-Unified (Q4x4)",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42/encoder_ema.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42/chunk_cache_32x768.pt",
        "policy_dir": {
            "combination": REPO_ROOT / "exp_d/d4_3/outputs/policies/d43_unified/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_3/outputs/policies/d43_unified/chain/seed42",
        },
        "eval_dir": {
            "combination": REPO_ROOT / "exp_d/d4_3/outputs/eval/d43_unified/combination/seed42",
            "chain": REPO_ROOT / "exp_d/d4_3/outputs/eval/d43_unified/chain/seed42",
        },
    },
}


def ensure_dirs() -> None:
    for d in (
        D5_CACHE_DIR,
        D5_OUTPUT_DIR,
        D5_POLICY_DIR,
        D5_EVAL_DIR,
        D5_DIAG_DIR,
        D5_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def query_cache_paths(benchmark: str) -> Dict[str, Path]:
    return {
        "feats": D5_CACHE_DIR / f"{benchmark}_s5_val1024_p16x16.npy",
        "meta": D5_CACHE_DIR / f"{benchmark}_s5_val1024_p16x16_meta.json",
        "parity": D5_CACHE_DIR / f"{benchmark}_p16x16_parity.json",
    }


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D5_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D5_EVAL_DIR / variant / benchmark / f"seed{seed}"
