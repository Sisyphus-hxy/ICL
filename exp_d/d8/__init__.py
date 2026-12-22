"""D8 — Variable-Duration Cross-Demonstration Reuse (`exp_d/d8/`).

Core research objective:
  Replace fixed 16-frame (`4 s4`) windows with purely-visual variable-duration behavior units
  on unlabeled videos, and study whether adaptive temporal granularity improves cross-demo
  behavior reuse (with and without cross-speed relative temporal progress alignment).

Strict invariants:
  - Purely visual segmentation: ZERO actions, gripper states, Task IDs, sim states, or manual labels.
  - GT kinematics are used strictly for offline auditing (Phase 0 uses Val ONLY, zero test tuning).
  - Downstream policy locked to unmodified 37.54M `D2CompactPolicy` (Q4x4, 5% S5, H=12, Uniform).
  - Frozen Anchor `E0` (`stage1_4000.pt`, `sha=7da3f4dfc0de06bb`), fixed-16 future target strictly
    after segment end (zero future leakage), no D4/D6/D7 auxiliary losses, no segmentation network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d3 import (
    ANCHOR_GRAD_RATIO_TARGET,
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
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
    D2_E38B_PRETRAIN_DIR,
    D2_PRETRAIN_DIR,
    D2_STAGE1_CKPT,
    D3_EVAL_DIR,
    D3_OUTPUT_DIR,
    D3_POLICY_DIR,
    D3_PRETRAIN_DIR,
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
    TOP_K_ACTIVE_CELLS,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)

D8_ROOT = Path(__file__).resolve().parent
D8_OUTPUT_DIR = D8_ROOT / "outputs"
D8_PHASE0_DIR = D8_OUTPUT_DIR / "phase0"
D8_SEG_CACHE_DIR = D8_OUTPUT_DIR / "segments"
D8_PRETRAIN_DIR = D8_OUTPUT_DIR / "pretrain"
D8_POLICY_DIR = D8_OUTPUT_DIR / "policies"
D8_EVAL_DIR = D8_OUTPUT_DIR / "eval"
D8_DIAG_DIR = D8_OUTPUT_DIR / "diagnostics"
D8_LOG_DIR = D8_OUTPUT_DIR / "logs"

# Existing historical baselines (read-only)
D2_LAM_BASE_PRETRAIN_DIR = D2_PRETRAIN_DIR / "dino32_base" / "seed42"
D3_CELL_REUSE_PRETRAIN_DIR = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42"
D42_STAGE_PSEUDO_CACHE = REPO_ROOT / "exp_d" / "d4_2" / "outputs" / "stage_pseudo" / "stage_pseudo_labels.npz"
D62_COMBO_GT_PKL = REPO_ROOT / "exp_d" / "d6_2" / "outputs" / "phase0" / "gt" / "combo_fine_gt_aug.pkl"

# Assigned GPUs for D8: physical GPUs 2, 4, 5, 6
D8_GPU_UUIDS: Dict[int, str] = {
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",
    6: "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff",
}

# Variable-duration encoder defaults (updated cleanly if Phase 0 selects a different max cap)
DEFAULT_MAX_SEG_FRAMES_S4 = 16  # 16 s4-frames = 64 raw frames @ 20Hz = 3.2s
NUM_PROGRESS_ANCHORS = 4        # P = 4 canonical progress points [0, 1/3, 2/3, 1] for D8-Aligned

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d8_lam": {
        "label": "D8-LAM",
        "reuse_active": False,
        "active_cell_reuse": False,
        "progress_aligned": False,
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
    "d8_reuse": {
        "label": "D8-Reuse",
        "reuse_active": True,
        "active_cell_reuse": True,
        "progress_aligned": False,
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
    "d8_aligned": {
        "label": "D8-Aligned",
        "reuse_active": True,
        "active_cell_reuse": True,
        "progress_aligned": True,
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
}


def ensure_dirs() -> None:
    for d in (
        D8_OUTPUT_DIR,
        D8_PHASE0_DIR,
        D8_SEG_CACHE_DIR,
        D8_PRETRAIN_DIR,
        D8_POLICY_DIR,
        D8_EVAL_DIR,
        D8_DIAG_DIR,
        D8_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D8_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D8_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D8_EVAL_DIR / variant / benchmark / f"seed{seed}"
