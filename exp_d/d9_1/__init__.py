"""D9.1 — Selective Cell Reuse on D3 (`exp_d/d9_1/`).

Core Goal:
  Test whether D9's local selective reuse mechanism directly improves the strong
  `D3-CellReuse` baseline (44.6% Combination / 52.7% Goal Chain), and cleanly
  separate gains from TRUE local reusability relationships vs. pure attenuation
  of Cross-Demo Reuse supervision.

Strictly locked on `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`):
  - Keeps D3's post-block future dynamic target `E_0(V_{t+16})`, Global Router MLP,
    and Per-Cell FiLM `forward_pred` (+0 trainable parameters).
  - Keeps D3's LAM, Fixed Anchor E0 (`sha=7da3f4dfc0de06bb`), Active Cell Top-8,
    Router K=16, bg_floor=0.05, 16f, W=0, DINOv2 4x4, 1.25Hz, 32x768.
  - Shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`), 4K -> 16K, B=256, seed=42,
    Anchor calibration strictly at `{4250, 5000, 8500}` (last calib at 8500).
  - Zero D9 curr4f target, zero extra Self loss, zero new Router, zero aux heads,
    zero DTW, zero privileged supervision.
  - Unmodified 37.54M `D2CompactPolicy` downstream (`Q4x4`, `5% S5`, `H=12`).

Controlled 2-Arm Experiment:
  - Arm A (`d91_shuffled`)  : Computes true per-donor, per-active-cell selective weights
                              `w_ij(s) = sg[exp(-relu(Delta_ij(s)) / sigma)]`, then randomly
                              shuffles weights across donors & spatial positions within matched
                              camera view and active cells (equal-strength random control preserving
                              weight distribution and effective coverage).
  - Arm B (`d91_selective`) : Uses true per-donor, per-active-cell selective weights `w_ij(s)`
                              to downweight incompatible local regions & donors in Cross-Demo Reuse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
    ANCHOR_GRAD_RATIO_TARGET,
    CHAIN_CLIPS_PER_BATCH,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
    D2_PRETRAIN_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXEC_HORIZON,
    EXP_ROOT,
    FULL_PRETRAIN_STEPS,
    LAMBDA_ANCHOR_INIT,
    LAMBDA_REG,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    REPO_ROOT,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D2_STAGE1_CKPT,
    D3_EVAL_DIR,
    D3_POLICY_DIR,
    D3_PRETRAIN_DIR,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d6 import D6_EVAL_DIR, D6_POLICY_DIR, D6_PRETRAIN_DIR
from exp_d.d8_1 import D81_EVAL_DIR, D81_POLICY_DIR, D81_PRETRAIN_DIR
from exp_d.d9 import D9_EVAL_DIR, D9_POLICY_DIR, D9_PRETRAIN_DIR

D91_ROOT = Path(__file__).resolve().parent
D91_OUTPUT_DIR = D91_ROOT / "outputs"
D91_PHASE0_DIR = D91_OUTPUT_DIR / "phase0"
D91_PRETRAIN_DIR = D91_OUTPUT_DIR / "pretrain"
D91_POLICY_DIR = D91_OUTPUT_DIR / "policies"
D91_EVAL_DIR = D91_OUTPUT_DIR / "eval"
D91_DIAG_DIR = D91_OUTPUT_DIR / "diagnostics"

# Assigned RTX 6000D GPUs (Physical 4 & 5, 85.6 GiB each)
GPU4_UUID = "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69"
GPU4_EGL_ID = 4
GPU5_UUID = "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
GPU5_EGL_ID = 5

D3_CELL_REUSE_PRETRAIN_DIR = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42"
D3_CELL_REUSE_FULL_CKPT = D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt"
D3_CELL_REUSE_ENCODER_CKPT = D3_CELL_REUSE_PRETRAIN_DIR / "encoder_ema.pt"

# Historical baselines for paired comparison in Phase 2 & REPORT.md
BASELINE_MODELS: Dict[str, Dict[str, Any]] = {
    "lam_base": {
        "label": "LAM_Base",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "latest_full.pt",
        "combo_policy_ckpt": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_base/combination/seed42/best.pt",
        "chain_policy_ckpt": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_base/chain/seed42/best.pt",
        "combo_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_base/combination/seed42",
        "chain_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_base/chain/seed42",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "encoder_ckpt": D3_CELL_REUSE_ENCODER_CKPT,
        "full_ckpt": D3_CELL_REUSE_FULL_CKPT,
        "combo_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
        "chain_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
    },
    "d6_norm": {
        "label": "D6-Norm",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "latest_full.pt",
        "combo_policy_ckpt": D6_POLICY_DIR / "d6_norm" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D6_POLICY_DIR / "d6_norm" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_norm" / "combination" / "seed42",
        "chain_eval_dir": D6_EVAL_DIR / "d6_norm" / "chain" / "seed42",
    },
    "d81_aligned": {
        "label": "D8.1-Aligned",
        "encoder_ckpt": D81_PRETRAIN_DIR / "d81_aligned" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D81_PRETRAIN_DIR / "d81_aligned" / "seed42" / "latest_full.pt",
        "combo_policy_ckpt": D81_POLICY_DIR / "d81_aligned" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D81_POLICY_DIR / "d81_aligned" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D81_EVAL_DIR / "d81_aligned" / "combination" / "seed42",
        "chain_eval_dir": D81_EVAL_DIR / "d81_aligned" / "chain" / "seed42",
    },
    "d9_selective": {
        "label": "D9-Selective",
        "encoder_ckpt": D9_PRETRAIN_DIR / "d9_selective" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D9_PRETRAIN_DIR / "d9_selective" / "seed42" / "latest_full.pt",
        "combo_policy_ckpt": D9_POLICY_DIR / "d9_selective" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D9_POLICY_DIR / "d9_selective" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D9_EVAL_DIR / "d9_selective" / "combination" / "seed42",
        "chain_eval_dir": D9_EVAL_DIR / "d9_selective" / "chain" / "seed42",
    },
}

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d91_shuffled": {
        "label": "D9.1-Shuffled",
        "weight_mode": "shuffled",
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
    "d91_selective": {
        "label": "D9.1-Selective",
        "weight_mode": "selective",
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
}


def ensure_dirs() -> None:
    for d in (
        D91_OUTPUT_DIR,
        D91_PHASE0_DIR,
        D91_PRETRAIN_DIR,
        D91_POLICY_DIR,
        D91_EVAL_DIR,
        D91_DIAG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D91_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D91_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D91_EVAL_DIR / variant / benchmark / f"seed{seed}"
