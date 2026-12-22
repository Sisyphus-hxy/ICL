"""D9 — Selective Cross-Demonstration Reuse (`exp_d/d9/`).

Core Hypothesis:
  Cross-Demo Reuse improves compositional generalization, but unconditional sharing of the
  entire behavior representation can erase execution-critical local differences. Using the
  spatio-temporal substitution cost `Delta_ij(t, s) = L_cross(i, j, t, s) - L_self(i, t, s)`,
  we learn in a purely self-supervised manner which spatio-temporal components can be shared
  and which local execution details should be preserved.

Strictly locked on the D3-CellReuse base:
  - Fixed 16f (`CHUNK_FRAMES_S4=4`), W=0, DINOv2 Reg-B/14 4x4 patch cache, 1.25Hz, 32x768.
  - Shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`, frozen E0 `sha=7da3f4dfc0de06bb`),
    trained 4K -> 16K, B=256 (176 Chain + 80 Combo, random sampling), seed=42.
  - Anchor calibration strictly at `{4250, 5000, 8500}` (NO 12K recalibration).
  - Active-Cell gating (`K_act=8`, `bg_floor=0.05`), LAM, and Fixed Anchor E0 retained.
  - Full 384D `z_op` preserved (no Macro/Micro split); no separate Global Router MLP
    (direct foreground-weighted `z_op` normalized cosine Top-16 cross-episode routing).
  - Unmodified 37.54M `D2CompactPolicy` downstream (`Q4x4`, `5% S5`, `H=12`).

Controlled 2-Arm Experiment:
  - Arm A (`d9_global`)    : Unified 4-subframe shared Predictor + direct cosine Top-16 routing,
                             global unconditional Cross-Demo Reuse.
  - Arm B (`d9_selective`) : Exact Arm A base, replacing global Reuse with selective local
                             spatio-temporal Reuse `w_ij(t, s) = exp(-relu(Delta_ij(t, s)) / sigma)`.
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

D9_ROOT = Path(__file__).resolve().parent
D9_OUTPUT_DIR = D9_ROOT / "outputs"
D9_PHASE0_DIR = D9_OUTPUT_DIR / "phase0"
D9_PRETRAIN_DIR = D9_OUTPUT_DIR / "pretrain"
D9_POLICY_DIR = D9_OUTPUT_DIR / "policies"
D9_EVAL_DIR = D9_OUTPUT_DIR / "eval"
D9_DIAG_DIR = D9_OUTPUT_DIR / "diagnostics"

# Physical GPU 5 (RTX 6000D, 85.6 GiB, EGL=5)
GPU5_UUID = "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5"
GPU5_EGL_ID = 5

D3_CELL_REUSE_PRETRAIN_DIR = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42"
D3_CELL_REUSE_FULL_CKPT = D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt"
D3_CELL_REUSE_ENCODER_CKPT = D3_CELL_REUSE_PRETRAIN_DIR / "encoder_ema.pt"

# Historical baselines for paired comparison in Phase 3 & REPORT.md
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
    "d2_e38b": {
        "label": "D2 E38-B",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "latest_full.pt",
        "combo_policy_ckpt": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_e38b/combination/seed42/best.pt",
        "chain_policy_ckpt": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_e38b/chain/seed42/best.pt",
        "combo_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_e38b/combination/seed42",
        "chain_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_e38b/chain/seed42",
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
}

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d9_global": {
        "label": "D9-Global",
        "selective": False,
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
    "d9_selective": {
        "label": "D9-Selective",
        "selective": True,
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
}


def ensure_dirs() -> None:
    for d in (
        D9_OUTPUT_DIR,
        D9_PHASE0_DIR,
        D9_PRETRAIN_DIR,
        D9_POLICY_DIR,
        D9_EVAL_DIR,
        D9_DIAG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D9_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D9_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D9_EVAL_DIR / variant / benchmark / f"seed{seed}"
