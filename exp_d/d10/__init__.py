"""D10 — Multi-Scale Relational Reuse (`exp_d/d10/`).

Core Research Question:
  Existing `D3-CellReuse` learns shared representations via zero-order cross-demo
  behavior replacement `F(c_i, z_j) -> Y_i`, which may erase valuable local execution
  differences between behaviors. D10 extends from reusing single behaviors to reusing
  multi-scale *relations* (differences) between behaviors so that arbitrary latent
  differences `Delta_z_ij = z_i - z_j` carry decodable, transferable physical meaning.

Strictly locked on `D3-CellReuse` protocol:
  - Frozen DINOv2 Reg-B/14 4x4 cache, 16f, W=0, 1.25Hz, 32x768 exported interface.
  - Shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`, Anchor E0 `sha=7da3f4dfc0de06bb`),
    trained 4K -> 16K, B=256 (176 Chain + 80 Combo), seed=42, random sampling.
  - Anchor calibration strictly at `{4250, 5000, 8500}`.
  - Retains D3 Encoder (`42.57M`), LAM, Active Cell Top-8 (`bg_floor=0.05`),
    Global Router (`K=16`), Fixed Anchor E0, and post-block `E_0(V_{t+16})` target.
  - Pure visual self-supervision (ZERO external teacher, action, task, stage, or object labels).
  - Unmodified `37.54M` `D2CompactPolicy` downstream (`5% S5`, `Q4x4`, `H=12`).

Two Controlled Arms:
  - Arm A (`d10_diff`)       : D3 + B^2 multi-scale heteroscedastic linear difference learning
                               (`coarse`, `mid`, `fine`) on foreground-aggregated 384D `z_op`.
  - Arm B (`d10_relational`) : Arm A + first-order cross-demo relation transport
                               `F(c_i, z_j + (z_l - z_k)) -> Y_i` with Top-1 single relation
                               (fixed coeff 1), zero-relation fallback, 4-trajectory disjointness,
                               `d(i,l) >= d(i,j)` anti-cancellation, and strictly current-block
                               relation selection.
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
from exp_d.d9_1 import D91_EVAL_DIR, D91_POLICY_DIR, D91_PRETRAIN_DIR

D10_ROOT = Path(__file__).resolve().parent
D10_OUTPUT_DIR = D10_ROOT / "outputs"
D10_PHASE0_DIR = D10_OUTPUT_DIR / "phase0"
D10_PRETRAIN_DIR = D10_OUTPUT_DIR / "pretrain"
D10_POLICY_DIR = D10_OUTPUT_DIR / "policies"
D10_EVAL_DIR = D10_OUTPUT_DIR / "eval"
D10_DIAG_DIR = D10_OUTPUT_DIR / "diagnostics"

# Assigned GPUs (Physical 0, 1: RTX A6000 47.4 GiB; Physical 2: RTX 6000D 83.0 GiB)
GPU0_UUID = "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
GPU0_EGL_ID = 0
GPU1_UUID = "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"
GPU1_EGL_ID = 1
GPU2_UUID = "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76"
GPU2_EGL_ID = 2

D3_CELL_REUSE_PRETRAIN_DIR = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42"
D3_CELL_REUSE_FULL_CKPT = D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt"
D3_CELL_REUSE_ENCODER_CKPT = D3_CELL_REUSE_PRETRAIN_DIR / "encoder_ema.pt"

# Phase 0 frozen models (5 models)
PHASE0_MODELS: Dict[str, Dict[str, Any]] = {
    "lam_base": {
        "label": "LAM_Base",
        "kind": "d2_base",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt",
        "full_ckpt": None,
        "chunk_cache": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "chunk_cache_32x768.pt",
    },
    "d2_e38b": {
        "label": "D2-E38B",
        "kind": "d2_e38b",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "latest_full.pt",
        "chunk_cache": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "chunk_cache_32x768.pt",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "kind": "d3",
        "encoder_ckpt": D3_CELL_REUSE_ENCODER_CKPT,
        "full_ckpt": D3_CELL_REUSE_FULL_CKPT,
        "chunk_cache": D3_CELL_REUSE_PRETRAIN_DIR / "chunk_cache_32x768.pt",
    },
    "d81_aligned": {
        "label": "D8.1-Aligned",
        "kind": "d81",
        "encoder_ckpt": D81_PRETRAIN_DIR / "d81_aligned" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D81_PRETRAIN_DIR / "d81_aligned" / "seed42" / "latest_full.pt",
        "chunk_cache": D81_PRETRAIN_DIR / "d81_aligned" / "seed42" / "chunk_cache_32x768.pt",
    },
    "d9_selective": {
        "label": "D9-Selective",
        "kind": "d9",
        "encoder_ckpt": D9_PRETRAIN_DIR / "d9_selective" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D9_PRETRAIN_DIR / "d9_selective" / "seed42" / "latest_full.pt",
        "chunk_cache": D9_PRETRAIN_DIR / "d9_selective" / "seed42" / "chunk_cache_32x768.pt",
    },
}

# Historical baselines for Phase 3 paired comparison & REPORT.md
BASELINE_MODELS: Dict[str, Dict[str, Any]] = {
    "lam_base": {
        "label": "LAM_Base",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_base/combination/seed42",
        "chain_eval_dir": REPO_ROOT / "exp_d/d2/outputs/eval/dino32_base/chain/seed42",
        "combo_policy_ckpt": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_base/combination/seed42/best.pt",
        "chain_policy_ckpt": REPO_ROOT / "exp_d/d2/outputs/policies/dino32_base/chain/seed42/best.pt",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "encoder_ckpt": D3_CELL_REUSE_ENCODER_CKPT,
        "combo_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
        "chain_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
        "combo_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
    },
    "d6_norm": {
        "label": "D6-Norm",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_norm" / "combination" / "seed42",
        "chain_eval_dir": D6_EVAL_DIR / "d6_norm" / "chain" / "seed42",
        "combo_policy_ckpt": D6_POLICY_DIR / "d6_norm" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D6_POLICY_DIR / "d6_norm" / "chain" / "seed42" / "best.pt",
    },
    "d81_aligned": {
        "label": "D8.1-Aligned",
        "encoder_ckpt": D81_PRETRAIN_DIR / "d81_aligned" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": D81_EVAL_DIR / "d81_aligned" / "combination" / "seed42",
        "chain_eval_dir": D81_EVAL_DIR / "d81_aligned" / "chain" / "seed42",
        "combo_policy_ckpt": D81_POLICY_DIR / "d81_aligned" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D81_POLICY_DIR / "d81_aligned" / "chain" / "seed42" / "best.pt",
    },
    "d9_selective": {
        "label": "D9-Selective",
        "encoder_ckpt": D9_PRETRAIN_DIR / "d9_selective" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": D9_EVAL_DIR / "d9_selective" / "combination" / "seed42",
        "chain_eval_dir": D9_EVAL_DIR / "d9_selective" / "chain" / "seed42",
        "combo_policy_ckpt": D9_POLICY_DIR / "d9_selective" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D9_POLICY_DIR / "d9_selective" / "chain" / "seed42" / "best.pt",
    },
    "d91_selective": {
        "label": "D9.1-Selective",
        "encoder_ckpt": D91_PRETRAIN_DIR / "d91_selective" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": D91_EVAL_DIR / "d91_selective" / "combination" / "seed42",
        "chain_eval_dir": D91_EVAL_DIR / "d91_selective" / "chain" / "seed42",
        "combo_policy_ckpt": D91_POLICY_DIR / "d91_selective" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D91_POLICY_DIR / "d91_selective" / "chain" / "seed42" / "best.pt",
    },
    "d91_shuffled": {
        "label": "D9.1-Shuffled",
        "encoder_ckpt": D91_PRETRAIN_DIR / "d91_shuffled" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": D91_EVAL_DIR / "d91_shuffled" / "combination" / "seed42",
        "chain_eval_dir": D91_EVAL_DIR / "d91_shuffled" / "chain" / "seed42",
        "combo_policy_ckpt": D91_POLICY_DIR / "d91_shuffled" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D91_POLICY_DIR / "d91_shuffled" / "chain" / "seed42" / "best.pt",
    },
}

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "d10_diff": {
        "label": "D10-Difference",
        "arm": "A",
        "enable_diff": True,
        "enable_relational": False,
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
    "d10_relational": {
        "label": "D10-Relational",
        "arm": "B",
        "enable_diff": True,
        "enable_relational": True,
        "active_cell_reuse": True,
        "struct_code": False,
        "sampling": "random",
        "top_k_donors": CELL_TOP_K_DONORS,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    },
}


def ensure_dirs() -> None:
    for d in (
        D10_OUTPUT_DIR,
        D10_PHASE0_DIR,
        D10_PRETRAIN_DIR,
        D10_POLICY_DIR,
        D10_EVAL_DIR,
        D10_DIAG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def variant_pretrain_dir(variant: str, seed: int = DEFAULT_SEED) -> Path:
    return D10_PRETRAIN_DIR / variant / f"seed{seed}"


def variant_policy_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D10_POLICY_DIR / variant / benchmark / f"seed{seed}"


def variant_eval_dir(variant: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return D10_EVAL_DIR / variant / benchmark / f"seed{seed}"
