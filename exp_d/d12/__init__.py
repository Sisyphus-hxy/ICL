"""D12 — Downstream Utilization of Reusable Behavior Representations (`exp_d/d12/`).

Frozen-encoder downstream study reusing existing DINOv2 4x4, 16f, W=0, 32x768 caches &
unmodified 37.54M D2CompactPolicy (5% S5, Q4x4, H_pred=16, default H_exec=12).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    CHUNK_FRAMES_S4,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
    D2_EVAL_DIR,
    D2_POLICY_DIR,
    D2_PRETRAIN_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    EXP_ROOT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import D3_EVAL_DIR, D3_POLICY_DIR, D3_PRETRAIN_DIR
from exp_d.d5_2 import D52_OUTPUT_DIR
from exp_d.d11 import D11_EVAL_DIR, D11_POLICY_DIR, D11_PRETRAIN_DIR

D12_ROOT = Path(__file__).resolve().parent
D12_OUTPUT_DIR = D12_ROOT / "outputs"
D12_PHASE0_DIR = D12_OUTPUT_DIR / "phase0"
D12_PHASE1_DIR = D12_OUTPUT_DIR / "phase1"
D12_PHASE2_DIR = D12_OUTPUT_DIR / "phase2"
D12_PHASE3_DIR = D12_OUTPUT_DIR / "phase3"
D12_PHASE4_DIR = D12_OUTPUT_DIR / "phase4"
D12_TABLES_DIR = D12_OUTPUT_DIR / "tables"
D12_FIGURES_DIR = D12_OUTPUT_DIR / "figures"
D12_LOG_DIR = D12_OUTPUT_DIR / "logs"

PYTHON_BIN = REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"

# Verified host GPU UUID & NVIDIA EGL ID mapping (user allowed physical GPUs 0, 2, 5, 6)
ALLOWED_GPU_MAP: Dict[int, Dict[str, Any]] = {
    0: {"uuid": "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43", "egl": 0, "name": "RTX A6000"},
    2: {"uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76", "egl": 2, "name": "RTX 6000D"},
    5: {"uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5", "egl": 5, "name": "RTX 6000D"},
    6: {"uuid": "GPU-4e9f5a6f-be42-3e33-af04-fba5405adfff", "egl": 6, "name": "RTX PRO 6000 Blackwell"},
}

CORE_MODELS: Tuple[str, ...] = ("lam_base", "d3_cell_reuse", "d11_indep")
ALL_MODELS: Tuple[str, ...] = ("raw_125hz", "lam_base", "d3_cell_reuse", "d11_indep")
ALL_SEEDS: Tuple[int, ...] = (42, 43, 44)
NEW_SEEDS: Tuple[int, ...] = (43, 44)
BENCHMARKS: Tuple[str, ...] = ("combination", "chain")

# Frozen seed=42 encoder checkpoints, caches, and historical seed=42 downstream artifacts (strictly read-only)
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "raw_125hz": {
        "label": "Pure DINO 1.25Hz",
        "short": "Pure DINO",
        "family": "raw_125hz",
        "encoder_ckpt": None,
        "full_ckpt": None,
        "chunk_cache": None,
        "s42_policy": {
            "combination": D52_OUTPUT_DIR / "dense_5hz" / "policies" / "base_1_25hz" / "combination" / "seed42" / "best.pt",
            "chain": D52_OUTPUT_DIR / "dense_5hz" / "policies" / "base_1_25hz" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D52_OUTPUT_DIR / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "combination" / "seed42",
            "chain": D52_OUTPUT_DIR / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "chain" / "seed42",
        },
    },
    "lam_base": {
        "label": "LAM_Base",
        "short": "LAM_Base",
        "family": "d2",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt",
        "full_ckpt": None,
        "chunk_cache": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "chunk_cache_32x768.pt",
        "s42_policy": {
            "combination": D2_POLICY_DIR / "dino32_base" / "combination" / "seed42" / "best.pt",
            "chain": D2_POLICY_DIR / "dino32_base" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D2_EVAL_DIR / "dino32_base" / "combination" / "seed42",
            "chain": D2_EVAL_DIR / "dino32_base" / "chain" / "seed42",
        },
    },
    "d2_e38b": {
        "label": "D2 E38-B",
        "short": "D2-E38B",
        "family": "d2",
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "latest_full.pt",
        "chunk_cache": D2_PRETRAIN_DIR / "dino32_e38b" / "seed42" / "chunk_cache_32x768.pt",
        "s42_policy": {
            "combination": D2_POLICY_DIR / "dino32_e38b" / "combination" / "seed42" / "best.pt",
            "chain": D2_POLICY_DIR / "dino32_e38b" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D2_EVAL_DIR / "dino32_e38b" / "combination" / "seed42",
            "chain": D2_EVAL_DIR / "dino32_e38b" / "chain" / "seed42",
        },
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "short": "D3",
        "family": "d3",
        "encoder_ckpt": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "latest_full.pt",
        "chunk_cache": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "chunk_cache_32x768.pt",
        "s42_policy": {
            "combination": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
            "chain": D3_POLICY_DIR / "d3_cell_reuse" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
            "chain": D3_EVAL_DIR / "d3_cell_reuse" / "chain" / "seed42",
        },
    },
    "d11_indep": {
        "label": "D11-A (Independent)",
        "short": "D11-A",
        "family": "d11",
        "encoder_ckpt": D11_PRETRAIN_DIR / "d11_indep" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D11_PRETRAIN_DIR / "d11_indep" / "seed42" / "latest_full.pt",
        "chunk_cache": D11_PRETRAIN_DIR / "d11_indep" / "seed42" / "chunk_cache_32x768.pt",
        "s42_policy": {
            "combination": D11_POLICY_DIR / "d11_indep" / "combination" / "seed42" / "best.pt",
            "chain": D11_POLICY_DIR / "d11_indep" / "chain" / "seed42" / "best.pt",
        },
        "s42_eval": {
            "combination": D11_EVAL_DIR / "d11_indep" / "combination" / "seed42",
            "chain": D11_EVAL_DIR / "d11_indep" / "chain" / "seed42",
        },
    },
}


def ensure_dirs() -> None:
    for d in (
        D12_OUTPUT_DIR,
        D12_PHASE0_DIR,
        D12_PHASE1_DIR,
        D12_PHASE2_DIR,
        D12_PHASE3_DIR,
        D12_PHASE4_DIR,
        D12_TABLES_DIR,
        D12_FIGURES_DIR,
        D12_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def phase1_policy_dir(model_key: str, benchmark: str, seed: int) -> Path:
    if int(seed) == 42:
        return MODEL_SPECS[model_key]["s42_policy"][benchmark].parent
    return D12_PHASE1_DIR / "policies" / model_key / benchmark / f"seed{seed}"


def phase1_policy_ckpt(model_key: str, benchmark: str, seed: int) -> Path:
    return phase1_policy_dir(model_key, benchmark, seed) / "best.pt"


def phase1_eval_dir(model_key: str, benchmark: str, seed: int) -> Path:
    if int(seed) == 42:
        return MODEL_SPECS[model_key]["s42_eval"][benchmark]
    return D12_PHASE1_DIR / "eval" / model_key / benchmark / f"seed{seed}"


def phase1_diag_dir(model_key: str, benchmark: str, seed: int) -> Path:
    return D12_PHASE1_DIR / "diagnostics" / model_key / benchmark / f"seed{seed}"
