"""D6.1 — Fine-Grained Execution Information Diagnosis (`exp_d/d6_1/`).

Pure diagnostic experiment (zero retraining, zero model architecture modification):
  1. Encoder Fine-Grained Fidelity Diagnosis (`diag1_encoder_probe.py`)
  2. Downstream Information Flow & Attention Diagnosis (`diag2_downstream_flow.py`)
  3. Closed-Loop Counterfactual Placement Intervention (`diag3_closed_loop_cf.py`)
  4. Reuse Router Pairing Quality & Asymmetry Diagnosis (`diag4_reuse_pairing.py`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    D2_EVAL_DIR,
    D2_POLICY_DIR,
    D2_PRETRAIN_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import D2_E38B_PRETRAIN_DIR, D3_EVAL_DIR, D3_POLICY_DIR, D3_PRETRAIN_DIR
from exp_d.d5_2 import D52_OUTPUT_DIR
from exp_d.d6 import (
    D6_EVAL_DIR,
    D6_GPU_SPECS,
    D6_POLICY_DIR,
    D6_PRETRAIN_DIR,
)

D61_ROOT = Path(__file__).resolve().parent
D61_OUTPUT_DIR = D61_ROOT / "outputs"
D61_GT_DIR = D61_OUTPUT_DIR / "gt"
D61_DIAG1_DIR = D61_OUTPUT_DIR / "diag1_encoder_probe"
D61_DIAG2_DIR = D61_OUTPUT_DIR / "diag2_downstream_flow"
D61_DIAG3_DIR = D61_OUTPUT_DIR / "diag3_closed_loop_cf"
D61_DIAG4_DIR = D61_OUTPUT_DIR / "diag4_reuse_pairing"
D61_LOG_DIR = D61_OUTPUT_DIR / "logs"

# All 7 diagnostic control & experimental models (Combination, Q4x4, H=12, Uniform)
MODEL_ORDER = [
    "raw_125hz",
    "raw_5hz",
    "lam_base",
    "d2_e38b",
    "d3_cell_reuse",
    "d6_proj",
    "d6_norm",
]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "raw_125hz": {
        "label": "Raw DINO 1.25Hz",
        "kind": "raw_125hz",
        "policy_kind": "d2_q4",
        "has_encoder": False,
        "has_router": False,
        "encoder_ckpt": None,
        "full_ckpt": None,
        "chunk_cache": None,
        "combo_policy_ckpt": D52_OUTPUT_DIR / "dense_5hz" / "policies" / "base_1_25hz" / "combination" / "seed42" / "best.pt",
        "combo_eval_dir": D52_OUTPUT_DIR / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "combination" / "seed42",
    },
    "raw_5hz": {
        "label": "Raw DINO 5Hz",
        "kind": "raw_5hz",
        "policy_kind": "q4_raw_s4",
        "has_encoder": False,
        "has_router": False,
        "encoder_ckpt": None,
        "full_ckpt": None,
        "chunk_cache": None,
        "combo_policy_ckpt": D52_OUTPUT_DIR / "policies" / "uniform" / "base_q4" / "combination" / "seed42" / "best.pt",
        "combo_eval_dir": D52_OUTPUT_DIR / "eval" / "h12" / "base_q4" / "combination" / "seed42",
    },
    "lam_base": {
        "label": "LAM_Base",
        "kind": "d2",
        "policy_kind": "d2_q4",
        "has_encoder": True,
        "has_router": False,
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt",
        "full_ckpt": None,
        "chunk_cache": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D2_POLICY_DIR / "dino32_base" / "combination" / "seed42" / "best.pt",
        "combo_eval_dir": D2_EVAL_DIR / "dino32_base" / "combination" / "seed42",
    },
    "d2_e38b": {
        "label": "D2 E38-B",
        "kind": "d2",
        "policy_kind": "d2_q4",
        "has_encoder": True,
        "has_router": True,
        "router_kind": "d2_chunk",
        "encoder_ckpt": D2_E38B_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D2_E38B_PRETRAIN_DIR / "latest_full.pt",
        "chunk_cache": D2_E38B_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D2_POLICY_DIR / "dino32_e38b" / "combination" / "seed42" / "best.pt",
        "combo_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "combination" / "seed42",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "kind": "d3",
        "policy_kind": "d2_q4",
        "has_encoder": True,
        "has_router": True,
        "router_kind": "d3_cell",
        "encoder_ckpt": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "latest_full.pt",
        "chunk_cache": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt",
        "combo_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
    },
    "d6_proj": {
        "label": "D6-Proj",
        "kind": "d3",
        "policy_kind": "d2_q4",
        "has_encoder": True,
        "has_router": True,
        "router_kind": "d6_cell",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_proj" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D6_PRETRAIN_DIR / "d6_proj" / "seed42" / "latest_full.pt",
        "chunk_cache": D6_PRETRAIN_DIR / "d6_proj" / "seed42" / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D6_POLICY_DIR / "d6_proj" / "combination" / "seed42" / "best.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_proj" / "combination" / "seed42",
    },
    "d6_norm": {
        "label": "D6-Norm",
        "kind": "d3",
        "policy_kind": "d2_q4",
        "has_encoder": True,
        "has_router": True,
        "router_kind": "d6_cell",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "latest_full.pt",
        "chunk_cache": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "chunk_cache_32x768.pt",
        "combo_policy_ckpt": D6_POLICY_DIR / "d6_norm" / "combination" / "seed42" / "best.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_norm" / "combination" / "seed42",
    },
}


def is_bib_task(task: str) -> bool:
    return "_in_the_black_bowl" in task.lower()


def ensure_dirs() -> None:
    for d in (
        D61_OUTPUT_DIR,
        D61_GT_DIR,
        D61_DIAG1_DIR,
        D61_DIAG2_DIR,
        D61_DIAG3_DIR,
        D61_DIAG4_DIR,
        D61_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
