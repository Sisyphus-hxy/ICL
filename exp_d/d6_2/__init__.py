"""D6.2 — Downstream Demo-Query Pairing Compatibility (`exp_d/d6_2/`).

Core question:
  D6.1 found that the Behavior Encoder and ReferenceReader retain fine-grained execution
  information, yet final predicted actions barely follow execution differences across same-task
  demonstrations. Here we diagnose whether downstream S5 training Demo-Query pairing lacks
  fine-grained behavioral compatibility so that Action Loss encourages the policy to ignore
  fine-grained demo cues, and conditionally evaluate unlabeled visual/behavioral soft pairing
  retraining on frozen D3-CellReuse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COMBO_CLIP_CACHE_DIR,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    CTX_DIM,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import D3_EVAL_DIR, D3_POLICY_DIR, D3_PRETRAIN_DIR
from exp_d.d6_1 import D61_GT_DIR, MODEL_SPECS, is_bib_task

D62_ROOT = Path(__file__).resolve().parent
D62_OUTPUT_DIR = D62_ROOT / "outputs"
D62_PHASE0_DIR = D62_OUTPUT_DIR / "phase0"
D62_GT_DIR = D62_PHASE0_DIR / "gt"
D62_PHASE1_DIR = D62_OUTPUT_DIR / "phase1"
D62_POLICY_DIR = D62_PHASE1_DIR / "policies"
D62_EVAL_DIR = D62_PHASE1_DIR / "eval"
D62_DIAG_DIR = D62_PHASE1_DIR / "diagnostics"
D62_LOG_DIR = D62_OUTPUT_DIR / "logs"

# Assigned physical GPUs 2, 3, 4 (RTX 6000D, verified UUIDs + NVIDIA EGL IDs)
D62_GPU_SPECS: Dict[int, Dict[str, Any]] = {
    2: {
        "phys_id": 2,
        "uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
        "egl_id": 2,
        "name": "RTX 6000D",
    },
    3: {
        "phys_id": 3,
        "uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
        "egl_id": 3,
        "name": "RTX 6000D",
    },
    4: {
        "phys_id": 4,
        "uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
        "egl_id": 4,
        "name": "RTX 6000D",
    },
}

# Frozen D3-CellReuse reference paths (strictly read-only)
D3_ENCODER_CKPT = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "encoder_ema.pt"
D3_FULL_CKPT = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "latest_full.pt"
D3_CHUNK_CACHE = D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "chunk_cache_32x768.pt"
D3_COMBO_POLICY_CKPT = D3_POLICY_DIR / "d3_cell_reuse" / "combination" / "seed42" / "best.pt"
D3_COMBO_EVAL_DIR = D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42"

MACRO_STAGE_NAMES = {
    0: "approach",
    1: "grasp",
    2: "carry",
    3: "release",
    4: "retreat",
}


def ensure_dirs() -> None:
    for d in (
        D62_OUTPUT_DIR,
        D62_PHASE0_DIR,
        D62_GT_DIR,
        D62_PHASE1_DIR,
        D62_POLICY_DIR,
        D62_EVAL_DIR,
        D62_DIAG_DIR,
        D62_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
