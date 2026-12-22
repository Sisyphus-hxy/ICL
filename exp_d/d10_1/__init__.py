"""D10.1 — Phase 0 Frozen Representation Diagnostics: Subspace Factorization & Compositional Reuse.

Strictly read-only diagnostics on existing D3-CellReuse, D10-A (d10_diff), and D10-B (d10_relational)
checkpoints, caches, and evaluation logs. ZERO encoder retraining, ZERO policy retraining,
ZERO mutation to existing checkpoints or original caches.

Assigned GPUs:
  - Physical GPU 0 (RTX A6000 48 GB): GPU-e0914423-1b44-589b-fdb3-0360e8f79b43 (EGL 0)
  - Physical GPU 2 (RTX 6000D 85 GB): GPU-925a799e-d7db-61b5-8d1e-2e97919fba76 (EGL 2)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d10 import (
    BASELINE_MODELS,
    D10_DIAG_DIR,
    D10_EVAL_DIR,
    D10_POLICY_DIR,
    D10_PRETRAIN_DIR,
    D3_CELL_REUSE_ENCODER_CKPT,
    D3_CELL_REUSE_FULL_CKPT,
    D3_CELL_REUSE_PRETRAIN_DIR,
    GPU0_EGL_ID,
    GPU0_UUID,
    GPU2_EGL_ID,
    GPU2_UUID,
    REPO_ROOT,
)

D101_ROOT = Path(__file__).resolve().parent
D101_OUTPUT_DIR = D101_ROOT / "outputs"
D101_P0A_DIR = D101_OUTPUT_DIR / "phase0a"
D101_P0B_DIR = D101_OUTPUT_DIR / "phase0b"
D101_P0C_DIR = D101_OUTPUT_DIR / "phase0c"
D101_P0D_DIR = D101_OUTPUT_DIR / "phase0d"
D101_P0E_DIR = D101_OUTPUT_DIR / "phase0e"
D101_P0F_DIR = D101_OUTPUT_DIR / "phase0f"
D101_FIG_DIR = D101_OUTPUT_DIR / "figures"
D101_LOG_DIR = D101_OUTPUT_DIR / "logs"

# Pre-registered ranks (primary = 16, 32; sensitivity = 8, 64, 128)
PRIMARY_RANKS = (16, 32)
SENSITIVITY_RANKS = (8, 64, 128)
ALL_RANKS = (8, 16, 32, 64, 128)
N_RAND_ORTH_SEEDS = 20

# Read-only asset registry for D3, D10-A, D10-B
MODELS: Dict[str, Dict[str, Any]] = {
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "short": "D3",
        "pretrain_dir": D3_CELL_REUSE_PRETRAIN_DIR,
        "encoder_ckpt": D3_CELL_REUSE_ENCODER_CKPT,
        "full_ckpt": D3_CELL_REUSE_FULL_CKPT,
        "chunk_cache": D3_CELL_REUSE_PRETRAIN_DIR / "chunk_cache_32x768.pt",
        "d63_cache": REPO_ROOT / "exp_d/d6_3/outputs/cache/model_d3_cell_reuse.pt",
        "combo_policy_ckpt": BASELINE_MODELS["d3_cell_reuse"]["combo_policy_ckpt"],
        "chain_policy_ckpt": BASELINE_MODELS["d3_cell_reuse"]["chain_policy_ckpt"],
        "combo_eval_dir": BASELINE_MODELS["d3_cell_reuse"]["combo_eval_dir"],
        "chain_eval_dir": BASELINE_MODELS["d3_cell_reuse"]["chain_eval_dir"],
        "wp_breakdown_dir": REPO_ROOT / "exp_d/d4_3_1/outputs/p0_placement/d3_cell_reuse",
    },
    "d10_diff": {
        "label": "D10-A (Difference)",
        "short": "D10-A",
        "pretrain_dir": D10_PRETRAIN_DIR / "d10_diff" / "seed42",
        "encoder_ckpt": D10_PRETRAIN_DIR / "d10_diff" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D10_PRETRAIN_DIR / "d10_diff" / "seed42" / "latest_full.pt",
        "chunk_cache": D10_PRETRAIN_DIR / "d10_diff" / "seed42" / "chunk_cache_32x768.pt",
        "d63_cache": D10_DIAG_DIR / "d63" / "model_d10_diff.pt",
        "combo_policy_ckpt": D10_POLICY_DIR / "d10_diff" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D10_POLICY_DIR / "d10_diff" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D10_EVAL_DIR / "d10_diff" / "combination" / "seed42",
        "chain_eval_dir": D10_EVAL_DIR / "d10_diff" / "chain" / "seed42",
        "wp_breakdown_dir": D10_DIAG_DIR / "wp_breakdown" / "d10_diff",
    },
    "d10_relational": {
        "label": "D10-B (Relational)",
        "short": "D10-B",
        "pretrain_dir": D10_PRETRAIN_DIR / "d10_relational" / "seed42",
        "encoder_ckpt": D10_PRETRAIN_DIR / "d10_relational" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D10_PRETRAIN_DIR / "d10_relational" / "seed42" / "latest_full.pt",
        "chunk_cache": D10_PRETRAIN_DIR / "d10_relational" / "seed42" / "chunk_cache_32x768.pt",
        "d63_cache": D10_DIAG_DIR / "d63" / "model_d10_relational.pt",
        "combo_policy_ckpt": D10_POLICY_DIR / "d10_relational" / "combination" / "seed42" / "best.pt",
        "chain_policy_ckpt": D10_POLICY_DIR / "d10_relational" / "chain" / "seed42" / "best.pt",
        "combo_eval_dir": D10_EVAL_DIR / "d10_relational" / "combination" / "seed42",
        "chain_eval_dir": D10_EVAL_DIR / "d10_relational" / "chain" / "seed42",
        "wp_breakdown_dir": D10_DIAG_DIR / "wp_breakdown" / "d10_relational",
    },
}


def ensure_dirs() -> None:
    for d in (
        D101_OUTPUT_DIR,
        D101_P0A_DIR,
        D101_P0B_DIR,
        D101_P0C_DIR,
        D101_P0D_DIR,
        D101_P0E_DIR,
        D101_P0F_DIR,
        D101_FIG_DIR,
        D101_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
