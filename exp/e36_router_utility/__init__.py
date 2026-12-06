"""E36 Router–Donor Utility Alignment Offline Diagnostic Package.

Strictly offline, read-only diagnostic of the frozen E36 final checkpoint:
  `exp/e36/outputs/encoders/e36_lam_warm_reuse_dom/seed_42/last_ema.pt`

Verifies whether the existing Reuse Router genuinely learned Query-Conditioned
Donor Selection using the real Router forward pass and real `reuse_pred`
prediction error (`forward_pred`), without training or modifying any weights
and without passing any behavioral labels into the Router.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

EXP_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = EXP_ROOT.parent
DIAG_ROOT = Path(__file__).resolve().parent
OUT_ROOT = DIAG_ROOT / "outputs"
CACHE_DIR = OUT_ROOT / "cache"
METRICS_DIR = OUT_ROOT / "metrics"
FIGURES_DIR = OUT_ROOT / "figures"

E36_FINAL_CKPT = (
    EXP_ROOT
    / "e36"
    / "outputs"
    / "encoders"
    / "e36_lam_warm_reuse_dom"
    / "seed_42"
    / "last_ema.pt"
)

OP_DIM = 384
NUM_TOKENS = 4
Z_OP_DIM = NUM_TOKENS * OP_DIM  # 1536

DATASETS: Tuple[str, ...] = ("chain", "combination", "rlbench")
DATASET_LABELS: Tuple[str, ...] = ("Chain", "Combination", "RLBench")

# Physical GPUs 0 & 1 (NVIDIA RTX A6000 49GB)
GPU0_UUID = "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
GPU1_UUID = "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"

DEFAULT_N_PER_DS = 512
DEFAULT_SAMPLE_SEED = 35042


def ensure_dirs() -> None:
    for d in (OUT_ROOT, CACHE_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
