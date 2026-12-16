"""D4.3.1 — Cross-Demo Reuse Bottleneck Diagnosis (`exp_d/d4_3_1/`).

Strictly read-only with respect to all prior checkpoints, caches, and modules:
  - Fixed 4x4 DINOv2 Reg-B/14 cache (stride-4), W=0, 42.57M D2SpatialBehaviorEncoder,
    and 37.54M D2CompactPolicy (zero retraining, zero protocol modification).
  - Oracle (`exp_d/d4_3/oracle.py`) used strictly for offline/post-hoc physical diagnosis
    and causal attention-intervention probing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

D431_ROOT = Path(__file__).resolve().parent
REPO_ROOT = D431_ROOT.parent.parent
EXP_ROOT = REPO_ROOT / "exp"

D431_OUTPUT_DIR = D431_ROOT / "outputs"
D431_P0_PLACE_DIR = D431_OUTPUT_DIR / "p0_placement"
D431_P0_DIR_DIR = D431_OUTPUT_DIR / "p0_direction"
D431_P1_READER_DIR = D431_OUTPUT_DIR / "p1_reader"
D431_P1_INTERV_DIR = D431_OUTPUT_DIR / "p1_intervention"
D431_ORACLE_CACHE_DIR = D431_OUTPUT_DIR / "oracle_cache"
D431_LOG_DIR = D431_OUTPUT_DIR / "logs"

# Fixed stratified 120-episode Combination subset (10 tasks x 12 layouts = 6 default + 6 shifted)
STRATIFIED_DEFAULT_LAYOUTS = (0, 8, 16, 24, 32, 40)
STRATIFIED_SHIFTED_LAYOUTS = (4, 12, 20, 28, 36, 44)

DEFAULT_SEED = 42

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "d41_full": {
        "label": "D4.1-Full",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_1/outputs/pretrain/d41_full/seed42/encoder_ema.pt",
        "combo_policy_ckpt": REPO_ROOT / "exp_d/d4_1/outputs/policies/d41_full/combination/seed42/best.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_1/outputs/pretrain/d41_full/seed42/chunk_cache_32x768.pt",
        "eval_combo_dir": REPO_ROOT / "exp_d/d4_1/outputs/eval/d41_full/combination/seed42",
        "corr_cfg": {"mode": "fixed"},
    },
    "d43_dino": {
        "label": "D4.3-DINO",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_dino/seed42/encoder_ema.pt",
        "combo_policy_ckpt": REPO_ROOT / "exp_d/d4_3/outputs/policies/d43_dino/combination/seed42/best.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_dino/seed42/chunk_cache_32x768.pt",
        "eval_combo_dir": REPO_ROOT / "exp_d/d4_3/outputs/eval/d43_dino/combination/seed42",
        "corr_cfg": {
            "mode": "dino_role",
            "temp": 0.10,
            "null_sim": 0.30,
            "detrend_cell_alpha": 0.70,
            "spatial_prior": 0.0,
            "top_m": 16,
        },
    },
    "d43_unified": {
        "label": "D4.3-Unified",
        "family": "d2",
        "encoder_ckpt": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42/encoder_ema.pt",
        "combo_policy_ckpt": REPO_ROOT / "exp_d/d4_3/outputs/policies/d43_unified/combination/seed42/best.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d4_3/outputs/pretrain/d43_unified/seed42/chunk_cache_32x768.pt",
        "eval_combo_dir": REPO_ROOT / "exp_d/d4_3/outputs/eval/d43_unified/combination/seed42",
        "corr_cfg": {
            "mode": "dino_role",
            "temp": 0.04,
            "null_sim": 0.25,
            "detrend_cell_alpha": 0.35,
            "spatial_prior": 0.12,
            "top_m": 3,
        },
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "family": "d3",
        "encoder_ckpt": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/encoder_ema.pt",
        "combo_policy_ckpt": REPO_ROOT / "exp_d/d3/outputs/policies/d3_cell_reuse/combination/seed42/best.pt",
        "chunk_cache": REPO_ROOT / "exp_d/d3/outputs/pretrain/d3_cell_reuse/seed42/chunk_cache_32x768.pt",
        "eval_combo_dir": REPO_ROOT / "exp_d/d3/outputs/eval/d3_cell_reuse/combination/seed42",
        "corr_cfg": {"mode": "fixed"},
    },
}


def ensure_dirs() -> None:
    for d in (
        D431_OUTPUT_DIR,
        D431_P0_PLACE_DIR,
        D431_P0_DIR_DIR,
        D431_P1_READER_DIR,
        D431_P1_INTERV_DIR,
        D431_ORACLE_CACHE_DIR,
        D431_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
