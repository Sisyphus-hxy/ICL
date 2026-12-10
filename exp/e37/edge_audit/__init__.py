"""E37 — Reuse Graph Semantic Audit (`exp/e37/edge_audit/`).

Strictly read-only audit of frozen E37 models (NO encoder retraining, NO loss changes, NO multi-head):
  - `0x`  : E37 Reuse+Anchor (0.00x metric)
  - `M10` : E37-M10 (0.10x metric)
  - `M20` : E37-M20 (0.20x metric)
  - `M50` : E37-M50 / E37 Full (0.50x metric)

Modules:
  - `build_audit_bank.py`      : Zero-leakage 1536-sample held-out bank (Chain 512 + Combo 500 + RLBench 524)
                                 with current & non-overlapping future physical GT and pairwise feature matrices.
  - `extract_matrices.py`      : Frozen Encoder / Router / Predictor extraction (`C`, `S`, `W`, `U`, `L_null`),
                                 wrist-camera ablations, and DROID non-shared-wrist Reuse/Router/Utility audit.
  - `exp_a_attribution.py`     : Experiment A — 6-Factor & 3-Way Current/Future/Visual Semantic Attribution.
  - `exp_b_counterfactual.py`  : Experiment B — Confounder-Controlled Counterfactual Donor Tests.
  - `exp_c_mutual_hub.py`      : Experiment C — Mutual Edge Purity, Hub Audit, Reuse vs Cosine Graph, Case Studies.
  - `plot_and_report.py`       : Publication-grade figures and quantitative tables for `REPORT.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

EDGE_AUDIT_DIR = Path(__file__).resolve().parent
EXP_ROOT = EDGE_AUDIT_DIR.parent.parent
REPO_ROOT = EXP_ROOT.parent

DATA_DIR = EDGE_AUDIT_DIR / "data"
MODELS_DATA_DIR = DATA_DIR / "models"
RESULTS_DIR = EDGE_AUDIT_DIR / "results"
FIGURES_DIR = EDGE_AUDIT_DIR / "figures"

AUDIT_BANK_NPZ = DATA_DIR / "audit_bank_1536.npz"
AUDIT_CLIPS_NPZ = DATA_DIR / "audit_clips_1536.npz"
AUDIT_META_JSON = DATA_DIR / "audit_bank_meta.json"

# Exact frozen 24K EMA checkpoints (all share Fixed Anchor E0 sha=e0f56fbaf623d537, delta_z0_rms=0.914894)
MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "0x": {
        "label": "Reuse+Anchor (0×)",
        "short": "0×",
        "metric_ratio": "0.00×",
        "ckpt": str(EXP_ROOT / "e37" / "outputs" / "encoders" / "e37_ablation_lam_reuse" / "seed_42" / "last_ema.pt"),
    },
    "M10": {
        "label": "E37-M10 (0.10×)",
        "short": "M10",
        "metric_ratio": "0.10×",
        "ckpt": str(EXP_ROOT / "e37_metric_calibration" / "outputs" / "encoders" / "e37_m10" / "seed_42" / "last_ema.pt"),
    },
    "M20": {
        "label": "E37-M20 (0.20×)",
        "short": "M20",
        "metric_ratio": "0.20×",
        "ckpt": str(EXP_ROOT / "e37_metric_calibration" / "outputs" / "encoders" / "e37_m20" / "seed_42" / "last_ema.pt"),
    },
    "M50": {
        "label": "E37-M50 (0.50×)",
        "short": "M50",
        "metric_ratio": "0.50×",
        "ckpt": str(EXP_ROOT / "e37" / "outputs" / "encoders" / "e37_full_metric" / "seed_42" / "last_ema.pt"),
    },
}

MODEL_ORDER: Tuple[str, ...] = ("0x", "M10", "M20", "M50")

# Physical GPUs 2, 3, 4 (NVIDIA RTX 6000D, 85 GB VRAM each)
GPU_UUIDS: Dict[int, str] = {
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
}

DATASET_NAMES: Tuple[str, ...] = ("chain", "combination", "rlbench")
STAGE_NAMES: Tuple[str, ...] = (
    "approach",
    "grasp",
    "lift_up",
    "transport_closed",
    "place_down",
    "release_retreat",
)
GRIP_PHASE_NAMES: Tuple[str, ...] = (
    "open_static",
    "open_move",
    "closing",
    "closed_move",
    "opening",
)

N_CHAIN = 512
N_COMBO = 500
N_RLBENCH = 524
N_TOTAL = N_CHAIN + N_COMBO + N_RLBENCH  # 1536

BANK_SEED = 37800


def ensure_audit_dirs() -> None:
    for d in (DATA_DIR, MODELS_DATA_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
