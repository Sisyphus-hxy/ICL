"""E37-Metric Calibration: Dynamic Gradient-Calibrated Behavioral Metric Learning Sweep.

Keeps E37 architecture, 60K dataset/sampling, Encoder, Reuse, Fixed Anchor (E0),
LAM/Reuse/Anchor losses, AdamW optimizer, LR, Batch=256, and 24K steps strictly identical,
while sweeping the dynamic encoder gradient norm ratio ||g_metric|| / ||g_reuse||:
  - 0.00x: existing e37_ablation_lam_reuse (baseline, no re-training)
  - 0.10x: e37_m10 (NEW)
  - 0.15x: e37_m15 (NEW)
  - 0.20x: e37_m20 (NEW)
  - 0.50x: existing e37_full_metric (baseline, no re-training)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
CAL_ROOT = Path(__file__).resolve().parent
CAL_OUTPUT_DIR = CAL_ROOT / "outputs"

CAL_ENCODERS_DIR = CAL_OUTPUT_DIR / "encoders"
CAL_REPR_DIR = CAL_OUTPUT_DIR / "repr_eval"
CAL_POLICIES_DIR = CAL_OUTPUT_DIR / "policies"
CAL_CLOSED_LOOP_DIR = CAL_OUTPUT_DIR / "closed_loop"
CAL_FIGURES_DIR = CAL_OUTPUT_DIR / "figures"

# Shared E37 Stage 1 (step 4000) Fixed Anchor E0 checkpoint
E37_OUTPUT_DIR = REPO_ROOT / "e37" / "outputs"
E37_STAGE1_E0_CKPT = E37_OUTPUT_DIR / "encoders" / "e37_full_metric" / "seed_42" / "stage1_4000.pt"
E37_STAGE1_E0_EMA_CKPT = E37_OUTPUT_DIR / "encoders" / "e37_full_metric" / "seed_42" / "stage1_4000_ema.pt"

# Calibration run names & target metric / reuse encoder gradient ratios
RUN_M10 = "e37_m10"
RUN_M15 = "e37_m15"
RUN_M20 = "e37_m20"
CALIBRATION_RUNS: Dict[str, float] = {
    RUN_M10: 0.10,
    RUN_M15: 0.15,
    RUN_M20: 0.20,
}

# Physical GPU 2 (NVIDIA RTX 6000D, 85651 MiB, verified in GEMINI.md)
GPU2_SPEC: Dict[str, object] = {
    "physical_idx": 2,
    "uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
    "cuda_default_idx": 1,
    "egl_id": 2,
    "name": "NVIDIA RTX 6000D",
}


def _resolve_python(env_var: str, candidates: Tuple[Path, ...]) -> Path:
    override = os.environ.get(env_var)
    if override:
        return Path(override)
    for c in candidates:
        if c.is_file():
            return c
    return Path(sys.executable)


TRAIN_PYTHON = _resolve_python(
    "E37_TRAIN_PYTHON",
    (
        WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python",
        WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python",
    ),
)


def cal_encoder_dir(run_name: str, seed: int = 42) -> Path:
    return CAL_ENCODERS_DIR / str(run_name) / f"seed_{int(seed)}"


def cal_encoder_ckpt(run_name: str, seed: int = 42) -> Path:
    return cal_encoder_dir(run_name, seed) / "last_ema.pt"


def cal_policy_dir(benchmark: str, budget_tag: str, run_name: str, seed: int = 42) -> Path:
    return CAL_POLICIES_DIR / str(benchmark) / str(budget_tag) / str(run_name) / f"seed_{int(seed)}"


def ensure_dirs() -> None:
    for d in (
        CAL_OUTPUT_DIR,
        CAL_ENCODERS_DIR,
        CAL_REPR_DIR,
        CAL_POLICIES_DIR,
        CAL_CLOSED_LOOP_DIR,
        CAL_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
