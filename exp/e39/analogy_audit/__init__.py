"""E39 Behavior Space Analogy Diagnostic (Frozen-Model Audit Only).

Evaluates whether frozen E37-0x, E38-B, and E38-C (plus frozen Stage-1 E0 reference)
exhibit word2vec-style parallelogram / vector-analogy structure:
    z(A_2) - z(A_1) ≈ z(B_2) - z(B_1)
    z_hat(B_2) = z(B_1) + z(A_2) - z(A_1)

Three diagnostic suites (ZERO retraining, ZERO modification to exp/e37 or exp/e38):
  - Exp A (`exp_a_cross_view.py`): DROID Left/Right cross-view delta consistency
      with strict removal of shared Wrist camera + multi-control verification.
  - Exp B (`exp_b_analogy.py`): Cross-scene behavior analogy retrieval on held-out
      LIBERO Chain, LIBERO Combo, and RLBench-18 (offline GT quadruples,
      multi-tier candidate pool difficulties, scene/time/object controls).
  - Exp C (`exp_c_reuse_discovery.py`): Unsupervised correspondence discovery
      (Router, RawCos, DynCos, Router∩RawCos, Router∩DynCos) with zero future/task/
      episode leakage -> 4-point analogy accuracy, offline physical correctness,
      and 3-way root-cause failure decomposition (Geometry vs Discovery vs Non-Additivity).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

REPO_EXP = Path(__file__).resolve().parent.parent.parent
WORKSPACE_ROOT = REPO_EXP.parent
E39_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = E39_ROOT / "outputs"
DATA_DIR = OUTPUT_DIR / "data"
EXP_A_DIR = OUTPUT_DIR / "exp_a"
EXP_B_DIR = OUTPUT_DIR / "exp_b"
EXP_C_DIR = OUTPUT_DIR / "exp_c"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORT_PATH = E39_ROOT / "REPORT.md"

EVAL_BANK_NPZ = DATA_DIR / "e39_eval_bank.npz"
EVAL_CLIPS_NPZ = DATA_DIR / "e39_eval_clips.npz"
EVAL_META_JSON = DATA_DIR / "e39_eval_meta.json"

# Exact read-only checkpoints (NEVER mutated)
E37_STAGE1_EMA_CKPT = (
    REPO_EXP / "e37" / "outputs" / "encoders" / "e37_full_metric" / "seed_42" / "stage1_4000_ema.pt"
)
E37_0X_24K_CKPT = (
    REPO_EXP / "e37" / "outputs" / "encoders" / "e37_ablation_lam_reuse" / "seed_42" / "last_ema.pt"
)
E38_B_24K_CKPT = (
    REPO_EXP / "e38" / "outputs" / "encoders" / "e38_b" / "seed_42" / "last_ema.pt"
)
E38_C_24K_CKPT = (
    REPO_EXP / "e38" / "outputs" / "encoders" / "e38_c" / "seed_42" / "last_ema.pt"
)

EXPECTED_E0_SHA256 = "e0f56fbaf623d537"
STATIC_ALPHA = 0.5
LOCAL_WINDOW_LEN = 16
FUTURE_HORIZON = 16
OP_DIM = 384
Z_OP_DIM = 1536

DATASET_NAMES: Tuple[str, ...] = ("chain", "combo", "rlbench")
DATASET_LABELS: Dict[str, str] = {
    "chain": "LIBERO Chain",
    "combo": "LIBERO Combo",
    "rlbench": "RLBench-18",
}
STAGE_NAMES: Tuple[str, ...] = (
    "approach",
    "grasp",
    "lift_up",
    "transport_closed",
    "place_down",
    "release_retreat",
)

# Frozen model comparison roster
MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "e37_0x": {
        "label": "E37-0x (Baseline)",
        "e38_variant": "e37_0x",
        "ckpt": E37_0X_24K_CKPT,
        "dynamic_input": False,
        "dynamic_target": False,
        "is_primary": True,
    },
    "e38_b": {
        "label": "E38-B (Dyn Target)",
        "e38_variant": "e38_b",
        "ckpt": E38_B_24K_CKPT,
        "dynamic_input": False,
        "dynamic_target": True,
        "is_primary": True,
    },
    "e38_c": {
        "label": "E38-C (Dyn In+Tgt)",
        "e38_variant": "e38_c",
        "ckpt": E38_C_24K_CKPT,
        "dynamic_input": True,
        "dynamic_target": True,
        "is_primary": True,
    },
    "e0_ref": {
        "label": "Stage-1 E0 (4K Ref)",
        "e38_variant": "e37_0x",
        "ckpt": E37_STAGE1_EMA_CKPT,
        "dynamic_input": False,
        "dynamic_target": False,
        "is_primary": False,
    },
}
PRIMARY_MODELS: Tuple[str, ...] = ("e37_0x", "e38_b", "e38_c")
ALL_MODELS: Tuple[str, ...] = ("e37_0x", "e38_b", "e38_c", "e0_ref")

# Physical GPUs 2, 3, 4 (NVIDIA RTX 6000D x3)
GPU_UUIDS: Dict[int, str] = {
    2: "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76",
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
}


def ensure_dirs() -> None:
    for d in (OUTPUT_DIR, DATA_DIR, EXP_A_DIR, EXP_B_DIR, EXP_C_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
