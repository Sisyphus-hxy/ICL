"""D14 — RLBench Cross-Benchmark Transfer (`exp_d/d14/`).

Evaluates 6 strictly frozen Behavior Encoders (zero encoder retraining/finetuning, seed=42,
no hyperparameter sweeping, no CF/NoDemo closed-loop runs) transferred to RLBench-18 PerAct:
  1. `raw_125hz`     : Pure DINO 1.25Hz (4-frame mean-pool)
  2. `lam_base`      : LAM_Base (LIBERO-only, ungated)
  3. `d3_cell_reuse` : D3-CellReuse (LIBERO-only, E0-native Top-8 soft gate)
  4. `d13_2_lam`     : D13.2-LAM (LIBERO+DROID Mixed 32K, Pure LAM, ungated)
  5. `d13_2_a`       : D13.2-A (Mixed Same-Domain Reuse, E0-native; pre-specified primary)
  6. `d13_2_d`       : D13.2-D (Mixed Global Reuse, DINO Top-2+6)

Locked Phase-0 Protocol Invariants:
  - 18 PerAct tasks, strictly 10 action-labeled training demos/task (180 demos total),
    25 paired test episodes/task (450 episodes/model).
  - Dual camera Front + Wrist (128x128 OpenCV upright), frozen DINOv2 Reg-B/14 4x4 spatial
    patches (`2 x 16 x 768`), physical dt = 0.05s (20.0 Hz) -> stride=4 (5.0 Hz, dt=0.20s)
    -> 4 sampled frames = 0.80s behavior chunks (1.25 Hz), W=0, 32x768 interface.
  - Exact unmodified 38.47M `DroidCompactPolicy` (`D2CompactPolicy` core + 8D proprio MLP +
    8D action UNet) trained multi-task across all 18 tasks, seed=42, H_pred=16, H_exec=12,
    absolute 7D Franka Panda joint targets + 1D binary gripper (`1=open, 0=closed`),
    executed via unmodified `MoveArmThenGripper(JointPosition(absolute_mode=True), Discrete())`.
  - Single pure-visual Demo Prompt (same task, same variation, different trajectory) with
    strict zero-leakage isolation across train_labeled / train_prompt / val / test_prompt / test.
  - Zero language, zero task ID, zero demo actions, zero GT object state.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Tuple

from exp_d.d2 import (
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINO_DIM,
    EXEC_HORIZON,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d13_2 import (
    D13_2_OUTPUT_DIR,
    resolve_model_artifacts as resolve_d13_2_model_artifacts,
)
from exp_d.d13_3 import D13_2_HIST_ROBOLAB_ISAAC6_DIR

# ---------------------------------------------------------------------------
# Isolated Output Paths under exp_d/d14/
# ---------------------------------------------------------------------------
D14_ROOT = Path(__file__).resolve().parent
D14_OUTPUT_DIR = D14_ROOT / "outputs"
D14_PHASE0_DIR = D14_OUTPUT_DIR / "phase0"
D14_CACHE_DIR = D14_OUTPUT_DIR / "chunk_caches"
D14_POLICY_DIR = D14_OUTPUT_DIR / "policies"
D14_EVAL_DIR = D14_OUTPUT_DIR / "eval"
D14_TABLES_DIR = D14_OUTPUT_DIR / "tables"
D14_FIGURES_DIR = D14_OUTPUT_DIR / "figures"
D14_LOG_DIR = D14_OUTPUT_DIR / "logs"

# External read-only assets
RLBENCH_ARCHIVE_ROOT = REPO_ROOT / "datasets" / "rlbench" / "peract" / "archives"
RLBENCH_DINO_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s1_p4x4_rlbench"
RLBENCH_RUN_SH = REPO_ROOT / "rlbench_env" / "run.sh"
TRAIN_PYTHON = Path(
    os.environ.get("D14_PYTHON_BIN", str(REPO_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"))
)

# Verified Host GPU 0 & GPU 1 UUIDs (RTX A6000 48GB each)
GPU0_UUID = "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43"
GPU1_UUID = "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272"

# ---------------------------------------------------------------------------
# RLBench-18 Protocol Constants
# ---------------------------------------------------------------------------
RLBENCH_FPS: float = 20.0               # Verified dt = 0.0500s
RLBENCH_STRIDE_5HZ: int = 4             # 20 / 4 = 5.0 Hz (dt = 0.20s)
RLBENCH_CHUNK_FRAMES: int = 4           # 4 sampled frames = 0.80s (1.25 Hz chunks)
RLBENCH_ACTION_DIM: int = 8             # 7D absolute joint_pos (rad) + 1D binary gripper (1=open, 0=closed)
RLBENCH_PROPRIO_DIM: int = 8            # 7D current joint_pos (rad) + 1D current gripper_open (0/1)
RLBENCH_ACTION_HORIZON: int = 16        # H_pred = 16 (0.80s @ 20 Hz)
RLBENCH_EXEC_HORIZON: int = 12          # H_exec = 12 (0.60s @ 20 Hz; divisible by stride=4!)
RLBENCH_TRAIN_PER_TASK: int = 10        # Strictly 10 action-labeled demos / task = 180 total
RLBENCH_TEST_PER_TASK: int = 25         # Strictly 25 paired test episodes / task = 450 total
RLBENCH_POLICY_STEPS: int = COMBO_TOTAL_STEPS   # 20,000 steps (exact match to LIBERO Combo & RoboLab)
RLBENCH_VAL_EVERY: int = COMBO_VAL_EVERY        # 2,000 steps
EXPECTED_DROID_POLICY_PARAMS: int = 38_472_425
MAX_DEMO_CHUNKS: int = 50               # Matches e5.MAX_DEMO_LEN

# Franka Panda physical joint limits verified in CoppeliaSim RLBench
FRANKA_JOINT_LO: Tuple[float, ...] = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
FRANKA_JOINT_HI: Tuple[float, ...] = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)

PERACT_18_TASKS: Tuple[str, ...] = (
    "close_jar",
    "insert_onto_square_peg",
    "light_bulb_in",
    "meat_off_grill",
    "open_drawer",
    "place_cups",
    "place_shape_in_shape_sorter",
    "place_wine_at_rack_location",
    "push_buttons",
    "put_groceries_in_cupboard",
    "put_item_in_drawer",
    "put_money_in_safe",
    "reach_and_drag",
    "slide_block_to_color_target",
    "stack_blocks",
    "stack_cups",
    "sweep_to_dustpan_of_size",
    "turn_tap",
)

# Task taxonomy for Phase 2 transfer gain breakdown (manipulation type & complexity)
TASK_METADATA: Dict[str, Dict[str, Any]] = {
    "close_jar": {"category": "precision_grasp_place", "complexity": "medium", "n_var_family": "high_var", "med_len": 166},
    "insert_onto_square_peg": {"category": "precision_insertion", "complexity": "high", "n_var_family": "high_var", "med_len": 177},
    "light_bulb_in": {"category": "precision_insertion", "complexity": "high", "n_var_family": "high_var", "med_len": 237},
    "meat_off_grill": {"category": "pick_and_place", "complexity": "low", "n_var_family": "low_var", "med_len": 125},
    "open_drawer": {"category": "articulated_contact", "complexity": "low", "n_var_family": "low_var", "med_len": 109},
    "place_cups": {"category": "multi_step_long", "complexity": "high", "n_var_family": "low_var", "med_len": 425},
    "place_shape_in_shape_sorter": {"category": "precision_insertion", "complexity": "medium", "n_var_family": "low_var", "med_len": 161},
    "place_wine_at_rack_location": {"category": "pick_and_place", "complexity": "medium", "n_var_family": "low_var", "med_len": 190},
    "push_buttons": {"category": "push_slide_contact", "complexity": "medium", "n_var_family": "high_var", "med_len": 109},
    "put_groceries_in_cupboard": {"category": "pick_and_place", "complexity": "medium", "n_var_family": "high_var", "med_len": 204},
    "put_item_in_drawer": {"category": "multi_step_long", "complexity": "high", "n_var_family": "low_var", "med_len": 397},
    "put_money_in_safe": {"category": "pick_and_place", "complexity": "medium", "n_var_family": "low_var", "med_len": 174},
    "reach_and_drag": {"category": "tool_use_push", "complexity": "medium", "n_var_family": "high_var", "med_len": 168},
    "slide_block_to_color_target": {"category": "push_slide_contact", "complexity": "low", "n_var_family": "low_var", "med_len": 151},
    "stack_blocks": {"category": "multi_step_long", "complexity": "high", "n_var_family": "high_var", "med_len": 474},
    "stack_cups": {"category": "precision_grasp_place", "complexity": "high", "n_var_family": "high_var", "med_len": 227},
    "sweep_to_dustpan_of_size": {"category": "tool_use_push", "complexity": "low", "n_var_family": "low_var", "med_len": 120},
    "turn_tap": {"category": "articulated_contact", "complexity": "low", "n_var_family": "low_var", "med_len": 141},
}

# Six Frozen Encoders (exact required order)
SIX_MODELS: Tuple[str, ...] = (
    "raw_125hz",
    "lam_base",
    "d3_cell_reuse",
    "d13_2_lam",
    "d13_2_a",
    "d13_2_d",
)

PRIMARY_MULTISOURCE_MODEL: str = "d13_2_a"

MODEL_DISPLAY: Dict[str, Dict[str, str]] = {
    "raw_125hz": {"label": "Pure DINO 1.25Hz", "short": "Pure DINO", "regime": "None (Frozen DINO)"},
    "lam_base": {"label": "LAM_Base (LIBERO-only)", "short": "LAM_Base", "regime": "LIBERO-only"},
    "d3_cell_reuse": {"label": "D3-CellReuse (LIBERO-only)", "short": "D3-Reuse", "regime": "LIBERO-only"},
    "d13_2_lam": {"label": "D13.2-LAM (LIBERO+DROID)", "short": "D13.2-LAM", "regime": "LIBERO+DROID"},
    "d13_2_a": {"label": "D13.2-A (Mixed Same-Dom Reuse)", "short": "D13.2-A*", "regime": "LIBERO+DROID"},
    "d13_2_d": {"label": "D13.2-D (Mixed Global Reuse)", "short": "D13.2-D", "regime": "LIBERO+DROID"},
}


def ensure_dirs() -> None:
    for d in (
        D14_OUTPUT_DIR,
        D14_PHASE0_DIR,
        D14_CACHE_DIR,
        D14_POLICY_DIR,
        D14_EVAL_DIR,
        D14_TABLES_DIR,
        D14_FIGURES_DIR,
        D14_LOG_DIR,
        D14_LOG_DIR / "matplotlib",
    ):
        d.mkdir(parents=True, exist_ok=True)


def p4x4_bank_path() -> Path:
    return D14_PHASE0_DIR / "rlbench_p4x4_s4_bank.pt"


def split_manifest_path() -> Path:
    return D14_PHASE0_DIR / "split_manifest.json"


def phase0_report_path() -> Path:
    return D14_PHASE0_DIR / "phase0_verification.json"


def chunk_cache_path(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    return D14_CACHE_DIR / f"{model_key}_s{seed}_chunks_32x768.pt"


def policy_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    return D14_POLICY_DIR / model_key / f"seed{seed}"


def eval_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    return D14_EVAL_DIR / model_key / f"seed{seed}"


def resolve_d14_model(model_key: str, seed: int = DEFAULT_SEED) -> Dict[str, Any]:
    assert model_key in SIX_MODELS, f"Unknown D14 model_key={model_key!r}"
    base = resolve_d13_2_model_artifacts(model_key, seed=seed)
    disp = MODEL_DISPLAY[model_key]
    return {
        **base,
        "model_key": model_key,
        "display_label": disp["label"],
        "display_short": disp["short"],
        "regime": disp["regime"],
        "d14_chunk_cache": chunk_cache_path(model_key, seed),
        "d14_policy_dir": policy_dir(model_key, seed),
        "d14_policy_ckpt": policy_dir(model_key, seed) / "best.pt",
        "d14_eval_dir": eval_dir(model_key, seed),
        "robolab_isaac6_eval": (
            D13_2_HIST_ROBOLAB_ISAAC6_DIR / model_key / f"seed{seed}"
            if model_key in ("raw_125hz", "lam_base", "d3_cell_reuse")
            else base["robolab_eval"]
        ),
    }
