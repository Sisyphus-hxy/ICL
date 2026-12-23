"""D13-RoboLab — Cross-Embodiment DROID Downstream Policy & Closed-Loop Simulation Benchmark.

Strictly preserves all 5 frozen Behavior Encoders (`raw_125hz`, `lam_base`, `d3_cell_reuse`,
`d13_lam`, `d13_reuse`) without modifying any encoder weights or pretraining data:
  - Frozen DINOv2 Reg-B/14 4x4 patches (`2 cams x 16 patches x 768D`), exact bicubic antialias
    224x224 parity with `dinov2/extract_droid.py`.
  - Exact 15 Hz native RoboLab control rate -> `stride=3` (5.0 Hz, dt=0.20s) -> 4-frame
    0.80s behavior chunks (`1.25 Hz`) -> unified `32 x 768` export interface.
  - Unmodified 37.54M `D2CompactPolicy` core + lightweight 8D DROID proprio projection
    (~37.55M total), predicting 8D DROID actions (`7D delta joint_pos + 1D gripper [0, 1]`,
    `H_pred=16`, `H_exec=12`), trained identically across all 5 frozen encoders (`seed=42`).
  - Official RoboLab Isaac Sim 5.0 / Isaac Lab 2.2.0 evaluation via MsgPack WebSocket
    Server-Client architecture across 4+1 protocols:
      `default`, `shifted` (unseen randomized layouts), `counterfactual` (same-scene opposite
      task demo!), `no_demo`, and `real_demo` (real-world DROID 1.0.1 video prompts!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

ROBOLAB_EXP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROBOLAB_EXP_ROOT.parent.parent.parent
ROBOLAB_REPO_ROOT = REPO_ROOT / "robolab"

ROBOLAB_OUTPUT_DIR = ROBOLAB_EXP_ROOT / "outputs"
ROBOLAB_DEMO_DIR = ROBOLAB_OUTPUT_DIR / "demos"
ROBOLAB_CACHE_DIR = ROBOLAB_OUTPUT_DIR / "chunk_caches"
ROBOLAB_POLICY_DIR = ROBOLAB_OUTPUT_DIR / "policies"
ROBOLAB_EVAL_DIR = ROBOLAB_OUTPUT_DIR / "eval"
ROBOLAB_REAL_PROMPT_DIR = ROBOLAB_OUTPUT_DIR / "real_prompts"
ROBOLAB_TABLES_DIR = ROBOLAB_OUTPUT_DIR / "tables"
ROBOLAB_FIGURES_DIR = ROBOLAB_OUTPUT_DIR / "figures"
ROBOLAB_LOG_DIR = ROBOLAB_OUTPUT_DIR / "logs"

# Temporal & control alignment with DROID 1.0.1 & D13 pretraining
ROBOLAB_FPS: int = 15
ROBOLAB_STRIDE_5HZ: int = 3         # 15 / 3 = 5.0 Hz (dt = 0.20s)
ROBOLAB_CHUNK_FRAMES: int = 4       # 4 sampled frames = 0.80s (1.25 Hz chunks)
ROBOLAB_RAW_CHUNK_FRAMES: int = 12  # 4 * 3 = 12 raw frames @ 15 Hz
ROBOLAB_ACTION_DIM: int = 8         # 7D delta joint_pos (rad) + 1D gripper [0=open, 1=closed]
ROBOLAB_PROPRIO_DIM: int = 8        # 7D arm joint_pos (rad) + 1D gripper_pos [0, 1]
ROBOLAB_ACTION_HORIZON: int = 16    # H_pred = 16 (~1.07s @ 15 Hz)
ROBOLAB_EXEC_HORIZON: int = 12      # H_exec = 12 (= 0.80s = 1 behavior chunk @ 15 Hz)
DEFAULT_SEED: int = 42

# Five-model comparison (identical order & keys as D13 LIBERO)
ALL_FIVE_MODELS: Tuple[str, ...] = (
    "raw_125hz",
    "lam_base",
    "d3_cell_reuse",
    "d13_lam",
    "d13_reuse",
)

# Candidate RoboLab-DROID benchmark tasks:
#   5 strict same-scene Counterfactual pairs (10 tasks) + 4 classic single-scene tasks (14 candidates).
#   After scripted-expert verification, we lock the verified benchmark suite in `suite_manifest.json`.
CANDIDATE_TASKS: Dict[str, Dict[str, Any]] = {
    # --- Pair 1: two_bin.usda (SAME object `mustard`, OPPOSITE target bin!) ---
    "MustardInLeftBinTask": {
        "scene": "two_bin.usda",
        "object": "mustard",
        "target": "grey_bin_left",
        "is_surface": False,
        "cf_partner": "MustardInRightBinTask",
        "pair_group": "pair1_two_bin_dest",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["mustard", "bottle", "bin", "put", "left"],
    },
    "MustardInRightBinTask": {
        "scene": "two_bin.usda",
        "object": "mustard",
        "target": "grey_bin_right",
        "is_surface": False,
        "cf_partner": "MustardInLeftBinTask",
        "pair_group": "pair1_two_bin_dest",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["mustard", "bottle", "bin", "put", "right"],
    },
    # --- Pair 2: foodpacking_1bin_1box_1can.usda (DIFFERENT object, SAME bin!) ---
    "FoodPacking1BoxesTask": {
        "scene": "foodpacking_1bin_1box_1can.usda",
        "object": "cheez_it",
        "target": "bin_a06",
        "is_surface": False,
        "cf_partner": "FoodPacking1CansTask",
        "pair_group": "pair2_foodpack_obj",
        "grasp_z_frac": 0.50,
        "drop_clearance": 0.12,
        "real_droid_keywords": ["box", "bin", "pack", "put"],
    },
    "FoodPacking1CansTask": {
        "scene": "foodpacking_1bin_1box_1can.usda",
        "object": "tomato_soup_can",
        "target": "bin_a06",
        "is_surface": False,
        "cf_partner": "FoodPacking1BoxesTask",
        "pair_group": "pair2_foodpack_obj",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["can", "bin", "put"],
    },
    # --- Pair 3: butter_raisin_box_grey_bin.usda (DIFFERENT object, SAME bin!) ---
    "SmallerObjectButterInBinTask": {
        "scene": "butter_raisin_box_grey_bin.usda",
        "object": "butter",
        "target": "grey_bin",
        "is_surface": False,
        "pred_tolerance": 0.02,
        "cf_partner": "LargerObjectRaisinBoxInBinTask",
        "pair_group": "pair3_size_obj",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["box", "bin", "put"],
    },
    "LargerObjectRaisinBoxInBinTask": {
        "scene": "butter_raisin_box_grey_bin.usda",
        "object": "raisin_box",
        "target": "grey_bin",
        "is_surface": False,
        "pred_tolerance": 0.02,
        "cf_partner": "SmallerObjectButterInBinTask",
        "pair_group": "pair3_size_obj",
        "grasp_z_frac": 0.50,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["box", "bin", "put"],
    },
    # --- Pair 4: fruits_in_basket.usda (SAME object `redonion`, DIFFERENT target!) ---
    "FruitsOnionTask": {
        "scene": "fruits_in_basket.usda",
        "object": "redonion",
        "target": "wooden_bowl",
        "is_surface": False,
        "cf_partner": "FruitsOnionToPlateTask",
        "pair_group": "pair4_fruits_dest",
        "grasp_z_frac": 0.40,
        "drop_clearance": 0.08,
        "real_droid_keywords": ["onion", "bowl", "put"],
    },
    "FruitsOnionToPlateTask": {
        "scene": "fruits_in_basket.usda",
        "object": "redonion",
        "target": "clay_plates",
        "is_surface": True,
        "cf_partner": "FruitsOnionTask",
        "pair_group": "pair4_fruits_dest",
        "grasp_z_frac": 0.40,
        "drop_clearance": 0.05,
        "real_droid_keywords": ["onion", "plate", "put"],
    },
    # --- Pair 5: clutter_fruit_bottle_bluebin.usda (Cluttered, DIFFERENT object!) ---
    "SmallPumpkinInBinTask": {
        "scene": "clutter_fruit_bottle_bluebin.usda",
        "object": "pumpkinsmall",
        "target": "right_bin",
        "is_surface": False,
        "cf_partner": "BigPumpkinInBinTask",
        "pair_group": "pair5_clutter_obj",
        "grasp_z_frac": 0.40,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["pumpkin", "fruit", "bin", "put"],
    },
    "BigPumpkinInBinTask": {
        "scene": "clutter_fruit_bottle_bluebin.usda",
        "object": "pumpkinlarge",
        "target": "right_bin",
        "is_surface": False,
        "cf_partner": "SmallPumpkinInBinTask",
        "pair_group": "pair5_clutter_obj",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["pumpkin", "fruit", "bin", "put"],
    },
    # --- Classic Single-Scene Tasks (diverse objects & direct real-DROID overlap) ---
    "BananaInBowlTask": {
        "scene": "banana_bowl.usda",
        "object": "banana",
        "target": "bowl",
        "is_surface": False,
        "cf_partner": None,
        "pair_group": "single_classic",
        "grasp_z_frac": 0.40,
        "drop_clearance": 0.09,
        "real_droid_keywords": ["banana", "bowl", "put"],
    },
    "BananaOnPlateTask": {
        "scene": "bagel_plate_banana_bowl.usda",
        "object": "banana",
        "target": "plate_large",
        "is_surface": True,
        "cf_partner": None,
        "pair_group": "single_classic",
        "grasp_z_frac": 0.40,
        "drop_clearance": 0.06,
        "real_droid_keywords": ["banana", "plate", "put"],
    },
    "RubiksCubeTask": {
        "scene": "rubiks_cube_bowl.usda",
        "object": "rubiks_cube",
        "target": "bowl",
        "is_surface": False,
        "cf_partner": None,
        "pair_group": "single_classic",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.08,
        "real_droid_keywords": ["cube", "block", "bowl", "put"],
    },
    "MarkerInMugTask": {
        "scene": "workdesk.usda",
        "object": "marker",
        "target": "ceramic_mug",
        "is_surface": False,
        "cf_partner": None,
        "pair_group": "single_classic",
        "grasp_z_frac": 0.35,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["marker", "mug", "put"],
    },
    "SauceBottlesCrateTask": {
        "scene": "bottles_crate.usda",
        "object": "bbq_sauce_bottle",
        "target": "purple_crate",
        "is_surface": False,
        "cf_partner": None,
        "pair_group": "single_classic",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.10,
        "real_droid_keywords": ["bottle", "bin", "crate", "put"],
    },
    "ButterAboveRaisinTask": {
        "scene": "butter_raisin_box.usda",
        "object": "butter",
        "target": "raisin_box",
        "is_surface": True,
        "cf_partner": None,
        "pair_group": "single_classic",
        "grasp_z_frac": 0.45,
        "drop_clearance": 0.04,
        "real_droid_keywords": ["box", "top", "put"],
    },
}

# Locked 10-task RoboLab-DROID benchmark suite:
#   - 4 verified same-scene Counterfactual pairs (8 tasks: 2 destination-CF + 2 object-CF)
#   - 2 fast classic single-scene tasks (`RubiksCubeTask`, `SauceBottlesCrateTask`)
LOCKED_10_TASKS: Tuple[str, ...] = (
    "MustardInLeftBinTask",
    "MustardInRightBinTask",
    "FoodPacking1BoxesTask",
    "FoodPacking1CansTask",
    "SmallerObjectButterInBinTask",
    "LargerObjectRaisinBoxInBinTask",
    "FruitsOnionTask",
    "FruitsOnionToPlateTask",
    "RubiksCubeTask",
    "SauceBottlesCrateTask",
)


def ensure_robolab_dirs() -> None:
    for d in (
        ROBOLAB_OUTPUT_DIR,
        ROBOLAB_DEMO_DIR,
        ROBOLAB_CACHE_DIR,
        ROBOLAB_POLICY_DIR,
        ROBOLAB_EVAL_DIR,
        ROBOLAB_REAL_PROMPT_DIR,
        ROBOLAB_TABLES_DIR,
        ROBOLAB_FIGURES_DIR,
        ROBOLAB_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def robolab_policy_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    return ROBOLAB_POLICY_DIR / model_key / f"seed{seed}"


def robolab_eval_dir(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    return ROBOLAB_EVAL_DIR / model_key / f"seed{seed}"


def robolab_chunk_cache_path(model_key: str, seed: int = DEFAULT_SEED) -> Path:
    return ROBOLAB_CACHE_DIR / f"{model_key}_s{seed}_chunks_32x768.pt"
