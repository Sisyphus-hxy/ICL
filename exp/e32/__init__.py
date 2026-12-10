"""E32 — Cross-Demonstration Behavioral Latent Geometry Diagnosis."""

from __future__ import annotations

from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent.parent
E32_ROOT = Path(__file__).resolve().parent
E32_OUTPUTS = E32_ROOT / "outputs"
E32_CACHE_DIR = E32_OUTPUTS / "cache"
E32_EMB_DIR = E32_OUTPUTS / "embeddings"
E32_PAIRS_DIR = E32_OUTPUTS / "pairs"
E32_METRICS_DIR = E32_OUTPUTS / "metrics"
E32_CASES_DIR = E32_OUTPUTS / "cases"
E32_FIGURES_DIR = E32_OUTPUTS / "figures"

E29_ENCODERS_DIR = EXP_ROOT / "e29" / "outputs" / "encoders"

MODELS = ("A_base", "B_reuse")
SEEDS = (42, 101, 202)
REPRS = ("z_op", "z_full", "z_res")

OP_DIM = 384
EMBED_DIM = 768
NUM_TOKENS = 4
LOCAL_WINDOW_LEN = 16

# Physical 8-class manipulation stages (strictly offline labels from 3D object + EE + contact kinematics)
MANIP_STAGES = (
    "Approach",        # 0
    "Grasp",           # 1
    "Lift",            # 2
    "Transport",       # 3
    "Lower_Place",     # 4
    "Release",         # 5
    "Articulate_Push", # 6
    "Retract_Free",    # 7
)

GRIP_PHASES = (
    "open_hold",
    "grasp_transition",
    "close_hold",
    "release_transition",
    "multi_transition",
)

CONTACT_STATES = (
    "open_free",
    "grasp_onto_obj",
    "grasp_empty",
    "close_holding",
    "close_empty_push",
    "release_from_obj",
    "release_empty",
)

PAIR_CATEGORIES = (
    "cross_scene_same_beh",
    "cross_object_same_beh",
    "same_scene_diff_beh",
    "same_task_diff_phase",
    "cross_task_related_beh",
)

CONTROL_2X2_CATEGORIES = (
    "beh_sim_vis_sim",
    "beh_sim_vis_diff",
    "beh_diff_vis_sim",
    "beh_diff_vis_diff",
)

STAGE_CONTRAST_CATEGORIES = (
    "grasp_grasp_xscene",
    "lift_lift_xscene",
    "place_place_xscene",
    "release_release_xscene",
    "grasp_lift_same_task",
    "grasp_lift_xtask",
    "lift_transport",
    "lift_place",
    "grasp_release",
    "approach_grasp",
)


def e29_ckpt_path(model_key: str, seed: int) -> Path:
    p = E29_ENCODERS_DIR / model_key / f"seed_{int(seed)}" / "last_ema.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Missing E29 checkpoint: {p}")
    return p


def ensure_dirs() -> None:
    for d in (
        E32_CACHE_DIR,
        E32_EMB_DIR,
        E32_PAIRS_DIR,
        E32_METRICS_DIR,
        E32_CASES_DIR,
        E32_FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
