"""D6.3 — Stage-Dependent Local Behavior Reuse Diagnosis (`exp_d/d6_3/`).

Pure diagnostic experiment (zero retraining, zero architecture edits):
  1. Cross-task local reuse structure diagnosis (4 donor categories, natural & balanced pools, 5 stages)
  2. Stage-switching capability along full trajectories (SS_DG vs DS_SG curves, Switch Score, event timing)
  3. Real effectiveness of local reuse (forced 4-category donor replacement in frozen `forward_pred`,
     controlled partial-effect regression, grasp/release physical compatibility, BiB/Non-BiB asymmetry)
  4. Representation channel (`Router / z_op / z_ctx / full`) comparison & downstream association.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    D2_EVAL_DIR,
    D2_PRETRAIN_DIR,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    REPO_ROOT,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d3 import D2_E38B_PRETRAIN_DIR, D3_EVAL_DIR, D3_PRETRAIN_DIR
from exp_d.d4_1 import D41_EVAL_DIR, D41_PRETRAIN_DIR
from exp_d.d4_3 import D43_EVAL_DIR, D43_PRETRAIN_DIR
from exp_d.d5_2 import D52_OUTPUT_DIR
from exp_d.d6 import D6_EVAL_DIR, D6_PRETRAIN_DIR
from exp_d.d6_2 import D62_GT_DIR, MACRO_STAGE_NAMES

D63_ROOT = Path(__file__).resolve().parent
D63_OUTPUT_DIR = D63_ROOT / "outputs"
D63_CACHE_DIR = D63_OUTPUT_DIR / "cache"
D63_PART1_DIR = D63_OUTPUT_DIR / "part1_cross_task_reuse"
D63_PART2_DIR = D63_OUTPUT_DIR / "part2_stage_switching"
D63_PART3_DIR = D63_OUTPUT_DIR / "part3_reuse_effectiveness"
D63_PART4_DIR = D63_OUTPUT_DIR / "part4_repr_downstream"
D63_FIG_DIR = D63_OUTPUT_DIR / "figures"
D63_LOG_DIR = D63_OUTPUT_DIR / "logs"

# Assigned physical GPUs 3, 4, 5 (RTX 6000D, 85 GiB each, verified UUIDs)
D63_GPU_UUIDS: Dict[int, str] = {
    3: "GPU-94ebe998-3475-f4c4-c93f-f942851c0230",
    4: "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69",
    5: "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5",
}

STAGE_NAMES: List[str] = ["approach", "grasp", "carry", "release", "retreat"]
CAT_NAMES: List[str] = ["SS_SG", "SS_DG", "DS_SG", "DS_DG"]
CAT_LABELS_ZH: Dict[str, str] = {
    "SS_SG": "同源同目标 (A→B)",
    "SS_DG": "同源异目标 (A→C)",
    "DS_SG": "异源同目标 (D→B)",
    "DS_DG": "异源异目标 (D→E)",
}

# All 8 diagnostic models: 6 primary controls + 2 supplemental (D4.1-Full, D4.3-Unified)
MODEL_ORDER: List[str] = [
    "raw_125hz",
    "lam_base",
    "d2_e38b",
    "d3_cell_reuse",
    "d6_proj",
    "d6_norm",
    "d41_full",
    "d43_unified",
]

REUSE_MODELS: List[str] = [
    "d2_e38b",
    "d3_cell_reuse",
    "d6_proj",
    "d6_norm",
    "d41_full",
    "d43_unified",
]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "raw_125hz": {
        "label": "Raw DINO 1.25Hz",
        "kind": "raw_125hz",
        "has_encoder": False,
        "has_router": False,
        "has_pz_router": False,
        "router_kind": None,
        "encoder_ckpt": None,
        "full_ckpt": None,
        "combo_eval_dir": D52_OUTPUT_DIR / "dense_5hz" / "eval" / "h12" / "base_1_25hz" / "combination" / "seed42",
    },
    "lam_base": {
        "label": "LAM_Base",
        "kind": "lam_base",
        "has_encoder": True,
        "has_router": False,
        "has_pz_router": False,
        "router_kind": None,
        "encoder_ckpt": D2_PRETRAIN_DIR / "dino32_base" / "seed42" / "encoder_ema.pt",
        "full_ckpt": None,
        "combo_eval_dir": D2_EVAL_DIR / "dino32_base" / "combination" / "seed42",
    },
    "d2_e38b": {
        "label": "D2 E38-B",
        "kind": "d2",
        "has_encoder": True,
        "has_router": True,
        "has_pz_router": False,
        "router_kind": "d2_chunk",
        "encoder_ckpt": D2_E38B_PRETRAIN_DIR / "encoder_ema.pt",
        "full_ckpt": D2_E38B_PRETRAIN_DIR / "latest_full.pt",
        "combo_eval_dir": D2_EVAL_DIR / "dino32_e38b" / "combination" / "seed42",
    },
    "d3_cell_reuse": {
        "label": "D3-CellReuse",
        "kind": "d3",
        "has_encoder": True,
        "has_router": True,
        "has_pz_router": False,
        "router_kind": "d3_cell",
        "encoder_ckpt": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D3_PRETRAIN_DIR / "d3_cell_reuse" / "seed42" / "latest_full.pt",
        "combo_eval_dir": D3_EVAL_DIR / "d3_cell_reuse" / "combination" / "seed42",
    },
    "d6_proj": {
        "label": "D6-Proj",
        "kind": "d6",
        "has_encoder": True,
        "has_router": True,
        "has_pz_router": False,
        "router_kind": "d6_cell",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_proj" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D6_PRETRAIN_DIR / "d6_proj" / "seed42" / "latest_full.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_proj" / "combination" / "seed42",
    },
    "d6_norm": {
        "label": "D6-Norm",
        "kind": "d6",
        "has_encoder": True,
        "has_router": True,
        "has_pz_router": False,
        "router_kind": "d6_cell",
        "encoder_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D6_PRETRAIN_DIR / "d6_norm" / "seed42" / "latest_full.pt",
        "combo_eval_dir": D6_EVAL_DIR / "d6_norm" / "combination" / "seed42",
    },
    "d41_full": {
        "label": "D4.1-Full",
        "kind": "d41",
        "has_encoder": True,
        "has_router": True,
        "has_pz_router": True,
        "router_kind": "d41_chunk",
        "encoder_ckpt": D41_PRETRAIN_DIR / "d41_full" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D41_PRETRAIN_DIR / "d41_full" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": D41_EVAL_DIR / "d41_full" / "combination" / "seed42",
    },
    "d43_unified": {
        "label": "D4.3-Unified",
        "kind": "d43",
        "has_encoder": True,
        "has_router": True,
        "has_pz_router": True,
        "router_kind": "d43_chunk",
        "encoder_ckpt": D43_PRETRAIN_DIR / "d43_unified" / "seed42" / "encoder_ema.pt",
        "full_ckpt": D43_PRETRAIN_DIR / "d43_unified" / "seed42" / "encoder_ema.pt",
        "combo_eval_dir": D43_EVAL_DIR / "d43_unified" / "combination" / "seed42",
    },
}


def parse_combination_task(task: str, ep: Dict[str, Any]) -> Dict[str, Any]:
    """Parse LIBERO Combination task name + physical metadata into exact source/goal/role fields.

    Every Combination task picks up one black bowl (`akita_black_bowl_1` or `akita_black_bowl_2`)
    from one of 11 physical source locations `src_loc` and places it into/onto one of 21 exact
    goals `goal_exact` (10 Non-BiB tabletop/container goals + 11 BiB `bib@<loc>` goals).
    Variant suffixes `_2` / `_3` denote the same `(src_loc, goal_exact)` with a different
    distractor-bowl placement.
    """
    m_suf = re.search(r"_(\d+)$", task)
    variant_id = int(m_suf.group(1)) if m_suf else 1
    base_task = re.sub(r"_(\d+)$", "", task)
    m = re.match(r"^pick_up_the_black_bowl_(.+)_and_place_it_(.+)$", base_task)
    if m is None:
        raise ValueError(f"Unrecognized Combination task format: {task}")
    src_raw, goal_raw = m.group(1), m.group(2)

    src_loc = "table_center" if src_raw == "from_table_center" else src_raw
    is_bib = goal_raw.startswith("in_the_black_bowl_")
    if is_bib:
        goal_loc = goal_raw[len("in_the_black_bowl_") :]
        if goal_loc == "on_the_table_center":
            goal_loc = "table_center"
        goal_container = "black_bowl"
        goal_precision_group = "high_precision_bib"
    else:
        goal_loc = "table_center" if goal_raw == "on_the_table_center" else goal_raw
        goal_container = str(ep.get("goal_name", goal_loc))
        # Fine container vs broad surface precision grouping
        if goal_container in ("glazed_rim_porcelain_ramekin_1", "cookies_1"):
            goal_precision_group = "med_precision_small_obj"
        elif goal_container in ("plate_1", "flat_stove_1_cook_region", "wooden_cabinet_1_top_side"):
            goal_precision_group = "med_precision_fixture"
        else:
            goal_precision_group = "low_precision_table_region"

    goal_exact = f"bib@{goal_loc}" if is_bib else goal_loc
    return {
        "task": task,
        "base_task": base_task,
        "variant_id": variant_id,
        "src_obj_class": "akita_black_bowl",
        "src_obj_instance": str(ep.get("src_name", "")),
        "src_loc": src_loc,
        "goal_exact": goal_exact,
        "goal_loc": goal_loc,
        "goal_container": goal_container,
        "goal_entity_instance": str(ep.get("goal_name", "")),
        "is_bib": bool(is_bib),
        "goal_precision_group": goal_precision_group,
    }


def ensure_dirs() -> None:
    for d in (
        D63_OUTPUT_DIR,
        D63_CACHE_DIR,
        D63_PART1_DIR,
        D63_PART2_DIR,
        D63_PART3_DIR,
        D63_PART4_DIR,
        D63_FIG_DIR,
        D63_LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
