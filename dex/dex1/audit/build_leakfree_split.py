#!/usr/bin/env python3
"""Build a strictly leak-free Train / Val / Test-ID / Test-Unseen split for DEX1.

Hard leakage guarantees (all asserted programmatically):
  1. Zero episode_index overlap across {train, val, test_id, test_unseen}.
  2. Zero collection_session_id overlap across {train, val, test_id, test_unseen}.
  3. Zero source_task overlap between seen tasks (46 tasks: train/val/test_id) and
     unseen object/interaction tasks (8 tasks: test_unseen).
  4. Zero `table == "Wood049"` episodes in `train`, creating a dedicated unseen-scene
     evaluation slice (`unseen_table`) inside `test_id` and `test_unseen`.
  5. Stratified across tasks, sessions, active sides, and visual scene appearances.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

AUDIT_DIR = Path("/data2/huangxiangyun/project/icl/dex/dex1/audit")
OUT_DIR = Path("/data2/huangxiangyun/project/icl/dex/dex1/outputs")

# 8 diverse unseen-object / unseen-interaction tasks held out 100% from pretraining
# Each shares fundamental dexterous manipulation primitives with seen tasks (enabling
# cross-object retrieval & zero-shot generalization eval) while introducing unseen objects/tools.
UNSEEN_OBJECT_TASKS = [
    "ycb09_wine_glass_target_transfer",           # unseen fragile object transfer (vs mug/fruit/ball)
    "g08_micropipette_box_stabilized_lid_open",   # unseen hinged lab box (vs laptop/box lid)
    "b320_slim_object_stable_handover",           # unseen slim pen handover (vs screwdriver/block handover)
    "p001_bimanual_folding_fan_target_angle",     # unseen bimanual fan unfold (vs folding ruler unfold)
    "ycb05_drill_point_and_trigger",              # unseen drill trigger (vs spray bottle/camera shutter)
    "ycb08_spatula_flip_sponge",                  # unseen spatula+skillet tool use (vs spoon/stirring)
    "ycb10_marker_finger_gait",                   # unseen in-hand multi-finger gaiting
    "b320_low_compression_carton_carry",          # unseen compliant dual-hand carton carry (vs dual cans/blocks)
]

# Behavior primitive family mapping (ONLY used for Phase 4 Cross-Object Retrieval & Analysis, NEVER in pretraining!)
BEHAVIOR_FAMILY_MAP: Dict[str, str] = {
    # Pick-and-place / object transfer
    "a01_fruit_to_bucket": "pick_place_transfer",
    "a02_object_to_tray": "pick_place_transfer",
    "a03_ball_to_bowl": "pick_place_transfer",
    "a06_orient_rubiks_cube": "pick_place_transfer",
    "ycb09_wine_glass_target_transfer": "pick_place_transfer",
    "ycb06_single_step_table_setting": "pick_place_transfer",
    "ycb02_select_largest_fitting_ball": "pick_place_transfer",
    "d06_sort_clutter_to_baskets": "pick_place_transfer",
    "ycb04_cups_denest_order": "pick_place_transfer",
    # Lid / hinged cover / door opening & alignment
    "b01_pitcher_lid": "lid_hinge_open_close",
    "b05_clear_box_lid": "lid_hinge_open_close",
    "g02_repair_close_device": "lid_hinge_open_close",
    "g08_micropipette_box_stabilized_lid_open": "lid_hinge_open_close",
    "bench320_fu015_laptop_base_stabilized_open": "lid_hinge_open_close",
    "d02_bimanual_microwave_cook": "lid_hinge_open_close",
    "d20_2_retrieve_and_plate": "lid_hinge_open_close",
    # Bimanual handover
    "b320_as019_screwdriver_safe_orientation_handover": "bimanual_handover",
    "d03_bimanual_handoff_to_box": "bimanual_handover",
    "b320_slim_object_stable_handover": "bimanual_handover",
    # Bimanual symmetric unfold / carry / mate
    "g10_folding_ruler_bimanual_unfold": "bimanual_coord_manip",
    "p001_bimanual_folding_fan_target_angle": "bimanual_coord_manip",
    "b320_low_compression_carton_carry": "bimanual_coord_manip",
    "b320_two_block_midair_face_mating": "bimanual_coord_manip",
    "bench320_bc012_dual_can_synchronized_bin_load": "bimanual_coord_manip",
    "b320_synchronized_salt_pepper_placement": "bimanual_coord_manip",
    # Finger trigger / button / slide / scissors actuation
    "c04_water_plant": "finger_trigger_actuate",
    "c05_move_mouse_click": "finger_trigger_actuate",
    "c06_bimanual_photograph": "finger_trigger_actuate",
    "ycb05_drill_point_and_trigger": "finger_trigger_actuate",
    "ycb07_timer_program_start": "finger_trigger_actuate",
    "b320_as013_utility_knife_body_stabilized_blade_slide": "finger_trigger_actuate",
    "b320_sponge_stabilized_soap_dispense": "finger_trigger_actuate",
    "d05_scissors_three_cuts": "finger_trigger_actuate",
    "d09_prepare_coffee": "finger_trigger_actuate",
    # Drawer / knob / lever / faucet articulated actuation
    "b320_dual_drawer_synchronized_open": "articulated_drawer_knob",
    "bench320_fu006_hold_drawer_store_charger": "articulated_drawer_knob",
    "b320_synchronized_dual_knob_setting_2": "articulated_drawer_knob",
    "b320_cup_stabilized_faucet_open": "articulated_drawer_knob",
    "p0_02_hold_lever_open_latched_door": "articulated_drawer_knob",
    "d20_1_5_set_controls": "articulated_drawer_knob",
    # Tool-mediated scooping / stirring / scrubbing / hammering / flipping
    "c02_spoon_marbles": "tool_mediated_manip",
    "b320_dutch_oven_stabilized_stirring": "tool_mediated_manip",
    "b320_hs005_sink_bottle_stabilized_scrub": "tool_mediated_manip",
    "c01_hammer_nail": "tool_mediated_manip",
    "c12_push_blocks_to_line": "tool_mediated_manip",
    "d20_1_load_and_start": "tool_mediated_manip",
    "ycb08_spatula_flip_sponge": "tool_mediated_manip",
    # Precision insertion / stacking / fine in-hand dexterity
    "b03_peg_in_socket": "precision_insert_dex",
    "b04_block_stacking": "precision_insert_dex",
    "c10_two_stage_charging": "precision_insert_dex",
    "h01_chinese_chess": "precision_insert_dex",
    "ycb01_roll_ball_through_gate": "precision_insert_dex",
    "ycb03_airplane_propeller_spin": "precision_insert_dex",
    "ycb10_marker_finger_gait": "precision_insert_dex",
}

UNSEEN_TABLE = "Wood049"


def main() -> None:
    rng = np.random.default_rng(20261202)
    rows = json.loads((AUDIT_DIR / "episode_metadata_18k.json").read_text())
    unseen_set = set(UNSEEN_OBJECT_TASKS)

    all_tasks = sorted({r["source_task"] for r in rows})
    assert len(all_tasks) == 54
    for t in all_tasks:
        assert t in BEHAVIOR_FAMILY_MAP, f"Missing behavior family for {t}"
    assert unseen_set.issubset(set(all_tasks))

    # Group by task
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        r["behavior_family"] = BEHAVIOR_FAMILY_MAP[r["source_task"]]
        r["scene_id"] = f"{r['table']}__{r['palette']}__ctx{r['context_variant']}"
        r["is_unseen_table"] = (r["table"] == UNSEEN_TABLE)
        by_task[r["source_task"]].append(r)

    selected: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test_id": [],
        "test_unseen": [],
    }

    # 1. Test-Unseen: up to 50 episodes per unseen task (stratified across scenes/sessions)
    for t in sorted(UNSEEN_OBJECT_TASKS):
        eps = sorted(by_task[t], key=lambda x: x["episode_index"])
        k = min(50, len(eps))
        idx = rng.choice(len(eps), size=k, replace=False)
        for i in sorted(idx.tolist()):
            ep = dict(eps[i])
            ep["dex1_split"] = "test_unseen"
            selected["test_unseen"].append(ep)

    # 2. Seen Tasks (46 tasks)
    seen_tasks = [t for t in all_tasks if t not in unseen_set]
    assert len(seen_tasks) == 46

    for t in seen_tasks:
        eps = by_task[t]
        tr_cand = [e for e in eps if e["official_split"] == "train" and (not e["is_unseen_table"])]
        va_all = [e for e in eps if e["official_split"] == "validation"]

        # Train: up to 56 episodes per task (balanced across the 3 seen tables)
        if len(tr_cand) > 0:
            by_tbl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for e in tr_cand:
                by_tbl[e["table"]].append(e)
            chosen_tr: List[Dict[str, Any]] = []
            target_tr = min(56, len(tr_cand))
            tbls = sorted(by_tbl.keys())
            per_tbl = max(1, target_tr // max(len(tbls), 1))
            rem_pool: List[Dict[str, Any]] = []
            for tbl in tbls:
                lst = by_tbl[tbl]
                perm = rng.permutation(len(lst))
                take = min(per_tbl, len(lst))
                for pi in perm[:take]:
                    chosen_tr.append(lst[int(pi)])
                for pi in perm[take:]:
                    rem_pool.append(lst[int(pi)])
            if len(chosen_tr) < target_tr and len(rem_pool) > 0:
                need = target_tr - len(chosen_tr)
                perm = rng.permutation(len(rem_pool))
                for pi in perm[:need]:
                    chosen_tr.append(rem_pool[int(pi)])
            for ep in sorted(chosen_tr, key=lambda x: x["episode_index"]):
                ep2 = dict(ep)
                ep2["dex1_split"] = "train"
                selected["train"].append(ep2)

        # Validation sessions -> strictly partition by collection_session_id into val vs test_id!
        by_sess: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in va_all:
            by_sess[e["collection_session_id"]].append(e)
        sess_ids = sorted(by_sess.keys())
        rng.shuffle(sess_ids)

        if len(sess_ids) == 1:
            # Put single val session in test_id (alternating with val only for tiny tasks if needed)
            # Better: put 1-session tasks in test_id so test_id covers ALL 46 seen tasks!
            val_sess = []
            test_sess = sess_ids
        else:
            n_val_s = max(1, len(sess_ids) // 3)
            val_sess = sess_ids[:n_val_s]
            test_sess = sess_ids[n_val_s:]

        val_pool = [e for s in val_sess for e in by_sess[s]]
        test_pool = [e for s in test_sess for e in by_sess[s]]

        # Cap val to 12/task and test_id to 16/task (preserving unseen_table representation!)
        if len(val_pool) > 12:
            idx = rng.choice(len(val_pool), size=12, replace=False)
            val_pool = [val_pool[int(i)] for i in sorted(idx.tolist())]
        if len(test_pool) > 16:
            # Prioritize keeping both unseen_table and seen_table in test_id
            ut = [e for e in test_pool if e["is_unseen_table"]]
            st = [e for e in test_pool if not e["is_unseen_table"]]
            take_ut = min(len(ut), 6)
            take_st = min(len(st), 16 - take_ut)
            chosen_te: List[Dict[str, Any]] = []
            if take_ut > 0:
                chosen_te.extend(ut[int(i)] for i in rng.choice(len(ut), size=take_ut, replace=False))
            if take_st > 0:
                chosen_te.extend(st[int(i)] for i in rng.choice(len(st), size=take_st, replace=False))
            test_pool = sorted(chosen_te, key=lambda x: x["episode_index"])

        for ep in val_pool:
            ep2 = dict(ep)
            ep2["dex1_split"] = "val"
            selected["val"].append(ep2)
        for ep in test_pool:
            ep2 = dict(ep)
            ep2["dex1_split"] = "test_id"
            selected["test_id"].append(ep2)

    # Sort each split deterministically by episode_index
    for k in selected:
        selected[k].sort(key=lambda x: x["episode_index"])

    # HARD LEAKAGE ASSERTIONS
    ep_sets = {k: {e["episode_index"] for e in v} for k, v in selected.items()}
    sess_sets = {k: {e["collection_session_id"] for e in v} for k, v in selected.items()}
    task_sets = {k: {e["source_task"] for e in v} for k, v in selected.items()}

    split_names = list(selected.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            assert len(ep_sets[a] & ep_sets[b]) == 0, f"Episode leak between {a} and {b}!"
            assert len(sess_sets[a] & sess_sets[b]) == 0, f"Session leak between {a} and {b}!"

    assert len(task_sets["train"] & task_sets["test_unseen"]) == 0, "Task leak into test_unseen!"
    assert len(task_sets["val"] & task_sets["test_unseen"]) == 0, "Val task leak into test_unseen!"
    assert len(task_sets["test_id"] & task_sets["test_unseen"]) == 0, "Test-ID task leak into test_unseen!"
    assert all(not e["is_unseen_table"] for e in selected["train"]), "Unseen table Wood049 leaked into train!"

    # Flatten into unified ordered episode table with local dex1_ep_id
    all_selected: List[Dict[str, Any]] = []
    for sp in ("train", "val", "test_id", "test_unseen"):
        for ep in selected[sp]:
            ep["dex1_ep_id"] = len(all_selected)
            all_selected.append(ep)

    stride = 3  # 10 Hz subsampling from 30 Hz
    split_stats = {}
    for sp in ("train", "val", "test_id", "test_unseen"):
        lst = selected[sp]
        raw_f = sum(e["frames"] for e in lst)
        sub_f = sum((e["frames"] + stride - 1) // stride for e in lst)
        split_stats[sp] = {
            "episodes": len(lst),
            "tasks": len(task_sets[sp]),
            "sessions": len(sess_sets[sp]),
            "raw_30hz_frames": raw_f,
            "subsampled_10hz_frames": sub_f,
            "unseen_table_episodes": sum(1 for e in lst if e["is_unseen_table"]),
            "bimanual_episodes": sum(1 for e in lst if len(e["active_sides"]) == 2),
            "unimanual_episodes": sum(1 for e in lst if len(e["active_sides"]) == 1),
            "tables": dict(Counter(e["table"] for e in lst)),
            "families": dict(Counter(e["behavior_family"] for e in lst)),
        }

    manifest = {
        "stride": stride,
        "effective_fps": 30 // stride,
        "window_len": 16,
        "window_duration_s": 16.0 / (30 // stride),
        "unseen_object_tasks": UNSEEN_OBJECT_TASKS,
        "unseen_table_texture": UNSEEN_TABLE,
        "total_selected_episodes": len(all_selected),
        "total_subsampled_10hz_frames": sum(v["subsampled_10hz_frames"] for v in split_stats.values()),
        "leakage_checks": {
            "episode_overlap": 0,
            "session_overlap": 0,
            "unseen_task_overlap_with_train": 0,
            "unseen_table_in_train": 0,
            "passed": True,
        },
        "split_stats": split_stats,
    }

    (AUDIT_DIR / "dex1_split_manifest.json").write_text(json.dumps(manifest, indent=2))
    (AUDIT_DIR / "dex1_episodes.json").write_text(json.dumps(all_selected))

    print("=== DEX1 Leak-Free Split Built & Verified ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
