"""Step 1: Extract Offline Physical 3D Object + EE + Contact Kinematics & Build Fixed Pair Benchmarks.

Strictly OFFLINE evaluation labels only — NEVER touches any encoder weights or training.
Extracts exact 3D object-centric motion & robot kinematics directly from raw LIBERO HDF5
(`states`, `model_file` XML, `obs/ee_pos`, `obs/ee_ori`, `obs/gripper_states`) for:
  1. `val_v100` (all 1,555 held-out Val episodes = 23,390 stride-16 segments; 311 tasks, 50 layouts)
  2. `libero_unseen` (all 800 unseen multi-suite episodes across libero_10 / libero_object /
     libero_spatial / libero_goal_chain_selected_view; different rooms & 10+ unseen objects)

Builds deterministic, fixed pair sets shared identically across A_base, B_reuse, and all 3 seeds:
  - 5 core behavioral pair categories (Cross-Scene Same-Beh, Cross-Object Same-Beh,
    Same-Scene Diff-Beh, Same-Task Diff-Phase, Cross-Task Related-Beh)
  - 2x2 Visual-vs-Behavior disentanglement control pairs
  - Fine-grained Grasp / Lift / Place / Release stage-contrast pairs
  - Random cross-episode reference pairs (for Uniformity & partial correlation controls)
  - Stratified retrieval query indices (zero temporal/trajectory leakage)
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from e5 import RAW_LIBERO
from e5.actions import action_10d_to_7d
from e5.train import atomic_torch_save, atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e23 import E23_CACHE_DIR
from e23.action_reusability import extract_weighted_action_phi
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25.phase_a_retrieval import load_action_stats_and_all_actions, load_shared_segment_context
from e26.data import classify_physical_contact_state

from . import (
    CONTROL_2X2_CATEGORIES,
    E32_CACHE_DIR,
    E32_PAIRS_DIR,
    LOCAL_WINDOW_LEN,
    MANIP_STAGES,
    PAIR_CATEGORIES,
    STAGE_CONTRAST_CATEGORIES,
    ensure_dirs,
)


def normalize_object_category(joint_name: str) -> str:
    """Map raw MuJoCo joint name to canonical physical object/fixture category."""
    s = joint_name.lower()
    if "cabinet" in s or "drawer" in s or "level" in s:
        return "cabinet_drawer"
    if "stove" in s or "button" in s:
        return "stove_knob"
    if "microwave" in s:
        return "microwave"
    if "bowl" in s:
        return "black_bowl"
    if "cream_cheese" in s:
        return "cream_cheese"
    if "wine_bottle" in s:
        return "wine_bottle"
    if "plate" in s:
        return "plate"
    if "moka_pot" in s:
        return "moka_pot"
    if "mug" in s:
        return "mug"
    if "frypan" in s:
        return "frypan"
    if "alphabet_soup" in s:
        return "alphabet_soup"
    if "bbq_sauce" in s:
        return "bbq_sauce"
    if "butter" in s:
        return "butter"
    if "chocolate_pudding" in s:
        return "chocolate_pudding"
    if "ketchup" in s:
        return "ketchup"
    if "milk" in s:
        return "milk"
    if "orange_juice" in s:
        return "orange_juice"
    if "salad_dressing" in s:
        return "salad_dressing"
    if "tomato_sauce" in s:
        return "tomato_sauce"
    if "cookies" in s:
        return "cookies"
    if "ramekin" in s:
        return "ramekin"
    if "basket" in s:
        return "basket"
    if "book" in s:
        return "book"
    if "caddy" in s:
        return "caddy"
    # Fallback: strip trailing _\d+_joint\d+
    s = re.sub(r"_\d+_joint\d+$", "", s)
    s = re.sub(r"_joint\d+$", "", s)
    return s


def parse_xml_joints(xml_str: str) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    """Parse MuJoCo XML to return (free_joints, articulated_joints) with 1-based state qpos offsets.

    In LIBERO HDF5 `states`, col 0 is sim time and cols `1 : 1 + nq` are MuJoCo `qpos`.
    """
    root = ET.fromstring(xml_str)
    free_js: List[Tuple[str, str, int]] = []
    art_js: List[Tuple[str, str, int]] = []
    qidx = 0
    for j in root.iter("joint"):
        name = j.attrib.get("name", "")
        jtype = j.attrib.get("type", "hinge")
        nq = 7 if jtype == "free" else (4 if jtype == "ball" else 1)
        if not name.startswith("robot0_") and not name.startswith("gripper0_"):
            cat = normalize_object_category(name)
            if jtype == "free":
                free_js.append((name, cat, 1 + qidx))
            else:
                art_js.append((name, cat, 1 + qidx))
        qidx += nq
    return free_js, art_js


def extract_segment_kinematics_from_hdf5(
    ep_ids_str: List[str],
    seg_ep_local: np.ndarray,
    seg_starts: np.ndarray,
    a7_seg: np.ndarray,
    ep_lengths: np.ndarray,
) -> Dict[str, Any]:
    """Extract exact 3D EE + Object + Articulated-Joint kinematics for all segments from raw HDF5."""
    t0 = time.monotonic()
    n_seg = len(seg_ep_local)

    # Group segments by (h5_path, demo_key) so each HDF5 file is opened only ONCE
    by_h5: Dict[Path, List[Tuple[str, int, np.ndarray]]] = defaultdict(list)
    ep_to_segs: Dict[int, List[int]] = defaultdict(list)
    for si in range(n_seg):
        ep_to_segs[int(seg_ep_local[si])].append(si)

    for ei, eid in enumerate(ep_ids_str):
        segs = ep_to_segs.get(ei)
        if not segs:
            continue
        parts = eid.split("/")
        h5_path = RAW_LIBERO / parts[0] / f"{parts[1]}_demo.hdf5"
        demo_key = parts[2]
        by_h5[h5_path].append((demo_key, ei, np.array(segs, dtype=np.int64)))

    # Output arrays
    ee_pos_start = np.zeros((n_seg, 3), dtype=np.float32)
    ee_pos_mid = np.zeros((n_seg, 3), dtype=np.float32)
    ee_pos_end = np.zeros((n_seg, 3), dtype=np.float32)
    ee_delta_pos = np.zeros((n_seg, 3), dtype=np.float32)
    ee_path_len = np.zeros(n_seg, dtype=np.float32)
    ee_ori_mid = np.zeros((n_seg, 3), dtype=np.float32)
    gw_start = np.zeros(n_seg, dtype=np.float32)
    gw_mid = np.zeros(n_seg, dtype=np.float32)
    gw_end = np.zeros(n_seg, dtype=np.float32)

    obj_delta_pos = np.zeros((n_seg, 3), dtype=np.float32)
    obj_disp = np.zeros(n_seg, dtype=np.float32)
    obj_max_disp = np.zeros(n_seg, dtype=np.float32)
    obj_dz = np.zeros(n_seg, dtype=np.float32)
    obj_z_above_init = np.zeros(n_seg, dtype=np.float32)
    ee_rel_obj_start = np.zeros((n_seg, 3), dtype=np.float32)
    ee_rel_obj_end = np.zeros((n_seg, 3), dtype=np.float32)
    ee_to_obj_dist_start = np.zeros(n_seg, dtype=np.float32)
    ee_to_obj_dist_mid = np.zeros(n_seg, dtype=np.float32)
    ee_to_obj_dist_end = np.zeros(n_seg, dtype=np.float32)
    ee_approach_delta = np.zeros(n_seg, dtype=np.float32)
    art_delta_max = np.zeros(n_seg, dtype=np.float32)
    art_signed_delta = np.zeros(n_seg, dtype=np.float32)
    active_obj_cat: List[str] = ["none"] * n_seg
    active_obj_name: List[str] = ["none"] * n_seg

    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)

    for h5_path, demo_list in by_h5.items():
        with h5py.File(h5_path, "r") as f:
            # Parse XML once per file from first demo (same scene/objects across demos in one task file)
            first_dk = demo_list[0][0]
            xml_raw = f["data"][first_dk].attrs["model_file"]
            if isinstance(xml_raw, bytes):
                xml_raw = xml_raw.decode("utf-8")
            free_js, art_js = parse_xml_joints(xml_raw)
            free_qpos_idx = [q for _, _, q in free_js]
            art_qpos_idx = [q for _, _, q in art_js]

            for demo_key, ei, seg_idx_arr in demo_list:
                grp = f["data"][demo_key]
                states = grp["states"][:]  # (T, D)
                ee_pos = grp["obs"]["ee_pos"][:].astype(np.float32)  # (T, 3)
                ee_ori = grp["obs"]["ee_ori"][:].astype(np.float32)  # (T, 3)
                grip_st = grp["obs"]["gripper_states"][:].astype(np.float32)  # (T, 2)
                T = len(ee_pos)
                gw = grip_st[:, 0] - grip_st[:, 1]  # positive opening width in meters

                # Pre-extract free object 3D trajectories: (M_free, T, 3)
                if free_js:
                    obj_trajs = np.stack(
                        [states[:, q : q + 3].astype(np.float32) for q in free_qpos_idx], axis=0
                    )
                    obj_init_z = obj_trajs[:, 0, 2]  # resting height at t=0
                else:
                    obj_trajs = np.zeros((0, T, 3), dtype=np.float32)
                    obj_init_z = np.zeros((0,), dtype=np.float32)

                if art_js:
                    art_trajs = np.stack(
                        [states[:, q].astype(np.float32) for q in art_qpos_idx], axis=0
                    )  # (M_art, T)
                else:
                    art_trajs = np.zeros((0, T), dtype=np.float32)

                for si in seg_idx_arr.tolist():
                    st = int(seg_starts[si])
                    idx = np.minimum(st + offs16, T - 1)
                    ep_w = ee_pos[idx]  # (16, 3)
                    ee_pos_start[si] = ep_w[0]
                    ee_pos_mid[si] = ep_w[8]
                    ee_pos_end[si] = ep_w[-1]
                    ee_delta_pos[si] = ep_w[-1] - ep_w[0]
                    ee_path_len[si] = float(np.linalg.norm(np.diff(ep_w, axis=0), axis=-1).sum())
                    ee_ori_mid[si] = ee_ori[idx[8]]
                    gw_start[si] = gw[idx[0]]
                    gw_mid[si] = gw[idx[8]]
                    gw_end[si] = gw[idx[-1]]

                    # Articulated joint motion in this 16-frame window
                    best_art_idx = -1
                    best_art_abs = 0.0
                    best_art_sgn = 0.0
                    if len(art_js) > 0:
                        aw = art_trajs[:, idx]  # (M_art, 16)
                        ad = aw[:, -1] - aw[:, 0]
                        amax = np.max(np.abs(aw - aw[:, :1]), axis=1)
                        bi = int(np.argmax(amax))
                        best_art_idx = bi
                        best_art_abs = float(amax[bi])
                        best_art_sgn = float(ad[bi])
                        art_delta_max[si] = best_art_abs
                        art_signed_delta[si] = best_art_sgn

                    # Free-object 3D motion & EE-object geometry
                    best_free_idx = -1
                    best_free_moving = False
                    if len(free_js) > 0:
                        ow = obj_trajs[:, idx, :]  # (M_free, 16, 3)
                        od = ow[:, -1, :] - ow[:, 0, :]  # (M_free, 3)
                        odisp = np.linalg.norm(od, axis=-1)  # (M_free,)
                        omax = np.max(np.linalg.norm(ow - ow[:, :1, :], axis=-1), axis=1)
                        d_s = np.linalg.norm(ow[:, 0, :] - ep_w[0:1, :], axis=-1)
                        d_m = np.linalg.norm(ow[:, 8, :] - ep_w[8:9, :], axis=-1)
                        d_e = np.linalg.norm(ow[:, -1, :] - ep_w[-1:, :], axis=-1)
                        d_min = np.minimum(np.minimum(d_s, d_m), d_e)

                        # Moving object near EE?
                        moving_mask = (omax >= 0.010) & (d_min <= 0.25)
                        if moving_mask.any():
                            scores = np.where(moving_mask, omax / (d_min + 0.04), -1.0)
                            best_free_idx = int(np.argmax(scores))
                            best_free_moving = True
                        else:
                            # Nearest object to EE at end/mid (ignore basket if another object is close unless basket is nearest)
                            best_free_idx = int(np.argmin(np.minimum(d_e, d_m)))

                    # Active object attribution: moving free object > moving articulated fixture > nearest free object
                    if best_free_moving:
                        oi = best_free_idx
                        ow_o = obj_trajs[oi, idx, :]
                        obj_delta_pos[si] = ow_o[-1] - ow_o[0]
                        obj_disp[si] = float(np.linalg.norm(obj_delta_pos[si]))
                        obj_max_disp[si] = float(np.max(np.linalg.norm(ow_o - ow_o[:1], axis=-1)))
                        obj_dz[si] = float(ow_o[-1, 2] - ow_o[0, 2])
                        obj_z_above_init[si] = float(ow_o[8, 2] - obj_init_z[oi])
                        ee_rel_obj_start[si] = ep_w[0] - ow_o[0]
                        ee_rel_obj_end[si] = ep_w[-1] - ow_o[-1]
                        ee_to_obj_dist_start[si] = float(np.linalg.norm(ee_rel_obj_start[si]))
                        ee_to_obj_dist_mid[si] = float(np.linalg.norm(ep_w[8] - ow_o[8]))
                        ee_to_obj_dist_end[si] = float(np.linalg.norm(ee_rel_obj_end[si]))
                        ee_approach_delta[si] = ee_to_obj_dist_end[si] - ee_to_obj_dist_start[si]
                        active_obj_name[si] = free_js[oi][0]
                        active_obj_cat[si] = free_js[oi][1]
                    elif best_art_abs >= 0.015 and best_art_idx >= 0:
                        active_obj_name[si] = art_js[best_art_idx][0]
                        active_obj_cat[si] = art_js[best_art_idx][1]
                        obj_delta_pos[si] = np.array([best_art_sgn, 0.0, 0.0], dtype=np.float32)
                        obj_disp[si] = best_art_abs
                        obj_max_disp[si] = best_art_abs
                        if best_free_idx >= 0:
                            ow_o = obj_trajs[best_free_idx, idx, :]
                            ee_rel_obj_start[si] = ep_w[0] - ow_o[0]
                            ee_rel_obj_end[si] = ep_w[-1] - ow_o[-1]
                            ee_to_obj_dist_start[si] = float(np.linalg.norm(ee_rel_obj_start[si]))
                            ee_to_obj_dist_mid[si] = float(np.linalg.norm(ep_w[8] - ow_o[8]))
                            ee_to_obj_dist_end[si] = float(np.linalg.norm(ee_rel_obj_end[si]))
                            ee_approach_delta[si] = ee_to_obj_dist_end[si] - ee_to_obj_dist_start[si]
                    elif best_free_idx >= 0:
                        oi = best_free_idx
                        ow_o = obj_trajs[oi, idx, :]
                        obj_delta_pos[si] = ow_o[-1] - ow_o[0]
                        obj_disp[si] = float(np.linalg.norm(obj_delta_pos[si]))
                        obj_max_disp[si] = float(np.max(np.linalg.norm(ow_o - ow_o[:1], axis=-1)))
                        obj_dz[si] = float(ow_o[-1, 2] - ow_o[0, 2])
                        obj_z_above_init[si] = float(ow_o[8, 2] - obj_init_z[oi])
                        ee_rel_obj_start[si] = ep_w[0] - ow_o[0]
                        ee_rel_obj_end[si] = ep_w[-1] - ow_o[-1]
                        ee_to_obj_dist_start[si] = float(np.linalg.norm(ee_rel_obj_start[si]))
                        ee_to_obj_dist_mid[si] = float(np.linalg.norm(ep_w[8] - ow_o[8]))
                        ee_to_obj_dist_end[si] = float(np.linalg.norm(ee_rel_obj_end[si]))
                        ee_approach_delta[si] = ee_to_obj_dist_end[si] - ee_to_obj_dist_start[si]
                        active_obj_name[si] = free_js[oi][0]
                        active_obj_cat[si] = free_js[oi][1]

    # Gripper phase & 7-class physical contact state
    grip_phase = classify_gripper_phase(a7_seg[:, :, 6])
    contact_state = classify_physical_contact_state(grip_phase, gw_start, gw_mid, gw_end)

    # 8-class physical manipulation stage grounded in 3D object + EE + contact kinematics
    ee_disp = np.linalg.norm(ee_delta_pos, axis=-1)
    ee_dz = ee_delta_pos[:, 2]
    ee_xy_disp = np.linalg.norm(ee_delta_pos[:, :2], axis=-1)

    manip_stage = np.full(n_seg, 7, dtype=np.int64)  # default 7: Retract_Free
    for i in range(n_seg):
        gp = int(grip_phase[i])
        ct = int(contact_state[i])
        if art_delta_max[i] >= 0.015 and obj_z_above_init[i] < 0.03:
            manip_stage[i] = 6  # Articulate_Push (drawer / stove knob / microwave)
        elif gp == 1 or gp == 4:
            # Closing transition: separate pure Grasp vs rapid Grasp+Lift where object already rose >= 3cm
            if obj_dz[i] >= 0.030 and ee_dz[i] >= 0.030 and gw_end[i] > 0.012:
                manip_stage[i] = 2  # Lift
            else:
                manip_stage[i] = 1  # Grasp
        elif gp == 3:
            manip_stage[i] = 5  # Release
        elif gp == 2:
            # Closed gripper holding or pushing
            holding = (gw_mid[i] > 0.012) or (obj_z_above_init[i] >= 0.020) or (obj_dz[i] >= 0.015)
            if ct == 4 and (not holding):
                manip_stage[i] = 6  # Articulate_Push (empty-finger push/press)
            elif (
                holding
                and ee_dz[i] >= 0.020
                and (obj_dz[i] >= 0.015 or (obj_z_above_init[i] >= 0.015 and ee_dz[i] >= 0.030))
                and ee_dz[i] >= 0.35 * max(ee_disp[i], 1e-4)
            ):
                manip_stage[i] = 2  # Lift
            elif (
                holding
                and ee_dz[i] <= -0.020
                and (obj_dz[i] <= -0.012 or (obj_z_above_init[i] >= 0.015 and ee_dz[i] <= -0.030))
                and (-ee_dz[i]) >= 0.35 * max(ee_disp[i], 1e-4)
            ):
                manip_stage[i] = 4  # Lower_Place
            elif holding and (obj_z_above_init[i] < 0.015) and (obj_disp[i] >= 0.015) and (abs(obj_dz[i]) < 0.012):
                manip_stage[i] = 6  # Articulate_Push (surface push)
            elif holding:
                manip_stage[i] = 3  # Transport
            else:
                manip_stage[i] = 6  # Articulate_Push
        else:
            # Open gripper (gp == 0): Approach vs Retract/Free
            if (ee_approach_delta[i] <= -0.012) or (ee_to_obj_dist_end[i] < 0.22 and ee_dz[i] < 0.020):
                manip_stage[i] = 0  # Approach
            else:
                manip_stage[i] = 7  # Retract_Free

    # Construct compact 12D object-centric 3D motion descriptor per clip (for D_obj & linear probe!)
    # [obj_delta_pos (3), ee_rel_obj_delta (3), ee_delta_pos (3), obj_z_above_init (1), ee_approach_delta (1), gw_delta (1)]
    obj_motion_12d = np.concatenate(
        [
            obj_delta_pos,
            ee_rel_obj_end - ee_rel_obj_start,
            ee_delta_pos,
            obj_z_above_init[:, None],
            ee_approach_delta[:, None],
            (gw_end - gw_start)[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    print(
        f"  [Kinematics] Extracted {n_seg} segments from {len(by_h5)} HDF5 files in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "ee_pos_start": ee_pos_start,
        "ee_pos_mid": ee_pos_mid,
        "ee_pos_end": ee_pos_end,
        "ee_delta_pos": ee_delta_pos,
        "ee_disp": ee_disp.astype(np.float32),
        "ee_dz": ee_dz.astype(np.float32),
        "ee_xy_disp": ee_xy_disp.astype(np.float32),
        "ee_path_len": ee_path_len,
        "ee_ori_mid": ee_ori_mid,
        "gw_start": gw_start,
        "gw_mid": gw_mid,
        "gw_end": gw_end,
        "obj_delta_pos": obj_delta_pos,
        "obj_disp": obj_disp,
        "obj_max_disp": obj_max_disp,
        "obj_dz": obj_dz,
        "obj_z_above_init": obj_z_above_init,
        "ee_rel_obj_start": ee_rel_obj_start,
        "ee_rel_obj_end": ee_rel_obj_end,
        "ee_to_obj_dist_start": ee_to_obj_dist_start,
        "ee_to_obj_dist_mid": ee_to_obj_dist_mid,
        "ee_to_obj_dist_end": ee_to_obj_dist_end,
        "ee_approach_delta": ee_approach_delta,
        "art_delta_max": art_delta_max,
        "art_signed_delta": art_signed_delta,
        "obj_motion_12d": obj_motion_12d,
        "active_obj_cat": np.array(active_obj_cat, dtype=object),
        "active_obj_name": np.array(active_obj_name, dtype=object),
        "grip_phase": grip_phase.astype(np.int64),
        "contact_state": contact_state.astype(np.int64),
        "manip_stage": manip_stage,
    }


def compute_composite_behavior_distance(
    phi_a: np.ndarray,
    phi_b: np.ndarray,
    ee_delta_a: np.ndarray,
    ee_delta_b: np.ndarray,
    obj_motion_a: np.ndarray,
    obj_motion_b: np.ndarray,
    stage_a: np.ndarray,
    stage_b: np.ndarray,
    gp_a: np.ndarray,
    gp_b: np.ndarray,
    ct_a: np.ndarray,
    ct_b: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Physically grounded behavioral similarity combining EE action, 3D direction, object-centric 3D motion, and contact/stage."""
    d_act = np.linalg.norm(phi_a - phi_b, axis=-1)

    norm_a = np.linalg.norm(ee_delta_a, axis=-1)
    norm_b = np.linalg.norm(ee_delta_b, axis=-1)
    both_mov = (norm_a > 0.020) & (norm_b > 0.020)
    ua = ee_delta_a / np.maximum(norm_a[:, None], 1e-6)
    ub = ee_delta_b / np.maximum(norm_b[:, None], 1e-6)
    dir_cos = (ua * ub).sum(axis=-1)
    dir_pen = np.where(both_mov, np.maximum(0.0, 1.0 - dir_cos), 0.0)

    # Object-centric 3D motion distance (scaled in ~5cm units)
    # obj_motion_12d: [obj_delta(3), ee_rel_obj_delta(3), ee_delta(3), obj_z_above(1), approach_d(1), gw_d(1)]
    d_obj_delta = np.linalg.norm(obj_motion_a[:, 0:3] - obj_motion_b[:, 0:3], axis=-1) / 0.05
    d_rel_delta = np.linalg.norm(obj_motion_a[:, 3:6] - obj_motion_b[:, 3:6], axis=-1) / 0.05
    d_obj_z = np.abs(obj_motion_a[:, 9] - obj_motion_b[:, 9]) / 0.05
    d_gw = np.abs(obj_motion_a[:, 11] - obj_motion_b[:, 11]) / 0.02
    d_obj = 0.45 * d_obj_delta + 0.30 * d_rel_delta + 0.15 * d_obj_z + 0.10 * d_gw

    same_stage = stage_a == stage_b
    same_gp = gp_a == gp_b
    same_ct = ct_a == ct_b

    stage_pen = (~same_stage).astype(np.float32) * 0.60 + (~same_gp).astype(np.float32) * 0.50 + (~same_ct).astype(np.float32) * 0.35
    d_beh = d_act + 0.35 * d_obj + 0.40 * dir_pen + stage_pen

    is_same_beh = (
        same_stage
        & same_gp
        & same_ct
        & (d_act <= 0.48)
        & (d_obj <= 0.85)
        & ((~both_mov) | (dir_cos >= 0.60))
    )
    is_diff_beh = (
        (~same_stage)
        | (~same_gp)
        | (d_act >= 0.78)
        | (both_mov & (dir_cos <= 0.0))
    )
    return {
        "d_act": d_act.astype(np.float32),
        "d_obj": d_obj.astype(np.float32),
        "dir_cos": dir_cos.astype(np.float32),
        "both_mov": both_mov,
        "d_beh": d_beh.astype(np.float32),
        "same_stage": same_stage,
        "same_gp": same_gp,
        "same_ct": same_ct,
        "is_same_beh": is_same_beh,
        "is_diff_beh": is_diff_beh,
    }


def _sample_balanced_pairs(
    ia: np.ndarray,
    ib: np.ndarray,
    mask: np.ndarray,
    max_pairs: int,
    rng: np.random.Generator,
    stratify_by: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if len(idx) <= max_pairs:
        chosen = idx
    elif stratify_by is not None:
        # Balanced sampling across strata (e.g., manipulation stages)
        keys = stratify_by[ia[idx]]
        uniq = np.unique(keys)
        per = max(1, max_pairs // max(len(uniq), 1))
        parts = []
        rem = []
        for k in uniq:
            sub = idx[keys == k]
            if len(sub) <= per:
                parts.append(sub)
            else:
                sel = rng.choice(sub, size=per, replace=False)
                parts.append(sel)
                sel_set = set(sel.tolist())
                rem.append(np.array([x for x in sub if x not in sel_set], dtype=np.int64))
        chosen = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        if len(chosen) < max_pairs and rem:
            pool = np.concatenate(rem)
            need = min(max_pairs - len(chosen), len(pool))
            if need > 0:
                chosen = np.concatenate([chosen, rng.choice(pool, size=need, replace=False)])
    else:
        chosen = rng.choice(idx, size=max_pairs, replace=False)
    chosen = np.sort(chosen)
    return ia[chosen].astype(np.int64), ib[chosen].astype(np.int64)


def build_pair_benchmark(
    data: Dict[str, Any],
    *,
    bench_name: str,
    seed: int = 32001,
    n_pool: int = 2_000_000,
    max_per_cat: int = 8000,
    n_queries: int = 4000,
) -> Dict[str, Any]:
    """Construct fixed, deterministic, stratified pair & retrieval benchmarks."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    N = len(data["ep_ids"])
    ep = data["ep_ids"]
    task = data["task_ids"]
    scene = data["scene_ids"]
    obj = data["obj_cat_ids"]
    stage = data["manip_stage"]
    gp = data["grip_phase"]
    ct = data["contact_state"]
    phi = data["phi"]
    ee_delta = data["ee_delta_pos"]
    obj_m12 = data["obj_motion_12d"]
    v0_ag = data["v0_agent_norm"]
    v0_both = data["v0_both_norm"]

    # Build a rich candidate pair pool:
    # 1) Uniform random cross-episode pairs (for cross-scene, cross-object, cross-task, global ref)
    # 2) Same-scene cross-episode pairs (for Same-Scene Diff-Beh & Vis-Sim controls)
    # 3) Same-task cross-episode pairs (for Same-Task Diff-Phase & Grasp-vs-Lift same-task)
    # 4) Stage-targeted pairs (Grasp/Lift/Place/Release so rare stages have thousands of pairs!)
    ia_parts, ib_parts = [], []

    # (1) Random cross-ep
    r_a = rng.integers(0, N, size=n_pool)
    r_b = rng.integers(0, N, size=n_pool)
    m = ep[r_a] != ep[r_b]
    ia_parts.append(r_a[m])
    ib_parts.append(r_b[m])

    # (2) Same-scene cross-ep
    by_scene: Dict[int, np.ndarray] = {}
    for sc in np.unique(scene):
        arr = np.flatnonzero(scene == sc)
        if len(np.unique(ep[arr])) >= 2:
            by_scene[int(sc)] = arr
    sc_keys = list(by_scene.keys())
    per_sc = max(50, 400_000 // max(len(sc_keys), 1))
    for sc in sc_keys:
        arr = by_scene[sc]
        sa = arr[rng.integers(0, len(arr), size=per_sc)]
        sb = arr[rng.integers(0, len(arr), size=per_sc)]
        mk = ep[sa] != ep[sb]
        ia_parts.append(sa[mk])
        ib_parts.append(sb[mk])

    # (3) Same-task cross-ep
    by_task: Dict[int, np.ndarray] = {}
    for tk in np.unique(task):
        arr = np.flatnonzero(task == tk)
        if len(np.unique(ep[arr])) >= 2:
            by_task[int(tk)] = arr
    tk_keys = list(by_task.keys())
    per_tk = max(50, 400_000 // max(len(tk_keys), 1))
    for tk in tk_keys:
        arr = by_task[tk]
        ta = arr[rng.integers(0, len(arr), size=per_tk)]
        tb = arr[rng.integers(0, len(arr), size=per_tk)]
        mk = ep[ta] != ep[tb]
        ia_parts.append(ta[mk])
        ib_parts.append(tb[mk])

    # (4) Stage-targeted cross-ep pairs (especially Grasp=1, Lift=2, Place=4, Release=5, Approach=0)
    by_stage = {st: np.flatnonzero(stage == st) for st in range(len(MANIP_STAGES))}
    target_stage_pairs = [
        (1, 1, 150_000), (2, 2, 150_000), (4, 4, 150_000), (5, 5, 150_000),
        (0, 0, 100_000), (3, 3, 100_000), (6, 6, 100_000),
        (1, 2, 150_000), (2, 3, 80_000), (2, 4, 80_000), (1, 5, 80_000), (0, 1, 80_000),
    ]
    for s1, s2, cnt in target_stage_pairs:
        a1, a2 = by_stage[s1], by_stage[s2]
        if len(a1) == 0 or len(a2) == 0:
            continue
        pa = a1[rng.integers(0, len(a1), size=cnt)]
        pb = a2[rng.integers(0, len(a2), size=cnt)]
        mk = ep[pa] != ep[pb]
        ia_parts.append(pa[mk])
        ib_parts.append(pb[mk])

    ia_all = np.concatenate(ia_parts)
    ib_all = np.concatenate(ib_parts)
    # Canonicalize unordered pairs (min, max) and deduplicate
    lo = np.minimum(ia_all, ib_all)
    hi = np.maximum(ia_all, ib_all)
    codes = lo.astype(np.int64) * int(N) + hi.astype(np.int64)
    _, uniq_idx = np.unique(codes, return_index=True)
    ia = lo[uniq_idx]
    ib = hi[uniq_idx]

    # Compute exact physical & visual metrics on all candidate pairs (in chunks to stay low RAM)
    M = len(ia)
    d_act = np.empty(M, dtype=np.float32)
    d_obj = np.empty(M, dtype=np.float32)
    dir_cos = np.empty(M, dtype=np.float32)
    d_beh = np.empty(M, dtype=np.float32)
    is_same_beh = np.empty(M, dtype=bool)
    is_diff_beh = np.empty(M, dtype=bool)
    v0_ag_cos = np.empty(M, dtype=np.float32)
    v0_both_cos = np.empty(M, dtype=np.float32)

    chunk = 250_000
    for s in range(0, M, chunk):
        e = min(s + chunk, M)
        a_s, b_s = ia[s:e], ib[s:e]
        res = compute_composite_behavior_distance(
            phi[a_s], phi[b_s],
            ee_delta[a_s], ee_delta[b_s],
            obj_m12[a_s], obj_m12[b_s],
            stage[a_s], stage[b_s],
            gp[a_s], gp[b_s],
            ct[a_s], ct[b_s],
        )
        d_act[s:e] = res["d_act"]
        d_obj[s:e] = res["d_obj"]
        dir_cos[s:e] = res["dir_cos"]
        d_beh[s:e] = res["d_beh"]
        is_same_beh[s:e] = res["is_same_beh"]
        is_diff_beh[s:e] = res["is_diff_beh"]
        v0_ag_cos[s:e] = (v0_ag[a_s] * v0_ag[b_s]).sum(axis=-1)
        v0_both_cos[s:e] = (v0_both[a_s] * v0_both[b_s]).sum(axis=-1)

    diff_scene = scene[ia] != scene[ib]
    same_scene = scene[ia] == scene[ib]
    diff_obj = (obj[ia] != obj[ib]) & (obj[ia] >= 0) & (obj[ib] >= 0)
    diff_task = task[ia] != task[ib]
    same_task = task[ia] == task[ib]
    same_stage = stage[ia] == stage[ib]
    same_ct = ct[ia] == ct[ib]

    # Visual similarity thresholds calibrated to benchmark visual diversity
    # On val_v100 (all kitchen layouts), v0_ag_cos median is ~0.88-0.92; inspect quantiles and pick clean separation!
    q_ag = np.quantile(v0_ag_cos[: min(200_000, M)], [0.10, 0.25, 0.50, 0.75, 0.90])
    q_both = np.quantile(v0_both_cos[: min(200_000, M)], [0.10, 0.25, 0.50, 0.75, 0.90])
    print(f"  [{bench_name}] v0_ag_cos quantiles [10,25,50,75,90]: {np.round(q_ag, 4)}", flush=True)
    print(f"  [{bench_name}] v0_both_cos quantiles [10,25,50,75,90]: {np.round(q_both, 4)}", flush=True)

    # Adaptive yet strict visual thresholds:
    # vis_diff: clearly different visual scene/appearance (bottom ~30% of visual cosine AND different scene)
    # vis_sim: clearly similar visual scene/appearance (top ~25% of visual cosine)
    vis_low_ag = float(min(0.82, q_ag[1] + 0.01)) if bench_name == "libero_unseen" else float(min(0.88, q_ag[1]))
    vis_high_ag = float(max(0.86, q_ag[3]))
    vis_low_both = float(min(0.76, q_both[1]))
    vis_high_both = float(max(0.80, q_both[3]))
    print(
        f"  [{bench_name}] Visual thresholds: ag_low<={vis_low_ag:.3f}, ag_high>={vis_high_ag:.3f}, "
        f"both_low<={vis_low_both:.3f}, both_high>={vis_high_both:.3f}",
        flush=True,
    )

    vis_diff = diff_scene & (v0_ag_cos <= vis_low_ag)
    vis_sim = (v0_ag_cos >= vis_high_ag) & (v0_both_cos >= vis_high_both)

    # === 5 Core Pair Categories ===
    cat_masks = {
        # 1. Cross-Scene Same-Behavior: different scene/layout + visually dissimilar scene + strict physical same behavior
        "cross_scene_same_beh": diff_scene & (v0_ag_cos <= vis_low_ag) & is_same_beh,
        # 2. Cross-Object Same-Behavior: different active manipulated object + strict physical same behavior
        "cross_object_same_beh": diff_obj & is_same_beh,
        # 3. Same-Scene Different-Behavior: same scene/layout + visually similar scene + different behavior
        "same_scene_diff_beh": same_scene & (v0_ag_cos >= vis_high_ag) & is_diff_beh,
        # 4. Same-Task Different-Phase: same task (different episode) + different physical manipulation stage
        "same_task_diff_phase": same_task & (~same_stage) & (d_act >= 0.45),
        # 5. Cross-Task Related-Behavior: different task + different scene + shared manipulation stage & contact structure
        "cross_task_related_beh": diff_task & diff_scene & same_stage & same_ct & (d_act <= 0.65) & (d_obj <= 1.15),
    }

    # === 2x2 Visual-vs-Behavior Control Categories ===
    ctrl_2x2_masks = {
        "beh_sim_vis_sim": is_same_beh & vis_sim,
        "beh_sim_vis_diff": is_same_beh & vis_diff & (v0_both_cos <= vis_low_both),
        "beh_diff_vis_sim": is_diff_beh & vis_sim,
        "beh_diff_vis_diff": is_diff_beh & vis_diff & (v0_both_cos <= vis_low_both),
    }

    # === Stage-Contrast & Grasp-vs-Lift Control Categories ===
    sa, sb = stage[ia], stage[ib]
    st_masks = {
        "grasp_grasp_xscene": diff_scene & (sa == 1) & (sb == 1) & (d_act <= 0.65),
        "lift_lift_xscene": diff_scene & (sa == 2) & (sb == 2) & (d_act <= 0.65),
        "place_place_xscene": diff_scene & (sa == 4) & (sb == 4) & (d_act <= 0.65),
        "release_release_xscene": diff_scene & (sa == 5) & (sb == 5) & (d_act <= 0.65),
        "grasp_lift_same_task": same_task & (((sa == 1) & (sb == 2)) | ((sa == 2) & (sb == 1))),
        "grasp_lift_xtask": diff_task & diff_scene & (((sa == 1) & (sb == 2)) | ((sa == 2) & (sb == 1))),
        "lift_transport": ((sa == 2) & (sb == 3)) | ((sa == 3) & (sb == 2)),
        "lift_place": ((sa == 2) & (sb == 4)) | ((sa == 4) & (sb == 2)),
        "grasp_release": ((sa == 1) & (sb == 5)) | ((sa == 5) & (sb == 1)),
        "approach_grasp": ((sa == 0) & (sb == 1)) | ((sa == 1) & (sb == 0)),
    }

    pairs_out: Dict[str, Dict[str, Any]] = {}

    def _pack_group(name: str, mask: np.ndarray, cap: int, strat: bool = True) -> None:
        pa, pb = _sample_balanced_pairs(ia, ib, mask, cap, rng, stratify_by=stage if strat else None)
        # Recompute exact summary on selected pairs
        res = compute_composite_behavior_distance(
            phi[pa], phi[pb], ee_delta[pa], ee_delta[pb], obj_m12[pa], obj_m12[pb],
            stage[pa], stage[pb], gp[pa], gp[pb], ct[pa], ct[pb],
        )
        ag_c = (v0_ag[pa] * v0_ag[pb]).sum(axis=-1).astype(np.float32) if len(pa) > 0 else np.zeros(0, dtype=np.float32)
        bo_c = (v0_both[pa] * v0_both[pb]).sum(axis=-1).astype(np.float32) if len(pa) > 0 else np.zeros(0, dtype=np.float32)
        pairs_out[name] = {
            "ia": pa,
            "ib": pb,
            "d_act": res["d_act"],
            "d_obj": res["d_obj"],
            "d_beh": res["d_beh"],
            "v0_ag_cos": ag_c,
            "v0_both_cos": bo_c,
            "count": int(len(pa)),
            "pool_available": int(mask.sum()),
        }
        if len(pa) > 0:
            print(
                f"    {name:26s}: n={len(pa):5d} (pool={int(mask.sum()):7d}) | "
                f"d_act={res['d_act'].mean():.3f} d_obj={res['d_obj'].mean():.3f} "
                f"v0_ag={ag_c.mean():.3f} v0_both={bo_c.mean():.3f}",
                flush=True,
            )
        else:
            print(f"    {name:26s}: n=0 (WARNING!)", flush=True)

    print(f"  [{bench_name}] Sampling 5 core pair categories:", flush=True)
    for k in PAIR_CATEGORIES:
        _pack_group(k, cat_masks[k], max_per_cat, strat=True)

    print(f"  [{bench_name}] Sampling 2x2 visual-vs-behavior controls:", flush=True)
    for k in CONTROL_2X2_CATEGORIES:
        _pack_group(k, ctrl_2x2_masks[k], max_per_cat, strat=True)

    print(f"  [{bench_name}] Sampling stage-contrast & Grasp-vs-Lift controls:", flush=True)
    for k in STAGE_CONTRAST_CATEGORIES:
        _pack_group(k, st_masks[k], min(max_per_cat, 5000), strat=False)

    # Random cross-episode reference pairs (20,000 strictly uniform cross-ep!)
    ra = rng.integers(0, N, size=30_000)
    rb = rng.integers(0, N, size=30_000)
    rm = ep[ra] != ep[rb]
    ra, rb = ra[rm][:20_000].astype(np.int64), rb[rm][:20_000].astype(np.int64)
    r_res = compute_composite_behavior_distance(
        phi[ra], phi[rb], ee_delta[ra], ee_delta[rb], obj_m12[ra], obj_m12[rb],
        stage[ra], stage[rb], gp[ra], gp[rb], ct[ra], ct[rb],
    )
    pairs_out["random_cross_ep"] = {
        "ia": ra,
        "ib": rb,
        "d_act": r_res["d_act"],
        "d_obj": r_res["d_obj"],
        "d_beh": r_res["d_beh"],
        "is_same_beh": r_res["is_same_beh"],
        "is_diff_beh": r_res["is_diff_beh"],
        "v0_ag_cos": (v0_ag[ra] * v0_ag[rb]).sum(axis=-1).astype(np.float32),
        "v0_both_cos": (v0_both[ra] * v0_both[rb]).sum(axis=-1).astype(np.float32),
        "count": int(len(ra)),
    }

    # Stratified retrieval query indices (ensure strong coverage of Grasp, Lift, Place, Release + all stages!)
    q_parts = []
    target_per_stage = max(1, n_queries // len(MANIP_STAGES))
    rem_pool = []
    for st_id in range(len(MANIP_STAGES)):
        arr = by_stage[st_id]
        if len(arr) == 0:
            continue
        take = min(len(arr), target_per_stage)
        sel = rng.choice(arr, size=take, replace=False)
        q_parts.append(sel)
        if len(arr) > take:
            sel_set = set(sel.tolist())
            rem_pool.append(np.array([x for x in arr if x not in sel_set], dtype=np.int64))
    q_idx = np.concatenate(q_parts)
    if len(q_idx) < n_queries and rem_pool:
        pool = np.concatenate(rem_pool)
        need = min(n_queries - len(q_idx), len(pool))
        q_idx = np.concatenate([q_idx, rng.choice(pool, size=need, replace=False)])
    q_idx = np.sort(q_idx).astype(np.int64)

    print(
        f"  [{bench_name}] Built pair benchmark + {len(q_idx)} stratified retrieval queries in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return {
        "benchmark": bench_name,
        "seed": seed,
        "vis_thresholds": {
            "v0_ag_low": vis_low_ag,
            "v0_ag_high": vis_high_ag,
            "v0_both_low": vis_low_both,
            "v0_both_high": vis_high_both,
        },
        "pairs": pairs_out,
        "retrieval_query_idx": q_idx,
    }


def _parse_unseen_room(ep_row: Dict[str, Any]) -> str:
    suite = str(ep_row["suite"])
    tname = str(ep_row["task"]).split("/", 1)[-1]
    m = re.match(r"^(KITCHEN_SCENE\d+|LIVING_ROOM_SCENE\d+|STUDY_SCENE\d+)_", tname)
    if m:
        return f"libero_10/{m.group(1)}"
    return suite


def build_val_v100_dataset() -> Dict[str, Any]:
    """Build complete offline ground-truth kinematics + metadata cache for Val V100 (23,390 segs)."""
    print("=== Building Benchmark 1: val_v100 (1,555 Held-Out Val Episodes, 23,390 Segments) ===", flush=True)
    ctx = load_shared_segment_context()
    stats, a10_all, a7_all, phi_all = load_action_stats_and_all_actions(ctx)

    val_idx = ctx["val_global_seg_idx"]  # (23390,)
    val_ep_global = ctx["seg_ep_ids"][val_idx]
    val_starts = ctx["anchor_steps"][val_idx].astype(np.int64)
    episodes = ctx["episodes"]

    # Map global episode ids -> compact 0..1554
    uniq_val_eps = np.unique(val_ep_global)
    g2l = {int(g): i for i, g in enumerate(uniq_val_eps.tolist())}
    seg_ep_local = np.array([g2l[int(g)] for g in val_ep_global.tolist()], dtype=np.int64)
    ep_ids_str = [str(episodes[int(g)]["id"]) for g in uniq_val_eps.tolist()]
    ep_lengths_local = np.array([int(ctx["ep_lengths"][int(g)]) for g in uniq_val_eps.tolist()], dtype=np.int64)

    a10_val = a10_all[val_idx].astype(np.float32)
    a7_val = a7_all[val_idx].astype(np.float32)
    phi_val = phi_all[val_idx].astype(np.float32)

    kin = extract_segment_kinematics_from_hdf5(
        ep_ids_str, seg_ep_local, val_starts, a7_val, ep_lengths_local
    )

    # Visual v0 embeddings from E23 cached segment_v0_fp16 (pure CLIP frame 0, strictly for visual controls!)
    seg_v0_all = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    v0_val = seg_v0_all[val_idx].float()  # (23390, 2, 768)
    v0_ag_norm = F.normalize(v0_val[:, 0], dim=-1, eps=1e-6).numpy().astype(np.float32)
    v0_wr_norm = F.normalize(v0_val[:, 1], dim=-1, eps=1e-6).numpy().astype(np.float32)
    v0_both_norm = F.normalize(v0_val.reshape(len(val_idx), -1), dim=-1, eps=1e-6).numpy().astype(np.float32)

    # Categorical integer IDs
    ep_tasks_str = ctx["ep_tasks"][val_ep_global]
    uniq_tasks = sorted(set(ep_tasks_str.tolist()))
    t2i = {t: i for i, t in enumerate(uniq_tasks)}
    task_ids = np.array([t2i[t] for t in ep_tasks_str.tolist()], dtype=np.int64)
    scene_ids = ctx["ep_layouts"][val_ep_global].astype(np.int64)

    uniq_objs = sorted(c for c in set(kin["active_obj_cat"].tolist()) if c != "none")
    o2i = {o: i for i, o in enumerate(uniq_objs)}
    obj_cat_ids = np.array([o2i.get(c, -1) for c in kin["active_obj_cat"].tolist()], dtype=np.int64)

    # Disjoint 60/40 episode split of Val for offline linear probes that need 3D object/stage labels
    rng_sp = np.random.default_rng(32901)
    perm_eps = rng_sp.permutation(len(uniq_val_eps))
    n_tr_ep = int(round(0.60 * len(uniq_val_eps)))
    probe_tr_eps = set(perm_eps[:n_tr_ep].tolist())
    probe_is_train = np.array([int(e) in probe_tr_eps for e in seg_ep_local.tolist()], dtype=bool)

    print("  [val_v100] Manip stage distribution:", Counter(MANIP_STAGES[s] for s in kin["manip_stage"]), flush=True)
    print("  [val_v100] Active object distribution:", Counter(kin["active_obj_cat"].tolist()), flush=True)

    return {
        "benchmark": "val_v100",
        "val_global_seg_idx": val_idx,
        "ep_ids": seg_ep_local,
        "ep_global_ids": val_ep_global,
        "ep_id_strs": ep_ids_str,
        "ep_lengths": ep_lengths_local,
        "seg_starts": val_starts,
        "task_ids": task_ids,
        "task_names": uniq_tasks,
        "scene_ids": scene_ids,
        "scene_names": [f"layout_{i}" for i in range(int(scene_ids.max()) + 1)],
        "obj_cat_ids": obj_cat_ids,
        "obj_cat_names": uniq_objs,
        "a10": a10_val,
        "a7": a7_val,
        "phi": phi_val,
        "v0_agent_norm": v0_ag_norm,
        "v0_wrist_norm": v0_wr_norm,
        "v0_both_norm": v0_both_norm,
        "probe_is_train": probe_is_train,
        **kin,
    }


def build_libero_unseen_dataset() -> Dict[str, Any]:
    """Build complete offline ground-truth kinematics + metadata cache for LIBERO-Unseen (800 eps, 4 suites)."""
    print("\n=== Building Benchmark 2: libero_unseen (800 Unseen Multi-Suite Episodes) ===", flush=True)
    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_eps = json.loads((lu_dir / "episodes.json").read_text())
    ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    a10_frames = np.load(lu_dir / "actions_10d.npy", mmap_mode="r")
    a7_frames = np.load(lu_dir / "actions_7d.npy", mmap_mode="r")
    el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
    fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False).astype(np.int64)

    # Reuse exact S5_cal_train action normalization stats (zero leakage!)
    ctx = load_shared_segment_context()
    stats, _, _, _ = load_action_stats_and_all_actions(ctx)

    # Stride-16 non-overlapping clips across all 800 episodes
    ep_l, fr_l = [], []
    for ei, row in enumerate(lu_eps):
        T = int(el[ei])
        fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), LOCAL_WINDOW_LEN, dtype=np.int64)
        ep_l.append(np.full(len(fs), ei, dtype=np.int64))
        fr_l.append(fs)
    seg_ep = np.concatenate(ep_l)
    seg_fr = np.concatenate(fr_l)
    N = len(seg_ep)

    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    g_idx = fo[seg_ep][:, None] + np.minimum(seg_fr[:, None] + offs16, np.maximum(el[seg_ep] - 1, 0)[:, None])
    a10_seg = np.asarray(a10_frames[g_idx], dtype=np.float32)
    a7_seg = np.asarray(a7_frames[g_idx], dtype=np.float32)
    phi_seg = extract_weighted_action_phi(torch.from_numpy(a7_seg), stats).numpy().astype(np.float32)

    # First-frame visual embeddings (from cached frozen CLIP frame_features)
    v0_raw = np.asarray(ff[fo[seg_ep] + seg_fr], dtype=np.float32)  # (N, 2, 768)
    v0_t = torch.from_numpy(v0_raw)
    v0_ag_norm = F.normalize(v0_t[:, 0], dim=-1, eps=1e-6).numpy().astype(np.float32)
    v0_wr_norm = F.normalize(v0_t[:, 1], dim=-1, eps=1e-6).numpy().astype(np.float32)
    v0_both_norm = F.normalize(v0_t.reshape(N, -1), dim=-1, eps=1e-6).numpy().astype(np.float32)

    ep_ids_str = [str(e["id"]) for e in lu_eps]
    kin = extract_segment_kinematics_from_hdf5(ep_ids_str, seg_ep, seg_fr, a7_seg, el)

    ep_tasks = [str(e["task"]) for e in lu_eps]
    uniq_tasks = sorted(set(ep_tasks))
    t2i = {t: i for i, t in enumerate(uniq_tasks)}
    task_ids = np.array([t2i[ep_tasks[int(e)]] for e in seg_ep.tolist()], dtype=np.int64)

    ep_rooms = [_parse_unseen_room(e) for e in lu_eps]
    uniq_rooms = sorted(set(ep_rooms))
    r2i = {r: i for i, r in enumerate(uniq_rooms)}
    scene_ids = np.array([r2i[ep_rooms[int(e)]] for e in seg_ep.tolist()], dtype=np.int64)

    ep_suites = [str(e["suite"]) for e in lu_eps]
    uniq_suites = sorted(set(ep_suites))
    s2i = {s: i for i, s in enumerate(uniq_suites)}
    suite_ids = np.array([s2i[ep_suites[int(e)]] for e in seg_ep.tolist()], dtype=np.int64)

    uniq_objs = sorted(c for c in set(kin["active_obj_cat"].tolist()) if c != "none")
    o2i = {o: i for i, o in enumerate(uniq_objs)}
    obj_cat_ids = np.array([o2i.get(c, -1) for c in kin["active_obj_cat"].tolist()], dtype=np.int64)

    # Disjoint 60/40 episode split stratified by task for probes
    rng_sp = np.random.default_rng(32902)
    probe_tr_eps = set()
    by_t = defaultdict(list)
    for ei, t in enumerate(ep_tasks):
        by_t[t].append(ei)
    for t, lst in sorted(by_t.items()):
        p = rng_sp.permutation(lst)
        probe_tr_eps.update(p[: int(round(0.60 * len(lst)))].tolist())
    probe_is_train = np.array([int(e) in probe_tr_eps for e in seg_ep.tolist()], dtype=bool)

    print("  [libero_unseen] Total segments:", N, flush=True)
    print("  [libero_unseen] Rooms/Scenes:", Counter(ep_rooms[int(e)] for e in seg_ep), flush=True)
    print("  [libero_unseen] Manip stage distribution:", Counter(MANIP_STAGES[s] for s in kin["manip_stage"]), flush=True)
    print("  [libero_unseen] Active objects (top 15):", Counter(kin["active_obj_cat"].tolist()).most_common(15), flush=True)

    return {
        "benchmark": "libero_unseen",
        "ep_ids": seg_ep,
        "ep_id_strs": ep_ids_str,
        "ep_lengths": el,
        "seg_starts": seg_fr,
        "task_ids": task_ids,
        "task_names": uniq_tasks,
        "scene_ids": scene_ids,
        "scene_names": uniq_rooms,
        "suite_ids": suite_ids,
        "suite_names": uniq_suites,
        "obj_cat_ids": obj_cat_ids,
        "obj_cat_names": uniq_objs,
        "a10": a10_seg,
        "a7": a7_seg,
        "phi": phi_seg,
        "v0_agent_norm": v0_ag_norm,
        "v0_wrist_norm": v0_wr_norm,
        "v0_both_norm": v0_both_norm,
        "probe_is_train": probe_is_train,
        **kin,
    }


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()

    val_data = build_val_v100_dataset()
    val_pairs = build_pair_benchmark(val_data, bench_name="val_v100", seed=32001, n_pool=2_500_000, max_per_cat=8000, n_queries=4000)
    atomic_torch_save(val_data, E32_CACHE_DIR / "val_v100_kinematics.pt")
    atomic_torch_save(val_pairs, E32_PAIRS_DIR / "val_v100_pairs.pt")

    lu_data = build_libero_unseen_dataset()
    lu_pairs = build_pair_benchmark(lu_data, bench_name="libero_unseen", seed=32002, n_pool=2_000_000, max_per_cat=6000, n_queries=3000)
    atomic_torch_save(lu_data, E32_CACHE_DIR / "libero_unseen_kinematics.pt")
    atomic_torch_save(lu_pairs, E32_PAIRS_DIR / "libero_unseen_pairs.pt")

    summary = {
        "val_v100": {
            "num_segments": int(len(val_data["ep_ids"])),
            "num_episodes": int(len(val_data["ep_id_strs"])),
            "num_tasks": int(len(val_data["task_names"])),
            "num_scenes": int(len(set(val_data["scene_ids"].tolist()))),
            "num_obj_cats": int(len(val_data["obj_cat_names"])),
            "stage_counts": {MANIP_STAGES[i]: int((val_data["manip_stage"] == i).sum()) for i in range(len(MANIP_STAGES))},
            "pair_counts": {k: int(v["count"]) for k, v in val_pairs["pairs"].items()},
            "vis_thresholds": val_pairs["vis_thresholds"],
            "num_retrieval_queries": int(len(val_pairs["retrieval_query_idx"])),
        },
        "libero_unseen": {
            "num_segments": int(len(lu_data["ep_ids"])),
            "num_episodes": int(len(lu_data["ep_id_strs"])),
            "num_tasks": int(len(lu_data["task_names"])),
            "num_scenes": int(len(lu_data["scene_names"])),
            "num_obj_cats": int(len(lu_data["obj_cat_names"])),
            "stage_counts": {MANIP_STAGES[i]: int((lu_data["manip_stage"] == i).sum()) for i in range(len(MANIP_STAGES))},
            "pair_counts": {k: int(v["count"]) for k, v in lu_pairs["pairs"].items()},
            "vis_thresholds": lu_pairs["vis_thresholds"],
            "num_retrieval_queries": int(len(lu_pairs["retrieval_query_idx"])),
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(summary, E32_CACHE_DIR / "benchmark_summary.json")
    print(f"\n[E32 Step 1 DONE] Total elapsed: {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
