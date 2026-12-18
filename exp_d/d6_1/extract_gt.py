#!/usr/bin/env python3
"""D6.1 Step 1: Extract & Audit Fine-Grained Physical Ground Truth for Combination Demos.

Strictly OFFLINE diagnostic tool (NEVER used in model training):
  - Reuses `LiberoEpisodeOracle` (`exp_d/d4_3/oracle.py`) on raw LIBERO HDF5 trajectories.
  - Extracts all 1,539 Combination episodes covered by `chunk_cache_32x768.pt`
    (`train` S5=369, `val`=670, `test` Unseen-10=500; 268 BiB + 1,271 Non-BiB).
  - Audits physical availability & exact temporal alignment (`lag=+1` q7_err, ee_pos_err,
    20Hz <-> 5Hz stride-4 <-> 1.25Hz chunk `[16m, 16m+4, 16m+8, 16m+12]`).
  - Produces chunk-level AND episode-level release execution ground truth:
      * Object-to-goal XY offset (`dx`, `dy`, `dxy` in cm)
      * Relative height above goal (`dz` in cm)
      * Vertical descent velocity (`descent_vz` in cm/s) & 3D/XY displacement
      * Gripper opening timing (`time_to_release_s`, `ep_t_rel_after_grasp_s`, `grip_open_rate_mms`)
      * Pre-contact deceleration (`pre_contact_decel_cms`, `vz_decel_cms`, `speed_at_rel_cms`)
      * Physical contact timing (`time_to_contact_s`, `contact_before_rel_s`)
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import mujoco
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, DINOV2_P4X4_CACHE_DIR, NUM_PATCHES_4X4, TEMPORAL_STRIDE_S4
from exp_d.d4_3.oracle import LiberoEpisodeOracle
from exp_d.d6_1 import D61_GT_DIR, MODEL_SPECS, ensure_dirs, is_bib_task


def _collect_geoms_by_prefix(model: mujoco.MjModel, prefixes: Tuple[str, ...]) -> set[int]:
    out: set[int] = set()
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if any(gname.startswith(p) or bname.startswith(p) for p in prefixes):
            out.add(gid)
    return out


def _has_contact(data: mujoco.MjData, set_a: set[int], set_b: set[int]) -> bool:
    if not set_a or not set_b:
        return False
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in set_a and g2 in set_b) or (g2 in set_a and g1 in set_b):
            return True
    return False


def _extract_episode_worker(job: Tuple[int, str, str, str, str, int]) -> Dict[str, Any]:
    gid, split, task, demo_key, h5_path, s4_len = job
    ora = LiberoEpisodeOracle(h5_path, demo_key)
    with h5py.File(h5_path, "r") as f:
        g = f["data"][demo_key]
        actions = np.asarray(g["actions"][:], dtype=np.float64)
        grip_states = np.asarray(g["obs/gripper_states"][:], dtype=np.float64)
        ee_obs = np.asarray(g["obs/ee_pos"][:], dtype=np.float64)
        q7_obs = np.asarray(g["obs/joint_states"][:], dtype=np.float64)

    T = int(ora.T)
    assert actions.shape[0] == T, f"actions len {actions.shape[0]} != T {T}"
    grip_width = np.abs(grip_states).sum(axis=-1)  # (T,) in meters
    cmd_grip = actions[:, 6]  # +1 close, -1 open in LIBERO

    sp = ora.ordered_specs[0]
    src_name = sp.src_name
    goal_name = sp.goal_name

    # Collect geom sets for exact physical contact detection
    ee_geoms = _collect_geoms_by_prefix(ora.model, ("gripper0_", "robot0_link7", "robot0_right_hand"))
    src_geoms = _collect_geoms_by_prefix(ora.model, (src_name,))
    if goal_name.startswith("main_table"):
        goal_geoms = _collect_geoms_by_prefix(ora.model, ("table",))
    else:
        g_pref = goal_name.replace("_cook_region", "").replace("_top_side", "").replace("_resized", "")
        goal_geoms = _collect_geoms_by_prefix(ora.model, (g_pref,))

    p_src = np.zeros((T, 3), dtype=np.float64)
    p_goal = np.zeros((T, 3), dtype=np.float64)
    p_ee = np.zeros((T, 3), dtype=np.float64)
    ee_src_con = np.zeros((T,), dtype=bool)
    src_goal_con = np.zeros((T,), dtype=bool)
    q7_errs: List[float] = []
    ee_errs: List[float] = []

    for t in range(T):
        ora.set_obs_frame(t)
        p_src[t] = ora.resolve_entity_3d(src_name)
        p_goal[t] = ora.resolve_entity_3d(goal_name)
        p_ee[t] = ora.data.site_xpos[ora.grip_site_id]
        ee_src_con[t] = _has_contact(ora.data, ee_geoms, src_geoms)
        src_goal_con[t] = _has_contact(ora.data, src_geoms, goal_geoms)
        if t < T - 1:
            q7_errs.append(float(np.max(np.abs(ora.data.qpos[:7] - q7_obs[t]))))
            ee_errs.append(float(np.linalg.norm(p_ee[t] - ee_obs[t])))

    # 20 Hz kinematics (dt = 0.05s)
    dt = 0.05
    v_ee = np.zeros((T, 3), dtype=np.float64)
    v_src = np.zeros((T, 3), dtype=np.float64)
    if T >= 3:
        v_ee[1:-1] = (p_ee[2:] - p_ee[:-2]) / (2.0 * dt)
        v_ee[0] = (p_ee[1] - p_ee[0]) / dt
        v_ee[-1] = (p_ee[-1] - p_ee[-2]) / dt
        v_src[1:-1] = (p_src[2:] - p_src[:-2]) / (2.0 * dt)
        v_src[0] = (p_src[1] - p_src[0]) / dt
        v_src[-1] = (p_src[-1] - p_src[-2]) / dt
    speed_ee = np.linalg.norm(v_ee, axis=-1)
    speed_src = np.linalg.norm(v_src, axis=-1)

    rel_xyz = p_src - p_goal  # (T, 3) meters
    rel_dxy = np.linalg.norm(rel_xyz[:, :2], axis=-1)
    ee_src_d = np.linalg.norm(p_ee - p_src, axis=-1)
    src_lift = p_src[:, 2] - p_src[0, 2]

    # Detect exact grasp and release frames (20 Hz)
    close_idx = np.where(cmd_grip > 0.2)[0]
    t_cmd_close = int(close_idx[0]) if len(close_idx) > 0 else max(1, T // 3)
    # Physical grasp/lift: first frame around/after close where bowl is held & lifted or close command
    lifted = np.where((np.arange(T) >= max(0, t_cmd_close - 2)) & ((src_lift > 0.012) | (ee_src_con & (cmd_grip > 0.2))))[0]
    t_grasp = int(lifted[0]) if len(lifted) > 0 else t_cmd_close

    # Exact release frame: first gripper-open command after grasp (+4 frames)
    open_after = np.where((np.arange(T) >= t_grasp + 4) & (cmd_grip < -0.2))[0]
    if len(open_after) > 0:
        t_release = int(open_after[0])
        release_detected_by = "cmd_open"
    else:
        # Fallback: gripper width widens > 0.055m or detaches near goal
        widen = np.where((np.arange(T) >= t_grasp + 4) & (grip_width > 0.055))[0]
        if len(widen) > 0:
            t_release = int(widen[0])
            release_detected_by = "grip_width"
        else:
            t_release = max(t_grasp + 4, T - 10)
            release_detected_by = "fallback"

    # Physical gripper width opening confirmation within [t_release..t_release+8]
    gw_before = float(grip_width[max(0, t_release - 2)])
    gw_after = float(grip_width[min(T - 1, t_release + 6)])
    grip_widened = bool((gw_after - gw_before) > 0.008)

    # First physical contact with goal container/table after grasp (near goal XY < 14cm for table regions)
    if goal_name.startswith("main_table"):
        con_cand = np.where((np.arange(T) >= t_grasp + 4) & src_goal_con & (rel_dxy < 0.14))[0]
    else:
        con_cand = np.where((np.arange(T) >= t_grasp + 4) & src_goal_con)[0]
    if len(con_cand) > 0:
        t_contact = int(con_cand[0])
        has_goal_contact = True
    else:
        t_contact = int(t_release)
        has_goal_contact = False

    # Chunk-level extraction aligned EXACTLY with 4x4 stride-4 chunks:
    # Chunk m covers s4 frames [4m, 4m+1, 4m+2, 4m+3] -> raw frames [16m, 16m+4, 16m+8, 16m+12]
    M = (int(s4_len) + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
    expected_s4 = (T + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
    s4_len_match = bool(abs(int(s4_len) - expected_s4) <= 1)

    m_grasp = max(0, min(M - 1, t_grasp // (CHUNK_FRAMES_S4 * TEMPORAL_STRIDE_S4)))
    m_release = max(0, min(M - 1, t_release // (CHUNK_FRAMES_S4 * TEMPORAL_STRIDE_S4)))

    chunks: List[Dict[str, Any]] = []
    src_cell_mask = np.zeros((M, 32), dtype=bool)
    goal_cell_mask = np.zeros((M, 32), dtype=bool)

    for m in range(M):
        s4_ids = [min(4 * m + f, int(s4_len) - 1) for f in range(CHUNK_FRAMES_S4)]
        raw_s4 = [min(k * TEMPORAL_STRIDE_S4, T - 1) for k in s4_ids]
        t0 = raw_s4[0]
        t_last = raw_s4[-1]
        t_end_win = min(t0 + 15, T - 1)
        t_mid = min(t0 + 6, T - 1)
        t_split = max(t0 + 1, (t0 + t_last) // 2)

        # Oracle 4x4 cell projection at chunk midpoint
        info_mid = ora.get_frame_oracle(t_mid)
        for ci in (0, 1):
            sc = int(info_mid["cams"][ci]["src"]["cell"])
            gc = int(info_mid["cams"][ci]["goal"]["cell"])
            if sc >= 0:
                src_cell_mask[m, ci * NUM_PATCHES_4X4 + sc] = True
            if gc >= 0:
                goal_cell_mask[m, ci * NUM_PATCHES_4X4 + gc] = True

        span_slice = slice(t0, t_last + 1)

        # Velocities and deceleration inside the exact 0.8s chunk window
        descent_vz_cms = float(v_ee[span_slice, 2].mean() * 100.0)
        src_vz_cms = float(v_src[span_slice, 2].mean() * 100.0)
        speed_ee_cms = float(speed_ee[span_slice].mean() * 100.0)
        if t_last > t0:
            t_split = (t0 + t_last) // 2
            first_slice = slice(t0, t_split + 1)
            second_slice = slice(min(t_split + 1, t_last), t_last + 1)
            speed_first = float(speed_ee[first_slice].mean() * 100.0)
            speed_second = float(speed_ee[second_slice].mean() * 100.0)
            decel_cms = speed_second - speed_first  # negative = decelerating
            vz_decel_cms = float((v_ee[second_slice, 2].mean() - v_ee[first_slice, 2].mean()) * 100.0)
        else:
            decel_cms = 0.0
            vz_decel_cms = 0.0

        dur_s = max((t_last - t0) * dt, dt)
        grip_open_rate_mms = float((grip_width[t_last] - grip_width[t0]) / dur_s * 1000.0)
        ee_disp_cm = (p_ee[t_last] - p_ee[t0]) * 100.0
        src_disp_cm = (p_src[t_last] - p_src[t0]) * 100.0

        # Macro stage (5-way: 0=approach, 1=grasp, 2=carry, 3=release, 4=retreat)
        if m < m_grasp:
            macro_stage = 0
        elif m == m_grasp:
            macro_stage = 1
        elif m < m_release:
            macro_stage = 2
        elif m == m_release:
            macro_stage = 3
        else:
            macro_stage = 4

        chunks.append(
            {
                "m": int(m),
                "t0": int(t0),
                "t_mid": int(t_mid),
                "t_last": int(t_last),
                "rel_chunk_offset": int(m - m_release),
                "macro_stage": int(macro_stage),
                "has_release": bool(t0 <= t_release <= t_end_win),
                # Relative object-to-goal pose at chunk end (cm)
                "obj_goal_dx_cm": float(rel_xyz[t_last, 0] * 100.0),
                "obj_goal_dy_cm": float(rel_xyz[t_last, 1] * 100.0),
                "obj_goal_dxy_cm": float(rel_dxy[t_last] * 100.0),
                "obj_goal_dz_cm": float(rel_xyz[t_last, 2] * 100.0),
                # Mean relative pose over chunk (cm)
                "obj_goal_dz_mean_cm": float(rel_xyz[span_slice, 2].mean() * 100.0),
                "obj_goal_dxy_mean_cm": float(rel_dxy[span_slice].mean() * 100.0),
                # Velocity, deceleration, and gripper timing
                "descent_vz_cms": descent_vz_cms,
                "src_vz_cms": src_vz_cms,
                "speed_ee_cms": speed_ee_cms,
                "pre_contact_decel_cms": float(decel_cms),
                "vz_decel_cms": float(vz_decel_cms),
                "time_to_release_s": float((t_release - t_mid) * dt),
                "time_to_contact_s": float((t_contact - t_mid) * dt),
                "grip_open_rate_mms": grip_open_rate_mms,
                "grip_width_end_mm": float(grip_width[t_last] * 1000.0),
                "ee_disp_cm": ee_disp_cm.astype(np.float32),
                "src_disp_cm": src_disp_cm.astype(np.float32),
                "in_goal_contact": bool(src_goal_con[span_slice].any()),
            }
        )

    # Episode-level release execution attributes (exact moment of release & pre-release window)
    pre_s = max(t_grasp, t_release - 12)
    pre_early_s = max(t_grasp, t_release - 16)
    pre_early_e = max(pre_early_s + 1, t_release - 6)
    pre_late_s = max(t_grasp, t_release - 5)
    pre_late_e = min(T, t_release + 1)

    ep_pre_rel_vz = float(v_ee[pre_s : t_release + 1, 2].mean() * 100.0)
    ep_pre_rel_decel = float(
        (speed_ee[pre_late_s:pre_late_e].mean() - speed_ee[pre_early_s:pre_early_e].mean()) * 100.0
    )
    ep_speed_at_rel = float(speed_ee[max(0, t_release - 2) : min(T, t_release + 1)].mean() * 100.0)
    ep_xy_approach_vec = (p_src[t_release, :2] - p_src[pre_s, :2]) * 100.0  # cm

    return {
        "gid": int(gid),
        "split": str(split),
        "task": str(task),
        "is_bib": bool(is_bib_task(task)),
        "demo_key": str(demo_key),
        "demo_idx": int(demo_key.split("_")[-1]),
        "h5_path": str(h5_path),
        "src_name": str(src_name),
        "goal_name": str(goal_name),
        "T": int(T),
        "s4_len": int(s4_len),
        "M": int(M),
        "s4_len_match": s4_len_match,
        "max_q7_err": float(max(q7_errs)) if q7_errs else 0.0,
        "max_ee_err": float(max(ee_errs)) if ee_errs else 0.0,
        "t_grasp": int(t_grasp),
        "t_release": int(t_release),
        "t_contact": int(t_contact),
        "m_grasp": int(m_grasp),
        "m_release": int(m_release),
        "release_detected_by": release_detected_by,
        "grip_widened": grip_widened,
        "has_goal_contact": has_goal_contact,
        # Episode-level release physical attributes
        "ep_rel_dx_cm": float(rel_xyz[t_release, 0] * 100.0),
        "ep_rel_dy_cm": float(rel_xyz[t_release, 1] * 100.0),
        "ep_rel_dxy_cm": float(rel_dxy[t_release] * 100.0),
        "ep_rel_dz_cm": float(rel_xyz[t_release, 2] * 100.0),
        "ep_final_dxy_cm": float(rel_dxy[-1] * 100.0),
        "ep_pre_rel_vz_cms": ep_pre_rel_vz,
        "ep_pre_rel_decel_cms": ep_pre_rel_decel,
        "ep_speed_at_rel_cms": ep_speed_at_rel,
        "ep_t_rel_after_grasp_s": float((t_release - t_grasp) * dt),
        "ep_t_rel_abs_s": float(t_release * dt),
        "ep_contact_before_rel_s": float((t_release - t_contact) * dt),
        "ep_xy_approach_dx_cm": float(ep_xy_approach_vec[0]),
        "ep_xy_approach_dy_cm": float(ep_xy_approach_vec[1]),
        "src_cell_mask": src_cell_mask,
        "goal_cell_mask": goal_cell_mask,
        "chunks": chunks,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="Extract fine-grained Combination physical GT")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_pkl = D61_GT_DIR / "combo_fine_gt.pkl"
    out_audit = D61_GT_DIR / "gt_audit.json"
    if out_pkl.is_file() and out_audit.is_file() and not args.overwrite:
        print(f"[D6.1 GT] Already cached -> {out_pkl}", flush=True)
        return

    t0 = time.monotonic()
    # Use chunk_cache_32x768.pt spans to get exact episode universe covered by all 5 encoders
    cc = torch.load(MODEL_SPECS["d6_proj"]["chunk_cache"], map_location="cpu", weights_only=False)
    cc_spans = set(int(k) for k in cc["ep_chunk_spans"].keys())
    del cc

    meta = load_benchmark_metadata_and_actions("combination")
    ep_base = int(meta["ep_id_base"])
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

    jobs: List[Tuple[int, str, str, str, str, int]] = []
    for ei, ep in enumerate(meta["episodes"]):
        gid = ep_base + int(ei)
        if gid not in cc_spans or gid not in idx.records_by_gid:
            continue
        rec = idx.records_by_gid[gid]
        jobs.append(
            (
                gid,
                str(rec["split"]),
                str(ep["task"]),
                str(ep["demo_key"]),
                str(ep["h5_path"]),
                int(rec["length"]),
            )
        )
    jobs.sort(key=lambda x: x[0])
    print(f"[D6.1 GT] Extracting physical GT for {len(jobs)} Combination episodes with {args.workers} workers...", flush=True)

    episodes: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_extract_episode_worker, jobs, chunksize=8)):
            episodes[int(res["gid"])] = res
            if (i + 1) % 300 == 0 or (i + 1) == len(jobs):
                print(f"  -> {i+1}/{len(jobs)} episodes ({time.monotonic()-t0:.1f}s)", flush=True)

    # Audit summary
    ep_list = [episodes[g] for g in sorted(episodes.keys())]
    split_counts = Counter((e["split"], "bib" if e["is_bib"] else "non_bib") for e in ep_list)
    rel_methods = Counter(e["release_detected_by"] for e in ep_list)

    def _stats(vals: List[float]) -> Dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "p10": round(float(np.percentile(a, 10)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
        }

    # Check within-task vs between-task variance on Unseen-10 test set (500 eps)
    test_eps = [e for e in ep_list if e["split"] == "test"]
    ep_attr_keys = [
        "ep_rel_dx_cm",
        "ep_rel_dy_cm",
        "ep_rel_dxy_cm",
        "ep_rel_dz_cm",
        "ep_pre_rel_vz_cms",
        "ep_pre_rel_decel_cms",
        "ep_speed_at_rel_cms",
        "ep_t_rel_after_grasp_s",
    ]
    var_decomp: Dict[str, Any] = {}
    for k in ep_attr_keys:
        vals = np.array([e[k] for e in test_eps], dtype=np.float64)
        tasks = [e["task"] for e in test_eps]
        task_means = {}
        for t in set(tasks):
            task_means[t] = float(np.mean([e[k] for e in test_eps if e["task"] == t]))
        mu_vec = np.array([task_means[t] for t in tasks], dtype=np.float64)
        tot_var = float(np.var(vals))
        within_var = float(np.var(vals - mu_vec))
        between_var = float(np.var(mu_vec))
        var_decomp[k] = {
            "overall_std": round(float(np.std(vals)), 3),
            "within_task_std": round(float(np.std(vals - mu_vec)), 3),
            "between_task_var_frac": round(between_var / max(tot_var, 1e-12), 4),
            "within_task_var_frac": round(within_var / max(tot_var, 1e-12), 4),
            "bib_mean_std": [
                round(float(np.mean([e[k] for e in test_eps if e["is_bib"]])), 3),
                round(float(np.std([e[k] for e in test_eps if e["is_bib"]])), 3),
            ],
            "non_bib_mean_std": [
                round(float(np.mean([e[k] for e in test_eps if not e["is_bib"]])), 3),
                round(float(np.std([e[k] for e in test_eps if not e["is_bib"]])), 3),
            ],
        }

    audit = {
        "total_episodes": len(ep_list),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "split_bib_counts": {f"{sp}_{cat}": cnt for (sp, cat), cnt in sorted(split_counts.items())},
        "alignment_audit": {
            "max_q7_err_max": float(max(e["max_q7_err"] for e in ep_list)),
            "max_q7_err_median": float(np.median([e["max_q7_err"] for e in ep_list])),
            "max_ee_err_max_m": round(float(max(e["max_ee_err"] for e in ep_list)), 6),
            "max_ee_err_median_m": round(float(np.median([e["max_ee_err"] for e in ep_list])), 6),
            "s4_len_match_pct": round(100.0 * sum(e["s4_len_match"] for e in ep_list) / len(ep_list), 2),
            "grip_widened_at_release_pct": round(100.0 * sum(e["grip_widened"] for e in ep_list) / len(ep_list), 2),
            "has_goal_contact_pct": round(100.0 * sum(e["has_goal_contact"] for e in ep_list) / len(ep_list), 2),
            "release_detection_methods": dict(rel_methods),
        },
        "physical_distributions_all": {k: _stats([e[k] for e in ep_list]) for k in ep_attr_keys},
        "test_variance_decomposition": var_decomp,
    }

    with open(out_pkl, "wb") as f:
        pickle.dump(episodes, f, protocol=pickle.HIGHEST_PROTOCOL)
    atomic_write_json(audit, out_audit)
    print(f"[D6.1 GT DONE] Saved {len(episodes)} episodes -> {out_pkl} in {time.monotonic()-t0:.1f}s", flush=True)
    print(json.dumps(audit["alignment_audit"], indent=2), flush=True)
    print("Test Variance Decomposition (within vs between task):", flush=True)
    for k, v in var_decomp.items():
        print(
            f"  {k:24s} | std={v['overall_std']:6.2f} | within_std={v['within_task_std']:6.2f} "
            f"(within={v['within_task_var_frac']*100:5.1f}%, between={v['between_task_var_frac']*100:5.1f}%) "
            f"| BiB={v['bib_mean_std']} vs NonBiB={v['non_bib_mean_std']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
