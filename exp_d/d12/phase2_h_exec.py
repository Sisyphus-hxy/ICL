#!/usr/bin/env python3
"""D12 Phase 2: Zero-Retrain Receding-Horizon Replanning (`H_exec in {12, 6, 4[, 2]}`).

Uses frozen seed=42 policies (or Phase 1 multi-seed policies for confirmation), keeping
H_pred=16, action start index 0, DDIM-16 parameters, observation history [obs_{t-1}, obs_t],
WARMUP_STEPS=12, MAX_STEPS=550, and success predicates 100% identical — varying ONLY
`exec_horizon` (number of executed steps `chunk[:exec_horizon]` per replan).

Roles:
  - `--role server`    : Batched policy server (`E21UnixServer`, returns 12x7 chunk).
  - `--role replay120` : Combination 120-ep paired physical replay with release XY/Z error,
                         descent velocity, 6-way wp breakdown, replan boundary discontinuity,
                         gripper jitter, and latency/call counts.
  - `--role full1000`  : Official N=1,000 paired MuJoCo evaluation (Combination or Goal Chain)
                         via `exp_d.d5_2.eval_workers` with `--exec-horizon`.
  - `--role analyze`   : Paired Bootstrap, Exact McNemar, interaction effect `I_reuse`, and
                         automatic triage report over completed replay120 / full1000 outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.eval_libero_chain import (
    DEFAULT_PROMPT_SLOTS,
    MAX_STEPS,
    OPEN_GRIPPER,
    WARMUP_STEPS,
    _atomic_write_json,
)
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from e30 import COMBO_BDDL_DIR, COMBO_INIT_DIR, get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET
from e30.eval_combination_cl import _query_server as _query_combo_server
from e30.eval_probes import _categorize_combo_task

from exp_d.d3.eval_cl import D3FrozenBatchedEngine
from exp_d.d4_3.oracle import parse_bddl_goals, parse_bddl_regions
from exp_d.d4_3_1 import STRATIFIED_DEFAULT_LAYOUTS, STRATIFIED_SHIFTED_LAYOUTS
from exp_d.d4_3_1.analyze_p0_placement import SUBCATS, refine_wp_subcat, wilson_ci
from exp_d.d4_3_1.diag_p0_placement_rollout import (
    _check_contact_sets,
    _classify_wp_physical,
    _collect_geom_ids_for_prefix,
    _get_table_top_z,
    _resolve_sim_entity_3d,
)

from exp_d.d12 import (
    ALL_MODELS,
    D12_PHASE2_DIR,
    MODEL_SPECS,
    ensure_dirs,
    phase1_policy_ckpt,
)
from exp_d.d12.eval_cl import PureDino125HzBatchedEngine


# ---------------------------------------------------------------------------
# 120-Episode Paired Physical Replay Worker (Variable H_exec)
# ---------------------------------------------------------------------------

def _run_replay120_shard(
    job: Tuple[int, str, List[int], str, str, int, int, int, Optional[int]]
) -> List[Dict[str, Any]]:
    task_idx, task, layouts, prompt_mode, sock_path, max_steps, seed_base, exec_horizon, egl_id = job
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)

    from libero.libero.envs.env_wrapper import ControlEnv

    bddl_path = COMBO_BDDL_DIR / f"{task}.bddl"
    bddl_text = bddl_path.read_text()
    goals = parse_bddl_goals(bddl_text)
    regions = parse_bddl_regions(bddl_text)
    _pred, g_args = goals[0]
    target_bowl = str(g_args[0])
    goal_entity = str(g_args[1])
    other_bowl = "akita_black_bowl_2" if target_bowl == "akita_black_bowl_1" else "akita_black_bowl_1"

    init_file = COMBO_INIT_DIR / f"{task}.pruned_init"
    states = torch.load(str(init_file), weights_only=False, map_location="cpu")

    env = ControlEnv(
        str(bddl_path),
        camera_heights=128,
        camera_widths=128,
        use_camera_obs=True,
        has_offscreen_renderer=True,
        hard_reset=False,
        ignore_done=True,
        control_freq=20,
    )
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(sock_path)
    rows: List[Dict[str, Any]] = []

    try:
        if hasattr(env.env, "visualize"):
            env.env.visualize({"robots": True, "env": False, "grippers": False})

        sim = env.env.sim
        table_top_z = _get_table_top_z(sim)
        grip_site_id = sim.model.site_name2id("gripper0_grip_site")
        target_bid = sim.model.body_name2id(f"{target_bowl}_main")
        other_bid = sim.model.body_name2id(f"{other_bowl}_main")

        ee_geoms = _collect_geom_ids_for_prefix(sim, ("gripper0_", "robot0_link7", "robot0_right_hand"))
        target_geoms = _collect_geom_ids_for_prefix(sim, (target_bowl,))
        goal_prefix = goal_entity.replace("_cook_region", "").replace("_top_side", "").replace("_resized", "")
        goal_geoms = (
            _collect_geom_ids_for_prefix(sim, (goal_prefix,))
            if not goal_entity.startswith("main_table")
            else set()
        )
        all_landmarks = [
            "plate_1",
            "glazed_rim_porcelain_ramekin_1",
            "cookies_1",
            "flat_stove_1_cook_region",
            "wooden_cabinet_1_top_side",
            other_bowl,
        ]
        obstacle_prefixes = [
            p.replace("_cook_region", "").replace("_top_side", "")
            for p in all_landmarks
            if p != goal_entity and p != target_bowl
        ]
        obstacle_geoms = _collect_geom_ids_for_prefix(sim, obstacle_prefixes) - goal_geoms - target_geoms

        for qi in layouts:
            t0 = time.monotonic()
            donor_key = qi % DEFAULT_PROMPT_SLOTS
            state = np.asarray(states[qi])
            env.seed(7)
            env.env.reset()
            env.set_init_state(state)
            ctrl = env.robots[0].controller
            ctrl.update(force=True)
            ctrl.reset_goal()
            env.robots[0].gripper.current_action = np.zeros(2)
            obs = env.env._get_observations(force_update=True)
            history = [obs, obs]

            for _ in range(WARMUP_STEPS):
                obs, _, _, _ = env.step(OPEN_GRIPPER)
                history = [history[1], obs]

            init_t_pos = sim.data.body_xpos[target_bid].copy()
            init_o_pos = sim.data.body_xpos[other_bid].copy()
            p_goal_0 = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
            assert p_goal_0 is not None

            dist_entities: List[str] = []
            for lm in all_landmarks:
                if lm == goal_entity or lm == target_bowl:
                    continue
                plm = _resolve_sim_entity_3d(sim, lm, regions, table_top_z)
                if plm is not None and float(np.linalg.norm(plm[:2] - p_goal_0[:2])) > 0.10:
                    dist_entities.append(lm)

            p_bowl_l, p_ee_l, p_goal_l, upz_l = [], [], [], []
            gw_l, cg_l, ebc_l, bgc_l, boc_l, dxy_l = [], [], [], [], [], []

            # Action smoothness & replanning boundary discontinuity buffers
            exec_actions_seq: List[np.ndarray] = []
            boundary_pos3_jumps: List[float] = []
            boundary_all7_jumps: List[float] = []
            boundary_grip_jumps: List[float] = []
            intra_pos3_jumps: List[float] = []
            intra_all7_jumps: List[float] = []
            prev_last_action: Optional[np.ndarray] = None

            def _record_step(cmd_g: float) -> None:
                pb = _resolve_sim_entity_3d(sim, target_bowl, regions, table_top_z)
                if pb is None:
                    pb = sim.data.body_xpos[target_bid].copy()
                pe = sim.data.site_xpos[grip_site_id].copy()
                pg = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
                if pg is None:
                    pg = p_goal_0.copy()
                rmat = sim.data.body_xmat[target_bid].reshape(3, 3)
                upz = float(rmat[2, 2])
                gq = np.asarray(obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float64)
                gw = float(np.abs(gq).sum())
                ebc = _check_contact_sets(sim, ee_geoms, target_geoms)
                bgc = _check_contact_sets(sim, target_geoms, goal_geoms)
                boc = _check_contact_sets(sim, target_geoms, obstacle_geoms)
                drow = []
                for lm in dist_entities:
                    plm = _resolve_sim_entity_3d(sim, lm, regions, table_top_z)
                    drow.append(float(np.linalg.norm(pb[:2] - plm[:2])) if plm is not None else 9.99)
                p_bowl_l.append(pb)
                p_ee_l.append(pe)
                p_goal_l.append(pg)
                upz_l.append(upz)
                gw_l.append(gw)
                cg_l.append(float(cmd_g))
                ebc_l.append(ebc)
                bgc_l.append(bgc)
                boc_l.append(boc)
                dxy_l.append(drow)

            _record_step(-1.0)
            max_t_disp = 0.0
            max_o_disp = 0.0
            steps = 0
            replan_idx = 0
            succ = bool(env.check_success())
            max_w_list: List[float] = []

            while not succ and steps < max_steps:
                step_seed = ((seed_base * 100_000) + (task_idx * 5_000) + (qi * 100) + replan_idx) & 0x7FFFFFFF
                chunk, _, max_w = _query_combo_server(sock, task_idx, donor_key, step_seed, -1, history)
                max_w_list.append(max_w)
                replan_idx += 1

                exec_slice = chunk[:exec_horizon]
                if prev_last_action is not None and len(exec_slice) > 0:
                    da = exec_slice[0] - prev_last_action
                    boundary_pos3_jumps.append(float(np.linalg.norm(da[:3])))
                    boundary_all7_jumps.append(float(np.linalg.norm(da)))
                    boundary_grip_jumps.append(float(abs(da[6])))

                last_in_chunk = None
                for ci_step, a in enumerate(exec_slice):
                    if ci_step > 0 and last_in_chunk is not None:
                        da_in = a - last_in_chunk
                        intra_pos3_jumps.append(float(np.linalg.norm(da_in[:3])))
                        intra_all7_jumps.append(float(np.linalg.norm(da_in)))
                    last_in_chunk = a
                    exec_actions_seq.append(a.copy())

                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1
                    _record_step(float(a[6]))
                    succ = bool(env.check_success())
                    if succ or steps >= max_steps:
                        break
                prev_last_action = last_in_chunk

                d_t = float(np.linalg.norm(sim.data.body_xpos[target_bid] - init_t_pos))
                d_o = float(np.linalg.norm(sim.data.body_xpos[other_bid] - init_o_pos))
                if d_t > max_t_disp:
                    max_t_disp = d_t
                if d_o > max_o_disp:
                    max_o_disp = d_o

            if succ:
                ftype = "success"
            elif max_o_disp > 0.05 and max_o_disp > max_t_disp * 1.25:
                ftype = "wrong_bowl_grasped"
            elif max_t_disp > 0.05:
                ftype = "grasped_wrong_place_or_drop"
            else:
                ftype = "never_grasped_approach_fail"

            p_bowl_arr = np.asarray(p_bowl_l, dtype=np.float64)
            p_ee_arr = np.asarray(p_ee_l, dtype=np.float64)
            cg_arr = np.asarray(cg_l, dtype=np.float64)

            phys = _classify_wp_physical(
                succ=succ,
                official_ftype=ftype,
                steps=steps,
                max_steps=max_steps,
                p_bowl=p_bowl_arr,
                p_ee=p_ee_arr,
                p_goal=np.asarray(p_goal_l, dtype=np.float64),
                bowl_up_z=np.asarray(upz_l, dtype=np.float64),
                grip_width=np.asarray(gw_l, dtype=np.float64),
                cmd_grip=cg_arr,
                ee_bowl_contact=np.asarray(ebc_l, dtype=bool),
                bowl_goal_contact=np.asarray(bgc_l, dtype=bool),
                bowl_obstacle_contact=np.asarray(boc_l, dtype=bool),
                dist_names=dist_entities,
                dist_xy_mat=np.asarray(dxy_l, dtype=np.float64) if dist_entities else np.zeros((len(p_bowl_l), 0)),
                goal_name=goal_entity,
            )

            # Compute descent velocity vz (cm/s) over 0.5s (10 steps @ 20Hz) preceding release (or min_goal)
            t_ref = int(phys["t_release"]) if int(phys["t_release"]) >= 0 else int(phys["t_min_goal"])
            t_lo = max(0, t_ref - 10)
            if t_ref > t_lo:
                dt_s = (t_ref - t_lo) / 20.0
                bowl_vz_cms = float((p_bowl_arr[t_ref, 2] - p_bowl_arr[t_lo, 2]) / dt_s * 100.0)
                ee_vz_cms = float((p_ee_arr[t_ref, 2] - p_ee_arr[t_lo, 2]) / dt_s * 100.0)
            else:
                bowl_vz_cms = 0.0
                ee_vz_cms = 0.0

            # Gripper jitter: sign flips of cmd_grip (excluding step 0 init)
            cg_exec = cg_arr[1:]
            if len(cg_exec) >= 2:
                signs = np.where(cg_exec >= 0.0, 1, -1)
                grip_flips_total = int(np.sum(signs[1:] != signs[:-1]))
                if int(phys["t_release"]) >= 0:
                    r_lo = max(0, int(phys["t_release"]) - 20)
                    r_hi = min(len(signs), int(phys["t_release"]) + 10)
                    s_win = signs[r_lo:r_hi]
                    grip_flips_near_rel = int(np.sum(s_win[1:] != s_win[:-1])) if len(s_win) >= 2 else 0
                else:
                    grip_flips_near_rel = 0
            else:
                grip_flips_total = 0
                grip_flips_near_rel = 0

            row = {
                "task_idx": int(task_idx),
                "task": task,
                "category": _categorize_combo_task(task),
                "is_bowl_in_bowl": ("akita_black_bowl" in goal_entity),
                "goal_entity": goal_entity,
                "layout": int(qi),
                "prompt_mode": prompt_mode,
                "donor_slot": int(donor_key),
                "demo_idx": int(donor_key + (COMBO_SHIFT_OFFSET if prompt_mode == "shifted" else 0)),
                "exec_horizon": int(exec_horizon),
                "success": bool(succ),
                "steps": int(steps),
                "n_replans": int(replan_idx),
                "target_bowl_disp": round(max_t_disp, 4),
                "other_bowl_disp": round(max_o_disp, 4),
                "mean_max_w": round(float(np.mean(max_w_list)) if max_w_list else 0.0, 4),
                "failure_type": ftype,
                "wall_sec": round(time.monotonic() - t0, 2),
                "bowl_descent_vz_cms": round(bowl_vz_cms, 3),
                "ee_descent_vz_cms": round(ee_vz_cms, 3),
                "boundary_pos3_jump": round(float(np.mean(boundary_pos3_jumps)), 5) if boundary_pos3_jumps else 0.0,
                "boundary_all7_jump": round(float(np.mean(boundary_all7_jumps)), 5) if boundary_all7_jumps else 0.0,
                "boundary_grip_jump": round(float(np.mean(boundary_grip_jumps)), 5) if boundary_grip_jumps else 0.0,
                "intra_pos3_step": round(float(np.mean(intra_pos3_jumps)), 5) if intra_pos3_jumps else 0.0,
                "intra_all7_step": round(float(np.mean(intra_all7_jumps)), 5) if intra_all7_jumps else 0.0,
                "grip_flips_total": int(grip_flips_total),
                "grip_flips_per_100_steps": round(100.0 * grip_flips_total / max(steps, 1), 3),
                "grip_flips_near_release": int(grip_flips_near_rel),
                **phys,
            }
            if (not succ) and ftype == "grasped_wrong_place_or_drop":
                sc_ref, fr_ref = refine_wp_subcat(row)
                row["wp_subcat_refined"] = sc_ref
                row["wp_fine_reason"] = fr_ref
            else:
                row["wp_subcat_refined"] = "none"
                row["wp_fine_reason"] = "none"
            rows.append(row)
    finally:
        sock.close()
        env.close()
    return rows


def summarize_replay120(
    model_key: str,
    exec_horizon: int,
    rows: List[Dict[str, Any]],
    srv_diags: Dict[str, Any],
) -> Dict[str, Any]:
    N = len(rows)
    n_succ = sum(1 for r in rows if r["success"])
    n_wp = sum(1 for r in rows if r["failure_type"] == "grasped_wrong_place_or_drop")
    n_wb = sum(1 for r in rows if r["failure_type"] == "wrong_bowl_grasped")
    n_ng = sum(1 for r in rows if r["failure_type"] == "never_grasped_approach_fail")
    n_grasped = n_succ + n_wp
    clean_rows = [r for r in rows if r["ever_cleanly_grasped"]]

    wp_rows = [r for r in rows if r["failure_type"] == "grasped_wrong_place_or_drop"]
    sub_c = Counter(r["wp_subcat_refined"] for r in wp_rows)
    reason_c = Counter(r["wp_fine_reason"] for r in wp_rows)
    loc_exec = sub_c["near_goal_offset"] + sub_c["release_or_collision_fail"]

    bib_rows = [r for r in rows if r["is_bowl_in_bowl"]]
    nbib_rows = [r for r in rows if not r["is_bowl_in_bowl"]]
    bib_s = sum(1 for r in bib_rows if r["success"])
    nbib_s = sum(1 for r in nbib_rows if r["success"])
    bib_g = sum(1 for r in bib_rows if r["failure_type"] in ("success", "grasped_wrong_place_or_drop"))
    nbib_g = sum(1 for r in nbib_rows if r["failure_type"] in ("success", "grasped_wrong_place_or_drop"))

    # Parity vs historical 1000-ep seed=42 CSV
    eval_dir = Path(MODEL_SPECS[model_key]["s42_eval"]["combination"])
    orig_map: Dict[Tuple[str, str, int], bool] = {}
    for proto in ("default", "shifted"):
        p_csv = eval_dir / proto / "rollout_results.csv"
        if p_csv.is_file():
            with open(p_csv) as f:
                for r in csv.DictReader(f):
                    orig_map[(proto, r["task"], int(r["layout"]))] = str(r["success"]).lower() == "true"
    matched_n, matched_eq, orig_s = 0, 0, 0
    for r in rows:
        key = (r["prompt_mode"], r["task"], int(r["layout"]))
        if key in orig_map:
            matched_n += 1
            orig_s += int(orig_map[key])
            matched_eq += int(orig_map[key] == bool(r["success"]))

    grasped_rows = [r for r in rows if r["failure_type"] in ("success", "grasped_wrong_place_or_drop")]
    rel_rows = [r for r in grasped_rows if int(r["t_release"]) >= 0]

    def _mean(vals: List[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    b_pos = _mean([r["boundary_pos3_jump"] for r in rows])
    i_pos = _mean([r["intra_pos3_step"] for r in rows])

    return {
        "model": model_key,
        "label": MODEL_SPECS[model_key]["label"],
        "exec_horizon": int(exec_horizon),
        "n_episodes": N,
        "sr_pct": round(100.0 * n_succ / max(N, 1), 2),
        "csr_official_pct": round(100.0 * n_succ / max(n_grasped, 1), 2),
        "csr_clean_pct": round(100.0 * sum(1 for r in clean_rows if r["success"]) / max(len(clean_rows), 1), 2),
        "bib_sr_pct": round(100.0 * bib_s / max(len(bib_rows), 1), 2),
        "bib_csr_pct": round(100.0 * bib_s / max(bib_g, 1), 2),
        "nonbib_sr_pct": round(100.0 * nbib_s / max(len(nbib_rows), 1), 2),
        "nonbib_csr_pct": round(100.0 * nbib_s / max(nbib_g, 1), 2),
        "counts": {"succ": n_succ, "wp": n_wp, "wb": n_wb, "ng": n_ng, "grasped": n_grasped},
        "wp_breakdown_refined": {
            sc: {"count": int(sub_c[sc]), "pct_of_wp": round(100.0 * sub_c[sc] / max(n_wp, 1), 2)}
            for sc in SUBCATS
        },
        "local_exec_count": int(loc_exec),
        "local_exec_pct_of_wp": round(100.0 * loc_exec / max(n_wp, 1), 2),
        "local_exec_pct_of_all": round(100.0 * loc_exec / max(N, 1), 2),
        "wp_fine_reasons": dict(reason_c.most_common()),
        "release_kinematics_grasped": {
            "n_grasped": len(grasped_rows),
            "n_released": len(rel_rows),
            "d_goal_rel_xy_cm_mean": round(_mean([r["d_goal_at_release_xy_m"] * 100.0 for r in rel_rows]), 3),
            "d_goal_rel_xy_cm_med": round(float(np.median([r["d_goal_at_release_xy_m"] * 100.0 for r in rel_rows])), 3) if rel_rows else 0.0,
            "z_excess_rel_cm_mean": round(_mean([r["z_excess_at_rel_m"] * 100.0 for r in rel_rows]), 3),
            "abs_z_excess_rel_cm_mean": round(_mean([abs(r["z_excess_at_rel_m"]) * 100.0 for r in rel_rows]), 3),
            "bowl_descent_vz_cms_mean": round(_mean([r["bowl_descent_vz_cms"] for r in rel_rows]), 3),
            "ee_descent_vz_cms_mean": round(_mean([r["ee_descent_vz_cms"] for r in rel_rows]), 3),
        },
        "smoothness_and_jitter": {
            "boundary_pos3_jump": b_pos,
            "intra_pos3_step": i_pos,
            "boundary_over_intra_ratio": round(b_pos / max(i_pos, 1e-6), 3),
            "boundary_all7_jump": _mean([r["boundary_all7_jump"] for r in rows]),
            "boundary_grip_jump": _mean([r["boundary_grip_jump"] for r in rows]),
            "grip_flips_total_mean": _mean([r["grip_flips_total"] for r in rows]),
            "grip_flips_per_100_steps": _mean([r["grip_flips_per_100_steps"] for r in rows]),
            "grip_flips_near_release_mean": _mean([r["grip_flips_near_release"] for r in rows]),
        },
        "compute_overhead": {
            "mean_steps": _mean([r["steps"] for r in rows]),
            "mean_replans": _mean([r["n_replans"] for r in rows]),
            "total_replans": int(sum(r["n_replans"] for r in rows)),
            "mean_ep_wall_sec": _mean([r["wall_sec"] for r in rows]),
            "server_diags": srv_diags,
        },
        "parity_vs_s42_full1000": {
            "matched_n": matched_n,
            "orig_subsample_sr_pct": round(100.0 * orig_s / max(matched_n, 1), 2),
            "replay_sr_pct": round(100.0 * n_succ / max(N, 1), 2),
            "exact_agreement_pct": round(100.0 * matched_eq / max(matched_n, 1), 2),
        },
    }


def _launch_server(
    args: argparse.Namespace,
    proto: str,
    sock_path: Path,
    diag_path: Path,
    srv_log: Path,
) -> subprocess.Popen:
    if sock_path.exists():
        sock_path.unlink()
    srv_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
        "--model",
        args.model,
        "--benchmark",
        args.benchmark,
        "--seed",
        str(args.seed),
        "--checkpoint",
        str(args.checkpoint),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        proto,
        "--max-batch",
        str(args.max_batch),
        "--diag-out",
        str(diag_path),
    ]
    if args.encoder_ckpt is not None:
        srv_cmd.extend(["--encoder-ckpt", str(args.encoder_ckpt)])
    if args.chunk_cache is not None:
        srv_cmd.extend(["--chunk-cache", str(args.chunk_cache)])

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
    f_log = open(srv_log, "w")
    srv_proc = subprocess.Popen(
        srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT
    )
    t0 = time.monotonic()
    while not sock_path.exists():
        if srv_proc.poll() is not None:
            f_log.close()
            raise RuntimeError(f"Phase2 server exited early (code={srv_proc.returncode}); check {srv_log}")
        if time.monotonic() - t0 > 600:
            f_log.close()
            raise TimeoutError(f"Phase2 server timed out creating {sock_path}")
        time.sleep(0.25)
    f_log.close()
    return srv_proc


def _stop_server(srv_proc: subprocess.Popen, sock_path: Path) -> None:
    if srv_proc.poll() is None:
        srv_proc.send_signal(signal.SIGTERM)
        try:
            srv_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
    if sock_path.exists():
        try:
            sock_path.unlink()
        except OSError:
            pass


def run_replay120(args: argparse.Namespace) -> None:
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else D12_PHASE2_DIR / "replay120" / f"h{args.exec_horizon}" / args.model / f"seed{args.seed}"
    )
    summary_path = out_dir / "replay120_summary.json"
    if summary_path.is_file() and (out_dir / "episodes_all.json").is_file() and not args.overwrite:
        print(f"[D12 Phase2 Replay120] Skipping completed {args.model} H={args.exec_horizon} ({out_dir})", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    libero_cfg_dir = _ensure_libero_cfg()
    tasks = get_combo_test_tasks()
    all_rows: List[Dict[str, Any]] = []
    srv_diags: Dict[str, Any] = {}

    for proto, layouts in (("default", STRATIFIED_DEFAULT_LAYOUTS), ("shifted", STRATIFIED_SHIFTED_LAYOUTS)):
        proto_rows_path = out_dir / f"episodes_{proto}.json"
        diag_path = out_dir / f"server_diag_{proto}.json"
        if proto_rows_path.is_file() and diag_path.is_file() and not args.overwrite:
            all_rows.extend(json.loads(proto_rows_path.read_text()))
            srv_diags[proto] = json.loads(diag_path.read_text())
            continue

        sock_path = Path(f"/tmp/d12_p2r120_{args.model}_h{args.exec_horizon}_{proto}_{os.getpid()}.sock")
        srv_log = out_dir / f"server_{proto}.log"
        srv_proc = _launch_server(args, proto, sock_path, diag_path, srv_log)
        try:
            worker_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                str(Path(__file__).resolve()),
                "--role",
                "replay120_worker",
                "--model",
                args.model,
                "--benchmark",
                "combination",
                "--seed",
                str(args.seed),
                "--prompt-mode",
                proto,
                "--socket",
                str(sock_path),
                "--exec-horizon",
                str(args.exec_horizon),
                "--egl-id",
                str(args.egl_id),
                "--workers",
                str(args.workers),
                "--out-dir",
                str(out_dir),
            ]
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["MUJOCO_GL"] = "egl"
            env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
            env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
            env["PYOPENGL_PLATFORM"] = "egl"
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            subprocess.run(worker_cmd, cwd=str(REPO_ROOT), env=env, check=True)
        finally:
            _stop_server(srv_proc, sock_path)

        all_rows.extend(json.loads(proto_rows_path.read_text()))
        if diag_path.is_file():
            srv_diags[proto] = json.loads(diag_path.read_text())

    all_rows.sort(key=lambda r: (r["prompt_mode"], r["task_idx"], r["layout"]))
    _atomic_write_json(all_rows, out_dir / "episodes_all.json")
    summary = summarize_replay120(args.model, args.exec_horizon, all_rows, srv_diags)
    _atomic_write_json(summary, summary_path)

    wb = summary["wp_breakdown_refined"]
    sm = summary["smoothness_and_jitter"]
    rk = summary["release_kinematics_grasped"]
    print(
        f"[D12 Phase2 Replay120 DONE | {args.model} H={args.exec_horizon}] "
        f"SR={summary['sr_pct']}% cSR={summary['csr_official_pct']}% "
        f"BiB={summary['bib_sr_pct']}% NonBiB={summary['nonbib_sr_pct']}% | "
        f"wt={wb['wrong_target_approach']['count']} off={wb['near_goal_offset']['count']} "
        f"relcol={wb['release_or_collision_fail']['count']} loc_exec={summary['local_exec_count']} | "
        f"relXY={rk['d_goal_rel_xy_cm_mean']:.2f}cm relZ={rk['z_excess_rel_cm_mean']:.2f}cm "
        f"vz={rk['bowl_descent_vz_cms_mean']:.2f}cm/s | "
        f"bnd_jump={sm['boundary_pos3_jump']:.4f} ({sm['boundary_over_intra_ratio']:.2f}x) "
        f"grip_flips={sm['grip_flips_total_mean']:.2f} replans={summary['compute_overhead']['mean_replans']:.1f}",
        flush=True,
    )


def run_replay120_worker(args: argparse.Namespace) -> None:
    tasks = get_combo_test_tasks()
    layouts = STRATIFIED_DEFAULT_LAYOUTS if args.prompt_mode == "default" else STRATIFIED_SHIFTED_LAYOUTS
    jobs = [
        (ti, task, list(layouts), args.prompt_mode, str(args.socket), MAX_STEPS, 2000, int(args.exec_horizon), int(args.egl_id))
        for ti, task in enumerate(tasks)
    ]
    ctx = multiprocessing.get_context("spawn")
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(jobs)), mp_context=ctx) as ex:
        for res in ex.map(_run_replay120_shard, jobs):
            rows.extend(res)
    rows.sort(key=lambda r: (r["task_idx"], r["layout"]))
    _atomic_write_json(rows, Path(args.out_dir) / f"episodes_{args.prompt_mode}.json")


def run_full1000(args: argparse.Namespace) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    eval_root = (
        Path(args.out_dir)
        if args.out_dir is not None
        else D12_PHASE2_DIR / "full1000" / f"h{args.exec_horizon}" / args.model / args.benchmark / f"seed{args.seed}"
    )
    for proto in args.protocols:
        out_dir = eval_root / proto
        if (
            (out_dir / "test_summary.json").is_file()
            and (out_dir / "server_diagnostics.json").is_file()
            and not args.overwrite
        ):
            print(f"[D12 Phase2 Full1000] Skipping completed {args.model}/{args.benchmark}/s{args.seed}/H{args.exec_horizon}/{proto}", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        sock_path = Path(f"/tmp/d12_p2f_{args.model}_{args.benchmark}_s{args.seed}_h{args.exec_horizon}_{proto}_{os.getpid()}.sock")
        diag_path = out_dir / "server_diagnostics.json"
        srv_log = out_dir / "server.log"
        srv_proc = _launch_server(args, proto, sock_path, diag_path, srv_log)
        try:
            if args.benchmark == "combination":
                nq = 50 if proto in ("default", "shifted") else 20
                seed_base = 2000
            else:
                nq = 20 if proto == "no_demo" else 50
                seed_base = 1000
            eval_env = os.environ.copy()
            eval_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
            eval_env["CUDA_VISIBLE_DEVICES"] = ""
            eval_env["MUJOCO_GL"] = "egl"
            eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
            eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
            eval_env["PYOPENGL_PLATFORM"] = "egl"
            eval_env["OMP_NUM_THREADS"] = "1"
            eval_env["OPENBLAS_NUM_THREADS"] = "1"
            eval_env["MKL_NUM_THREADS"] = "1"
            eval_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                "-m",
                "exp_d.d5_2.eval_workers",
                "--benchmark",
                args.benchmark,
                "--socket",
                str(sock_path),
                "--output",
                str(out_dir),
                "--prompt-mode",
                proto,
                "--exec-horizon",
                str(args.exec_horizon),
                "--tag",
                args.model,
                "--seed",
                str(args.seed),
                "--checkpoint",
                str(args.checkpoint),
                "--n-queries",
                str(nq),
                "--seed-base",
                str(seed_base),
                "--workers",
                str(args.workers),
                "--shard-size",
                str(args.shard_size),
                "--egl-id",
                str(args.egl_id),
            ]
            subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=eval_env, check=True)
        finally:
            _stop_server(srv_proc, sock_path)


# ---------------------------------------------------------------------------
# Statistical Analysis & Automatic Triage
# ---------------------------------------------------------------------------

def _paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 1202) -> Dict[str, Any]:
    assert len(a) == len(b)
    n = len(a)
    diff = float((a.mean() - b.mean()) * 100.0)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    p_mcn = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_boot = (a[idx].mean(axis=1) - b[idx].mean(axis=1)) * 100.0
    ci = [round(float(np.percentile(d_boot, 2.5)), 2), round(float(np.percentile(d_boot, 97.5)), 2)]
    return {"diff_pp": round(diff, 2), "ci95_pp": ci, "n10": n10, "n01": n01, "mcnemar_p": round(p_mcn, 6)}


def _paired_bootstrap_interaction(
    r_h: np.ndarray, r_12: np.ndarray, l_h: np.ndarray, l_12: np.ndarray, n_boot: int = 10000, seed: int = 1203
) -> Dict[str, Any]:
    """I_reuse = (SR_Reuse(H) - SR_Reuse(12)) - (SR_LAM(H) - SR_LAM(12))."""
    d_r = r_h - r_12
    d_l = l_h - l_12
    inter = d_r - d_l
    val = float(inter.mean() * 100.0)
    rng = np.random.default_rng(seed)
    n = len(inter)
    idx = rng.integers(0, n, size=(n_boot, n))
    ib = inter[idx].mean(axis=1) * 100.0
    ci = [round(float(np.percentile(ib, 2.5)), 2), round(float(np.percentile(ib, 97.5)), 2)]
    p_two = float(2.0 * min(np.mean(ib <= 0.0), np.mean(ib >= 0.0)))
    return {
        "delta_reuse_pp": round(float(d_r.mean() * 100.0), 2),
        "delta_lam_pp": round(float(d_l.mean() * 100.0), 2),
        "I_reuse_pp": round(val, 2),
        "ci95_pp": ci,
        "boot_p": round(min(1.0, p_two), 5),
    }


def analyze_replay120() -> Dict[str, Any]:
    models = ("raw_125hz", "lam_base", "d3_cell_reuse", "d11_indep")
    horizons = (12, 6, 4, 2)
    summaries: Dict[str, Dict[int, Any]] = {}
    succ_vecs: Dict[Tuple[str, int], np.ndarray] = {}

    for m in models:
        summaries[m] = {}
        for h in horizons:
            d = D12_PHASE2_DIR / "replay120" / f"h{h}" / m / "seed42"
            sp = d / "replay120_summary.json"
            ep = d / "episodes_all.json"
            if sp.is_file() and ep.is_file():
                summaries[m][h] = json.loads(sp.read_text())
                rows = json.loads(ep.read_text())
                rows.sort(key=lambda r: (r["prompt_mode"], r["task_idx"], r["layout"]))
                succ_vecs[(m, h)] = np.array([1 if r["success"] else 0 for r in rows], dtype=np.int64)

    paired_vs_h12: Dict[str, Any] = {}
    interactions: Dict[str, Any] = {}
    triage_flags = {"any_core_gain_ge_2pp": False, "any_core_loc_exec_drop_ge_10pct": False, "h4_beats_h6_smooth": False}

    for h in (6, 4, 2):
        for m in models:
            if (m, h) in succ_vecs and (m, 12) in succ_vecs:
                st = _paired_bootstrap_diff(succ_vecs[(m, h)], succ_vecs[(m, 12)])
                loc_12 = summaries[m][12]["local_exec_count"]
                loc_h = summaries[m][h]["local_exec_count"]
                loc_rel_drop = (loc_12 - loc_h) / max(loc_12, 1) * 100.0
                st["loc_exec_12"] = loc_12
                st["loc_exec_h"] = loc_h
                st["loc_exec_rel_drop_pct"] = round(loc_rel_drop, 2)
                paired_vs_h12[f"{m}_h{h}_vs_h12"] = st
                if m in ("lam_base", "d3_cell_reuse", "d11_indep") and h in (6, 4):
                    if st["diff_pp"] >= 2.0:
                        triage_flags["any_core_gain_ge_2pp"] = True
                    if loc_rel_drop >= 10.0:
                        triage_flags["any_core_loc_exec_drop_ge_10pct"] = True

        for r_m in ("d3_cell_reuse", "d11_indep"):
            if (r_m, h) in succ_vecs and (r_m, 12) in succ_vecs and ("lam_base", h) in succ_vecs and ("lam_base", 12) in succ_vecs:
                interactions[f"{r_m}_minus_lam_h{h}"] = _paired_bootstrap_interaction(
                    succ_vecs[(r_m, h)], succ_vecs[(r_m, 12)], succ_vecs[("lam_base", h)], succ_vecs[("lam_base", 12)]
                )
            if (r_m, h) in succ_vecs and (r_m, 12) in succ_vecs and ("raw_125hz", h) in succ_vecs and ("raw_125hz", 12) in succ_vecs:
                interactions[f"{r_m}_minus_raw_h{h}"] = _paired_bootstrap_interaction(
                    succ_vecs[(r_m, h)], succ_vecs[(r_m, 12)], succ_vecs[("raw_125hz", h)], succ_vecs[("raw_125hz", 12)]
                )

    # Check if H=4 beats H=6 across core models with healthy continuity
    h4_diffs = []
    for m in ("lam_base", "d3_cell_reuse", "d11_indep"):
        if (m, 4) in succ_vecs and (m, 6) in succ_vecs:
            h4_diffs.append(float((succ_vecs[(m, 4)].mean() - succ_vecs[(m, 6)].mean()) * 100.0))
    if h4_diffs and float(np.mean(h4_diffs)) > 0.5:
        triage_flags["h4_beats_h6_smooth"] = True

    out = {
        "summaries": summaries,
        "paired_vs_h12": paired_vs_h12,
        "interactions": interactions,
        "triage_flags": triage_flags,
    }
    _atomic_write_json(out, D12_PHASE2_DIR / "replay120_analysis.json")
    print(json.dumps({"paired_vs_h12": paired_vs_h12, "interactions": interactions, "triage_flags": triage_flags}, indent=2), flush=True)
    return out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("server", "replay120", "replay120_worker", "full1000", "analyze"))
    p.add_argument("--model", type=str, default="d3_cell_reuse", choices=ALL_MODELS)
    p.add_argument("--benchmark", type=str, default="combination", choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exec-horizon", type=int, default=12)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--protocols", nargs="+", default=["default", "shifted"])
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "analyze":
        analyze_replay120()
        return

    spec = MODEL_SPECS[args.model]
    if args.checkpoint is None:
        args.checkpoint = phase1_policy_ckpt(args.model, args.benchmark, args.seed)
    if args.model != "raw_125hz":
        if args.encoder_ckpt is None:
            args.encoder_ckpt = Path(spec["encoder_ckpt"])
        if args.chunk_cache is None and spec["chunk_cache"] is not None:
            args.chunk_cache = Path(spec["chunk_cache"])

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.model == "raw_125hz":
            engine = PureDino125HzBatchedEngine(
                benchmark=args.benchmark,
                variant=args.model,
                checkpoint=args.checkpoint,
                prompt_mode=args.prompt_mode,
                device=dev,
                diag_out_path=args.diag_out,
            )
        else:
            engine = D3FrozenBatchedEngine(
                benchmark=args.benchmark,
                variant=args.model,
                checkpoint=args.checkpoint,
                encoder_ckpt=args.encoder_ckpt,
                prompt_mode=args.prompt_mode,
                device=dev,
                chunk_cache_path=args.chunk_cache,
                diag_out_path=args.diag_out,
            )
        server = E21UnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)

        def _handle_term(signum, frame):
            engine.write_diagnostics()
            sys.exit(0)

        signal.signal(signal.SIGTERM, _handle_term)
        signal.signal(signal.SIGINT, _handle_term)
        try:
            server.serve_forever()
        finally:
            engine.write_diagnostics()
    elif args.role == "replay120":
        run_replay120(args)
    elif args.role == "replay120_worker":
        run_replay120_worker(args)
    elif args.role == "full1000":
        run_full1000(args)


if __name__ == "__main__":
    main()
