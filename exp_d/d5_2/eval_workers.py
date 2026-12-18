#!/usr/bin/env python3
"""Parallel MuJoCo Closed-Loop Evaluators for D5.2 with Configurable `EXEC_HORIZON` (`4, 8, 12`).

Strictly preserves 100% of the official LIBERO-Gen Combination (`e30.eval_combination_cl`) and
Goal Chain (`e20/e21.eval_closed_loop`) evaluation protocols:
  - Identical BDDL, `.pruned_init` states, `env.seed(7)`, `WARMUP_STEPS=12`, `MAX_STEPS=550`,
    `QUERY_HISTORY=2`, `seed_base` (`2000` Combo / `1000` Chain), `step_seed` formula,
    demo pairings (`default`, `shifted`, `counterfactual`, `no_demo`), physical goal predicates,
    and mutually-exclusive failure taxonomies.
  - ONLY difference: executes `chunk[:exec_horizon]` (first `H` of the 12-action socket reply,
    which itself is the first 12 of `ACTION_HORIZON=16` predicted steps) and logs `replans` and
    `exec_horizon` per episode for inference frequency & latency accounting.
  - When `--exec-horizon 12`, execution is 100% bit-for-bit identical to the official harnesses.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import socket
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.eval_libero_chain import (
    CHAIN_BDDL_DIR,
    CHAIN_INIT_DIR,
    CHAIN_SPLIT,
    DEFAULT_PROMPT_SLOTS,
    EXEC_HORIZON as DEFAULT_EXEC_HORIZON,
    MAX_STEPS,
    N_QUERIES,
    OPEN_GRIPPER,
    WARMUP_STEPS,
    _atomic_write_json,
    get_chain_tasks,
)
from e20.eval_closed_loop import _get_movable_obj_positions, _query_e20_server
from e30 import COMBO_BDDL_DIR, COMBO_INIT_DIR, get_combo_test_tasks
from e30.eval_combination_cl import _get_bowl_positions, _query_server as _query_combo_server
from e30.eval_probes import _categorize_combo_task


def _run_combo_shard_d52(
    args_tuple: Tuple[int, str, List[str], List[int], str, str, str, int, int, int, Any],
) -> List[Dict[str, Any]]:
    (
        task_idx,
        task,
        _all_tasks,
        layouts,
        prompt_mode,
        sock_path,
        out_dir_str,
        max_steps,
        seed_base,
        exec_horizon,
        egl_id,
    ) = args_tuple
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    out_dir = Path(out_dir_str)
    bddl = COMBO_BDDL_DIR / f"{task}.bddl"
    init_file = COMBO_INIT_DIR / f"{task}.pruned_init"
    states = torch.load(str(init_file), weights_only=False, map_location="cpu")

    rows: List[Dict[str, Any]] = []
    todo: List[int] = []
    for qi in layouts:
        rpath = out_dir / task / f"layout_{qi:02d}" / "result.json"
        if rpath.is_file():
            rows.append(json.loads(rpath.read_text()))
        else:
            todo.append(qi)
    if not todo:
        return rows

    parsed = robosuite_parse_problem(str(bddl))
    goal_preds = parsed["goal_state"]
    target_bowl = "akita_black_bowl_1"
    for p in goal_preds:
        if len(p) >= 2 and "akita_black_bowl" in str(p[1]):
            target_bowl = str(p[1])
            break
    other_bowl = "akita_black_bowl_2" if target_bowl == "akita_black_bowl_1" else "akita_black_bowl_1"

    env = ControlEnv(
        str(bddl),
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
    try:
        if hasattr(env.env, "visualize"):
            env.env.visualize({"robots": True, "env": False, "grippers": False})

        for qi in todo:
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

            init_bowls = _get_bowl_positions(env)
            max_disp = {k: 0.0 for k in init_bowls}
            steps = 0
            replan_idx = 0
            succ = bool(env.check_success())
            max_w_list: List[float] = []

            while not succ and steps < max_steps:
                step_seed = ((seed_base * 100_000) + (task_idx * 5_000) + (qi * 100) + replan_idx) & 0x7FFFFFFF
                override_slot = -2 if prompt_mode == "no_demo" else -1
                chunk, _, max_w = _query_combo_server(sock, task_idx, donor_key, step_seed, override_slot, history)
                max_w_list.append(max_w)
                replan_idx += 1

                for a in chunk[:exec_horizon]:
                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1
                    succ = bool(env.check_success())
                    if succ or steps >= max_steps:
                        break

                cur_bowls = _get_bowl_positions(env)
                for k, p0 in init_bowls.items():
                    if k in cur_bowls:
                        d = float(np.linalg.norm(cur_bowls[k] - p0))
                        if d > max_disp[k]:
                            max_disp[k] = d

            t_disp = max_disp.get(target_bowl, 0.0)
            o_disp = max_disp.get(other_bowl, 0.0)
            if succ:
                ftype = "success"
            elif o_disp > 0.05 and o_disp > t_disp * 1.25:
                ftype = "wrong_bowl_grasped"
            elif t_disp > 0.05:
                ftype = "grasped_wrong_place_or_drop"
            else:
                ftype = "never_grasped_approach_fail"

            row = {
                "task": task,
                "category": _categorize_combo_task(task),
                "layout": int(qi),
                "prompt_mode": prompt_mode,
                "donor_slot": int(donor_key),
                "exec_horizon": int(exec_horizon),
                "success": bool(succ),
                "steps": int(steps),
                "replans": int(replan_idx),
                "target_bowl_disp": round(t_disp, 4),
                "other_bowl_disp": round(o_disp, 4),
                "mean_max_w": round(float(np.mean(max_w_list)) if max_w_list else 0.0, 4),
                "failure_type": ftype,
                "wall_sec": round(time.monotonic() - t0, 2),
            }
            rpath = out_dir / task / f"layout_{qi:02d}" / "result.json"
            _atomic_write_json(row, rpath)
            rows.append(row)
    finally:
        sock.close()
        env.close()
    return rows


def _run_chain_shard_d52(
    args_tuple: Tuple[int, str, List[str], List[int], str, str, str, int, int, int, Any],
) -> List[Dict[str, Any]]:
    (
        task_idx,
        task,
        all_tasks,
        layouts,
        prompt_mode,
        sock_path,
        out_dir_str,
        max_steps,
        seed_base,
        exec_horizon,
        egl_id,
    ) = args_tuple
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    torch.set_num_threads(1)
    from libero.libero.envs.env_wrapper import ControlEnv
    from libero.libero.envs.bddl_utils import robosuite_parse_problem

    out_dir = Path(out_dir_str)
    bddl = CHAIN_BDDL_DIR / f"{task}.bddl"
    init_file = CHAIN_INIT_DIR / f"{task}.pruned_init"
    states = torch.load(str(init_file), weights_only=False, map_location="cpu")

    rows: List[Dict[str, Any]] = []
    todo: List[int] = []
    for qi in layouts:
        rpath = out_dir / task / f"layout_{qi:02d}" / "result.json"
        if rpath.is_file():
            rows.append(json.loads(rpath.read_text()))
        else:
            todo.append(qi)
    if not todo:
        return rows

    all_goals = [
        robosuite_parse_problem(str(CHAIN_BDDL_DIR / f"{t}.bddl"))["goal_state"]
        for t in all_tasks
    ]
    n_tasks = len(all_tasks)
    demo_task_idx = (task_idx + 1) % n_tasks if prompt_mode == "counterfactual" else task_idx
    demo_task_name = all_tasks[demo_task_idx]
    orig_preds = all_goals[task_idx]
    demo_preds = all_goals[demo_task_idx]

    env = ControlEnv(
        str(bddl),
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
    try:
        if not env.robots[0].controller.use_delta:
            raise RuntimeError("Expected delta OSC_POSE controller")
        if hasattr(env.env, "visualize"):
            env.env.visualize({"robots": True, "env": False, "grippers": False})

        for qi in todo:
            t0 = time.monotonic()
            if prompt_mode == "shifted":
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = f"demo_{10 + donor_key}"
            elif prompt_mode == "counterfactual":
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = f"{demo_task_name}/demo_{donor_key}"
            elif prompt_mode == "no_demo":
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = "no_demo_null"
            else:
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = f"demo_{donor_key}"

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

            init_obj_pos = _get_movable_obj_positions(env)
            max_obj_disp = 0.0

            steps = 0
            replan_idx = 0
            step1_ever = False
            step2_ever = False
            step1_final = False
            step2_final = False
            orig_task_ever_ok = False
            demo_task_ok = False
            wrong_task_idx = -1
            max_w_list: List[float] = []

            def _eval_pred_pair(preds: List[Any]) -> Tuple[bool, bool, bool]:
                p0 = bool(env.env._eval_predicate(preds[0]))
                p1 = bool(env.env._eval_predicate(preds[1])) if len(preds) > 1 else True
                return p0, p1, (p0 and p1)

            p0, p1, demo_task_ok = _eval_pred_pair(demo_preds)
            _, _, orig_ok_now = _eval_pred_pair(orig_preds)
            orig_task_ever_ok = orig_task_ever_ok or orig_ok_now
            step1_ever = step1_ever or p0
            step2_ever = step2_ever or p1
            step1_final, step2_final = p0, p1

            while not demo_task_ok and steps < max_steps:
                step_seed = (
                    (seed_base * 10_000_000)
                    + (task_idx * 100_000)
                    + (qi * 100)
                    + replan_idx
                )
                override_slot = -2 if prompt_mode == "no_demo" else -1
                chunk, _arg_slot, max_w = _query_e20_server(
                    sock, task_idx, donor_key, step_seed, override_slot, history
                )
                max_w_list.append(max_w)
                replan_idx += 1

                for a in chunk[:exec_horizon]:
                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1

                    p0, p1, demo_task_ok = _eval_pred_pair(demo_preds)
                    step1_ever = step1_ever or p0
                    step2_ever = step2_ever or p1
                    step1_final, step2_final = p0, p1

                    if prompt_mode == "counterfactual":
                        _, _, orig_ok_now = _eval_pred_pair(orig_preds)
                        orig_task_ever_ok = orig_task_ever_ok or orig_ok_now
                    else:
                        orig_task_ever_ok = demo_task_ok

                    if demo_task_ok or steps >= max_steps:
                        break

                cur_obj_pos = _get_movable_obj_positions(env)
                disp = float(np.max(np.linalg.norm(cur_obj_pos - init_obj_pos, axis=-1)))
                if disp > max_obj_disp:
                    max_obj_disp = disp

            if not demo_task_ok:
                for other_i in range(n_tasks):
                    if other_i == demo_task_idx:
                        continue
                    _, _, other_ok = _eval_pred_pair(all_goals[other_i])
                    if other_ok:
                        wrong_task_idx = other_i
                        break

            if demo_task_ok:
                failure_type = "success"
            elif wrong_task_idx >= 0:
                failure_type = "wrong_task_executed"
            elif step1_final:
                failure_type = "step1_only_timeout"
            elif step1_ever:
                failure_type = "step1_regressed"
            elif max_obj_disp >= 0.03:
                failure_type = "grasped_no_subgoal"
            else:
                failure_type = "never_grasped_or_approach_fail"

            rec = {
                "name": f"{task}/layout_{qi:02d}/result",
                "task": task,
                "demo_task": demo_task_name,
                "layout": int(qi),
                "donor": donor_label,
                "prompt_mode": prompt_mode,
                "exec_horizon": int(exec_horizon),
                "diagnostic_only": False,
                "success": bool(demo_task_ok if prompt_mode != "counterfactual" else orig_task_ever_ok),
                "demo_following_success": bool(demo_task_ok),
                "orig_task_success": bool(orig_task_ever_ok),
                "step1_ever": bool(step1_ever),
                "step1_final": bool(step1_final),
                "step2_ever": bool(step2_ever),
                "wrong_task_idx": int(wrong_task_idx),
                "max_obj_disp_m": round(max_obj_disp, 4),
                "failure_type": failure_type,
                "mean_max_w": round(float(np.mean(max_w_list)) if max_w_list else 0.0, 4),
                "steps": int(steps),
                "replans": int(replan_idx),
                "wall_seconds": round(time.monotonic() - t0, 2),
                "init_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
            }
            _atomic_write_json(rec, out_dir / task / f"layout_{qi:02d}" / "result.json")
            rows.append(rec)
    finally:
        sock.close()
        env.close()
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--prompt-mode",
        type=str,
        required=True,
        choices=("default", "shifted", "counterfactual", "no_demo"),
    )
    p.add_argument("--exec-horizon", type=int, default=DEFAULT_EXEC_HORIZON)
    p.add_argument("--tag", type=str, default="d5_2")
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-queries", type=int, default=N_QUERIES)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--seed-base", type=int, default=None)
    p.add_argument("--egl-id", type=int, default=None)
    args = p.parse_args()

    assert 1 <= int(args.exec_horizon) <= 12, f"exec_horizon must be in [1, 12], got {args.exec_horizon}"
    seed_base = (
        int(args.seed_base)
        if args.seed_base is not None
        else (2000 if args.benchmark == "combination" else 1000)
    )

    t_start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = get_combo_test_tasks() if args.benchmark == "combination" else get_chain_tasks()

    shard_sz = max(1, int(args.shard_size))
    if args.n_queries <= shard_sz and args.workers >= 10:
        shard_sz = max(1, (args.n_queries + 1) // 2)

    jobs = []
    for ti, task in enumerate(tasks):
        layouts = list(range(args.n_queries))
        for lo in range(0, len(layouts), shard_sz):
            jobs.append(
                (
                    ti,
                    task,
                    tasks,
                    layouts[lo : lo + shard_sz],
                    args.prompt_mode,
                    str(args.socket),
                    str(args.output),
                    int(args.max_steps),
                    seed_base,
                    int(args.exec_horizon),
                    args.egl_id,
                )
            )

    worker_fn = _run_combo_shard_d52 if args.benchmark == "combination" else _run_chain_shard_d52
    ctx = multiprocessing.get_context("spawn")
    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
        for res in ex.map(worker_fn, jobs):
            all_rows.extend(res)

    all_rows.sort(key=lambda r: (r["task"], r["layout"]))
    if all_rows:
        with open(args.output / "rollout_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    n_total = len(all_rows)
    fail_counts = dict(Counter(r["failure_type"] for r in all_rows))
    mean_steps = float(np.mean([r["steps"] for r in all_rows])) if all_rows else 0.0
    mean_replans = float(np.mean([r["replans"] for r in all_rows])) if all_rows else 0.0
    total_replans = int(sum(r["replans"] for r in all_rows))

    if args.benchmark == "combination":
        n_succ = sum(1 for r in all_rows if r["success"])
        per_task: Dict[str, Any] = {}
        task_srs: List[float] = []
        for task in tasks:
            tr = [r for r in all_rows if r["task"] == task]
            if not tr:
                continue
            sr = sum(1 for r in tr if r["success"]) / len(tr)
            task_srs.append(sr)
            per_task[task] = {
                "category": _categorize_combo_task(task),
                "trials": len(tr),
                "successes": sum(1 for r in tr if r["success"]),
                "success_rate": sr,
                "failure_types": dict(Counter(r["failure_type"] for r in tr)),
            }
        by_cat: Dict[str, Any] = {}
        for cat in sorted({_categorize_combo_task(t) for t in tasks}):
            cr = [r for r in all_rows if r["category"] == cat]
            by_cat[cat] = {
                "trials": len(cr),
                "successes": sum(1 for r in cr if r["success"]),
                "success_rate": sum(1 for r in cr if r["success"]) / max(len(cr), 1),
            }
        summary = {
            "benchmark": "libero_gen_spatial_combination",
            "cell": args.tag,
            "seed": int(args.seed),
            "checkpoint": str(args.checkpoint),
            "prompt_mode": args.prompt_mode,
            "exec_horizon": int(args.exec_horizon),
            "trials": n_total,
            "successes": n_succ,
            "success_rate": n_succ / max(n_total, 1),
            "macro_task_sr": float(np.mean(task_srs)) if task_srs else 0.0,
            "mean_max_w": float(np.mean([r["mean_max_w"] for r in all_rows])) if all_rows else 0.0,
            "mean_steps": round(mean_steps, 2),
            "mean_replans": round(mean_replans, 2),
            "total_replans": total_replans,
            "failure_types": fail_counts,
            "by_category": by_cat,
            "per_task": per_task,
            "wall_seconds": round(time.monotonic() - t_start, 1),
        }
        _atomic_write_json(summary, args.output / "test_summary.json")
        print(
            f"[D5.2 Combo DONE] {args.tag} H={args.exec_horizon} [{args.prompt_mode}]: "
            f"SR={n_succ}/{n_total} ({100*summary['success_rate']:.2f}%), "
            f"replans={mean_replans:.1f}/ep, fails={fail_counts}, wall={summary['wall_seconds']}s",
            flush=True,
        )
    else:
        n_dfr = sum(1 for r in all_rows if r["demo_following_success"])
        n_orig = sum(1 for r in all_rows if r["orig_task_success"])
        n_step1_ever = sum(1 for r in all_rows if r["step1_ever"])
        n_step1_final = sum(1 for r in all_rows if r["step1_final"])
        per_task = {}
        for task in tasks:
            tr = [r for r in all_rows if r["task"] == task]
            if not tr:
                continue
            per_task[task] = {
                "trials": len(tr),
                "demo_following_successes": sum(1 for r in tr if r["demo_following_success"]),
                "demo_following_rate": sum(1 for r in tr if r["demo_following_success"]) / len(tr),
                "orig_task_successes": sum(1 for r in tr if r["orig_task_success"]),
                "orig_task_rate": sum(1 for r in tr if r["orig_task_success"]) / len(tr),
                "step1_ever_rate": sum(1 for r in tr if r["step1_ever"]) / len(tr),
                "failure_types": dict(Counter(r["failure_type"] for r in tr)),
            }
        summary = {
            "arch_key": args.tag,
            "model_key": args.tag,
            "seed": int(args.seed),
            "checkpoint": str(args.checkpoint),
            "split": CHAIN_SPLIT,
            "prompt_mode": args.prompt_mode,
            "exec_horizon": int(args.exec_horizon),
            "trials": n_total,
            "successes": n_dfr if args.prompt_mode != "counterfactual" else n_orig,
            "success_rate": (n_dfr if args.prompt_mode != "counterfactual" else n_orig) / max(n_total, 1),
            "demo_following_successes": n_dfr,
            "demo_following_rate": n_dfr / max(n_total, 1),
            "orig_task_successes": n_orig,
            "orig_task_rate": n_orig / max(n_total, 1),
            "step1_ever_rate": n_step1_ever / max(n_total, 1),
            "step1_final_rate": n_step1_final / max(n_total, 1),
            "mean_max_w": float(np.mean([r["mean_max_w"] for r in all_rows])) if all_rows else 0.0,
            "mean_steps": round(mean_steps, 2),
            "mean_replans": round(mean_replans, 2),
            "total_replans": total_replans,
            "failure_types": fail_counts,
            "wall_seconds": round(time.monotonic() - t_start, 1),
            "per_task": per_task,
        }
        _atomic_write_json(summary, args.output / "test_summary.json")
        print(
            f"[D5.2 Chain DONE] {args.tag} H={args.exec_horizon} [{args.prompt_mode}]: "
            f"DFR={n_dfr}/{n_total} ({100*summary['demo_following_rate']:.2f}%), "
            f"OrigSR={n_orig}/{n_total} ({100*summary['orig_task_rate']:.2f}%), "
            f"replans={mean_replans:.1f}/ep, fails={fail_counts}, wall={summary['wall_seconds']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
