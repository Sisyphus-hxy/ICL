"""E20 Parallel Closed-Loop LIBERO-Gen Goal Chain Evaluator with Failure-Type & Counterfactual Analysis.

Evaluates any trained `E20ICLPolicy` via `e20/policy_server.py` across:
  - `default`        (500 trials = 10 tasks × 50 layouts, Correct Demo `demo_0..9`)
  - `shifted`        (500 paired trials, Disjoint Correct Demo `demo_10..19`)
  - `oracle_gt`      (331 paired trials across 9 tasks, OOD-kinematics expert Demo)
  - `counterfactual` (500 paired trials: Task A exact init `s_0` + Demo of Task B=(A+1)%10 ->
                      measures BOTH `demo_following_success` [Goal B] AND `wrong_demo_orig_success` [Goal A]!)
  - `no_demo`        (500 paired trials: Task A exact init `s_0` + null Demo latent -> pure scene prior!)
  - `oracle_align_oracle_gt` (DIAGNOSTIC ONLY: closed-loop MuJoCo state-matched Oracle Temporal Alignment
                              slot `i*` on `oracle_gt`; NEVER counted in official ICL scores!)

Every rollout records exact physical subgoal progress & mutually-exclusive `failure_type`:
  `success`, `step1_only_timeout`, `step1_regressed`, `wrong_task_executed`,
  `grasped_no_subgoal`, `never_grasped_or_approach_fail`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import os
import socket
import struct
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

from e5.eval_libero_chain import (
    CHAIN_BDDL_DIR,
    CHAIN_INIT_DIR,
    CHAIN_SPLIT,
    DEFAULT_PROMPT_SLOTS,
    EXEC_HORIZON,
    MAX_STEPS,
    N_QUERIES,
    OPEN_GRIPPER,
    WARMUP_STEPS,
    _atomic_write_json,
    get_chain_tasks,
)
from e7.policy_server import ORACLE_GT_EXPERTS_DIR

from . import BEHAVIOR_STRIDE
from .policy_server import (
    REQ_HEADER_FMT,
    RESP_ACT_BYTES,
    RESP_TOTAL_BYTES,
    _recv_exact,
)


def _query_e20_server(
    sock: socket.socket,
    task_idx: int,
    donor_key: int,
    step_seed: int,
    override_slot: int,
    history: List[Dict[str, np.ndarray]],
) -> Tuple[np.ndarray, float, float]:
    """Send 2-step dual-camera RGB history `[t-1, t]` ONLY (zero proprio, zero future)."""
    rgb = np.stack(
        [
            np.stack([history[0]["agentview_image"], history[0]["robot0_eye_in_hand_image"]], axis=0),
            np.stack([history[1]["agentview_image"], history[1]["robot0_eye_in_hand_image"]], axis=0),
        ],
        axis=0,
    ).astype(np.uint8, copy=False)
    hdr = struct.pack(REQ_HEADER_FMT, int(task_idx), int(donor_key), int(step_seed), int(override_slot))
    sock.sendall(hdr + np.ascontiguousarray(rgb).tobytes())
    raw = _recv_exact(sock, RESP_TOTAL_BYTES)
    actions = np.frombuffer(raw[:RESP_ACT_BYTES], dtype=np.float32).reshape(EXEC_HORIZON, 7).copy()
    diag = np.frombuffer(raw[RESP_ACT_BYTES:], dtype=np.float32)
    return actions, float(diag[0]), float(diag[1])


def _get_movable_obj_positions(env: Any) -> np.ndarray:
    """Return `(K, 3)` world positions of key manipulable objects for grasp/displacement diagnostics."""
    names = ("akita_black_bowl_1", "plate_1", "cream_cheese_1", "wine_bottle_1")
    pts = []
    sim = env.env.sim
    for name in names:
        try:
            bid = sim.model.body_name2id(f"{name}_main")
            pts.append(sim.data.body_xpos[bid].copy())
        except Exception:
            try:
                bid = sim.model.body_name2id(name)
                pts.append(sim.data.body_xpos[bid].copy())
            except Exception:
                pass
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((1, 3), dtype=np.float64)


def _load_oracle_demo_anchor_qpos(task: str, qi: int) -> Optional[np.ndarray]:
    h5_path = ORACLE_GT_EXPERTS_DIR / task / f"query_{qi:02d}" / "demo.hdf5"
    if not h5_path.is_file():
        return None
    with h5py.File(h5_path, "r") as f:
        states = f["data/demo_0/states"][:]  # (T, 79): [time, qpos(39), qvel(39)]
    T = len(states)
    anc = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
    # Use qpos slice (robot joints + object positions/quats), exclude sim time at col 0
    return states[anc, 1:40].astype(np.float64)


def _run_shard(
    job: Tuple[int, str, List[str], List[int], str, str, str, int, int, Optional[int]]
) -> List[Dict[str, Any]]:
    (
        task_idx,
        task,
        all_tasks,
        layouts,
        prompt_mode,
        sock_path,
        out_dir_s,
        max_steps,
        seed_base,
        egl_id,
    ) = job
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    torch.set_num_threads(1)

    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from libero.libero.envs.env_wrapper import ControlEnv

    out_dir = Path(out_dir_s)
    bddl = CHAIN_BDDL_DIR / f"{task}.bddl"
    init_file = CHAIN_INIT_DIR / f"{task}.pruned_init"
    states = torch.load(str(init_file), weights_only=False, map_location="cpu")

    # Resume already-finished layouts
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

    # Parse all 10 task goal predicates once (all 10 tasks share the exact same world & objects!)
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
            if prompt_mode in ("oracle_gt", "oracle_align_oracle_gt", "oracle_time_oracle_gt"):
                donor_key = qi
                donor_label = f"oracle_gt/query_{qi:02d}"
            elif prompt_mode == "shifted":
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = f"demo_{10 + donor_key}"
            elif prompt_mode == "counterfactual":
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = f"{demo_task_name}/demo_{donor_key}"
            elif prompt_mode == "no_demo":
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = "no_demo_null"
            else:  # default
                donor_key = qi % DEFAULT_PROMPT_SLOTS
                donor_label = f"demo_{donor_key}"

            oracle_qpos = (
                _load_oracle_demo_anchor_qpos(task, qi)
                if prompt_mode == "oracle_align_oracle_gt"
                else None
            )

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
            slot_list: List[int] = []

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
                if prompt_mode == "no_demo":
                    override_slot = -2
                elif prompt_mode == "oracle_time_oracle_gt":
                    override_slot = int(replan_idx)
                elif prompt_mode == "oracle_align_oracle_gt" and oracle_qpos is not None:
                    cur_qpos = env.env.sim.get_state().flatten()[1:40].astype(np.float64)
                    dists = np.linalg.norm(oracle_qpos - cur_qpos[None, :], axis=-1)
                    override_slot = int(np.argmin(dists))
                else:
                    override_slot = -1

                chunk, arg_slot, max_w = _query_e20_server(
                    sock, task_idx, donor_key, step_seed, override_slot, history
                )
                max_w_list.append(max_w)
                slot_list.append(int(round(arg_slot)))
                replan_idx += 1

                for a in chunk:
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

                # Measure object displacement once per replan chunk
                cur_obj_pos = _get_movable_obj_positions(env)
                disp = float(np.max(np.linalg.norm(cur_obj_pos - init_obj_pos, axis=-1)))
                if disp > max_obj_disp:
                    max_obj_disp = disp

            # Check whether any non-demo task goal was accidentally satisfied at episode end
            if not demo_task_ok:
                for other_i in range(n_tasks):
                    if other_i == demo_task_idx:
                        continue
                    _, _, other_ok = _eval_pred_pair(all_goals[other_i])
                    if other_ok:
                        wrong_task_idx = other_i
                        break

            # Mutually-exclusive physical failure-type classification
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

            # Note: for `counterfactual`, `demo_following_success` is Goal B, `orig_task_success` is Goal A.
            # For standard modes (`default`/`shifted`/`oracle_gt`/`no_demo`), both refer to Task A.
            rec = {
                "name": f"{task}/layout_{qi:02d}/result",
                "task": task,
                "demo_task": demo_task_name,
                "layout": int(qi),
                "donor": donor_label,
                "prompt_mode": prompt_mode,
                "diagnostic_only": bool(prompt_mode in ("oracle_align_oracle_gt", "oracle_time_oracle_gt")),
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

        if prompt_mode == "counterfactual":
            n_dfr = sum(1 for r in rows if r["demo_following_success"])
            n_orig = sum(1 for r in rows if r["orig_task_success"])
            print(
                f"[E20Eval:{prompt_mode}] {task} ({len(rows)}): "
                f"DFR(Goal B)={n_dfr}/{len(rows)} ({100*n_dfr/len(rows):.1f}%), "
                f"WrongOrig(Goal A)={n_orig}/{len(rows)} ({100*n_orig/len(rows):.1f}%)",
                flush=True,
            )
        else:
            n_ok = sum(1 for r in rows if r["demo_following_success"])
            print(
                f"[E20Eval:{prompt_mode}] {task} ({len(rows)}): "
                f"SR={n_ok}/{len(rows)} ({100*n_ok/len(rows):.1f}%)",
                flush=True,
            )
    finally:
        sock.close()
        env.close()
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--prompt-mode",
        type=str,
        required=True,
        choices=(
            "default",
            "shifted",
            "oracle_gt",
            "counterfactual",
            "no_demo",
            "oracle_align_oracle_gt",
            "oracle_time_oracle_gt",
        ),
    )
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--model-key", type=str, default="")
    p.add_argument("--train-mode", type=str, default="")
    p.add_argument("--n-queries", type=int, default=N_QUERIES)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--egl-id", type=int, default=None)
    args = p.parse_args()

    t_start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = get_chain_tasks()

    jobs = []
    for ti, task in enumerate(tasks):
        if args.prompt_mode in ("oracle_gt", "oracle_align_oracle_gt", "oracle_time_oracle_gt"):
            tdir = ORACLE_GT_EXPERTS_DIR / task
            if not tdir.is_dir():
                continue
            layouts = sorted(
                int(qdir.name.split("_")[-1])
                for qdir in tdir.glob("query_*")
                if (qdir / "demo.hdf5").is_file()
            )
            layouts = [qi for qi in layouts if qi < args.n_queries]
            if not layouts:
                continue
        else:
            layouts = list(range(args.n_queries))
        jobs.append(
            (
                ti,
                task,
                tasks,
                layouts,
                args.prompt_mode,
                str(args.socket),
                str(args.output),
                args.max_steps,
                args.seed_base,
                args.egl_id,
            )
        )

    ctx = multiprocessing.get_context("spawn")
    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
        for res in ex.map(_run_shard, jobs):
            all_rows.extend(res)

    all_rows.sort(key=lambda r: (r["task"], r["layout"]))

    # Save rollout_results.csv
    csv_path = args.output / "rollout_results.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    # Aggregate summary
    n_total = len(all_rows)
    n_dfr = sum(1 for r in all_rows if r["demo_following_success"])
    n_orig = sum(1 for r in all_rows if r["orig_task_success"])
    n_step1_ever = sum(1 for r in all_rows if r["step1_ever"])
    n_step1_final = sum(1 for r in all_rows if r["step1_final"])
    fail_counts = dict(Counter(r["failure_type"] for r in all_rows))

    per_task: Dict[str, Any] = {}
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
        "model_key": args.model_key,
        "train_mode": args.train_mode,
        "checkpoint": args.checkpoint,
        "split": CHAIN_SPLIT,
        "prompt_mode": args.prompt_mode,
        "diagnostic_only": bool(args.prompt_mode in ("oracle_align_oracle_gt", "oracle_time_oracle_gt")),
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
        "failure_types": fail_counts,
        "wall_seconds": round(time.monotonic() - t_start, 1),
        "per_task": per_task,
    }
    _atomic_write_json(summary, args.output / "test_summary.json")
    print(
        f"[E20Eval DONE] {args.model_key}/{args.train_mode} [{args.prompt_mode}]: "
        f"DFR={n_dfr}/{n_total} ({100*summary['demo_following_rate']:.2f}%), "
        f"OrigSR={n_orig}/{n_total} ({100*summary['orig_task_rate']:.2f}%), "
        f"Step1={100*summary['step1_ever_rate']:.1f}%, "
        f"fails={fail_counts}, wall={summary['wall_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
