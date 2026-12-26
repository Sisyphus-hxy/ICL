#!/usr/bin/env python3
"""D13.3 Phase 0.3 — Instrumented Deterministic Goal Chain Replay for Step-1 Timing & s1_only_timeout Breakdown.

Replays exact frozen policies (e.g. `d3_cell_reuse`, `d13_2_a`, `d13_3`) with the EXACT official
`e20`/`e21` seeds (`seed_base=1000`, `env.seed(7)`, `init_states`, `H_exec=12`, `MAX_STEPS=550`),
WITHOUT changing any action or RNG call, while logging per-step subgoal timing & post-Step-1 physical
trajectories to decompose `step1_only_timeout` failures:
  - `step1_first_step`, `step1_stable_step`, `remaining_steps = max_steps - step1_first_step`
  - `step2_first_step`, `post_s1_eef_path_m`, `post_s1_max_obj_disp_m`, `post_s1_step2_obj_disp_m`
  - `post_s1_grip_closed_steps`, `s1_mean_max_w`, `post_s1_mean_max_w`
  - `s1_to_subtype`: `late_step1_low_budget` | `stalled_no_s2_contact` |
                     `s2_touched_no_grasp_or_drop` | `s2_achieved_then_lost` | `none`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.eval_libero_chain import (
    CHAIN_BDDL_DIR,
    CHAIN_INIT_DIR,
    DEFAULT_PROMPT_SLOTS,
    MAX_STEPS,
    N_QUERIES,
    OPEN_GRIPPER,
    WARMUP_STEPS,
    _atomic_write_json,
    get_chain_tasks,
)
from e20.eval_closed_loop import _get_movable_obj_positions, _query_e20_server
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
import exp_d.d2.eval_cl as d2_ecl
from exp_d.d3.eval_cl import D3FrozenBatchedEngine
from exp_d.d13_2.model import load_d13_2_frozen_encoder

from exp_d.d13_3 import (
    D13_3_PHASE0_DIR,
    DEFAULT_SEED,
    PYTHON_BIN,
    ensure_dirs,
    resolve_model_artifacts,
)


def _load_enc_only(ckpt_path: Path, device: torch.device | str = "cuda"):
    enc, _ = load_d13_2_frozen_encoder(ckpt_path, device=device)
    return enc


d2_ecl.load_frozen_d2_encoder = _load_enc_only

OBJ_NAMES = ("akita_black_bowl_1", "plate_1", "cream_cheese_1", "wine_bottle_1")


def _get_named_obj_positions(env: Any) -> Dict[str, np.ndarray]:
    pts: Dict[str, np.ndarray] = {}
    sim = env.env.sim
    for name in OBJ_NAMES:
        for cand in (f"{name}_main", name):
            try:
                bid = sim.model.body_name2id(cand)
                pts[name] = sim.data.body_xpos[bid].copy()
                break
            except Exception:
                continue
    return pts


def _extract_step2_obj_name(pred1: Any) -> Optional[str]:
    """Identify the manipulable object referenced in the second BDDL goal predicate."""
    s = str(pred1)
    for name in OBJ_NAMES:
        if name in s:
            return name
    return None


def _run_timing_shard(
    job: Tuple[int, str, List[str], List[int], str, str, str, int, int, Optional[int]]
) -> List[Dict[str, Any]]:
    (
        task_idx, task, all_tasks, layouts, prompt_mode,
        sock_path, out_dir_s, max_steps, seed_base, egl_id,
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

    rows: List[Dict[str, Any]] = []
    todo: List[int] = []
    for qi in layouts:
        rpath = out_dir / task / f"layout_{qi:02d}" / "timing.json"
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
    demo_preds = all_goals[task_idx]
    step2_obj_name = _extract_step2_obj_name(demo_preds[1]) if len(demo_preds) > 1 else None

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
            donor_label = f"demo_{10 + donor_key}" if prompt_mode == "shifted" else f"demo_{donor_key}"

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
            demo_task_ok = False
            wrong_task_idx = -1

            step1_first_step = -1
            step1_last_false_step = 0
            step2_first_step = -1
            s1_obj_pos_snap: Optional[Dict[str, np.ndarray]] = None
            prev_eef_post_s1: Optional[np.ndarray] = None
            post_s1_eef_path = 0.0
            post_s1_max_obj_disp = 0.0
            post_s1_s2_obj_disp = 0.0
            post_s1_grip_closed_steps = 0
            s1_max_w_list: List[float] = []
            post_s1_max_w_list: List[float] = []

            def _eval_pred_pair(preds: List[Any]) -> Tuple[bool, bool, bool]:
                p0 = bool(env.env._eval_predicate(preds[0]))
                p1 = bool(env.env._eval_predicate(preds[1])) if len(preds) > 1 else True
                return p0, p1, (p0 and p1)

            p0, p1, demo_task_ok = _eval_pred_pair(demo_preds)
            step1_ever = step1_ever or p0
            step2_ever = step2_ever or p1
            step1_final = p0
            if p0 and step1_first_step < 0:
                step1_first_step = 0
                s1_obj_pos_snap = _get_named_obj_positions(env)
                prev_eef_post_s1 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()

            while not demo_task_ok and steps < max_steps:
                step_seed = (seed_base * 10_000_000) + (task_idx * 100_000) + (qi * 100) + replan_idx
                chunk, _, max_w = _query_e20_server(sock, task_idx, donor_key, step_seed, -1, history)
                if step1_first_step < 0:
                    s1_max_w_list.append(max_w)
                else:
                    post_s1_max_w_list.append(max_w)
                replan_idx += 1

                for a in chunk:
                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1

                    p0, p1, demo_task_ok = _eval_pred_pair(demo_preds)
                    if not p0:
                        step1_last_false_step = steps
                    if p0 and step1_first_step < 0:
                        step1_first_step = steps
                        s1_obj_pos_snap = _get_named_obj_positions(env)
                        prev_eef_post_s1 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                    if p1 and step2_first_step < 0:
                        step2_first_step = steps

                    step1_ever = step1_ever or p0
                    step2_ever = step2_ever or p1
                    step1_final = p0

                    if step1_first_step >= 0 and prev_eef_post_s1 is not None:
                        cur_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                        post_s1_eef_path += float(np.linalg.norm(cur_eef - prev_eef_post_s1))
                        prev_eef_post_s1 = cur_eef.copy()
                        if float(a[-1]) > 0.0:
                            post_s1_grip_closed_steps += 1

                    if demo_task_ok or steps >= max_steps:
                        break

                cur_obj_pos = _get_movable_obj_positions(env)
                disp = float(np.max(np.linalg.norm(cur_obj_pos - init_obj_pos, axis=-1)))
                if disp > max_obj_disp:
                    max_obj_disp = disp

                if s1_obj_pos_snap is not None:
                    cur_named = _get_named_obj_positions(env)
                    for nm, p_init_s1 in s1_obj_pos_snap.items():
                        if nm in cur_named:
                            d_nm = float(np.linalg.norm(cur_named[nm] - p_init_s1))
                            if d_nm > post_s1_max_obj_disp:
                                post_s1_max_obj_disp = d_nm
                            if step2_obj_name is not None and nm == step2_obj_name:
                                if d_nm > post_s1_s2_obj_disp:
                                    post_s1_s2_obj_disp = d_nm

            if not demo_task_ok:
                for other_i in range(n_tasks):
                    if other_i == task_idx:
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

            remaining_steps = (max_steps - step1_first_step) if step1_first_step >= 0 else 0
            step1_stable_step = (step1_last_false_step + 1) if step1_final else -1

            # Mutually-exclusive physical sub-classification of step1_only_timeout
            s1_to_subtype = "none"
            if failure_type == "step1_only_timeout":
                if step2_ever:
                    s1_to_subtype = "s2_achieved_then_lost"
                elif remaining_steps < 180:
                    s1_to_subtype = "late_step1_low_budget"
                elif post_s1_s2_obj_disp < 0.03:
                    s1_to_subtype = "stalled_no_s2_contact"
                else:
                    s1_to_subtype = "s2_touched_no_grasp_or_drop"

            rec = {
                "task": task,
                "layout": int(qi),
                "donor": donor_label,
                "prompt_mode": prompt_mode,
                "demo_following_success": bool(demo_task_ok),
                "step1_ever": bool(step1_ever),
                "step1_final": bool(step1_final),
                "step2_ever": bool(step2_ever),
                "failure_type": failure_type,
                "s1_to_subtype": s1_to_subtype,
                "steps": int(steps),
                "step1_first_step": int(step1_first_step),
                "step1_stable_step": int(step1_stable_step),
                "remaining_steps": int(remaining_steps),
                "step2_first_step": int(step2_first_step),
                "step2_obj_name": step2_obj_name or "",
                "max_obj_disp_m": round(max_obj_disp, 4),
                "post_s1_eef_path_m": round(post_s1_eef_path, 4),
                "post_s1_max_obj_disp_m": round(post_s1_max_obj_disp, 4),
                "post_s1_step2_obj_disp_m": round(post_s1_s2_obj_disp, 4),
                "post_s1_grip_closed_steps": int(post_s1_grip_closed_steps),
                "s1_mean_max_w": round(float(np.mean(s1_max_w_list)) if s1_max_w_list else 0.0, 4),
                "post_s1_mean_max_w": round(float(np.mean(post_s1_max_w_list)) if post_s1_max_w_list else 0.0, 4),
                "wall_seconds": round(time.monotonic() - t0, 2),
            }
            _atomic_write_json(rec, out_dir / task / f"layout_{qi:02d}" / "timing.json")
            rows.append(rec)
    finally:
        sock.close()
        env.close()
    return rows


def run_client(args: argparse.Namespace) -> None:
    t_start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = get_chain_tasks()
    jobs = []
    shard_sz = max(1, int(args.shard_size))
    for ti, task in enumerate(tasks):
        layouts = list(range(args.n_queries))
        for lo in range(0, len(layouts), shard_sz):
            jobs.append((
                ti, task, tasks, layouts[lo : lo + shard_sz], args.prompt_mode,
                str(args.socket), str(args.output), args.max_steps, args.seed_base, args.egl_id,
            ))

    ctx = multiprocessing.get_context("spawn")
    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
        for res in ex.map(_run_timing_shard, jobs):
            all_rows.extend(res)

    all_rows.sort(key=lambda r: (r["task"], int(r["layout"])))
    csv_path = args.output / "timing_results.csv"
    if all_rows:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    fc = Counter(r["failure_type"] for r in all_rows)
    sc = Counter(r["s1_to_subtype"] for r in all_rows if r["failure_type"] == "step1_only_timeout")
    print(
        f"[ChainTiming DONE] {args.model}/{args.prompt_mode}: N={len(all_rows)} "
        f"SR={100*fc['success']/max(len(all_rows),1):.2f}% fails={dict(fc)} s1_to_sub={dict(sc)} "
        f"({time.monotonic()-t_start:.1f}s)",
        flush=True,
    )


def run_eval_driver(args: argparse.Namespace) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    art = resolve_model_artifacts(args.model, seed=args.seed)
    ckpt = Path(art["s42_policy"]["chain"])
    enc_ckpt = Path(art["encoder_ckpt"])
    cc_path = Path(art["chunk_cache"])
    out_root = args.output_root or (D13_3_PHASE0_DIR / "chain_timing_replay" / args.model)

    for proto in args.protocols:
        out_dir = out_root / proto
        if (out_dir / "timing_results.csv").is_file() and not args.overwrite:
            print(f"[ChainTiming] Skipping completed {args.model}/{proto}", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        sock_path = Path(f"/tmp/d13_3_timing_{args.model}_{proto}_{os.getpid()}.sock")
        if sock_path.exists():
            sock_path.unlink()

        srv_cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--role", "server", "--model", args.model, "--seed", str(args.seed),
            "--checkpoint", str(ckpt), "--encoder-ckpt", str(enc_ckpt),
            "--chunk-cache", str(cc_path), "--socket", str(sock_path),
            "--prompt-mode", proto, "--max-batch", str(args.max_batch),
        ]
        srv_env = os.environ.copy()
        srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
        srv_log = out_dir / "server.log"
        with open(srv_log, "w") as f_log:
            srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT)
        try:
            t0 = time.monotonic()
            while not sock_path.exists():
                if srv_proc.poll() is not None:
                    raise RuntimeError(f"Timing server exited early ({srv_proc.returncode}); check {srv_log}")
                if time.monotonic() - t0 > 300:
                    raise TimeoutError(f"Server timed out creating {sock_path}")
                time.sleep(0.25)

            cli_env = os.environ.copy()
            cli_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
            cli_env["CUDA_VISIBLE_DEVICES"] = ""
            cli_env["MUJOCO_GL"] = "egl"
            cli_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
            cli_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
            cli_env["PYOPENGL_PLATFORM"] = "egl"
            cli_env["OMP_NUM_THREADS"] = "1"
            cli_env["OPENBLAS_NUM_THREADS"] = "1"
            cli_env["MKL_NUM_THREADS"] = "1"

            cli_cmd = [
                str(PYTHON_BIN), "-u", str(Path(__file__).resolve()),
                "--role", "client", "--model", args.model, "--seed", str(args.seed),
                "--socket", str(sock_path), "--prompt-mode", proto,
                "--output", str(out_dir), "--workers", str(args.workers),
                "--shard-size", str(args.shard_size), "--n-queries", str(args.n_queries),
                "--seed-base", "1000", "--egl-id", str(args.egl_id),
            ]
            subprocess.run(cli_cmd, cwd=str(REPO_ROOT), env=cli_env, check=True)
        finally:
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


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("eval", "server", "client"))
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--output-root", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default", choices=("default", "shifted"))
    p.add_argument("--protocols", nargs="+", default=["default", "shifted"], choices=("default", "shifted"))
    p.add_argument("--egl-id", type=int, default=2)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--shard-size", type=int, default=10)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--n-queries", type=int, default=N_QUERIES)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D3FrozenBatchedEngine(
            benchmark="chain",
            variant=args.model,
            checkpoint=args.checkpoint,
            encoder_ckpt=args.encoder_ckpt,
            prompt_mode=args.prompt_mode,
            device=dev,
            chunk_cache_path=args.chunk_cache,
        )
        server = E21UnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
        server.serve_forever()
    elif args.role == "client":
        run_client(args)
    else:
        run_eval_driver(args)


if __name__ == "__main__":
    main()
