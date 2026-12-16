#!/usr/bin/env python3
"""D4.3.1 P1 Causal Intervention: Post-Grasp Oracle Stage/Goal-Cell Reader Attention Boost.

Restores IDENTICAL saved post-grasp MuJoCo states (captured in P0 rollouts immediately after
clean target-bowl grasp+lift) and evaluates placement success rate under 5 paired conditions:
  1. `none`                      (beta=0.0): unperturbed control (verifies mid-episode restore fidelity)
  2. `oracle_stage_only`         (beta=+2.0): boost all tokens in demo's Oracle post-grasp stage chunks
  3. `random_matched_stage`      (beta=+2.0): equal-cardinality random chunk boost (control for #2)
  4. `oracle_stage_goal`         (beta=+2.5): boost demo's Oracle (post-grasp stage ∩ goal cell) tokens
  5. `random_matched_stage_goal` (beta=+2.5): equal-cardinality random (chunk, cell) boost (control for #4)

Reports paired McNemar exact p-values, rescue/break counts (`fail->succ` / `succ->fail`),
and change in minimum horizontal distance to the true goal (`min_d_goal_xy_m`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import signal
import socket
import subprocess
import sys
import time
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

from e5.eval_libero_chain import MAX_STEPS, _atomic_write_json
from e20.run_eval_suite import _ensure_libero_cfg
from e29 import LIBERO_PYTHON
from e30 import COMBO_BDDL_DIR, get_combo_test_tasks
from exp_d.d4_3.oracle import parse_bddl_goals, parse_bddl_regions

from exp_d.d4_3_1 import (
    D431_ORACLE_CACHE_DIR,
    D431_P0_PLACE_DIR,
    D431_P1_INTERV_DIR,
    MODEL_REGISTRY,
    ensure_dirs,
)
from exp_d.d4_3_1.diag_p0_placement_rollout import (
    _get_table_top_z,
    _resolve_sim_entity_3d,
    query_diag_server,
)
from exp_d.d4_3_1.diag_p1_reader import build_or_load_combo_demo_oracles

INTERVENTION_CONDITIONS = [
    ("none", 0.0),
    ("oracle_stage_only", 2.0),
    ("random_matched_stage", 2.0),
    ("oracle_stage_goal", 2.5),
    ("random_matched_stage_goal", 2.5),
]


def _mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Exact two-sided binomial p-value for Bin(n, 0.5)
    prob = 0.0
    for i in range(0, k + 1):
        prob += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * prob)


def _run_interv_task_shard(
    job: Tuple[int, str, List[Dict[str, Any]], str, int, int, Optional[int]]
) -> List[Dict[str, Any]]:
    task_idx, task, snaps, sock_path, max_steps, seed_base, egl_id = job
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    torch.set_num_threads(1)

    from libero.libero.envs.env_wrapper import ControlEnv

    bddl_path = COMBO_BDDL_DIR / f"{task}.bddl"
    bddl_text = bddl_path.read_text()
    goals = parse_bddl_goals(bddl_text)
    regions = parse_bddl_regions(bddl_text)
    _pred, g_args = goals[0]
    target_bowl = str(g_args[0])
    goal_entity = str(g_args[1])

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
        target_bid = sim.model.body_name2id(f"{target_bowl}_main")

        for snap in snaps:
            qi = int(snap["layout"])
            donor_key = int(snap["donor_slot"])
            steps = int(snap["steps_at_snap"])
            replan_idx = int(snap["replan_idx_at_snap"])

            env.seed(7)
            env.env.reset()
            sim.set_state_from_flattened(np.asarray(snap["sim_state"], dtype=np.float64))
            sim.forward()
            ctrl = env.robots[0].controller
            ctrl.update(force=True)
            ctrl.reset_goal()
            env.robots[0].gripper.current_action = np.asarray(snap["gripper_current_action"], dtype=np.float64).copy()

            # Reconstruct exact 2-frame observation history from saved RGB snapshot
            hrgb = snap["history_rgb"]  # (2, 2, 128, 128, 3)
            history = [
                {"agentview_image": hrgb[0, 0], "robot0_eye_in_hand_image": hrgb[0, 1]},
                {"agentview_image": hrgb[1, 0], "robot0_eye_in_hand_image": hrgb[1, 1]},
            ]

            p_goal_0 = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
            assert p_goal_0 is not None
            pb0 = _resolve_sim_entity_3d(sim, target_bowl, regions, table_top_z)
            if pb0 is None:
                pb0 = sim.data.body_xpos[target_bid].copy()
            min_d_xy = float(np.linalg.norm(pb0[:2] - p_goal_0[:2]))
            final_d_xy = min_d_xy
            succ = bool(env.check_success())

            while not succ and steps < max_steps:
                step_seed = ((seed_base * 100_000) + (task_idx * 5_000) + (qi * 100) + replan_idx) & 0x7FFFFFFF
                chunk, _, _ = query_diag_server(
                    sock, task_idx, donor_key, step_seed, -1, qi, replan_idx, history
                )
                replan_idx += 1
                for a in chunk:
                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1
                    pb = _resolve_sim_entity_3d(sim, target_bowl, regions, table_top_z)
                    if pb is None:
                        pb = sim.data.body_xpos[target_bid].copy()
                    pg = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
                    if pg is None:
                        pg = p_goal_0
                    dxy = float(np.linalg.norm(pb[:2] - pg[:2]))
                    if dxy < min_d_xy:
                        min_d_xy = dxy
                    final_d_xy = dxy
                    succ = bool(env.check_success())
                    if succ or steps >= max_steps:
                        break

            rows.append(
                {
                    "task_idx": int(task_idx),
                    "task": task,
                    "layout": int(qi),
                    "prompt_mode": snap["prompt_mode"],
                    "baseline_success": bool(snap["baseline_success"]),
                    "baseline_wp_subcat": snap["baseline_wp_subcat"],
                    "success": bool(succ),
                    "steps": int(steps),
                    "min_d_goal_xy_m": round(min_d_xy, 4),
                    "final_d_goal_xy_m": round(final_d_xy, 4),
                }
            )
    finally:
        sock.close()
        env.close()
    return rows


def run_model_intervention(args: argparse.Namespace) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    demo_oracle_path = D431_ORACLE_CACHE_DIR / "combo_demo_oracles.pkl"
    if not demo_oracle_path.is_file():
        build_or_load_combo_demo_oracles(workers=16)

    place_dir = D431_P0_PLACE_DIR / args.model
    out_dir = D431_P1_INTERV_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "intervention_summary.json"
    if summary_path.is_file() and not args.overwrite:
        print(f"[P1-Interv] Skipping completed {args.model} -> {summary_path}", flush=True)
        return

    # Load saved post-grasp snapshots for both default and shifted
    snaps_by_proto: Dict[str, List[Dict[str, Any]]] = {}
    for proto in ("default", "shifted"):
        sp = place_dir / f"post_grasp_snaps_{proto}.pkl"
        if sp.is_file():
            with open(sp, "rb") as f:
                raw_snaps = pickle.load(f)
            # Optional balanced cap if max_snaps_per_proto set
            if args.max_snaps_per_proto > 0 and len(raw_snaps) > args.max_snaps_per_proto:
                rng = np.random.default_rng(4310)
                idx = np.sort(rng.choice(len(raw_snaps), size=args.max_snaps_per_proto, replace=False))
                raw_snaps = [raw_snaps[i] for i in idx.tolist()]
            snaps_by_proto[proto] = raw_snaps
    total_snaps = sum(len(v) for v in snaps_by_proto.values())
    print(f"[P1-Interv:{args.model}] Loaded {total_snaps} post-grasp snapshots ({ {k: len(v) for k, v in snaps_by_proto.items()} })", flush=True)

    place_script = Path(__file__).resolve().parent / "diag_p0_placement_rollout.py"
    cond_results: Dict[str, List[Dict[str, Any]]] = {}

    for cond_name, beta in INTERVENTION_CONDITIONS:
        t0 = time.monotonic()
        cond_rows: List[Dict[str, Any]] = []
        for proto, snaps in snaps_by_proto.items():
            if not snaps:
                continue
            sock_path = Path(f"/tmp/d431_interv_{args.model}_{cond_name}_{proto}_{os.getpid()}.sock")
            if sock_path.exists():
                sock_path.unlink()
            srv_log = out_dir / f"server_{cond_name}_{proto}.log"
            srv_cmd = [
                sys.executable,
                "-u",
                str(place_script),
                "--role",
                "server",
                "--model",
                args.model,
                "--prompt-mode",
                proto,
                "--socket",
                str(sock_path),
                "--max-batch",
                str(args.max_batch),
                "--intervention-mode",
                cond_name,
                "--boost-beta",
                str(beta),
                "--demo-oracle",
                str(demo_oracle_path),
            ]
            srv_env = os.environ.copy()
            srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
            with open(srv_log, "w") as flog:
                srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=flog, stderr=subprocess.STDOUT)

            try:
                ts = time.monotonic()
                while not sock_path.exists():
                    if srv_proc.poll() is not None:
                        raise RuntimeError(f"Server exited early; see {srv_log}")
                    if time.monotonic() - ts > 300:
                        raise TimeoutError(f"Server timed out creating {sock_path}")
                    time.sleep(0.25)

                snaps_file = out_dir / f".tmp_snaps_{cond_name}_{proto}.pkl"
                with open(snaps_file, "wb") as f:
                    pickle.dump(snaps, f, protocol=pickle.HIGHEST_PROTOCOL)
                rows_file = out_dir / f"rows_{cond_name}_{proto}.json"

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
                    str(LIBERO_PYTHON),
                    "-u",
                    str(Path(__file__).resolve()),
                    "--role",
                    "client",
                    "--model",
                    args.model,
                    "--snaps-in",
                    str(snaps_file),
                    "--rows-out",
                    str(rows_file),
                    "--socket",
                    str(sock_path),
                    "--egl-id",
                    str(args.egl_id),
                    "--workers",
                    str(args.workers),
                ]
                subprocess.run(cli_cmd, cwd=str(REPO_ROOT), env=cli_env, check=True)
                cond_rows.extend(json.loads(rows_file.read_text()))
                try:
                    snaps_file.unlink()
                except OSError:
                    pass
            finally:
                if srv_proc.poll() is None:
                    srv_proc.send_signal(signal.SIGTERM)
                    try:
                        srv_proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        srv_proc.kill()
                if sock_path.exists():
                    try:
                        sock_path.unlink()
                    except OSError:
                        pass
        cond_results[cond_name] = cond_rows
        sr = 100.0 * sum(1 for r in cond_rows if r["success"]) / max(len(cond_rows), 1)
        md = float(np.mean([r["min_d_goal_xy_m"] for r in cond_rows])) if cond_rows else float("nan")
        print(
            f"  [P1-Interv:{args.model}|{cond_name:25s}|beta={beta:.1f}] N={len(cond_rows)} SR={sr:.1f}% min_d_xy={md:.4f}m ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )

    # Build paired comparison summary
    def _index_rows(rlist: List[Dict[str, Any]]) -> Dict[Tuple[str, int, int], Dict[str, Any]]:
        return {(r["prompt_mode"], int(r["task_idx"]), int(r["layout"])): r for r in rlist}

    idx_none = _index_rows(cond_results["none"])
    keys = sorted(idx_none.keys())
    orig_agree = sum(1 for k in keys if idx_none[k]["success"] == idx_none[k]["baseline_success"])

    summary: Dict[str, Any] = {
        "model_key": args.model,
        "label": MODEL_REGISTRY[args.model]["label"],
        "n_post_grasp_states": len(keys),
        "restore_parity_vs_full_rollout_pct": round(100.0 * orig_agree / max(len(keys), 1), 2),
        "conditions": {},
        "paired_contrasts": {},
    }
    for cond_name, beta in INTERVENTION_CONDITIONS:
        imap = _index_rows(cond_results[cond_name])
        succs = np.array([int(imap[k]["success"]) for k in keys], dtype=np.int64)
        base_s = np.array([int(idx_none[k]["success"]) for k in keys], dtype=np.int64)
        min_ds = np.array([float(imap[k]["min_d_goal_xy_m"]) for k in keys], dtype=np.float64)
        n10 = int(((succs == 1) & (base_s == 0)).sum())  # rescued!
        n01 = int(((succs == 0) & (base_s == 1)).sum())  # broken!
        summary["conditions"][cond_name] = {
            "beta": beta,
            "n": len(keys),
            "n_success": int(succs.sum()),
            "sr_pct": round(100.0 * float(succs.mean()), 2),
            "delta_vs_none_pp": round(100.0 * float(succs.mean() - base_s.mean()), 2),
            "rescued_n10": n10,
            "broken_n01": n01,
            "mcnemar_vs_none_p": round(_mcnemar_exact_p(n10, n01), 5),
            "mean_min_d_goal_xy_m": round(float(min_ds.mean()), 4),
            "median_min_d_goal_xy_m": round(float(np.median(min_ds)), 4),
        }

    # Paired Oracle vs Equal-Strength Random contrasts
    for ora_c, rnd_c in (
        ("oracle_stage_only", "random_matched_stage"),
        ("oracle_stage_goal", "random_matched_stage_goal"),
    ):
        io = _index_rows(cond_results[ora_c])
        ir = _index_rows(cond_results[rnd_c])
        so = np.array([int(io[k]["success"]) for k in keys], dtype=np.int64)
        sr = np.array([int(ir[k]["success"]) for k in keys], dtype=np.int64)
        n10 = int(((so == 1) & (sr == 0)).sum())
        n01 = int(((so == 0) & (sr == 1)).sum())
        summary["paired_contrasts"][f"{ora_c}_vs_{rnd_c}"] = {
            "oracle_sr_pct": round(100.0 * float(so.mean()), 2),
            "random_sr_pct": round(100.0 * float(sr.mean()), 2),
            "diff_pp": round(100.0 * float(so.mean() - sr.mean()), 2),
            "n10_ora_only": n10,
            "n01_rnd_only": n01,
            "mcnemar_p": round(_mcnemar_exact_p(n10, n01), 5),
        }

    _atomic_write_json(summary, summary_path)
    print(f"[P1-Interv:{args.model}] DONE -> {summary_path}", flush=True)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.3.1 P1 Causal Post-Grasp Reader Intervention")
    p.add_argument("--role", type=str, required=True, choices=("eval", "client"))
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_REGISTRY.keys()))
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--snaps-in", type=Path, default=None)
    p.add_argument("--rows-out", type=Path, default=None)
    p.add_argument("--egl-id", type=int, default=3)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--max-batch", type=int, default=20)
    p.add_argument("--seed-base", type=int, default=2000)
    p.add_argument("--max-snaps-per-proto", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "client":
        with open(args.snaps_in, "rb") as f:
            snaps = pickle.load(f)
        by_task: Dict[int, List[Dict[str, Any]]] = {}
        for s in snaps:
            by_task.setdefault(int(s["task_idx"]), []).append(s)
        tasks = get_combo_test_tasks()
        jobs = [
            (ti, tasks[ti], t_snaps, str(args.socket), MAX_STEPS, args.seed_base, args.egl_id)
            for ti, t_snaps in sorted(by_task.items())
        ]
        all_rows: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=min(args.workers, max(len(jobs), 1))) as ex:
            for rlist in ex.map(_run_interv_task_shard, jobs):
                all_rows.extend(rlist)
        all_rows.sort(key=lambda r: (r["task_idx"], r["layout"]))
        _atomic_write_json(all_rows, args.rows_out)
    else:
        run_model_intervention(args)


if __name__ == "__main__":
    main()
