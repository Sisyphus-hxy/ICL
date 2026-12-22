#!/usr/bin/env python3
"""Phase 0A.2 Targeted MuJoCo Goal Chain Paired Telemetry Replay (Read-Only).

Replays a stratified paired sample of Goal Chain episodes (up to 20/task from `both_step1`
+ up to 4/task from `d10a_only_step1`, strictly matching official `seed_base=1000` default/shifted
protocol and `D3FrozenBatchedEngine`) for frozen `D3-CellReuse` and `D10-A` policies to measure
exact trajectory-level Step-1/Step-2 transition dynamics:
  - Step 1 completion time (`t_step1_first`)
  - Remaining time budget (`550 - t_step1_first`)
  - Step 1 regression rate (`step1_ever and not step1_final`)
  - Second target first correct approach rate (`step2_obj` approached before any distractor)
  - Stage switching delay (`t_step2_approach - t_step1_first` & `t_step2_engage - t_step1_first`)

Zero checkpoint or original eval-dir mutation; outputs strictly under `exp_d/d10_1/outputs/phase0a/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import binomtest, wilcoxon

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
    OPEN_GRIPPER,
    WARMUP_STEPS,
    get_chain_tasks,
)
from e5.train import atomic_write_json
from e20.eval_closed_loop import _query_e20_server
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from exp_d.d3.eval_cl import D3FrozenBatchedEngine
from exp_d.d10_1 import D101_P0A_DIR, MODELS, ensure_dirs

MANIP_OBJS = ("akita_black_bowl_1", "plate_1", "cream_cheese_1", "wine_bottle_1")


def _select_paired_episodes(max_both_per_task: int = 20, max_aonly_per_task: int = 4) -> Dict[str, List[Dict[str, Any]]]:
    """Select exact deterministic paired episode list from official D3 & D10-A Goal Chain CSVs."""
    def _read(eval_dir: Path):
        out = {}
        for proto in ("default", "shifted"):
            with open(eval_dir / proto / "rollout_results.csv", "r", newline="") as f:
                for r in csv.DictReader(f):
                    out[(proto, r["task"], int(r["layout"]))] = {
                        "step1_ever": str(r["step1_ever"]).lower() == "true",
                        "success": str(r["success"]).lower() == "true",
                    }
        return out

    d3 = _read(MODELS["d3_cell_reuse"]["chain_eval_dir"])
    da = _read(MODELS["d10_diff"]["chain_eval_dir"])
    tasks = get_chain_tasks()
    rng = np.random.default_rng(10102)

    selected_by_proto: Dict[str, List[Dict[str, Any]]] = {"default": [], "shifted": []}
    for ti, task in enumerate(tasks):
        for grp_name, max_k, cond_fn in (
            ("both_step1", max_both_per_task, lambda a, b: a["step1_ever"] and b["step1_ever"]),
            ("d10a_only_step1", max_aonly_per_task, lambda a, b: (not a["step1_ever"]) and b["step1_ever"]),
        ):
            half = max_k // 2
            cands_def = sorted(
                lay for lay in range(50) if cond_fn(d3[("default", task, lay)], da[("default", task, lay)])
            )
            cands_shf = sorted(
                lay for lay in range(50) if cond_fn(d3[("shifted", task, lay)], da[("shifted", task, lay)])
            )
            # Evenly distribute across default and shifted
            n_d = min(len(cands_def), half)
            n_s = min(len(cands_shf), max_k - n_d)
            if n_d + n_s < max_k and len(cands_def) > n_d:
                n_d = min(len(cands_def), max_k - n_s)
            pick_d = sorted(rng.choice(cands_def, size=n_d, replace=False).tolist()) if n_d > 0 else []
            pick_s = sorted(rng.choice(cands_shf, size=n_s, replace=False).tolist()) if n_s > 0 else []
            for lay in pick_d:
                selected_by_proto["default"].append(
                    {"task_idx": ti, "task": task, "layout": int(lay), "prompt_mode": "default", "group": grp_name}
                )
            for lay in pick_s:
                selected_by_proto["shifted"].append(
                    {"task_idx": ti, "task": task, "layout": int(lay), "prompt_mode": "shifted", "group": grp_name}
                )
    return selected_by_proto


def _get_ee_and_obj_pos(env: Any) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    sim = env.env.sim
    ee = sim.data.site_xpos[env.robots[0].eef_site_id].copy()
    objs: Dict[str, np.ndarray] = {}
    for name in MANIP_OBJS:
        for cand in (f"{name}_main", name):
            try:
                bid = sim.model.body_name2id(cand)
                objs[name] = sim.data.body_xpos[bid].copy()
                break
            except Exception:
                continue
    return ee, objs


def _run_telemetry_worker(job: Tuple[int, str, List[Dict[str, Any]], str, str, int, Optional[int]]) -> List[Dict[str, Any]]:
    task_idx, task, ep_specs, prompt_mode, sock_path, seed_base, egl_id = job
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    torch.set_num_threads(1)

    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl = CHAIN_BDDL_DIR / f"{task}.bddl"
    parsed = robosuite_parse_problem(str(bddl))
    preds = parsed["goal_state"]
    # Identify step1 object (if any) and step2 object cleanly from BDDL predicates
    step1_obj = preds[0][1] if (len(preds[0]) >= 2 and preds[0][1] in MANIP_OBJS) else None
    step2_obj = preds[1][1] if (len(preds) > 1 and len(preds[1]) >= 2 and preds[1][1] in MANIP_OBJS) else None
    cand_step2_objs = [o for o in MANIP_OBJS if o != step1_obj]

    states = torch.load(str(CHAIN_INIT_DIR / f"{task}.pruned_init"), weights_only=False, map_location="cpu")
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
    out_rows: List[Dict[str, Any]] = []
    try:
        if hasattr(env.env, "visualize"):
            env.env.visualize({"robots": True, "env": False, "grippers": False})

        for spec in ep_specs:
            qi = int(spec["layout"])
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

            steps = 0
            replan_idx = 0
            step1_ever = False
            step2_ever = False
            step1_final = False
            demo_ok = False
            t_step1_first = -1
            t_step1_stable = -1
            s1_consec = 0
            obj_pos_at_s1: Optional[Dict[str, np.ndarray]] = None

            t_step2_approach = -1
            t_step2_engage = -1
            first_approached_obj: Optional[str] = None
            first_engaged_obj: Optional[str] = None
            min_d_step2_after_s1 = 9.99
            max_w_list: List[float] = []

            def _check_preds():
                p0 = bool(env.env._eval_predicate(preds[0]))
                p1 = bool(env.env._eval_predicate(preds[1])) if len(preds) > 1 else True
                return p0, p1, (p0 and p1)

            p0, p1, demo_ok = _check_preds()
            step1_ever = step1_ever or p0
            step2_ever = step2_ever or p1
            step1_final = p0

            while not demo_ok and steps < MAX_STEPS:
                step_seed = (seed_base * 10_000_000) + (task_idx * 100_000) + (qi * 100) + replan_idx
                chunk, _, max_w = _query_e20_server(sock, task_idx, donor_key, step_seed, -1, history)
                max_w_list.append(max_w)
                replan_idx += 1

                for a in chunk:
                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1
                    p0, p1, demo_ok = _check_preds()
                    if p0:
                        if not step1_ever:
                            t_step1_first = steps
                            _, obj_pos_at_s1 = _get_ee_and_obj_pos(env)
                        s1_consec += 1
                        if t_step1_stable < 0 and s1_consec >= 5:
                            t_step1_stable = steps - 4
                    else:
                        s1_consec = 0
                    step1_ever = step1_ever or p0
                    step2_ever = step2_ever or p1
                    step1_final = p0

                    if t_step1_first > 0 and obj_pos_at_s1 is not None:
                        ee, cur_objs = _get_ee_and_obj_pos(env)
                        if step2_obj is not None and step2_obj in cur_objs:
                            d2 = float(np.linalg.norm(ee - cur_objs[step2_obj]))
                            if d2 < min_d_step2_after_s1:
                                min_d_step2_after_s1 = d2
                            if t_step2_approach < 0 and d2 <= 0.10:
                                t_step2_approach = steps
                            disp2 = float(np.linalg.norm(cur_objs[step2_obj] - obj_pos_at_s1[step2_obj]))
                            if t_step2_engage < 0 and disp2 >= 0.02:
                                t_step2_engage = steps
                        # Track first post-step1 object approached (after 10-step clearing buffer)
                        if steps >= t_step1_first + 10:
                            if first_approached_obj is None:
                                best_o, best_d = None, 0.10
                                for oname in cand_step2_objs:
                                    if oname in cur_objs:
                                        do = float(np.linalg.norm(ee - cur_objs[oname]))
                                        if do < best_d:
                                            best_d = do
                                            best_o = oname
                                if best_o is not None:
                                    first_approached_obj = best_o
                            if first_engaged_obj is None:
                                for oname in cand_step2_objs:
                                    if oname in cur_objs and oname in obj_pos_at_s1:
                                        if float(np.linalg.norm(cur_objs[oname] - obj_pos_at_s1[oname])) >= 0.02:
                                            first_engaged_obj = oname
                                            break
                    if demo_ok or steps >= MAX_STEPS:
                        break

            out_rows.append(
                {
                    "task": task,
                    "layout": qi,
                    "prompt_mode": prompt_mode,
                    "group": spec["group"],
                    "step1_obj": step1_obj,
                    "step2_obj": step2_obj,
                    "success": bool(demo_ok),
                    "step1_ever": bool(step1_ever),
                    "step1_final": bool(step1_final),
                    "step1_regressed": bool(step1_ever and (not step1_final)),
                    "step2_ever": bool(step2_ever),
                    "steps": int(steps),
                    "t_step1_first": int(t_step1_first),
                    "t_step1_stable": int(t_step1_stable),
                    "remaining_budget_steps": int(MAX_STEPS - t_step1_first) if t_step1_first > 0 else -1,
                    "t_step2_approach": int(t_step2_approach),
                    "t_step2_engage": int(t_step2_engage),
                    "switch_delay_approach": int(t_step2_approach - t_step1_first) if (t_step1_first > 0 and t_step2_approach >= t_step1_first) else -1,
                    "switch_delay_engage": int(t_step2_engage - t_step1_first) if (t_step1_first > 0 and t_step2_engage >= t_step1_first) else -1,
                    "first_approached_obj": first_approached_obj,
                    "first_engaged_obj": first_engaged_obj,
                    "second_target_first_approach_correct": (first_approached_obj == step2_obj) if first_approached_obj is not None else None,
                    "second_target_first_engage_correct": (first_engaged_obj == step2_obj) if first_engaged_obj is not None else None,
                    "min_d_step2_after_s1_m": round(min_d_step2_after_s1, 4) if min_d_step2_after_s1 < 9.0 else None,
                    "mean_max_w": round(float(np.mean(max_w_list)), 4) if max_w_list else 0.0,
                }
            )
    finally:
        sock.close()
        env.close()
    return out_rows


def run_model_telemetry(model_key: str, egl_id: int, workers: int) -> Path:
    ensure_dirs()
    out_dir = D101_P0A_DIR / "chain_telemetry"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"telemetry_{model_key}.json"
    selected = _select_paired_episodes(max_both_per_task=20, max_aonly_per_task=4)
    spec_m = MODELS[model_key]
    libero_cfg_dir = _ensure_libero_cfg()

    all_rows: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    for proto in ("default", "shifted"):
        ep_list = selected[proto]
        if not ep_list:
            continue
        sock_path = Path(f"/tmp/d101_ch_tel_{model_key}_{proto}_{os.getpid()}.sock")
        if sock_path.exists():
            sock_path.unlink()

        srv_cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--role", "server",
            "--model", model_key,
            "--prompt-mode", proto,
            "--socket", str(sock_path),
        ]
        srv_env = os.environ.copy()
        srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
        srv_log = out_dir / f"server_{model_key}_{proto}.log"
        with open(srv_log, "w") as flog:
            srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=flog, stderr=subprocess.STDOUT)
        try:
            t_wait = time.monotonic()
            while not sock_path.exists():
                if srv_proc.poll() is not None:
                    raise RuntimeError(f"Server exited early ({srv_proc.returncode}); check {srv_log}")
                if time.monotonic() - t_wait > 300:
                    raise TimeoutError(f"Server socket timeout {sock_path}")
                time.sleep(0.25)

            # Group by task into balanced chunks for workers
            by_task = defaultdict(list)
            for ep in ep_list:
                by_task[(ep["task_idx"], ep["task"])].append(ep)
            jobs = []
            for (ti, tname), lst in sorted(by_task.items()):
                # Split into shards of <= 6 episodes so 16 workers stay busy
                for lo in range(0, len(lst), 6):
                    jobs.append((ti, tname, lst[lo : lo + 6], proto, str(sock_path), 1000, egl_id))

            # Client workers run via LIBERO_PYTHON in a clean subprocess wrapper to isolate CUDA_VISIBLE_DEVICES=""
            jobs_file = out_dir / f"jobs_{model_key}_{proto}.json"
            res_file = out_dir / f"res_{model_key}_{proto}.json"
            jobs_file.write_text(json.dumps(jobs))

            cli_env = os.environ.copy()
            cli_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
            cli_env["CUDA_VISIBLE_DEVICES"] = ""
            cli_env["MUJOCO_GL"] = "egl"
            cli_env["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
            cli_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
            cli_env["PYOPENGL_PLATFORM"] = "egl"
            cli_env["MPLCONFIGDIR"] = "/tmp/mpl_d101"
            cli_env["OMP_NUM_THREADS"] = "1"
            cli_env["OPENBLAS_NUM_THREADS"] = "1"
            cli_env["MKL_NUM_THREADS"] = "1"

            cli_cmd = [
                str(LIBERO_PYTHON), "-u", str(Path(__file__).resolve()),
                "--role", "client",
                "--jobs-file", str(jobs_file),
                "--res-file", str(res_file),
                "--workers", str(workers),
            ]
            subprocess.run(cli_cmd, cwd=str(REPO_ROOT), env=cli_env, check=True)
            proto_rows = json.loads(res_file.read_text())
            all_rows.extend(proto_rows)
            print(f"[ChainTelemetry:{model_key}/{proto}] Finished {len(proto_rows)} eps ({time.monotonic()-t0:.1f}s)", flush=True)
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

    atomic_write_json({"model": model_key, "elapsed_sec": round(time.monotonic() - t0, 1), "episodes": all_rows}, out_path)
    print(f"[ChainTelemetry:{model_key}] Saved {len(all_rows)} eps -> {out_path}", flush=True)
    return out_path


def summarize_paired_telemetry() -> Path:
    out_dir = D101_P0A_DIR / "chain_telemetry"
    r3 = json.loads((out_dir / "telemetry_d3_cell_reuse.json").read_text())["episodes"]
    ra = json.loads((out_dir / "telemetry_d10_diff.json").read_text())["episodes"]
    m3 = {(r["prompt_mode"], r["task"], r["layout"]): r for r in r3}
    ma = {(r["prompt_mode"], r["task"], r["layout"]): r for r in ra}
    keys = sorted(set(m3.keys()) & set(ma.keys()))

    # Paired analysis strictly on episodes where BOTH actually completed Step 1 in telemetry
    both_tel = [k for k in keys if m3[k]["step1_ever"] and ma[k]["step1_ever"]]
    both_off = [k for k in keys if m3[k]["group"] == "both_step1"]
    aonly_tel = [k for k in keys if (not m3[k]["step1_ever"]) and ma[k]["step1_ever"]]

    def _agg_model(ks: List[Any], mp: Dict[Any, Any]) -> Dict[str, Any]:
        if not ks:
            return {"n": 0}
        rs = [mp[k] for k in ks]
        t1 = [r["t_step1_first"] for r in rs if r["t_step1_first"] > 0]
        rem = [r["remaining_budget_steps"] for r in rs if r["remaining_budget_steps"] >= 0]
        d_app = [r["switch_delay_approach"] for r in rs if r["switch_delay_approach"] >= 0]
        d_eng = [r["switch_delay_engage"] for r in rs if r["switch_delay_engage"] >= 0]
        fa_all = [r["second_target_first_approach_correct"] for r in rs]
        fa_valid = [x for x in fa_all if x is not None]
        fe_all = [r["second_target_first_engage_correct"] for r in rs]
        fe_valid = [x for x in fe_all if x is not None]
        return {
            "n": len(rs),
            "sr_pct": round(100.0 * np.mean([r["success"] for r in rs]), 2),
            "step1_ever_pct": round(100.0 * np.mean([r["step1_ever"] for r in rs]), 2),
            "step1_regress_pct": round(100.0 * np.mean([r["step1_regressed"] for r in rs]), 2),
            "t_step1_mean_steps": round(float(np.mean(t1)), 1) if t1 else None,
            "t_step1_median_steps": round(float(np.median(t1)), 1) if t1 else None,
            "t_step1_mean_sec": round(float(np.mean(t1)) / 20.0, 2) if t1 else None,
            "remaining_budget_mean_steps": round(float(np.mean(rem)), 1) if rem else None,
            "remaining_budget_median_steps": round(float(np.median(rem)), 1) if rem else None,
            "remaining_budget_mean_sec": round(float(np.mean(rem)) / 20.0, 2) if rem else None,
            "second_target_first_approach_rate_all_pct": round(100.0 * np.mean([bool(x) for x in fa_all]), 2),
            "second_target_first_approach_rate_given_app_pct": round(100.0 * np.mean(fa_valid), 2) if fa_valid else None,
            "second_target_approached_any_pct": round(100.0 * len(fa_valid) / len(rs), 2),
            "second_target_first_engage_rate_all_pct": round(100.0 * np.mean([bool(x) for x in fe_all]), 2),
            "second_target_first_engage_rate_given_eng_pct": round(100.0 * np.mean(fe_valid), 2) if fe_valid else None,
            "switch_delay_approach_mean_steps": round(float(np.mean(d_app)), 1) if d_app else None,
            "switch_delay_approach_median_steps": round(float(np.median(d_app)), 1) if d_app else None,
            "switch_delay_approach_mean_sec": round(float(np.mean(d_app)) / 20.0, 2) if d_app else None,
            "switch_delay_engage_mean_steps": round(float(np.mean(d_eng)), 1) if d_eng else None,
            "switch_delay_engage_median_steps": round(float(np.median(d_eng)), 1) if d_eng else None,
            "switch_delay_engage_mean_sec": round(float(np.mean(d_eng)) / 20.0, 2) if d_eng else None,
        }

    # Paired Wilcoxon on t_step1, remaining_budget, switch_delay within both_tel
    t1_3 = np.array([m3[k]["t_step1_first"] for k in both_tel], dtype=np.float64)
    t1_a = np.array([ma[k]["t_step1_first"] for k in both_tel], dtype=np.float64)
    _, p_t1 = wilcoxon(t1_a - t1_3) if len(both_tel) >= 5 else (0.0, 1.0)

    both_app = [k for k in both_tel if m3[k]["switch_delay_approach"] >= 0 and ma[k]["switch_delay_approach"] >= 0]
    da_3 = np.array([m3[k]["switch_delay_approach"] for k in both_app], dtype=np.float64)
    da_a = np.array([ma[k]["switch_delay_approach"] for k in both_app], dtype=np.float64)
    _, p_sw_app = wilcoxon(da_a - da_3) if len(both_app) >= 5 else (0.0, 1.0)

    both_eng = [k for k in both_tel if m3[k]["switch_delay_engage"] >= 0 and ma[k]["switch_delay_engage"] >= 0]
    de_3 = np.array([m3[k]["switch_delay_engage"] for k in both_eng], dtype=np.float64)
    de_a = np.array([ma[k]["switch_delay_engage"] for k in both_eng], dtype=np.float64)
    _, p_sw_eng = wilcoxon(de_a - de_3) if len(both_eng) >= 5 else (0.0, 1.0)

    # McNemar on second_target_first_approach_correct (all) & success within both_tel
    fa3 = np.array([1 if m3[k]["second_target_first_approach_correct"] else 0 for k in both_tel])
    faa = np.array([1 if ma[k]["second_target_first_approach_correct"] else 0 for k in both_tel])
    n10_fa = int(((faa == 1) & (fa3 == 0)).sum())
    n01_fa = int(((faa == 0) & (fa3 == 1)).sum())
    p_fa = float(binomtest(n10_fa, n10_fa + n01_fa, 0.5).pvalue) if (n10_fa + n01_fa) > 0 else 1.0

    summary = {
        "n_replayed_paired": len(keys),
        "n_official_both_step1_sampled": len(both_off),
        "n_telemetry_both_step1": len(both_tel),
        "n_telemetry_d10a_only_step1": len(aonly_tel),
        "both_step1_telemetry": {
            "d3": _agg_model(both_tel, m3),
            "d10a": _agg_model(both_tel, ma),
            "paired_tests_d10a_minus_d3": {
                "t_step1_diff_steps": round(float((t1_a - t1_3).mean()), 2),
                "t_step1_wilcoxon_p": float(f"{p_t1:.3e}") if p_t1 < 1e-3 else round(float(p_t1), 5),
                "remaining_budget_diff_steps": round(float(((550 - t1_a) - (550 - t1_3)).mean()), 2),
                "second_target_first_approach_diff_pp": round(float((faa.mean() - fa3.mean()) * 100.0), 2),
                "second_target_first_approach_mcnemar_p": float(f"{p_fa:.3e}") if p_fa < 1e-3 else round(float(p_fa), 5),
                "switch_delay_approach_n_both": len(both_app),
                "switch_delay_approach_diff_steps": round(float((da_a - da_3).mean()), 2) if len(both_app) else None,
                "switch_delay_approach_wilcoxon_p": float(f"{p_sw_app:.3e}") if p_sw_app < 1e-3 else round(float(p_sw_app), 5),
                "switch_delay_engage_n_both": len(both_eng),
                "switch_delay_engage_diff_steps": round(float((de_a - de_3).mean()), 2) if len(both_eng) else None,
                "switch_delay_engage_wilcoxon_p": float(f"{p_sw_eng:.3e}") if p_sw_eng < 1e-3 else round(float(p_sw_eng), 5),
            },
        },
        "d10a_only_step1_telemetry": {
            "d10a": _agg_model(aonly_tel, ma),
        },
    }
    out_p = D101_P0A_DIR / "phase0a_chain_telemetry_summary.json"
    atomic_write_json(summary, out_p)
    print(json.dumps(summary, indent=2), flush=True)
    return out_p


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("run", "server", "client", "summarize"))
    p.add_argument("--model", type=str, default="d3_cell_reuse", choices=("d3_cell_reuse", "d10_diff"))
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--jobs-file", type=Path, default=None)
    p.add_argument("--res-file", type=Path, default=None)
    args = p.parse_args()

    if args.role == "server":
        spec = MODELS[args.model]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D3FrozenBatchedEngine(
            benchmark="chain",
            variant=args.model,
            checkpoint=spec["chain_policy_ckpt"],
            encoder_ckpt=spec["encoder_ckpt"],
            prompt_mode=args.prompt_mode,
            device=dev,
            chunk_cache_path=spec["chunk_cache"],
        )
        server = E21UnixServer(engine, args.socket, max_batch=24, coalesce_ms=4.0)
        signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))
        signal.signal(signal.SIGINT, lambda s, f: sys.exit(0))
        server.serve_forever()
    elif args.role == "client":
        jobs = json.loads(args.jobs_file.read_text())
        ctx = multiprocessing.get_context("spawn")
        rows: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
            for r in ex.map(_run_telemetry_worker, jobs):
                rows.extend(r)
        args.res_file.write_text(json.dumps(rows))
    elif args.role == "run":
        run_model_telemetry(args.model, args.egl_id, args.workers)
    elif args.role == "summarize":
        summarize_paired_telemetry()


if __name__ == "__main__":
    main()
