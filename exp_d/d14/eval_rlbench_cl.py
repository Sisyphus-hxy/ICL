#!/usr/bin/env python3
"""D14 Phase 2 — RLBench-18 Paired Closed-Loop Evaluator (450 episodes/model = 18 tasks x 25 eps).

Decoupled client-server architecture:
  - `--role server`: runs on GPU under `bpp/env/bpp-sm120/bin/python`, loads frozen
    `OnlineDINOv2P4x4Encoder` (`convention="opencv"`) + trained `DroidCompactPolicy` (`best.pt`),
    pre-projects ALL disjoint `test_prompt_pool` frozen chunks `(M, 32, 768)` onto GPU, and serves
    batched DDIM-16 predictions (`H_exec = 12` steps of 8D `[q_target(7), grip_open(1)]`) over Unix socket.
  - `--role worker`: runs on CPU under `rlbench_env/run.sh --xvfb` (CoppeliaSim V4.1.0 + PyRep +
    RLBench 1.2.0), resets each official test episode via `task.reset_to_demo(test_demo)`, executes
    unmodified `MoveArmThenGripper(JointPosition(absolute_mode=True), Discrete())` with physical joint
    limit clipping, maintains exact 20Hz->5Hz `[t-4, t]` RGB history, and logs per-episode success,
    IK/planner/simulator exceptions, joint-limit clipping, and failure taxonomy.
  - `--role driver`: spawns GPU server + parallel headless CoppeliaSim workers, supports per-episode
    resume (`ep_XX/result.json`), aggregates `rollout_results.csv` + `test_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import signal
import socket
import struct
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Wire protocol constants (stdlib-only so `--role worker` stays lightweight inside rlbench_env!)
EXEC_HORIZON_RLB = 12
ACTION_DIM_RLB = 8
PROPRIO_DIM_RLB = 8
REQ_HDR_FMT = "<ii"                      # (prompt_ep_id, step_seed)
REQ_HDR_BYTES = struct.calcsize(REQ_HDR_FMT)
PROPRIO_BYTES = PROPRIO_DIM_RLB * 4      # 8 float32
RGB_SHAPE = (2, 2, 128, 128, 3)          # [prev_5hz, cur_5hz] x [front, wrist] x 128x128x3 uint8
RGB_BYTES = int(np.prod(RGB_SHAPE))
RESP_ACT_BYTES = EXEC_HORIZON_RLB * ACTION_DIM_RLB * 4
RESP_DIAG_BYTES = 2 * 4                  # (max_w, sink_mass)
RESP_TOTAL_BYTES = RESP_ACT_BYTES + RESP_DIAG_BYTES

FRANKA_JOINT_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
FRANKA_JOINT_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:], n - got)
        if k == 0:
            raise EOFError(f"Socket closed ({got}/{n} bytes)")
        got += k
    return bytes(buf)


# =============================================================================
# SERVER ROLE (runs on GPU under bpp/env/bpp-sm120/bin/python)
# =============================================================================
def _run_server(args: argparse.Namespace) -> None:
    import threading
    import torch
    from torch.nn.attention import SDPBackend

    repo_root = Path(__file__).resolve().parent.parent.parent
    exp_root = repo_root / "exp"
    for p in (str(repo_root), str(exp_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import exp_d.d0_2_fix.policy as _d02_pol
    _d02_pol._FLASH_SDPA_PRIORITY = [
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]

    from exp_d.d0_1.p4x4_policy import OnlineDINOv2P4x4Encoder
    from exp_d.d2 import DINO_DIM, NUM_PATCHES_4X4
    from exp_d.d13.robolab.policy import load_droid_policy_from_ckpt
    from exp_d.d14 import RLBENCH_ACTION_DIM, RLBENCH_ACTION_HORIZON

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    t0 = time.monotonic()

    visual = OnlineDINOv2P4x4Encoder(device=device)
    policy, _ = load_droid_policy_from_ckpt(args.checkpoint, device=device)
    policy.eval()

    # Load disjoint test prompt chunk latents & pre-project into reader space on GPU
    manifest = json.loads(Path(args.manifest).read_text())
    c_pl = torch.load(Path(args.chunk_cache), map_location="cpu", weights_only=False)
    chunk_latents: torch.Tensor = c_pl["chunk_latents"]
    ep_chunk_spans: Dict[int, Tuple[int, int]] = c_pl["ep_chunk_spans"]

    needed_prompt_ids = sorted({int(row["prompt_ep_id"]) for row in manifest["test_eval_schedule"]})
    prompt_pre: Dict[int, torch.Tensor] = {}
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )
    with torch.inference_mode():
        for peid in needed_prompt_ids:
            co, cl = ep_chunk_spans[peid]
            pm_768 = chunk_latents[co : co + cl].to(device, dtype=torch.float32)  # (M, 32, 768)
            with amp_ctx:
                m_d = policy.project_demo_tokens(pm_768.unsqueeze(0), chunk_pad_mask=None)
            prompt_pre[peid] = m_d.squeeze(0).float().contiguous()  # (M, 32, 384)
    del c_pl, chunk_latents

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"[D14RLBServer] Ready: model={args.model} ckpt={Path(args.checkpoint).name} "
        f"test_prompts={len(prompt_pre)} dev={dev_name} startup={time.monotonic()-t0:.1f}s",
        flush=True,
    )

    lock = threading.Lock()
    queue: List[Tuple[int, int, np.ndarray, np.ndarray, threading.Event, List[bytes]]] = []
    cond = threading.Condition(lock)
    stop_flag = False

    @torch.inference_mode()
    def infer_batch(batch_items: List[Tuple[int, int, np.ndarray, np.ndarray]]) -> List[bytes]:
        B = len(batch_items)
        rgbs = np.stack([it[3] for it in batch_items], axis=0)  # (B, 2, 2, 128, 128, 3)
        front = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        wrist = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))
        # CRITICAL: RLBench front_rgb + wrist_rgb are OpenCV upright (NO vertical flip!)
        obs_flat = visual.encode_dual_camera_uint8(
            front, wrist, convention="opencv", batch_size=max(64, 2 * B), out_dtype=torch.float16
        )
        obs_4x4 = obs_flat.view(B, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()
        proprio_8d = torch.from_numpy(np.stack([it[2] for it in batch_items], axis=0)).to(
            device=device, dtype=torch.float32
        )

        mems = [prompt_pre[it[0]] for it in batch_items]
        lens = [int(m.shape[0]) for m in mems]
        M_max = max(lens)
        K = policy.latent_slots
        D_r = policy.reader_dim
        pre_pad = torch.zeros((B, M_max, K, D_r), device=device, dtype=torch.float32)
        chunk_pad_mask = torch.ones((B, M_max), device=device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            pre_pad[i, :ml] = m
            chunk_pad_mask[i, :ml] = False

        init_noise = torch.empty((B, RLBENCH_ACTION_HORIZON, RLBENCH_ACTION_DIM), dtype=torch.float32)
        for i, it in enumerate(batch_items):
            g = torch.Generator(device="cpu").manual_seed(int(it[1]) & 0xFFFFFFFF)
            init_noise[i] = torch.randn((RLBENCH_ACTION_HORIZON, RLBENCH_ACTION_DIM), generator=g)
        init_noise = init_noise.to(device, non_blocking=True)

        with amp_ctx:
            out = policy.predict_action_droid(
                obs_4x4=obs_4x4,
                proprio_8d=proprio_8d,
                precomputed_demo=pre_pad,
                chunk_pad_mask=chunk_pad_mask,
                init_noise=init_noise,
                need_weights=True,
                action_horizon=RLBENCH_ACTION_HORIZON,
            )
        act_exec = out["action_8d"][:, :EXEC_HORIZON_RLB, :].float().cpu().numpy()  # (B, 12, 8)
        max_w = out["weights"].float().max(dim=-1).values.cpu().numpy()
        sink_m = out["sink_mass"].float().cpu().numpy()

        return [
            np.ascontiguousarray(act_exec[i], dtype=np.float32).tobytes()
            + struct.pack("<ff", float(max_w[i]), float(sink_m[i]))
            for i in range(B)
        ]

    def batch_loop() -> None:
        while True:
            with cond:
                while not queue and not stop_flag:
                    cond.wait(timeout=0.05)
                if stop_flag and not queue:
                    return
                if len(queue) < args.max_batch:
                    cond.wait(timeout=0.005)
                batch = queue[: args.max_batch]
                del queue[: args.max_batch]
            resps = infer_batch([(b[0], b[1], b[2], b[3]) for b in batch])
            for b, resp in zip(batch, resps):
                b[5].append(resp)
                b[4].set()

    def handle_conn(conn: socket.socket) -> None:
        try:
            while True:
                hdr = _recv_exact(conn, REQ_HDR_BYTES)
                prompt_ep_id, step_seed = struct.unpack(REQ_HDR_FMT, hdr)
                prop_raw = _recv_exact(conn, PROPRIO_BYTES)
                rgb_raw = _recv_exact(conn, RGB_BYTES)
                proprio = np.frombuffer(prop_raw, dtype=np.float32).copy()
                rgb = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(RGB_SHAPE).copy()
                ev = threading.Event()
                holder: List[bytes] = []
                with cond:
                    queue.append((prompt_ep_id, step_seed, proprio, rgb, ev, holder))
                    cond.notify()
                ev.wait()
                conn.sendall(holder[0])
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()

    sock_path = Path(args.socket)
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(64)

    def _on_sig(signum, frame):
        nonlocal stop_flag
        stop_flag = True
        try:
            srv.close()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    bt = threading.Thread(target=batch_loop, daemon=True)
    bt.start()
    try:
        while not stop_flag:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
    finally:
        stop_flag = True
        with cond:
            cond.notify_all()
        try:
            srv.close()
        except OSError:
            pass
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass


# =============================================================================
# WORKER ROLE (runs on CPU under rlbench_env/run.sh --xvfb)
# =============================================================================
def _run_worker(args: argparse.Namespace) -> None:
    from pyrep.const import RenderMode
    from pyrep.errors import ConfigurationPathError, IKError
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import JointPosition
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.output)
    archive_root = Path(args.archive_root)
    manifest = json.loads(Path(args.manifest).read_text())
    all_tasks_order = list(manifest["tasks"])

    sched_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in manifest["test_eval_schedule"]:
        sched_by_task[row["task"]].append(row)

    tasks = list(args.tasks)
    todo_by_task: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks:
        rem = [
            row
            for row in sched_by_task[t]
            if not (out_dir / t / f"ep_{int(row['test_ep_idx']):02d}" / "result.json").is_file()
        ]
        if rem:
            todo_by_task[t] = rem
    if not todo_by_task:
        return

    obs_cfg = ObservationConfig()
    obs_cfg.set_all(False)
    obs_cfg.front_camera.rgb = True
    obs_cfg.front_camera.image_size = (128, 128)
    obs_cfg.front_camera.render_mode = RenderMode.OPENGL
    obs_cfg.wrist_camera.rgb = True
    obs_cfg.wrist_camera.image_size = (128, 128)
    obs_cfg.wrist_camera.render_mode = RenderMode.OPENGL
    obs_cfg.joint_positions = True
    obs_cfg.gripper_pose = True
    obs_cfg.gripper_open = True
    obs_cfg.task_low_dim_state = True

    env = Environment(
        action_mode=MoveArmThenGripper(
            arm_action_mode=JointPosition(absolute_mode=True),
            gripper_action_mode=Discrete(),
        ),
        obs_config=obs_cfg,
        headless=True,
    )
    env.launch()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(args.socket))

    def _pair_rgb(o: Any) -> np.ndarray:
        return np.stack(
            [np.asarray(o.front_rgb, dtype=np.uint8), np.asarray(o.wrist_rgb, dtype=np.uint8)],
            axis=0,
        )

    def _proprio8(o: Any) -> np.ndarray:
        jp = np.asarray(o.joint_positions, dtype=np.float32).reshape(7)
        go = np.float32(1.0 if float(o.gripper_open) > 0.5 else 0.0)
        return np.concatenate([jp, [go]]).astype(np.float32)

    try:
        for tname, rem_rows in todo_by_task.items():
            task_idx = all_tasks_order.index(tname)
            task_env = env.get_task(name_to_task_class(tname))
            zpath = archive_root / "test" / f"{tname}.zip"
            with zipfile.ZipFile(zpath, "r") as zf:
                for row_s in rem_rows:
                    t0 = time.monotonic()
                    ei = int(row_s["test_ep_idx"])
                    var_num = int(row_s["variation"])
                    prompt_ep_id = int(row_s["prompt_ep_id"])

                    prefix = f"{tname}/all_variations/episodes/episode{ei}/"
                    with zf.open(prefix + "low_dim_obs.pkl") as f:
                        test_demo = pickle.load(f)
                    with zf.open(prefix + "variation_number.pkl") as f:
                        v_check = int(pickle.load(f))
                    assert v_check == var_num

                    sim_exceptions = 0
                    ik_errors = 0
                    planner_errors = 0
                    joint_clip_steps = 0
                    reset_exception = False

                    try:
                        task_env.set_variation(var_num)
                        _, obs = task_env.reset_to_demo(test_demo)
                    except Exception as exc:
                        reset_exception = True
                        sim_exceptions += 1
                        row = {
                            "task": tname,
                            "test_ep_idx": ei,
                            "variation": var_num,
                            "prompt_ep_id": prompt_ep_id,
                            "prompt_role": row_s["prompt_role"],
                            "demo_len": int(len(test_demo)),
                            "max_steps": 0,
                            "success": False,
                            "steps": 0,
                            "ik_errors": 0,
                            "planner_errors": 0,
                            "sim_exceptions": 1,
                            "reset_exception": True,
                            "joint_clip_steps": 0,
                            "gripper_toggles": 0,
                            "max_eef_disp_m": 0.0,
                            "max_joint_disp_rad": 0.0,
                            "mean_max_w": 0.0,
                            "mean_sink_mass": 0.0,
                            "failure_type": "sim_reset_exception",
                            "exception_msg": str(exc)[:200],
                            "wall_sec": round(time.monotonic() - t0, 2),
                        }
                        rpath = out_dir / tname / f"ep_{ei:02d}" / "result.json"
                        rpath.parent.mkdir(parents=True, exist_ok=True)
                        tmp = rpath.with_suffix(".tmp")
                        tmp.write_text(json.dumps(row, indent=2) + "\n")
                        tmp.replace(rpath)
                        continue

                    init_eef = np.asarray(obs.gripper_pose[:3], dtype=np.float64).copy()
                    init_jp = np.asarray(obs.joint_positions, dtype=np.float64).copy()
                    max_eef_disp = 0.0
                    max_joint_disp = 0.0
                    prev_grip = float(obs.gripper_open > 0.5)
                    grip_toggles = 0

                    # Exact 20Hz rolling RGB ring buffer so hist[-5] = t-4 (prev_5hz), hist[-1] = t (cur_5hz)!
                    p0 = _pair_rgb(obs)
                    hist_20hz = [p0, p0, p0, p0, p0]

                    demo_len = len(test_demo)
                    max_steps = min(int(args.max_steps), max(160, int(1.5 * demo_len) + 60))

                    steps = 0
                    replan_idx = 0
                    succ = False
                    max_w_list: List[float] = []
                    sink_list: List[float] = []
                    exc_msg = ""

                    while not succ and steps < max_steps:
                        step_seed = (
                            (args.seed_base * 100_000) + (task_idx * 5_000) + (ei * 100) + replan_idx
                        ) & 0x7FFFFFFF
                        rgb_2 = np.stack([hist_20hz[-5], hist_20hz[-1]], axis=0).astype(np.uint8, copy=False)
                        prop = _proprio8(obs)
                        hdr = struct.pack(REQ_HDR_FMT, int(prompt_ep_id), int(step_seed))
                        sock.sendall(
                            hdr
                            + np.ascontiguousarray(prop, dtype=np.float32).tobytes()
                            + np.ascontiguousarray(rgb_2, dtype=np.uint8).tobytes()
                        )
                        raw = _recv_exact(sock, RESP_TOTAL_BYTES)
                        chunk = np.frombuffer(raw[:RESP_ACT_BYTES], dtype=np.float32).reshape(
                            EXEC_HORIZON_RLB, ACTION_DIM_RLB
                        ).copy()
                        diag = np.frombuffer(raw[RESP_ACT_BYTES:], dtype=np.float32)
                        max_w_list.append(float(diag[0]))
                        sink_list.append(float(diag[1]))
                        replan_idx += 1

                        for a8 in chunk:
                            q_raw = np.asarray(a8[:7], dtype=np.float64)
                            if not np.isfinite(q_raw).all():
                                sim_exceptions += 1
                                exc_msg = "non_finite_policy_action"
                                steps += 1
                                if steps >= max_steps:
                                    break
                                continue
                            q_cmd = np.clip(q_raw, FRANKA_JOINT_LO, FRANKA_JOINT_HI)
                            if not np.allclose(q_cmd, q_raw, atol=1e-6):
                                joint_clip_steps += 1
                            grip_cmd = 1.0 if float(a8[7]) > 0.5 else 0.0
                            act_env = np.concatenate([q_cmd, [grip_cmd]]).astype(np.float32)
                            try:
                                obs, rew, term = task_env.step(act_env)
                            except IKError as exc:
                                ik_errors += 1
                                exc_msg = f"IKError: {exc}"[:200]
                                steps += 1
                                if steps >= max_steps:
                                    break
                                continue
                            except ConfigurationPathError as exc:
                                planner_errors += 1
                                exc_msg = f"ConfigurationPathError: {exc}"[:200]
                                steps += 1
                                if steps >= max_steps:
                                    break
                                continue
                            except InvalidActionError as exc:
                                msg_s = str(exc)
                                if "IK" in msg_s or "Jacobian" in msg_s:
                                    ik_errors += 1
                                elif "path" in msg_s.lower() or "workspace" in msg_s.lower():
                                    planner_errors += 1
                                else:
                                    sim_exceptions += 1
                                exc_msg = f"InvalidActionError: {msg_s}"[:200]
                                steps += 1
                                if steps >= max_steps:
                                    break
                                continue
                            except Exception as exc:
                                sim_exceptions += 1
                                exc_msg = f"{type(exc).__name__}: {exc}"[:200]
                                steps += 1
                                if steps >= max_steps:
                                    break
                                continue

                            hist_20hz.append(_pair_rgb(obs))
                            if len(hist_20hz) > 5:
                                hist_20hz.pop(0)
                            steps += 1

                            cur_eef = np.asarray(obs.gripper_pose[:3], dtype=np.float64)
                            cur_jp = np.asarray(obs.joint_positions, dtype=np.float64)
                            d_eef = float(np.linalg.norm(cur_eef - init_eef))
                            d_jp = float(np.linalg.norm(cur_jp - init_jp))
                            if d_eef > max_eef_disp:
                                max_eef_disp = d_eef
                            if d_jp > max_joint_disp:
                                max_joint_disp = d_jp

                            cur_g = float(obs.gripper_open > 0.5)
                            if abs(cur_g - prev_grip) > 0.5:
                                grip_toggles += 1
                                prev_grip = cur_g

                            if float(rew) > 0.5:
                                succ = True
                                break
                            if steps >= max_steps:
                                break

                    total_ctrl_exc = ik_errors + planner_errors + sim_exceptions
                    if succ:
                        ftype = "success"
                    elif total_ctrl_exc > 0 and total_ctrl_exc >= max(5, steps // 5):
                        if ik_errors >= planner_errors and ik_errors >= sim_exceptions:
                            ftype = "ik_exception"
                        elif planner_errors >= sim_exceptions:
                            ftype = "planner_exception"
                        else:
                            ftype = "sim_exception"
                    elif max_eef_disp < 0.05:
                        ftype = "stalled_no_motion"
                    else:
                        ftype = "policy_timeout_active"

                    row = {
                        "task": tname,
                        "test_ep_idx": ei,
                        "variation": var_num,
                        "prompt_ep_id": prompt_ep_id,
                        "prompt_role": row_s["prompt_role"],
                        "demo_len": int(demo_len),
                        "max_steps": int(max_steps),
                        "success": bool(succ),
                        "steps": int(steps),
                        "ik_errors": int(ik_errors),
                        "planner_errors": int(planner_errors),
                        "sim_exceptions": int(sim_exceptions),
                        "reset_exception": bool(reset_exception),
                        "joint_clip_steps": int(joint_clip_steps),
                        "gripper_toggles": int(grip_toggles),
                        "max_eef_disp_m": round(max_eef_disp, 4),
                        "max_joint_disp_rad": round(max_joint_disp, 4),
                        "mean_max_w": round(float(np.mean(max_w_list)) if max_w_list else 0.0, 5),
                        "mean_sink_mass": round(float(np.mean(sink_list)) if sink_list else 0.0, 5),
                        "failure_type": ftype,
                        "exception_msg": exc_msg,
                        "wall_sec": round(time.monotonic() - t0, 2),
                    }
                    rpath = out_dir / tname / f"ep_{ei:02d}" / "result.json"
                    rpath.parent.mkdir(parents=True, exist_ok=True)
                    tmp = rpath.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row, indent=2) + "\n")
                    tmp.replace(rpath)
                    print(
                        f"  [D14Worker:{args.model}] {tname}/ep{ei:02d} (v={var_num}) -> "
                        f"succ={int(succ)} steps={steps}/{max_steps} exc={total_ctrl_exc} "
                        f"disp={max_eef_disp:.2f}m sink={row['mean_sink_mass']:.3f} ({row['wall_sec']:.1f}s)",
                        flush=True,
                    )
    finally:
        sock.close()
        env.shutdown()


# =============================================================================
# DRIVER ROLE (orchestrates GPU server + parallel headless CoppeliaSim workers)
# =============================================================================
def _run_driver(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    exp_root = repo_root / "exp"
    for p in (str(repo_root), str(exp_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from exp_d.d14 import (
        DEFAULT_SEED,
        PERACT_18_TASKS,
        RLBENCH_ARCHIVE_ROOT,
        RLBENCH_RUN_SH,
        TRAIN_PYTHON,
        chunk_cache_path,
        ensure_dirs,
        eval_dir,
        policy_dir,
        split_manifest_path,
    )

    ensure_dirs()
    ckpt = args.checkpoint or (policy_dir(args.model, args.seed) / "best.pt")
    cc = args.chunk_cache or chunk_cache_path(args.model, args.seed)
    man_p = args.manifest or split_manifest_path()
    out_dir = args.output or eval_dir(args.model, args.seed)
    assert ckpt.is_file(), f"Missing policy checkpoint: {ckpt}"
    assert cc.is_file(), f"Missing frozen chunk cache: {cc}"
    assert man_p.is_file(), f"Missing split manifest: {man_p}"

    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file() and (out_dir / "rollout_results.csv").is_file() and not args.overwrite:
        s = json.loads(summary_path.read_text())
        if int(s.get("trials", 0)) == len(PERACT_18_TASKS) * 25:
            print(
                f"[D14Eval] Skipping completed {args.model}/s{args.seed}: "
                f"SR={s['successes']}/{s['trials']} ({100*s['success_rate']:.2f}%)",
                flush=True,
            )
            return

    t_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(args.tasks) if args.tasks else list(PERACT_18_TASKS)

    # Check if all 450 episode JSONs already exist (aggregation-only resume)
    manifest = json.loads(man_p.read_text())
    sched = [r for r in manifest["test_eval_schedule"] if r["task"] in set(tasks)]
    missing_tasks = sorted({
        r["task"]
        for r in sched
        if not (out_dir / r["task"] / f"ep_{int(r['test_ep_idx']):02d}" / "result.json").is_file()
    })

    if missing_tasks:
        sock_path = Path(f"/tmp/d14_rlb_{args.model}_s{args.seed}_{os.getpid()}.sock")
        if sock_path.exists():
            sock_path.unlink()

        srv_env = os.environ.copy()
        srv_env["PYTHONPATH"] = f"{repo_root}:{exp_root}"
        srv_env["OMP_NUM_THREADS"] = "4"
        srv_env["OPENBLAS_NUM_THREADS"] = "1"
        srv_cmd = [
            str(TRAIN_PYTHON),
            "-u",
            "-m",
            "exp_d.d14.eval_rlbench_cl",
            "--role", "server",
            "--model", args.model,
            "--checkpoint", str(ckpt),
            "--chunk-cache", str(cc),
            "--manifest", str(man_p),
            "--socket", str(sock_path),
            "--max-batch", str(args.max_batch),
        ]
        srv_log = out_dir / "server.log"
        with open(srv_log, "w") as f_log:
            srv_proc = subprocess.Popen(srv_cmd, cwd=str(repo_root), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT)

        try:
            t0 = time.monotonic()
            while not sock_path.exists():
                if srv_proc.poll() is not None:
                    txt = srv_log.read_text()[-2500:] if srv_log.is_file() else ""
                    raise RuntimeError(f"D14 server exited prematurely (code={srv_proc.returncode}):\n{txt}")
                if time.monotonic() - t0 > 240:
                    raise TimeoutError(f"D14 server timed out creating {sock_path}")
                time.sleep(0.5)

            n_workers = min(int(args.workers), len(missing_tasks))
            task_shards: List[List[str]] = [[] for _ in range(n_workers)]
            for i, t in enumerate(missing_tasks):
                task_shards[i % n_workers].append(t)

            w_env = os.environ.copy()
            w_env["PYTHONPATH"] = f"{repo_root}:{exp_root}"
            w_env["CUDA_VISIBLE_DEVICES"] = ""
            w_env["OMP_NUM_THREADS"] = "1"
            w_env["OPENBLAS_NUM_THREADS"] = "1"

            procs = []
            w_logs = []
            for wi, shard_tasks in enumerate(task_shards):
                wlog = out_dir / f"worker_{wi}.log"
                lf = open(wlog, "w")
                w_logs.append((wlog, lf))
                w_cmd = [
                    "bash",
                    str(RLBENCH_RUN_SH),
                    "--xvfb",
                    "python",
                    "-u",
                    "-m",
                    "exp_d.d14.eval_rlbench_cl",
                    "--role", "worker",
                    "--model", args.model,
                    "--socket", str(sock_path),
                    "--output", str(out_dir),
                    "--archive-root", str(RLBENCH_ARCHIVE_ROOT),
                    "--manifest", str(man_p),
                    "--max-steps", str(args.max_steps),
                    "--seed-base", str(args.seed_base),
                    "--tasks",
                    *shard_tasks,
                ]
                p = subprocess.Popen(w_cmd, cwd=str(repo_root), env=w_env, stdout=lf, stderr=subprocess.STDOUT)
                procs.append((wi, p))
                time.sleep(1.0)  # Stagger Xvfb / CoppeliaSim startup cleanly

            failed = []
            for wi, p in procs:
                rc = p.wait()
                w_logs[wi][1].close()
                if rc != 0:
                    failed.append((wi, rc, w_logs[wi][0].read_text()[-1500:]))
            if failed:
                raise RuntimeError(f"D14 worker(s) failed: {failed}")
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

    # Aggregate results strictly in canonical (task, test_ep_idx) order
    all_rows: List[Dict[str, Any]] = []
    for row_s in sched:
        rp = out_dir / row_s["task"] / f"ep_{int(row_s['test_ep_idx']):02d}" / "result.json"
        if rp.is_file():
            all_rows.append(json.loads(rp.read_text()))
    all_rows.sort(key=lambda r: (r["task"], int(r["test_ep_idx"])))
    assert len(all_rows) == len(sched), f"Incomplete eval: {len(all_rows)}/{len(sched)} episodes"

    with open(out_dir / "rollout_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    n_total = len(all_rows)
    n_succ = sum(1 for r in all_rows if r["success"])
    fail_counts = dict(Counter(r["failure_type"] for r in all_rows))

    per_task: Dict[str, Any] = {}
    task_srs: List[float] = []
    for t in tasks:
        tr = [r for r in all_rows if r["task"] == t]
        if not tr:
            continue
        sr = sum(1 for r in tr if r["success"]) / len(tr)
        task_srs.append(sr)
        per_task[t] = {
            "trials": len(tr),
            "successes": sum(1 for r in tr if r["success"]),
            "success_rate": round(sr, 6),
            "success_rate_pct": round(100.0 * sr, 2),
            "ik_errors_total": sum(int(r["ik_errors"]) for r in tr),
            "planner_errors_total": sum(int(r["planner_errors"]) for r in tr),
            "sim_exceptions_total": sum(int(r["sim_exceptions"]) for r in tr),
            "joint_clip_steps_total": sum(int(r["joint_clip_steps"]) for r in tr),
            "mean_eef_disp_m": round(float(np.mean([r["max_eef_disp_m"] for r in tr])), 3),
            "mean_sink_mass": round(float(np.mean([r["mean_sink_mass"] for r in tr])), 4),
            "failure_types": dict(Counter(r["failure_type"] for r in tr)),
        }

    summary = {
        "benchmark": "rlbench_18_peract",
        "model": args.model,
        "seed": int(args.seed),
        "checkpoint": str(ckpt),
        "action_mode": "MoveArmThenGripper(JointPosition(absolute_mode=True), Discrete())",
        "exec_horizon": EXEC_HORIZON_RLB,
        "trials": n_total,
        "successes": n_succ,
        "success_rate": round(n_succ / max(n_total, 1), 6),
        "success_rate_pct": round(100.0 * n_succ / max(n_total, 1), 2),
        "macro_task_sr": round(float(np.mean(task_srs)) if task_srs else 0.0, 6),
        "macro_task_sr_pct": round(100.0 * float(np.mean(task_srs)) if task_srs else 0.0, 2),
        "exceptions_summary": {
            "ik_errors_total": sum(int(r["ik_errors"]) for r in all_rows),
            "planner_errors_total": sum(int(r["planner_errors"]) for r in all_rows),
            "sim_exceptions_total": sum(int(r["sim_exceptions"]) for r in all_rows),
            "episodes_with_any_exception": sum(
                1 for r in all_rows
                if (int(r["ik_errors"]) + int(r["planner_errors"]) + int(r["sim_exceptions"])) > 0
            ),
            "joint_clip_steps_total": sum(int(r["joint_clip_steps"]) for r in all_rows),
            "episodes_with_joint_clip": sum(1 for r in all_rows if int(r["joint_clip_steps"]) > 0),
        },
        "mean_max_w": round(float(np.mean([r["mean_max_w"] for r in all_rows])), 5),
        "mean_sink_mass": round(float(np.mean([r["mean_sink_mass"] for r in all_rows])), 5),
        "failure_types": fail_counts,
        "per_task": per_task,
        "wall_seconds": round(time.monotonic() - t_start, 1),
    }
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(summary_path)
    print(
        f"[D14RLBCL DONE] {args.model}/s{args.seed}: SR={n_succ}/{n_total} "
        f"({summary['success_rate_pct']:.2f}%), Macro={summary['macro_task_sr_pct']:.2f}%, "
        f"exc={summary['exceptions_summary']['episodes_with_any_exception']}, "
        f"fails={fail_counts}, wall={summary['wall_seconds']}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, default="driver", choices=("driver", "server", "worker"))
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--archive-root", type=Path, default=None)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--max-steps", type=int, default=950)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--seed-base", type=int, default=4000)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        _run_server(args)
    elif args.role == "worker":
        _run_worker(args)
    else:
        _run_driver(args)


if __name__ == "__main__":
    main()
