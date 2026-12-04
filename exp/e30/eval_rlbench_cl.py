"""Benchmark B (RLBench-18 PerAct) Closed-Loop Policy Server & Parallel CoppeliaSim Evaluator.

Decoupled client-server design:
  - `--role server`: runs on GPU under `TRAIN_PYTHON` (`bpp-sm120`), loads the trained E30
    RLBench downstream `X_Res_Vis` policy + frozen E29 `LocalBehaviorEncoder` (`A_base` or
    `B_reuse`) + frozen `BPPVisualEncoder` (`convention="opencv"` for RLBench `front_rgb` +
    `wrist_rgb`!), pre-encodes prompt Demo memories strictly from RLBench `train` episodes,
    and serves deterministic 16-step physical delta EEF action chunks over a Unix socket.
  - `--role worker`: runs under `rlbench_env/run.sh` (headless CoppeliaSim V4.1.0 + PyRep +
    RLBench 1.2.0 + `xvfb-run`), resets each held-out `test` episode to its exact PerAct
    initial state via `task.reset_to_demo(test_demo)`, executes `EXEC_HORIZON=8` world-frame
    delta EEF steps via `EndEffectorPoseViaIK(absolute_mode=False, frame='world')` +
    `Discrete()` gripper, and records exact per-episode success and failure modes.
  - `--role driver`: launches server + parallel headless worker processes across the 18 tasks,
    aggregates per-task Macro SR and overall Micro SR, and writes `test_summary.json` + CSV.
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
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

# NOTE: Heavy torch / e29 imports are placed inside server-only functions so `--role worker`
# runs cleanly inside `rlbench_env/env` without needing `timm` / `diffusers` / `bpp` deps!

EXEC_HORIZON_RLB = 8
REQ_HDR_FMT = "<iiii"  # (prompt_ep_idx, step_seed, override_slot, reserved)
REQ_HDR_BYTES = struct.calcsize(REQ_HDR_FMT)
RGB_SHAPE = (2, 2, 128, 128, 3)  # 2 steps x 2 cams (front, wrist) x 128x128x3 uint8
RGB_BYTES = int(np.prod(RGB_SHAPE))
RESP_ACT_BYTES = EXEC_HORIZON_RLB * 7 * 4
RESP_DIAG_BYTES = 2 * 4
RESP_TOTAL_BYTES = RESP_ACT_BYTES + RESP_DIAG_BYTES

PERACT_18_TASKS = [
    "close_jar",
    "insert_onto_square_peg",
    "light_bulb_in",
    "meat_off_grill",
    "open_drawer",
    "place_cups",
    "place_shape_in_shape_sorter",
    "place_wine_at_rack_location",
    "push_buttons",
    "put_groceries_in_cupboard",
    "put_item_in_drawer",
    "put_money_in_safe",
    "reach_and_drag",
    "slide_block_to_color_target",
    "stack_blocks",
    "stack_cups",
    "sweep_to_dustpan_of_size",
    "turn_tap",
]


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


def select_rlbench_prompt_episode(
    task: str,
    variation: int,
    train_eps_by_task: Dict[str, List[Dict[str, Any]]],
) -> int:
    """Deterministically choose a prompt demo from RLBench `train` split (NEVER test!).

    Prefers the first train episode with matching `variation`; otherwise falls back to the
    first train episode of the same task. 100% identical for A_base and B_reuse.
    """
    cands = train_eps_by_task[task]
    for e in cands:
        if int(e["variation"]) == int(variation):
            return int(e["ep_idx"])
    return int(cands[0]["ep_idx"])


def delta_7d_to_rlbench_ik_8d(
    act7: np.ndarray,
    max_dpos_m: float = 0.06,
    max_drot_rad: float = 0.40,
) -> np.ndarray:
    """Convert physical 7D `[dx_m, dy_m, dz_m, rotvec(3), grip_signed]` -> RLBench 8D IK action."""
    dpos = np.asarray(act7[:3], dtype=np.float64).copy()
    pnorm = float(np.linalg.norm(dpos))
    if pnorm > max_dpos_m:
        dpos *= max_dpos_m / pnorm

    drot = np.asarray(act7[3:6], dtype=np.float64).copy()
    rnorm = float(np.linalg.norm(drot))
    if rnorm > max_drot_rad:
        drot *= max_drot_rad / rnorm
    dq = Rotation.from_rotvec(drot).as_quat()  # xyzw unit quaternion
    dq = dq / max(float(np.linalg.norm(dq)), 1e-12)
    grip = 1.0 if float(act7[6]) > 0.0 else 0.0
    return np.concatenate([dpos, dq, [grip]]).astype(np.float32)


# =============================================================================
# SERVER ROLE (runs under TRAIN_PYTHON with GPU)
# =============================================================================
def _run_server(args: argparse.Namespace) -> None:
    import threading
    import torch
    from e5.actions import extract_exec_actions
    from e5.vision import BPPVisualEncoder
    from e20 import BEHAVIOR_STRIDE, BPP_CKPT
    from e20.encoders import encode_demo_clips_from_features
    from e29.policy_server import load_e29_policy_from_ckpt
    from . import E30_CACHE_DIR, EMBED_DIM
    RLBENCH_CACHE_DIR = E30_CACHE_DIR / "rlbench"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    t0 = time.monotonic()

    visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()
    policy, encoder, payload = load_e29_policy_from_ckpt(args.checkpoint, device=device)
    assert encoder is not None
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    eps = json.loads((RLBENCH_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    el = np.load(RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)

    # Pre-encode ALL 270 RLBench train demos onto GPU (~2s total!)
    prompt_memories: Dict[int, Dict[str, Any]] = {}
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )
    with torch.inference_mode():
        for e in eps:
            if e["fold"] != "train":
                continue
            ei = int(e["ep_idx"])
            lo, hi = int(fo[ei]), int(fo[ei] + el[ei])
            feats_gpu = torch.from_numpy(np.array(ff[lo:hi], copy=True)).to(device, dtype=torch.float32)
            h_mem, b_mem, _ = encode_demo_clips_from_features(
                encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=use_bf16
            )
            with amp_ctx:
                k_d, v_d = policy.precompute_demo(h_mem.unsqueeze(0), b_mem.unsqueeze(0))
            prompt_memories[ei] = {
                "h_mem": h_mem.contiguous(),
                "b_mem": b_mem.contiguous(),
                "pre": (k_d.squeeze(0).float().contiguous(), v_d.squeeze(0).float().contiguous()),
            }

    print(
        f"[E30RLBServer] Ready: ckpt={Path(args.checkpoint).name} train_prompts={len(prompt_memories)} "
        f"dev={device} startup={time.monotonic()-t0:.1f}s",
        flush=True,
    )

    lock = threading.Lock()
    queue: List[Tuple[int, int, int, np.ndarray, threading.Event, List[bytes]]] = []
    cond = threading.Condition(lock)
    stop_flag = False

    @torch.inference_mode()
    def infer_batch(batch_items: List[Tuple[int, int, int, np.ndarray]]) -> List[bytes]:
        B = len(batch_items)
        all_front = np.concatenate([it[3][:, 0] for it in batch_items], axis=0)
        all_wrist = np.concatenate([it[3][:, 1] for it in batch_items], axis=0)
        # CRITICAL: RLBench RGB is upright OpenCV (NO OpenGL vertical flip!)
        q_feats = visual.encode_dual_camera_uint8(
            all_front,
            all_wrist,
            convention="opencv",
            batch_size=max(64, 2 * B),
            autocast_dtype=torch.float16 if device.type == "cuda" else None,
        )
        h_q = q_feats.view(B, 2, 2, EMBED_DIM).reshape(B, 4, EMBED_DIM).float()

        mems = [prompt_memories[it[0]] for it in batch_items]
        lens = [int(m["h_mem"].shape[0]) for m in mems]
        M_max = max(lens)
        mem_pad_mask = torch.zeros((B, M_max), dtype=torch.bool, device=device)
        k_pad = torch.zeros((B, M_max * 4, EMBED_DIM), dtype=torch.float32, device=device)
        v_pad = torch.zeros((B, M_max * 4, EMBED_DIM), dtype=torch.float32, device=device)
        h_mem_pad = torch.zeros((B, M_max, 4, EMBED_DIM), dtype=torch.float32, device=device)
        b_mem_pad = torch.zeros((B, M_max, 4, EMBED_DIM), dtype=torch.float32, device=device)
        for i, m in enumerate(mems):
            L = lens[i]
            h_mem_pad[i, :L] = m["h_mem"]
            b_mem_pad[i, :L] = m["b_mem"]
            k_d, v_d = m["pre"]
            k_pad[i, : L * 4] = k_d
            v_pad[i, : L * 4] = v_d
            if L < M_max:
                mem_pad_mask[i, L:] = True

        init_noise = torch.empty((B, 16, 10), dtype=torch.float32)
        for i, it in enumerate(batch_items):
            g = torch.Generator(device="cpu").manual_seed(int(it[1]) & 0xFFFFFFFF)
            init_noise[i] = torch.randn((16, 10), generator=g)
        init_noise = init_noise.to(device)
        no_demo = all(it[2] == -2 for it in batch_items)

        with amp_ctx:
            out = policy.predict_action(
                h_q,
                h_mem_pad,
                b_mem_pad,
                mem_pad_mask=mem_pad_mask,
                init_noise=init_noise,
                no_demo=no_demo,
                precomputed_demo=(k_pad, v_pad),
                need_weights=True,
            )

        act7 = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON_RLB).cpu().numpy()
        max_w, arg_w = out["weights"].float().max(dim=-1)
        max_w_np = max_w.cpu().numpy()
        arg_w_np = arg_w.cpu().numpy()
        return [
            np.ascontiguousarray(act7[i], dtype=np.float32).tobytes()
            + struct.pack("<ff", float(arg_w_np[i]), float(max_w_np[i]))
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
                    cond.wait(timeout=0.004)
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
                prompt_ep, step_seed, override_slot, _ = struct.unpack(REQ_HDR_FMT, hdr)
                rgb_raw = _recv_exact(conn, RGB_BYTES)
                rgb = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(RGB_SHAPE).copy()
                ev = threading.Event()
                holder: List[bytes] = []
                with cond:
                    queue.append((prompt_ep, step_seed, override_slot, rgb, ev, holder))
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

    bt = threading.Thread(target=batch_loop, daemon=True)
    bt.start()
    try:
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=handle_conn, args=(conn,), daemon=True).start()
    finally:
        stop_flag = True
        with cond:
            cond.notify_all()
        srv.close()


# =============================================================================
# WORKER ROLE (runs under rlbench_env/run.sh inside xvfb + CoppeliaSim)
# =============================================================================
def _run_worker(args: argparse.Namespace) -> None:
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaIK
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.observation_config import ObservationConfig
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.output)
    archive_root = Path(args.archive_root)
    episodes_meta = json.loads(Path(args.episodes_json).read_text())
    train_by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in episodes_meta:
        if e["fold"] == "train":
            train_by_task[e["task"]].append(e)

    tasks = list(args.tasks)
    ep_indices = list(range(args.n_episodes))

    # Skip already finished task/episodes
    todo_by_task: Dict[str, List[int]] = {}
    for t in tasks:
        rem = [ei for ei in ep_indices if not (out_dir / t / f"ep_{ei:02d}" / "result.json").is_file()]
        if rem:
            todo_by_task[t] = rem
    if not todo_by_task:
        return

    obs_cfg = ObservationConfig()
    obs_cfg.set_all(False)
    obs_cfg.front_camera.rgb = True
    obs_cfg.front_camera.image_size = (128, 128)
    obs_cfg.wrist_camera.rgb = True
    obs_cfg.wrist_camera.image_size = (128, 128)
    obs_cfg.gripper_pose = True
    obs_cfg.gripper_open = True
    obs_cfg.task_low_dim_state = True

    env = Environment(
        action_mode=MoveArmThenGripper(
            arm_action_mode=EndEffectorPoseViaIK(absolute_mode=True, frame="world", collision_checking=False),
            gripper_action_mode=Discrete(),
        ),
        obs_config=obs_cfg,
        headless=True,
    )
    env.launch()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(str(args.socket))
    try:
        for tname, rem_eps in todo_by_task.items():
            task_idx = PERACT_18_TASKS.index(tname)
            task_env = env.get_task(name_to_task_class(tname))
            zpath = archive_root / "test" / f"{tname}.zip"
            with zipfile.ZipFile(zpath, "r") as zf:
                for ei in rem_eps:
                    t0 = time.monotonic()
                    prefix = f"{tname}/all_variations/episodes/episode{ei}/"
                    with zf.open(prefix + "low_dim_obs.pkl") as f:
                        test_demo = pickle.load(f)
                    with zf.open(prefix + "variation_number.pkl") as f:
                        var_num = int(pickle.load(f))

                    prompt_ep_idx = select_rlbench_prompt_episode(tname, var_num, train_by_task)
                    task_env.set_variation(var_num)
                    _, obs = task_env.reset_to_demo(test_demo)

                    init_eef = np.asarray(obs.gripper_pose[:3], dtype=np.float64).copy()
                    p_ref = obs.gripper_pose[:3].astype(np.float64).copy()
                    r_ref = Rotation.from_quat(obs.gripper_pose[3:7].astype(np.float64))
                    max_eef_disp = 0.0
                    prev_grip = float(obs.gripper_open > 0.5)
                    grip_toggles = 0

                    def _pair(o: Any) -> np.ndarray:
                        return np.stack(
                            [np.asarray(o.front_rgb, dtype=np.uint8), np.asarray(o.wrist_rgb, dtype=np.uint8)],
                            axis=0,
                        )

                    hist = [_pair(obs), _pair(obs)]
                    demo_len = len(test_demo)
                    max_steps = min(int(args.max_steps), max(120, int(1.5 * demo_len) + 40))

                    steps = 0
                    replan_idx = 0
                    ik_errors = 0
                    succ = False
                    max_w_list: List[float] = []

                    while not succ and steps < max_steps:
                        step_seed = ((args.seed_base * 100_000) + (task_idx * 5_000) + (ei * 100) + replan_idx) & 0x7FFFFFFF
                        override_slot = -2 if args.no_demo else -1
                        rgb = np.stack([hist[0], hist[1]], axis=0).astype(np.uint8, copy=False)
                        hdr = struct.pack(REQ_HDR_FMT, int(prompt_ep_idx), int(step_seed), int(override_slot), 0)
                        sock.sendall(hdr + np.ascontiguousarray(rgb).tobytes())
                        raw = _recv_exact(sock, RESP_TOTAL_BYTES)
                        chunk = np.frombuffer(raw[:RESP_ACT_BYTES], dtype=np.float32).reshape(EXEC_HORIZON_RLB, 7).copy()
                        diag = np.frombuffer(raw[RESP_ACT_BYTES:], dtype=np.float32)
                        max_w_list.append(float(diag[1]))
                        replan_idx += 1

                        for a7 in chunk:
                            # Integrate predicted physical world-frame delta into a continuous soft-clamped
                            # absolute target pose to eliminate EndEffectorPoseViaIK's atol=0.01 joint deadband!
                            dpos = np.asarray(a7[:3], dtype=np.float64).copy()
                            pnorm = float(np.linalg.norm(dpos))
                            if pnorm > 0.05:
                                dpos *= 0.05 / pnorm
                            drot = np.asarray(a7[3:6], dtype=np.float64).copy()
                            rnorm = float(np.linalg.norm(drot))
                            if rnorm > 0.35:
                                drot *= 0.35 / rnorm

                            p_ref = p_ref + dpos
                            r_ref = Rotation.from_rotvec(drot) * r_ref
                            cur_p = obs.gripper_pose[:3].astype(np.float64)
                            diff = p_ref - cur_p
                            dn = float(np.linalg.norm(diff))
                            if dn > 0.04:
                                p_ref = cur_p + diff * (0.04 / dn)
                            q_cmd = r_ref.as_quat()
                            q_cmd = q_cmd / max(float(np.linalg.norm(q_cmd)), 1e-12)
                            grip_cmd = 1.0 if float(a7[6]) > 0.0 else 0.0
                            a8 = np.concatenate([p_ref, q_cmd, [grip_cmd]]).astype(np.float32)
                            try:
                                obs, rew, term = task_env.step(a8)
                            except InvalidActionError:
                                ik_errors += 1
                                # Re-anchor reference pose to current observation and attempt half-step recovery
                                p_ref = obs.gripper_pose[:3].astype(np.float64).copy() + 0.5 * dpos
                                r_ref = Rotation.from_rotvec(0.5 * drot) * Rotation.from_quat(
                                    obs.gripper_pose[3:7].astype(np.float64)
                                )
                                q_h = r_ref.as_quat()
                                q_h = q_h / max(float(np.linalg.norm(q_h)), 1e-12)
                                try:
                                    obs, rew, term = task_env.step(
                                        np.concatenate([p_ref, q_h, [grip_cmd]]).astype(np.float32)
                                    )
                                except InvalidActionError:
                                    p_ref = obs.gripper_pose[:3].astype(np.float64).copy()
                                    r_ref = Rotation.from_quat(obs.gripper_pose[3:7].astype(np.float64))
                                    steps += 1
                                    if steps >= max_steps:
                                        break
                                    continue
                            hist = [hist[1], _pair(obs)]
                            steps += 1
                            cur_eef = np.asarray(obs.gripper_pose[:3], dtype=np.float64)
                            d = float(np.linalg.norm(cur_eef - init_eef))
                            if d > max_eef_disp:
                                max_eef_disp = d
                            cur_g = float(obs.gripper_open > 0.5)
                            if abs(cur_g - prev_grip) > 0.5:
                                grip_toggles += 1
                                prev_grip = cur_g
                            if float(rew) > 0.5:
                                succ = True
                                break
                            if steps >= max_steps:
                                break

                    if succ:
                        ftype = "success"
                    elif ik_errors > max(10, steps // 3):
                        ftype = "ik_failure_dominated"
                    elif max_eef_disp < 0.05:
                        ftype = "stalled_no_motion"
                    else:
                        ftype = "timeout_active"

                    row = {
                        "task": tname,
                        "test_ep_idx": int(ei),
                        "variation": int(var_num),
                        "prompt_ep_idx": int(prompt_ep_idx),
                        "demo_len": int(demo_len),
                        "max_steps": int(max_steps),
                        "success": bool(succ),
                        "steps": int(steps),
                        "ik_errors": int(ik_errors),
                        "gripper_toggles": int(grip_toggles),
                        "max_eef_disp_m": round(max_eef_disp, 4),
                        "mean_max_w": round(float(np.mean(max_w_list)) if max_w_list else 0.0, 4),
                        "failure_type": ftype,
                        "wall_sec": round(time.monotonic() - t0, 2),
                    }
                    rpath = out_dir / tname / f"ep_{ei:02d}" / "result.json"
                    rpath.parent.mkdir(parents=True, exist_ok=True)
                    tmp = rpath.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row, indent=2) + "\n")
                    tmp.replace(rpath)
                    print(
                        f"  [RLBWorker] {tname}/ep{ei:02d} (var={var_num}) -> "
                        f"succ={int(succ)} steps={steps}/{max_steps} ik_err={ik_errors} "
                        f"disp={max_eef_disp:.2f}m ({row['wall_sec']:.1f}s)",
                        flush=True,
                    )
    finally:
        sock.close()
        env.shutdown()


# =============================================================================
# DRIVER ROLE (orchestrates GPU server + parallel CoppeliaSim workers)
# =============================================================================
def _run_driver(args: argparse.Namespace) -> None:
    from . import (
        E30_CACHE_DIR,
        E30_OUTPUT_DIR,
        REPO_ROOT,
        RLBENCH_ARCHIVE_ROOT,
        RLBENCH_RUN_SH,
        TRAIN_PYTHON,
        WORKSPACE_ROOT,
        rlbench_eval_dir,
        rlbench_policy_dir,
    )
    RLBENCH_CACHE_DIR = E30_CACHE_DIR / "rlbench"

    ckpt = args.checkpoint if args.checkpoint is not None else (rlbench_policy_dir(args.cell, args.seed) / "best.pt")
    out_dir = args.output if args.output is not None else (rlbench_eval_dir(args.cell, args.seed) / ("no_demo" if args.no_demo else "default"))
    assert ckpt.is_file(), f"Missing RLBench policy checkpoint: {ckpt}"

    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file() and args.skip_if_done:
        print(f"[E30RLBCL] Skipping completed {summary_path}", flush=True)
        return

    t_start = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/e30_rlb_{args.cell}_s{args.seed}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{WORKSPACE_ROOT}"
    srv_env["OMP_NUM_THREADS"] = "4"
    srv_env["OPENBLAS_NUM_THREADS"] = "1"
    srv_cmd = [
        str(TRAIN_PYTHON),
        "-u",
        "-m",
        "e30.eval_rlbench_cl",
        "--role",
        "server",
        "--checkpoint",
        str(ckpt),
        "--socket",
        str(sock_path),
        "--max-batch",
        str(args.max_batch),
    ]
    srv_log = out_dir / "server.log"
    with open(srv_log, "w") as f_log:
        srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT)

    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                txt = srv_log.read_text()[-2500:] if srv_log.is_file() else ""
                raise RuntimeError(f"RLBench server exited prematurely (code={srv_proc.returncode}):\n{txt}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"RLBench server timed out creating {sock_path}")
            time.sleep(0.5)

        tasks = list(args.tasks) if args.tasks else list(PERACT_18_TASKS)
        n_workers = min(int(args.workers), len(tasks))
        task_shards: List[List[str]] = [[] for _ in range(n_workers)]
        for i, t in enumerate(tasks):
            task_shards[i % n_workers].append(t)

        w_env = os.environ.copy()
        w_env["PYTHONPATH"] = f"{REPO_ROOT}:{WORKSPACE_ROOT}"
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
                "e30.eval_rlbench_cl",
                "--role",
                "worker",
                "--socket",
                str(sock_path),
                "--output",
                str(out_dir),
                "--archive-root",
                str(RLBENCH_ARCHIVE_ROOT),
                "--episodes-json",
                str(RLBENCH_CACHE_DIR / "episodes.json"),
                "--n-episodes",
                str(args.n_episodes),
                "--max-steps",
                str(args.max_steps),
                "--seed-base",
                str(args.seed_base),
                "--tasks",
                *shard_tasks,
            ]
            if args.no_demo:
                w_cmd.append("--no-demo")
            p = subprocess.Popen(w_cmd, cwd=str(REPO_ROOT), env=w_env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((wi, p))

        failed = []
        for wi, p in procs:
            rc = p.wait()
            w_logs[wi][1].close()
            if rc != 0:
                failed.append((wi, rc, w_logs[wi][0].read_text()[-1500:]))
        if failed:
            raise RuntimeError(f"RLBench worker(s) failed: {failed}")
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

    # Aggregate results
    tasks = list(args.tasks) if args.tasks else list(PERACT_18_TASKS)
    all_rows: List[Dict[str, Any]] = []
    for t in tasks:
        for ei in range(args.n_episodes):
            rp = out_dir / t / f"ep_{ei:02d}" / "result.json"
            if rp.is_file():
                all_rows.append(json.loads(rp.read_text()))

    all_rows.sort(key=lambda r: (r["task"], r["test_ep_idx"]))
    if all_rows:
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
            "success_rate": sr,
            "mean_ik_errors": round(float(np.mean([r["ik_errors"] for r in tr])), 2),
            "mean_eef_disp_m": round(float(np.mean([r["max_eef_disp_m"] for r in tr])), 3),
            "failure_types": dict(Counter(r["failure_type"] for r in tr)),
        }

    summary = {
        "benchmark": "rlbench_18_peract",
        "cell": args.cell,
        "seed": int(args.seed),
        "checkpoint": str(ckpt),
        "no_demo": bool(args.no_demo),
        "action_mode": "EndEffectorPoseViaIK(absolute_mode=True, frame='world', integrated delta) + Discrete",
        "exec_horizon": EXEC_HORIZON_RLB,
        "trials": n_total,
        "successes": n_succ,
        "success_rate": n_succ / max(n_total, 1),
        "macro_task_sr": float(np.mean(task_srs)) if task_srs else 0.0,
        "mean_ik_errors": round(float(np.mean([r["ik_errors"] for r in all_rows])) if all_rows else 0.0, 2),
        "failure_types": fail_counts,
        "per_task": per_task,
        "wall_seconds": round(time.monotonic() - t_start, 1),
    }
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(summary_path)
    print(
        f"[E30RLBCL DONE] {args.cell}/s{args.seed}: SR={n_succ}/{n_total} "
        f"({100*summary['success_rate']:.2f}%), Macro={100*summary['macro_task_sr']:.2f}%, "
        f"fails={fail_counts}, wall={summary['wall_seconds']}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, default="driver", choices=("driver", "server", "worker"))
    p.add_argument("--cell", type=str, default="A_base")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--archive-root", type=Path, default=None)
    p.add_argument("--episodes-json", type=Path, default=None)
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--n-episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=350)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--seed-base", type=int, default=3000)
    p.add_argument("--no-demo", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        _run_server(args)
    elif args.role == "worker":
        _run_worker(args)
    else:
        _run_driver(args)


if __name__ == "__main__":
    main()
