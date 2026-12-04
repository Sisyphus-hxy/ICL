"""Benchmark A (LIBERO-Gen Spatial Combination) Closed-Loop Policy Server & Parallel Evaluator.

Evaluates any E30 Combination downstream policy (`A_base` vs `B_reuse`, `X_Res_Vis` trained
from scratch on 5% Combination S5 demos) on the 10 unseen Pick-Place Combination test tasks
(`libero_spatial_selected_combinations_view`, 50 layouts/task = 500 trials per protocol):
  - `default`        (500 trials): layout `qi` -> `demo_{qi % 10}` (official BPP prompt slot)
  - `shifted`        (500 trials): layout `qi` -> `demo_{(qi % 10) + 10}` (cross-layout demo transfer)
  - `counterfactual` (200 trials): Task A init `s_0` + Demo of Task B `(A+1)%10`
  - `no_demo`        (200 trials): Task A init `s_0` + null demo latent

Records per-trial physical diagnostics & mutually-exclusive failure taxonomy:
  - `success`
  - `wrong_bowl_grasped` (moved distractor `akita_black_bowl` > 5cm without solving goal)
  - `grasped_wrong_place_or_drop` (moved target bowl > 5cm but missed placement target)
  - `never_grasped_approach_fail` (neither bowl moved > 5cm)
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import signal
import socket
import struct
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch

from e5.actions import ActionNormalizer, extract_exec_actions
from e5.eval_libero_chain import (
    DEFAULT_PROMPT_SLOTS,
    EXEC_HORIZON,
    MAX_STEPS,
    N_QUERIES,
    OPEN_GRIPPER,
    WARMUP_STEPS,
    _atomic_write_json,
)
from e5.vision import BPPVisualEncoder
from e20 import BEHAVIOR_STRIDE, BPP_CKPT
from e20.encoders import encode_demo_clips_from_features
from e20.policy_server import (
    REQ_HEADER_BYTES,
    REQ_HEADER_FMT,
    RESP_ACT_BYTES,
    RESP_TOTAL_BYTES,
    RGB_BYTES,
    RGB_SHAPE,
    _recv_exact,
)
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy import build_e21_policy
from e21.policy_server import E21UnixServer, load_e21_policy_from_ckpt
from e29.policy_server import load_e29_policy_from_ckpt

from . import (
    CELLS,
    COMBO_BDDL_DIR,
    COMBO_INIT_DIR,
    COMBO_TEST_SPLIT,
    E30_OUTPUT_DIR,
    EMBED_DIM,
    LIBERO_DATA_ROOT,
    LIBERO_PYTHON,
    REPO_ROOT,
    TRAIN_PYTHON,
    combo_eval_dir,
    combo_policy_dir,
    get_combo_test_tasks,
)
from .cache_combination import COMBO_CACHE_DIR
from .eval_probes import _categorize_combo_task

COMBO_HDF5_DIR = LIBERO_DATA_ROOT / COMBO_TEST_SPLIT
SHIFT_OFFSET = 10


class E30ComboBatchedEngine:
    """Pre-encodes Combination test-task Demo memories onto GPU and serves deterministic inference."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        use_bf16: bool = True,
    ):
        if prompt_mode not in ("default", "shifted", "counterfactual", "no_demo"):
            raise ValueError(f"Unsupported prompt_mode={prompt_mode!r}")

        self.checkpoint = Path(checkpoint)
        self.prompt_mode = str(prompt_mode)
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.tasks = get_combo_test_tasks()

        t0 = time.monotonic()
        self.visual = BPPVisualEncoder(ckpt_path=BPP_CKPT, load_weights=True).to(device).eval()
        raw_pl = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        if "encoder_ckpt" in raw_pl.get("config", {}):
            self.policy, self.encoder, self.payload = load_e29_policy_from_ckpt(self.checkpoint, device=device)
        else:
            self.policy, self.encoder, self.payload = load_e21_policy_from_ckpt(self.checkpoint, device=device)
        if self.encoder is not None:
            assert sum(p.numel() for p in self.encoder.parameters() if p.requires_grad) == 0

        self.prompt_memories: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._preencode_all_prompts()
        mem_lens = [v["h_mem"].shape[0] for v in self.prompt_memories.values()]
        print(
            f"[E30ComboServer] Ready: ckpt={self.checkpoint.name} mode={self.prompt_mode} "
            f"prompts={len(self.prompt_memories)} (M={min(mem_lens)}..{max(mem_lens)}) "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_from_clip_feats(self, demo_feats: torch.Tensor) -> Dict[str, Any]:
        feats_gpu = demo_feats.to(self.device, dtype=torch.float32)
        T = int(feats_gpu.shape[0])
        if self.policy.uses_behavior_encoder:
            assert self.encoder is not None
            h_mem, b_mem, _ = encode_demo_clips_from_features(
                self.encoder, feats_gpu, stride=BEHAVIOR_STRIDE, use_bf16=self.use_bf16
            )
        else:
            anchor_steps = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int32)
            M = len(anchor_steps)
            t_idx = torch.from_numpy(anchor_steps.astype(np.int64)).to(self.device)
            t_prev = (t_idx - 1).clamp_min(0)
            h_mem = (
                torch.stack([feats_gpu[t_prev], feats_gpu[t_idx]], dim=1)
                .reshape(M, 4, EMBED_DIM)
                .float()
                .contiguous()
            )
            b_mem = None
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            pre = self.policy.precompute_demo(
                h_mem.unsqueeze(0),
                b_mem.unsqueeze(0) if b_mem is not None else None,
            )
        if self.policy.reader_type == "xattn":
            k_d, v_d = pre
            pre_s: Any = (k_d.squeeze(0).float().contiguous(), v_d.squeeze(0).float().contiguous())
        else:
            pre_s = pre.squeeze(0).float().contiguous()
        return {
            "h_mem": h_mem.contiguous(),
            "b_mem": b_mem.contiguous() if b_mem is not None else None,
            "pre": pre_s,
        }

    @torch.inference_mode()
    def _preencode_all_prompts(self) -> None:
        # Load fast CLIP cache from COMBO_CACHE_DIR if available
        cached_map: Dict[Tuple[str, int], Tuple[int, int]] = {}
        ff_mmap = None
        if (COMBO_CACHE_DIR / "episodes.json").is_file() and (COMBO_CACHE_DIR / "frame_features.npy").is_file():
            eps = json.loads((COMBO_CACHE_DIR / "episodes.json").read_text())
            ff_mmap = np.load(COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
            for e in eps:
                if e["fold"] == "test":
                    cached_map[(e["task"], int(e["demo_idx"]))] = (int(e["offset"]), int(e["offset"] + e["frames"]))

        n_tasks = len(self.tasks)
        for ti, task in enumerate(self.tasks):
            src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
            src_task = self.tasks[src_ti]
            h5_f = None
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + SHIFT_OFFSET if self.prompt_mode == "shifted" else slot
                if ff_mmap is not None and (src_task, di) in cached_map:
                    lo, hi = cached_map[(src_task, di)]
                    feats = torch.from_numpy(np.array(ff_mmap[lo:hi], copy=True))
                else:
                    if h5_f is None:
                        h5_f = h5py.File(COMBO_HDF5_DIR / f"{src_task}_demo.hdf5", "r")
                    conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                    d = h5_f[f"data/demo_{di}"]
                    av = np.ascontiguousarray(d["obs/agentview_rgb"][:])
                    eh = np.ascontiguousarray(d["obs/eye_in_hand_rgb"][:])
                    feats = self.visual.encode_dual_camera_uint8(
                        av, eh, convention=conv, batch_size=256, autocast_dtype=torch.float16
                    )
                self.prompt_memories[(ti, slot)] = self._encode_from_clip_feats(feats)
            if h5_f is not None:
                h5_f.close()

    @torch.inference_mode()
    def predict_batch(self, items: List[Tuple[int, int, int, int, np.ndarray]]) -> List[Tuple[np.ndarray, float, float]]:
        """Exact `E21UnixServer` callback interface."""
        B = len(items)
        all_av = np.concatenate([it[4][:, 0] for it in items], axis=0)  # (2B, H, W, 3)
        all_eh = np.concatenate([it[4][:, 1] for it in items], axis=0)  # (2B, H, W, 3)
        q_feats = self.visual.encode_dual_camera_uint8(
            all_av,
            all_eh,
            convention="opengl",
            batch_size=max(64, 2 * B),
            autocast_dtype=torch.float16 if self.device.type == "cuda" else None,
        )  # (2B, 2, 768)
        h_q = q_feats.view(B, 2, 2, EMBED_DIM).reshape(B, 4, EMBED_DIM).float()

        mems = [self.prompt_memories[(it[0], it[1])] for it in items]
        lens = [int(m["h_mem"].shape[0]) for m in mems]
        M_max = max(lens)
        mem_pad_mask = torch.zeros((B, M_max), dtype=torch.bool, device=self.device)
        h_mem_pad = torch.zeros((B, M_max, 4, EMBED_DIM), dtype=torch.float32, device=self.device)
        b_mem_pad = (
            torch.zeros((B, M_max, 4, EMBED_DIM), dtype=torch.float32, device=self.device)
            if self.policy.uses_behavior_encoder
            else None
        )
        if self.policy.reader_type == "xattn":
            k_pad = torch.zeros((B, M_max * 4, EMBED_DIM), dtype=torch.float32, device=self.device)
            v_pad = torch.zeros((B, M_max * 4, EMBED_DIM), dtype=torch.float32, device=self.device)
            for i, m in enumerate(mems):
                L = lens[i]
                h_mem_pad[i, :L] = m["h_mem"]
                if b_mem_pad is not None and m["b_mem"] is not None:
                    b_mem_pad[i, :L] = m["b_mem"]
                k_d, v_d = m["pre"]
                k_pad[i, : L * 4] = k_d
                v_pad[i, : L * 4] = v_d
                if L < M_max:
                    mem_pad_mask[i, L:] = True
            pre_batch: Any = (k_pad, v_pad)
        else:
            p_pad = torch.zeros((B, M_max, EMBED_DIM), dtype=torch.float32, device=self.device)
            for i, m in enumerate(mems):
                L = lens[i]
                h_mem_pad[i, :L] = m["h_mem"]
                if b_mem_pad is not None and m["b_mem"] is not None:
                    b_mem_pad[i, :L] = m["b_mem"]
                p_pad[i, :L] = m["pre"]
                if L < M_max:
                    mem_pad_mask[i, L:] = True
            pre_batch = p_pad

        # Deterministic per-request DDIM init noise matching E21
        init_noise = torch.empty((B, 16, 10), dtype=torch.float32)
        for i, it in enumerate(items):
            g = torch.Generator(device="cpu").manual_seed(int(it[2]) & 0xFFFFFFFF)
            init_noise[i] = torch.randn((16, 10), generator=g)
        init_noise = init_noise.to(self.device)

        no_demo = all(it[3] == -2 for it in items)
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            out = self.policy.predict_action(
                h_q,
                h_mem_pad,
                b_mem_pad,
                mem_pad_mask=mem_pad_mask,
                init_noise=init_noise,
                no_demo=no_demo,
                precomputed_demo=pre_batch,
                need_weights=True,
            )

        act7 = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON).cpu().numpy()
        w = out["weights"].float()  # (B, M_max)
        max_w, arg_w = w.max(dim=-1)
        max_w_np = max_w.cpu().numpy()
        arg_w_np = arg_w.cpu().numpy()

        return [
            (np.ascontiguousarray(act7[i], dtype=np.float32), float(arg_w_np[i]), float(max_w_np[i]))
            for i in range(B)
        ]


def _query_server(
    sock: socket.socket,
    task_idx: int,
    donor_key: int,
    step_seed: int,
    override_slot: int,
    history: List[Dict[str, np.ndarray]],
) -> Tuple[np.ndarray, float, float]:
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


def _get_bowl_positions(env: Any) -> Dict[str, np.ndarray]:
    sim = env.env.sim
    out: Dict[str, np.ndarray] = {}
    for name in ("akita_black_bowl_1", "akita_black_bowl_2"):
        for cand in (f"{name}_main", name):
            try:
                bid = sim.model.body_name2id(cand)
                out[name] = sim.data.body_xpos[bid].copy()
                break
            except Exception:
                continue
    return out


def _run_combo_shard(
    job: Tuple[int, str, List[str], List[int], str, str, str, int, int, Optional[int]]
) -> List[Dict[str, Any]]:
    task_idx, task, all_tasks, layouts, prompt_mode, sock_path, out_dir_s, max_steps, seed_base, egl_id = job
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    torch.set_num_threads(1)

    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from libero.libero.envs.env_wrapper import ControlEnv

    out_dir = Path(out_dir_s)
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
    # Identify target bowl from goal predicate (e.g. ['on', 'akita_black_bowl_1', ...])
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
                chunk, _, max_w = _query_server(sock, task_idx, donor_key, step_seed, override_slot, history)
                max_w_list.append(max_w)
                replan_idx += 1

                for a in chunk:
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
                "success": bool(succ),
                "steps": int(steps),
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


def run_combo_protocol(
    *,
    checkpoint: Path,
    eval_root: Path,
    prompt_mode: str,
    cell: str,
    seed: int,
    egl_id: int,
    n_queries: int = N_QUERIES,
    max_steps: int = MAX_STEPS,
    workers: int = 20,
    shard_size: int = 25,
    max_batch: int = 24,
    seed_base: int = 2000,
) -> Dict[str, Any]:
    out_dir = eval_root / prompt_mode
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file():
        print(f"[E30ComboCL] Skipping completed {summary_path}", flush=True)
        return json.loads(summary_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/e30_combo_{cell}_s{seed}_{prompt_mode}_g{egl_id}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = E30_OUTPUT_DIR / ".tmp" / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(REPO_ROOT)
    srv_env["OMP_NUM_THREADS"] = "4"
    srv_env["OPENBLAS_NUM_THREADS"] = "1"
    srv_env["MPLCONFIGDIR"] = str(mpl_dir)

    srv_cmd = [
        str(TRAIN_PYTHON),
        "-u",
        "-m",
        "e30.eval_combination_cl",
        "--role",
        "server",
        "--checkpoint",
        str(checkpoint),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        prompt_mode,
        "--max-batch",
        str(max_batch),
    ]
    srv_log = out_dir / "server.log"
    with open(srv_log, "w") as f_log:
        srv_proc = subprocess.Popen(
            srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT
        )

    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                txt = srv_log.read_text()[-2500:] if srv_log.is_file() else ""
                raise RuntimeError(f"Combo server exited prematurely (code={srv_proc.returncode}):\n{txt}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"Combo server timed out creating {sock_path}")
            time.sleep(0.5)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = str(REPO_ROOT)
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["OMP_NUM_THREADS"] = "1"
        eval_env["OPENBLAS_NUM_THREADS"] = "1"
        eval_env["MPLCONFIGDIR"] = str(mpl_dir)

        eval_cmd = [
            str(LIBERO_PYTHON),
            "-u",
            "-m",
            "e30.eval_combination_cl",
            "--role",
            "client",
            "--socket",
            str(sock_path),
            "--output",
            str(out_dir),
            "--prompt-mode",
            prompt_mode,
            "--checkpoint",
            str(checkpoint),
            "--cell",
            cell,
            "--seed",
            str(seed),
            "--n-queries",
            str(n_queries),
            "--max-steps",
            str(max_steps),
            "--workers",
            str(workers),
            "--shard-size",
            str(shard_size),
            "--seed-base",
            str(seed_base),
            "--egl-id",
            str(egl_id),
        ]
        subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=eval_env, check=True)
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
    return json.loads(summary_path.read_text())


def _run_client(args: argparse.Namespace) -> None:
    t_start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = get_combo_test_tasks()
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
                    args.max_steps,
                    args.seed_base,
                    args.egl_id,
                )
            )

    ctx = multiprocessing.get_context("spawn")
    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
        for res in ex.map(_run_combo_shard, jobs):
            all_rows.extend(res)

    all_rows.sort(key=lambda r: (r["task"], r["layout"]))
    if all_rows:
        with open(args.output / "rollout_results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    n_total = len(all_rows)
    n_succ = sum(1 for r in all_rows if r["success"])
    fail_counts = dict(Counter(r["failure_type"] for r in all_rows))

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
        "cell": args.cell,
        "seed": int(args.seed),
        "checkpoint": str(args.checkpoint),
        "prompt_mode": args.prompt_mode,
        "trials": n_total,
        "successes": n_succ,
        "success_rate": n_succ / max(n_total, 1),
        "macro_task_sr": float(np.mean(task_srs)) if task_srs else 0.0,
        "mean_max_w": float(np.mean([r["mean_max_w"] for r in all_rows])) if all_rows else 0.0,
        "failure_types": fail_counts,
        "by_category": by_cat,
        "per_task": per_task,
        "wall_seconds": round(time.monotonic() - t_start, 1),
    }
    _atomic_write_json(summary, args.output / "test_summary.json")
    print(
        f"[E30ComboCL DONE] {args.cell}/s{args.seed} [{args.prompt_mode}]: "
        f"SR={n_succ}/{n_total} ({100*summary['success_rate']:.2f}%), "
        f"Macro={100*summary['macro_task_sr']:.2f}%, fails={fail_counts}, wall={summary['wall_seconds']}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, default="driver", choices=("driver", "server", "client"))
    p.add_argument("--cell", type=str, default="A_base")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"])
    p.add_argument("--egl-id", type=int, default=3)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--seed-base", type=int, default=2000)
    args = p.parse_args()

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = E30ComboBatchedEngine(checkpoint=args.checkpoint, prompt_mode=args.prompt_mode, device=dev)
        server = E21UnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)
        server.serve_forever()
    elif args.role == "client":
        _run_client(args)
    else:
        ckpt = args.checkpoint if args.checkpoint is not None else (combo_policy_dir(args.cell, args.seed) / "best.pt")
        eval_root = args.output if args.output is not None else combo_eval_dir(args.cell, args.seed)
        assert ckpt.is_file(), f"Missing Combination policy ckpt: {ckpt}"
        for proto in args.protocols:
            nq = args.n_queries if args.n_queries is not None else (20 if proto in ("counterfactual", "no_demo") else 50)
            print(f"=== [E30ComboCL] {args.cell}/s{args.seed} -> {proto} (nq={nq}, egl={args.egl_id}) ===", flush=True)
            run_combo_protocol(
                checkpoint=ckpt,
                eval_root=eval_root,
                prompt_mode=proto,
                cell=args.cell,
                seed=args.seed,
                egl_id=args.egl_id,
                n_queries=nq,
                max_steps=args.max_steps,
                workers=args.workers,
                shard_size=args.shard_size,
                max_batch=args.max_batch,
                seed_base=args.seed_base,
            )


if __name__ == "__main__":
    main()
