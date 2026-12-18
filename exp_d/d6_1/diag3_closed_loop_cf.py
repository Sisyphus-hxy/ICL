#!/usr/bin/env python3
"""D6.1 Part 3: Closed-Loop Counterfactual Placement Intervention (120-Ep / 108 Post-Grasp Protocol).

Reuses the exact 108 clean post-grasp physical snapshots across all 10 LIBERO Combination Unseen-10
tasks (`52 default + 56 shifted`, `35 BiB + 73 Non-BiB`), restoring IDENTICAL:
  - MuJoCo simulator state (`sim_state`)
  - Gripper state (`gripper_current_action`)
  - 2-frame dual-camera RGB observation history (`history_rgb`)
  - Per-replan DDIM diffusion noise seeds (`seed_base=2000`, `H=12`)

Compares 3 strictly controlled prompt demo conditions per model:
  0. `orig`           : Unperturbed original prompt demo (`demo_{slot + shift_off}`).
  1. `mask_place`     : Masks all placement/post-grasp tokens (`m >= m_grasp`) via `chunk_pad_mask=True`.
  2. `swap_same_task` : Keeps exact pre-grasp segment `[0..m_grasp-1]` of `orig` and splices the
                        placement segment `[m_grasp_alt..]` from a DIFFERENT demo of the **EXACT SAME TASK**
                        selected to maximize physical execution contrast (`rel_dx, rel_dy, rel_dz,
                        t_rel_after_grasp, pre_rel_vz`)!

Logs full physical telemetry AND tests **Execution Preference Following** (`ΔRollout` vs `ΔDemo`):
  - Conditional Placement SR (All / BiB / Non-BiB, Wilson 95% CI, paired McNemar `p`)
  - Release XY/Z (`release_dx/dy/dxy`, `z_excess_at_rel`, `released_too_high`)
  - Release Timing (`t_release_rel_s`, steps from post-grasp snap to release) & Descent Speed (`pre_rel_vz_cms`)
  - Offset (`min_d_goal_xy`, `final_d_goal_xy`, `near_goal_offset`) & Collision (`knocked_goal`, `tipped`, `col_fail`)
  - Execution Preference Tracking (`orig -> swap_same_task`):
      * Pearson `r`, Spearman `ρ`, p-value, linear slope `β`, and sign-agreement % for `rel_dz`, `t_rel`, `vz`
      * 2D XY shift cosine & projection onto `ΔDemo_rel_xy`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import extract_exec_actions
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, EXEC_HORIZON, MAX_STEPS, _atomic_write_json
from e20.policy_server import RESP_ACT_BYTES, RESP_TOTAL_BYTES, RGB_BYTES, RGB_SHAPE, _recv_exact
from e20.run_eval_suite import _ensure_libero_cfg
from e29 import LIBERO_PYTHON
from e30 import COMBO_BDDL_DIR, get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
)
from exp_d.d2.policy import OnlineDINOv2P4x4Encoder, load_d2_policy_from_ckpt
from exp_d.d4_3.oracle import parse_bddl_goals, parse_bddl_regions
from exp_d.d4_3_1 import D431_P0_PLACE_DIR
from exp_d.d4_3_1.analyze_p0_placement import refine_wp_subcat, wilson_ci
from exp_d.d4_3_1.diag_p0_placement_rollout import (
    _check_contact_sets,
    _collect_geom_ids_for_prefix,
    _get_table_top_z,
    _resolve_sim_entity_3d,
)
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d5_2.policy import load_q4_raw_s4_policy_from_ckpt
from exp_d.d6.phase0_postgrasp_rollout import _classify_postgrasp_physics, _mcnemar_exact_p
from exp_d.d6_1 import D61_DIAG3_DIR, D61_GT_DIR, MODEL_ORDER, MODEL_SPECS, ensure_dirs

CONDITIONS = ("orig", "mask_place", "swap_same_task")
REQ_HDR_FMT = "<iiiiii"
REQ_HDR_BYTES = struct.calcsize(REQ_HDR_FMT)


def _build_same_task_exec_swap_specs(
    tasks: List[str],
    episodes: Dict[int, Dict[str, Any]],
) -> Dict[Tuple[int, int, str], Dict[str, Any]]:
    """For every `(task_idx, slot, prompt_mode)`, pick a DIFFERENT demo of the **EXACT SAME TASK**
    from the 50 Unseen-10 test demos that maximizes standardized physical execution contrast!
    """
    by_task_demo: Dict[Tuple[str, int], Dict[str, Any]] = {}
    by_task_list: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes.values():
        if ep["split"] != "test":
            continue
        by_task_demo[(str(ep["task"]), int(ep["demo_idx"]))] = ep
        by_task_list[str(ep["task"])].append(ep)

    feat_keys = (
        "ep_rel_dx_cm",
        "ep_rel_dy_cm",
        "ep_rel_dz_cm",
        "ep_t_rel_after_grasp_s",
        "ep_pre_rel_vz_cms",
    )

    specs: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for ti, task in enumerate(tasks):
        cands_all = sorted(by_task_list[task], key=lambda e: int(e["demo_idx"]))
        mat = np.array([[float(e[k]) for k in feat_keys] for e in cands_all], dtype=np.float64)
        sd = np.maximum(mat.std(axis=0), 1e-4)

        for proto in ("default", "shifted"):
            shift_off = COMBO_SHIFT_OFFSET if proto == "shifted" else 0
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off
                ep_orig = by_task_demo[(task, di)]
                v_orig = np.array([float(ep_orig[k]) for k in feat_keys], dtype=np.float64)

                # Maximize standardized physical contrast among valid same-task demos (demo_idx != di)
                best_ep = None
                best_dist = -1.0
                for cand in cands_all:
                    if int(cand["demo_idx"]) == di:
                        continue
                    if int(cand["m_grasp"]) >= int(cand["M"]) - 1:
                        continue
                    v_c = np.array([float(cand[k]) for k in feat_keys], dtype=np.float64)
                    dist = float(np.linalg.norm((v_c - v_orig) / sd))
                    if dist > best_dist:
                        best_dist = dist
                        best_ep = cand
                assert best_ep is not None, f"No valid same-task alt demo for {(task, di)}"

                m_grasp_orig = max(1, min(int(ep_orig["M"]) - 1, int(ep_orig["m_grasp"])))
                m_grasp_alt = max(1, min(int(best_ep["M"]) - 1, int(best_ep["m_grasp"])))
                specs[(ti, slot, proto)] = {
                    "task": task,
                    "orig_gid": int(ep_orig["gid"]),
                    "orig_demo_idx": int(di),
                    "orig_m_grasp": m_grasp_orig,
                    "orig_M": int(ep_orig["M"]),
                    "alt_gid": int(best_ep["gid"]),
                    "alt_demo_idx": int(best_ep["demo_idx"]),
                    "alt_m_grasp": m_grasp_alt,
                    "alt_M": int(best_ep["M"]),
                    "std_contrast_l2": round(best_dist, 3),
                    "orig_phys": {k: round(float(ep_orig[k]), 4) for k in feat_keys},
                    "alt_phys": {k: round(float(best_ep[k]), 4) for k in feat_keys},
                    "delta_demo": {k: round(float(best_ep[k]) - float(ep_orig[k]), 4) for k in feat_keys},
                }
    return specs


class SameTaskCFPolicyEngine:
    """Unified policy server for `orig`, `mask_place`, and `swap_same_task` across all 7 models."""

    def __init__(
        self,
        *,
        model_key: str,
        prompt_mode: str,
        device: torch.device,
        gt_path: Path,
        use_bf16: bool = True,
    ):
        self.model_key = model_key
        self.spec = MODEL_SPECS[model_key]
        self.prompt_mode = prompt_mode
        self.device = device
        self.is_5hz = (model_key == "raw_5hz")
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks()
        with open(gt_path, "rb") as f:
            self.episodes: Dict[int, Dict[str, Any]] = pickle.load(f)

        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        if self.spec["policy_kind"] == "q4_raw_s4":
            self.policy, _ = load_q4_raw_s4_policy_from_ckpt(self.spec["combo_policy_ckpt"], device=device)
            self.max_steps_tok = int(self.policy.reference_reader.max_demo_steps)
        else:
            self.policy, _ = load_d2_policy_from_ckpt(self.spec["combo_policy_ckpt"], device=device)
            self.max_steps_tok = int(self.policy.reference_reader.chunk_pos_emb.shape[1])

        self.swap_specs = _build_same_task_exec_swap_specs(self.tasks, self.episodes)
        self.prompts: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._preencode_all()
        print(
            f"[D6.1 CFServer:{model_key}/{prompt_mode}] Ready in {time.monotonic()-t0:.1f}s "
            f"(3 conds x {len(self.tasks)*DEFAULT_PROMPT_SLOTS} prompts, is_5hz={self.is_5hz})",
            flush=True,
        )

    @torch.inference_mode()
    def _preencode_all(self) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
        cc_latents, cc_spans = None, None
        if self.spec["chunk_cache"] is not None:
            pl = torch.load(self.spec["chunk_cache"], map_location="cpu", weights_only=False)
            cc_latents = pl["chunk_latents"]
            cc_spans = pl["ep_chunk_spans"]

        mm_cache: Dict[str, np.ndarray] = {}

        def _get_seq_768(gid: int) -> torch.Tensor:
            if cc_latents is not None and cc_spans is not None:
                off, ln = cc_spans[gid]
                return cc_latents[off : off + ln].float().to(self.device)
            rec = idx.records_by_gid[gid]
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            s4 = torch.from_numpy(np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True))
            if self.is_5hz:
                return s4.float().reshape(s4.shape[0], NUM_SPATIAL_TOKENS, DINO_DIM).to(self.device)
            return pool_s4_episode_to_1_25hz(s4).float().to(self.device)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )

        for ti in range(len(self.tasks)):
            for slot in range(DEFAULT_PROMPT_SLOTS):
                sp = self.swap_specs[(ti, slot, self.prompt_mode)]
                p_orig = _get_seq_768(sp["orig_gid"])
                p_alt = _get_seq_768(sp["alt_gid"])

                cut_orig = sp["orig_m_grasp"] * CHUNK_FRAMES_S4 if self.is_5hz else sp["orig_m_grasp"]
                cut_alt = sp["alt_m_grasp"] * CHUNK_FRAMES_S4 if self.is_5hz else sp["alt_m_grasp"]
                cut_orig = max(1, min(int(p_orig.shape[0]) - 1, cut_orig))
                cut_alt = max(1, min(int(p_alt.shape[0]) - 1, cut_alt))

                if p_orig.shape[0] > self.max_steps_tok:
                    p_orig = p_orig[: self.max_steps_tok]

                with amp_ctx:
                    m_orig = self.policy.project_demo_tokens(p_orig.unsqueeze(0), chunk_pad_mask=None).squeeze(0).float()

                # Cond 0: orig
                mask_orig = torch.zeros((int(m_orig.shape[0]),), dtype=torch.bool, device=self.device)
                self.prompts[(0, ti, slot)] = (m_orig.contiguous(), mask_orig)

                # Cond 1: mask_place
                mask_place = torch.zeros((int(m_orig.shape[0]),), dtype=torch.bool, device=self.device)
                mask_place[cut_orig:] = True
                self.prompts[(1, ti, slot)] = (m_orig.contiguous(), mask_place)

                # Cond 2: swap_same_task (exact same task, maximally contrasting placement execution)
                p_spliced = torch.cat([p_orig[:cut_orig], p_alt[cut_alt:]], dim=0)
                if p_spliced.shape[0] > self.max_steps_tok:
                    p_spliced = p_spliced[: self.max_steps_tok]
                with amp_ctx:
                    m_swap = self.policy.project_demo_tokens(p_spliced.unsqueeze(0), chunk_pad_mask=None).squeeze(0).float()
                mask_swap = torch.zeros((int(m_swap.shape[0]),), dtype=torch.bool, device=self.device)
                self.prompts[(2, ti, slot)] = (m_swap.contiguous(), mask_swap)

        mm_cache.clear()

    @torch.inference_mode()
    def infer_batch(
        self, items: List[Tuple[int, int, int, int, int, int, np.ndarray]]
    ) -> List[Tuple[np.ndarray, float, float]]:
        B = len(items)
        rgbs = np.stack([it[6] for it in items], axis=0)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))
        obs_flat = self.visual.encode_dual_camera_uint8(
            av, eh, convention="opengl", batch_size=max(64, 2 * B), out_dtype=torch.float16
        )
        obs_4x4 = obs_flat.view(B, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()

        pre_list, mask_list = [], []
        for it in items:
            ti, slot, _seed, cond_id, _lay, _ri, _rgb = it
            m_d, c_mask = self.prompts[(cond_id, ti, slot)]
            pre_list.append(m_d)
            mask_list.append(c_mask)

        L_max = max(int(t.shape[0]) for t in pre_list)
        K = int(pre_list[0].shape[1])
        D = int(pre_list[0].shape[-1])
        pre_pad = torch.zeros((B, L_max, K, D), dtype=torch.float32, device=self.device)
        step_pad_mask = torch.ones((B, L_max), dtype=torch.bool, device=self.device)
        for i, (t, cm) in enumerate(zip(pre_list, mask_list)):
            ml = int(t.shape[0])
            pre_pad[i, :ml] = t
            step_pad_mask[i, :ml] = cm

        init_noise = torch.empty((B, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32)
        for i, it in enumerate(items):
            g = torch.Generator(device="cpu").manual_seed(int(it[2]) & 0xFFFFFFFF)
            init_noise[i] = torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=g)
        init_noise = init_noise.to(self.device)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            h_q_raw, h_q_reader = self.policy.encode_query(obs_4x4)
            demo_pad_flat = step_pad_mask[:, :, None].expand(B, L_max, K).reshape(B, L_max * K)
            z_ref, attn_stack = self.policy.reference_reader(
                pre_pad.reshape(B, L_max * K, D),
                h_q_reader,
                demo_pad_mask=demo_pad_flat,
                need_weights=True,
                average_attn_weights=True,
            )
            global_cond = self.policy.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw)
            sample = init_noise.to(device=self.device, dtype=global_cond.dtype)
            self.policy.noise_scheduler.set_timesteps(self.policy.num_inference_steps, device=self.device)
            for t in self.policy.noise_scheduler.timesteps:
                t_batch = t.expand(B)
                eps = self.policy.action_decoder(sample, t_batch, global_cond=global_cond)
                sample = self.policy.noise_scheduler.step(eps, t, sample).prev_sample
            action_10d = self.policy.action_normalizer.unnormalize(sample.float())

        act_7d = extract_exec_actions(action_10d, exec_horizon=EXEC_HORIZON).cpu().numpy()
        raw_slot = attn_stack[-1].float().mean(dim=1)
        sink_b = (1.0 - raw_slot.sum(dim=-1)).clamp(0.0, 1.0).cpu().numpy()
        step_w = raw_slot.reshape(B, L_max, K).sum(dim=-1)
        weights = step_w / step_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_np = weights.cpu().numpy()

        return [
            (act_7d[i].astype(np.float32), float(sink_b[i]), float(w_np[i].max()) if w_np[i].size > 0 else 0.0)
            for i in range(B)
        ]


def query_server(
    sock: socket.socket,
    task_idx: int,
    donor_slot: int,
    step_seed: int,
    cond_id: int,
    layout_id: int,
    replan_idx: int,
    history: List[Dict[str, Any]],
) -> Tuple[np.ndarray, float, float]:
    rgb = np.empty(RGB_SHAPE, dtype=np.uint8)
    for fi in range(2):
        rgb[fi, 0] = history[fi]["agentview_image"]
        rgb[fi, 1] = history[fi]["robot0_eye_in_hand_image"]
    hdr = struct.pack(REQ_HDR_FMT, task_idx, donor_slot, step_seed, cond_id, layout_id, replan_idx)
    sock.sendall(hdr + rgb.tobytes())
    resp = _recv_exact(sock, RESP_TOTAL_BYTES)
    assert resp is not None, "Server closed socket unexpectedly"
    act = np.frombuffer(resp[:RESP_ACT_BYTES], dtype=np.float32).reshape(EXEC_HORIZON, 7).copy()
    sink, max_w = struct.unpack("<ff", resp[RESP_ACT_BYTES:])
    return act, float(sink), float(max_w)


def run_server(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    engine = SameTaskCFPolicyEngine(
        model_key=args.model,
        prompt_mode=args.prompt_mode,
        device=device,
        gt_path=Path(args.gt_path),
        use_bf16=True,
    )
    sock_path = Path(args.socket)
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(64)
    srv.settimeout(0.5)

    queue: List[Tuple[Any, threading.Event, Dict[str, Any]]] = []
    q_lock = threading.Lock()
    stop_flag = threading.Event()

    def _handle_sig(_s: int, _f: Any) -> None:
        stop_flag.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    def _batch_worker() -> None:
        try:
            while not stop_flag.is_set():
                with q_lock:
                    if not queue:
                        batch = None
                    else:
                        batch = queue[: args.max_batch]
                        del queue[: args.max_batch]
                if batch is None:
                    time.sleep(0.002)
                    continue
                res = engine.infer_batch([b[0] for b in batch])
                for (_, ev, box), r in zip(batch, res):
                    box["res"] = r
                    ev.set()
        except Exception:
            import traceback
            traceback.print_exc()
            stop_flag.set()
            os._exit(1)

    def _client_thread(conn: socket.socket) -> None:
        try:
            while not stop_flag.is_set():
                hdr = _recv_exact(conn, REQ_HDR_BYTES)
                if not hdr:
                    break
                ti, slot, sseed, cid, lid, ridx = struct.unpack(REQ_HDR_FMT, hdr)
                rgb_b = _recv_exact(conn, RGB_BYTES)
                if not rgb_b:
                    break
                rgb = np.frombuffer(rgb_b, dtype=np.uint8).reshape(RGB_SHAPE).copy()
                ev = threading.Event()
                box: Dict[str, Any] = {}
                with q_lock:
                    queue.append(((ti, slot, sseed, cid, lid, ridx, rgb), ev, box))
                ev.wait()
                act, sink, max_w = box["res"]
                conn.sendall(act.astype(np.float32).tobytes() + struct.pack("<ff", sink, max_w))
        except Exception:
            pass
        finally:
            conn.close()

    threading.Thread(target=_batch_worker, daemon=True).start()
    try:
        while not stop_flag.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=_client_thread, args=(conn,), daemon=True).start()
    finally:
        srv.close()
        if sock_path.exists():
            sock_path.unlink()


def _run_client_task_shard(
    job: Tuple[int, str, List[Dict[str, Any]], int, str, int, int, Optional[int]]
) -> List[Dict[str, Any]]:
    task_idx, task, snaps, cond_id, sock_path, max_steps, seed_base, egl_id = job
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
    other_bowl = "akita_black_bowl_2" if target_bowl == "akita_black_bowl_1" else "akita_black_bowl_1"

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
        obs_prefixes = [
            p.replace("_cook_region", "").replace("_top_side", "")
            for p in all_landmarks
            if p != goal_entity and p != target_bowl
        ]
        obstacle_geoms = _collect_geom_ids_for_prefix(sim, obs_prefixes) - goal_geoms - target_geoms

        for snap in snaps:
            qi = int(snap["layout"])
            donor_slot = int(snap["donor_slot"])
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

            hrgb = snap["history_rgb"]
            history = [
                {"agentview_image": hrgb[0, 0], "robot0_eye_in_hand_image": hrgb[0, 1]},
                {"agentview_image": hrgb[1, 0], "robot0_eye_in_hand_image": hrgb[1, 1]},
            ]
            obs = env.env._get_observations(force_update=True)

            p_goal_0 = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
            assert p_goal_0 is not None
            dist_entities = []
            for lm in all_landmarks:
                if lm == goal_entity or lm == target_bowl:
                    continue
                plm = _resolve_sim_entity_3d(sim, lm, regions, table_top_z)
                if plm is not None and float(np.linalg.norm(plm[:2] - p_goal_0[:2])) > 0.10:
                    dist_entities.append(lm)

            p_bowl_l, p_ee_l, p_goal_l, upz_l = [], [], [], []
            gw_l, cg_l, ebc_l, bgc_l, boc_l, dxy_l = [], [], [], [], [], []

            def _rec(cmd_g: float, cur_obs: Dict[str, Any]) -> None:
                pb = _resolve_sim_entity_3d(sim, target_bowl, regions, table_top_z)
                if pb is None:
                    pb = sim.data.body_xpos[target_bid].copy()
                pe = sim.data.site_xpos[grip_site_id].copy()
                pg = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
                if pg is None:
                    pg = p_goal_0.copy()
                upz = float(sim.data.body_xmat[target_bid].reshape(3, 3)[2, 2])
                gq = np.asarray(cur_obs.get("robot0_gripper_qpos", [0.02, -0.02]), dtype=np.float64)
                gw = float(np.abs(gq).sum())
                p_bowl_l.append(pb)
                p_ee_l.append(pe)
                p_goal_l.append(pg)
                upz_l.append(upz)
                gw_l.append(gw)
                cg_l.append(float(cmd_g))
                ebc_l.append(_check_contact_sets(sim, ee_geoms, target_geoms))
                bgc_l.append(_check_contact_sets(sim, target_geoms, goal_geoms))
                boc_l.append(_check_contact_sets(sim, target_geoms, obstacle_geoms))
                drow = []
                for lm in dist_entities:
                    plm = _resolve_sim_entity_3d(sim, lm, regions, table_top_z)
                    drow.append(float(np.linalg.norm(pb[:2] - plm[:2])) if plm is not None else 9.99)
                dxy_l.append(drow)

            _rec(+1.0, obs)
            succ = bool(env.check_success())
            sinks, max_ws = [], []

            while not succ and steps < max_steps:
                step_seed = ((seed_base * 100_000) + (task_idx * 5_000) + (qi * 100) + replan_idx) & 0x7FFFFFFF
                chunk, sink, max_w = query_server(
                    sock, task_idx, donor_slot, step_seed, cond_id, qi, replan_idx, history
                )
                sinks.append(sink)
                max_ws.append(max_w)
                replan_idx += 1
                for a in chunk:
                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1
                    _rec(float(a[6]), obs)
                    succ = bool(env.check_success())
                    if succ or steps >= max_steps:
                        break

            p_ee_arr = np.asarray(p_ee_l, dtype=np.float64)
            phys = _classify_postgrasp_physics(
                succ=succ,
                steps=steps,
                max_steps=max_steps,
                p_bowl=np.asarray(p_bowl_l, dtype=np.float64),
                p_ee=p_ee_arr,
                p_goal=np.asarray(p_goal_l, dtype=np.float64),
                bowl_up_z=np.asarray(upz_l, dtype=np.float64),
                grip_width=np.asarray(gw_l, dtype=np.float64),
                cmd_grip=np.asarray(cg_l, dtype=np.float64),
                ee_bowl_contact=np.asarray(ebc_l, dtype=bool),
                bowl_goal_contact=np.asarray(bgc_l, dtype=bool),
                bowl_obstacle_contact=np.asarray(boc_l, dtype=bool),
                dist_names=dist_entities,
                dist_xy_mat=np.asarray(dxy_l, dtype=np.float64) if dist_entities else np.zeros((len(p_bowl_l), 0)),
                goal_name=goal_entity,
            )
            # Compute rollout pre-release vertical velocity & release timing in seconds
            t_rel = int(phys["t_release"])
            if t_rel >= 2 and len(p_ee_arr) >= 3:
                s0 = max(0, t_rel - 12)
                e0 = min(len(p_ee_arr) - 1, t_rel)
                vz_pre = float((p_ee_arr[e0, 2] - p_ee_arr[s0, 2]) / max((e0 - s0) * 0.05, 0.05) * 100.0)
                t_rel_s = float(t_rel * 0.05)
            else:
                vz_pre = 0.0
                t_rel_s = -1.0

            phys.update(
                {
                    "task_idx": int(task_idx),
                    "task": task,
                    "is_bib": bool("bowl" in goal_entity.lower()),
                    "layout": int(qi),
                    "prompt_mode": str(snap["prompt_mode"]),
                    "donor_slot": int(donor_slot),
                    "condition": CONDITIONS[cond_id],
                    "t_release_rel_s": round(t_rel_s, 4),
                    "pre_rel_vz_cms": round(vz_pre, 3),
                    "mean_sink": round(float(np.mean(sinks)), 5) if sinks else 0.0,
                    "mean_max_w": round(float(np.mean(max_ws)), 5) if max_ws else 0.0,
                }
            )
            rows.append(phys)
    finally:
        sock.close()
        env.close()
    return rows


def run_client(args: argparse.Namespace) -> None:
    with open(args.snaps_in, "rb") as f:
        snaps = pickle.load(f)
    by_task: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for s in snaps:
        by_task[(int(s["task_idx"]), str(s["task"]))].append(s)

    jobs = [
        (ti, t, ts, args.cond_id, args.socket, args.max_steps, args.seed_base, args.egl_id)
        for (ti, t), ts in sorted(by_task.items())
    ]
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        for res in ex.map(_run_client_task_shard, jobs):
            rows.extend(res)
    rows.sort(key=lambda r: (r["prompt_mode"], r["task_idx"], r["layout"]))
    _atomic_write_json(rows, Path(args.rows_out))


def summarize_condition_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    N = len(rows)
    if N == 0:
        return {"n": 0}
    n_succ = sum(1 for r in rows if r["success"])
    rel_rows = [r for r in rows if r["released"]]
    sub_c = Counter(r["wp_subcat"] for r in rows)
    return {
        "n": N,
        "succ": n_succ,
        "cond_sr_pct": round(100.0 * n_succ / N, 2),
        "cond_sr_ci95": list(wilson_ci(n_succ, N)),
        "released_pct": round(100.0 * len(rel_rows) / N, 2),
        "t_release_s_mean": round(float(np.mean([r["t_release_rel_s"] for r in rel_rows])), 3) if rel_rows else None,
        "pre_rel_vz_cms_mean": round(float(np.mean([r["pre_rel_vz_cms"] for r in rel_rows])), 2) if rel_rows else None,
        "release_dxy_mean_cm": round(100.0 * float(np.mean([r["d_goal_at_release_xy_m"] for r in rows])), 2),
        "release_dz_mean_cm": round(100.0 * float(np.mean([r["z_excess_at_rel_m"] for r in rows])), 2),
        "released_too_high_pct": round(100.0 * sum(1 for r in rows if r["released_too_high"]) / N, 2),
        "min_d_goal_xy_mean_cm": round(100.0 * float(np.mean([r["min_d_goal_xy_m"] for r in rows])), 2),
        "final_d_goal_xy_mean_cm": round(100.0 * float(np.mean([r["final_d_goal_xy_m"] for r in rows])), 2),
        "knocked_goal_pct": round(100.0 * sum(1 for r in rows if r["knocked_goal"]) / N, 2),
        "tipped_pct": round(100.0 * sum(1 for r in rows if r["tipped"]) / N, 2),
        "collision_event_pct": round(100.0 * sum(1 for r in rows if r["collision_event"]) / N, 2),
        "near_goal_offset_pct": round(100.0 * sub_c["near_goal_offset"] / N, 2),
        "release_or_collision_fail_pct": round(100.0 * sub_c["release_or_collision_fail"] / N, 2),
        "wrong_target_pct": round(100.0 * sub_c["wrong_target_approach"] / N, 2),
        "wp_subcat_counts": dict(sub_c),
        "mean_sink": round(float(np.mean([r["mean_sink"] for r in rows])), 4),
    }


def _corr_pack(dx: np.ndarray, dy: np.ndarray) -> Dict[str, Any]:
    if len(dx) < 5 or np.std(dx) < 1e-8 or np.std(dy) < 1e-8:
        return {"n": int(len(dx)), "pearson_r": None, "pearson_p": None, "spearman_r": None, "slope": None, "sign_agree_pct": None}
    pr, pp = pearsonr(dx, dy)
    sr, sp = spearmanr(dx, dy)
    slope = float(np.cov(dx, dy, bias=True)[0, 1] / max(np.var(dx), 1e-12))
    nz = (np.abs(dx) > 1e-6) & (np.abs(dy) > 1e-6)
    sa = float(100.0 * np.mean(np.sign(dx[nz]) == np.sign(dy[nz]))) if nz.any() else None
    return {
        "n": int(len(dx)),
        "demo_delta_abs_mean": round(float(np.mean(np.abs(dx))), 3),
        "rollout_delta_abs_mean": round(float(np.mean(np.abs(dy))), 3),
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 5),
        "spearman_r": round(float(sr), 4),
        "spearman_p": round(float(sp), 5),
        "slope": round(slope, 4),
        "sign_agree_pct": round(sa, 2) if sa is not None else None,
    }


def paired_compare_and_tracking(
    rows_cf: List[Dict[str, Any]],
    rows_orig: List[Dict[str, Any]],
    swap_specs: Optional[Dict[Tuple[int, int, str], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    ma = {(r["prompt_mode"], r["task_idx"], r["layout"]): r for r in rows_cf}
    mb = {(r["prompt_mode"], r["task_idx"], r["layout"]): r for r in rows_orig}
    keys = sorted(set(ma.keys()) & set(mb.keys()))
    n = len(keys)
    n10 = sum(1 for k in keys if ma[k]["success"] and not mb[k]["success"])
    n01 = sum(1 for k in keys if (not ma[k]["success"]) and mb[k]["success"])
    sr_a = 100.0 * sum(1 for k in keys if ma[k]["success"]) / max(n, 1)
    sr_b = 100.0 * sum(1 for k in keys if mb[k]["success"]) / max(n, 1)

    d_rel_xy = [
        math.hypot(ma[k]["release_dx_m"] - mb[k]["release_dx_m"], ma[k]["release_dy_m"] - mb[k]["release_dy_m"]) * 100.0
        for k in keys
    ]
    d_rel_z = [abs(ma[k]["z_excess_at_rel_m"] - mb[k]["z_excess_at_rel_m"]) * 100.0 for k in keys]
    d_t_rel = [
        abs(ma[k]["t_release_rel_s"] - mb[k]["t_release_rel_s"])
        for k in keys
        if ma[k]["released"] and mb[k]["released"]
    ]

    out: Dict[str, Any] = {
        "n_paired": n,
        "sr_cf_pct": round(sr_a, 2),
        "sr_orig_pct": round(sr_b, 2),
        "delta_sr_pp": round(sr_a - sr_b, 2),
        "n10_cf_only": n10,
        "n01_orig_only": n01,
        "mcnemar_p": round(_mcnemar_exact_p(n10, n01), 6),
        "mean_release_xy_shift_cm": round(float(np.mean(d_rel_xy)), 2) if d_rel_xy else 0.0,
        "mean_release_z_shift_cm": round(float(np.mean(d_rel_z)), 2) if d_rel_z else 0.0,
        "mean_release_t_shift_s": round(float(np.mean(d_t_rel)), 3) if d_t_rel else 0.0,
    }

    # Execution preference following (`ΔRollout` vs `ΔDemo` for same-task swap)
    if swap_specs is not None:
        dd_dx, dr_dx = [], []
        dd_dy, dr_dy = [], []
        dd_dz, dr_dz = [], []
        dd_tr, dr_tr = [], []
        dd_vz, dr_vz = [], []
        xy_cos_list, xy_proj_list = [], []

        for k in keys:
            ra, rb = ma[k], mb[k]
            if not (ra["released"] and rb["released"]):
                continue
            sp = swap_specs[(int(ra["task_idx"]), int(ra["donor_slot"]), str(ra["prompt_mode"]))]
            dd = sp["delta_demo"]
            ddx_d = float(dd["ep_rel_dx_cm"])
            ddy_d = float(dd["ep_rel_dy_cm"])
            ddz_d = float(dd["ep_rel_dz_cm"])
            dtr_d = float(dd["ep_t_rel_after_grasp_s"])
            dvz_d = float(dd["ep_pre_rel_vz_cms"])

            ddx_r = (ra["release_dx_m"] - rb["release_dx_m"]) * 100.0
            ddy_r = (ra["release_dy_m"] - rb["release_dy_m"]) * 100.0
            ddz_r = (ra["z_excess_at_rel_m"] - rb["z_excess_at_rel_m"]) * 100.0
            dtr_r = ra["t_release_rel_s"] - rb["t_release_rel_s"]
            dvz_r = ra["pre_rel_vz_cms"] - rb["pre_rel_vz_cms"]

            dd_dx.append(ddx_d); dr_dx.append(ddx_r)
            dd_dy.append(ddy_d); dr_dy.append(ddy_r)
            dd_dz.append(ddz_d); dr_dz.append(ddz_r)
            dd_tr.append(dtr_d); dr_tr.append(dtr_r)
            dd_vz.append(dvz_d); dr_vz.append(dvz_r)

            nd = math.hypot(ddx_d, ddy_d)
            nr = math.hypot(ddx_r, ddy_r)
            if nd > 0.2 and nr > 0.1:
                xy_cos_list.append((ddx_d * ddx_r + ddy_d * ddy_r) / (nd * nr))
                xy_proj_list.append((ddx_d * ddx_r + ddy_d * ddy_r) / nd)

        out["preference_tracking"] = {
            "n_both_released": len(dd_dz),
            "rel_dx_cm": _corr_pack(np.asarray(dd_dx), np.asarray(dr_dx)),
            "rel_dy_cm": _corr_pack(np.asarray(dd_dy), np.asarray(dr_dy)),
            "rel_dz_cm": _corr_pack(np.asarray(dd_dz), np.asarray(dr_dz)),
            "t_release_s": _corr_pack(np.asarray(dd_tr), np.asarray(dr_tr)),
            "pre_rel_vz_cms": _corr_pack(np.asarray(dd_vz), np.asarray(dr_vz)),
            "xy_vec_cos_mean": round(float(np.mean(xy_cos_list)), 4) if xy_cos_list else None,
            "xy_vec_proj_cm_mean": round(float(np.mean(xy_proj_list)), 3) if xy_proj_list else None,
            "xy_positive_align_pct": round(100.0 * float(np.mean(np.asarray(xy_cos_list) > 0)), 2) if xy_cos_list else None,
        }
    return out


def run_model(args: argparse.Namespace) -> None:
    ensure_dirs()
    libero_cfg_dir = _ensure_libero_cfg()
    gt_path = Path(args.gt_path)
    assert gt_path.is_file(), f"Missing GT file: {gt_path}"
    with open(gt_path, "rb") as f:
        episodes = pickle.load(f)
    tasks = get_combo_test_tasks()
    swap_specs = _build_same_task_exec_swap_specs(tasks, episodes)

    snap_dir = D431_P0_PLACE_DIR / "d3_cell_reuse"
    snaps_by_proto: Dict[str, List[Dict[str, Any]]] = {}
    for proto in ("default", "shifted"):
        with open(snap_dir / f"post_grasp_snaps_{proto}.pkl", "rb") as f:
            snaps_by_proto[proto] = pickle.load(f)

    out_dir = D61_DIAG3_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.is_file() and not args.overwrite:
        print(f"[D6.1 CF] Skipping completed {args.model} -> {summary_path}", flush=True)
        return

    all_rows: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDITIONS}
    this_script = Path(__file__).resolve()

    for proto, snaps in snaps_by_proto.items():
        sock_path = Path(f"/tmp/d61_cf_{args.model}_{proto}_{os.getpid()}.sock")
        if sock_path.exists():
            sock_path.unlink()
        srv_log = out_dir / f"server_{proto}.log"
        srv_cmd = [
            sys.executable,
            "-u",
            str(this_script),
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
            "--gt-path",
            str(gt_path),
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

            snaps_file = out_dir / f".tmp_snaps_{proto}.pkl"
            with open(snaps_file, "wb") as f:
                pickle.dump(snaps, f, protocol=pickle.HIGHEST_PROTOCOL)

            for cid, cname in enumerate(CONDITIONS):
                t0 = time.monotonic()
                rows_file = out_dir / f"rows_{cname}_{proto}.json"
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
                    str(this_script),
                    "--role",
                    "client",
                    "--model",
                    args.model,
                    "--cond-id",
                    str(cid),
                    "--snaps-in",
                    str(snaps_file),
                    "--rows-out",
                    str(rows_file),
                    "--socket",
                    str(sock_path),
                    "--workers",
                    str(args.workers),
                    "--max-steps",
                    str(args.max_steps),
                    "--seed-base",
                    str(args.seed_base),
                    "--egl-id",
                    str(args.egl_id),
                ]
                subprocess.run(cli_cmd, cwd=str(REPO_ROOT), env=cli_env, check=True)
                rows_p = json.loads(rows_file.read_text())
                all_rows[cname].extend(rows_p)
                sr_p = 100.0 * sum(1 for r in rows_p if r["success"]) / max(len(rows_p), 1)
                print(
                    f"[D6.1 CF:{args.model}] {proto}/{cname}: SR={sr_p:.1f}% (n={len(rows_p)}) in {time.monotonic()-t0:.1f}s",
                    flush=True,
                )
            snaps_file.unlink(missing_ok=True)
        finally:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
            sock_path.unlink(missing_ok=True)

    summary: Dict[str, Any] = {
        "model": args.model,
        "label": MODEL_SPECS[args.model]["label"],
        "n_snapshots": len(all_rows["orig"]),
        "conditions": {},
        "paired_vs_orig": {},
    }
    for cname in CONDITIONS:
        rs = all_rows[cname]
        summary["conditions"][cname] = {
            "all": summarize_condition_rows(rs),
            "bib": summarize_condition_rows([r for r in rs if r["is_bib"]]),
            "non_bib": summarize_condition_rows([r for r in rs if not r["is_bib"]]),
        }
    for cname in ("mask_place", "swap_same_task"):
        ss = swap_specs if cname == "swap_same_task" else None
        summary["paired_vs_orig"][cname] = {
            "all": paired_compare_and_tracking(all_rows[cname], all_rows["orig"], ss),
            "bib": paired_compare_and_tracking(
                [r for r in all_rows[cname] if r["is_bib"]],
                [r for r in all_rows["orig"] if r["is_bib"]],
                ss,
            ),
            "non_bib": paired_compare_and_tracking(
                [r for r in all_rows[cname] if not r["is_bib"]],
                [r for r in all_rows["orig"] if not r["is_bib"]],
                ss,
            ),
        }

    _atomic_write_json(all_rows, out_dir / "all_rows.json")
    _atomic_write_json(summary, summary_path)
    print(f"[D6.1 CF:{args.model}] DONE -> {summary_path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D6.1 Part 3: Closed-Loop Counterfactual Placement Intervention")
    p.add_argument("--role", type=str, default="run", choices=("run", "server", "client"))
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_ORDER))
    p.add_argument("--prompt-mode", type=str, default="default", choices=("default", "shifted"))
    p.add_argument("--cond-id", type=int, default=0)
    p.add_argument("--socket", type=str, default="")
    p.add_argument("--snaps-in", type=str, default="")
    p.add_argument("--rows-out", type=str, default="")
    p.add_argument("--gt-path", type=str, default=str(D61_GT_DIR / "combo_fine_gt.pkl"))
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--seed-base", type=int, default=2000)
    p.add_argument("--egl-id", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    if a.role == "server":
        run_server(a)
    elif a.role == "client":
        run_client(a)
    else:
        run_model(a)
