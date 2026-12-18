#!/usr/bin/env python3
"""D6 Phase 0 (Item 3): Paired Post-Grasp Rollout Diagnostics on Frozen LAM / D2 / D3.

Restores IDENTICAL saved post-grasp MuJoCo physical states (`108` clean post-grasp snapshots
across all 10 LIBERO Combination Unseen-10 tasks: `52 default + 56 shifted`, `35 BiB + 73 Non-BiB`)
and runs paired second-half rollouts for existing checkpoints (`lam_base`, `d2_e38b`, `d3_cell_reuse`)
under 3 strictly controlled prompt demo conditions:
  1. `orig`            : Unperturbed original prompt demo.
  2. `mask_place`      : Masks all placement/post-grasp chunks (`m >= m_grasp`) via `chunk_pad_mask=True`
                         (pre-grasp chunk positions remain bit-identical to `orig`).
  3. `swap_place_exec` : Keeps original pre-grasp chunks `[0..m_grasp-1]` and splices the placement
                         segment `[m_grasp_alt..M_alt-1]` from a `train_full` demo with the EXACT SAME
                         goal container but a DIFFERENT source bowl (same goal, different execution!).

Logs full physical telemetry per episode:
  - Conditional placement SR (overall, BiB / 套碗, Non-BiB / 非套碗)
  - Release XY / Z (`release_dxy_m`, `release_dx_m`, `release_dy_m`, `release_dz_m`, `released_too_high`)
  - Offset (`min_d_goal_xy_m`, `final_d_goal_xy_m`, `near_goal_offset`)
  - Collision (`release_or_collision_fail`, `max_goal_disp_m`, `knocked_goal`, `tipped`, `ever_goal_contact`, `ever_obs_contact`)
  - Paired condition sensitivity (`ΔSR`, exact McNemar `p`, `||Δrelease_xy||`, `|Δrelease_dz|`).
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

import h5py
import numpy as np
import torch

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
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_PATCHES_4X4,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d2.policy import OnlineDINOv2P4x4Encoder, load_d2_policy_from_ckpt
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d4_3.oracle import parse_bddl_goals, parse_bddl_regions
from exp_d.d4_3_1 import D431_ORACLE_CACHE_DIR, D431_P0_PLACE_DIR
from exp_d.d4_3_1.analyze_p0_placement import refine_wp_subcat, wilson_ci
from exp_d.d4_3_1.diag_p0_placement_rollout import (
    _check_contact_sets,
    _collect_geom_ids_for_prefix,
    _get_table_top_z,
    _resolve_sim_entity_3d,
)
from exp_d.d6 import BASELINE_MODELS, D6_PHASE0_DIR, ensure_dirs

CONDITIONS = ("orig", "mask_place", "swap_place_exec")
REQ_HDR_FMT = "<iiiiii"  # (task_idx, donor_slot, step_seed, cond_id, layout_id, replan_idx)
REQ_HDR_BYTES = struct.calcsize(REQ_HDR_FMT)


def _mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    prob = sum(math.comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return min(1.0, 2.0 * prob)


def _build_same_goal_alt_specs(tasks: List[str]) -> Dict[Tuple[int, int, str], Dict[str, Any]]:
    """For every `(task_idx, slot, prompt_mode)`, pick a deterministic `train_full` demo with
    the EXACT SAME goal container (`_and_place_it_<goal>`) but a DIFFERENT source bowl!
    """
    m_c = load_benchmark_metadata_and_actions("combination")
    ep_base = int(m_c["ep_id_base"])
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")

    # Group train_full episodes by (task) -> list of (gid, ep_dict, rec)
    by_task: Dict[str, List[Tuple[int, Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for ei, ep in enumerate(m_c["episodes"]):
        gid = ep_base + int(ei)
        if gid not in idx.records_by_gid:
            continue
        rec = idx.records_by_gid[gid]
        if rec["split"] == "test":
            continue
        if int(rec["length"]) < 2 * CHUNK_FRAMES_S4:
            continue
        by_task[str(ep["task"])].append((gid, ep, rec))

    specs: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for ti, task in enumerate(tasks):
        goal_suffix = task.split("_and_place_it_")[-1]
        alt_tasks = sorted(
            tt for tt in by_task.keys()
            if tt != task and tt.split("_and_place_it_")[-1] == goal_suffix and len(by_task[tt]) > 0
        )
        assert len(alt_tasks) >= 1, f"No same-goal different-source train_full task found for {task}"
        for proto in ("default", "shifted"):
            shift_off = COMBO_SHIFT_OFFSET if proto == "shifted" else 0
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off
                alt_task = alt_tasks[di % len(alt_tasks)]
                cands = by_task[alt_task]
                gid, ep, rec = cands[(di // len(alt_tasks) + slot) % len(cands)]
                # Exact first gripper-close frame from HDF5 actions (LIBERO closed_sign=+1 -> a[:,6] > 0.2)
                s4_ln = int(rec["length"])
                M_alt = (s4_ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
                with h5py.File(ep["h5_path"], "r") as hf:
                    a7 = hf["data"][ep["demo_key"]]["actions"][:]
                close_idx = np.where(a7[:, 6] > 0.2)[0]
                t_close = int(close_idx[0]) if len(close_idx) > 0 else len(a7) // 3
                m_grasp_alt = max(1, min(M_alt - 2, t_close // (CHUNK_FRAMES_S4 * TEMPORAL_STRIDE_S4)))
                specs[(ti, slot, proto)] = {
                    "alt_task": alt_task,
                    "alt_gid": int(gid),
                    "alt_demo_key": str(ep["demo_key"]),
                    "alt_rec": rec,
                    "M_alt": int(M_alt),
                    "m_grasp_alt": int(m_grasp_alt),
                    "t_close_raw": int(t_close),
                }
    return specs


class PairedPostGraspEngine:
    """Policy server supporting `orig`, `mask_place`, and `swap_place_exec` on one frozen model."""

    def __init__(
        self,
        *,
        model_key: str,
        prompt_mode: str,
        device: torch.device,
        demo_oracle_path: Path,
        use_bf16: bool = True,
    ):
        assert model_key in BASELINE_MODELS, f"Unknown model_key={model_key!r}"
        self.model_key = model_key
        self.spec = BASELINE_MODELS[model_key]
        self.prompt_mode = prompt_mode
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks()
        with open(demo_oracle_path, "rb") as f:
            self.demo_oracle = pickle.load(f)

        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        if self.spec["family"] == "d3":
            self.behavior_encoder, _ = load_frozen_d3_encoder(self.spec["encoder_ckpt"], device=device)
        else:
            self.behavior_encoder = load_frozen_d2_encoder(self.spec["encoder_ckpt"], device=device)
        self.policy, _ = load_d2_policy_from_ckpt(self.spec["combo_policy_ckpt"], device=device)
        self.max_chunks = int(self.policy.reference_reader.chunk_pos_emb.shape[1])

        # Pre-encoded projected demo tensors `(M, 32, 384)` and per-chunk pad masks `(M,)` per (cond_id, ti, slot)
        self.prompts: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.swap_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._preencode_all_conditions()
        print(
            f"[P0PostGraspServer:{model_key}/{prompt_mode}] Ready in {time.monotonic()-t0:.1f}s "
            f"(3 conditions x {len(self.tasks)*DEFAULT_PROMPT_SLOTS} prompts, max_chunks={self.max_chunks})",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_rec_768(
        self,
        rec: Dict[str, Any],
        mm_cache: Dict[str, np.ndarray],
        cache_latents: Optional[torch.Tensor],
        cache_spans: Optional[Dict[int, Tuple[int, int]]],
    ) -> torch.Tensor:
        gid = int(rec["ep_id"])
        if cache_latents is not None and cache_spans is not None and gid in cache_spans:
            c_off, c_ln = cache_spans[gid]
            return cache_latents[c_off : c_off + c_ln].float().to(self.device)
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        return self.behavior_encoder.encode_s4_episode_to_chunks(
            torch.from_numpy(arr), batch_chunks=128, use_bf16=True
        ).float().to(self.device)

    @torch.inference_mode()
    def _preencode_all_conditions(self) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
        shift_off = COMBO_SHIFT_OFFSET if self.prompt_mode == "shifted" else 0
        alt_specs = _build_same_goal_alt_specs(self.tasks)

        cache_latents, cache_spans = None, None
        cc_path = self.spec.get("chunk_cache")
        if cc_path is not None and Path(cc_path).is_file():
            c_pl = torch.load(Path(cc_path), map_location="cpu", weights_only=False)
            cache_latents = c_pl["chunk_latents"]
            cache_spans = c_pl["ep_chunk_spans"]

        mm_cache: Dict[str, np.ndarray] = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )

        for ti, task in enumerate(self.tasks):
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off
                rec_orig = idx.test_by_task_demo[(task, f"demo_{di}")]
                p_orig = self._encode_rec_768(rec_orig, mm_cache, cache_latents, cache_spans)  # (M_orig, 32, 768)
                M_orig = int(p_orig.shape[0])
                ora = self.demo_oracle[(task, di)]
                m_grasp_orig = max(1, min(M_orig - 1, int(ora["m_grasp"])))

                # Project orig demo
                with amp_ctx:
                    m_orig = self.policy.project_demo_tokens(p_orig.unsqueeze(0), chunk_pad_mask=None).squeeze(0).float()

                # Cond 0: orig (all chunks unmasked)
                mask_orig = torch.zeros((M_orig,), dtype=torch.bool, device=self.device)
                self.prompts[(0, ti, slot)] = (m_orig.contiguous(), mask_orig)

                # Cond 1: mask_place (exact same m_orig tensor, placement chunks m >= m_grasp_orig masked out!)
                mask_place = torch.zeros((M_orig,), dtype=torch.bool, device=self.device)
                mask_place[m_grasp_orig:] = True
                self.prompts[(1, ti, slot)] = (m_orig.contiguous(), mask_place)

                # Cond 2: swap_place_exec (orig pre-grasp + same-goal different-source placement chunks)
                aspec = alt_specs[(ti, slot, self.prompt_mode)]
                p_alt = self._encode_rec_768(aspec["alt_rec"], mm_cache, cache_latents, cache_spans)
                m_grasp_alt = int(aspec["m_grasp_alt"])
                p_spliced = torch.cat([p_orig[:m_grasp_orig], p_alt[m_grasp_alt:]], dim=0)
                if p_spliced.shape[0] > self.max_chunks:
                    p_spliced = p_spliced[: self.max_chunks]
                with amp_ctx:
                    m_swap = self.policy.project_demo_tokens(p_spliced.unsqueeze(0), chunk_pad_mask=None).squeeze(0).float()
                mask_swap = torch.zeros((int(m_swap.shape[0]),), dtype=torch.bool, device=self.device)
                self.prompts[(2, ti, slot)] = (m_swap.contiguous(), mask_swap)
                self.swap_meta[(ti, slot)] = {
                    "orig_task": task,
                    "orig_demo_idx": int(di),
                    "orig_M": M_orig,
                    "orig_m_grasp": m_grasp_orig,
                    "alt_task": aspec["alt_task"],
                    "alt_demo_key": aspec["alt_demo_key"],
                    "alt_M": int(p_alt.shape[0]),
                    "alt_m_grasp": m_grasp_alt,
                    "spliced_M": int(m_swap.shape[0]),
                }
        mm_cache.clear()

    @torch.inference_mode()
    def infer_batch(
        self, items: List[Tuple[int, int, int, int, int, int, np.ndarray]]
    ) -> List[Tuple[np.ndarray, float, float]]:
        B = len(items)
        rgbs = np.stack([it[6] for it in items], axis=0)  # (B, 2, 2, 128, 128, 3)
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

        M_max = max(int(t.shape[0]) for t in pre_list)
        D = int(pre_list[0].shape[-1])
        K = int(pre_list[0].shape[1])
        pre_pad = torch.zeros((B, M_max, K, D), dtype=torch.float32, device=self.device)
        chunk_pad_mask = torch.ones((B, M_max), dtype=torch.bool, device=self.device)
        for i, (t, cm) in enumerate(zip(pre_list, mask_list)):
            ml = int(t.shape[0])
            pre_pad[i, :ml] = t
            chunk_pad_mask[i, :ml] = cm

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
            demo_pad_flat = chunk_pad_mask[:, :, None].expand(B, M_max, K).reshape(B, M_max * K)
            z_ref, attn_stack = self.policy.reference_reader(
                pre_pad.reshape(B, M_max * K, D),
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
        raw_slot = attn_stack[-1].float().mean(dim=1)  # (B, M_max*K)
        sink_b = (1.0 - raw_slot.sum(dim=-1)).clamp(0.0, 1.0).cpu().numpy()
        chunk_w = raw_slot.reshape(B, M_max, K).sum(dim=-1)
        weights = chunk_w / chunk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_np = weights.cpu().numpy()

        out: List[Tuple[np.ndarray, float, float]] = []
        for i in range(B):
            max_w = float(w_np[i].max()) if w_np[i].size > 0 else 0.0
            out.append((act_7d[i].astype(np.float32), float(sink_b[i]), max_w))
        return out


def run_server(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    engine = PairedPostGraspEngine(
        model_key=args.model,
        prompt_mode=args.prompt_mode,
        device=device,
        demo_oracle_path=Path(args.demo_oracle),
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
                items = [b[0] for b in batch]
                res = engine.infer_batch(items)
                for (_, ev, box), r in zip(batch, res):
                    box["res"] = r
                    ev.set()
        except Exception as e:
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
                payload = act.astype(np.float32).tobytes() + struct.pack("<ff", sink, max_w)
                conn.sendall(payload)
        except Exception:
            pass
        finally:
            conn.close()

    bw = threading.Thread(target=_batch_worker, daemon=True)
    bw.start()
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
    rgb = np.stack(
        [
            np.stack([history[0]["agentview_image"], history[0]["robot0_eye_in_hand_image"]], axis=0),
            np.stack([history[1]["agentview_image"], history[1]["robot0_eye_in_hand_image"]], axis=0),
        ],
        axis=0,
    ).astype(np.uint8)
    hdr = struct.pack(REQ_HDR_FMT, task_idx, donor_slot, step_seed, cond_id, layout_id, replan_idx)
    sock.sendall(hdr + rgb.tobytes())
    resp = _recv_exact(sock, RESP_TOTAL_BYTES)
    assert len(resp) == RESP_TOTAL_BYTES
    act = np.frombuffer(resp[:RESP_ACT_BYTES], dtype=np.float32).reshape(EXEC_HORIZON, 7).copy()
    sink, max_w = struct.unpack("<ff", resp[RESP_ACT_BYTES:])
    return act, float(sink), float(max_w)


def _classify_postgrasp_physics(
    *,
    succ: bool,
    steps: int,
    max_steps: int,
    p_bowl: np.ndarray,
    p_ee: np.ndarray,
    p_goal: np.ndarray,
    bowl_up_z: np.ndarray,
    grip_width: np.ndarray,
    cmd_grip: np.ndarray,
    ee_bowl_contact: np.ndarray,
    bowl_goal_contact: np.ndarray,
    bowl_obstacle_contact: np.ndarray,
    dist_names: List[str],
    dist_xy_mat: np.ndarray,
    goal_name: str,
) -> Dict[str, Any]:
    """Full post-grasp physical telemetry (starting from t_grasp = 0, already grasped & lifted)."""
    T = len(p_bowl)
    d_goal_3d = np.linalg.norm(p_bowl - p_goal, axis=-1)
    d_goal_xy = np.linalg.norm(p_bowl[:, :2] - p_goal[:, :2], axis=-1)
    ee_bowl_d = np.linalg.norm(p_ee - p_bowl, axis=-1)
    goal_disp = np.linalg.norm(p_goal - p_goal[0:1], axis=-1)

    t_release = -1
    intentional_release = False
    slipped_while_closed = False
    still_held_at_end = False

    sep = ee_bowl_d > 0.105
    grip_open_seq = (cmd_grip < -0.2) | (grip_width > 0.062)
    for t_cur in range(3, T):
        was_closed = bool(np.any(cmd_grip[max(0, t_cur - 16) : t_cur] > 0.2)) or (t_cur < 16)
        opened_now = bool(grip_open_seq[t_cur] and was_closed and (ee_bowl_d[t_cur] < 0.13))
        sep_now = bool(t_cur + 2 < T and sep[t_cur] and sep[t_cur + 1] and sep[t_cur + 2])
        if opened_now:
            t_release = t_cur
            intentional_release = True
            break
        if sep_now:
            t_release = t_cur
            lo, hi = max(0, t_cur - 12), min(T, t_cur + 6)
            if bool(np.any(grip_open_seq[lo:hi])):
                intentional_release = True
            else:
                slipped_while_closed = True
            break
    if t_release < 0:
        still_held_at_end = bool(ee_bowl_d[-1] < 0.105 or ee_bowl_contact[-1])

    rel_i = t_release if t_release >= 0 else (T - 1)
    rel_vec_xy = p_bowl[rel_i, :2] - p_goal[rel_i, :2]
    d_goal_at_rel_xy = float(np.linalg.norm(rel_vec_xy))
    d_goal_at_rel_3d = float(d_goal_3d[rel_i])
    z_excess_at_rel = float(p_bowl[rel_i, 2] - p_goal[rel_i, 2])
    rel_z_world = float(p_bowl[rel_i, 2])

    min_d_goal_xy = float(d_goal_xy.min())
    min_d_goal_3d = float(d_goal_3d.min())
    final_d_goal_xy = float(d_goal_xy[-1])
    final_d_goal_3d = float(d_goal_3d[-1])
    max_goal_disp = float(goal_disp.max())
    min_bowl_up_z = float(bowl_up_z.min())
    final_bowl_up_z = float(bowl_up_z[-1])
    ever_goal_contact = bool(np.any(bowl_goal_contact))
    ever_obs_contact = bool(np.any(bowl_obstacle_contact))

    best_dist_name, best_dist_xy, best_dist_gain = "", 9.99, 0.0
    if dist_xy_mat.shape[1] > 0:
        for di, dname in enumerate(dist_names):
            d_init = float(dist_xy_mat[0, di])
            d_min = float(dist_xy_mat[:, di].min())
            gain = d_init - d_min
            if d_init > 0.08 and d_min < best_dist_xy and gain > 0.04:
                best_dist_xy, best_dist_name, best_dist_gain = d_min, dname, gain

    is_wide_goal = any(
        k in goal_name for k in ("plate", "wooden_cabinet", "flat_stove", "table_center", "between_plate")
    )
    r_tight = 0.105 if is_wide_goal else 0.085
    r_near = 0.145 if is_wide_goal else 0.125

    bounced_or_rolled = bool((final_d_goal_xy - min_d_goal_xy) > 0.035)
    knocked_goal = bool(max_goal_disp > 0.035)
    tipped = bool((final_bowl_up_z < 0.72) or (min_bowl_up_z < 0.60))
    released_too_high = bool(intentional_release and (z_excess_at_rel > 0.095))
    collision_event = bool(knocked_goal or tipped or bounced_or_rolled or (ever_obs_contact and not succ))

    # Build record compatible with D4.3.1 `refine_wp_subcat`
    if succ:
        raw_subcat = "success"
    elif slipped_while_closed and min_d_goal_xy > r_tight:
        raw_subcat = "drop_in_transit"
    elif (min_d_goal_xy > r_near and best_dist_xy < 0.11 and best_dist_xy + 0.03 < min_d_goal_xy) or (
        intentional_release and min_d_goal_xy > 0.15 and d_goal_at_rel_xy > 0.15
    ):
        raw_subcat = "wrong_target_approach"
    elif steps >= max_steps and (still_held_at_end or t_release < 0):
        raw_subcat = "timeout_stall"
    elif min_d_goal_xy <= r_tight and min_d_goal_3d <= 0.15:
        if ever_goal_contact or ever_obs_contact or bounced_or_rolled or knocked_goal or tipped or released_too_high:
            raw_subcat = "release_or_collision_fail"
        else:
            raw_subcat = "near_goal_offset"
    elif min_d_goal_xy <= r_near and intentional_release:
        raw_subcat = "release_or_collision_fail" if (knocked_goal or tipped) else "near_goal_offset"
    elif t_release >= 0 and min_d_goal_xy > r_near:
        raw_subcat = "wrong_target_approach" if (best_dist_xy < 0.13 and best_dist_gain > 0.05) else "drop_in_transit"
    else:
        raw_subcat = "undetermined"

    rec = {
        "success": bool(succ),
        "failure_type": "success" if succ else "grasped_wrong_place_or_drop",
        "goal_entity": goal_name,
        "wp_subcat_raw": raw_subcat,
        "ever_cleanly_grasped": True,
        "t_release": int(t_release),
        "t_release_rel": int(t_release),
        "released": bool(t_release >= 0),
        "intentional_release": bool(intentional_release),
        "slipped_while_closed": bool(slipped_while_closed),
        "still_held_at_end": bool(still_held_at_end),
        "release_dx_m": round(float(rel_vec_xy[0]), 4),
        "release_dy_m": round(float(rel_vec_xy[1]), 4),
        "d_goal_at_release_xy_m": round(d_goal_at_rel_xy, 4),
        "d_goal_at_release_3d_m": round(d_goal_at_rel_3d, 4),
        "z_excess_at_rel_m": round(z_excess_at_rel, 4),
        "release_z_world_m": round(rel_z_world, 4),
        "released_too_high": released_too_high,
        "min_d_goal_xy_m": round(min_d_goal_xy, 4),
        "min_d_goal_3d_m": round(min_d_goal_3d, 4),
        "final_d_goal_xy_m": round(final_d_goal_xy, 4),
        "final_d_goal_3d_m": round(final_d_goal_3d, 4),
        "max_goal_disp_m": round(max_goal_disp, 4),
        "min_bowl_up_z": round(min_bowl_up_z, 4),
        "final_bowl_up_z": round(final_bowl_up_z, 4),
        "ever_goal_contact": ever_goal_contact,
        "ever_obs_contact": ever_obs_contact,
        "bounced_or_rolled": bounced_or_rolled,
        "knocked_goal": knocked_goal,
        "tipped": tipped,
        "collision_event": collision_event,
        "nearest_distractor_name": best_dist_name,
        "nearest_distractor_xy_m": round(best_dist_xy, 4) if best_dist_xy < 9.0 else None,
        "nearest_distractor_gain_m": round(best_dist_gain, 4),
        "steps": int(steps),
    }
    if not succ:
        ref_sc, ref_reason = refine_wp_subcat(rec)
    else:
        ref_sc, ref_reason = "success", "success"
    rec["wp_subcat"] = ref_sc
    rec["wp_fine_reason"] = ref_reason
    return rec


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

            phys = _classify_postgrasp_physics(
                succ=succ,
                steps=steps,
                max_steps=max_steps,
                p_bowl=np.asarray(p_bowl_l, dtype=np.float64),
                p_ee=np.asarray(p_ee_l, dtype=np.float64),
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
            phys.update(
                {
                    "task_idx": int(task_idx),
                    "task": task,
                    "is_bib": bool("bowl" in goal_entity.lower()),
                    "layout": int(qi),
                    "prompt_mode": str(snap["prompt_mode"]),
                    "donor_slot": int(donor_slot),
                    "condition": CONDITIONS[cond_id],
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
    int_rel = [r for r in rows if r["intentional_release"]]
    sub_c = Counter(r["wp_subcat"] for r in rows)
    return {
        "n": N,
        "succ": n_succ,
        "cond_sr_pct": round(100.0 * n_succ / N, 2),
        "cond_sr_ci95": list(wilson_ci(n_succ, N)),
        "released_pct": round(100.0 * len(rel_rows) / N, 2),
        "intentional_release_pct": round(100.0 * len(int_rel) / N, 2),
        "still_held_pct": round(100.0 * sum(1 for r in rows if r["still_held_at_end"]) / N, 2),
        "release_dxy_mean_cm": round(100.0 * float(np.mean([r["d_goal_at_release_xy_m"] for r in rows])), 2),
        "release_dxy_med_cm": round(100.0 * float(np.median([r["d_goal_at_release_xy_m"] for r in rows])), 2),
        "release_dz_mean_cm": round(100.0 * float(np.mean([r["z_excess_at_rel_m"] for r in rows])), 2),
        "release_dz_med_cm": round(100.0 * float(np.median([r["z_excess_at_rel_m"] for r in rows])), 2),
        "released_too_high_pct": round(100.0 * sum(1 for r in rows if r["released_too_high"]) / N, 2),
        "min_d_goal_xy_mean_cm": round(100.0 * float(np.mean([r["min_d_goal_xy_m"] for r in rows])), 2),
        "final_d_goal_xy_mean_cm": round(100.0 * float(np.mean([r["final_d_goal_xy_m"] for r in rows])), 2),
        "max_goal_disp_mean_cm": round(100.0 * float(np.mean([r["max_goal_disp_m"] for r in rows])), 2),
        "knocked_goal_pct": round(100.0 * sum(1 for r in rows if r["knocked_goal"]) / N, 2),
        "tipped_pct": round(100.0 * sum(1 for r in rows if r["tipped"]) / N, 2),
        "collision_event_pct": round(100.0 * sum(1 for r in rows if r["collision_event"]) / N, 2),
        "near_goal_offset_pct": round(100.0 * sub_c["near_goal_offset"] / N, 2),
        "release_or_collision_fail_pct": round(100.0 * sub_c["release_or_collision_fail"] / N, 2),
        "wrong_target_pct": round(100.0 * sub_c["wrong_target_approach"] / N, 2),
        "drop_in_transit_pct": round(100.0 * sub_c["drop_in_transit"] / N, 2),
        "timeout_stall_pct": round(100.0 * sub_c["timeout_stall"] / N, 2),
        "wp_subcat_counts": dict(sub_c),
        "mean_sink": round(float(np.mean([r["mean_sink"] for r in rows])), 4),
        "mean_max_w": round(float(np.mean([r["mean_max_w"] for r in rows])), 4),
    }


def paired_compare(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Paired comparison `A vs B` matched by `(prompt_mode, task_idx, layout)`."""
    ma = {(r["prompt_mode"], r["task_idx"], r["layout"]): r for r in rows_a}
    mb = {(r["prompt_mode"], r["task_idx"], r["layout"]): r for r in rows_b}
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
    d_min_xy = [(ma[k]["min_d_goal_xy_m"] - mb[k]["min_d_goal_xy_m"]) * 100.0 for k in keys]
    return {
        "n_paired": n,
        "sr_a_pct": round(sr_a, 2),
        "sr_b_pct": round(sr_b, 2),
        "delta_sr_pp": round(sr_a - sr_b, 2),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "mcnemar_p": round(_mcnemar_exact_p(n10, n01), 6),
        "mean_release_xy_shift_cm": round(float(np.mean(d_rel_xy)), 2) if d_rel_xy else 0.0,
        "med_release_xy_shift_cm": round(float(np.median(d_rel_xy)), 2) if d_rel_xy else 0.0,
        "mean_release_z_shift_cm": round(float(np.mean(d_rel_z)), 2) if d_rel_z else 0.0,
        "delta_min_xy_cm": round(float(np.mean(d_min_xy)), 2) if d_min_xy else 0.0,
    }


def run_model(args: argparse.Namespace) -> None:
    ensure_dirs()
    libero_cfg_dir = _ensure_libero_cfg()
    demo_oracle_path = D431_ORACLE_CACHE_DIR / "combo_demo_oracles.pkl"
    assert demo_oracle_path.is_file(), f"Missing demo oracle cache: {demo_oracle_path}"

    snap_dir = D431_P0_PLACE_DIR / "d3_cell_reuse"
    snaps_by_proto: Dict[str, List[Dict[str, Any]]] = {}
    for proto in ("default", "shifted"):
        sp = snap_dir / f"post_grasp_snaps_{proto}.pkl"
        assert sp.is_file(), f"Missing shared post-grasp snapshots: {sp}"
        with open(sp, "rb") as f:
            snaps_by_proto[proto] = pickle.load(f)

    out_dir = D6_PHASE0_DIR / "postgrasp_rollout" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    if summary_path.is_file() and not args.overwrite:
        print(f"[P0PostGrasp] Skipping completed {args.model} -> {summary_path}", flush=True)
        return

    all_rows: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDITIONS}
    this_script = Path(__file__).resolve()

    for proto, snaps in snaps_by_proto.items():
        sock_path = Path(f"/tmp/d6_p0_postgrasp_{args.model}_{proto}_{os.getpid()}.sock")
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
                    f"[P0PostGrasp:{args.model}] {proto}/{cname}: SR={sr_p:.1f}% (n={len(rows_p)}) in {time.monotonic()-t0:.1f}s",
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
        "label": BASELINE_MODELS[args.model]["label"],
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
    for cname in ("mask_place", "swap_place_exec"):
        summary["paired_vs_orig"][cname] = {
            "all": paired_compare(all_rows[cname], all_rows["orig"]),
            "bib": paired_compare(
                [r for r in all_rows[cname] if r["is_bib"]],
                [r for r in all_rows["orig"] if r["is_bib"]],
            ),
            "non_bib": paired_compare(
                [r for r in all_rows[cname] if not r["is_bib"]],
                [r for r in all_rows["orig"] if not r["is_bib"]],
            ),
        }
    _atomic_write_json(all_rows, out_dir / "all_rows.json")
    _atomic_write_json(summary, summary_path)
    print(f"[P0PostGrasp:{args.model}] DONE -> {summary_path}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D6 Phase 0: Paired Post-Grasp Placement Diagnostics")
    p.add_argument("--role", type=str, default="run", choices=("run", "server", "client"))
    p.add_argument("--model", type=str, required=True, choices=tuple(BASELINE_MODELS.keys()))
    p.add_argument("--prompt-mode", type=str, default="default", choices=("default", "shifted"))
    p.add_argument("--cond-id", type=int, default=0)
    p.add_argument("--socket", type=str, default="")
    p.add_argument("--snaps-in", type=str, default="")
    p.add_argument("--rows-out", type=str, default="")
    p.add_argument("--demo-oracle", type=str, default=str(D431_ORACLE_CACHE_DIR / "combo_demo_oracles.pkl"))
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
