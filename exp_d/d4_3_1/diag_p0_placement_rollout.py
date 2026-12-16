#!/usr/bin/env python3
"""D4.3.1 P0 Placement Failure Physical Attribution + Reader Attention Capture + Post-Grasp Snapshots.

Runs stratified LIBERO Combination Unseen-10 rollouts (10 tasks x 12 layouts = 120 episodes/model:
6 `default` + 6 `shifted`) under the EXACT official E30/D2/D4.3 closed-loop protocol (`seed_base=2000`,
`EXEC_HORIZON=8`, `MAX_STEPS=550`), strictly reusing frozen existing checkpoints.

Simultaneously captures:
  1. Full per-step MuJoCo 3D physics (EE, gripper qpos, target bowl, distractor bowl, exact BDDL
     goal center, all distractor containers/regions, MuJoCo contact flags, bowl tilt, goal displacement)
     for mutually-exclusive 6-way `wp` physical attribution:
       - `wrong_target_approach`     (错误目标趋近)
       - `drop_in_transit`           (搬运掉落 / 抓起滑脱)
       - `near_goal_offset`          (正确目标附近放置偏移)
       - `release_or_collision_fail` (松爪/碰撞/顶翻失败)
       - `timeout_stall`             (超时滞留/未松爪)
       - `undetermined`              (无法判断)
  2. Full 4-layer ReferenceReader cross-attention tensors `(4, M, 32)` + `sink (4,)` +
     `last_qcam (2, M, 32)` at every replan step (zero IPC overhead; stored on server side).
  3. Post-grasp MuJoCo state snapshots (`sim_state`, `history_rgb`, `replan_idx`, `step_seed`)
     immediately after clean grasp+lift so P1 causal Reader attention interventions can run
     directly from identical post-grasp physical states.
"""

from __future__ import annotations

import argparse
import csv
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import extract_exec_actions
from e5.eval_libero_chain import (
    DEFAULT_PROMPT_SLOTS,
    EXEC_HORIZON,
    MAX_STEPS,
    OPEN_GRIPPER,
    WARMUP_STEPS,
    _atomic_write_json,
)
from e20.policy_server import (
    RESP_ACT_BYTES,
    RESP_TOTAL_BYTES,
    RGB_BYTES,
    RGB_SHAPE,
    _recv_exact,
)
from e20.run_eval_suite import _ensure_libero_cfg
from e29 import LIBERO_PYTHON
from e30 import COMBO_BDDL_DIR, COMBO_INIT_DIR, get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET
from e30.eval_probes import _categorize_combo_task

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    NUM_PATCHES_4X4,
)
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d2.policy import OnlineDINOv2P4x4Encoder, load_d2_policy_from_ckpt
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d4_3.oracle import parse_bddl_goals, parse_bddl_regions

from exp_d.d4_3_1 import (
    D431_P0_PLACE_DIR,
    MODEL_REGISTRY,
    STRATIFIED_DEFAULT_LAYOUTS,
    STRATIFIED_SHIFTED_LAYOUTS,
    ensure_dirs,
)

# Extended request header: (task_idx, donor_key, step_seed, override_slot, layout_id, replan_idx)
DIAG_REQ_HDR_FMT = "<iiiiii"
DIAG_REQ_HDR_BYTES = struct.calcsize(DIAG_REQ_HDR_FMT)


class DiagnosticPolicyEngine:
    """Exact D2/D3/D4.1/D4.3 policy server that ALSO records 4-layer Reader attention & supports logit bias."""

    def __init__(
        self,
        *,
        model_key: str,
        prompt_mode: str,
        device: torch.device,
        attn_out_path: Optional[Path] = None,
        use_bf16: bool = True,
        intervention_mode: str = "none",
        boost_beta: float = 0.0,
        demo_oracle_path: Optional[Path] = None,
        intervention_seed: int = 4310,
    ):
        assert model_key in MODEL_REGISTRY, f"Unknown model_key={model_key!r}"
        assert prompt_mode in ("default", "shifted")
        self.model_key = model_key
        self.spec = MODEL_REGISTRY[model_key]
        self.prompt_mode = prompt_mode
        self.device = device
        self.attn_out_path = Path(attn_out_path) if attn_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.intervention_mode = str(intervention_mode)
        self.boost_beta = float(boost_beta)
        self.intervention_seed = int(intervention_seed)

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks()
        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        if self.spec["family"] == "d3":
            self.behavior_encoder, _ = load_frozen_d3_encoder(self.spec["encoder_ckpt"], device=device)
        else:
            self.behavior_encoder = load_frozen_d2_encoder(self.spec["encoder_ckpt"], device=device)
        self.policy, self.payload = load_d2_policy_from_ckpt(self.spec["combo_policy_ckpt"], device=device)

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.prompt_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._preencode_all_prompts()

        # Optional demo oracle masks for causal Reader attention boost intervention
        self.demo_oracle: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None
        if demo_oracle_path is not None and Path(demo_oracle_path).is_file():
            with open(demo_oracle_path, "rb") as f:
                self.demo_oracle = pickle.load(f)

        # Recorded Reader attention per (task_idx, layout_id)
        self._attn_records: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        self._lock = threading.Lock()

        lens = [int(v.shape[0]) for v in self.prompt_pre.values()]
        print(
            f"[DiagServer:{model_key}/{prompt_mode}] Ready prompts={len(self.prompt_pre)} "
            f"(M={min(lens)}..{max(lens)}) interv={self.intervention_mode} beta={self.boost_beta} "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _preencode_all_prompts(self) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
        shift_off = COMBO_SHIFT_OFFSET if self.prompt_mode == "shifted" else 0
        jobs: List[Tuple[int, int, int, Dict[str, Any]]] = []
        for ti, task in enumerate(self.tasks):
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off
                rec = idx.test_by_task_demo[(task, f"demo_{di}")]
                jobs.append((ti, slot, di, rec))

        cache_latents, cache_spans = None, None
        cc_path = self.spec.get("chunk_cache")
        if cc_path is not None and Path(cc_path).is_file():
            c_pl = torch.load(Path(cc_path), map_location="cpu", weights_only=False)
            cache_latents = c_pl["chunk_latents"]
            cache_spans = c_pl["ep_chunk_spans"]

        jobs.sort(key=lambda x: (x[3]["patches_file"], int(x[3]["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        for ti, slot, di, rec in jobs:
            gid = int(rec["ep_id"])
            if self.spec["family"] == "d3" and cache_latents is not None and cache_spans is not None and gid in cache_spans:
                c_off, c_ln = cache_spans[gid]
                p_m_768 = cache_latents[c_off : c_off + c_ln].float().to(self.device)
            else:
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                p_m_768 = self.behavior_encoder.encode_s4_episode_to_chunks(
                    torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                )
            with amp_ctx:
                m_d = self.policy.project_demo_tokens(p_m_768.unsqueeze(0), chunk_pad_mask=None)
            self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
            self.prompt_meta[(ti, slot)] = {
                "task": self.tasks[ti],
                "demo_idx": int(di),
                "M": int(m_d.shape[1]),
            }
        mm_cache.clear()

    def _build_intervention_logit_bias(
        self,
        items: List[Tuple[int, int, int, int, int, int, np.ndarray]],
        lens: List[int],
        M_max: int,
    ) -> Optional[torch.Tensor]:
        """Build `(B, n_sinks + M_max*32)` additive cross-attention logit bias for P1 intervention."""
        if self.intervention_mode == "none" or abs(self.boost_beta) < 1e-8:
            return None
        assert self.demo_oracle is not None, "Intervention requires precomputed demo_oracle!"
        B = len(items)
        n_sinks = self.policy.reference_reader.num_attention_sink_tokens
        K = self.policy.latent_slots  # 32
        bias = torch.zeros((B, n_sinks + M_max * K), dtype=torch.float32, device=self.device)

        for i, it in enumerate(items):
            ti, slot, _step_seed, override_slot, layout_id, _replan_idx, _rgb = it
            # override_slot == -99 means "apply intervention only when post-grasp active"
            if override_slot == -99:
                continue
            meta = self.prompt_meta[(ti, slot)]
            key = (meta["task"], meta["demo_idx"])
            d_ora = self.demo_oracle[key]
            ml = lens[i]
            # Oracle masks of shape (ml, 32) bool
            stage_chunks = np.asarray(d_ora["post_grasp_chunks"], dtype=bool)[:ml]  # (ml,)
            goal_cells = np.asarray(d_ora["goal_cell_mask"], dtype=bool)[:ml]       # (ml, 32)
            stage_mask = np.repeat(stage_chunks[:, None], K, axis=1)                # (ml, 32)
            stage_goal_mask = stage_mask & goal_cells                               # (ml, 32)
            # Fallback if goal cell not visible in some chunk: use stage_mask
            if not stage_goal_mask.any():
                stage_goal_mask = stage_mask

            if self.intervention_mode == "oracle_stage_only":
                sel_mask = stage_mask
            elif self.intervention_mode == "oracle_stage_goal":
                sel_mask = stage_goal_mask
            elif self.intervention_mode == "oracle_goal_all_chunks":
                sel_mask = goal_cells
            elif self.intervention_mode == "random_matched_stage":
                # Same number of chunks chosen uniformly at random (deterministic per episode!)
                rng = np.random.default_rng(self.intervention_seed + ti * 1000 + layout_id)
                n_ch = int(stage_chunks.sum())
                ch_sel = np.zeros((ml,), dtype=bool)
                if n_ch > 0:
                    ch_sel[rng.choice(ml, size=min(n_ch, ml), replace=False)] = True
                sel_mask = np.repeat(ch_sel[:, None], K, axis=1)
            elif self.intervention_mode == "random_matched_stage_goal":
                # Exact same total number of boosted (chunk, cell) tokens sampled uniformly at random!
                rng = np.random.default_rng(self.intervention_seed + ti * 1000 + layout_id)
                n_tok = int(stage_goal_mask.sum())
                flat_sel = np.zeros((ml * K,), dtype=bool)
                if n_tok > 0:
                    flat_sel[rng.choice(ml * K, size=min(n_tok, ml * K), replace=False)] = True
                sel_mask = flat_sel.reshape(ml, K)
            else:
                raise ValueError(f"Unknown intervention_mode={self.intervention_mode!r}")

            sel_t = torch.from_numpy(sel_mask.reshape(-1)).to(self.device)
            bias[i, n_sinks : n_sinks + ml * K][sel_t] = self.boost_beta

        return bias

    def _run_reader_with_full_attn(
        self,
        h_q_reader: torch.Tensor,
        pre_pad: torch.Tensor,
        chunk_pad_mask: torch.Tensor,
        logit_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `FactorizedQKNormReferenceReader` forward returning full 4-layer cross-attention.

        Strictly identical math to `FactorizedQKNormReferenceReader.forward` when `logit_bias is None`.
        """
        reader = self.policy.reference_reader
        B, M, K, D = pre_pad.shape
        P = M * K
        m_flat = pre_pad.reshape(B, P, D)
        pad_flat = chunk_pad_mask[:, :, None].expand(B, M, K).reshape(B, P)

        c_pos = reader.chunk_pos_emb[:, :M, :, :].expand(1, M, K, D).reshape(1, P, D)
        memory = m_flat + c_pos
        mask = pad_flat
        n_sinks = reader.num_attention_sink_tokens
        if reader.attention_sink_tokens is not None:
            sink = reader.attention_sink_tokens.expand(B, n_sinks, D)
            memory = torch.cat([sink, memory], dim=1)
            sink_mask = torch.zeros((B, n_sinks), device=mask.device, dtype=torch.bool)
            mask = torch.cat([sink_mask, mask], dim=1)

        x = h_q_reader + reader.prompt_current_obs_pos_emb
        L_q = x.shape[1]
        L_m = memory.shape[1]
        attn_layers: List[torch.Tensor] = []

        for layer in reader.layers:
            # Self-attention
            x_sa_in = layer.norm1(x)
            sa_out, _ = layer.self_attn(x_sa_in, x_sa_in, x_sa_in, need_weights=False)
            x = x + layer.dropout1(sa_out)

            # Cross-attention (exact QKNormCrossAttention math + optional additive logit_bias)
            ca = layer.cross_attn
            qn_in = layer.norm2(x)
            q = ca.q_proj(qn_in).view(B, L_q, ca.num_heads, ca.head_dim).transpose(1, 2)
            k = ca.k_proj(memory).view(B, L_m, ca.num_heads, ca.head_dim).transpose(1, 2)
            v = ca.v_proj(memory).view(B, L_m, ca.num_heads, ca.head_dim).transpose(1, 2)
            q = ca.q_norm(q)
            k = ca.k_norm(k)

            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * ca.scale  # (B, H, L_q, L_m)
            if logit_bias is not None:
                scores = scores + logit_bias[:, None, None, :]
            scores = scores.masked_fill(mask[:, None, None, :], float("-inf"))
            attn_probs = F.softmax(scores, dim=-1)  # (B, H, L_q, L_m) fp32
            ca_out = torch.matmul(attn_probs.to(dtype=v.dtype), v)
            ca_out = ca_out.transpose(1, 2).contiguous().view(B, L_q, D)
            ca_out = ca.out_proj(ca_out)
            x = x + layer.dropout2(ca_out)

            # FFN
            ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm3(x)))))
            x = x + layer.dropout3(ff)

            # Save head-averaged demo attention (excluding sinks): (B, L_q, M*K)
            attn_layers.append(attn_probs.mean(dim=1)[..., n_sinks:])

        attn_stack = torch.stack(attn_layers, dim=0)  # (4, B, 64, M*32)
        raw_slot = attn_stack[-1].float().mean(dim=1)  # (B, M*32)
        demo_mass = raw_slot.sum(dim=-1)
        sink_mass = (1.0 - demo_mass).clamp(0.0, 1.0)
        chunk_w = raw_slot.reshape(B, M, K).sum(dim=-1)
        weights = chunk_w / chunk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return x, weights, sink_mass, attn_stack

    @torch.inference_mode()
    def predict_batch(
        self,
        items: List[Tuple[int, int, int, int, int, int, np.ndarray]],
    ) -> List[Tuple[np.ndarray, float, float]]:
        B = len(items)
        rgbs = np.stack([it[6] for it in items], axis=0)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))

        obs_flat = self.visual.encode_dual_camera_uint8(
            av, eh, convention="opengl", batch_size=max(64, 2 * B), out_dtype=torch.float16
        )
        obs_4x4 = obs_flat.view(B, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()

        mems = [self.prompt_pre[(it[0], it[1])] for it in items]
        lens = [int(m.shape[0]) for m in mems]
        M_max = max(lens)
        K = self.policy.latent_slots
        D_r = self.policy.reader_dim
        pre_pad = torch.zeros((B, M_max, K, D_r), device=self.device, dtype=torch.float32)
        chunk_pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            pre_pad[i, :ml] = m
            chunk_pad_mask[i, :ml] = False

        init_noise = torch.empty((B, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32)
        for i, it in enumerate(items):
            g = torch.Generator(device="cpu").manual_seed(int(it[2]) & 0xFFFFFFFF)
            init_noise[i] = torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=g)
        init_noise = init_noise.to(self.device)

        logit_bias = self._build_intervention_logit_bias(items, lens, M_max)

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            h_q_raw, h_q_reader = self.policy.encode_query(obs_4x4)
            z_ref, weights, sink_mass, attn_stack = self._run_reader_with_full_attn(
                h_q_reader, pre_pad, chunk_pad_mask, logit_bias=logit_bias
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
        w_np = weights.float().cpu().numpy()

        # Record compact Reader attention if enabled
        if self.attn_out_path is not None:
            # attn_stack: (4, B, 64, M_max*32)
            # Average over 64 query tokens -> (4, B, M_max, 32)
            attn_mean_all = attn_stack.float().mean(dim=2).reshape(4, B, M_max, K).cpu().numpy()
            # Last layer split by query camera: (B, 2_frame, 2_cam, 16_patch, M_max*32) -> mean over frame & patch -> (B, 2_qcam, M_max, 32)
            attn_last_qcam = (
                attn_stack[-1]
                .float()
                .reshape(B, 2, 2, 16, M_max, K)
                .mean(dim=(1, 3))
                .cpu()
                .numpy()
            )
            with self._lock:
                for i, it in enumerate(items):
                    ti, slot, _ss, _ov, layout_id, replan_idx, _rgb = it
                    ml = lens[i]
                    a4 = attn_mean_all[:, i, :ml, :].astype(np.float16)  # (4, ml, 32)
                    sink4 = (1.0 - a4.astype(np.float32).sum(axis=(1, 2))).clip(0.0, 1.0)
                    lq = attn_last_qcam[i, :, :ml, :].astype(np.float16)  # (2, ml, 32)
                    self._attn_records[(int(ti), int(layout_id))].append(
                        {
                            "replan_idx": int(replan_idx),
                            "donor_slot": int(slot),
                            "demo_idx": int(self.prompt_meta[(ti, slot)]["demo_idx"]),
                            "attn_4_m_32": a4,
                            "sink_4": sink4,
                            "last_qcam_2_m_32": lq,
                        }
                    )

        results: List[Tuple[np.ndarray, float, float]] = []
        for i in range(B):
            ml = lens[i]
            wi = w_np[i, :ml]
            results.append(
                (np.ascontiguousarray(act_7d[i], dtype=np.float32), float(np.argmax(wi)), float(np.max(wi)))
            )
        return results

    def save_attention_records(self) -> None:
        if self.attn_out_path is None:
            return
        with self._lock:
            out_dict = {}
            for (ti, layout_id), recs in self._attn_records.items():
                recs_sorted = sorted(recs, key=lambda r: r["replan_idx"])
                out_dict[(ti, layout_id)] = recs_sorted
        self.attn_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.attn_out_path.with_name(f".{self.attn_out_path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(out_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(self.attn_out_path)
        print(f"[DiagServer:{self.model_key}] Saved {len(out_dict)} episodes of Reader attn -> {self.attn_out_path}", flush=True)


class DiagUnixServer:
    """Batched Unix socket server matching E21UnixServer with 6-int extended header."""

    def __init__(self, engine: DiagnosticPolicyEngine, socket_path: Path, max_batch: int = 24, coalesce_ms: float = 4.0):
        import queue

        self.engine = engine
        self.socket_path = Path(socket_path)
        self.max_batch = int(max_batch)
        self.coalesce_s = float(coalesce_ms) / 1000.0
        self._q: "queue.Queue[Tuple[Tuple[Any, ...], threading.Event, List[Any]]]" = queue.Queue()
        self._stop = threading.Event()

    def _batch_worker(self) -> None:
        import queue

        while not self._stop.is_set():
            try:
                first = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            batch = [first]
            deadline = time.monotonic() + self.coalesce_s
            while len(batch) < self.max_batch:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    batch.append(self._q.get(timeout=rem))
                except queue.Empty:
                    break
            items = [b[0] for b in batch]
            try:
                outs = self.engine.predict_batch(items)
                for (_, ev, box), res in zip(batch, outs):
                    box.append((res, None))
                    ev.set()
            except Exception as exc:
                for _, ev, box in batch:
                    box.append((None, exc))
                    ev.set()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            while True:
                try:
                    hdr = _recv_exact(conn, DIAG_REQ_HDR_BYTES)
                except EOFError:
                    break
                ti, dkey, sseed, ov, layout_id, rep_idx = struct.unpack(DIAG_REQ_HDR_FMT, hdr)
                raw_rgb = _recv_exact(conn, RGB_BYTES)
                rgb = np.frombuffer(raw_rgb, dtype=np.uint8).reshape(RGB_SHAPE).copy()
                ev = threading.Event()
                box: List[Any] = []
                self._q.put(((ti, dkey, sseed, ov, layout_id, rep_idx, rgb), ev, box))
                ev.wait()
                res, err = box[0]
                if err is not None:
                    raise err
                act7, arg_w, max_w = res
                payload = np.ascontiguousarray(act7, dtype=np.float32).tobytes() + struct.pack("<ff", arg_w, max_w)
                conn.sendall(payload)
        finally:
            conn.close()

    def serve_forever(self) -> None:
        if self.socket_path.exists():
            self.socket_path.unlink()
        t_bat = threading.Thread(target=self._batch_worker, daemon=True)
        t_bat.start()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.socket_path))
        srv.listen(128)
        srv.settimeout(0.25)
        try:
            while not self._stop.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()
        finally:
            self._stop.set()
            srv.close()


def query_diag_server(
    sock: socket.socket,
    task_idx: int,
    donor_key: int,
    step_seed: int,
    override_slot: int,
    layout_id: int,
    replan_idx: int,
    history: List[Dict[str, np.ndarray]],
) -> Tuple[np.ndarray, float, float]:
    rgb = np.stack(
        [
            np.stack([history[0]["agentview_image"], history[0]["robot0_eye_in_hand_image"]], axis=0),
            np.stack([history[1]["agentview_image"], history[1]["robot0_eye_in_hand_image"]], axis=0),
        ],
        axis=0,
    ).astype(np.uint8, copy=False)
    hdr = struct.pack(
        DIAG_REQ_HDR_FMT,
        int(task_idx),
        int(donor_key),
        int(step_seed),
        int(override_slot),
        int(layout_id),
        int(replan_idx),
    )
    sock.sendall(hdr + np.ascontiguousarray(rgb).tobytes())
    raw = _recv_exact(sock, RESP_TOTAL_BYTES)
    actions = np.frombuffer(raw[:RESP_ACT_BYTES], dtype=np.float32).reshape(EXEC_HORIZON, 7).copy()
    diag = np.frombuffer(raw[RESP_ACT_BYTES:], dtype=np.float32)
    return actions, float(diag[0]), float(diag[1])


# =============================================================================
# MuJoCo Physics & 6-Way `wp` Failure Attribution
# =============================================================================

def _resolve_sim_entity_3d(sim: Any, entity: str, regions: Dict[str, Any], table_top_z: float) -> Optional[np.ndarray]:
    """Resolve BDDL object/site/region name in live robosuite sim -> exact 3D world pos."""
    model = sim.model
    data = sim.data
    for bname in (f"{entity}_main", entity):
        try:
            bid = model.body_name2id(bname)
            # Prefer visual geom center if available for consistent geometric center
            vgs = [
                gid for gid in range(model.ngeom)
                if model.geom_bodyid[gid] == bid and model.geom_group[gid] == 1
            ]
            if vgs:
                return np.mean([data.geom_xpos[g] for g in vgs], axis=0).astype(np.float64)
            return data.body_xpos[bid].copy().astype(np.float64)
        except Exception:
            pass
    try:
        sid = model.site_name2id(entity)
        return data.site_xpos[sid].copy().astype(np.float64)
    except Exception:
        pass
    cand_keys = [entity]
    if entity.endswith("_resized"):
        cand_keys.append(entity[: -len("_resized")])
    for key in cand_keys:
        if key in regions:
            _tgt, rng = regions[key]
            if rng is not None:
                x0, y0, x1, y1 = rng
                return np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), table_top_z + 0.03], dtype=np.float64)
    for sid2 in range(model.nsite):
        sn = model.site_id2name(sid2) or ""
        if sn.startswith(entity):
            return data.site_xpos[sid2].copy().astype(np.float64)
    return None


def _get_table_top_z(sim: Any) -> float:
    try:
        tid = sim.model.body_name2id("table")
        z_tops = [
            float(sim.data.geom_xpos[gid, 2] + sim.model.geom_size[gid, 2])
            for gid in range(sim.model.ngeom)
            if sim.model.geom_bodyid[gid] == tid
        ]
        if z_tops:
            return max(z_tops)
    except Exception:
        pass
    return 0.89


def _collect_geom_ids_for_prefix(sim: Any, prefixes: Sequence[str]) -> set[int]:
    out = set()
    for gid in range(sim.model.ngeom):
        gname = sim.model.geom_id2name(gid) or ""
        bid = int(sim.model.geom_bodyid[gid])
        bname = sim.model.body_id2name(bid) or ""
        if any(gname.startswith(p) or bname.startswith(p) for p in prefixes):
            out.add(gid)
    return out


def _check_contact_sets(sim: Any, set_a: set[int], set_b: set[int]) -> bool:
    if not set_a or not set_b:
        return False
    for ci in range(int(sim.data.ncon)):
        c = sim.data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in set_a and g2 in set_b) or (g2 in set_a and g1 in set_b):
            return True
    return False


def _classify_wp_physical(
    *,
    succ: bool,
    official_ftype: str,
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
    dist_xy_mat: np.ndarray,  # (T, N_dist)
    goal_name: str,
) -> Dict[str, Any]:
    """Classify every rollout & subdivide `wp` into 6 mutually-exclusive physical failure modes."""
    T = len(p_bowl)
    d_goal_3d = np.linalg.norm(p_bowl - p_goal, axis=-1)
    d_goal_xy = np.linalg.norm(p_bowl[:, :2] - p_goal[:, :2], axis=-1)
    ee_bowl_d = np.linalg.norm(p_ee - p_bowl, axis=-1)
    bowl_disp = np.linalg.norm(p_bowl - p_bowl[0:1], axis=-1)
    bowl_dz = p_bowl[:, 2] - p_bowl[0, 2]
    goal_disp = np.linalg.norm(p_goal - p_goal[0:1], axis=-1)

    # Holding mask: EE close to target bowl AND (contact OR lifted above initial z)
    held = (ee_bowl_d < 0.095) & (ee_bowl_contact | (bowl_dz > 0.020))
    lifted = held & ((bowl_dz > 0.025) | (bowl_disp > 0.045))
    lifted_idx = np.where(lifted)[0]
    ever_cleanly_grasped = bool(len(lifted_idx) >= 3)
    t_grasp = int(lifted_idx[0]) if len(lifted_idx) > 0 else -1

    # Detect release / drop after t_grasp
    t_release = -1
    intentional_release = False
    slipped_while_closed = False
    still_held_at_end = False

    if t_grasp >= 0:
        # Track last step in main holding segment or first clean release after grasp
        # Consider release when bowl separates from EE (>10.5cm for >=3 steps) or gripper opens while near/leaving bowl
        sep = ee_bowl_d[t_grasp:] > 0.105
        # Also gripper opening event: cmd_grip < -0.2 or grip_width > 0.062
        grip_open_seq = (cmd_grip < -0.2) | (grip_width > 0.062)
        for dt in range(3, T - t_grasp):
            t_cur = t_grasp + dt
            # Did gripper intentionally open after being closed?
            was_closed = bool(np.any((cmd_grip[max(t_grasp, t_cur - 16) : t_cur] > 0.2)))
            opened_now = bool(grip_open_seq[t_cur] and was_closed and (ee_bowl_d[t_cur] < 0.13))
            # Or separated cleanly from EE for >= 3 consecutive steps
            sep_now = bool(dt + 2 < len(sep) and sep[dt] and sep[dt + 1] and sep[dt + 2])
            if opened_now:
                t_release = t_cur
                intentional_release = True
                break
            if sep_now:
                t_release = t_cur
                # Check if gripper opened in a ±12 step window around separation
                lo = max(t_grasp, t_cur - 12)
                hi = min(T, t_cur + 6)
                if bool(np.any(grip_open_seq[lo:hi])):
                    intentional_release = True
                else:
                    slipped_while_closed = True
                break
        if t_release < 0:
            still_held_at_end = bool(held[-1] or ee_bowl_d[-1] < 0.105)

    # Key distances
    start_idx = t_grasp if t_grasp >= 0 else 0
    min_d_goal_xy = float(d_goal_xy[start_idx:].min())
    min_d_goal_3d = float(d_goal_3d[start_idx:].min())
    t_min_goal = int(start_idx + np.argmin(d_goal_xy[start_idx:]))
    final_d_goal_xy = float(d_goal_xy[-1])
    final_d_goal_3d = float(d_goal_3d[-1])
    d_goal_at_rel_xy = float(d_goal_xy[t_release]) if t_release >= 0 else final_d_goal_xy
    d_goal_at_rel_3d = float(d_goal_3d[t_release]) if t_release >= 0 else final_d_goal_3d
    z_excess_at_rel = float(p_bowl[t_release, 2] - p_goal[t_release, 2]) if t_release >= 0 else float(p_bowl[-1, 2] - p_goal[-1, 2])
    max_goal_disp = float(goal_disp[start_idx:].max())
    min_bowl_up_z = float(bowl_up_z[start_idx:].min())
    final_bowl_up_z = float(bowl_up_z[-1])
    ever_goal_contact = bool(np.any(bowl_goal_contact[start_idx:]))
    ever_obs_contact = bool(np.any(bowl_obstacle_contact[start_idx:]))
    max_dz = float(bowl_dz.max())

    # Distractor approach metrics (only distractors that are >10cm from true goal AND >8cm from bowl start)
    best_dist_name = ""
    best_dist_xy = 9.99
    best_dist_gain = 0.0
    if dist_xy_mat.shape[1] > 0:
        eval_t = t_release if t_release >= 0 else (T - 1)
        for di, dname in enumerate(dist_names):
            d_init = float(dist_xy_mat[0, di])
            d_end = float(dist_xy_mat[eval_t, di])
            d_min = float(dist_xy_mat[start_idx:, di].min())
            gain = d_init - d_min
            if d_init > 0.08 and d_min < best_dist_xy and gain > 0.04:
                best_dist_xy = d_min
                best_dist_name = dname
                best_dist_gain = gain

    # Goal-size-aware tight radius (plate / cabinet / stove are wider than ramekin / bowl / cookie_box)
    is_wide_goal = any(k in goal_name for k in ("plate", "wooden_cabinet", "flat_stove", "table_center", "between_plate"))
    r_tight = 0.105 if is_wide_goal else 0.085
    r_near = 0.145 if is_wide_goal else 0.125

    # Mutually-exclusive physical attribution
    if succ:
        wp_subcat = "success"
    elif official_ftype != "grasped_wrong_place_or_drop":
        wp_subcat = official_ftype  # wrong_bowl_grasped or never_grasped_approach_fail
    else:
        # Subdivide `wp` into the exact 6 requested physical categories:
        # 1. Grasp slip / never cleanly lifted OR slipped out of closed gripper in transit -> drop_in_transit
        if (not ever_cleanly_grasped) or (slipped_while_closed and min_d_goal_xy > r_tight):
            wp_subcat = "drop_in_transit"
        # 2. Wrong target approach: carried away toward a wrong container/surface OR intentionally released far from goal
        elif (
            (min_d_goal_xy > r_near and best_dist_xy < 0.11 and best_dist_xy + 0.03 < min_d_goal_xy)
            or (intentional_release and min_d_goal_xy > 0.15 and d_goal_at_rel_xy > 0.15)
        ):
            wp_subcat = "wrong_target_approach"
        # 3. Timeout: hit MAX_STEPS while still holding bowl or never completing release
        elif steps >= max_steps and (still_held_at_end or t_release < 0):
            # Even if hovering near goal, never released before timeout -> timeout_stall
            wp_subcat = "timeout_stall"
        # 4. Reached correct goal tight zone -> distinguish release/collision failure vs near-goal offset
        elif min_d_goal_xy <= r_tight and min_d_goal_3d <= 0.15:
            bounced_or_rolled = (final_d_goal_xy - min_d_goal_xy) > 0.035
            knocked_goal = max_goal_disp > 0.035
            tipped = (final_bowl_up_z < 0.72) or (min_bowl_up_z < 0.60)
            high_drop = intentional_release and (z_excess_at_rel > 0.095)
            rim_collision = ever_goal_contact or ever_obs_contact or bounced_or_rolled or knocked_goal or tipped or high_drop
            if rim_collision:
                wp_subcat = "release_or_collision_fail"
            else:
                wp_subcat = "near_goal_offset"
        # 5. Reached correct goal vicinity (`r_tight < min_d_goal_xy <= r_near`) and released cleanly -> near_goal_offset
        elif min_d_goal_xy <= r_near and intentional_release:
            if (max_goal_disp > 0.035) or (final_bowl_up_z < 0.72):
                wp_subcat = "release_or_collision_fail"
            else:
                wp_subcat = "near_goal_offset"
        # 6. Early release / drop mid-transit not near any distractor
        elif t_release >= 0 and min_d_goal_xy > r_near:
            if best_dist_xy < 0.13 and best_dist_gain > 0.05:
                wp_subcat = "wrong_target_approach"
            else:
                wp_subcat = "drop_in_transit"
        else:
            wp_subcat = "undetermined"

    return {
        "wp_subcat": wp_subcat,
        "ever_cleanly_grasped": ever_cleanly_grasped,
        "t_grasp": int(t_grasp),
        "t_release": int(t_release),
        "intentional_release": bool(intentional_release),
        "slipped_while_closed": bool(slipped_while_closed),
        "still_held_at_end": bool(still_held_at_end),
        "max_bowl_dz_m": round(max_dz, 4),
        "min_d_goal_xy_m": round(min_d_goal_xy, 4),
        "min_d_goal_3d_m": round(min_d_goal_3d, 4),
        "t_min_goal": int(t_min_goal),
        "d_goal_at_release_xy_m": round(d_goal_at_rel_xy, 4),
        "d_goal_at_release_3d_m": round(d_goal_at_rel_3d, 4),
        "final_d_goal_xy_m": round(final_d_goal_xy, 4),
        "final_d_goal_3d_m": round(final_d_goal_3d, 4),
        "z_excess_at_rel_m": round(z_excess_at_rel, 4),
        "max_goal_disp_m": round(max_goal_disp, 4),
        "final_bowl_up_z": round(final_bowl_up_z, 4),
        "ever_goal_contact": bool(ever_goal_contact),
        "ever_obs_contact": bool(ever_obs_contact),
        "nearest_distractor_name": best_dist_name,
        "nearest_distractor_xy_m": round(best_dist_xy, 4) if best_dist_xy < 9.0 else None,
        "nearest_distractor_gain_m": round(best_dist_gain, 4),
    }


def _run_diag_shard(
    job: Tuple[int, str, List[int], str, str, int, int, Optional[int], bool]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run MuJoCo episodes for one task's selected layouts and collect physical telemetry + post-grasp snapshots."""
    task_idx, task, layouts, prompt_mode, sock_path, max_steps, seed_base, egl_id, save_snaps = job
    if egl_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
    torch.set_num_threads(1)

    from libero.libero.envs.env_wrapper import ControlEnv

    bddl_path = COMBO_BDDL_DIR / f"{task}.bddl"
    bddl_text = bddl_path.read_text()
    goals = parse_bddl_goals(bddl_text)
    regions = parse_bddl_regions(bddl_text)
    assert len(goals) >= 1
    _pred, g_args = goals[0]
    target_bowl = str(g_args[0])
    goal_entity = str(g_args[1])
    other_bowl = "akita_black_bowl_2" if target_bowl == "akita_black_bowl_1" else "akita_black_bowl_1"

    init_file = COMBO_INIT_DIR / f"{task}.pruned_init"
    states = torch.load(str(init_file), weights_only=False, map_location="cpu")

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
    snaps: List[Dict[str, Any]] = []

    try:
        if hasattr(env.env, "visualize"):
            env.env.visualize({"robots": True, "env": False, "grippers": False})

        sim = env.env.sim
        table_top_z = _get_table_top_z(sim)
        grip_site_id = sim.model.site_name2id("gripper0_grip_site")
        target_bid = sim.model.body_name2id(f"{target_bowl}_main")
        other_bid = sim.model.body_name2id(f"{other_bowl}_main")

        # Contact geom sets
        ee_geoms = _collect_geom_ids_for_prefix(sim, ("gripper0_", "robot0_link7", "robot0_right_hand"))
        target_geoms = _collect_geom_ids_for_prefix(sim, (target_bowl,))
        goal_prefix = goal_entity.replace("_cook_region", "").replace("_top_side", "").replace("_resized", "")
        goal_geoms = (
            _collect_geom_ids_for_prefix(sim, (goal_prefix,))
            if not goal_entity.startswith("main_table")
            else set()
        )
        # Candidate distractor containers/regions in scene
        all_landmarks = [
            "plate_1",
            "glazed_rim_porcelain_ramekin_1",
            "cookies_1",
            "flat_stove_1_cook_region",
            "wooden_cabinet_1_top_side",
            other_bowl,
        ]
        obstacle_prefixes = [
            p.replace("_cook_region", "").replace("_top_side", "")
            for p in all_landmarks
            if p != goal_entity and p != target_bowl
        ]
        obstacle_geoms = _collect_geom_ids_for_prefix(sim, obstacle_prefixes) - goal_geoms - target_geoms

        for qi in layouts:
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

            init_t_pos = sim.data.body_xpos[target_bid].copy()
            init_o_pos = sim.data.body_xpos[other_bid].copy()
            p_goal_0 = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
            assert p_goal_0 is not None, f"Cannot resolve goal {goal_entity} in {task}"

            # Filter distractors strictly > 10cm away from true goal
            dist_entities: List[str] = []
            for lm in all_landmarks:
                if lm == goal_entity or lm == target_bowl:
                    continue
                plm = _resolve_sim_entity_3d(sim, lm, regions, table_top_z)
                if plm is not None and float(np.linalg.norm(plm[:2] - p_goal_0[:2])) > 0.10:
                    dist_entities.append(lm)

            # Per-step physical telemetry buffers
            p_bowl_l, p_ee_l, p_goal_l, upz_l = [], [], [], []
            gw_l, cg_l, ebc_l, bgc_l, boc_l, dxy_l = [], [], [], [], [], []

            def _record_step(cmd_g: float) -> Tuple[np.ndarray, np.ndarray, float]:
                pb = _resolve_sim_entity_3d(sim, target_bowl, regions, table_top_z)
                if pb is None:
                    pb = sim.data.body_xpos[target_bid].copy()
                pe = sim.data.site_xpos[grip_site_id].copy()
                pg = _resolve_sim_entity_3d(sim, goal_entity, regions, table_top_z)
                if pg is None:
                    pg = p_goal_0.copy()
                rmat = sim.data.body_xmat[target_bid].reshape(3, 3)
                upz = float(rmat[2, 2])
                gq = np.asarray(obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float64)
                gw = float(np.abs(gq).sum())
                ebc = _check_contact_sets(sim, ee_geoms, target_geoms)
                bgc = _check_contact_sets(sim, target_geoms, goal_geoms)
                boc = _check_contact_sets(sim, target_geoms, obstacle_geoms)
                drow = []
                for lm in dist_entities:
                    plm = _resolve_sim_entity_3d(sim, lm, regions, table_top_z)
                    drow.append(float(np.linalg.norm(pb[:2] - plm[:2])) if plm is not None else 9.99)
                p_bowl_l.append(pb)
                p_ee_l.append(pe)
                p_goal_l.append(pg)
                upz_l.append(upz)
                gw_l.append(gw)
                cg_l.append(float(cmd_g))
                ebc_l.append(ebc)
                bgc_l.append(bgc)
                boc_l.append(boc)
                dxy_l.append(drow)
                return pb, pe, gw

            _record_step(-1.0)
            max_t_disp = 0.0
            max_o_disp = 0.0
            steps = 0
            replan_idx = 0
            succ = bool(env.check_success())
            max_w_list: List[float] = []
            post_grasp_snap: Optional[Dict[str, Any]] = None
            post_grasp_replan_idx = -1

            while not succ and steps < max_steps:
                # Capture post-grasp snapshot at first replan boundary once bowl is lifted & held!
                if post_grasp_snap is None and len(p_bowl_l) > 0:
                    cur_pb = p_bowl_l[-1]
                    cur_pe = p_ee_l[-1]
                    cur_dz = float(cur_pb[2] - p_bowl_l[0][2])
                    cur_dp = float(np.linalg.norm(cur_pb - p_bowl_l[0]))
                    cur_ee_d = float(np.linalg.norm(cur_pe - cur_pb))
                    if cur_ee_d < 0.095 and (cur_dz > 0.030 or (cur_dp > 0.045 and ebc_l[-1])):
                        post_grasp_replan_idx = replan_idx
                        if save_snaps:
                            post_grasp_snap = {
                                "task_idx": int(task_idx),
                                "task": task,
                                "layout": int(qi),
                                "prompt_mode": prompt_mode,
                                "donor_slot": int(donor_key),
                                "steps_at_snap": int(steps),
                                "replan_idx_at_snap": int(replan_idx),
                                "sim_state": sim.get_state().flatten().copy(),
                                "gripper_current_action": np.asarray(env.robots[0].gripper.current_action, dtype=np.float64).copy(),
                                "history_rgb": np.stack(
                                    [
                                        np.stack([history[0]["agentview_image"], history[0]["robot0_eye_in_hand_image"]], axis=0),
                                        np.stack([history[1]["agentview_image"], history[1]["robot0_eye_in_hand_image"]], axis=0),
                                    ],
                                    axis=0,
                                ).astype(np.uint8),
                                "bowl_pos_at_snap": cur_pb.copy(),
                                "goal_pos_at_snap": p_goal_l[-1].copy(),
                            }

                step_seed = ((seed_base * 100_000) + (task_idx * 5_000) + (qi * 100) + replan_idx) & 0x7FFFFFFF
                chunk, _, max_w = query_diag_server(
                    sock, task_idx, donor_key, step_seed, -1, qi, replan_idx, history
                )
                max_w_list.append(max_w)
                replan_idx += 1

                for a in chunk:
                    obs, _, _, _ = env.step(a)
                    history = [history[1], obs]
                    steps += 1
                    _record_step(float(a[6]))
                    succ = bool(env.check_success())
                    if succ or steps >= max_steps:
                        break

                d_t = float(np.linalg.norm(sim.data.body_xpos[target_bid] - init_t_pos))
                d_o = float(np.linalg.norm(sim.data.body_xpos[other_bid] - init_o_pos))
                if d_t > max_t_disp:
                    max_t_disp = d_t
                if d_o > max_o_disp:
                    max_o_disp = d_o

            if succ:
                ftype = "success"
            elif max_o_disp > 0.05 and max_o_disp > max_t_disp * 1.25:
                ftype = "wrong_bowl_grasped"
            elif max_t_disp > 0.05:
                ftype = "grasped_wrong_place_or_drop"
            else:
                ftype = "never_grasped_approach_fail"

            phys = _classify_wp_physical(
                succ=succ,
                official_ftype=ftype,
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

            row = {
                "task_idx": int(task_idx),
                "task": task,
                "category": _categorize_combo_task(task),
                "is_bowl_in_bowl": ("akita_black_bowl" in goal_entity),
                "goal_entity": goal_entity,
                "layout": int(qi),
                "prompt_mode": prompt_mode,
                "donor_slot": int(donor_key),
                "demo_idx": int(donor_key + (COMBO_SHIFT_OFFSET if prompt_mode == "shifted" else 0)),
                "success": bool(succ),
                "steps": int(steps),
                "n_replans": int(replan_idx),
                "post_grasp_replan_idx": int(post_grasp_replan_idx),
                "target_bowl_disp": round(max_t_disp, 4),
                "other_bowl_disp": round(max_o_disp, 4),
                "mean_max_w": round(float(np.mean(max_w_list)) if max_w_list else 0.0, 4),
                "failure_type": ftype,
                "wall_sec": round(time.monotonic() - t0, 2),
                **phys,
            }
            rows.append(row)
            if post_grasp_snap is not None:
                post_grasp_snap["baseline_success"] = bool(succ)
                post_grasp_snap["baseline_failure_type"] = ftype
                post_grasp_snap["baseline_wp_subcat"] = phys["wp_subcat"]
                post_grasp_snap["baseline_min_d_goal_xy_m"] = phys["min_d_goal_xy_m"]
                snaps.append(post_grasp_snap)
    finally:
        sock.close()
        env.close()
    return rows, snaps


def _summarize_model_placement(model_key: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute conditional SR, distances, 6-way `wp` breakdown, and parity vs full-1000 CSV."""
    N = len(rows)
    fc = Counter(r["failure_type"] for r in rows)
    n_succ = fc["success"]
    n_wp = fc["grasped_wrong_place_or_drop"]
    n_wb = fc["wrong_bowl_grasped"]
    n_ng = fc["never_grasped_approach_fail"]

    # Conditional SR given official grasp (`succ + wp`) AND given clean physical lift (`ever_cleanly_grasped`)
    cond_sr_official = 100.0 * n_succ / max(n_succ + n_wp, 1)
    clean_rows = [r for r in rows if r["ever_cleanly_grasped"]]
    cond_sr_clean = 100.0 * sum(1 for r in clean_rows if r["success"]) / max(len(clean_rows), 1)

    wp_rows = [r for r in rows if r["failure_type"] == "grasped_wrong_place_or_drop"]
    subcats = [
        "wrong_target_approach",
        "drop_in_transit",
        "near_goal_offset",
        "release_or_collision_fail",
        "timeout_stall",
        "undetermined",
    ]
    wp_c = Counter(r["wp_subcat"] for r in wp_rows)
    wp_breakdown = {
        sc: {
            "count": int(wp_c[sc]),
            "pct_of_wp": round(100.0 * wp_c[sc] / max(len(wp_rows), 1), 2),
            "pct_of_all": round(100.0 * wp_c[sc] / max(N, 1), 2),
        }
        for sc in subcats
    }

    # Distance summaries (overall grasped, success, wp, and per wp subcat)
    def _dist_stats(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        mxy = np.array([r["min_d_goal_xy_m"] for r in sub], dtype=np.float64)
        m3d = np.array([r["min_d_goal_3d_m"] for r in sub], dtype=np.float64)
        rxy = np.array([r["d_goal_at_release_xy_m"] for r in sub], dtype=np.float64)
        r3d = np.array([r["d_goal_at_release_3d_m"] for r in sub], dtype=np.float64)
        return {
            "n": len(sub),
            "min_d_goal_xy_mean": round(float(mxy.mean()), 4),
            "min_d_goal_xy_med": round(float(np.median(mxy)), 4),
            "min_d_goal_3d_mean": round(float(m3d.mean()), 4),
            "d_goal_rel_xy_mean": round(float(rxy.mean()), 4),
            "d_goal_rel_xy_med": round(float(np.median(rxy)), 4),
            "d_goal_rel_3d_mean": round(float(r3d.mean()), 4),
        }

    # Compare against original full-1000 CSV on exact same (prompt_mode, task, layout)
    eval_dir = MODEL_REGISTRY[model_key]["eval_combo_dir"]
    orig_map: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    full_c = Counter()
    for proto in ("default", "shifted"):
        p_csv = eval_dir / proto / "rollout_results.csv"
        if p_csv.is_file():
            with open(p_csv) as f:
                for r in csv.DictReader(f):
                    full_c[r["failure_type"]] += 1
                    orig_map[(proto, r["task"], int(r["layout"]))] = r
    matched_succ = 0
    matched_total = 0
    orig_sub_succ = 0
    for r in rows:
        key = (r["prompt_mode"], r["task"], int(r["layout"]))
        if key in orig_map:
            matched_total += 1
            osucc = str(orig_map[key]["success"]).lower() == "true"
            orig_sub_succ += int(osucc)
            if osucc == bool(r["success"]):
                matched_succ += 1

    # Split bowl-in-bowl vs non-bowl-in-bowl wp breakdown
    split_bib = {}
    for label, flag in (("bowl_in_bowl", True), ("non_bowl_in_bowl", False)):
        sr_rows = [r for r in rows if bool(r["is_bowl_in_bowl"]) == flag]
        swp = [r for r in sr_rows if r["failure_type"] == "grasped_wrong_place_or_drop"]
        swc = Counter(r["wp_subcat"] for r in swp)
        ns = sum(1 for r in sr_rows if r["success"])
        split_bib[label] = {
            "n_total": len(sr_rows),
            "n_succ": ns,
            "sr_pct": round(100.0 * ns / max(len(sr_rows), 1), 2),
            "n_wp": len(swp),
            "cond_sr_pct": round(100.0 * ns / max(ns + len(swp), 1), 2),
            "wp_subcats": {sc: int(swc[sc]) for sc in subcats},
        }

    return {
        "model_key": model_key,
        "label": MODEL_REGISTRY[model_key]["label"],
        "n_episodes": N,
        "full_1000_counts": {
            "success": int(full_c["success"]),
            "wp": int(full_c["grasped_wrong_place_or_drop"]),
            "wb": int(full_c["wrong_bowl_grasped"]),
            "ng": int(full_c["never_grasped_approach_fail"]),
            "cond_sr_given_grasp_pct": round(
                100.0 * full_c["success"] / max(full_c["success"] + full_c["grasped_wrong_place_or_drop"], 1), 2
            ),
        },
        "subsample_counts": {
            "success": int(n_succ),
            "wp": int(n_wp),
            "wb": int(n_wb),
            "ng": int(n_ng),
            "sr_pct": round(100.0 * n_succ / max(N, 1), 2),
            "cond_sr_official_grasp_pct": round(cond_sr_official, 2),
            "n_cleanly_grasped": len(clean_rows),
            "cond_sr_clean_grasp_pct": round(cond_sr_clean, 2),
        },
        "parity_vs_original_eval": {
            "matched_total": matched_total,
            "exact_outcome_agreement_pct": round(100.0 * matched_succ / max(matched_total, 1), 2),
            "orig_subsample_sr_pct": round(100.0 * orig_sub_succ / max(matched_total, 1), 2),
            "rerun_subsample_sr_pct": round(100.0 * n_succ / max(N, 1), 2),
        },
        "wp_breakdown": wp_breakdown,
        "distances": {
            "all_grasped_succ_plus_wp": _dist_stats([r for r in rows if r["failure_type"] in ("success", "grasped_wrong_place_or_drop")]),
            "success": _dist_stats([r for r in rows if r["success"]]),
            "wp_all": _dist_stats(wp_rows),
            "by_wp_subcat": {sc: _dist_stats([r for r in wp_rows if r["wp_subcat"] == sc]) for sc in subcats},
        },
        "split_bowl_in_bowl": split_bib,
    }


def run_model_rollout(args: argparse.Namespace) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = D431_P0_PLACE_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "placement_summary.json"
    if summary_path.is_file() and not args.overwrite:
        print(f"[P0-Place] Skipping completed {args.model} -> {summary_path}", flush=True)
        return

    all_rows: List[Dict[str, Any]] = []
    tasks = get_combo_test_tasks()

    for proto, layouts in (
        ("default", list(STRATIFIED_DEFAULT_LAYOUTS)),
        ("shifted", list(STRATIFIED_SHIFTED_LAYOUTS)),
    ):
        t0 = time.monotonic()
        sock_path = Path(f"/tmp/d431_place_{args.model}_{proto}_{os.getpid()}.sock")
        if sock_path.exists():
            sock_path.unlink()
        attn_path = out_dir / f"reader_attn_{proto}.pkl"
        srv_log = out_dir / f"server_{proto}.log"
        srv_cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--role",
            "server",
            "--model",
            args.model,
            "--prompt-mode",
            proto,
            "--socket",
            str(sock_path),
            "--attn-out",
            str(attn_path),
            "--max-batch",
            str(args.max_batch),
        ]
        srv_env = os.environ.copy()
        srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
        with open(srv_log, "w") as flog:
            srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=flog, stderr=subprocess.STDOUT)

        try:
            ts = time.monotonic()
            while not sock_path.exists():
                if srv_proc.poll() is not None:
                    raise RuntimeError(f"Server exited early (code={srv_proc.returncode}); see {srv_log}")
                if time.monotonic() - ts > 300:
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

            part_rows_path = out_dir / f"episodes_{proto}.json"
            part_snaps_path = out_dir / f"post_grasp_snaps_{proto}.pkl"
            cli_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                str(Path(__file__).resolve()),
                "--role",
                "client",
                "--model",
                args.model,
                "--prompt-mode",
                proto,
                "--socket",
                str(sock_path),
                "--egl-id",
                str(args.egl_id),
                "--workers",
                str(args.workers),
                "--rows-out",
                str(part_rows_path),
                "--snaps-out",
                str(part_snaps_path),
                "--layouts",
                *[str(x) for x in layouts],
            ]
            if args.save_snaps:
                cli_cmd.append("--save-snaps")
            subprocess.run(cli_cmd, cwd=str(REPO_ROOT), env=cli_env, check=True)
            part_rows = json.loads(part_rows_path.read_text())
            all_rows.extend(part_rows)
            print(
                f"[P0-Place:{args.model}/{proto}] Finished {len(part_rows)} eps in {time.monotonic()-t0:.1f}s",
                flush=True,
            )
        finally:
            if srv_proc.poll() is None:
                srv_proc.send_signal(signal.SIGTERM)
                try:
                    srv_proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    srv_proc.kill()
            if sock_path.exists():
                try:
                    sock_path.unlink()
                except OSError:
                    pass

    _atomic_write_json(all_rows, out_dir / "episodes_all.json")
    summary = _summarize_model_placement(args.model, all_rows)
    _atomic_write_json(summary, summary_path)
    sc = summary["subsample_counts"]
    wb = summary["wp_breakdown"]
    print(
        f"[P0-Place:{args.model}] DONE N={summary['n_episodes']} SR={sc['sr_pct']}% condSR={sc['cond_sr_official_grasp_pct']}% "
        f"(parity={summary['parity_vs_original_eval']['exact_outcome_agreement_pct']}%) | "
        f"wp={sc['wp']}: wrong_tgt={wb['wrong_target_approach']['count']} drop={wb['drop_in_transit']['count']} "
        f"offset={wb['near_goal_offset']['count']} rel_col={wb['release_or_collision_fail']['count']} "
        f"to={wb['timeout_stall']['count']} undet={wb['undetermined']['count']}",
        flush=True,
    )


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.3.1 P0 Placement Attribution & Reader Capture")
    p.add_argument("--role", type=str, required=True, choices=("eval", "server", "client"))
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_REGISTRY.keys()))
    p.add_argument("--prompt-mode", type=str, default="default", choices=("default", "shifted"))
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--attn-out", type=Path, default=None)
    p.add_argument("--rows-out", type=Path, default=None)
    p.add_argument("--snaps-out", type=Path, default=None)
    p.add_argument("--layouts", type=int, nargs="+", default=list(STRATIFIED_DEFAULT_LAYOUTS))
    p.add_argument("--egl-id", type=int, default=3)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--max-batch", type=int, default=20)
    p.add_argument("--seed-base", type=int, default=2000)
    p.add_argument("--save-snaps", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--intervention-mode", type=str, default="none")
    p.add_argument("--boost-beta", type=float, default=0.0)
    p.add_argument("--demo-oracle", type=Path, default=None)
    args = p.parse_args()

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = DiagnosticPolicyEngine(
            model_key=args.model,
            prompt_mode=args.prompt_mode,
            device=dev,
            attn_out_path=args.attn_out,
            intervention_mode=args.intervention_mode,
            boost_beta=args.boost_beta,
            demo_oracle_path=args.demo_oracle,
        )
        server = DiagUnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)

        def _on_term(_signum, _frame):
            server._stop.set()

        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGINT, _on_term)
        try:
            server.serve_forever()
        finally:
            engine.save_attention_records()
    elif args.role == "client":
        tasks = get_combo_test_tasks()
        jobs = [
            (ti, task, list(args.layouts), args.prompt_mode, str(args.socket), MAX_STEPS, args.seed_base, args.egl_id, bool(args.save_snaps))
            for ti, task in enumerate(tasks)
        ]
        all_rows: List[Dict[str, Any]] = []
        all_snaps: List[Dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            for r_list, s_list in ex.map(_run_diag_shard, jobs):
                all_rows.extend(r_list)
                all_snaps.extend(s_list)
        all_rows.sort(key=lambda r: (r["task_idx"], r["layout"]))
        _atomic_write_json(all_rows, args.rows_out)
        if args.save_snaps and args.snaps_out is not None:
            args.snaps_out.parent.mkdir(parents=True, exist_ok=True)
            with open(args.snaps_out, "wb") as f:
                pickle.dump(all_snaps, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[Client:{args.model}/{args.prompt_mode}] Saved {len(all_snaps)} post-grasp snaps -> {args.snaps_out}", flush=True)
    else:
        run_model_rollout(args)


if __name__ == "__main__":
    main()
