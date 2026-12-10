#!/usr/bin/env python3
"""E44 Unlabeled Whole-Video Pretraining: Dynamic Boundary Gating & Ordered Operator Slots.

Base configuration: E42 WholeVid-RelReuse v3 (Rel-Reuse-v2 init, asymmetric one-way u_{i<-j}
weighting, W_max=6, H=5, 16K steps, seed=42). No L_prefix and no w_sym.

Two arms:
  - Arm A (`--arm bgate_frozen`): Cross-Demo Divergence Boundary Gate (`c_t`, FP32 log-cumulative
    anti-causal bias `B_{m, j}`, `stop_grad(exp(B_{m, m+k}))` k>=1 dynamics weighting, and
    self-supervised top-64 JSD * (u_{t,1} > 0) BCE gate target).
  - Arm B (`--arm bgate_ordered`): Arm A + Coarse-to-Fine Operator Slots (FSQ [8,5,5,5] on Slot 0,
    continuous Slots 1-3 with causal slot mask, Slot-0 donor retrieval, and nested tail dropout
    p_drop=0.3 on stitched forward dynamics for k >= 2).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.optimization import get_cosine_schedule_with_warmup

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9.stage1_local_model import LocalBehaviorEncoder
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e34 import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
    OP_DIM,
)
from e34.build_multidata_cache import RLBENCH_TRAIN1800_DIR
from e34.phase_c.calibrate_domain_mean import compute_per_domain_mean_centering_loss

from e42.pretrain_rel_reuse_v3 import compute_op_ctx_orth_loss, compute_vicreg_cov_loss, same_dataset_infonce
from e43.audit_leakage_e43 import compute_erank
from e44 import BASE_ENCODER_CKPTS, ensure_dirs
from e44.wholevid_encoder import BoundaryGatedTrajectoryEncoder


class PrecomputedWholeVidBank:
    """GPU-resident bank of train-only whole episodes pre-encoded into `(b_loc, v0, v_end)`."""

    def __init__(
        self,
        name: str,
        dataset_id: int,
        ep_id_offset: int,
        episodes_json: Path,
        ff_path: Path,
        fo_path: Path,
        el_path: Path,
        local_encoder: LocalBehaviorEncoder,
        device: torch.device,
        stride: int = BEHAVIOR_STRIDE,
        lookahead_window: int = 6,
        num_horizons: int = 5,
    ):
        t0 = time.monotonic()
        self.name = name
        self.dataset_id = int(dataset_id)
        self.ep_id_offset = int(ep_id_offset)
        self.device = device
        self.W = int(lookahead_window)
        self.H = min(int(num_horizons), self.W + 1)
        self.stride = int(stride)

        eps = json.loads(episodes_json.read_text())
        ff = np.load(ff_path, mmap_mode="r")
        fo = np.load(fo_path)
        el = np.load(el_path)

        train_eps = [i for i, e in enumerate(eps) if e.get("fold") == "train"]
        self.num_episodes = len(train_eps)

        anchor_ep: List[int] = []
        anchor_st: List[int] = []
        ep_offsets = np.zeros(self.num_episodes, dtype=np.int64)
        ep_lens = np.zeros(self.num_episodes, dtype=np.int32)
        cur = 0
        for local_i, eidx in enumerate(train_eps):
            T = int(el[eidx])
            sts = list(range(0, T, stride))
            ep_offsets[local_i] = cur
            ep_lens[local_i] = len(sts)
            anchor_ep.extend([eidx] * len(sts))
            anchor_st.extend(sts)
            cur += len(sts)

        self.ep_anchor_offsets = ep_offsets
        self.ep_anchor_lens = ep_lens
        N = cur

        b_loc_gpu = torch.empty((N, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float16, device=device)
        v0_gpu = torch.empty((N, 2, EMBED_DIM), dtype=torch.float16, device=device)
        vend_gpu = torch.empty((N, 2, EMBED_DIM), dtype=torch.float16, device=device)

        all_eps = np.asarray(anchor_ep, dtype=np.int64)
        all_sts = np.asarray(anchor_st, dtype=np.int64)
        clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
        bs = 1024
        local_encoder.eval()
        amp_ctx = (
            torch.autocast(device_type=device.type, dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with torch.no_grad():
            for s in range(0, N, bs):
                e = min(s + bs, N)
                b_ep = all_eps[s:e]
                b_st = all_sts[s:e]
                b_T = el[b_ep]
                b_fo = fo[b_ep]
                fr = b_st[:, None] + clip_offs[None, :]
                pad = fr >= b_T[:, None]
                fr_safe = np.minimum(fr, (b_T - 1)[:, None])
                flat_idx = (b_fo[:, None] + fr_safe).reshape(-1)
                clips_np = np.asarray(ff[flat_idx], dtype=np.float16).reshape(e - s, LOCAL_WINDOW_LEN, 2, EMBED_DIM)
                clips = torch.from_numpy(clips_np).to(device, non_blocking=True).float()
                pad_t = torch.from_numpy(pad).to(device, non_blocking=True)
                clips = clips.masked_fill(pad_t[:, :, None, None], 0.0)
                with amp_ctx:
                    b_out = local_encoder(clips, clip_pad_mask=pad_t)
                b_loc_gpu[s:e] = b_out.half()
                v0_gpu[s:e] = clips[:, 0].half()
                end_fr = np.minimum(b_st + LOCAL_WINDOW_LEN - 1, b_T - 1)
                vend_np = np.asarray(ff[b_fo + end_fr], dtype=np.float16)
                vend_gpu[s:e] = torch.from_numpy(vend_np).to(device, non_blocking=True)

        self.b_loc = b_loc_gpu
        self.v0 = v0_gpu
        self.v_end = vend_gpu
        print(
            f"[E44 Bank:{name}] {self.num_episodes} train eps ({N:,} anchors) in {time.monotonic()-t0:.1f}s "
            f"({(b_loc_gpu.nbytes+v0_gpu.nbytes+vend_gpu.nbytes)/1e9:.2f} GB VRAM)",
            flush=True,
        )

    def sample_whole_episodes(
        self, batch_eps: int, rng: np.random.Generator, segs_per_ep: int = 4
    ) -> Dict[str, torch.Tensor]:
        dev = self.device
        ep_sel = rng.integers(0, self.num_episodes, size=batch_eps)
        lens = self.ep_anchor_lens[ep_sel]
        offs = self.ep_anchor_offsets[ep_sel]
        M_max = int(lens.max())

        m_grid = np.arange(M_max, dtype=np.int64)[None, :]
        pad_np = m_grid >= lens[:, None]
        safe_m = np.minimum(m_grid, (lens - 1)[:, None])
        g_idx = torch.from_numpy(offs[:, None] + safe_m).to(dev)
        pad_t = torch.from_numpy(pad_np).to(dev)
        b_loc_ep = self.b_loc[g_idx].float().masked_fill(pad_t[:, :, None, None], 0.0)

        S = batch_eps * segs_per_ep
        b_idx = np.repeat(np.arange(batch_eps, dtype=np.int64), segs_per_ep)
        m_sel = np.empty(S, dtype=np.int64)
        for i in range(batch_eps):
            L = int(lens[i])
            m_sel[i * segs_per_ep : (i + 1) * segs_per_ep] = rng.integers(0, L, size=segs_per_ep)

        ep_L_s = lens[b_idx]
        ep_O_s = offs[b_idx]
        w_offs = np.arange(self.W + 1, dtype=np.int64)[None, :]
        m_win_np = np.minimum(m_sel[:, None] + w_offs, (ep_L_s - 1)[:, None])
        g_win = torch.from_numpy(ep_O_s[:, None] + m_win_np).to(dev)
        win_valid = torch.from_numpy((m_sel[:, None] + w_offs) < ep_L_s[:, None]).to(dev)

        m_next_np = np.minimum(m_sel + 1, ep_L_s - 1)
        has_next = torch.from_numpy((m_sel + 1) < ep_L_s).to(dev)

        b_loc_win = self.b_loc[g_win].float()
        v0_win = self.v0[g_win[:, : self.H]].float()
        vend_win = self.v_end[g_win[:, : self.H]].float()
        dv_win = vend_win - v0_win

        ep_ids = torch.from_numpy(ep_sel[b_idx] + self.ep_id_offset).to(dev, dtype=torch.long)
        ds_ids = torch.full((S,), self.dataset_id, dtype=torch.long, device=dev)
        return {
            "b_loc_ep": b_loc_ep,
            "pad_ep": pad_t,
            "seg_b": torch.from_numpy(b_idx).to(dev),
            "seg_m": torch.from_numpy(m_sel).to(dev),
            "seg_m_next": torch.from_numpy(m_next_np).to(dev),
            "has_next": has_next,
            "m_win": torch.from_numpy(m_win_np).to(dev),
            "b_loc_win": b_loc_win,
            "win_valid": win_valid,
            "v0_win": v0_win,
            "dv_win": dv_win,
            "ep_ids": ep_ids,
            "ds_ids": ds_ids,
        }


class E44PretrainHeads(nn.Module):
    """Multi-horizon forward dynamics + cross-episode routing + SimCLR projector."""

    def __init__(
        self,
        z_op_dim: int = 4 * OP_DIM,
        route_dim: int = 4 * OP_DIM,
        proj_dim: int = 256,
        num_horizons: int = 5,
    ):
        super().__init__()
        self.v0_enc = nn.Sequential(nn.LayerNorm(2 * EMBED_DIM), nn.Linear(2 * EMBED_DIM, 512), nn.GELU())
        self.z_enc = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU())
        self.horizon_emb = nn.Embedding(int(num_horizons), 512)
        self.fwd_mlp = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Linear(1024, 2 * EMBED_DIM),
        )
        self.q_proj = nn.Sequential(
            nn.LayerNorm(route_dim), nn.Linear(route_dim, 512), nn.GELU(), nn.Linear(512, proj_dim)
        )
        self.k_proj = nn.Sequential(
            nn.LayerNorm(route_dim), nn.Linear(route_dim, 512), nn.GELU(), nn.Linear(512, proj_dim)
        )
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(0.07))))
        self.g_op = nn.Sequential(
            nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU(), nn.Linear(512, proj_dim)
        )

    def predict_horizon_dv(self, v0_k: torch.Tensor, h_op: torch.Tensor, horizon_k: int) -> torch.Tensor:
        S = v0_k.shape[0]
        hv = self.v0_enc(v0_k.reshape(S, -1))
        hz = self.z_enc(h_op) + self.horizon_emb.weight[horizon_k].unsqueeze(0)
        return self.fwd_mlp(torch.cat([hv, hz], dim=-1)).reshape(S, 2, EMBED_DIM)


class E44SegmentQueue:
    """FIFO cross-episode segment queue storing `(k, h_op, z_op_win, win_valid, ep, ds)`."""

    def __init__(self, queue_size: int, proj_dim: int, z_op_dim: int, W: int, device: torch.device):
        self.Q = int(queue_size)
        self.k = torch.zeros((self.Q, proj_dim), dtype=torch.float32, device=device)
        self.h_op = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_op_win = torch.zeros((self.Q, W + 1, 4, OP_DIM), dtype=torch.float16, device=device)
        self.win_valid = torch.zeros((self.Q, W + 1), dtype=torch.bool, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ds_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(
        self,
        k: torch.Tensor,
        h_op: torch.Tensor,
        z_op_win: torch.Tensor,
        win_valid: torch.Tensor,
        ep_id: torch.Tensor,
        ds_id: torch.Tensor,
    ) -> None:
        n = k.shape[0]
        if n >= self.Q:
            self.k.copy_(k[-self.Q :].detach())
            self.h_op.copy_(h_op[-self.Q :].detach().half())
            self.z_op_win.copy_(z_op_win[-self.Q :].detach().half())
            self.win_valid.copy_(win_valid[-self.Q :].detach())
            self.ep_id.copy_(ep_id[-self.Q :].detach())
            self.ds_id.copy_(ds_id[-self.Q :].detach())
            self.ptr = 0
            self.filled = self.Q
            return
        end = self.ptr + n
        if end <= self.Q:
            self.k[self.ptr : end] = k.detach()
            self.h_op[self.ptr : end] = h_op.detach().half()
            self.z_op_win[self.ptr : end] = z_op_win.detach().half()
            self.win_valid[self.ptr : end] = win_valid.detach()
            self.ep_id[self.ptr : end] = ep_id.detach()
            self.ds_id[self.ptr : end] = ds_id.detach()
        else:
            p1 = self.Q - self.ptr
            self.k[self.ptr :] = k[:p1].detach()
            self.h_op[self.ptr :] = h_op[:p1].detach().half()
            self.z_op_win[self.ptr :] = z_op_win[:p1].detach().half()
            self.win_valid[self.ptr :] = win_valid[:p1].detach()
            self.ep_id[self.ptr :] = ep_id[:p1].detach()
            self.ds_id[self.ptr :] = ds_id[:p1].detach()
            p2 = n - p1
            self.k[:p2] = k[p1:].detach()
            self.h_op[:p2] = h_op[p1:].detach().half()
            self.z_op_win[:p2] = z_op_win[p1:].detach().half()
            self.win_valid[:p2] = win_valid[p1:].detach()
            self.ep_id[:p2] = ep_id[p1:].detach()
            self.ds_id[:p2] = ds_id[p1:].detach()
        self.ptr = end % self.Q
        self.filled = min(self.Q, self.filled + n)


def apply_nested_tail_dropout(h_op_4: torch.Tensor, p_drop: float = 0.3) -> torch.Tensor:
    """Zero out random suffix Slots `{k_keep..3}` (k_keep in {1,2,3}) with prob `p_drop` per sample."""
    S = h_op_4.shape[0]
    dev = h_op_4.device
    do_drop = torch.rand(S, device=dev) < float(p_drop)
    k_keep = torch.randint(1, 4, (S,), device=dev)  # always keeps Slot 0
    slot_idx = torch.arange(4, device=dev)[None, :]
    drop_mask = do_drop[:, None] & (slot_idx >= k_keep[:, None])
    return h_op_4.masked_fill(drop_mask[:, :, None], 0.0)


def compute_top64_jsd_norm(
    q_t: torch.Tensor,
    q_t1: torch.Tensor,
    k_all: torch.Tensor,
    valid_ep: torch.Tensor,
    tau_gate: float = 0.07,
    top_k: int = 64,
) -> torch.Tensor:
    """Normalized Jensen-Shannon divergence in `[0, 1]` between top-64 retrieval distributions `p_t` and `p_{t+1}`."""
    lt = (q_t.float() @ k_all.float().T) / float(tau_gate)
    lt1 = (q_t1.float() @ k_all.float().T) / float(tau_gate)
    lt = lt.masked_fill(~valid_ep, -1e9)
    lt1 = lt1.masked_fill(~valid_ep, -1e9)

    k_eff = min(int(top_k), int(valid_ep.sum(dim=-1).min().clamp_min(1).item()))
    top_t = torch.topk(lt, k=k_eff, dim=-1)
    top_t1 = torch.topk(lt1, k=k_eff, dim=-1)

    p_t = torch.zeros_like(lt)
    p_t1 = torch.zeros_like(lt1)
    p_t.scatter_(1, top_t.indices, torch.softmax(top_t.values, dim=-1))
    p_t1.scatter_(1, top_t1.indices, torch.softmax(top_t1.values, dim=-1))

    m_dist = 0.5 * (p_t + p_t1)
    kl_t = (p_t * (torch.log(p_t.clamp_min(1e-12)) - torch.log(m_dist.clamp_min(1e-12)))).sum(dim=-1)
    kl_t1 = (p_t1 * (torch.log(p_t1.clamp_min(1e-12)) - torch.log(m_dist.clamp_min(1e-12)))).sum(dim=-1)
    return (0.5 * (kl_t + kl_t1) / math.log(2.0)).clamp(0.0, 1.0)


def extract_local_peaks(scores: np.ndarray, threshold: Optional[float] = None, max_peaks: Optional[int] = None) -> List[int]:
    """Extract strict local maxima of 1D boundary score `scores[t]` (length M-1, transition t -> t+1)."""
    n = len(scores)
    if n == 0:
        return []
    thr = float(threshold) if threshold is not None else float(scores.mean() + 0.5 * scores.std())
    peaks: List[Tuple[float, int]] = []
    for i in range(n):
        left_ok = (i == 0) or (scores[i] >= scores[i - 1])
        right_ok = (i == n - 1) or (scores[i] > scores[i + 1])
        if left_ok and right_ok and scores[i] >= thr:
            peaks.append((float(scores[i]), i))
    if max_peaks is not None and len(peaks) > max_peaks:
        peaks.sort(key=lambda x: -x[0])
        peaks = peaks[:max_peaks]
    return sorted(idx for _, idx in peaks)


def match_boundaries_f1(
    pred_list: List[List[int]], gt_list: List[List[int]], tol: int = 1
) -> Dict[str, float]:
    """Greedy bipartite matching within `+-tol` segments -> micro precision, recall, F1."""
    tp = 0
    fp = 0
    fn = 0
    for preds, gts in zip(pred_list, gt_list):
        used_gt = set()
        for p in sorted(preds):
            best_g = None
            best_d = tol + 1
            for gi, g in enumerate(gts):
                if gi in used_gt:
                    continue
                d = abs(p - g)
                if d <= tol and d < best_d:
                    best_d = d
                    best_g = gi
            if best_g is not None:
                used_gt.add(best_g)
                tp += 1
            else:
                fp += 1
        fn += len(gts) - len(used_gt)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)
    return {
        "precision": round(100.0 * prec, 2),
        "recall": round(100.0 * rec, 2),
        "f1": round(100.0 * f1, 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


@torch.no_grad()
def eval_val_xray_gate_and_boundary(
    local_enc: LocalBehaviorEncoder,
    traj_enc: BoundaryGatedTrajectoryEncoder,
    device: torch.device,
) -> Dict[str, Any]:
    """Fast validation check on Combination unseen/val episodes: X-Ray, eRank, gate stats, boundary F1, FSQ usage."""
    local_enc.eval()
    traj_enc.eval()

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")
    a10 = np.load(E30_COMBO_CACHE_DIR / "actions_10d.npy", mmap_mode="r")

    test_idx = [i for i, e in enumerate(eps) if e["fold"] == "test"]
    val_idx = [i for i, e in enumerate(eps) if e["fold"] == "val"]

    def _encode_episode(eidx: int) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        T = int(el[eidx])
        off = int(fo[eidx])
        sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
        M = len(sts)
        offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
        fr = sts[:, None] + offs[None, :]
        pad = fr >= T
        safe = np.minimum(fr, T - 1)
        clips_np = np.asarray(ff[off + safe], dtype=np.float16)
        clips = torch.from_numpy(clips_np).to(device).float()
        pad_t = torch.from_numpy(pad).to(device)
        clips = clips.masked_fill(pad_t[:, :, None, None], 0.0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_loc = local_enc(clips, clip_pad_mask=pad_t)
            z_op_out, aux = traj_enc.forward_op_with_aux(b_loc[:, :, :OP_DIM].unsqueeze(0))
        z_op = z_op_out.squeeze(0).float()  # (M, 4, 384)
        c_probs = aux["c_probs"].squeeze(0).float().cpu().numpy()  # (M-1,)
        h_loc = b_loc[:, :, :OP_DIM].float().mean(dim=1)  # (M, 384)
        cos_dist = (1.0 - F.cosine_similarity(h_loc[:-1], h_loc[1:], dim=-1)).cpu().numpy() if M > 1 else np.zeros(0)
        codes = aux["fsq_code_idx"].squeeze(0).cpu().numpy() if "fsq_code_idx" in aux else None
        return z_op, c_probs, cos_dist, codes

    # 1. Exact E42/E43 cross-split X-Ray (`test` unseen-10 queries -> `val` seen gallery) + pooled eRank
    phases = [("pick", 0.20), ("trans", 0.52), ("place", 0.78)]

    def _parse_ab(t: str) -> Tuple[str, str]:
        a, b = t.split("_and_place_it_")
        return a.replace("pick_up_the_black_bowl_", ""), b

    vr = {pn: [] for pn, _ in phases}
    vz = {pn: [] for pn, _ in phases}
    va, vb = [], []
    all_c: List[np.ndarray] = []
    all_codes: List[np.ndarray] = []
    gt_bounds: List[List[int]] = []
    gate_scores: List[np.ndarray] = []
    dist_scores: List[np.ndarray] = []
    for eidx in val_idx:
        a_s, b_s = _parse_ab(eps[eidx]["task"])
        va.append(a_s)
        vb.append(b_s)
        z_op, c_probs, cos_dist, codes = _encode_episode(eidx)
        M = z_op.shape[0]
        zf = z_op.reshape(M, -1)
        zn = F.normalize(zf, dim=-1)
        for pn, frac in phases:
            m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
            vr[pn].append(zf[m_idx].cpu())
            vz[pn].append(zn[m_idx].cpu())
        if len(c_probs) > 0:
            all_c.append(c_probs)
            if codes is not None:
                all_codes.append(codes)
            T = int(el[eidx])
            off = int(fo[eidx])
            g = np.asarray(a10[off : off + T, -1], dtype=np.float32)
            flips = np.where((g[1:] > 0) != (g[:-1] > 0))[0]
            gt_segs = sorted(set(int(min(max(round(f / BEHAVIOR_STRIDE) - 1, 0), M - 2)) for f in flips))
            gt_bounds.append(gt_segs)
            gate_scores.append(1.0 - c_probs)
            dist_scores.append(cos_dist)

    tr = {pn: [] for pn, _ in phases}
    tz = {pn: [] for pn, _ in phases}
    ta, tb = [], []
    for eidx in test_idx:
        a_s, b_s = _parse_ab(eps[eidx]["task"])
        ta.append(a_s)
        tb.append(b_s)
        z_op, _, _, _ = _encode_episode(eidx)
        M = z_op.shape[0]
        zf = z_op.reshape(M, -1)
        zn = F.normalize(zf, dim=-1)
        for pn, frac in phases:
            m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
            tr[pn].append(zf[m_idx].cpu())
            tz[pn].append(zn[m_idx].cpu())

    for pn, _ in phases:
        vr[pn] = torch.stack(vr[pn], dim=0)
        vz[pn] = torch.stack(vz[pn], dim=0)
        tr[pn] = torch.stack(tr[pn], dim=0)
        tz[pn] = torch.stack(tz[pn], dim=0)

    xray_d: Dict[str, float] = {}
    for pn, _ in phases:
        sim = tz[pn] @ vz[pn].T
        top1 = sim.argmax(dim=-1).numpy()
        top5 = sim.topk(5, dim=-1).indices.numpy()
        if pn == "pick":
            xray_d["pick_a_at1"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100.0), 1)
            xray_d["pick_a_at5"] = round(float(np.mean([any(va[j] == ta[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 1)
        else:
            xray_d[f"{pn}_b_at1"] = round(float(np.mean([vb[j] == tb[i] for i, j in enumerate(top1)]) * 100.0), 1)
            xray_d[f"{pn}_b_at5"] = round(float(np.mean([any(vb[j] == tb[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 1)
            xray_d[f"{pn}_a_leak"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100.0), 1)

    pooled = torch.cat([vr[pn] for pn, _ in phases] + [tr[pn] for pn, _ in phases], dim=0).to(device)
    erank_pooled = round(compute_erank(pooled), 2)

    c_flat = np.concatenate(all_c) if all_c else np.zeros(1)
    g_thr = float(np.percentile(np.concatenate(gate_scores), 80.0))
    d_thr = float(np.percentile(np.concatenate(dist_scores), 80.0))
    gate_preds = [extract_local_peaks(sc, threshold=g_thr) for sc in gate_scores]
    dist_preds = [extract_local_peaks(sc, threshold=d_thr) for sc in dist_scores]
    gate_f1 = match_boundaries_f1(gate_preds, gt_bounds, tol=1)
    dist_f1 = match_boundaries_f1(dist_preds, gt_bounds, tol=1)

    out: Dict[str, Any] = {
        **xray_d,
        "erank_pooled": erank_pooled,
        "gate_val": {
            "c_mean": round(float(c_flat.mean()), 4),
            "c_std": round(float(c_flat.std()), 4),
            "c_p10": round(float(np.percentile(c_flat, 10)), 4),
            "c_p50": round(float(np.percentile(c_flat, 50)), 4),
            "c_p90": round(float(np.percentile(c_flat, 90)), 4),
        },
        "boundary_f1_gate": gate_f1,
        "boundary_f1_cosdist": dist_f1,
    }
    if all_codes:
        cf = np.concatenate(all_codes)
        uniq, cnts = np.unique(cf, return_counts=True)
        probs = cnts / cnts.sum()
        ent = -float(np.sum(probs * np.log(probs + 1e-12)))
        out["fsq_val"] = {
            "unique_codes": int(len(uniq)),
            "codebook_size": 1000,
            "perplexity": round(float(math.exp(ent)), 1),
        }
    return out


def run_e44_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E44 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    ordered_slots = args.arm == "bgate_ordered"
    init_ckpt = Path(args.init_ckpt)
    pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    local_enc = LocalBehaviorEncoder(
        embed_dim=EMBED_DIM, num_layers=6, num_heads=NUM_HEADS, ffn_dim=4 * EMBED_DIM,
        max_window_len=LOCAL_WINDOW_LEN, num_cameras=2, num_behavior_tokens=NUM_BEHAVIOR_TOKENS, dropout=0.1,
    ).to(device).eval()
    local_enc.load_state_dict(pl["local_encoder"], strict=True)
    for p in local_enc.parameters():
        p.requires_grad_(False)

    W = int(args.lookahead_window)
    H = min(int(args.num_horizons), W + 1)
    bank_chain = PrecomputedWholeVidBank(
        "chain", 0, 0, E5_CACHE_DIR / "episodes.json",
        E9_DENSE_CACHE_DIR / "frame_features.npy", E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        E9_DENSE_CACHE_DIR / "ep_lengths.npy", local_enc, device,
        lookahead_window=W, num_horizons=H,
    )
    bank_combo = PrecomputedWholeVidBank(
        "combination", 1, 100_000, E30_COMBO_CACHE_DIR / "episodes.json",
        E30_COMBO_CACHE_DIR / "frame_features.npy", E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        E30_COMBO_CACHE_DIR / "ep_lengths.npy", local_enc, device,
        lookahead_window=W, num_horizons=H,
    )
    bank_rlb = PrecomputedWholeVidBank(
        "rlbench", 2, 200_000, RLBENCH_TRAIN1800_DIR / "episodes.json",
        RLBENCH_TRAIN1800_DIR / "frame_features.npy", RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        RLBENCH_TRAIN1800_DIR / "ep_lengths.npy", local_enc, device,
        lookahead_window=W, num_horizons=H,
    )
    banks = [bank_chain, bank_combo, bank_rlb]

    traj_enc = BoundaryGatedTrajectoryEncoder(
        d_model=args.d_model,
        num_layers=args.num_layers,
        nhead=8,
        ffn_dim=args.d_model * 3,
        lookahead_window=W,
        dropout=0.1,
        gate_hidden_dim=384,
        gate_init_bias=args.gate_init_bias,
        ordered_slots=ordered_slots,
        d_slot=args.d_slot,
        slot_ffn_dim=args.d_slot * 3,
        fsq_levels=(8, 5, 5, 5),
        fsq_hidden_dim=128,
    ).to(device)

    z_op_dim = 4 * OP_DIM
    route_dim = OP_DIM if ordered_slots else z_op_dim
    heads = E44PretrainHeads(z_op_dim=z_op_dim, route_dim=route_dim, proj_dim=256, num_horizons=H).to(device)
    queue = E44SegmentQueue(args.queue_size, 256, z_op_dim, W, device)

    traj_params = list(traj_enc.parameters())
    head_params = list(heads.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": traj_params, "lr": args.lr}, {"params": head_params, "lr": args.lr * 2.0}],
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        traj_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e44_bgate_ordered",
        "arm": args.arm,
        "run_tag": args.run_tag,
        "init_ckpt": str(init_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "traj_encoder_config": traj_enc.config_dict(),
        "traj_encoder_params": sum(p.numel() for p in traj_params),
        "local_encoder_params": sum(p.numel() for p in local_enc.parameters()),
        "lookahead_window": W,
        "num_horizons": H,
        "lambda_gate": float(args.lambda_gate),
        "tau_gate": float(args.tau_gate),
        "tail_drop_prob": float(args.tail_drop_prob) if ordered_slots else 0.0,
        "eps_per_ds": int(args.eps_per_ds),
        "segs_per_ep": int(args.segs_per_ep),
        "queue_size": int(args.queue_size),
        "top_k_donors": int(args.top_k_donors),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "seed": int(args.seed),
    }
    atomic_write_json(config, run_dir / "config.json")

    diag0 = eval_val_xray_gate_and_boundary(local_enc, traj_enc, device)
    fsq_str = f" fsq={diag0['fsq_val']['unique_codes']}/1000" if "fsq_val" in diag0 else ""
    print(
        f"[E44:{args.run_tag} arm={args.arm} tau_gate={args.tau_gate}] Ready in {time.monotonic()-t0:.1f}s | "
        f"params={config['traj_encoder_params']:,} W={W} H={H} | INIT: "
        f"Pick={diag0['pick_a_at1']}% T->B={diag0['trans_b_at1']}%(@5={diag0['trans_b_at5']}%,Alk={diag0['trans_a_leak']}%) "
        f"P->B={diag0['place_b_at1']}% eRk={diag0['erank_pooled']} "
        f"c_mean={diag0['gate_val']['c_mean']:.3f} BF1={diag0['boundary_f1_gate']['f1']:.1f}%{fsq_str}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )
    h_weights = (0.32, 0.24, 0.18, 0.14, 0.12) if H == 5 else tuple(
        w / sum(0.75 ** k for k in range(H)) for w in [0.75 ** k for k in range(H)]
    )

    rngs = [np.random.default_rng(args.seed + 6400 + i) for i in range(3)]
    history: List[Dict[str, Any]] = [{"step": 0, "diag": diag0}]
    t_train = time.monotonic()
    wt0 = time.monotonic()
    acc_keys = ("fwd", "reu", "st_fwd", "st_nce", "rel_nce", "gate_bce", "anc", "u_pos", "y_mean", "c_mean", "jsd_mean", "tot")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0

    for step in range(1, total_steps + 1):
        traj_enc.train()
        heads.train()
        optimizer.zero_grad(set_to_none=True)

        parts = [b.sample_whole_episodes(args.eps_per_ds, r, segs_per_ep=args.segs_per_ep) for b, r in zip(banks, rngs)]

        h_seg_list, h_next_list, b_loc_seg_list = [], [], []
        c_logit_list, c_prob_list, exp_B_win_list = [], [], []
        for pt in parts:
            z_op_ep = pt["b_loc_ep"][:, :, :, :OP_DIM]
            z_ctx_ep = pt["b_loc_ep"][:, :, :, OP_DIM:]
            with amp_ctx:
                z_op_out, aux = traj_enc.forward_op_with_aux(z_op_ep, pad_mask=pt["pad_ep"])
            h_ep = torch.cat([z_op_out, z_ctx_ep], dim=-1)
            sb, sm, smn = pt["seg_b"], pt["seg_m"], pt["seg_m_next"]
            h_seg_list.append(h_ep[sb, sm])
            h_next_list.append(h_ep[sb, smn])
            b_loc_seg_list.append(pt["b_loc_ep"][sb, sm])

            # Extract transition continuation logit/prob at `t = sm` (clamped if M == 1)
            c_l = aux["c_logits"]  # (Be, M-1)
            c_p = aux["c_probs"]   # (Be, M-1)
            if c_l.shape[1] > 0:
                sm_c = sm.clamp(max=c_l.shape[1] - 1)
                c_logit_list.append(c_l[sb, sm_c])
                c_prob_list.append(c_p[sb, sm_c])
            else:
                c_logit_list.append(torch.zeros_like(sm, dtype=torch.float32))
                c_prob_list.append(torch.ones_like(sm, dtype=torch.float32))

            # Extract stop_grad(exp(B_{m, m+k})) for k = 0..H-1
            B_ep = aux["gate_bias_fp32"]  # (Be, M, M) FP32
            m_win_h = pt["m_win"][:, :H]  # (Se, H)
            B_sel = B_ep[sb[:, None], sm[:, None], m_win_h]  # (Se, H)
            exp_B_win_list.append(torch.exp(B_sel).detach().clamp(0.0, 1.0))

        h_seg = torch.cat(h_seg_list, dim=0)            # (S, 4, 768)
        h_next = torch.cat(h_next_list, dim=0)          # (S, 4, 768)
        b_loc_seg = torch.cat(b_loc_seg_list, dim=0)
        b_loc_win = torch.cat([p["b_loc_win"] for p in parts], dim=0)
        z_op_win = b_loc_win[:, :, :, :OP_DIM].contiguous()
        win_valid = torch.cat([p["win_valid"] for p in parts], dim=0)
        has_next = torch.cat([p["has_next"] for p in parts], dim=0)
        v0_win = torch.cat([p["v0_win"] for p in parts], dim=0)
        dv_win = torch.cat([p["dv_win"] for p in parts], dim=0)
        ep_ids = torch.cat([p["ep_ids"] for p in parts], dim=0)
        ds_ids = torch.cat([p["ds_ids"] for p in parts], dim=0)
        c_logit_sel = torch.cat(c_logit_list, dim=0)    # (S,) FP32
        c_prob_sel = torch.cat(c_prob_list, dim=0)      # (S,) FP32
        exp_B_win = torch.cat(exp_B_win_list, dim=0)    # (S, H) FP32 detached

        S = h_seg.shape[0]
        h_op = h_seg[:, :, :OP_DIM]                     # (S, 4, 384)
        h_ctx = h_seg[:, :, OP_DIM:]
        h_op_f = h_op.float().reshape(S, z_op_dim)
        h_next_op = h_next[:, :, :OP_DIM].float()       # (S, 4, 384)
        warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

        # 1. Intra-Demo Multi-Horizon Forward Dynamics (k >= 1 weighted by stop_grad(exp(B_{m, m+k})))
        l_fwd = h_seg.new_zeros(())
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                pred_k = heads.predict_horizon_dv(v0_win[:, k_h], h_op_f, k_h)
                mse_k = (pred_k.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                vm_k = win_valid[:, k_h].float() * (exp_B_win[:, k_h] if k_h >= 1 else 1.0)
                l_fwd = l_fwd + hw * ((mse_k * vm_k).sum() / vm_k.sum().clamp_min(1e-4))

        # Anchor preservation + anti-collapse geometry (identical to E42 v3)
        l_anc = F.mse_loss(h_op.float(), b_loc_seg[:, :, :OP_DIM].float())
        l_mean, _ = compute_per_domain_mean_centering_loss(h_op, ds_ids)
        l_cov = compute_vicreg_cov_loss(h_op)
        l_orth = compute_op_ctx_orth_loss(h_op, h_ctx)

        # 2. Cross-Episode Asymmetric Operator Routing (Arm A: full z_op; Arm B: Slot 0 z_core)
        route_t = h_op[:, 0].float() if ordered_slots else h_op_f
        route_t1 = h_next_op[:, 0] if ordered_slots else h_next_op.reshape(S, z_op_dim)

        q_vec = F.normalize(heads.q_proj(route_t), dim=-1, eps=1e-6)
        k_cur = F.normalize(heads.k_proj(route_t), dim=-1, eps=1e-6)
        temp = heads.log_temp.exp().clamp(0.05, 0.5)

        if queue.filled > 0:
            qf = queue.filled
            k_all = torch.cat([k_cur, queue.k[:qf]], dim=0)
            hop_all = torch.cat([h_op_f, queue.h_op[:qf].float()], dim=0)
            zwin_all = torch.cat([z_op_win, queue.z_op_win[:qf].float()], dim=0)
            wval_all = torch.cat([win_valid, queue.win_valid[:qf]], dim=0)
            ep_all = torch.cat([ep_ids, queue.ep_id[:qf]], dim=0)
        else:
            k_all, hop_all, zwin_all, wval_all, ep_all = k_cur, h_op_f, z_op_win, win_valid, ep_ids

        valid_ep = (ep_ids[:, None] != ep_all[None, :]) & (ep_all[None, :] >= 0)
        logits = ((q_vec @ k_all.T) / temp).masked_fill(~valid_ep, -1e4)
        k_eff = min(int(args.top_k_donors), int(valid_ep.sum(dim=-1).min().clamp_min(1).item()))
        top_v, top_i = torch.topk(logits, k=k_eff, dim=-1)
        w_k = torch.softmax(top_v, dim=-1)
        don_h = hop_all[top_i]  # (S, K, 1536)
        h_reuse = torch.einsum("sk,skd->sd", w_k, don_h)
        h_top1 = don_h[:, 0] + (h_reuse - h_reuse.detach())

        l_reu = h_seg.new_zeros(())
        mse_t1_i = torch.zeros(S, device=device)
        mse_null_i = torch.zeros(S, device=device)
        mn_k1 = torch.zeros(S, device=device)
        z_zero = torch.zeros_like(h_reuse)
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                p_soft = heads.predict_horizon_dv(v0_win[:, k_h], h_reuse, k_h)
                p_t1 = heads.predict_horizon_dv(v0_win[:, k_h], h_top1, k_h)
                p_null = heads.predict_horizon_dv(v0_win[:, k_h], z_zero, k_h)
                ms = (p_soft.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                mt = (p_t1.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                mn = (p_null.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                vm_k = win_valid[:, k_h].float() * (exp_B_win[:, k_h] if k_h >= 1 else 1.0)
                l_reu = l_reu + hw * (
                    (0.60 * ms + 0.40 * mt + 0.15 * mn) * vm_k
                ).sum() / vm_k.sum().clamp_min(1e-4)
                mse_t1_i = mse_t1_i + hw * mt.detach()
                mse_null_i = mse_null_i + hw * mn.detach()
                if k_h == 1:
                    mn_k1 = mn.detach()

        with torch.no_grad():
            u_top1 = torch.clamp((mse_null_i - mse_t1_i) / mse_null_i.clamp_min(1e-4), 0.0, 1.0)
            u_pos = float((u_top1 > 0.05).float().mean().item())

        # 3. Cross-Demo Suffix Stitching (with boundary gate bias inside `forward_op`!)
        top1_idx = top_i[:, 0]
        don_zwin = zwin_all[top1_idx].detach()
        don_wval = wval_all[top1_idx].detach()
        seq_spliced = torch.cat([z_op_win[:, :1], don_zwin[:, 1:]], dim=1)
        pad_spliced = ~torch.cat([win_valid[:, :1], don_wval[:, 1:]], dim=1)
        with amp_ctx:
            h_sp_4 = traj_enc.forward_op(seq_spliced, pad_mask=pad_spliced)[:, 0].float()  # (S, 4, 384)
        h_sp_op = h_sp_4.reshape(S, z_op_dim)

        l_st_fwd = h_seg.new_zeros(())
        ms_sp_k1 = torch.zeros(S, device=device)
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                if ordered_slots and k_h >= 2:
                    # Arm B Nested Tail Dropout: drop suffix Slots {k_keep..3} with p_drop=0.3
                    h_sp_in = apply_nested_tail_dropout(h_sp_4, p_drop=args.tail_drop_prob).reshape(S, z_op_dim)
                else:
                    h_sp_in = h_sp_op
                p_sp = heads.predict_horizon_dv(v0_win[:, k_h], h_sp_in, k_h)
                ms_sp = (p_sp.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                if k_h == 1:
                    ms_sp_k1 = ms_sp.detach()
                gw = u_top1 * win_valid[:, k_h].float() * (exp_B_win[:, k_h] if k_h >= 1 else 1.0)
                l_st_fwd = l_st_fwd + hw * ((ms_sp * gw).sum() / gw.sum().clamp_min(1e-4))

        # Asymmetric One-Way Cross-Demo InfoNCE (exact E42 v3 formulation)
        l_st_nce = same_dataset_infonce(
            heads.g_op(h_sp_op), heads.g_op(h_op_f.detach()), ds_ids, u_top1, temp=0.10
        )
        l_rel_nce = (
            same_dataset_infonce(heads.g_op(h_op_f), heads.g_op(don_h[:, 0].detach()), ds_ids, u_top1, temp=0.10)
            + 0.35 * same_dataset_infonce(h_op_f, don_h[:, 0].detach(), ds_ids, u_top1, temp=0.12)
        )

        # 4. Self-Supervised Boundary Gate Target: y_t = stop_grad((1 - JSD(p_t || p_{t+1})) * (u_{t,1} > 0))
        l_gate = h_seg.new_zeros(())
        y_mean_val = 0.0
        jsd_mean_val = 0.0
        c_mean_val = float(c_prob_sel.detach().mean().item())
        if queue.filled >= 64:
            with torch.no_grad():
                q_t1_vec = F.normalize(heads.q_proj(route_t1.detach()), dim=-1, eps=1e-6)
                jsd_norm = compute_top64_jsd_norm(
                    q_vec.detach(), q_t1_vec, k_all.detach(), valid_ep, tau_gate=args.tau_gate, top_k=64
                )
                u_t1_pos = ((mn_k1 - ms_sp_k1) > 0.0).float()
                y_t = ((1.0 - jsd_norm) * u_t1_pos).clamp(0.0, 1.0)
                hn_f = has_next.float()
                y_mean_val = float(((y_t * hn_f).sum() / hn_f.sum().clamp_min(1.0)).item())
                jsd_mean_val = float(((jsd_norm * hn_f).sum() / hn_f.sum().clamp_min(1.0)).item())
            bce_per = F.binary_cross_entropy_with_logits(c_logit_sel.float(), y_t, reduction="none")
            hn_f = has_next.float()
            l_gate = (bce_per * hn_f).sum() / hn_f.sum().clamp_min(1.0)

        total_loss = (
            l_fwd
            + args.lambda_anchor * l_anc
            + args.lambda_mean * l_mean
            + args.lambda_cov * l_cov
            + args.lambda_orth * l_orth
            + warm * (
                args.lambda_reuse * l_reu
                + args.lambda_stitch_fwd * l_st_fwd
                + args.lambda_stitch_nce * l_st_nce
                + args.lambda_rel_nce * l_rel_nce
                + args.lambda_gate * l_gate
            )
        )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(traj_params + head_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(traj_params)

        queue.enqueue(k_cur, h_op_f, z_op_win, win_valid, ep_ids, ds_ids)

        acc["fwd"] += float(l_fwd.item())
        acc["reu"] += float(l_reu.item())
        acc["st_fwd"] += float(l_st_fwd.item())
        acc["st_nce"] += float(l_st_nce.item())
        acc["rel_nce"] += float(l_rel_nce.item())
        acc["gate_bce"] += float(l_gate.item())
        acc["anc"] += float(l_anc.item())
        acc["u_pos"] += u_pos
        acc["y_mean"] += y_mean_val
        acc["c_mean"] += c_mean_val
        acc["jsd_mean"] += jsd_mean_val
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(traj_params)
            ema.copy_to(traj_params)
            diag = eval_val_xray_gate_and_boundary(local_enc, traj_enc, device)
            if step == total_steps:
                payload: Dict[str, Any] = {
                    "stage": f"e44_{args.run_tag}_s{args.seed}",
                    "step": step,
                    "local_encoder": {k: v.detach().cpu() for k, v in local_enc.state_dict().items()},
                    "traj_encoder": {k: v.detach().cpu() for k, v in traj_enc.state_dict().items()},
                    "traj_encoder_config": traj_enc.config_dict(),
                    "config": config,
                    "val_diag": diag,
                }
                atomic_torch_save(payload, run_dir / "last_ema.pt")
            ema.restore(traj_params)

            d = max(acc_n, 1)
            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train, 1),
                "train": {k: round(v / d, 5) for k, v in acc.items()},
                "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                "diag": diag,
            }
            history.append(rec)
            atomic_write_json({"config": config, "history": history}, run_dir / "metrics.json")
            fsq_s = f" fsq={diag['fsq_val']['unique_codes']}/1000(ppl={diag['fsq_val']['perplexity']})" if "fsq_val" in diag else ""
            gv = diag["gate_val"]
            print(
                f"[E44:{args.run_tag} {step:5d}/{total_steps}] "
                f"fwd={rec['train']['fwd']:.4f} stf={rec['train']['st_fwd']:.4f} anc={rec['train']['anc']:.4f} "
                f"bce={rec['train']['gate_bce']:.3f} y={rec['train']['y_mean']:.3f} jsd={rec['train']['jsd_mean']:.3f} | "
                f"X-ray: Pick={diag['pick_a_at1']}% T->B={diag['trans_b_at1']}%(@5={diag['trans_b_at5']}%,Alk={diag['trans_a_leak']}%) "
                f"P->B={diag['place_b_at1']}% eRk={diag['erank_pooled']} | "
                f"Gate: c={gv['c_mean']:.3f}+/-{gv['c_std']:.3f}[p10={gv['c_p10']:.2f},p90={gv['c_p90']:.2f}] "
                f"BF1={diag['boundary_f1_gate']['f1']:.1f}%(cos={diag['boundary_f1_cosdist']['f1']:.1f}%){fsq_s} | "
                f"{rec['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(f"[E44 Pretrain DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train:.1f}s", flush=True)
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=str, required=True, choices=("bgate_frozen", "bgate_ordered"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=BASE_ENCODER_CKPTS["rel_reuse_v2"])
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--d-slot", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--lookahead-window", type=int, default=6)
    p.add_argument("--num-horizons", type=int, default=5)
    p.add_argument("--gate-init-bias", type=float, default=2.0)
    p.add_argument("--lambda-gate", type=float, default=0.20)
    p.add_argument("--tau-gate", type=float, default=0.07)
    p.add_argument("--tail-drop-prob", type=float, default=0.30)
    p.add_argument("--eps-per-ds", type=int, default=24)
    p.add_argument("--segs-per-ep", type=int, default=4)
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--lambda-anchor", type=float, default=0.05)
    p.add_argument("--lambda-reuse", type=float, default=0.35)
    p.add_argument("--lambda-stitch-fwd", type=float, default=0.30)
    p.add_argument("--lambda-stitch-nce", type=float, default=0.030)
    p.add_argument("--lambda-rel-nce", type=float, default=0.025)
    p.add_argument("--lambda-orth", type=float, default=0.04)
    p.add_argument("--lambda-mean", type=float, default=0.10)
    p.add_argument("--lambda-cov", type=float, default=0.02)
    p.add_argument("--rel-warmup-steps", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=16000)
    p.add_argument("--eval-every", type=int, default=4000)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--clip-grad-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e44_pretraining(parse_args())
