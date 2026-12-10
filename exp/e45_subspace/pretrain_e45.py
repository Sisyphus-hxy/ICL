#!/usr/bin/env python3
"""E45 Unlabeled Whole-Video Pretraining: DirectCLR Subspace Decoupling on Residual WholeVid.

Three controlled 16K-step (`seed=42`, BF16 forward + FP32 loss) pretraining arms over the
21,885-episode 3-dataset unlabeled video corpus (Goal Chain + Combination + RLBench;
zero actions, zero task/layout labels):

  1. `--arm ctrl_e34d_singlevid` (`W=6, H=5`):
       Frozen `E34-D` local base + `T_traj (W=6, H=5)` trained with clean single-video `L_fwd`
       + unconditional full-`z_op` `L_prefix` (`lp=0.25`, matching `E43-Ctrl-SingleVidCI`),
       zero cross-demo bank. Isolates how much of `E43-Ctrl-SingleVidCI` depends on
       `Rel-Reuse-v2`'s 16-frame cross-demo pretraining.
  2. `--arm subspace_w4` (`W=4, H=3`):
       Frozen `Rel-Reuse-v2` local base + `T_traj (W=4, H=3)` + asymmetric one-way donor
       utility `u_{i<-j}` over horizons `k >= 1` + Slot-0 (`384-D`) retrieval & Same-Dataset
       InfoNCE (`L_rel_nce`, `L_st_nce`) + Slots 1-3 (`1152-D`) unconditional parameter-free
       within-video prefix orthogonality `L_prefix_detail` (`lp=0.25`, `m >= 2`).
  3. `--arm subspace_bgate_w6` (`W_max=6, H=5`):
       Same as `subspace_w4` with `W_max=6, H=5` and a 2-layer continuation gate
       `c_t = sigmoid(MLP([h_t, h_{t+1}, h_{t+1} - h_t]))` on Slot-0 local features
       (`bias=+2.0`), FP32 cumulative log-continuation `B_{m, j}` injected into `T_traj`
       anti-causal attention logits, `stop_grad(exp(B_{m, m+k}))` multiplying `k`-step
       dynamics weights, and `0.2 * BCE(c_t, y_t)` supervision with
       `y_t = stop_grad((1 - JSD_base2(p_t || p_{t+1})) * (u_{t,1} > 0))` over top-64
       Slot-0 donor distributions. Checks validation `mean(c_t) in [0.25, 0.90]` at step
       4,000; if outside, adjusts `tau_gate` once (`0.15` if `< 0.25`, `0.05` if `> 0.90`)
       and restarts cleanly from step 0.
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

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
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

from e42.pretrain_rel_reuse_v3 import (
    compute_op_ctx_orth_loss,
    compute_vicreg_cov_loss,
    same_dataset_infonce,
)
from e43.audit_leakage_e43 import compute_erank
from e45_subspace import ensure_dirs, resolve_local_base_ckpt
from e45_subspace.wholevid_encoder import E45TrajectoryEncoder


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
            f"[E45 Bank:{name}] {self.num_episodes} train eps ({N:,} anchors) in {time.monotonic()-t0:.1f}s "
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


class E45SegmentQueue:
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


def compute_top64_jsd_norm(
    q_t: torch.Tensor,
    q_t1: torch.Tensor,
    k_all: torch.Tensor,
    valid_ep: torch.Tensor,
    tau_gate: float = 0.07,
    top_k: int = 64,
) -> torch.Tensor:
    """Base-2 Jensen-Shannon divergence in `[0, 1]` between top-64 softmax donor distributions `p_t` and `p_{t+1}`."""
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


def extract_local_peaks(
    scores: np.ndarray, threshold: Optional[float] = None, max_peaks: Optional[int] = None
) -> List[int]:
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


class E45PretrainHeads(nn.Module):
    """Pretraining-only multi-horizon forward dynamics, Slot-0 routing/InfoNCE, and optional ctrl probe."""

    def __init__(
        self,
        z_op_dim: int = 4 * OP_DIM,
        route_dim: int = OP_DIM,
        proj_dim: int = 256,
        num_horizons: int = 3,
        use_ctrl_probe: bool = False,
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
        # Slot-0 cross-episode routing & contrastive projector (384-D -> 256-D)
        self.q_proj = nn.Sequential(
            nn.LayerNorm(route_dim), nn.Linear(route_dim, 512), nn.GELU(), nn.Linear(512, proj_dim)
        )
        self.k_proj = nn.Sequential(
            nn.LayerNorm(route_dim), nn.Linear(route_dim, 512), nn.GELU(), nn.Linear(512, proj_dim)
        )
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(0.07))))
        self.g_core = nn.Sequential(
            nn.LayerNorm(route_dim), nn.Linear(route_dim, 512), nn.GELU(), nn.Linear(512, proj_dim)
        )

        # Used ONLY in `ctrl_e34d_singlevid` to match `E43-Ctrl-SingleVidCI` bit-for-bit
        self.use_ctrl_probe = bool(use_ctrl_probe)
        if self.use_ctrl_probe:
            self.prefix_probe_u = nn.Linear(z_op_dim, 256, bias=False)
            self.prefix_probe_v = nn.Linear(256, z_op_dim, bias=False)

    def predict_horizon_dv(self, v0_k: torch.Tensor, h_op: torch.Tensor, horizon_k: int) -> torch.Tensor:
        """v0_k: (S, 2, 768), h_op: (S, 1536) -> pred_dv: (S, 2, 768)."""
        S = v0_k.shape[0]
        hv = self.v0_enc(v0_k.reshape(S, -1))
        hz = self.z_enc(h_op) + self.horizon_emb.weight[horizon_k].unsqueeze(0)
        return self.fwd_mlp(torch.cat([hv, hz], dim=-1)).reshape(S, 2, EMBED_DIM)

    def apply_prefix_probe_trainable(self, z_op_detached: torch.Tensor) -> torch.Tensor:
        return self.prefix_probe_v(self.prefix_probe_u(z_op_detached))

    def apply_prefix_probe_frozen(self, z_op: torch.Tensor) -> torch.Tensor:
        h = F.linear(z_op, self.prefix_probe_u.weight.detach())
        return F.linear(h, self.prefix_probe_v.weight.detach())


def compute_causal_prefix_summary(
    z_op_loc_slice: torch.Tensor, seg_b: torch.Tensor, seg_m: torch.Tensor, gap: int = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `stop_grad(mean_{t <= m - gap} z_op_loc_slice(i, t))` flattened over trailing dims."""
    with torch.no_grad():
        B, M = z_op_loc_slice.shape[:2]
        flat = z_op_loc_slice.detach().float().reshape(B, M, -1)
        csum = torch.cumsum(flat, dim=1)
        g = int(gap)
        has_past = (seg_m >= g).float()
        idx_end = (seg_m - g).clamp_min(0)
        denom = (seg_m - g + 1).clamp_min(1).float().unsqueeze(-1)
        z_past = (csum[seg_b, idx_end] / denom) * has_past.unsqueeze(-1)
    return z_past, has_past


@torch.no_grad()
def eval_val_diagnostics(
    local_enc: LocalBehaviorEncoder,
    traj_enc: E45TrajectoryEncoder,
    device: torch.device,
) -> Dict[str, Any]:
    """Validation X-Ray, full/Slot-0/Slots-1..3 eRank, and (when gated) c_t stats + Boundary F1."""
    local_enc.eval()
    traj_enc.eval()

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")
    a10 = np.load(E30_COMBO_CACHE_DIR / "actions_10d.npy", mmap_mode="r")

    val_idx = [i for i, e in enumerate(eps) if e["fold"] == "val"]
    test_idx = [i for i, e in enumerate(eps) if e["fold"] == "test"]
    phases = (("pick", 0.20), ("trans", 0.52), ("place", 0.78))

    def _parse_ab(t: str) -> Tuple[str, str]:
        a, b = t.split("_and_place_it_")
        return a.replace("pick_up_the_black_bowl_", ""), b

    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)

    def _encode_episode(eidx: int) -> Tuple[torch.Tensor, Optional[np.ndarray], np.ndarray]:
        T = int(el[eidx])
        off = int(fo[eidx])
        sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
        M = len(sts)
        fr = sts[:, None] + clip_offs[None, :]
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
        c_probs = aux["c_probs"].squeeze(0).float().cpu().numpy() if "c_probs" in aux else None
        h_s0 = b_loc[:, 0, :OP_DIM].float()
        cos_dist = (
            (1.0 - F.cosine_similarity(h_s0[:-1], h_s0[1:], dim=-1)).cpu().numpy()
            if M > 1
            else np.zeros(0, dtype=np.float32)
        )
        return z_op, c_probs, cos_dist

    v_ph = {pn: [] for pn, _ in phases}
    va, vb = [], []
    all_c: List[np.ndarray] = []
    gt_bounds: List[List[int]] = []
    gate_scores: List[np.ndarray] = []
    dist_scores: List[np.ndarray] = []

    for eidx in val_idx:
        a_s, b_s = _parse_ab(eps[eidx]["task"])
        va.append(a_s)
        vb.append(b_s)
        z_op, c_probs, cos_dist = _encode_episode(eidx)
        M = z_op.shape[0]
        for pn, frac in phases:
            m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
            v_ph[pn].append(z_op[m_idx].cpu())
        if c_probs is not None and len(c_probs) > 0:
            all_c.append(c_probs)
            T = int(el[eidx])
            off = int(fo[eidx])
            g = np.asarray(a10[off : off + T, -1], dtype=np.float32)
            flips = np.where((g[1:] > 0) != (g[:-1] > 0))[0]
            gt_segs = sorted(set(int(min(max(round(f / BEHAVIOR_STRIDE) - 1, 0), M - 2)) for f in flips))
            gt_bounds.append(gt_segs)
            gate_scores.append(1.0 - c_probs)
            dist_scores.append(cos_dist)

    t_ph = {pn: [] for pn, _ in phases}
    ta, tb = [], []
    for eidx in test_idx:
        a_s, b_s = _parse_ab(eps[eidx]["task"])
        ta.append(a_s)
        tb.append(b_s)
        z_op, _, _ = _encode_episode(eidx)
        M = z_op.shape[0]
        for pn, frac in phases:
            m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
            t_ph[pn].append(z_op[m_idx].cpu())

    for pn, _ in phases:
        v_ph[pn] = torch.stack(v_ph[pn], dim=0)  # (Nv, 4, 384)
        t_ph[pn] = torch.stack(t_ph[pn], dim=0)  # (Nt, 4, 384)

    def _xray_for(V_dict: Dict[str, torch.Tensor], T_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
        out_x: Dict[str, float] = {}
        for pn, _ in phases:
            vz = F.normalize(V_dict[pn].to(device), dim=-1)
            tz = F.normalize(T_dict[pn].to(device), dim=-1)
            sim = tz @ vz.T
            top1 = sim.argmax(dim=-1).cpu().numpy()
            top5 = sim.topk(5, dim=-1).indices.cpu().numpy()
            if pn == "pick":
                out_x["pick_a_at1"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100.0), 2)
                out_x["pick_a_at5"] = round(
                    float(np.mean([any(va[j] == ta[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 2
                )
            else:
                out_x[f"{pn}_b_at1"] = round(float(np.mean([vb[j] == tb[i] for i, j in enumerate(top1)]) * 100.0), 2)
                out_x[f"{pn}_b_at5"] = round(
                    float(np.mean([any(vb[j] == tb[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 2
                )
                out_x[f"{pn}_a_leak"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100.0), 2)
        pooled = torch.cat([V_dict[pn] for pn, _ in phases] + [T_dict[pn] for pn, _ in phases], dim=0).to(device)
        out_x["erank_pooled"] = round(compute_erank(pooled, device=device), 2)
        out_x["erank_trans"] = round(
            compute_erank(torch.cat([V_dict["trans"], T_dict["trans"]], dim=0).to(device), device=device), 2
        )
        return out_x

    v_full = {pn: v_ph[pn].reshape(len(val_idx), -1) for pn, _ in phases}
    t_full = {pn: t_ph[pn].reshape(len(test_idx), -1) for pn, _ in phases}
    v_s0 = {pn: v_ph[pn][:, 0, :] for pn, _ in phases}
    t_s0 = {pn: t_ph[pn][:, 0, :] for pn, _ in phases}
    v_det = {pn: v_ph[pn][:, 1:, :].reshape(len(val_idx), -1) for pn, _ in phases}
    t_det = {pn: t_ph[pn][:, 1:, :].reshape(len(test_idx), -1) for pn, _ in phases}

    xr_full = _xray_for(v_full, t_full)
    xr_s0 = _xray_for(v_s0, t_s0)
    xr_det = _xray_for(v_det, t_det)

    out: Dict[str, Any] = {
        **xr_full,
        "erank_slot0": xr_s0["erank_pooled"],
        "erank_slots123": xr_det["erank_pooled"],
        "slot0_trans_b_at1": xr_s0["trans_b_at1"],
        "slot0_trans_b_at5": xr_s0["trans_b_at5"],
        "slot0_trans_a_leak": xr_s0["trans_a_leak"],
        "slots123_trans_b_at1": xr_det["trans_b_at1"],
        "slots123_trans_a_leak": xr_det["trans_a_leak"],
    }
    if all_c:
        c_flat = np.concatenate(all_c)
        g_thr = float(np.percentile(np.concatenate(gate_scores), 80.0))
        d_thr = float(np.percentile(np.concatenate(dist_scores), 80.0))
        gate_f1 = match_boundaries_f1([extract_local_peaks(sc, threshold=g_thr) for sc in gate_scores], gt_bounds, tol=1)
        dist_f1 = match_boundaries_f1([extract_local_peaks(sc, threshold=d_thr) for sc in dist_scores], gt_bounds, tol=1)
        out["gate_val"] = {
            "c_mean": round(float(c_flat.mean()), 4),
            "c_std": round(float(c_flat.std()), 4),
            "c_p10": round(float(np.percentile(c_flat, 10)), 4),
            "c_p50": round(float(np.percentile(c_flat, 50)), 4),
            "c_p90": round(float(np.percentile(c_flat, 90)), 4),
        }
        out["boundary_f1_gate_p80"] = gate_f1
        out["boundary_f1_cosdist_s0_p80"] = dist_f1
    return out


def _build_local_encoder(init_ckpt: Path, expected_base: str, device: torch.device) -> Tuple[LocalBehaviorEncoder, Dict[str, Any]]:
    pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    meta: Dict[str, Any] = {"resolved_path": str(init_ckpt.resolve()), "expected_base": expected_base}
    if expected_base == "rel_reuse_v2" and "ctrl_singlevid_ci" in str(init_ckpt):
        cfg = pl.get("config", {})
        orig_init = str(cfg.get("init_ckpt", ""))
        assert orig_init.endswith("rel_reuse_v2/seed_42/last_ema.pt"), (
            f"Unexpected init_ckpt inside fallback checkpoint: {orig_init}"
        )
        assert not bool(cfg.get("enable_top_lora", False)), "Fallback checkpoint must have frozen local_encoder (no LoRA)"
        meta["provenance"] = f"frozen local_encoder extracted from {init_ckpt.name} (init_ckpt={orig_init})"
    local_enc = LocalBehaviorEncoder(
        embed_dim=EMBED_DIM,
        num_layers=6,
        num_heads=NUM_HEADS,
        ffn_dim=4 * EMBED_DIM,
        max_window_len=LOCAL_WINDOW_LEN,
        num_cameras=2,
        num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
        dropout=0.1,
    ).to(device).eval()
    local_enc.load_state_dict(pl["local_encoder"], strict=True)
    for p in local_enc.parameters():
        p.requires_grad_(False)
    return local_enc, meta


def _train_single_attempt(
    args: argparse.Namespace,
    *,
    local_enc: LocalBehaviorEncoder,
    local_meta: Dict[str, Any],
    banks: List[PrecomputedWholeVidBank],
    W: int,
    H: int,
    tau_gate: float,
    attempt_idx: int,
    allow_4k_restart: bool,
    restart_info: Optional[Dict[str, Any]],
    device: torch.device,
) -> Tuple[Optional[Path], Optional[float], Dict[str, Any]]:
    """Run one pretraining attempt. Returns `(ckpt_path, new_tau_if_restart, attempt_summary)`."""
    seed_everything(args.seed)
    run_dir = Path(args.output_dir)

    is_ctrl = args.arm == "ctrl_e34d_singlevid"
    use_reuse = not is_ctrl
    use_bgate = args.arm == "subspace_bgate_w6"

    traj_enc = E45TrajectoryEncoder(
        d_model=args.d_model,
        num_layers=args.num_layers,
        nhead=8,
        ffn_dim=args.d_model * 3,
        lookahead_window=W,
        dropout=0.1,
        use_bgate=use_bgate,
        gate_hidden_dim=384,
        gate_init_bias=args.gate_init_bias,
    ).to(device)

    z_op_dim = 4 * OP_DIM
    heads = E45PretrainHeads(
        z_op_dim=z_op_dim,
        route_dim=OP_DIM,
        proj_dim=256,
        num_horizons=H,
        use_ctrl_probe=is_ctrl,
    ).to(device)
    queue = E45SegmentQueue(args.queue_size, 256, z_op_dim, W, device) if use_reuse else None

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
        traj_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e45_subspace",
        "arm": args.arm,
        "run_tag": args.run_tag,
        "local_base": local_meta,
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "traj_encoder_config": traj_enc.config_dict(),
        "traj_encoder_params": sum(p.numel() for p in traj_params),
        "local_encoder_params": sum(p.numel() for p in local_enc.parameters()),
        "lookahead_window": W,
        "num_horizons": H,
        "use_reuse": use_reuse,
        "use_bgate": use_bgate,
        "lambda_prefix": float(args.lambda_prefix),
        "lambda_anchor": float(args.lambda_anchor),
        "lambda_reuse": float(args.lambda_reuse) if use_reuse else 0.0,
        "lambda_stitch_fwd": float(args.lambda_stitch_fwd) if use_reuse else 0.0,
        "lambda_stitch_nce": float(args.lambda_stitch_nce) if use_reuse else 0.0,
        "lambda_rel_nce": float(args.lambda_rel_nce) if use_reuse else 0.0,
        "lambda_gate": float(args.lambda_gate) if use_bgate else 0.0,
        "tau_gate": float(tau_gate) if use_bgate else None,
        "attempt_idx": int(attempt_idx),
        "tau_gate_restart_info": restart_info,
        "eps_per_ds": int(args.eps_per_ds),
        "segs_per_ep": int(args.segs_per_ep),
        "queue_size": int(args.queue_size) if use_reuse else 0,
        "top_k_donors": int(args.top_k_donors) if use_reuse else 0,
        "total_steps": total_steps,
        "lr": float(args.lr),
        "seed": int(args.seed),
    }
    atomic_write_json(config, run_dir / "config.json")

    diag0 = eval_val_diagnostics(local_enc, traj_enc, device)
    gate_str0 = (
        f" c={diag0['gate_val']['c_mean']:.3f} BF1={diag0['boundary_f1_gate_p80']['f1']:.1f}%"
        if "gate_val" in diag0
        else ""
    )
    print(
        f"[E45:{args.run_tag} arm={args.arm} attempt={attempt_idx} tau_gate={tau_gate}] "
        f"params={config['traj_encoder_params']:,} W={W} H={H} | INIT: "
        f"Pick={diag0['pick_a_at1']}% T->B={diag0['trans_b_at1']}%(@5={diag0['trans_b_at5']}%,Alk={diag0['trans_a_leak']}%) "
        f"P->B={diag0['place_b_at1']}% eRk={diag0['erank_pooled']}(s0={diag0['erank_slot0']},s123={diag0['erank_slots123']}){gate_str0}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )
    if H == 3:
        h_weights = (0.45, 0.30, 0.25)
    elif H == 5:
        h_weights = (0.32, 0.24, 0.18, 0.14, 0.12)
    else:
        raw_w = [0.75 ** k for k in range(H)]
        sw = sum(raw_w)
        h_weights = tuple(w / sw for w in raw_w)

    rngs = [np.random.default_rng(args.seed + 7500 + i) for i in range(3)]
    history: List[Dict[str, Any]] = [{"step": 0, "diag": diag0}]
    t_train = time.monotonic()
    wt0 = time.monotonic()
    acc_keys = (
        "fwd",
        "reu",
        "st_fwd",
        "st_nce",
        "rel_nce",
        "pref",
        "probe",
        "gate_bce",
        "anc",
        "u_mean",
        "u_pos",
        "y_mean",
        "c_mean",
        "jsd_mean",
        "tot",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0

    for step in range(1, total_steps + 1):
        traj_enc.train()
        heads.train()
        optimizer.zero_grad(set_to_none=True)

        parts = [b.sample_whole_episodes(args.eps_per_ds, r, segs_per_ep=args.segs_per_ep) for b, r in zip(banks, rngs)]

        h_seg_list, h_next_list, b_loc_seg_list = [], [], []
        z_past_list, has_past_list = [], []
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

            # Prefix summary `t <= m - 2`: full `z_op_loc` for ctrl arm; Slots 1..3 ONLY for subspace arms
            prefix_src = z_op_ep if is_ctrl else z_op_ep[:, :, 1:, :]
            zp, hp = compute_causal_prefix_summary(prefix_src, sb, sm, gap=2)
            z_past_list.append(zp)
            has_past_list.append(hp)

            if use_bgate:
                c_l = aux["c_logits"]  # (Be, M-1) FP32
                c_p = aux["c_probs"]   # (Be, M-1) FP32
                if c_l.shape[1] > 0:
                    sm_c = sm.clamp(max=c_l.shape[1] - 1)
                    c_logit_list.append(c_l[sb, sm_c])
                    c_prob_list.append(c_p[sb, sm_c])
                else:
                    c_logit_list.append(torch.zeros_like(sm, dtype=torch.float32))
                    c_prob_list.append(torch.ones_like(sm, dtype=torch.float32))
                B_ep = aux["gate_bias_fp32"]  # (Be, M, M) FP32
                m_win_h = pt["m_win"][:, :H]
                B_sel = B_ep[sb[:, None], sm[:, None], m_win_h]
                exp_B_win_list.append(torch.exp(B_sel).detach().clamp(0.0, 1.0))

        h_seg = torch.cat(h_seg_list, dim=0)            # (S, 4, 768)
        h_next = torch.cat(h_next_list, dim=0)          # (S, 4, 768)
        b_loc_seg = torch.cat(b_loc_seg_list, dim=0)    # (S, 4, 768)
        z_past = torch.cat(z_past_list, dim=0)          # (S, 1536) for ctrl OR (S, 1152) for subspace
        has_past = torch.cat(has_past_list, dim=0)      # (S,)
        b_loc_win = torch.cat([p["b_loc_win"] for p in parts], dim=0)
        z_op_win = b_loc_win[:, :, :, :OP_DIM].contiguous()
        win_valid = torch.cat([p["win_valid"] for p in parts], dim=0)
        has_next = torch.cat([p["has_next"] for p in parts], dim=0)
        v0_win = torch.cat([p["v0_win"] for p in parts], dim=0)
        dv_win = torch.cat([p["dv_win"] for p in parts], dim=0)
        ep_ids = torch.cat([p["ep_ids"] for p in parts], dim=0)
        ds_ids = torch.cat([p["ds_ids"] for p in parts], dim=0)

        if use_bgate:
            c_logit_sel = torch.cat(c_logit_list, dim=0)
            c_prob_sel = torch.cat(c_prob_list, dim=0)
            exp_B_win = torch.cat(exp_B_win_list, dim=0)
        else:
            c_logit_sel = None
            c_prob_sel = None
            exp_B_win = None

        S = h_seg.shape[0]
        h_op = h_seg[:, :, :OP_DIM]                     # (S, 4, 384)
        h_ctx = h_seg[:, :, OP_DIM:]
        h_op_f = h_op.float().reshape(S, z_op_dim)      # (S, 1536)
        h_core = h_op[:, 0, :].float()                  # (S, 384) Slot 0
        h_detail = h_op[:, 1:, :].float().reshape(S, 3 * OP_DIM)  # (S, 1152) Slots 1..3
        h_next_core = h_next[:, 0, :OP_DIM].float()     # (S, 384) Slot 0 at t+1
        warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

        # 1. Clean Intra-Demo Multi-Horizon Forward Dynamics (`k=0..H-1`, all 4 slots, FP32 loss)
        l_fwd = h_op_f.new_zeros(())
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                pred_k = heads.predict_horizon_dv(v0_win[:, k_h], h_op_f, k_h)
                mse_k = (pred_k.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                vm_k = win_valid[:, k_h].float()
                if use_bgate and k_h >= 1:
                    assert exp_B_win is not None
                    vm_k = vm_k * exp_B_win[:, k_h]
                l_fwd = l_fwd + hw * ((mse_k * vm_k).sum() / vm_k.sum().clamp_min(1e-4))

        # Anchor preservation + anti-collapse geometry (FP32)
        l_anc = F.mse_loss(h_op.float(), b_loc_seg[:, :, :OP_DIM].float())
        l_mean, _ = compute_per_domain_mean_centering_loss(h_op, ds_ids)
        l_cov = compute_vicreg_cov_loss(h_op)
        l_orth = compute_op_ctx_orth_loss(h_op, h_ctx)

        # 2. Unconditional Within-Video Prefix Orthogonality
        hp_sum = has_past.sum().clamp_min(1.0)
        l_probe = h_op_f.new_zeros(())
        if is_ctrl:
            # Exact E43-Ctrl-SingleVidCI formulation on full 4-slot `z_op` (1536-D)
            h_op_c = h_op_f - h_op_f.mean(dim=0, keepdim=True)
            z_past_mean = (z_past * has_past.unsqueeze(-1)).sum(dim=0, keepdim=True) / hp_sum
            z_past_c = (z_past - z_past_mean) * has_past.unsqueeze(-1)
            pred_past_tr = heads.apply_prefix_probe_trainable(h_op_c.detach())
            cos_tr = F.cosine_similarity(pred_past_tr, z_past_c.detach(), dim=-1, eps=1e-6)
            l_probe = ((1.0 - cos_tr) * has_past).sum() / hp_sum
            cos_dir = F.cosine_similarity(h_op_c, z_past_c, dim=-1, eps=1e-6)
            pred_past_frz = heads.apply_prefix_probe_frozen(h_op_c)
            cos_adv = F.cosine_similarity(pred_past_frz, z_past_c, dim=-1, eps=1e-6)
            l_pref = (has_past * (0.5 * cos_dir.square() + 0.5 * cos_adv.square())).mean()
        else:
            # DirectCLR Subspace Decoupling: unconditional parameter-free cosine orthogonality
            # STRICTLY on Slots 1..3 (`z_detail`, 1152-D) for `m >= 2`
            h_det_mean = (h_detail * has_past.unsqueeze(-1)).sum(dim=0, keepdim=True) / hp_sum
            h_det_c = (h_detail - h_det_mean) * has_past.unsqueeze(-1)
            zp_mean = (z_past * has_past.unsqueeze(-1)).sum(dim=0, keepdim=True) / hp_sum
            zp_c = (z_past - zp_mean) * has_past.unsqueeze(-1)
            cos_det = F.cosine_similarity(h_det_c, zp_c, dim=-1, eps=1e-6)
            l_pref = (has_past * cos_det.square()).sum() / hp_sum

        l_reu = h_op_f.new_zeros(())
        l_st_fwd = h_op_f.new_zeros(())
        l_st_nce = h_op_f.new_zeros(())
        l_rel_nce = h_op_f.new_zeros(())
        l_gate = h_op_f.new_zeros(())
        u_mean_val = 0.0
        u_pos_val = 0.0
        y_mean_val = 0.0
        jsd_mean_val = 0.0
        c_mean_val = float(c_prob_sel.detach().mean().item()) if c_prob_sel is not None else 0.0

        k_cur_to_enq: Optional[torch.Tensor] = None
        if use_reuse:
            assert queue is not None
            # 3. Slot-0 Cross-Episode Retrieval (`Q=4096`, `ep_j != ep_i`)
            q_vec = F.normalize(heads.q_proj(h_core), dim=-1, eps=1e-6)
            k_cur = F.normalize(heads.k_proj(h_core), dim=-1, eps=1e-6)
            k_cur_to_enq = k_cur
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

            # Forward-dynamics donor reuse (all 4 slots); asymmetric one-way `u_{i<-j}` strictly over `k >= 1`
            mse_t1_fut = torch.zeros(S, dtype=torch.float32, device=device)
            mse_null_fut = torch.zeros(S, dtype=torch.float32, device=device)
            mn_k1 = torch.zeros(S, dtype=torch.float32, device=device)
            z_zero = torch.zeros_like(h_reuse)
            with amp_ctx:
                for k_h, hw in enumerate(h_weights):
                    p_soft = heads.predict_horizon_dv(v0_win[:, k_h], h_reuse, k_h)
                    p_t1 = heads.predict_horizon_dv(v0_win[:, k_h], h_top1, k_h)
                    p_null = heads.predict_horizon_dv(v0_win[:, k_h], z_zero, k_h)
                    ms = (p_soft.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    mt = (p_t1.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    mn = (p_null.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    vm_k = win_valid[:, k_h].float()
                    if use_bgate and k_h >= 1:
                        assert exp_B_win is not None
                        vm_k = vm_k * exp_B_win[:, k_h]
                    l_reu = l_reu + hw * ((0.60 * ms + 0.40 * mt + 0.15 * mn) * vm_k).sum() / vm_k.sum().clamp_min(1e-4)
                    if k_h >= 1:
                        wv_f = win_valid[:, k_h].float()
                        mse_t1_fut = mse_t1_fut + hw * wv_f * mt.detach()
                        mse_null_fut = mse_null_fut + hw * wv_f * mn.detach()
                    if k_h == 1:
                        mn_k1 = mn.detach()

            with torch.no_grad():
                u_oneway = torch.clamp((mse_null_fut - mse_t1_fut) / (mse_null_fut + 1e-8), 0.0, 1.0)
                u_mean_val = float(u_oneway.mean().item())
                u_pos_val = float((u_oneway > 0.05).float().mean().item())

            # 4. Cross-Demo Suffix Stitching (predict full 4-slot future targets, weighted by `u_{i<-j}`)
            top1_idx = top_i[:, 0]
            don_zwin = zwin_all[top1_idx].detach()
            don_wval = wval_all[top1_idx].detach()
            seq_spliced = torch.cat([z_op_win[:, :1], don_zwin[:, 1:]], dim=1)
            pad_spliced = ~torch.cat([win_valid[:, :1], don_wval[:, 1:]], dim=1)
            with amp_ctx:
                h_sp_4 = traj_enc.forward_op(seq_spliced, pad_mask=pad_spliced)[:, 0].float()  # (S, 4, 384)
            h_sp_op = h_sp_4.reshape(S, z_op_dim)
            h_sp_core = h_sp_4[:, 0, :]  # (S, 384) Slot 0 ONLY

            ms_sp_k1 = torch.zeros(S, dtype=torch.float32, device=device)
            with amp_ctx:
                for k_h, hw in enumerate(h_weights):
                    p_sp = heads.predict_horizon_dv(v0_win[:, k_h], h_sp_op, k_h)
                    ms_sp = (p_sp.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    if k_h == 1:
                        ms_sp_k1 = ms_sp.detach()
                    gw = u_oneway * win_valid[:, k_h].float()
                    if use_bgate and k_h >= 1:
                        assert exp_B_win is not None
                        gw = gw * exp_B_win[:, k_h]
                    l_st_fwd = l_st_fwd + hw * ((ms_sp * gw).sum() / gw.sum().clamp_min(1e-4))

            # 5. Same-Dataset InfoNCE STRICTLY on Slot 0 (`z_core = z_op[..., 0, :]`), weighted by `u_{i<-j}`
            don_core = don_h[:, 0, :OP_DIM].detach()
            l_st_nce = same_dataset_infonce(
                heads.g_core(h_sp_core), heads.g_core(h_core.detach()), ds_ids, u_oneway, temp=0.10
            )
            l_rel_nce = (
                same_dataset_infonce(heads.g_core(h_core), heads.g_core(don_core), ds_ids, u_oneway, temp=0.10)
                + 0.35 * same_dataset_infonce(h_core, don_core, ds_ids, u_oneway, temp=0.12)
            )

            # 6. Dynamic Boundary Gate Supervision (Arm 3 only)
            if use_bgate and queue.filled >= 64:
                assert c_logit_sel is not None
                with torch.no_grad():
                    q_t1_vec = F.normalize(heads.q_proj(h_next_core.detach()), dim=-1, eps=1e-6)
                    jsd_norm = compute_top64_jsd_norm(
                        q_vec.detach(), q_t1_vec, k_all.detach(), valid_ep, tau_gate=tau_gate, top_k=64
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
            + l_probe
            + warm * (args.lambda_prefix * l_pref)
        )
        if use_reuse:
            total_loss = total_loss + warm * (
                args.lambda_reuse * l_reu
                + args.lambda_stitch_fwd * l_st_fwd
                + args.lambda_stitch_nce * l_st_nce
                + args.lambda_rel_nce * l_rel_nce
                + (args.lambda_gate * l_gate if use_bgate else 0.0)
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(traj_params + head_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(traj_params)

        if use_reuse and queue is not None and k_cur_to_enq is not None:
            queue.enqueue(k_cur_to_enq, h_op_f, z_op_win, win_valid, ep_ids, ds_ids)

        acc["fwd"] += float(l_fwd.item())
        acc["reu"] += float(l_reu.item())
        acc["st_fwd"] += float(l_st_fwd.item())
        acc["st_nce"] += float(l_st_nce.item())
        acc["rel_nce"] += float(l_rel_nce.item())
        acc["pref"] += float(l_pref.item())
        acc["probe"] += float(l_probe.item())
        acc["gate_bce"] += float(l_gate.item())
        acc["anc"] += float(l_anc.item())
        acc["u_mean"] += u_mean_val
        acc["u_pos"] += u_pos_val
        acc["y_mean"] += y_mean_val
        acc["c_mean"] += c_mean_val
        acc["jsd_mean"] += jsd_mean_val
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(traj_params)
            ema.copy_to(traj_params)
            diag = eval_val_diagnostics(local_enc, traj_enc, device)
            if step == total_steps:
                payload: Dict[str, Any] = {
                    "stage": f"e45_{args.run_tag}_s{args.seed}",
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

            gate_log = ""
            if use_bgate and "gate_val" in diag:
                gv = diag["gate_val"]
                gate_log = (
                    f" | Gate: bce={rec['train']['gate_bce']:.3f} y={rec['train']['y_mean']:.3f} "
                    f"jsd={rec['train']['jsd_mean']:.3f} c={gv['c_mean']:.3f}"
                    f"[p10={gv['c_p10']:.2f},p50={gv['c_p50']:.2f},p90={gv['c_p90']:.2f}] "
                    f"BF1={diag['boundary_f1_gate_p80']['f1']:.1f}%(cos={diag['boundary_f1_cosdist_s0_p80']['f1']:.1f}%)"
                )
            print(
                f"[E45:{args.run_tag} {step:5d}/{total_steps}] "
                f"fwd={rec['train']['fwd']:.4f} stf={rec['train']['st_fwd']:.4f} "
                f"pref={rec['train']['pref']:.4f} anc={rec['train']['anc']:.4f} "
                f"u={rec['train']['u_mean']:.3f}({100*rec['train']['u_pos']:.0f}%) | "
                f"XRay: Pick={diag['pick_a_at1']}% T->B={diag['trans_b_at1']}%(@5={diag['trans_b_at5']}%,Alk={diag['trans_a_leak']}%) "
                f"P->B={diag['place_b_at1']}% eRk={diag['erank_pooled']}(s0={diag['erank_slot0']},s123={diag['erank_slots123']})"
                f"{gate_log} | {rec['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

            # Mandatory Step-4,000 validation gate saturation check for `subspace_bgate_w6`
            if use_bgate and step == 4000 and allow_4k_restart and "gate_val" in diag:
                c_val = float(diag["gate_val"]["c_mean"])
                if c_val < 0.25 or c_val > 0.90:
                    new_tau = 0.15 if c_val < 0.25 else 0.05
                    print(
                        f"[E45:{args.run_tag} STEP-4000 GATE CHECK] val mean(c_t)={c_val:.4f} outside [0.25, 0.90] "
                        f"at tau_gate={tau_gate} -> saving aborted attempt log and restarting once with tau_gate={new_tau}",
                        flush=True,
                    )
                    atomic_write_json(
                        {"config": config, "history": history, "aborted_reason": f"val_c_mean={c_val:.4f}_outside_0.25_0.90"},
                        run_dir / f"metrics_attempt0_tau{tau_gate:.2f}_aborted.json",
                    )
                    return None, new_tau, {"attempt0_tau_gate": tau_gate, "attempt0_step4k_val_c_mean": c_val, "adjusted_tau_gate": new_tau}
                else:
                    print(
                        f"[E45:{args.run_tag} STEP-4000 GATE CHECK] val mean(c_t)={c_val:.4f} in [0.25, 0.90] "
                        f"at tau_gate={tau_gate} -> keeping tau_gate unchanged.",
                        flush=True,
                    )

    print(f"[E45 Pretrain DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train:.1f}s", flush=True)
    return run_dir / "last_ema.pt", None, {"final_tau_gate": tau_gate, "elapsed_sec": round(time.monotonic() - t_train, 1)}


def run_e45_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E45 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    # Resolve defaults per arm if not explicitly overridden
    if args.arm == "ctrl_e34d_singlevid":
        default_base = "e34_d"
        W = args.lookahead_window if args.lookahead_window is not None else 6
        H = args.num_horizons if args.num_horizons is not None else 5
    elif args.arm == "subspace_w4":
        default_base = "rel_reuse_v2"
        W = args.lookahead_window if args.lookahead_window is not None else 4
        H = args.num_horizons if args.num_horizons is not None else 3
    else:  # subspace_bgate_w6
        default_base = "rel_reuse_v2"
        W = args.lookahead_window if args.lookahead_window is not None else 6
        H = args.num_horizons if args.num_horizons is not None else 5
    H = min(H, W + 1)

    init_ckpt = Path(args.init_ckpt) if args.init_ckpt is not None else resolve_local_base_ckpt(default_base)
    local_enc, local_meta = _build_local_encoder(init_ckpt, default_base, device)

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

    ckpt, new_tau, info = _train_single_attempt(
        args,
        local_enc=local_enc,
        local_meta=local_meta,
        banks=banks,
        W=W,
        H=H,
        tau_gate=float(args.tau_gate),
        attempt_idx=0,
        allow_4k_restart=not args.no_auto_tau_restart,
        restart_info=None,
        device=device,
    )
    if ckpt is None and new_tau is not None:
        ckpt, _, _ = _train_single_attempt(
            args,
            local_enc=local_enc,
            local_meta=local_meta,
            banks=banks,
            W=W,
            H=H,
            tau_gate=float(new_tau),
            attempt_idx=1,
            allow_4k_restart=False,
            restart_info=info,
            device=device,
        )
    assert ckpt is not None
    return ckpt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=str, required=True, choices=("ctrl_e34d_singlevid", "subspace_w4", "subspace_bgate_w6"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--lookahead-window", type=int, default=None)
    p.add_argument("--num-horizons", type=int, default=None)
    p.add_argument("--gate-init-bias", type=float, default=2.0)
    p.add_argument("--lambda-gate", type=float, default=0.20)
    p.add_argument("--tau-gate", type=float, default=0.07)
    p.add_argument("--no-auto-tau-restart", action="store_true")
    p.add_argument("--eps-per-ds", type=int, default=24)
    p.add_argument("--segs-per-ep", type=int, default=4)
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--lambda-anchor", type=float, default=0.05)
    p.add_argument("--lambda-reuse", type=float, default=0.35)
    p.add_argument("--lambda-stitch-fwd", type=float, default=0.30)
    p.add_argument("--lambda-stitch-nce", type=float, default=0.030)
    p.add_argument("--lambda-rel-nce", type=float, default=0.025)
    p.add_argument("--lambda-prefix", type=float, default=0.25)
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
    run_e45_pretraining(parse_args())
