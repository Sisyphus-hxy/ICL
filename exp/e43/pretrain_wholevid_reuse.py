#!/usr/bin/env python3
"""E43 Whole-Video Pretraining: `WholeVid-SymQuotient` (`w_sym` + `L_prefix` + optional `TopLoRA`)
and `E43-Ctrl-SingleVidCI` Control.

100% Unlabeled 3-Dataset Whole-Video Pretraining (Chain + Combination + RLBench = 21,885 eps;
ZERO actions, ZERO task labels, ZERO layout IDs, ZERO depth!).

Modes (all matched 16K steps, unified `W=6, H=5`):
  - `--mode noreuse`: exact E42 `WholeVid-NoReuse` baseline.
  - `--mode singlevid_ci` (`E43-Ctrl-SingleVidCI`):
      `WholeVid-NoReuse-v2 (W=6, H=5)` + UNCONDITIONAL within-video prefix orthogonality penalty
      `z_op(i, m) _|_ z_past(i, m)` (ZERO cross-demo exchange).
  - `--mode symq` (`E43-SymQ-Frozen` & `E43-SymQ-TopLoRA`):
      1. Bidirectional Symmetric Exchange Weight `w_sym = stop_grad(sqrt(u_{i<-j} * u_{j<-i} + 1e-8))`
         evaluated by stitching BOTH donor suffix onto query (`i <- j`) AND query suffix onto donor (`j <- i`).
      2. Exchange-Gated Prefix Orthogonality (`L_prefix`) on full exported `z_op(i, m)`:
         `L_prefix = mean(w_sym * has_past * cos_sq(proj(z_op(i, m)), z_past(i, m)))
                   + 0.5 * mean(w_sym * ||norm(z_op_stitch(i<-j)) - norm(z_op_stitch(j<-i))||_2^2)`
         with a detached adversarial linear prefix probe so `T_traj` cannot evade erasure by rotating `z_past`.
      3. Optional `--enable-top-lora`: rank-16 LoRA on top 2 blocks of `LocalBehaviorEncoder`'s `z_op` branch
         (leaving `z_ctx` mathematically bit-identical to frozen base) so static layout shortcuts cannot bypass `T_traj`.
"""

from __future__ import annotations

import argparse
import json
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

from e42.pretrain_rel_reuse_v3 import compute_op_ctx_orth_loss, compute_vicreg_cov_loss, same_dataset_infonce
from e43 import BASE_ENCODER_CKPTS, ensure_dirs
from e43.audit_leakage_e43 import compute_erank
from e43.wholevid_encoder import (
    AntiCausalTrajectoryEncoder,
    TopBlockOpLoRAAdapter,
    encode_local_with_optional_lora,
)


class PrecomputedWholeVidBank:
    """GPU-resident bank of train-only whole episodes pre-encoded into `(b_loc, v0, v_end)`."""

    def __init__(
        self,
        name: str,
        dataset_id: int,
        ep_id_offset: int,
        episodes_json: Path,
        frame_features_npy: Path,
        frame_offsets_npy: Path,
        ep_lengths_npy: Path,
        local_encoder: LocalBehaviorEncoder,
        device: torch.device,
        stride: int = BEHAVIOR_STRIDE,
        lookahead_window: int = 6,
        num_horizons: int = 5,
        keep_raw_frames_gpu: bool = False,
    ):
        t0 = time.monotonic()
        self.name = name
        self.dataset_id = int(dataset_id)
        self.ep_id_offset = int(ep_id_offset)
        self.device = device
        self.W = int(lookahead_window)
        self.H = min(int(num_horizons), self.W + 1)
        self.stride = int(stride)
        self.keep_raw_frames_gpu = bool(keep_raw_frames_gpu)

        eps = json.loads(episodes_json.read_text())
        ff = np.load(frame_features_npy, mmap_mode="r")
        fo = np.load(frame_offsets_npy, allow_pickle=False).astype(np.int64)
        el = np.load(ep_lengths_npy, allow_pickle=False).astype(np.int32)

        train_eps = [i for i, e in enumerate(eps) if e["fold"] == "train"]
        a_ep_l, a_st_l, ep_off_l, ep_len_l = [], [], [], []
        cur = 0
        for ei in train_eps:
            T = int(el[ei])
            sts = np.arange(0, T, int(stride), dtype=np.int32)
            if len(sts) == 0:
                continue
            ep_off_l.append(cur)
            ep_len_l.append(len(sts))
            a_ep_l.append(np.full(len(sts), ei, dtype=np.int64))
            a_st_l.append(sts)
            cur += len(sts)

        self.ep_anchor_offsets = np.asarray(ep_off_l, dtype=np.int64)
        self.ep_anchor_lens = np.asarray(ep_len_l, dtype=np.int32)
        self.num_episodes = len(ep_off_l)
        all_eps = np.concatenate(a_ep_l)
        all_sts = np.concatenate(a_st_l)
        N = len(all_eps)

        # Optionally pack train-only raw frame_features contiguously on GPU (zero disk IO during TopLoRA!)
        self.raw_ff_gpu: Optional[torch.Tensor] = None
        self.raw_fo_gpu: Optional[torch.Tensor] = None
        self.raw_el_gpu: Optional[torch.Tensor] = None
        if self.keep_raw_frames_gpu:
            # Sort train_eps by disk offset for fast sequential read, then store in compact train-episode order
            valid_train_eps = [ei for ei in train_eps if int(el[ei]) > 0]
            order = np.argsort(fo[valid_train_eps])
            total_frames = int(el[valid_train_eps].sum())
            raw_ff_cpu = np.empty((total_frames, 2, EMBED_DIM), dtype=np.float16)
            compact_fo = np.zeros(len(valid_train_eps), dtype=np.int64)
            compact_el = np.zeros(len(valid_train_eps), dtype=np.int64)
            fcur = 0
            for rank_i in order:
                ei = valid_train_eps[int(rank_i)]
                T = int(el[ei])
                off = int(fo[ei])
                raw_ff_cpu[fcur : fcur + T] = np.asarray(ff[off : off + T], dtype=np.float16)
                compact_fo[int(rank_i)] = fcur
                compact_el[int(rank_i)] = T
                fcur += T
            self.raw_ff_gpu = torch.from_numpy(raw_ff_cpu).to(device)
            del raw_ff_cpu
            self.raw_fo_gpu = torch.from_numpy(compact_fo).to(device)
            self.raw_el_gpu = torch.from_numpy(compact_el).to(device)
            self._clip_offs_gpu = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)

        b_loc_gpu = torch.empty((N, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float16, device=device)
        v0_gpu = torch.empty((N, 2, EMBED_DIM), dtype=torch.float16, device=device)
        vend_gpu = torch.empty((N, 2, EMBED_DIM), dtype=torch.float16, device=device)

        clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
        bs = 1024
        local_encoder.eval()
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
                clips_np = np.array(ff[flat_idx], dtype=np.float16).reshape(e - s, LOCAL_WINDOW_LEN, 2, EMBED_DIM)
                clips_t = torch.from_numpy(clips_np).to(device, non_blocking=True)
                pad_t = torch.from_numpy(pad).to(device, non_blocking=True)
                clips_t = clips_t.masked_fill(pad_t[:, :, None, None], 0.0)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b_out = local_encoder(clips_t.float(), clip_pad_mask=pad_t)
                b_loc_gpu[s:e] = b_out.half()
                v0_gpu[s:e] = clips_t[:, 0]
                last_idx = (~pad_t).sum(dim=1).clamp_min(1) - 1
                vend_gpu[s:e] = clips_t[torch.arange(e - s, device=device), last_idx]

        self.b_loc = b_loc_gpu
        self.v0 = v0_gpu
        self.v_end = vend_gpu
        raw_gb = (self.raw_ff_gpu.nbytes / 1e9) if self.raw_ff_gpu is not None else 0.0
        print(
            f"[E43 Bank:{name}] {self.num_episodes} train eps ({N:,} anchors) in {time.monotonic()-t0:.1f}s "
            f"(b_loc+v={(b_loc_gpu.nbytes+v0_gpu.nbytes+vend_gpu.nbytes)/1e9:.2f}GB, raw={raw_gb:.2f}GB VRAM)",
            flush=True,
        )

    def gather_episode_clips_gpu(
        self, ep_sel: np.ndarray, lens: np.ndarray, M_max: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather raw dual-camera clips `(B, M_max, 16, 2, 768)` + `clip_pad (B, M_max, 16)` + `seg_pad (B, M_max)` on GPU."""
        assert self.raw_ff_gpu is not None and self.raw_fo_gpu is not None and self.raw_el_gpu is not None
        dev = self.device
        ep_t = torch.from_numpy(ep_sel.astype(np.int64)).to(dev)
        fo = self.raw_fo_gpu[ep_t]  # (B,)
        el = self.raw_el_gpu[ep_t]  # (B,)
        m_grid = torch.arange(M_max, device=dev, dtype=torch.long)
        st = m_grid[None, :] * self.stride  # (1, M_max)
        seg_pad = m_grid[None, :] >= torch.from_numpy(lens.astype(np.int64)).to(dev)[:, None]
        st_safe = torch.minimum(st, (el - 1)[:, None])
        fr = st_safe[:, :, None] + self._clip_offs_gpu[None, None, :]  # (B, M_max, 16)
        clip_pad = fr >= el[:, None, None]
        # Ensure padded segments still have at least frame 0 unmasked so softmax inside local_encoder never sees all-True
        clip_pad = clip_pad.masked_fill(seg_pad[:, :, None], False)
        fr_safe = torch.minimum(fr, (el - 1)[:, None, None])
        clips = self.raw_ff_gpu[fo[:, None, None] + fr_safe].float()
        clips = clips.masked_fill(clip_pad[:, :, :, None, None], 0.0)
        return clips, clip_pad, seg_pad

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

        b_loc_base_ep = self.b_loc[g_idx].float().masked_fill(pad_t[:, :, None, None], 0.0)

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

        v0_win = self.v0[g_win[:, : self.H]].float()
        vend_win = self.v_end[g_win[:, : self.H]].float()
        dv_win = vend_win - v0_win

        ep_ids = torch.from_numpy(ep_sel[b_idx] + self.ep_id_offset).to(dev, dtype=torch.long)
        ds_ids = torch.full((S,), self.dataset_id, dtype=torch.long, device=dev)
        out: Dict[str, Any] = {
            "ep_sel": ep_sel,
            "lens": lens,
            "M_max": M_max,
            "b_loc_base_ep": b_loc_base_ep,
            "pad_ep": pad_t,
            "seg_b": torch.from_numpy(b_idx).to(dev),
            "seg_m": torch.from_numpy(m_sel).to(dev),
            "m_win": torch.from_numpy(m_win_np).to(dev),
            "win_valid": win_valid,
            "v0_win": v0_win,
            "dv_win": dv_win,
            "ep_ids": ep_ids,
            "ds_ids": ds_ids,
        }
        return out


class WholeVidSymPretrainHeads(nn.Module):
    """Multi-horizon forward dynamics + cross-episode routing + SimCLR projector + adversarial prefix probe."""

    def __init__(self, z_op_dim: int = 4 * OP_DIM, proj_dim: int = 256, num_horizons: int = 5):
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
        self.q_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU(), nn.Linear(512, proj_dim))
        self.k_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU(), nn.Linear(512, proj_dim))
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(0.07))))
        self.g_op = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU(), nn.Linear(512, proj_dim))

        # Detached low-rank linear prefix predictor: trained to MAXIMIZE alignment with z_past from detached z_op,
        # and applied with frozen weights in L_prefix so z_op cannot hide z_past via linear rotation!
        self.prefix_probe_u = nn.Linear(z_op_dim, 256, bias=False)
        self.prefix_probe_v = nn.Linear(256, z_op_dim, bias=False)

    def predict_horizon_dv(self, v0_k: torch.Tensor, h_op: torch.Tensor, horizon_k: int) -> torch.Tensor:
        S = v0_k.shape[0]
        hv = self.v0_enc(v0_k.reshape(S, -1))
        hz = self.z_enc(h_op) + self.horizon_emb.weight[horizon_k].unsqueeze(0)
        return self.fwd_mlp(torch.cat([hv, hz], dim=-1)).reshape(S, 2, EMBED_DIM)

    def apply_prefix_probe_trainable(self, z_op_detached: torch.Tensor) -> torch.Tensor:
        return self.prefix_probe_v(self.prefix_probe_u(z_op_detached))

    def apply_prefix_probe_frozen(self, z_op: torch.Tensor) -> torch.Tensor:
        h = F.linear(z_op, self.prefix_probe_u.weight.detach())
        return F.linear(h, self.prefix_probe_v.weight.detach())


class BidirectionalSegmentQueue:
    """FIFO cross-episode segment queue storing `(k, h_op, z_op_win, v0_win, dv_win, win_valid, ep, ds)`
    for exact bidirectional (`i <- j` and `j <- i`) symmetric forward-dynamics evaluation!
    """

    def __init__(self, queue_size: int, proj_dim: int, z_op_dim: int, W: int, H: int, device: torch.device):
        self.Q = int(queue_size)
        self.k = torch.zeros((self.Q, proj_dim), dtype=torch.float32, device=device)
        self.h_op = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_op_win = torch.zeros((self.Q, W + 1, NUM_BEHAVIOR_TOKENS, OP_DIM), dtype=torch.float16, device=device)
        self.v0_win = torch.zeros((self.Q, H, 2, EMBED_DIM), dtype=torch.float16, device=device)
        self.dv_win = torch.zeros((self.Q, H, 2, EMBED_DIM), dtype=torch.float16, device=device)
        self.win_valid = torch.zeros((self.Q, W + 1), dtype=torch.bool, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ds_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, k, h_op, z_op_win, v0_win, dv_win, win_valid, ep_id, ds_id):
        B = k.shape[0]
        take = min(B, self.Q)
        end = self.ptr + take
        vals = (
            k[:take].detach().float(),
            h_op[:take].detach().half(),
            z_op_win[:take].detach().half(),
            v0_win[:take].detach().half(),
            dv_win[:take].detach().half(),
            win_valid[:take].detach().bool(),
            ep_id[:take].detach(),
            ds_id[:take].detach(),
        )
        bufs = (self.k, self.h_op, self.z_op_win, self.v0_win, self.dv_win, self.win_valid, self.ep_id, self.ds_id)
        if end <= self.Q:
            for buf, v in zip(bufs, vals):
                buf[self.ptr : end] = v
        else:
            f = self.Q - self.ptr
            r = take - f
            for buf, v in zip(bufs, vals):
                buf[self.ptr :] = v[:f]
                buf[:r] = v[f:]
        self.ptr = (self.ptr + take) % self.Q
        self.filled = min(self.Q, self.filled + take)


def compute_causal_prefix_summary(
    z_op_loc_ep: torch.Tensor, seg_b: torch.Tensor, seg_m: torch.Tensor, gap: int = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `z_past(i, m) = stop_grad(mean_{t <= m - gap} z_op_loc(i, t))` (zeroed for `m < gap`)."""
    with torch.no_grad():
        B, M, K, E = z_op_loc_ep.shape
        flat = z_op_loc_ep.detach().float().reshape(B, M, K * E)
        csum = torch.cumsum(flat, dim=1)
        g = int(gap)
        has_past = (seg_m >= g).float()
        idx_end = (seg_m - g).clamp_min(0)
        denom = (seg_m - g + 1).clamp_min(1).float().unsqueeze(-1)
        z_past = (csum[seg_b, idx_end] / denom) * has_past.unsqueeze(-1)
    return z_past, has_past


@torch.no_grad()
def eval_unseen_combo_xray_and_erank(
    local_enc: LocalBehaviorEncoder,
    traj_enc: AntiCausalTrajectoryEncoder,
    op_lora: Optional[TopBlockOpLoRAAdapter],
    device: torch.device,
) -> Dict[str, float]:
    """Zero-shot Unseen-10 Combination X-Ray + exact covariance-eigenvalue `eRank`."""
    local_enc.eval()
    traj_enc.eval()
    if op_lora is not None:
        op_lora.eval()

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")

    def parse_ab(t: str) -> Tuple[str, str]:
        a, b = t.split("_and_place_it_")
        return a.replace("pick_up_the_black_bowl_", ""), b

    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
    phases = [("pick", 0.20), ("trans", 0.52), ("place", 0.78)]

    def encode_fold(fold: str):
        idxs = [i for i, e in enumerate(eps) if e["fold"] == fold]
        out_raw = {pn: [] for pn, _ in phases}
        out_norm = {pn: [] for pn, _ in phases}
        a_l, b_l = [], []
        for ei in idxs:
            a, b = parse_ab(eps[ei]["task"])
            a_l.append(a)
            b_l.append(b)
            T = int(el[ei])
            off = int(fo[ei])
            sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
            fr = sts[:, None] + clip_offs[None, :]
            pad = fr >= T
            fr_s = np.minimum(fr, T - 1)
            clips = np.array(ff[(off + fr_s).reshape(-1)], dtype=np.float32).reshape(len(sts), LOCAL_WINDOW_LEN, 2, EMBED_DIM)
            clips[pad] = 0.0
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_loc = encode_local_with_optional_lora(
                    local_enc,
                    torch.from_numpy(clips).to(device),
                    clip_pad_mask=torch.from_numpy(pad).to(device),
                    op_lora=op_lora,
                )
                b_traj = traj_enc(b_loc.unsqueeze(0)).squeeze(0)
            z_raw = b_traj[:, :, :OP_DIM].float().reshape(len(sts), -1).cpu()
            z_n = F.normalize(z_raw, dim=-1)
            M = len(sts)
            for pn, frac in phases:
                m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
                out_raw[pn].append(z_raw[m_idx])
                out_norm[pn].append(z_n[m_idx])
        for pn, _ in phases:
            out_raw[pn] = torch.stack(out_raw[pn], dim=0)
            out_norm[pn] = torch.stack(out_norm[pn], dim=0)
        return out_raw, out_norm, a_l, b_l

    vr, vz, va, vb = encode_fold("val")
    tr, tz, ta, tb = encode_fold("test")
    res: Dict[str, float] = {}
    for pn, _ in phases:
        sim = tz[pn] @ vz[pn].T
        top1 = sim.argmax(dim=-1).numpy()
        top5 = sim.topk(5, dim=-1).indices.numpy()
        if pn == "pick":
            res["pick_a_at1"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100), 2)
            res["pick_a_at5"] = round(float(np.mean([any(va[j] == ta[i] for j in top5[i]) for i in range(len(top1))]) * 100), 2)
        else:
            res[f"{pn}_b_at1"] = round(float(np.mean([vb[j] == tb[i] for i, j in enumerate(top1)]) * 100), 2)
            res[f"{pn}_b_at5"] = round(float(np.mean([any(vb[j] == tb[i] for j in top5[i]) for i in range(len(top1))]) * 100), 2)
            res[f"{pn}_a_leak"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100), 2)
    pooled = torch.cat([vr[pn] for pn, _ in phases] + [tr[pn] for pn, _ in phases], dim=0)
    res["erank_pooled"] = round(compute_erank(pooled), 2)
    res["erank_trans"] = round(compute_erank(torch.cat([vr["trans"], tr["trans"]], dim=0)), 2)
    return res


def run_e43_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E43 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    init_ckpt = Path(args.init_ckpt)
    pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    local_enc = LocalBehaviorEncoder(
        embed_dim=EMBED_DIM, num_layers=6, num_heads=NUM_HEADS, ffn_dim=4 * EMBED_DIM,
        max_window_len=LOCAL_WINDOW_LEN, num_cameras=2, num_behavior_tokens=NUM_BEHAVIOR_TOKENS, dropout=0.1,
    ).to(device).eval()
    local_enc.load_state_dict(pl["local_encoder"], strict=True)
    for p in local_enc.parameters():
        p.requires_grad_(False)

    op_lora: Optional[TopBlockOpLoRAAdapter] = None
    if args.enable_top_lora:
        op_lora = TopBlockOpLoRAAdapter(
            local_enc, num_top_layers=args.lora_top_layers, rank=args.lora_rank, alpha=args.lora_alpha
        ).to(device)

    W = int(args.lookahead_window)
    H = min(int(args.num_horizons), W + 1)
    bank_chain = PrecomputedWholeVidBank(
        "chain", 0, 0, E5_CACHE_DIR / "episodes.json",
        E9_DENSE_CACHE_DIR / "frame_features.npy", E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        E9_DENSE_CACHE_DIR / "ep_lengths.npy", local_enc, device,
        lookahead_window=W, num_horizons=H, keep_raw_frames_gpu=args.enable_top_lora,
    )
    bank_combo = PrecomputedWholeVidBank(
        "combination", 1, 100_000, E30_COMBO_CACHE_DIR / "episodes.json",
        E30_COMBO_CACHE_DIR / "frame_features.npy", E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        E30_COMBO_CACHE_DIR / "ep_lengths.npy", local_enc, device,
        lookahead_window=W, num_horizons=H, keep_raw_frames_gpu=args.enable_top_lora,
    )
    bank_rlb = PrecomputedWholeVidBank(
        "rlbench", 2, 200_000, RLBENCH_TRAIN1800_DIR / "episodes.json",
        RLBENCH_TRAIN1800_DIR / "frame_features.npy", RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        RLBENCH_TRAIN1800_DIR / "ep_lengths.npy", local_enc, device,
        lookahead_window=W, num_horizons=H, keep_raw_frames_gpu=args.enable_top_lora,
    )
    banks = [bank_chain, bank_combo, bank_rlb]

    traj_enc = AntiCausalTrajectoryEncoder(
        d_model=args.d_model, num_layers=args.num_layers, nhead=8,
        ffn_dim=args.d_model * 3, lookahead_window=W, dropout=0.1,
    ).to(device)
    heads = WholeVidSymPretrainHeads(z_op_dim=4 * OP_DIM, proj_dim=256, num_horizons=H).to(device)
    queue = BidirectionalSegmentQueue(args.queue_size, 256, 4 * OP_DIM, W, H, device)

    traj_params = list(traj_enc.parameters())
    lora_params = list(op_lora.parameters()) if op_lora is not None else []
    head_params = list(heads.parameters())
    ema_params = traj_params + lora_params

    param_groups = [
        {"params": traj_params, "lr": args.lr},
        {"params": head_params, "lr": args.lr * 2.0},
    ]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lr * args.lora_lr_mult})

    optimizer = torch.optim.AdamW(param_groups, betas=(0.95, 0.999), weight_decay=args.weight_decay)
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        ema_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    use_symq = args.mode == "symq"
    use_singlevid_ci = args.mode == "singlevid_ci"

    config: Dict[str, Any] = {
        "experiment": "e43_wholevid_symquotient",
        "run_tag": args.run_tag,
        "mode": args.mode,
        "init_ckpt": str(init_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "enable_top_lora": bool(args.enable_top_lora),
        "op_lora_config": op_lora.config_dict() if op_lora is not None else None,
        "op_lora_params": sum(p.numel() for p in lora_params),
        "lora_lr_mult": float(args.lora_lr_mult),
        "traj_encoder_config": traj_enc.config_dict(),
        "traj_encoder_params": sum(p.numel() for p in traj_params),
        "local_encoder_params": sum(p.numel() for p in local_enc.parameters()),
        "lookahead_window": W,
        "num_horizons": H,
        "lambda_prefix": float(args.lambda_prefix),
        "eps_per_ds": int(args.eps_per_ds),
        "segs_per_ep": int(args.segs_per_ep),
        "queue_size": int(args.queue_size),
        "top_k_donors": int(args.top_k_donors),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "seed": int(args.seed),
    }
    atomic_write_json(config, run_dir / "config.json")

    xray0 = eval_unseen_combo_xray_and_erank(local_enc, traj_enc, op_lora, device)
    print(
        f"[E43:{args.run_tag} mode={args.mode} lora={args.enable_top_lora} lam_pref={args.lambda_prefix}] "
        f"Ready in {time.monotonic()-t0:.1f}s | W={W} H={H} lora_params={config['op_lora_params']:,} | INIT: "
        f"Pick@1={xray0['pick_a_at1']}% Trans->B@1={xray0['trans_b_at1']}%(@5={xray0['trans_b_at5']}%,Alk={xray0['trans_a_leak']}%) "
        f"Place->B@1={xray0['place_b_at1']}% eRank={xray0['erank_pooled']}",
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

    rngs = [np.random.default_rng(args.seed + 5300 + i) for i in range(3)]
    history: List[Dict[str, Any]] = [{"step": 0, "xray": xray0}]
    t_train = time.monotonic()
    wt0 = time.monotonic()
    acc_keys = ("fwd", "reu", "st_fwd", "st_nce", "rel_nce", "pref_orth", "sym_inv", "probe", "anc", "wsym_mean", "wsym_pos", "tot")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    z_op_dim = 4 * OP_DIM

    for step in range(1, total_steps + 1):
        traj_enc.train()
        heads.train()
        if op_lora is not None:
            op_lora.train()
        optimizer.zero_grad(set_to_none=True)

        parts = [b.sample_whole_episodes(args.eps_per_ds, r, segs_per_ep=args.segs_per_ep) for b, r in zip(banks, rngs)]

        h_seg_list, b_loc_seg_list, b_base_seg_list, z_op_win_list, z_past_list, has_past_list = [], [], [], [], [], []
        for bank, pt in zip(banks, parts):
            if op_lora is not None:
                clips, clip_pad, seg_pad = bank.gather_episode_clips_gpu(pt["ep_sel"], pt["lens"], pt["M_max"])
                Be, M_max = clips.shape[:2]
                valid_mask = ~seg_pad  # (Be, M_max)
                flat_clips = clips[valid_mask]
                flat_cpad = clip_pad[valid_mask]
                with amp_ctx:
                    flat_bloc = encode_local_with_optional_lora(
                        local_enc, flat_clips, clip_pad_mask=flat_cpad, op_lora=op_lora
                    )
                b_loc_ep = torch.zeros((Be, M_max, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=flat_bloc.dtype, device=device)
                b_loc_ep[valid_mask] = flat_bloc
                b_loc_ep = b_loc_ep.float()
            else:
                b_loc_ep = pt["b_loc_base_ep"]

            with amp_ctx:
                h_ep = traj_enc(b_loc_ep, pad_mask=pt["pad_ep"])  # (Be, M_max, 4, 768)

            sb, sm = pt["seg_b"], pt["seg_m"]
            h_seg_list.append(h_ep[sb, sm])
            b_loc_seg_list.append(b_loc_ep[sb, sm])
            b_base_seg_list.append(pt["b_loc_base_ep"][sb, sm])
            # Gather lookahead window `z_op_loc[i, m..m+W]` directly from `b_loc_ep` (preserving LoRA grad!)
            z_op_win_list.append(b_loc_ep[sb[:, None], pt["m_win"], :, :OP_DIM])
            zp, hp = compute_causal_prefix_summary(
                b_loc_ep[:, :, :, :OP_DIM], sb, sm, gap=(3 if args.sym_v2 else 2)
            )
            z_past_list.append(zp)
            has_past_list.append(hp)

        h_seg = torch.cat(h_seg_list, dim=0)                 # (S, 4, 768)
        b_loc_seg = torch.cat(b_loc_seg_list, dim=0)         # (S, 4, 768)
        b_base_seg = torch.cat(b_base_seg_list, dim=0)       # (S, 4, 768)
        z_op_win = torch.cat(z_op_win_list, dim=0)           # (S, W+1, 4, 384)
        z_past = torch.cat(z_past_list, dim=0)               # (S, 1536)
        has_past = torch.cat(has_past_list, dim=0)           # (S,)
        win_valid = torch.cat([p["win_valid"] for p in parts], dim=0)
        v0_win = torch.cat([p["v0_win"] for p in parts], dim=0)
        dv_win = torch.cat([p["dv_win"] for p in parts], dim=0)
        ep_ids = torch.cat([p["ep_ids"] for p in parts], dim=0)
        ds_ids = torch.cat([p["ds_ids"] for p in parts], dim=0)

        S = h_seg.shape[0]
        h_op = h_seg[:, :, :OP_DIM]
        h_ctx = h_seg[:, :, OP_DIM:]
        h_op_f = h_op.float().reshape(S, z_op_dim)
        warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

        # 1. Intra-Demo Multi-Horizon Forward Dynamics (`k=0..H-1`)
        l_fwd = h_seg.new_zeros(())
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                pred_k = heads.predict_horizon_dv(v0_win[:, k_h], h_op_f, k_h)
                mse_k = (pred_k.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                vm_k = win_valid[:, k_h].float()
                l_fwd = l_fwd + hw * ((mse_k * vm_k).sum() / vm_k.sum().clamp_min(1.0))

        # Anchor preservation + anti-collapse geometry (identical across modes!)
        l_anc = F.mse_loss(h_op.float(), b_base_seg[:, :, :OP_DIM].float())
        if op_lora is not None:
            l_anc = l_anc + 0.5 * F.mse_loss(b_loc_seg[:, :, :OP_DIM].float(), b_base_seg[:, :, :OP_DIM].float())
        l_mean, _ = compute_per_domain_mean_centering_loss(h_op, ds_ids)
        l_cov = compute_vicreg_cov_loss(h_op)
        l_orth = compute_op_ctx_orth_loss(h_op, h_ctx)

        # Auxiliary adversarial linear prefix probe (only updates probe weights; detached from encoder!)
        h_op_c = h_op_f - h_op_f.mean(dim=0, keepdim=True)
        hp_sum = has_past.sum().clamp_min(1.0)
        z_past_mean = (z_past * has_past.unsqueeze(-1)).sum(dim=0, keepdim=True) / hp_sum
        z_past_c = (z_past - z_past_mean) * has_past.unsqueeze(-1)
        l_probe = h_seg.new_zeros(())
        if use_symq or use_singlevid_ci:
            pred_past_tr = heads.apply_prefix_probe_trainable(h_op_c.detach())
            cos_tr = F.cosine_similarity(pred_past_tr, z_past_c.detach(), dim=-1, eps=1e-6)
            l_probe = ((1.0 - cos_tr) * has_past).sum() / hp_sum

        l_reu = h_seg.new_zeros(())
        l_st_fwd = h_seg.new_zeros(())
        l_st_nce = h_seg.new_zeros(())
        l_rel_nce = h_seg.new_zeros(())
        l_pref_orth = h_seg.new_zeros(())
        l_sym_inv = h_seg.new_zeros(())
        wsym_mean = 0.0
        wsym_pos = 0.0

        if use_singlevid_ci:
            # Unconditional within-video prefix orthogonality penalty (no cross-demo exchange!)
            cos_dir = F.cosine_similarity(h_op_c, z_past_c, dim=-1, eps=1e-6)
            pred_past_frz = heads.apply_prefix_probe_frozen(h_op_c)
            cos_adv = F.cosine_similarity(pred_past_frz, z_past_c, dim=-1, eps=1e-6)
            l_pref_orth = (has_past * (0.5 * cos_dir.square() + 0.5 * cos_adv.square())).mean()

        if use_symq:
            q_vec = F.normalize(heads.q_proj(h_op_f), dim=-1, eps=1e-6)
            k_cur = F.normalize(heads.k_proj(h_op_f), dim=-1, eps=1e-6)
            temp = heads.log_temp.exp().clamp(0.05, 0.5)

            if queue.filled > 0:
                qf = queue.filled
                k_all = torch.cat([k_cur, queue.k[:qf]], dim=0)
                hop_all = torch.cat([h_op_f, queue.h_op[:qf].float()], dim=0)
                zwin_all = torch.cat([z_op_win, queue.z_op_win[:qf].float()], dim=0)
                v0_all = torch.cat([v0_win, queue.v0_win[:qf].float()], dim=0)
                dv_all = torch.cat([dv_win, queue.dv_win[:qf].float()], dim=0)
                wval_all = torch.cat([win_valid, queue.win_valid[:qf]], dim=0)
                ep_all = torch.cat([ep_ids, queue.ep_id[:qf]], dim=0)
                ds_all = torch.cat([ds_ids, queue.ds_id[:qf]], dim=0)
            else:
                k_all, hop_all, zwin_all = k_cur, h_op_f, z_op_win
                v0_all, dv_all, wval_all = v0_win, dv_win, win_valid
                ep_all, ds_all = ep_ids, ds_ids

            # A. Cross-Episode Operator Routing (`ep_j != ep_i`)
            valid_ep = (ep_ids[:, None] != ep_all[None, :]) & (ep_all[None, :] >= 0)
            logits = ((q_vec @ k_all.T) / temp).masked_fill(~valid_ep, -1e4)
            k_eff = min(int(args.top_k_donors), int(valid_ep.sum(dim=-1).min().clamp_min(1).item()))
            top_v, top_i = torch.topk(logits, k=k_eff, dim=-1)
            w_k = torch.softmax(top_v, dim=-1)
            don_h = hop_all[top_i]  # (S, K, 1536)
            h_reuse = torch.einsum("sk,skd->sd", w_k, don_h)
            h_top1 = don_h[:, 0] + (h_reuse - h_reuse.detach())

            mse_null_i = torch.zeros(S, device=device)
            mse_t1_i = torch.zeros(S, device=device)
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
                    l_reu = l_reu + hw * ((0.60 * ms + 0.40 * mt + 0.15 * mn) * vm_k).sum() / vm_k.sum().clamp_min(1.0)
                    mse_null_i = mse_null_i + hw * mn.detach()
                    mse_t1_i = mse_t1_i + hw * mt.detach()

            # B. Bidirectional Symmetric Suffix Stitching (`i <- j*` AND `j* <- i`)
            top1_idx = top_i[:, 0]
            don_zwin = zwin_all[top1_idx].detach()          # (S, W+1, 4, 384)
            don_v0 = v0_all[top1_idx].detach()              # (S, H, 2, 768)
            don_dv = dv_all[top1_idx].detach()              # (S, H, 2, 768)
            don_wval = wval_all[top1_idx].detach()          # (S, W+1)
            don_h0 = don_h[:, 0].detach()                   # (S, 1536)
            don_ds = ds_all[top1_idx].detach()              # (S,)

            seq_ij = torch.cat([z_op_win[:, :1], don_zwin[:, 1:]], dim=1)
            pad_ij = ~torch.cat([win_valid[:, :1], don_wval[:, 1:]], dim=1)
            seq_ji = torch.cat([don_zwin[:, :1], z_op_win[:, 1:]], dim=1)
            pad_ji = ~torch.cat([don_wval[:, :1], win_valid[:, 1:]], dim=1)

            with amp_ctx:
                h_sp_ij = traj_enc.forward_op(seq_ij, pad_mask=pad_ij)[:, 0].float().reshape(S, z_op_dim)
                h_sp_ji = traj_enc.forward_op(seq_ji, pad_mask=pad_ji)[:, 0].float().reshape(S, z_op_dim)

            # Evaluate stitched forward dynamics in BOTH directions to compute exact `w_sym`
            ms_ij_list, ms_ji_list = [], []
            mse_sp_ij = torch.zeros(S, device=device)
            mse_sp_ji = torch.zeros(S, device=device)
            mse_t1_j = torch.zeros(S, device=device)
            mse_null_j = torch.zeros(S, device=device)
            with amp_ctx:
                for k_h, hw in enumerate(h_weights):
                    p_ij = heads.predict_horizon_dv(v0_win[:, k_h], h_sp_ij, k_h)
                    p_ji = heads.predict_horizon_dv(don_v0[:, k_h], h_sp_ji, k_h)
                    with torch.no_grad():
                        p_null_j = heads.predict_horizon_dv(don_v0[:, k_h], z_zero, k_h)
                        mn_j = (p_null_j.float() - don_dv[:, k_h]).square().mean(dim=(1, 2))
                        mse_null_j = mse_null_j + hw * mn_j
                        if args.sym_v2:
                            # Pure cross-episode reverse donor utility (ZERO self-clip leakage at k=0!)
                            p_rev = heads.predict_horizon_dv(don_v0[:, k_h], h_op_f.detach(), k_h)
                            mt_j = (p_rev.float() - don_dv[:, k_h]).square().mean(dim=(1, 2))
                            mse_t1_j = mse_t1_j + hw * mt_j
                    m_ij = (p_ij.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    m_ji = (p_ji.float() - don_dv[:, k_h]).square().mean(dim=(1, 2))
                    ms_ij_list.append(m_ij)
                    ms_ji_list.append(m_ji)
                    mse_sp_ij = mse_sp_ij + hw * m_ij.detach()
                    mse_sp_ji = mse_sp_ji + hw * m_ji.detach()

            with torch.no_grad():
                if args.sym_v2:
                    # Leak-free pure cross-episode bidirectional utility (no self-clip leakage!)
                    u_ij = torch.clamp((mse_null_i - mse_t1_i) / mse_null_i.clamp_min(1e-4), 0.0, 1.0)
                    u_ji = torch.clamp((mse_null_j - mse_t1_j) / mse_null_j.clamp_min(1e-4), 0.0, 1.0)
                else:
                    u_ij = torch.clamp((mse_null_i - mse_sp_ij) / mse_null_i.clamp_min(1e-4), 0.0, 1.0)
                    u_ji = torch.clamp((mse_null_j - mse_sp_ji) / mse_null_j.clamp_min(1e-4), 0.0, 1.0)
                w_sym = torch.sqrt(u_ij * u_ji + 1e-8).detach()
                wsym_mean = float(w_sym.mean().item())
                wsym_pos = float((w_sym > 0.05).float().mean().item())

            if args.sym_prefix_only:
                # Preserve exact E42 asymmetric one-way cross-prefix transfer (`u_ij` on `i <- j*`) for dynamics & InfoNCE;
                # use symmetric exchangeability `w_sym` EXCLUSIVELY to gate prefix erasure `L_prefix`!
                for k_h, hw in enumerate(h_weights):
                    gw_i = u_ij * win_valid[:, k_h].float()
                    l_ij = (ms_ij_list[k_h] * gw_i).sum() / gw_i.sum().clamp_min(1e-4)
                    l_st_fwd = l_st_fwd + hw * l_ij

                l_st_nce = same_dataset_infonce(
                    heads.g_op(h_sp_ij), heads.g_op(h_op_f.detach()), ds_ids, u_ij, temp=0.10
                )
                l_rel_nce = (
                    same_dataset_infonce(heads.g_op(h_op_f), heads.g_op(don_h0), ds_ids, u_ij, temp=0.10)
                    + 0.35 * same_dataset_infonce(h_op_f, don_h0, ds_ids, u_ij, temp=0.12)
                )
            else:
                for k_h, hw in enumerate(h_weights):
                    gw_i = w_sym * win_valid[:, k_h].float()
                    gw_j = w_sym * don_wval[:, k_h].float()
                    l_ij = (ms_ij_list[k_h] * gw_i).sum() / gw_i.sum().clamp_min(1e-4)
                    l_ji = (ms_ji_list[k_h] * gw_j).sum() / gw_j.sum().clamp_min(1e-4)
                    l_st_fwd = l_st_fwd + hw * (0.5 * l_ij + 0.5 * l_ji)

                # Symmetric Cross-Demo InfoNCE weighted by `w_sym`
                l_st_nce = 0.5 * same_dataset_infonce(
                    heads.g_op(h_sp_ij), heads.g_op(h_op_f.detach()), ds_ids, w_sym, temp=0.10
                ) + 0.5 * same_dataset_infonce(
                    heads.g_op(h_sp_ji), heads.g_op(don_h0), don_ds, w_sym, temp=0.10
                )
                l_rel_nce = (
                    same_dataset_infonce(heads.g_op(h_op_f), heads.g_op(don_h0), ds_ids, w_sym, temp=0.10)
                    + 0.35 * same_dataset_infonce(h_op_f, don_h0, ds_ids, w_sym, temp=0.12)
                )

            # C. Exchange-Gated Prefix Orthogonality (`L_prefix`) on full exported `z_op(i, m)`
            cos_dir = F.cosine_similarity(h_op_c, z_past_c, dim=-1, eps=1e-6)
            if args.sym_v2:
                # Direct parameter-free identity cosine (gap=3) + InfoNCE symmetric stitch invariance (zero Laplacian smoothing!)
                l_pref_orth = (w_sym * has_past * cos_dir.square()).mean()
                l_sym_inv = 0.05 * same_dataset_infonce(
                    heads.g_op(h_sp_ij), heads.g_op(h_sp_ji.detach()), ds_ids, w_sym, temp=0.10
                )
            else:
                pred_past_frz = heads.apply_prefix_probe_frozen(h_op_c)
                cos_adv = F.cosine_similarity(pred_past_frz, z_past_c, dim=-1, eps=1e-6)
                l_pref_orth = (w_sym * has_past * (0.5 * cos_dir.square() + 0.5 * cos_adv.square())).mean()

                z_sp_ij_n = F.normalize(h_sp_ij, dim=-1, eps=1e-6)
                z_sp_ji_n = F.normalize(h_sp_ji, dim=-1, eps=1e-6)
                l_sym_inv = (w_sym * (z_sp_ij_n - z_sp_ji_n).square().sum(dim=-1)).mean()

        total_loss = (
            l_fwd
            + args.lambda_anchor * l_anc
            + args.lambda_mean * l_mean
            + args.lambda_cov * l_cov
            + args.lambda_orth * l_orth
            + l_probe
        )
        if use_singlevid_ci:
            total_loss = total_loss + warm * (args.lambda_prefix * l_pref_orth)
        if use_symq:
            l_prefix = l_pref_orth + 0.5 * l_sym_inv
            total_loss = total_loss + warm * (
                args.lambda_reuse * l_reu
                + args.lambda_stitch_fwd * l_st_fwd
                + args.lambda_stitch_nce * l_st_nce
                + args.lambda_rel_nce * l_rel_nce
                + args.lambda_prefix * l_prefix
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(traj_params + lora_params + head_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(ema_params)

        if use_symq:
            queue.enqueue(k_cur, h_op_f, z_op_win, v0_win, dv_win, win_valid, ep_ids, ds_ids)

        acc["fwd"] += float(l_fwd.item())
        acc["reu"] += float(l_reu.item())
        acc["st_fwd"] += float(l_st_fwd.item())
        acc["st_nce"] += float(l_st_nce.item())
        acc["rel_nce"] += float(l_rel_nce.item())
        acc["pref_orth"] += float(l_pref_orth.item())
        acc["sym_inv"] += float(l_sym_inv.item())
        acc["probe"] += float(l_probe.item())
        acc["anc"] += float(l_anc.item())
        acc["wsym_mean"] += wsym_mean
        acc["wsym_pos"] += wsym_pos
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(ema_params)
            ema.copy_to(ema_params)
            xr = eval_unseen_combo_xray_and_erank(local_enc, traj_enc, op_lora, device)
            if step == total_steps:
                payload: Dict[str, Any] = {
                    "stage": f"e43_{args.run_tag}_s{args.seed}",
                    "step": step,
                    "local_encoder": {k: v.detach().cpu() for k, v in local_enc.state_dict().items()},
                    "traj_encoder": {k: v.detach().cpu() for k, v in traj_enc.state_dict().items()},
                    "traj_encoder_config": traj_enc.config_dict(),
                    "config": config,
                    "unseen_combo_xray": xr,
                }
                if op_lora is not None:
                    payload["op_lora"] = {k: v.detach().cpu() for k, v in op_lora.state_dict().items()}
                    payload["op_lora_config"] = op_lora.config_dict()
                atomic_torch_save(payload, run_dir / "last_ema.pt")
            ema.restore(ema_params)

            d = max(acc_n, 1)
            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train, 1),
                "train": {k: round(v / d, 5) for k, v in acc.items()},
                "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                "xray": xr,
            }
            history.append(rec)
            atomic_write_json({"config": config, "history": history}, run_dir / "metrics.json")
            print(
                f"[E43:{args.run_tag} {step:5d}/{total_steps}] "
                f"fwd={rec['train']['fwd']:.4f} stf={rec['train']['st_fwd']:.4f} "
                f"po={rec['train']['pref_orth']:.4f} si={rec['train']['sym_inv']:.3f} "
                f"wsym={rec['train']['wsym_mean']:.3f}({100*rec['train']['wsym_pos']:.0f}%) | "
                f"X-ray: Pick={xr['pick_a_at1']}% T->B={xr['trans_b_at1']}%(@5={xr['trans_b_at5']}%,Alk={xr['trans_a_leak']}%) "
                f"P->B={xr['place_b_at1']}% eRk={xr['erank_pooled']} | {rec['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(f"[E43 Pretrain DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train:.1f}s", flush=True)
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--mode", type=str, required=True, choices=("noreuse", "singlevid_ci", "symq"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=BASE_ENCODER_CKPTS["rel_reuse_v2"])
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--lookahead-window", type=int, default=6)
    p.add_argument("--num-horizons", type=int, default=5)
    p.add_argument("--enable-top-lora", action="store_true")
    p.add_argument("--sym-v2", action="store_true", help="Leak-free pure-donor w_sym + gap=3 direct identity L_prefix + InfoNCE stitch symmetry (no Laplacian smoothing).")
    p.add_argument("--sym-prefix-only", action="store_true", help="Keep E42 asymmetric one-way u_{i<-j} for dynamics/InfoNCE and use w_sym strictly to gate L_prefix.")
    p.add_argument("--lora-top-layers", type=int, default=2)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-lr-mult", type=float, default=0.5)
    p.add_argument("--eps-per-ds", type=int, default=24)
    p.add_argument("--segs-per-ep", type=int, default=4)
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--lambda-anchor", type=float, default=0.05)
    p.add_argument("--lambda-reuse", type=float, default=0.35)
    p.add_argument("--lambda-stitch-fwd", type=float, default=0.30)
    p.add_argument("--lambda-stitch-nce", type=float, default=0.030)
    p.add_argument("--lambda-rel-nce", type=float, default=0.025)
    p.add_argument("--lambda-prefix", type=float, default=0.10)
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
    run_e43_pretraining(parse_args())
