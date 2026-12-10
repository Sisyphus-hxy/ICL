#!/usr/bin/env python3
"""E46 Unlabeled Whole-Video Pretraining: Guillotine-Projected Cross-Demo Reuse & Full-Space Prefix Orthogonality.

Three controlled 16K-step (`seed=42`, `W=4, H=3`, BF16 forward + FP32 loss) pretraining arms over the
21,885-episode 3-dataset unlabeled video corpus (Goal Chain + Combination + RLBench; zero actions,
zero task/layout labels):

  1. `--arm singlevid_relbase_w4` (`e46_singlevid_relbase_w4`):
       Frozen `Rel-Reuse-v2` local base + `T_traj (W=4, H=3)` + clean single-video `L_fwd`
       + full-4-slot unconditional parameter-free `L_prefix (lp=0.25)` (no cross-demo bank).
       Direct `W=4` horizon control for `E43-Ctrl-SingleVidCI (W=6)`.
  2. `--arm guillotine_relbase_w4` (`e46_guillotine_relbase_w4`):
       Frozen `Rel-Reuse-v2` local base + `T_traj (W=4, H=3)` + throwaway nonlinear MLP projector
       `g_phi: R^1536 -> R^256` (`Linear(1536,1536) -> LN -> GELU -> Linear(1536,256)` + L2 norm)
       + `Q=4096` cross-episode bank (`ep_j != ep_i`) with projected cosine retrieval
       + asymmetric one-way utility `u_{i<-j}` over `k >= 1`
       + stitched forward dynamics `u_{i<-j} * L_st_fwd` on exported `z_op`
       + projector-only `Same-Dataset InfoNCE` (`L_rel_nce`, `L_st_nce`) on `p = g_phi(z_op)`
       + full-4-slot unconditional parameter-free `L_prefix (lp=0.25)`.
  3. `--arm guillotine_e34d_w4` (`e46_guillotine_e34d_w4`):
       Frozen `E34-D` local base + identical Guillotine-projected cross-demo reuse & full-4-slot
       `L_prefix (lp=0.25)` objective at `W=4, H=3`.

Exported `last_ema.pt` contains ONLY `local_encoder` and `traj_encoder` (exact E42 `WholeVidBehaviorEncoder`
interface and parameter count; `g_phi` is discarded at export with zero extra inference parameters).
A separate `g_phi_audit.pt` is written for Arms 2 and 3 solely for offline projector retrieval verification.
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

from e42.pretrain_rel_reuse_v3 import (
    compute_op_ctx_orth_loss,
    compute_vicreg_cov_loss,
    same_dataset_infonce,
)
from e43.audit_leakage_e43 import compute_erank
from e46_guillotine import ensure_dirs, resolve_local_base_ckpt
from e46_guillotine.wholevid_encoder import AntiCausalTrajectoryEncoder


class GuillotineProjector(nn.Module):
    """Throwaway nonlinear MLP projector `g_phi: R^1536 -> R^256` followed by L2 normalization.

    Architecture: `Linear(1536, 1536) -> LayerNorm -> GELU -> Linear(1536, 256)` + `F.normalize`.
    Discarded at export (zero extra inference parameters in `WholeVidBehaviorEncoder`).
    """

    def __init__(self, in_dim: int = 4 * OP_DIM, hidden_dim: int = 4 * OP_DIM, out_dim: int = 256):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x.float()), dim=-1, eps=1e-6)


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
        lookahead_window: int = 4,
        num_horizons: int = 3,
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
        fo = np.load(fo_path, allow_pickle=False).astype(np.int64)
        el = np.load(el_path, allow_pickle=False).astype(np.int32)

        train_eps = [i for i, e in enumerate(eps) if e.get("fold") == "train"]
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

        b_loc_gpu = torch.empty((N, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float16, device=device)
        v0_gpu = torch.empty((N, 2, EMBED_DIM), dtype=torch.float16, device=device)
        vend_gpu = torch.empty((N, 2, EMBED_DIM), dtype=torch.float16, device=device)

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
                clips_np = np.asarray(ff[flat_idx], dtype=np.float16).reshape(
                    e - s, LOCAL_WINDOW_LEN, 2, EMBED_DIM
                )
                clips_t = torch.from_numpy(clips_np).to(device, non_blocking=True)
                pad_t = torch.from_numpy(pad).to(device, non_blocking=True)
                clips_t = clips_t.masked_fill(pad_t[:, :, None, None], 0.0)
                with amp_ctx:
                    b_out = local_encoder(clips_t.float(), clip_pad_mask=pad_t)
                b_loc_gpu[s:e] = b_out.half()
                v0_gpu[s:e] = clips_t[:, 0]
                last_idx = (~pad_t).sum(dim=1).clamp_min(1) - 1
                vend_gpu[s:e] = clips_t[torch.arange(e - s, device=device), last_idx]

        self.b_loc = b_loc_gpu
        self.v0 = v0_gpu
        self.v_end = vend_gpu
        print(
            f"[E46 Bank:{name}] {self.num_episodes} train eps ({N:,} anchors) in {time.monotonic()-t0:.1f}s "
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
            "b_loc_win": b_loc_win,
            "win_valid": win_valid,
            "v0_win": v0_win,
            "dv_win": dv_win,
            "ep_ids": ep_ids,
            "ds_ids": ds_ids,
        }


class E46SegmentQueue:
    """FIFO cross-episode segment bank (`Q=4096`) storing `(p, h_op, z_op_win, win_valid, ep, ds)`."""

    def __init__(self, queue_size: int, proj_dim: int, z_op_dim: int, W: int, device: torch.device):
        self.Q = int(queue_size)
        self.p = torch.zeros((self.Q, proj_dim), dtype=torch.float32, device=device)
        self.h_op = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_op_win = torch.zeros((self.Q, W + 1, NUM_BEHAVIOR_TOKENS, OP_DIM), dtype=torch.float16, device=device)
        self.win_valid = torch.zeros((self.Q, W + 1), dtype=torch.bool, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ds_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(
        self,
        p: torch.Tensor,
        h_op: torch.Tensor,
        z_op_win: torch.Tensor,
        win_valid: torch.Tensor,
        ep_id: torch.Tensor,
        ds_id: torch.Tensor,
    ) -> None:
        n = p.shape[0]
        if n >= self.Q:
            self.p.copy_(p[-self.Q :].detach().float())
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
            self.p[self.ptr : end] = p.detach().float()
            self.h_op[self.ptr : end] = h_op.detach().half()
            self.z_op_win[self.ptr : end] = z_op_win.detach().half()
            self.win_valid[self.ptr : end] = win_valid.detach()
            self.ep_id[self.ptr : end] = ep_id.detach()
            self.ds_id[self.ptr : end] = ds_id.detach()
        else:
            p1 = self.Q - self.ptr
            self.p[self.ptr :] = p[:p1].detach().float()
            self.h_op[self.ptr :] = h_op[:p1].detach().half()
            self.z_op_win[self.ptr :] = z_op_win[:p1].detach().half()
            self.win_valid[self.ptr :] = win_valid[:p1].detach()
            self.ep_id[self.ptr :] = ep_id[:p1].detach()
            self.ds_id[self.ptr :] = ds_id[:p1].detach()
            p2 = n - p1
            self.p[:p2] = p[p1:].detach().float()
            self.h_op[:p2] = h_op[p1:].detach().half()
            self.z_op_win[:p2] = z_op_win[p1:].detach().half()
            self.win_valid[:p2] = win_valid[p1:].detach()
            self.ep_id[:p2] = ep_id[p1:].detach()
            self.ds_id[:p2] = ds_id[p1:].detach()
        self.ptr = end % self.Q
        self.filled = min(self.Q, self.filled + n)


class E46PretrainHeads(nn.Module):
    """Pretraining-only multi-horizon forward dynamics head + optional throwaway Guillotine projector `g_phi`."""

    def __init__(
        self,
        z_op_dim: int = 4 * OP_DIM,
        proj_dim: int = 256,
        num_horizons: int = 3,
        use_guillotine: bool = True,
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
        self.use_guillotine = bool(use_guillotine)
        if self.use_guillotine:
            self.g_phi: Optional[GuillotineProjector] = GuillotineProjector(
                in_dim=z_op_dim, hidden_dim=z_op_dim, out_dim=proj_dim
            )
            self.log_temp = nn.Parameter(torch.tensor(float(np.log(0.07))))
        else:
            self.g_phi = None
            self.register_parameter("log_temp", None)

    def predict_horizon_dv(self, v0_k: torch.Tensor, h_op: torch.Tensor, horizon_k: int) -> torch.Tensor:
        """v0_k: (S, 2, 768), h_op: (S, 1536) -> pred_dv: (S, 2, 768)."""
        S = v0_k.shape[0]
        hv = self.v0_enc(v0_k.reshape(S, -1))
        hz = self.z_enc(h_op) + self.horizon_emb.weight[horizon_k].unsqueeze(0)
        return self.fwd_mlp(torch.cat([hv, hz], dim=-1)).reshape(S, 2, EMBED_DIM)


def compute_causal_prefix_summary(
    z_op_loc: torch.Tensor, seg_b: torch.Tensor, seg_m: torch.Tensor, gap: int = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `stop_grad(mean_{t <= m - 2} z_op_loc(i, t).flatten(-2))` across all 4 slots (1536-D)."""
    with torch.no_grad():
        B, M = z_op_loc.shape[:2]
        flat = z_op_loc.detach().float().reshape(B, M, -1)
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
    traj_enc: AntiCausalTrajectoryEncoder,
    device: torch.device,
    *,
    g_phi: Optional[GuillotineProjector] = None,
) -> Dict[str, Any]:
    """Validation X-Ray & eRank on exported `1536-D z_op` (and projected `256-D p` when `g_phi` is provided)."""
    local_enc.eval()
    traj_enc.eval()
    if g_phi is not None:
        g_phi.eval()

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")

    val_idx = [i for i, e in enumerate(eps) if e["fold"] == "val"]
    test_idx = [i for i, e in enumerate(eps) if e["fold"] == "test"]
    phases = (("pick", 0.20), ("trans", 0.52), ("place", 0.78))

    def _parse_ab(t: str) -> Tuple[str, str]:
        a, b = t.split("_and_place_it_")
        return a.replace("pick_up_the_black_bowl_", ""), b

    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)

    def _encode_fold(idxs: List[int]) -> Tuple[Dict[str, torch.Tensor], List[str], List[str]]:
        ph = {pn: [] for pn, _ in phases}
        a_l, b_l = [], []
        for eidx in idxs:
            a_s, b_s = _parse_ab(eps[eidx]["task"])
            a_l.append(a_s)
            b_l.append(b_s)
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
                z_op_out = traj_enc.forward_op(b_loc[:, :, :OP_DIM].unsqueeze(0)).squeeze(0)
            z_op_flat = z_op_out.float().reshape(M, -1).cpu()
            for pn, frac in phases:
                m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
                ph[pn].append(z_op_flat[m_idx])
        return {pn: torch.stack(ph[pn], dim=0) for pn, _ in phases}, a_l, b_l

    v_full, va, vb = _encode_fold(val_idx)
    t_full, ta, tb = _encode_fold(test_idx)

    def _xray_for(V_dict: Dict[str, torch.Tensor], T_dict: Dict[str, torch.Tensor]) -> Dict[str, float]:
        out_x: Dict[str, float] = {}
        for pn, _ in phases:
            vz = F.normalize(V_dict[pn].to(device), dim=-1, eps=1e-6)
            tz = F.normalize(T_dict[pn].to(device), dim=-1, eps=1e-6)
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

    out: Dict[str, Any] = _xray_for(v_full, t_full)
    if g_phi is not None:
        v_proj = {pn: g_phi(v_full[pn].to(device)).cpu() for pn, _ in phases}
        t_proj = {pn: g_phi(t_full[pn].to(device)).cpu() for pn, _ in phases}
        out["proj_p"] = _xray_for(v_proj, t_proj)
    return out


def _build_local_encoder(
    init_ckpt: Path, expected_base: str, device: torch.device
) -> Tuple[LocalBehaviorEncoder, Dict[str, Any]]:
    pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    meta: Dict[str, Any] = {"resolved_path": str(init_ckpt.resolve()), "expected_base": expected_base}
    if expected_base == "rel_reuse_v2" and "ctrl_singlevid_ci" in str(init_ckpt):
        cfg = pl.get("config", {})
        orig_init = str(cfg.get("init_ckpt", ""))
        assert orig_init.endswith("rel_reuse_v2/seed_42/last_ema.pt"), (
            f"Unexpected init_ckpt inside fallback checkpoint: {orig_init}"
        )
        assert not bool(cfg.get("enable_top_lora", False)), (
            "Fallback checkpoint must have frozen local_encoder (no LoRA)"
        )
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


def run_e46_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E46 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)

    if args.arm == "singlevid_relbase_w4":
        default_base = "rel_reuse_v2"
        use_reuse = False
    elif args.arm == "guillotine_relbase_w4":
        default_base = "rel_reuse_v2"
        use_reuse = True
    elif args.arm == "guillotine_e34d_w4":
        default_base = "e34_d"
        use_reuse = True
    else:
        raise ValueError(f"Unknown E46 arm: {args.arm}")

    W = int(args.lookahead_window)
    H = min(int(args.num_horizons), W + 1)

    init_ckpt = Path(args.init_ckpt) if args.init_ckpt is not None else resolve_local_base_ckpt(default_base)
    local_enc, local_meta = _build_local_encoder(init_ckpt, default_base, device)

    bank_chain = PrecomputedWholeVidBank(
        "chain",
        0,
        0,
        E5_CACHE_DIR / "episodes.json",
        E9_DENSE_CACHE_DIR / "frame_features.npy",
        E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        E9_DENSE_CACHE_DIR / "ep_lengths.npy",
        local_enc,
        device,
        lookahead_window=W,
        num_horizons=H,
    )
    bank_combo = PrecomputedWholeVidBank(
        "combination",
        1,
        100_000,
        E30_COMBO_CACHE_DIR / "episodes.json",
        E30_COMBO_CACHE_DIR / "frame_features.npy",
        E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        E30_COMBO_CACHE_DIR / "ep_lengths.npy",
        local_enc,
        device,
        lookahead_window=W,
        num_horizons=H,
    )
    bank_rlb = PrecomputedWholeVidBank(
        "rlbench",
        2,
        200_000,
        RLBENCH_TRAIN1800_DIR / "episodes.json",
        RLBENCH_TRAIN1800_DIR / "frame_features.npy",
        RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
        local_enc,
        device,
        lookahead_window=W,
        num_horizons=H,
    )
    banks = [bank_chain, bank_combo, bank_rlb]

    traj_enc = AntiCausalTrajectoryEncoder(
        d_model=args.d_model,
        num_layers=args.num_layers,
        nhead=8,
        ffn_dim=args.d_model * 3,
        lookahead_window=W,
        dropout=0.1,
    ).to(device)

    z_op_dim = 4 * OP_DIM
    heads = E46PretrainHeads(
        z_op_dim=z_op_dim,
        proj_dim=256,
        num_horizons=H,
        use_guillotine=use_reuse,
    ).to(device)
    queue = E46SegmentQueue(args.queue_size, 256, z_op_dim, W, device) if use_reuse else None

    traj_params = list(traj_enc.parameters())
    head_params = list(heads.parameters())
    g_phi_params = list(heads.g_phi.parameters()) if heads.g_phi is not None else []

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
    ema_g = (
        EMAModel(
            g_phi_params,
            decay=args.ema_decay,
            min_decay=0.0,
            update_after_step=0,
            use_ema_warmup=False,
            inv_gamma=1.0,
            power=0.75,
            foreach=True,
        ).to(device)
        if g_phi_params
        else None
    )

    config: Dict[str, Any] = {
        "experiment": "e46_guillotine",
        "arm": args.arm,
        "run_tag": args.run_tag,
        "local_base": local_meta,
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "traj_encoder_config": traj_enc.config_dict(),
        "traj_encoder_params": sum(p.numel() for p in traj_params),
        "local_encoder_params": sum(p.numel() for p in local_enc.parameters()),
        "guillotine_projector_params_discarded_at_export": sum(p.numel() for p in g_phi_params),
        "lookahead_window": W,
        "num_horizons": H,
        "use_reuse": use_reuse,
        "direct_zop_infonce": False,
        "prefix_orth_mode": "full_4slot_unconditional_param_free_centered_cos2",
        "lambda_prefix": float(args.lambda_prefix),
        "lambda_anchor": float(args.lambda_anchor),
        "lambda_reuse": float(args.lambda_reuse) if use_reuse else 0.0,
        "lambda_stitch_fwd": float(args.lambda_stitch_fwd) if use_reuse else 0.0,
        "lambda_stitch_nce": float(args.lambda_stitch_nce) if use_reuse else 0.0,
        "lambda_rel_nce": float(args.lambda_rel_nce) if use_reuse else 0.0,
        "lambda_orth": float(args.lambda_orth),
        "lambda_mean": float(args.lambda_mean),
        "lambda_cov": float(args.lambda_cov),
        "eps_per_ds": int(args.eps_per_ds),
        "segs_per_ep": int(args.segs_per_ep),
        "queue_size": int(args.queue_size) if use_reuse else 0,
        "top_k_donors": int(args.top_k_donors) if use_reuse else 0,
        "total_steps": total_steps,
        "lr": float(args.lr),
        "seed": int(args.seed),
    }
    atomic_write_json(config, run_dir / "config.json")

    diag0 = eval_val_diagnostics(local_enc, traj_enc, device, g_phi=heads.g_phi)
    proj_str0 = (
        f" | Proj-p: T->B={diag0['proj_p']['trans_b_at1']}%(@5={diag0['proj_p']['trans_b_at5']}%,Alk={diag0['proj_p']['trans_a_leak']}%)"
        if "proj_p" in diag0
        else ""
    )
    print(
        f"[E46:{args.run_tag} arm={args.arm}] params={config['traj_encoder_params']:,} "
        f"(g_phi={config['guillotine_projector_params_discarded_at_export']:,} discarded) W={W} H={H} | INIT: "
        f"Pick={diag0['pick_a_at1']}% T->B={diag0['trans_b_at1']}%(@5={diag0['trans_b_at5']}%,Alk={diag0['trans_a_leak']}%) "
        f"P->B={diag0['place_b_at1']}% eRk={diag0['erank_pooled']}{proj_str0}",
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

    rngs = [np.random.default_rng(args.seed + 8600 + i) for i in range(3)]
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
        "anc",
        "u_mean",
        "u_pos",
        "tot",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0

    for step in range(1, total_steps + 1):
        traj_enc.train()
        heads.train()
        optimizer.zero_grad(set_to_none=True)

        parts = [
            b.sample_whole_episodes(args.eps_per_ds, r, segs_per_ep=args.segs_per_ep)
            for b, r in zip(banks, rngs)
        ]

        h_seg_list, b_loc_seg_list = [], []
        z_past_list, has_past_list = [], []

        for pt in parts:
            z_op_ep = pt["b_loc_ep"][:, :, :, :OP_DIM]
            z_ctx_ep = pt["b_loc_ep"][:, :, :, OP_DIM:]
            with amp_ctx:
                z_op_out = traj_enc.forward_op(z_op_ep, pad_mask=pt["pad_ep"])
            h_ep = torch.cat([z_op_out, z_ctx_ep], dim=-1)

            sb, sm = pt["seg_b"], pt["seg_m"]
            h_seg_list.append(h_ep[sb, sm])
            b_loc_seg_list.append(pt["b_loc_ep"][sb, sm])

            # Full-4-slot causal prefix summary `z_past(i, m) = stop_grad(mean_{t <= m - 2} z_op_loc(i, t))`
            zp, hp = compute_causal_prefix_summary(z_op_ep, sb, sm, gap=2)
            z_past_list.append(zp)
            has_past_list.append(hp)

        h_seg = torch.cat(h_seg_list, dim=0)            # (S, 4, 768)
        b_loc_seg = torch.cat(b_loc_seg_list, dim=0)    # (S, 4, 768)
        z_past = torch.cat(z_past_list, dim=0)          # (S, 1536)
        has_past = torch.cat(has_past_list, dim=0)      # (S,)
        b_loc_win = torch.cat([p["b_loc_win"] for p in parts], dim=0)
        z_op_win = b_loc_win[:, :, :, :OP_DIM].contiguous()
        win_valid = torch.cat([p["win_valid"] for p in parts], dim=0)
        v0_win = torch.cat([p["v0_win"] for p in parts], dim=0)
        dv_win = torch.cat([p["dv_win"] for p in parts], dim=0)
        ep_ids = torch.cat([p["ep_ids"] for p in parts], dim=0)
        ds_ids = torch.cat([p["ds_ids"] for p in parts], dim=0)

        S = h_seg.shape[0]
        h_op = h_seg[:, :, :OP_DIM]                     # (S, 4, 384)
        h_ctx = h_seg[:, :, OP_DIM:]
        h_op_f = h_op.float().reshape(S, z_op_dim)      # (S, 1536)
        warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

        # 1. Clean Intra-Demo Multi-Horizon Forward Dynamics (`k=0..H-1`, all 4 slots, FP32 loss)
        l_fwd = h_op_f.new_zeros(())
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                pred_k = heads.predict_horizon_dv(v0_win[:, k_h], h_op_f, k_h)
                mse_k = (pred_k.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                vm_k = win_valid[:, k_h].float()
                l_fwd = l_fwd + hw * ((mse_k * vm_k).sum() / vm_k.sum().clamp_min(1e-4))

        # Anchor preservation + anti-collapse geometry (FP32)
        l_anc = F.mse_loss(h_op.float(), b_loc_seg[:, :, :OP_DIM].float())
        l_mean, _ = compute_per_domain_mean_centering_loss(h_op, ds_ids)
        l_cov = compute_vicreg_cov_loss(h_op)
        l_orth = compute_op_ctx_orth_loss(h_op, h_ctx)

        # 2. Full-4-Slot Unconditional Within-Video Prefix Orthogonality (`m >= 2`, parameter-free)
        hp_sum = has_past.sum().clamp_min(1.0)
        h_op_mean = (h_op_f * has_past.unsqueeze(-1)).sum(dim=0, keepdim=True) / hp_sum
        h_op_c = (h_op_f - h_op_mean) * has_past.unsqueeze(-1)
        zp_mean = (z_past * has_past.unsqueeze(-1)).sum(dim=0, keepdim=True) / hp_sum
        zp_c = (z_past - zp_mean) * has_past.unsqueeze(-1)
        cos_pref = F.cosine_similarity(h_op_c, zp_c, dim=-1, eps=1e-6)
        l_pref = (has_past * cos_pref.square()).sum() / hp_sum

        l_reu = h_op_f.new_zeros(())
        l_st_fwd = h_op_f.new_zeros(())
        l_st_nce = h_op_f.new_zeros(())
        l_rel_nce = h_op_f.new_zeros(())
        u_mean_val = 0.0
        u_pos_val = 0.0
        p_cur_to_enq: Optional[torch.Tensor] = None

        if use_reuse:
            assert queue is not None and heads.g_phi is not None and heads.log_temp is not None
            # 3. Guillotine-Projected `Q=4096` Cross-Episode Bank Retrieval (`ep_j != ep_i`)
            p_cur = heads.g_phi(h_op_f)  # (S, 256), L2-normalized FP32
            p_cur_to_enq = p_cur
            temp = heads.log_temp.exp().clamp(0.05, 0.5)

            if queue.filled > 0:
                qf = queue.filled
                p_all = torch.cat([p_cur, queue.p[:qf]], dim=0)
                hop_all = torch.cat([h_op_f, queue.h_op[:qf].float()], dim=0)
                zwin_all = torch.cat([z_op_win, queue.z_op_win[:qf].float()], dim=0)
                wval_all = torch.cat([win_valid, queue.win_valid[:qf]], dim=0)
                ep_all = torch.cat([ep_ids, queue.ep_id[:qf]], dim=0)
            else:
                p_all, hop_all, zwin_all, wval_all, ep_all = p_cur, h_op_f, z_op_win, win_valid, ep_ids

            valid_ep = (ep_ids[:, None] != ep_all[None, :]) & (ep_all[None, :] >= 0)
            logits = ((p_cur @ p_all.T) / temp).masked_fill(~valid_ep, -1e4)
            k_eff = min(int(args.top_k_donors), int(valid_ep.sum(dim=-1).min().clamp_min(1).item()))
            top_v, top_i = torch.topk(logits, k=k_eff, dim=-1)
            w_k = torch.softmax(top_v, dim=-1)
            don_h = hop_all[top_i]  # (S, K, 1536)
            h_reuse = torch.einsum("sk,skd->sd", w_k, don_h)
            h_top1 = don_h[:, 0] + (h_reuse - h_reuse.detach())

            # Forward-dynamics donor reuse + asymmetric one-way utility `u_{i<-j}` strictly over `k >= 1`
            mse_t1_fut = torch.zeros(S, dtype=torch.float32, device=device)
            mse_null_fut = torch.zeros(S, dtype=torch.float32, device=device)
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
                    l_reu = (
                        l_reu
                        + hw * ((0.60 * ms + 0.40 * mt + 0.15 * mn) * vm_k).sum() / vm_k.sum().clamp_min(1e-4)
                    )
                    if k_h >= 1:
                        wv_f = win_valid[:, k_h].float()
                        mse_t1_fut = mse_t1_fut + hw * wv_f * mt.detach()
                        mse_null_fut = mse_null_fut + hw * wv_f * mn.detach()

            with torch.no_grad():
                u_oneway = torch.clamp((mse_null_fut - mse_t1_fut) / (mse_null_fut + 1e-8), 0.0, 1.0)
                u_mean_val = float(u_oneway.mean().item())
                u_pos_val = float((u_oneway > 0.05).float().mean().item())

            # 4. Asymmetric One-Way Stitched Forward Dynamics on Exported `z_op` (`L_st_fwd`)
            top1_idx = top_i[:, 0]
            don_zwin = zwin_all[top1_idx].detach()
            don_wval = wval_all[top1_idx].detach()
            seq_spliced = torch.cat([z_op_win[:, :1], don_zwin[:, 1:]], dim=1)
            pad_spliced = ~torch.cat([win_valid[:, :1], don_wval[:, 1:]], dim=1)
            with amp_ctx:
                h_sp_4 = traj_enc.forward_op(seq_spliced, pad_mask=pad_spliced)[:, 0].float()  # (S, 4, 384)
            h_sp_op = h_sp_4.reshape(S, z_op_dim)

            with amp_ctx:
                for k_h, hw in enumerate(h_weights):
                    p_sp = heads.predict_horizon_dv(v0_win[:, k_h], h_sp_op, k_h)
                    ms_sp = (p_sp.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    gw = u_oneway * win_valid[:, k_h].float()
                    l_st_fwd = l_st_fwd + hw * ((ms_sp * gw).sum() / gw.sum().clamp_min(1e-4))

            # 5. Guillotine Projector-ONLY Same-Dataset InfoNCE (EXCLUSIVELY on projected `p`, ZERO raw `z_op` InfoNCE!)
            p_sp = heads.g_phi(h_sp_op)
            with torch.no_grad():
                p_don = heads.g_phi(don_h[:, 0].detach())
            l_st_nce = same_dataset_infonce(p_sp, p_cur.detach(), ds_ids, u_oneway, temp=0.10)
            l_rel_nce = same_dataset_infonce(p_cur, p_don.detach(), ds_ids, u_oneway, temp=0.10)

        total_loss = (
            l_fwd
            + args.lambda_anchor * l_anc
            + args.lambda_mean * l_mean
            + args.lambda_cov * l_cov
            + args.lambda_orth * l_orth
            + warm * (args.lambda_prefix * l_pref)
        )
        if use_reuse:
            total_loss = total_loss + warm * (
                args.lambda_reuse * l_reu
                + args.lambda_stitch_fwd * l_st_fwd
                + args.lambda_stitch_nce * l_st_nce
                + args.lambda_rel_nce * l_rel_nce
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(traj_params + head_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(traj_params)
        if ema_g is not None:
            ema_g.step(g_phi_params)

        if use_reuse and queue is not None and p_cur_to_enq is not None:
            queue.enqueue(p_cur_to_enq, h_op_f, z_op_win, win_valid, ep_ids, ds_ids)

        acc["fwd"] += float(l_fwd.item())
        acc["reu"] += float(l_reu.item())
        acc["st_fwd"] += float(l_st_fwd.item())
        acc["st_nce"] += float(l_st_nce.item())
        acc["rel_nce"] += float(l_rel_nce.item())
        acc["pref"] += float(l_pref.item())
        acc["anc"] += float(l_anc.item())
        acc["u_mean"] += u_mean_val
        acc["u_pos"] += u_pos_val
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(traj_params)
            ema.copy_to(traj_params)
            if ema_g is not None:
                ema_g.store(g_phi_params)
                ema_g.copy_to(g_phi_params)

            diag = eval_val_diagnostics(local_enc, traj_enc, device, g_phi=heads.g_phi)
            if step == total_steps:
                # Exported encoder checkpoint: EXACT E42 interface & parameter count (`g_phi` discarded!)
                payload: Dict[str, Any] = {
                    "stage": f"e46_{args.run_tag}_s{args.seed}",
                    "step": step,
                    "local_encoder": {k: v.detach().cpu() for k, v in local_enc.state_dict().items()},
                    "traj_encoder": {k: v.detach().cpu() for k, v in traj_enc.state_dict().items()},
                    "traj_encoder_config": traj_enc.config_dict(),
                    "config": config,
                    "val_diag": diag,
                }
                atomic_torch_save(payload, run_dir / "last_ema.pt")

                # Save throwaway `g_phi` separately ONLY for offline audit of projected `p` donor retrieval
                if heads.g_phi is not None:
                    g_payload: Dict[str, Any] = {
                        "stage": f"e46_{args.run_tag}_g_phi_audit_only",
                        "step": step,
                        "in_dim": heads.g_phi.in_dim,
                        "hidden_dim": heads.g_phi.hidden_dim,
                        "out_dim": heads.g_phi.out_dim,
                        "g_phi": {k: v.detach().cpu() for k, v in heads.g_phi.state_dict().items()},
                    }
                    atomic_torch_save(g_payload, run_dir / "g_phi_audit.pt")

            if ema_g is not None:
                ema_g.restore(g_phi_params)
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

            proj_log = ""
            if "proj_p" in diag:
                pp = diag["proj_p"]
                proj_log = (
                    f" | Proj-p: T->B={pp['trans_b_at1']}%(@5={pp['trans_b_at5']}%,Alk={pp['trans_a_leak']}%) "
                    f"P->B={pp['place_b_at1']}% eRk={pp['erank_pooled']}"
                )
            print(
                f"[E46:{args.run_tag} {step:5d}/{total_steps}] "
                f"fwd={rec['train']['fwd']:.4f} stf={rec['train']['st_fwd']:.4f} "
                f"stn={rec['train']['st_nce']:.2f} rln={rec['train']['rel_nce']:.2f} "
                f"pref={rec['train']['pref']:.4f} anc={rec['train']['anc']:.4f} "
                f"u={rec['train']['u_mean']:.3f}({100*rec['train']['u_pos']:.0f}%) | "
                f"z_op: Pick={diag['pick_a_at1']}% T->B={diag['trans_b_at1']}%(@5={diag['trans_b_at5']}%,Alk={diag['trans_a_leak']}%) "
                f"P->B={diag['place_b_at1']}% eRk={diag['erank_pooled']}{proj_log} | {rec['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(f"[E46 Pretrain DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train:.1f}s", flush=True)
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arm",
        type=str,
        required=True,
        choices=("singlevid_relbase_w4", "guillotine_relbase_w4", "guillotine_e34d_w4"),
    )
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--lookahead-window", type=int, default=4)
    p.add_argument("--num-horizons", type=int, default=3)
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
    run_e46_pretraining(parse_args())
