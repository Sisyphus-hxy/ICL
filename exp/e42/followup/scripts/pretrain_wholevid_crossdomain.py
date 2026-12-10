#!/usr/bin/env python3
"""Experiment 3: Controlled 4-Way Cross-Domain / Cross-Simulator / Sim-to-Real+Cross-Gripper Donor Audit.

Uses the EXACT E42 `WholeVid` architecture (`LocalBehaviorEncoder` frozen `E34-D` + `AntiCausalTrajectoryEncoder`
`W=4, H=3`, 9.72M params), unified `z_op` subspace, `T_traj`, Forward-Dynamics Utility Gating (`u_top1`),
and identical 3-domain training budget (24 eps/domain/step x 4 segs/ep = 288 segs/step, 16K steps):
  - Domain 0 (`libero`):  LIBERO Sim-Panda (MuJoCo, Panda arm + Panda hand; 12 Chain + 12 Combo eps/step)
  - Domain 1 (`rlbench`): RLBench Sim-Panda (CoppeliaSim, Panda arm + Panda hand; 24 eps/step)
  - Domain 2 (`droid`):   DROID Real-Franka+Robotiq2F85 (Real-world 15Hz, Franka arm + Robotiq 2F-85; 24 eps/step)

Strictly controls candidate pool size `Q_cand = 2048`, donor count `K = 16`, data budget, and ALWAYS excludes
self-episode matches (`ep_j != ep_i`) across all 4 modes:
  1. `same_domain`:  2048 candidates strictly from query's own domain (`dom_j == dom_i`, `ep_j != ep_i`)
  2. `cross_domain`: 2048 candidates strictly from the OTHER 2 domains (1024 + 1024, `dom_j != dom_i`, `ep_j != ep_i`)
  3. `mixed_global`: 2048 candidates balanced across all 3 domains (683 + 683 + 682, `ep_j != ep_i`)
  4. `noreuse`:      exact matched WholeVid-NoReuse control on identical 3-domain data (zero cross-demo reuse)

At the end of pretraining, runs an exact 3x3 directional held-out validation audit across
(LIBERO val, RLBench val, DROID val) with fixed `Q_cand = 2048` donors per source domain!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path("/data2/huangxiangyun/project/icl/exp")
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9.stage1_local_model import LocalBehaviorEncoder
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e34 import E5_CACHE_DIR, E9_DENSE_CACHE_DIR, E30_COMBO_CACHE_DIR, OP_DIM
from e34.build_multidata_cache import RLBENCH_TRAIN1800_DIR
from e34.phase_c.calibrate_domain_mean import compute_per_domain_mean_centering_loss
from e42 import ENCODER_CKPTS
from e42.pretrain_rel_reuse_v3 import compute_op_ctx_orth_loss, compute_vicreg_cov_loss, same_dataset_infonce
from e42.pretrain_wholevid_reuse import (
    PrecomputedWholeVidBank,
    WholeVidPretrainHeads,
    eval_unseen_combo_xray,
)
from e42.wholevid_encoder import AntiCausalTrajectoryEncoder

DOMAIN_NAMES = ("libero", "rlbench", "droid")
E37_DROID_DIR = REPO_EXP / "e37/outputs/cache/droid_50k"
E30_RLBENCH_DIR = REPO_EXP / "e30/outputs/cache/rlbench"


class PrecomputedDroidWholeVidBank:
    """GPU-resident WholeVid bank for packed E37 DROID float16 CLIP features (`[exterior_1_left, wrist_left]`)."""

    def __init__(
        self,
        name: str,
        dataset_id: int,
        ep_id_offset: int,
        raw_feats_path: Path,
        shape_json_path: Path,
        offsets_npy: Path,
        lengths_npy: Path,
        local_encoder: LocalBehaviorEncoder,
        device: torch.device,
        max_episodes: int = 6000,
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

        sh = tuple(json.loads(shape_json_path.read_text())["shape"])
        ff = np.memmap(raw_feats_path, dtype=np.float16, mode="r", shape=sh)
        fo = np.load(offsets_npy, allow_pickle=False).astype(np.int64)
        el = np.load(lengths_npy, allow_pickle=False).astype(np.int32)

        n_use = min(int(max_episodes), len(el))
        # Evenly stride across the packed DROID pool for broad institution/scene diversity
        ep_sel_list = np.linspace(0, len(el) - 1, n_use, dtype=np.int64).tolist()

        a_ep_l, a_st_l, ep_off_l, ep_len_l = [], [], [], []
        cur = 0
        for ei in ep_sel_list:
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
                # Select [exterior_1_left (cam 0), wrist_left (cam 2)] to match LIBERO/RLBench [ext, wrist]
                clips_np = np.array(ff[flat_idx][:, [0, 2], :], dtype=np.float16).reshape(
                    e - s, LOCAL_WINDOW_LEN, 2, EMBED_DIM
                )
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
        print(
            f"[WholeVidBank:{name}] Precomputed {self.num_episodes} eps ({N:,} stride-16 anchors) "
            f"in {time.monotonic()-t0:.1f}s ({(b_loc_gpu.nbytes+v0_gpu.nbytes+vend_gpu.nbytes)/1e9:.2f} GB VRAM)",
            flush=True,
        )

    def sample_whole_episodes(
        self, batch_eps: int, rng: np.random.Generator, segs_per_ep: int = 4
    ) -> Dict[str, torch.Tensor]:
        return PrecomputedWholeVidBank.sample_whole_episodes(self, batch_eps, rng, segs_per_ep=segs_per_ep)


class PerDomainFIFOQueue:
    """Three separate fixed-size FIFO queues (one per domain) enabling exact `Q_cand` candidate budget control."""

    def __init__(self, n_domains: int, q_per_domain: int, proj_dim: int, z_op_dim: int, W: int, device: torch.device):
        self.D = int(n_domains)
        self.Qd = int(q_per_domain)
        self.k = [torch.zeros((self.Qd, proj_dim), dtype=torch.float32, device=device) for _ in range(self.D)]
        self.h_op = [torch.zeros((self.Qd, z_op_dim), dtype=torch.float16, device=device) for _ in range(self.D)]
        self.z_op_win = [
            torch.zeros((self.Qd, W + 1, NUM_BEHAVIOR_TOKENS, OP_DIM), dtype=torch.float16, device=device)
            for _ in range(self.D)
        ]
        self.ep_id = [torch.full((self.Qd,), -1, dtype=torch.long, device=device) for _ in range(self.D)]
        self.dom_id = [torch.full((self.Qd,), d, dtype=torch.long, device=device) for d in range(self.D)]
        self.ptr = [0 for _ in range(self.D)]
        self.filled = [0 for _ in range(self.D)]

    @torch.no_grad()
    def enqueue_domain(self, d: int, k, h_op, z_op_win, ep_id):
        B = k.shape[0]
        take = min(B, self.Qd)
        end = self.ptr[d] + take
        vals = (k[:take].detach().float(), h_op[:take].detach().half(), z_op_win[:take].detach().half(), ep_id[:take].detach())
        bufs = (self.k[d], self.h_op[d], self.z_op_win[d], self.ep_id[d])
        if end <= self.Qd:
            for buf, v in zip(bufs, vals):
                buf[self.ptr[d] : end] = v
        else:
            f = self.Qd - self.ptr[d]
            r = take - f
            for buf, v in zip(bufs, vals):
                buf[self.ptr[d] :] = v[:f]
                buf[:r] = v[f:]
        self.ptr[d] = (self.ptr[d] + take) % self.Qd
        self.filled[d] = min(self.Qd, self.filled[d] + take)

    def get_recent(self, d: int, n_take: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nf = min(self.filled[d], int(n_take))
        if nf == 0:
            return (
                self.k[d][:0],
                self.h_op[d][:0].float(),
                self.z_op_win[d][:0].float(),
                self.ep_id[d][:0],
                self.dom_id[d][:0],
            )
        if self.filled[d] < self.Qd:
            idx = torch.arange(self.filled[d] - nf, self.filled[d], device=self.k[d].device)
        else:
            idx = (torch.arange(self.ptr[d] - nf, self.ptr[d], device=self.k[d].device)) % self.Qd
        return (
            self.k[d][idx],
            self.h_op[d][idx].float(),
            self.z_op_win[d][idx].float(),
            self.ep_id[d][idx],
            self.dom_id[d][idx],
        )


def _concat_pool(slices: List[Tuple[torch.Tensor, ...]]) -> Tuple[torch.Tensor, ...]:
    return tuple(torch.cat([s[i] for s in slices], dim=0) for i in range(5))


@torch.no_grad()
def run_heldout_3x3_directional_audit(
    local_enc: LocalBehaviorEncoder,
    traj_enc: AntiCausalTrajectoryEncoder,
    heads: WholeVidPretrainHeads,
    device: torch.device,
    W: int,
    H: int,
    q_cand: int = 2048,
    top_k: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate exact 3x3 directional `(query_domain -> donor_domain)` transfer on held-out val episodes."""
    local_enc.eval()
    traj_enc.eval()
    heads.eval()
    rng = np.random.default_rng(seed + 999)
    h_weights = (0.45, 0.30, 0.25) if H == 3 else tuple(1.0 / H for _ in range(H))

    def load_val_anchors(dom: str, max_anchors: int = 2500) -> Dict[str, torch.Tensor]:
        clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
        ep_items: List[Tuple[int, np.ndarray, int, int, bool]] = []
        if dom == "libero":
            # Balanced Chain val + Combo val
            c_eps = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
            c_ff = np.load(E9_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
            c_fo = np.load(E9_DENSE_CACHE_DIR / "frame_offsets.npy")
            c_el = np.load(E9_DENSE_CACHE_DIR / "ep_lengths.npy")
            c_val = [i for i, e in enumerate(c_eps) if e["fold"] == "val"]
            rng.shuffle(c_val)
            for ei in c_val[:200]:
                ep_items.append((ei, c_ff, int(c_fo[ei]), int(c_el[ei]), False))

            m_eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
            m_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
            m_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
            m_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")
            m_val = [i for i, e in enumerate(m_eps) if e["fold"] == "val"]
            rng.shuffle(m_val)
            for ei in m_val[:200]:
                ep_items.append((100_000 + ei, m_ff, int(m_fo[ei]), int(m_el[ei]), False))
        elif dom == "rlbench":
            r_eps = json.loads((E30_RLBENCH_DIR / "episodes.json").read_text())
            r_ff = np.load(E30_RLBENCH_DIR / "frame_features.npy", mmap_mode="r")
            r_fo = np.load(E30_RLBENCH_DIR / "frame_offsets.npy")
            r_el = np.load(E30_RLBENCH_DIR / "ep_lengths.npy")
            r_val = [i for i, e in enumerate(r_eps) if e["fold"] in ("val", "test")]
            rng.shuffle(r_val)
            for ei in r_val[:400]:
                ep_items.append((200_000 + ei, r_ff, int(r_fo[ei]), int(r_el[ei]), False))
        else:
            d_sh = tuple(json.loads((E37_DROID_DIR / "val_shape.json").read_text())["shape"])
            d_ff = np.memmap(E37_DROID_DIR / "val_feats.raw", dtype=np.float16, mode="r", shape=d_sh)
            d_fo = np.load(E37_DROID_DIR / "val_offsets.npy")
            d_el = np.load(E37_DROID_DIR / "val_lengths.npy")
            d_val = list(range(len(d_el)))
            rng.shuffle(d_val)
            for ei in d_val[:350]:
                ep_items.append((300_000 + ei, d_ff, int(d_fo[ei]), int(d_el[ei]), True))

        h_ops, q_vecs, k_vecs, v0_wins, dv_wins, vm_wins, eids = [], [], [], [], [], [], []
        for eid, ff, off, T, is_droid in ep_items:
            sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
            M = len(sts)
            if M < H:
                continue
            fr = sts[:, None] + clip_offs[None, :]
            pad = fr >= T
            fr_s = np.minimum(fr, T - 1)
            raw = ff[(off + fr_s).reshape(-1)]
            if is_droid:
                raw = raw[:, [0, 2], :]
            clips_np = np.array(raw, dtype=np.float32).reshape(M, LOCAL_WINDOW_LEN, 2, EMBED_DIM)
            clips_t = torch.from_numpy(clips_np).to(device)
            pad_t = torch.from_numpy(pad).to(device)
            clips_t = clips_t.masked_fill(pad_t[:, :, None, None], 0.0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_loc = local_enc(clips_t, clip_pad_mask=pad_t)
                b_traj = traj_enc(b_loc.unsqueeze(0)).squeeze(0)
            h_op = b_traj[:, :, :OP_DIM].float().reshape(M, -1)
            qv = F.normalize(heads.q_proj(h_op), dim=-1, eps=1e-6)
            kv = F.normalize(heads.k_proj(h_op), dim=-1, eps=1e-6)
            v0 = clips_t[:, 0].float()
            last_idx = (~pad_t).sum(dim=1).clamp_min(1) - 1
            dv = clips_t[torch.arange(M, device=device), last_idx].float() - v0

            for m in range(M):
                v0_h = torch.zeros((H, 2, EMBED_DIM), device=device)
                dv_h = torch.zeros((H, 2, EMBED_DIM), device=device)
                vm_h = torch.zeros((H,), dtype=torch.bool, device=device)
                for k_h in range(H):
                    if m + k_h < M:
                        v0_h[k_h] = v0[m + k_h]
                        dv_h[k_h] = dv[m + k_h]
                        vm_h[k_h] = True
                h_ops.append(h_op[m].cpu())
                q_vecs.append(qv[m].cpu())
                k_vecs.append(kv[m].cpu())
                v0_wins.append(v0_h.cpu())
                dv_wins.append(dv_h.cpu())
                vm_wins.append(vm_h.cpu())
                eids.append(eid)
            if len(eids) >= max_anchors + 512:
                break

        N = len(eids)
        sel = rng.choice(N, size=min(max_anchors, N), replace=False)
        return {
            "h_op": torch.stack([h_ops[i] for i in sel]).to(device),
            "q": torch.stack([q_vecs[i] for i in sel]).to(device),
            "k": torch.stack([k_vecs[i] for i in sel]).to(device),
            "v0": torch.stack([v0_wins[i] for i in sel]).to(device),
            "dv": torch.stack([dv_wins[i] for i in sel]).to(device),
            "vm": torch.stack([vm_wins[i] for i in sel]).to(device),
            "eid": torch.tensor([eids[i] for i in sel], dtype=torch.long, device=device),
        }

    val_data = {d: load_val_anchors(d, max_anchors=q_cand) for d in DOMAIN_NAMES}
    temp = float(heads.log_temp.exp().clamp(0.05, 0.5).item())

    def eval_pair(qd: str, dd: str) -> Dict[str, float]:
        Q = val_data[qd]
        D = val_data[dd]
        S = len(Q["eid"])
        sim = (Q["q"] @ D["k"].T) / temp
        valid = Q["eid"][:, None] != D["eid"][None, :]
        sim = sim.masked_fill(~valid, -1e4)
        top_v, top_i = sim.topk(top_k, dim=-1)
        w = torch.softmax(top_v, dim=-1)
        don_h = D["h_op"][top_i]
        h_soft = torch.einsum("sk,skd->sd", w, don_h)
        h_t1 = don_h[:, 0]
        z_zero = torch.zeros_like(h_soft)

        mse_null = torch.zeros(S, device=device)
        mse_self = torch.zeros(S, device=device)
        mse_t1 = torch.zeros(S, device=device)
        mse_soft = torch.zeros(S, device=device)
        for k_h, hw in enumerate(h_weights):
            p_null = heads.predict_horizon_dv(Q["v0"][:, k_h], z_zero, k_h)
            p_self = heads.predict_horizon_dv(Q["v0"][:, k_h], Q["h_op"], k_h)
            p_t1 = heads.predict_horizon_dv(Q["v0"][:, k_h], h_t1, k_h)
            p_soft = heads.predict_horizon_dv(Q["v0"][:, k_h], h_soft, k_h)
            mse_null += hw * (p_null - Q["dv"][:, k_h]).square().mean(dim=(1, 2))
            mse_self += hw * (p_self - Q["dv"][:, k_h]).square().mean(dim=(1, 2))
            mse_t1 += hw * (p_t1 - Q["dv"][:, k_h]).square().mean(dim=(1, 2))
            mse_soft += hw * (p_soft - Q["dv"][:, k_h]).square().mean(dim=(1, 2))

        u_self = torch.clamp((mse_null - mse_self) / mse_null.clamp_min(1e-4), 0.0, 1.0)
        u_t1 = torch.clamp((mse_null - mse_t1) / mse_null.clamp_min(1e-4), 0.0, 1.0)
        u_soft = torch.clamp((mse_null - mse_soft) / mse_null.clamp_min(1e-4), 0.0, 1.0)
        raw_gain_t1 = (mse_null - mse_t1) / mse_null.clamp_min(1e-4)
        raw_gain_soft = (mse_null - mse_soft) / mse_null.clamp_min(1e-4)
        return {
            "n_queries": int(S),
            "n_candidates": int(len(D["eid"])),
            "mse_null": round(float(mse_null.mean().item()), 5),
            "mse_self": round(float(mse_self.mean().item()), 5),
            "mse_top1": round(float(mse_t1.mean().item()), 5),
            "mse_soft16": round(float(mse_soft.mean().item()), 5),
            "u_self_mean": round(float(u_self.mean().item()), 4),
            "u_top1_mean": round(float(u_t1.mean().item()), 4),
            "u_soft16_mean": round(float(u_soft.mean().item()), 4),
            "raw_gain_top1_pct": round(float(raw_gain_t1.mean().item()) * 100.0, 2),
            "raw_gain_soft16_pct": round(float(raw_gain_soft.mean().item()) * 100.0, 2),
            "eff_reuse_rate_top1_gt005_pct": round(float((u_t1 > 0.05).float().mean().item()) * 100.0, 2),
            "eff_reuse_rate_soft16_gt005_pct": round(float((u_soft > 0.05).float().mean().item()) * 100.0, 2),
            "mean_top1_cos": round(float((Q["q"] * D["k"][top_i[:, 0]]).sum(dim=-1).mean().item()), 4),
        }

    matrix: Dict[str, Dict[str, Any]] = {}
    for qd in DOMAIN_NAMES:
        matrix[qd] = {}
        for dd in DOMAIN_NAMES:
            matrix[qd][dd] = eval_pair(qd, dd)

    asymmetry = {}
    for a, b in (("libero", "rlbench"), ("libero", "droid"), ("rlbench", "droid")):
        u_ab = matrix[a][b]["u_soft16_mean"]
        u_ba = matrix[b][a]["u_soft16_mean"]
        asymmetry[f"{a}_vs_{b}"] = {
            f"u_{a}_from_{b}": u_ab,
            f"u_{b}_from_{a}": u_ba,
            "diff_ab_minus_ba": round(u_ab - u_ba, 4),
            f"eff_rate_{a}_from_{b}_pct": matrix[a][b]["eff_reuse_rate_soft16_gt005_pct"],
            f"eff_rate_{b}_from_{a}_pct": matrix[b][a]["eff_reuse_rate_soft16_gt005_pct"],
        }

    # Mixed balanced pool (`683 + 683 + 682 = 2048`) donor selection shares per query domain
    n_each = (683, 683, 682)
    mix_k = torch.cat([val_data[d]["k"][:n] for d, n in zip(DOMAIN_NAMES, n_each)], dim=0)
    mix_eid = torch.cat([val_data[d]["eid"][:n] for d, n in zip(DOMAIN_NAMES, n_each)], dim=0)
    mix_dom = torch.cat(
        [torch.full((n,), di, dtype=torch.long, device=device) for di, n in enumerate(n_each)], dim=0
    )
    mixed_sel: Dict[str, Dict[str, float]] = {}
    for qd in DOMAIN_NAMES:
        Q = val_data[qd]
        sim = (Q["q"] @ mix_k.T) / temp
        sim = sim.masked_fill(Q["eid"][:, None] == mix_eid[None, :], -1e4)
        t1_dom = mix_dom[sim.argmax(dim=-1)]
        t16_dom = mix_dom[sim.topk(top_k, dim=-1).indices]
        mixed_sel[qd] = {
            f"top1_from_{DOMAIN_NAMES[di]}_pct": round(float((t1_dom == di).float().mean().item()) * 100.0, 2)
            for di in range(3)
        }
        for di in range(3):
            mixed_sel[qd][f"top16_from_{DOMAIN_NAMES[di]}_pct"] = round(
                float((t16_dom == di).float().mean().item()) * 100.0, 2
            )

    return {
        "directional_matrix_query_from_donor": matrix,
        "directional_asymmetry": asymmetry,
        "mixed_balanced_pool_selection": mixed_sel,
    }


def run_crossdomain_pretraining(args: argparse.Namespace) -> Path:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "cross_domain_audit.json").is_file():
        print(f"[CrossDomain WholeVid] Skipping completed run: {run_dir}", flush=True)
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

    W = int(args.lookahead_window)
    H = min(int(args.num_horizons), W + 1)

    # Domain 0: LIBERO (Chain + Combination), Domain 1: RLBench, Domain 2: DROID
    bank_chain = PrecomputedWholeVidBank(
        "libero_chain", 0, 0, E5_CACHE_DIR / "episodes.json",
        E9_DENSE_CACHE_DIR / "frame_features.npy", E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        E9_DENSE_CACHE_DIR / "ep_lengths.npy", local_enc, device, lookahead_window=W, num_horizons=H,
    )
    bank_combo = PrecomputedWholeVidBank(
        "libero_combo", 0, 100_000, E30_COMBO_CACHE_DIR / "episodes.json",
        E30_COMBO_CACHE_DIR / "frame_features.npy", E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        E30_COMBO_CACHE_DIR / "ep_lengths.npy", local_enc, device, lookahead_window=W, num_horizons=H,
    )
    bank_rlb = PrecomputedWholeVidBank(
        "rlbench", 1, 200_000, RLBENCH_TRAIN1800_DIR / "episodes.json",
        RLBENCH_TRAIN1800_DIR / "frame_features.npy", RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        RLBENCH_TRAIN1800_DIR / "ep_lengths.npy", local_enc, device, lookahead_window=W, num_horizons=H,
    )
    bank_droid = PrecomputedDroidWholeVidBank(
        "droid", 2, 300_000,
        E37_DROID_DIR / "train_feats.raw", E37_DROID_DIR / "train_shape.json",
        E37_DROID_DIR / "train_offsets.npy", E37_DROID_DIR / "train_lengths.npy",
        local_enc, device, max_episodes=args.droid_max_eps, lookahead_window=W, num_horizons=H,
    )

    traj_enc = AntiCausalTrajectoryEncoder(
        d_model=args.d_model, num_layers=args.num_layers, nhead=8,
        ffn_dim=args.d_model * 3, lookahead_window=W, dropout=0.1,
    ).to(device)
    heads = WholeVidPretrainHeads(z_op_dim=4 * OP_DIM, proj_dim=256, num_horizons=H).to(device)
    queue = PerDomainFIFOQueue(3, args.q_cand, 256, 4 * OP_DIM, W, device)

    traj_params = list(traj_enc.parameters())
    head_params = list(heads.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": traj_params, "lr": args.lr}, {"params": head_params, "lr": args.lr * 2.0}],
        betas=(0.95, 0.999), weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        traj_params, decay=args.ema_decay, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    use_reuse = args.donor_mode != "noreuse"
    config: Dict[str, Any] = {
        "experiment": "e42_followup_cross_domain_audit",
        "donor_mode": args.donor_mode,
        "domains": list(DOMAIN_NAMES),
        "init_ckpt": str(init_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "traj_encoder_config": traj_enc.config_dict(),
        "num_horizons": H,
        "eps_per_domain": int(args.eps_per_domain),
        "segs_per_ep": int(args.segs_per_ep),
        "q_cand_controlled": int(args.q_cand),
        "top_k_donors": int(args.top_k_donors),
        "droid_max_eps": int(args.droid_max_eps),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "seed": int(args.seed),
    }
    atomic_write_json(config, run_dir / "config.json")

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )
    rng_ch = np.random.default_rng(args.seed + 5100)
    rng_co = np.random.default_rng(args.seed + 5101)
    rng_rl = np.random.default_rng(args.seed + 5102)
    rng_dr = np.random.default_rng(args.seed + 5103)

    h_weights = (0.45, 0.30, 0.25) if H == 3 else (0.32, 0.24, 0.18, 0.14, 0.12)
    z_op_dim = 4 * OP_DIM
    ep_half = args.eps_per_domain // 2
    history: List[Dict[str, Any]] = []
    t_train = time.monotonic()
    wt0 = time.monotonic()
    acc = {"fwd": 0.0, "reu": 0.0, "st_fwd": 0.0, "util_pos": 0.0, "u_mean": 0.0, "tot": 0.0}
    dom_util_acc = np.zeros(3, dtype=np.float64)
    dom_eff_acc = np.zeros(3, dtype=np.float64)
    sel_mat = np.zeros((3, 3), dtype=np.int64)
    acc_n = 0

    print(
        f"[CrossDomain:{args.donor_mode}] Ready in {time.monotonic()-t0:.1f}s | "
        f"W={W} H={H} Q_cand={args.q_cand} K={args.top_k_donors}",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        traj_enc.train()
        heads.train()
        optimizer.zero_grad(set_to_none=True)

        # Sample strictly balanced 24 eps/domain (12 Chain + 12 Combo = 24 LIBERO, 24 RLBench, 24 DROID)
        pt_ch = bank_chain.sample_whole_episodes(ep_half, rng_ch, segs_per_ep=args.segs_per_ep)
        pt_co = bank_combo.sample_whole_episodes(args.eps_per_domain - ep_half, rng_co, segs_per_ep=args.segs_per_ep)
        pt_rl = bank_rlb.sample_whole_episodes(args.eps_per_domain, rng_rl, segs_per_ep=args.segs_per_ep)
        pt_dr = bank_droid.sample_whole_episodes(args.eps_per_domain, rng_dr, segs_per_ep=args.segs_per_ep)
        parts = [pt_ch, pt_co, pt_rl, pt_dr]

        h_seg_list, b_loc_seg_list = [], []
        for pt in parts:
            with amp_ctx:
                h_ep = traj_enc(pt["b_loc_ep"], pad_mask=pt["pad_ep"])
            h_seg_list.append(h_ep[pt["seg_b"], pt["seg_m"]])
            b_loc_seg_list.append(pt["b_loc_ep"][pt["seg_b"], pt["seg_m"]])

        h_seg = torch.cat(h_seg_list, dim=0)
        b_loc_seg = torch.cat(b_loc_seg_list, dim=0)
        b_loc_win = torch.cat([p["b_loc_win"] for p in parts], dim=0)
        z_op_win = b_loc_win[:, :, :, :OP_DIM].contiguous()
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

        l_fwd = h_seg.new_zeros(())
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                pred_k = heads.predict_horizon_dv(v0_win[:, k_h], h_op_f, k_h)
                mse_k = (pred_k.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                vm_k = win_valid[:, k_h].float()
                l_fwd = l_fwd + hw * ((mse_k * vm_k).sum() / vm_k.sum().clamp_min(1.0))

        l_anc = F.mse_loss(h_op.float(), b_loc_seg[:, :, :OP_DIM].float())
        l_mean, _ = compute_per_domain_mean_centering_loss(h_op, ds_ids)
        l_cov = compute_vicreg_cov_loss(h_op)
        l_orth = compute_op_ctx_orth_loss(h_op, h_ctx)

        l_reu = h_seg.new_zeros(())
        l_st_fwd = h_seg.new_zeros(())
        l_st_nce = h_seg.new_zeros(())
        l_rel_nce = h_seg.new_zeros(())
        util_pos = 0.0
        u_mean = 0.0

        # Always compute q/k/null even in noreuse? No, keep noreuse exact, only compute heads in reuse (and train q/k/null in audit? Wait: in noreuse we still want heads trained to predict dv for audit, which l_fwd + null dropout handles? Wait: let's keep noreuse loss 100% identical to E42 noreuse, and for noreuse audit we evaluate using cosine similarity in raw h_op space or trained fwd probe!)
        if use_reuse:
            q_vec = F.normalize(heads.q_proj(h_op_f), dim=-1, eps=1e-6)
            k_cur = F.normalize(heads.k_proj(h_op_f), dim=-1, eps=1e-6)
            temp = heads.log_temp.exp().clamp(0.05, 0.5)

            # Retrieve per query domain from STRICTLY Q_cand-matched candidate pool!
            h_reuse = torch.empty_like(h_op_f)
            h_top1 = torch.empty_like(h_op_f)
            don_h_t1 = torch.empty_like(h_op_f)
            don_zwin_t1 = torch.empty_like(z_op_win)

            q_c = int(args.q_cand)
            has_queue = min(queue.filled) >= args.top_k_donors + 16
            for d in range(3):
                q_mask = ds_ids == d
                q_idx = torch.nonzero(q_mask, as_tuple=False).squeeze(-1)
                others = [o for o in range(3) if o != d]
                if not has_queue:
                    # Warmup first ~2 steps before queues fill: fallback to in-batch matching mode
                    if args.donor_mode == "same_domain":
                        pool_m = ds_ids == d
                    elif args.donor_mode == "cross_domain":
                        pool_m = ds_ids != d
                    else:
                        pool_m = torch.ones_like(ds_ids, dtype=torch.bool)
                    p_k, p_hop, p_zwin, p_ep, p_dom = (
                        k_cur[pool_m], h_op_f[pool_m], z_op_win[pool_m], ep_ids[pool_m], ds_ids[pool_m]
                    )
                else:
                    if args.donor_mode == "same_domain":
                        p_k, p_hop, p_zwin, p_ep, p_dom = queue.get_recent(d, q_c)
                    elif args.donor_mode == "cross_domain":
                        n1 = q_c // 2
                        n2 = q_c - n1
                        p_k, p_hop, p_zwin, p_ep, p_dom = _concat_pool(
                            [queue.get_recent(others[0], n1), queue.get_recent(others[1], n2)]
                        )
                    else:  # mixed_global: exact 1/3 + 1/3 + 1/3 = q_c!
                        n0 = q_c // 3
                        n1 = q_c // 3
                        n2 = q_c - n0 - n1
                        p_k, p_hop, p_zwin, p_ep, p_dom = _concat_pool(
                            [queue.get_recent(d, n0), queue.get_recent(others[0], n1), queue.get_recent(others[1], n2)]
                        )

                valid_ep = (ep_ids[q_idx, None] != p_ep[None, :]) & (p_ep[None, :] >= 0)
                logits = ((q_vec[q_idx] @ p_k.T) / temp).masked_fill(~valid_ep, -1e4)
                k_eff = min(int(args.top_k_donors), int(valid_ep.sum(dim=-1).min().clamp_min(1).item()))
                top_v, top_i = torch.topk(logits, k=k_eff, dim=-1)
                w_k = torch.softmax(top_v, dim=-1)
                don_h = p_hop[top_i]  # (Sd, K, z_op_dim)
                hr_d = torch.einsum("sk,skd->sd", w_k, don_h)
                h_reuse[q_idx] = hr_d
                h_top1[q_idx] = don_h[:, 0] + (hr_d - hr_d.detach())
                don_h_t1[q_idx] = don_h[:, 0].detach()
                don_zwin_t1[q_idx] = p_zwin[top_i[:, 0]].detach()

                t1_doms = p_dom[top_i[:, 0]].detach().cpu().numpy()
                for dd in range(3):
                    sel_mat[d, dd] += int((t1_doms == dd).sum())

            mse_reu_i = torch.zeros(S, device=device)
            mse_t1_i = torch.zeros(S, device=device)
            mse_null_i = torch.zeros(S, device=device)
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
                    mse_reu_i = mse_reu_i + hw * ms.detach()
                    mse_t1_i = mse_t1_i + hw * mt.detach()
                    mse_null_i = mse_null_i + hw * mn.detach()

            with torch.no_grad():
                u_top1 = torch.clamp((mse_null_i - mse_t1_i) / mse_null_i.clamp_min(1e-4), 0.0, 1.0)
                util_pos = float((u_top1 > 0.05).float().mean().item())
                u_mean = float(u_top1.mean().item())
                for d in range(3):
                    dm = ds_ids == d
                    dom_util_acc[d] += float(u_top1[dm].mean().item())
                    dom_eff_acc[d] += float((u_top1[dm] > 0.05).float().mean().item())

            seq_spliced = torch.cat([z_op_win[:, :1], don_zwin_t1[:, 1:]], dim=1)
            with amp_ctx:
                h_sp_op = traj_enc.forward_op(seq_spliced)[:, 0].float().reshape(S, z_op_dim)
                for k_h, hw in enumerate(h_weights):
                    p_sp = heads.predict_horizon_dv(v0_win[:, k_h], h_sp_op, k_h)
                    ms_sp = (p_sp.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    gw = u_top1 * win_valid[:, k_h].float()
                    l_st_fwd = l_st_fwd + hw * ((ms_sp * gw).sum() / gw.sum().clamp_min(1e-4))

            l_st_nce = same_dataset_infonce(heads.g_op(h_sp_op), heads.g_op(h_op_f.detach()), ds_ids, u_top1, temp=0.10)
            l_rel_nce = (
                same_dataset_infonce(heads.g_op(h_op_f), heads.g_op(don_h_t1), ds_ids, u_top1, temp=0.10)
                + 0.35 * same_dataset_infonce(h_op_f, don_h_t1, ds_ids, u_top1, temp=0.12)
            )

        total_loss = (
            l_fwd
            + args.lambda_anchor * l_anc
            + args.lambda_mean * l_mean
            + args.lambda_cov * l_cov
            + args.lambda_orth * l_orth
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

        if use_reuse:
            for d in range(3):
                dm = ds_ids == d
                queue.enqueue_domain(d, k_cur[dm], h_op_f[dm], z_op_win[dm], ep_ids[dm])

        acc["fwd"] += float(l_fwd.item())
        acc["reu"] += float(l_reu.item())
        acc["st_fwd"] += float(l_st_fwd.item())
        acc["util_pos"] += util_pos
        acc["u_mean"] += u_mean
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(traj_params)
            ema.copy_to(traj_params)
            xr = eval_unseen_combo_xray(local_enc, traj_enc, device)
            if step == total_steps:
                payload = {
                    "stage": f"e42_followup_cd_{args.donor_mode}_s{args.seed}",
                    "step": step,
                    "local_encoder": {k: v.detach().cpu() for k, v in local_enc.state_dict().items()},
                    "traj_encoder": {k: v.detach().cpu() for k, v in traj_enc.state_dict().items()},
                    "traj_encoder_config": traj_enc.config_dict(),
                    "config": config,
                    "unseen_combo_xray": xr,
                }
                atomic_torch_save(payload, run_dir / "last_ema.pt")

                if use_reuse:
                    audit = run_heldout_3x3_directional_audit(
                        local_enc, traj_enc, heads, device, W=W, H=H, q_cand=args.q_cand, top_k=args.top_k_donors, seed=args.seed
                    )
                else:
                    audit = {"note": "noreuse mode — no routing heads trained; see mixed_global / cross_domain / same_domain audits"}
                audit["train_donor_selection_counts"] = {
                    DOMAIN_NAMES[i]: {DOMAIN_NAMES[j]: int(sel_mat[i, j]) for j in range(3)} for i in range(3)
                }
                atomic_write_json(audit, run_dir / "cross_domain_audit.json")
            ema.restore(traj_params)

            d_n = max(acc_n, 1)
            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train, 1),
                "train": {k: round(v / d_n, 5) for k, v in acc.items()},
                "per_domain_u_top1": {DOMAIN_NAMES[i]: round(float(dom_util_acc[i] / d_n), 4) for i in range(3)},
                "per_domain_eff_reuse_pct": {DOMAIN_NAMES[i]: round(float(100.0 * dom_eff_acc[i] / d_n), 2) for i in range(3)},
                "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                "xray": xr,
            }
            history.append(rec)
            atomic_write_json({"config": config, "history": history}, run_dir / "metrics.json")
            print(
                f"[CrossDomain:{args.donor_mode} {step:5d}/{total_steps}] "
                f"fwd={rec['train']['fwd']:.4f} reu={rec['train']['reu']:.4f} "
                f"u={rec['train']['u_mean']:.3f} eff={100*rec['train']['util_pos']:.1f}% | "
                f"dom_u=({rec['per_domain_u_top1']['libero']:.3f}/{rec['per_domain_u_top1']['rlbench']:.3f}/{rec['per_domain_u_top1']['droid']:.3f}) | "
                f"X-ray Trans->B@1={xr['trans_b_at1']}%(@5={xr['trans_b_at5']}%,Alk={xr['trans_a_leak']}%) | "
                f"{rec['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            dom_util_acc[:] = 0.0
            dom_eff_acc[:] = 0.0
            acc_n = 0

    print(f"[CrossDomain:{args.donor_mode} DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train:.1f}s", flush=True)
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donor-mode", type=str, required=True, choices=("same_domain", "cross_domain", "mixed_global", "noreuse"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=ENCODER_CKPTS["e34_d"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--lookahead-window", type=int, default=4)
    p.add_argument("--num-horizons", type=int, default=3)
    p.add_argument("--eps-per-domain", type=int, default=24)
    p.add_argument("--segs-per-ep", type=int, default=4)
    p.add_argument("--q-cand", type=int, default=2048)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--droid-max-eps", type=int, default=6000)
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
    run_crossdomain_pretraining(parse_args())
