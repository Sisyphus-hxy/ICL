#!/usr/bin/env python3
"""E42 Whole-Video Pretraining: `WholeVid-RelReuse` vs matched `WholeVid-NoReuse` Control.

100% Unlabeled 3-Dataset Whole-Video Pretraining (Chain + Combination + RLBench = 21,885 eps;
ZERO actions, ZERO task labels, ZERO layout IDs, ZERO depth!).

Two Strictly Matched Modes (identical `LocalBehaviorEncoder + AntiCausalTrajectoryEncoder` arch,
identical params, identical data, identical 16K steps):
  - `--mode noreuse`  (`WholeVid-NoReuse` Control):
      Trains `AntiCausalTrajectoryEncoder` (`0 <= j - i <= W`, `W = 4` strides = +64 frames) with
      intra-demo 3-horizon dynamics (`m, m+1, m+2`) + domain mean centering + VICReg covariance.
      ZERO cross-demo communication!
  - `--mode relreuse` (`WholeVid-RelReuse` Ours):
      Adds TWO levels of Cross-Demo Whole-Video Communication over a `Q = 4,096` segment bank:
        1. Cross-Demo Segment Reuse (`L_seg_reuse`): retrieves Top-K cross-episode donor segments
           (`ep_j != ep_i`) and predicts query's 3-horizon dynamics (`m, m+1, m+2`) purely from
           reused donors.
        2. Cross-Demo Suffix Stitching (`L_stitch`): discovers unlabeled Outcome-Convergent
           cross-episode donors `(j*, n*)` (different start pose, converging future outcome),
           SPLICES donor `j*`'s future local trajectory `[b_loc[j*, n*+1..n*+W]]` onto query `i`'s
           current clip `b_loc[i, m]`, passes the stitched trajectory through `T_traj`, and trains
           both stitched 3-horizon dynamics AND Same-Dataset Cross-Demo InfoNCE!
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
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
    OP_DIM,
)
from e34.build_multidata_cache import RLBENCH_TRAIN1800_DIR
from e34.phase_c.calibrate_domain_mean import compute_per_domain_mean_centering_loss

from e42 import ENCODER_CKPTS, ensure_dirs
from e42.pretrain_rel_reuse_v3 import compute_op_ctx_orth_loss, compute_vicreg_cov_loss, same_dataset_infonce
from e42.wholevid_encoder import AntiCausalTrajectoryEncoder


class PrecomputedWholeVidBank:
    """GPU-resident bank of all train-only whole episodes pre-encoded into `(b_loc, v0, v_end)`."""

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

        # Precompute `b_loc` (N, 4, 768), `v0` (N, 2, 768), `v_end` (N, 2, 768) in fp16!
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
                fr = b_st[:, None] + clip_offs[None, :]  # (B, 16)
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
        # Pre-index valid `(ep_idx, seg_m)` for fast sampling
        self.ep_off_t = torch.from_numpy(self.ep_anchor_offsets).to(device)
        self.ep_len_t = torch.from_numpy(self.ep_anchor_lens.astype(np.int64)).to(device)
        print(
            f"[WholeVidBank:{name}] Precomputed {self.num_episodes} train eps ({N:,} stride-16 anchors) "
            f"in {time.monotonic()-t0:.1f}s ({(b_loc_gpu.nbytes+v0_gpu.nbytes+vend_gpu.nbytes)/1e9:.2f} GB VRAM)",
            flush=True,
        )

    def sample_whole_episodes(
        self, batch_eps: int, rng: np.random.Generator, segs_per_ep: int = 4
    ) -> Dict[str, torch.Tensor]:
        """Sample `batch_eps` whole episodes -> padded `(B, M_max, 4, 768)` + `segs_per_ep` target anchors."""
        dev = self.device
        ep_sel = rng.integers(0, self.num_episodes, size=batch_eps)
        lens = self.ep_anchor_lens[ep_sel]
        offs = self.ep_anchor_offsets[ep_sel]
        M_max = int(lens.max())

        m_grid = np.arange(M_max, dtype=np.int64)[None, :]  # (1, M_max)
        pad_np = m_grid >= lens[:, None]
        safe_m = np.minimum(m_grid, (lens - 1)[:, None])
        g_idx = torch.from_numpy(offs[:, None] + safe_m).to(dev)
        pad_t = torch.from_numpy(pad_np).to(dev)

        b_loc_ep = self.b_loc[g_idx].float()  # (B, M_max, 4, 768)
        b_loc_ep = b_loc_ep.masked_fill(pad_t[:, :, None, None], 0.0)

        # Sample `segs_per_ep` anchor indices `m` per episode for multi-horizon + cross-demo losses
        S = batch_eps * segs_per_ep
        b_idx = np.repeat(np.arange(batch_eps, dtype=np.int64), segs_per_ep)
        m_sel = np.empty(S, dtype=np.int64)
        for i in range(batch_eps):
            L = int(lens[i])
            m_sel[i * segs_per_ep : (i + 1) * segs_per_ep] = rng.integers(0, L, size=segs_per_ep)

        # Build lookahead indices `[m, m+1, ..., m+W]` clamped to episode end
        ep_L_s = lens[b_idx]
        ep_O_s = offs[b_idx]
        w_offs = np.arange(self.W + 1, dtype=np.int64)[None, :]  # (1, W+1)
        m_win = np.minimum(m_sel[:, None] + w_offs, (ep_L_s - 1)[:, None])  # (S, W+1)
        g_win = torch.from_numpy(ep_O_s[:, None] + m_win).to(dev)  # (S, W+1)
        win_valid = torch.from_numpy((m_sel[:, None] + w_offs) < ep_L_s[:, None]).to(dev)  # (S, W+1)

        v0_win = self.v0[g_win[:, : self.H]].float()       # (S, H, 2, 768) for k=0..H-1
        vend_win = self.v_end[g_win[:, : self.H]].float()  # (S, H, 2, 768)
        dv_win = vend_win - v0_win                         # (S, H, 2, 768)
        b_loc_win = self.b_loc[g_win].float()              # (S, W+1, 4, 768)

        # Normalized agentview (cam 0) start/end/+32 visual states for unlabeled outcome-convergence discovery
        v_st_c0 = F.normalize(v0_win[:, 0, 0, :], dim=-1, eps=1e-6)
        v_en_c0 = F.normalize(vend_win[:, 0, 0, :], dim=-1, eps=1e-6)
        v_f32_c0 = F.normalize(vend_win[:, 2, 0, :], dim=-1, eps=1e-6)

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
            "v_st_c0": v_st_c0,
            "v_en_c0": v_en_c0,
            "v_f32_c0": v_f32_c0,
            "ep_ids": ep_ids,
            "ds_ids": ds_ids,
        }


class WholeVidPretrainHeads(nn.Module):
    """Pretraining-only multi-horizon forward dynamics + routing + projector heads (discarded after pretrain)."""

    def __init__(self, z_op_dim: int = 4 * OP_DIM, proj_dim: int = 256, num_horizons: int = 3):
        super().__init__()
        # Shared-backbone multi-horizon forward predictor: `(v0_{m+k}, h_op[m], k) -> dv_{m+k}`
        self.v0_enc = nn.Sequential(nn.LayerNorm(2 * EMBED_DIM), nn.Linear(2 * EMBED_DIM, 512), nn.GELU())
        self.z_enc = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU())
        self.horizon_emb = nn.Embedding(int(num_horizons), 512)
        self.fwd_mlp = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Linear(1024, 2 * EMBED_DIM),
        )
        # Cross-episode routing keys/queries
        self.q_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU(), nn.Linear(512, proj_dim))
        self.k_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU(), nn.Linear(512, proj_dim))
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(0.07))))
        # Decoupled SimCLR-style relational projector
        self.g_op = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, 512), nn.GELU(), nn.Linear(512, proj_dim))

    def predict_horizon_dv(self, v0_k: torch.Tensor, h_op: torch.Tensor, horizon_k: int) -> torch.Tensor:
        """v0_k: (S, 2, 768), h_op: (S, 1536) -> pred_dv: (S, 2, 768)."""
        S = v0_k.shape[0]
        hv = self.v0_enc(v0_k.reshape(S, -1))
        hz = self.z_enc(h_op) + self.horizon_emb.weight[horizon_k].unsqueeze(0)
        return self.fwd_mlp(torch.cat([hv, hz], dim=-1)).reshape(S, 2, EMBED_DIM)


class WholeVidSegmentQueue:
    """FIFO cross-episode segment queue storing embodiment-agnostic `(k, h_op, z_op_loc_win[W+1], ep, ds)`."""

    def __init__(self, queue_size: int, proj_dim: int, z_op_dim: int, W: int, device: torch.device):
        self.Q = int(queue_size)
        self.k = torch.zeros((self.Q, proj_dim), dtype=torch.float32, device=device)
        self.h_op = torch.zeros((self.Q, z_op_dim), dtype=torch.float16, device=device)
        self.z_op_win = torch.zeros((self.Q, W + 1, NUM_BEHAVIOR_TOKENS, OP_DIM), dtype=torch.float16, device=device)
        self.ep_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ds_id = torch.full((self.Q,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, k, h_op, z_op_win, ep_id, ds_id):
        B = k.shape[0]
        take = min(B, self.Q)
        end = self.ptr + take
        vals = (
            k[:take].detach().float(),
            h_op[:take].detach().half(),
            z_op_win[:take].detach().half(),
            ep_id[:take].detach(),
            ds_id[:take].detach(),
        )
        bufs = (self.k, self.h_op, self.z_op_win, self.ep_id, self.ds_id)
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


@torch.no_grad()
def eval_unseen_combo_xray(
    local_enc: LocalBehaviorEncoder,
    traj_enc: AntiCausalTrajectoryEncoder,
    device: torch.device,
) -> Dict[str, float]:
    """Zero-shot Unseen-10 Combination X-ray diagnostic (`Pick->A`, `Trans->B`, `Place->B`, `A_leak`)."""
    local_enc.eval()
    traj_enc.eval()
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
        out_z = {pn: [] for pn, _ in phases}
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
                b_loc = local_enc(torch.from_numpy(clips).to(device), clip_pad_mask=torch.from_numpy(pad).to(device))
                b_traj = traj_enc(b_loc.unsqueeze(0)).squeeze(0)  # (M, 4, 768)
            z_op = F.normalize(b_traj[:, :, :OP_DIM].float().reshape(len(sts), -1), dim=-1).cpu()
            M = len(sts)
            for pn, frac in phases:
                m_idx = min(max(0, int(round(frac * (M - 1)))), M - 1)
                out_z[pn].append(z_op[m_idx])
        for pn, _ in phases:
            out_z[pn] = torch.stack(out_z[pn], dim=0)
        return out_z, a_l, b_l

    vz, va, vb = encode_fold("val")
    tz, ta, tb = encode_fold("test")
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
    return res


def run_wholevid_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E42 WholeVid] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    # Load frozen LocalBehaviorEncoder (`E34-D` base!)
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
        E9_DENSE_CACHE_DIR / "ep_lengths.npy", local_enc, device, lookahead_window=W, num_horizons=H,
    )
    bank_combo = PrecomputedWholeVidBank(
        "combination", 1, 100_000, E30_COMBO_CACHE_DIR / "episodes.json",
        E30_COMBO_CACHE_DIR / "frame_features.npy", E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        E30_COMBO_CACHE_DIR / "ep_lengths.npy", local_enc, device, lookahead_window=W, num_horizons=H,
    )
    bank_rlb = PrecomputedWholeVidBank(
        "rlbench", 2, 200_000, RLBENCH_TRAIN1800_DIR / "episodes.json",
        RLBENCH_TRAIN1800_DIR / "frame_features.npy", RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        RLBENCH_TRAIN1800_DIR / "ep_lengths.npy", local_enc, device, lookahead_window=W, num_horizons=H,
    )
    banks = [bank_chain, bank_combo, bank_rlb]

    traj_enc = AntiCausalTrajectoryEncoder(
        d_model=args.d_model, num_layers=args.num_layers, nhead=8,
        ffn_dim=args.d_model * 3, lookahead_window=W, dropout=0.1,
    ).to(device)
    heads = WholeVidPretrainHeads(z_op_dim=4 * OP_DIM, proj_dim=256, num_horizons=H).to(device)
    queue = WholeVidSegmentQueue(args.queue_size, 256, 4 * OP_DIM, W, device)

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

    use_reuse = args.mode == "relreuse"
    config: Dict[str, Any] = {
        "experiment": "e42_wholevid_reuse",
        "run_tag": args.run_tag,
        "mode": args.mode,
        "init_ckpt": str(init_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "traj_encoder_config": traj_enc.config_dict(),
        "traj_encoder_params": sum(p.numel() for p in traj_params),
        "local_encoder_params": sum(p.numel() for p in local_enc.parameters()),
        "eps_per_ds": int(args.eps_per_ds),
        "segs_per_ep": int(args.segs_per_ep),
        "queue_size": int(args.queue_size),
        "top_k_donors": int(args.top_k_donors),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "seed": int(args.seed),
    }
    atomic_write_json(config, run_dir / "config.json")

    xray0 = eval_unseen_combo_xray(local_enc, traj_enc, device)
    print(
        f"[E42 WholeVid:{args.run_tag} mode={args.mode}] Ready in {time.monotonic()-t0:.1f}s | "
        f"traj_params={config['traj_encoder_params']:,} W={W} | INIT X-ray: "
        f"Pick@1={xray0['pick_a_at1']}% Trans->B@1={xray0['trans_b_at1']}%(@5={xray0['trans_b_at5']}%,A_lk={xray0['trans_a_leak']}%) "
        f"Place->B@1={xray0['place_b_at1']}%(@5={xray0['place_b_at5']}%,A_lk={xray0['place_a_leak']}%)",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    rngs = [np.random.default_rng(args.seed + 4500 + i) for i in range(3)]
    history: List[Dict[str, Any]] = [{"step": 0, "xray": xray0}]
    t_train = time.monotonic()
    wt0 = time.monotonic()
    acc_keys = ("fwd", "reu", "st_fwd", "st_nce", "rel_nce", "anc", "util_pos", "tot")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    z_op_dim = 4 * OP_DIM

    for step in range(1, total_steps + 1):
        traj_enc.train()
        heads.train()
        optimizer.zero_grad(set_to_none=True)

        # Sample whole unlabeled episodes across all 3 datasets
        parts = [b.sample_whole_episodes(args.eps_per_ds, r, segs_per_ep=args.segs_per_ep) for b, r in zip(banks, rngs)]
        h_seg_list, b_loc_seg_list = [], []
        for pt in parts:
            with amp_ctx:
                h_ep = traj_enc(pt["b_loc_ep"], pad_mask=pt["pad_ep"])  # (Be, M_max, 4, 768)
            h_seg_list.append(h_ep[pt["seg_b"], pt["seg_m"]])           # (Se, 4, 768)
            b_loc_seg_list.append(pt["b_loc_ep"][pt["seg_b"], pt["seg_m"]])

        h_seg = torch.cat(h_seg_list, dim=0)             # (S, 4, 768)
        b_loc_seg = torch.cat(b_loc_seg_list, dim=0)     # (S, 4, 768)
        b_loc_win = torch.cat([p["b_loc_win"] for p in parts], dim=0)  # (S, W+1, 4, 768)
        z_op_win = b_loc_win[:, :, :, :OP_DIM].contiguous()            # (S, W+1, 4, 384) embodiment-agnostic!
        win_valid = torch.cat([p["win_valid"] for p in parts], dim=0)  # (S, W+1)
        v0_win = torch.cat([p["v0_win"] for p in parts], dim=0)        # (S, 3, 2, 768)
        dv_win = torch.cat([p["dv_win"] for p in parts], dim=0)        # (S, 3, 2, 768)
        ep_ids = torch.cat([p["ep_ids"] for p in parts], dim=0)
        ds_ids = torch.cat([p["ds_ids"] for p in parts], dim=0)

        S = h_seg.shape[0]
        h_op = h_seg[:, :, :OP_DIM]  # (S, 4, 384)
        h_ctx = h_seg[:, :, OP_DIM:]
        h_op_f = h_op.float().reshape(S, z_op_dim)
        warm = min(1.0, step / float(max(1, args.rel_warmup_steps)))

        # 1. Intra-Demo Multi-Horizon Forward Dynamics (`k=0..H-1`)
        if H == 3:
            h_weights = (0.45, 0.30, 0.25)
        elif H == 5:
            h_weights = (0.32, 0.24, 0.18, 0.14, 0.12)
        else:
            raw_w = [0.75 ** k for k in range(H)]
            sw = sum(raw_w)
            h_weights = tuple(w / sw for w in raw_w)
        l_fwd = h_seg.new_zeros(())
        with amp_ctx:
            for k_h, hw in enumerate(h_weights):
                pred_k = heads.predict_horizon_dv(v0_win[:, k_h], h_op_f, k_h)
                mse_k = (pred_k.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                vm_k = win_valid[:, k_h].float()
                l_fwd = l_fwd + hw * ((mse_k * vm_k).sum() / vm_k.sum().clamp_min(1.0))

        # Mild anchor preservation + anti-collapse geometry (SAME for BOTH modes!)
        l_anc = F.mse_loss(h_op.float(), b_loc_seg[:, :, :OP_DIM].float())
        l_mean, _ = compute_per_domain_mean_centering_loss(h_op, ds_ids)
        l_cov = compute_vicreg_cov_loss(h_op)
        l_orth = compute_op_ctx_orth_loss(h_op, h_ctx)

        l_reu = h_seg.new_zeros(())
        l_st_fwd = h_seg.new_zeros(())
        l_st_nce = h_seg.new_zeros(())
        l_rel_nce = h_seg.new_zeros(())
        util_pos = 0.0

        if use_reuse:
            q_vec = F.normalize(heads.q_proj(h_op_f), dim=-1, eps=1e-6)
            k_cur = F.normalize(heads.k_proj(h_op_f), dim=-1, eps=1e-6)
            temp = heads.log_temp.exp().clamp(0.05, 0.5)

            if queue.filled > 0:
                qf = queue.filled
                k_all = torch.cat([k_cur, queue.k[:qf]], dim=0)
                hop_all = torch.cat([h_op_f, queue.h_op[:qf].float()], dim=0)
                zwin_all = torch.cat([z_op_win, queue.z_op_win[:qf].float()], dim=0)
                ep_all = torch.cat([ep_ids, queue.ep_id[:qf]], dim=0)
            else:
                k_all, hop_all, zwin_all, ep_all = k_cur, h_op_f, z_op_win, ep_ids

            # A. Unified Cross-Embodiment Operator Routing (`cos(q(h_op), k(h_op)) / tau`, strictly `ep_j != ep_i`)
            valid_ep = (ep_ids[:, None] != ep_all[None, :]) & (ep_all[None, :] >= 0)
            logits = ((q_vec @ k_all.T) / temp).masked_fill(~valid_ep, -1e4)
            k_eff = min(int(args.top_k_donors), int(valid_ep.sum(dim=-1).min().clamp_min(1).item()))
            top_v, top_i = torch.topk(logits, k=k_eff, dim=-1)
            w_k = torch.softmax(top_v, dim=-1)
            don_h = hop_all[top_i]  # (S, K, z_op_dim)
            h_reuse = torch.einsum("sk,skd->sd", w_k, don_h)
            h_top1 = don_h[:, 0] + (h_reuse - h_reuse.detach())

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
                    l_reu = l_reu + hw * (
                        (0.60 * ms + 0.40 * mt + 0.15 * mn) * vm_k
                    ).sum() / vm_k.sum().clamp_min(1.0)
                    mse_reu_i = mse_reu_i + hw * ms.detach()
                    mse_t1_i = mse_t1_i + hw * mt.detach()
                    mse_null_i = mse_null_i + hw * mn.detach()

            # Online forward-dynamics utility gate: incompatible cross-robot donors get weight 0 automatically!
            with torch.no_grad():
                u_gate = torch.clamp((mse_null_i - mse_reu_i) / mse_null_i.clamp_min(1e-4), 0.0, 1.0)
                u_top1 = torch.clamp((mse_null_i - mse_t1_i) / mse_null_i.clamp_min(1e-4), 0.0, 1.0)
                util_pos = float((u_top1 > 0.05).float().mean().item())

            # B. Cross-Embodiment Operator-Suffix Stitching (PURE `z_op` space, ZERO `z_ctx` / camera hack!)
            # Splices Top-1 donor's embodiment-agnostic future operator suffix `z_op_loc[j*, n*+1..n*+W]`
            # onto query's current operator `z_op_loc[i, m]`, strictly gated by verified utility `u_top1`!
            don_zwin = zwin_all[top_i[:, 0]].detach()  # (S, W+1, 4, 384)
            seq_spliced = torch.cat([z_op_win[:, :1], don_zwin[:, 1:]], dim=1)  # (S, W+1, 4, 384)
            with amp_ctx:
                h_sp_op = traj_enc.forward_op(seq_spliced)[:, 0].float().reshape(S, z_op_dim)

            with amp_ctx:
                for k_h, hw in enumerate(h_weights):
                    p_sp = heads.predict_horizon_dv(v0_win[:, k_h], h_sp_op, k_h)
                    ms_sp = (p_sp.float() - dv_win[:, k_h]).square().mean(dim=(1, 2))
                    gw = u_top1 * win_valid[:, k_h].float()
                    l_st_fwd = l_st_fwd + hw * ((ms_sp * gw).sum() / gw.sum().clamp_min(1e-4))

            # Utility-Gated Stitched & Cross-Demo Same-Dataset InfoNCE (Projected + Gentle Raw!)
            l_st_nce = same_dataset_infonce(
                heads.g_op(h_sp_op), heads.g_op(h_op_f.detach()), ds_ids, u_top1, temp=0.10
            )
            l_rel_nce = (
                same_dataset_infonce(heads.g_op(h_op_f), heads.g_op(don_h[:, 0].detach()), ds_ids, u_top1, temp=0.10)
                + 0.35 * same_dataset_infonce(h_op_f, don_h[:, 0].detach(), ds_ids, u_top1, temp=0.12)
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
            queue.enqueue(k_cur, h_op_f, z_op_win, ep_ids, ds_ids)

        acc["fwd"] += float(l_fwd.item())
        acc["reu"] += float(l_reu.item())
        acc["st_fwd"] += float(l_st_fwd.item())
        acc["st_nce"] += float(l_st_nce.item())
        acc["rel_nce"] += float(l_rel_nce.item())
        acc["anc"] += float(l_anc.item())
        acc["util_pos"] += util_pos
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step % args.eval_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            ema.store(traj_params)
            ema.copy_to(traj_params)
            xr = eval_unseen_combo_xray(local_enc, traj_enc, device)
            if step == total_steps:
                payload = {
                    "stage": f"e42_wholevid_{args.run_tag}_s{args.seed}",
                    "step": step,
                    "local_encoder": {k: v.detach().cpu() for k, v in local_enc.state_dict().items()},
                    "traj_encoder": {k: v.detach().cpu() for k, v in traj_enc.state_dict().items()},
                    "traj_encoder_config": traj_enc.config_dict(),
                    "config": config,
                    "unseen_combo_xray": xr,
                }
                atomic_torch_save(payload, run_dir / "last_ema.pt")
            ema.restore(traj_params)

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
                f"[WholeVid:{args.run_tag} {step:5d}/{total_steps}] "
                f"fwd={rec['train']['fwd']:.4f} reu={rec['train']['reu']:.4f} "
                f"stf={rec['train']['st_fwd']:.4f} stn={rec['train']['st_nce']:.2f} | "
                f"X-ray: Pick@1={xr['pick_a_at1']}% "
                f"Trans->B@1={xr['trans_b_at1']}%(@5={xr['trans_b_at5']}%,Alk={xr['trans_a_leak']}%) "
                f"Place->B@1={xr['place_b_at1']}%(@5={xr['place_b_at5']}%,Alk={xr['place_a_leak']}%) | "
                f"{rec['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(f"[E42 WholeVid DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train:.1f}s", flush=True)
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--mode", type=str, required=True, choices=("noreuse", "relreuse"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, default=ENCODER_CKPTS["e34_d"])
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
    run_wholevid_pretraining(parse_args())
