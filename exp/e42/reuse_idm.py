#!/usr/bin/env python3
"""E42 Reuse-Conditioned Hindsight Inverse Dynamics Model (Reuse-IDM) & U95 Pseudo-Labeler.

STRICT ANTI-LEAKAGE GUARANTEE:
  - Loads ONLY the official 5% S5 action labels (Combination: 369 eps from `s5_split.json`;
    Goal Chain: 700 eps from `action_subsets_manifest.json['budgets']['pct005']`).
  - Immediately overwrites ALL U95 (and test) rows of `actions_10d` with NaN in memory
    so U95 ground-truth actions can NEVER be read during training, retrieval, or pseudo-labeling!
  - Held-out `val` GT actions are kept in a separate read-only tensor strictly for validation metrics.

Three controlled IDM modes:
  1. `vis_only`  : Hindsight 24-frame dual-camera CLIP + temporal visual deltas (NO encoder, NO Reuse)
  2. `enc_only`  : + Frozen Behavior Encoder tokens `(b_{t-8}, b_t, b_{t+8})` (NO S5 Reuse Retrieval)
  3. `reuse_idm` : + Cross-Demo S5 Action Reuse Retrieval (Top-K=8 cross-episode S5 behavioral donors
                     from `z_op` -> non-parametric action prior `A_bar_reuse` + cross-attention residual!)

At U95 pseudo-labeling time, predicts overlapping 16-step chunks at stride 2 across every U95
episode and performs Gaussian-weighted temporal ensembling + Gram-Schmidt rot6d orthonormalization,
exporting `pseudo_actions_10d.npy` (exact GT on S5, Reuse-IDM ensembled pseudo-actions on U95)
and `pseudo_confidence.npy` (1.0 on S5, temporal-agreement x reuse-similarity confidence on U95).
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

from e5.actions import ActionNormalizer
from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR
from e22.subsets import SUBSET_MANIFEST_PATH
from e29.train_downstream import load_frozen_e29_local_encoder
from e30.cache_combination import COMBO_CACHE_DIR

from e42 import E42_IDM_DIR, E42_PSEUDO_DIR, ENCODER_CKPTS, REPO_ROOT, ensure_dirs

E5_CACHE_DIR = REPO_ROOT / "e5" / "outputs" / "cache"
ACTION_HORIZON = 16
ACTION_DIM = 10
PAST_PAD = 4
FUT_PAD = 4
HINDSIGHT_LEN = PAST_PAD + ACTION_HORIZON + FUT_PAD  # 24 frames: [t-4 .. t+19]
OP_DIM = 384
Z_OP_DIM = 4 * OP_DIM  # 1536


def orthonormalize_rot6d(rot6d: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthonormalize `(..., 6)` 6D rotation representation."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-6)
    return torch.cat([b1, b2], dim=-1)


def load_benchmark_data_strict_s5(
    benchmark: str, device: torch.device
) -> Dict[str, Any]:
    """Load RGB frame features & strictly S5-masked actions for `combination` or `chain`."""
    t0 = time.monotonic()
    if benchmark == "combination":
        episodes = json.loads((COMBO_CACHE_DIR / "episodes.json").read_text())
        s5_meta = json.loads((COMBO_CACHE_DIR / "s5_split.json").read_text())
        s5_eps = sorted(int(x) for x in s5_meta["s5_episode_ids"])
        ff_np = np.load(COMBO_CACHE_DIR / "frame_features.npy", allow_pickle=False)
        fo_np = np.load(COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
        el_np = np.load(COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
        act_raw = np.load(COMBO_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)
        ns = torch.load(COMBO_CACHE_DIR / "action_normalizer.pt", map_location="cpu", weights_only=True)
    elif benchmark == "chain":
        episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
        manifest = json.loads(SUBSET_MANIFEST_PATH.read_text())
        s5_eps = sorted(int(x) for x in manifest["budgets"]["pct005"]["episode_indices"])
        ff_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", allow_pickle=False)
        fo_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
        el_np = np.load(DEFAULT_DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int64)
        act_raw = np.load(E5_CACHE_DIR / "actions_10d.npy", allow_pickle=False).astype(np.float32)
        ns = torch.load(E5_CACHE_DIR / "action_normalizer.pt", map_location="cpu", weights_only=True)
    else:
        raise ValueError(f"Unsupported benchmark={benchmark!r}")

    action_norm = ActionNormalizer(scale=ns["scale"], offset=ns["offset"])
    s5_set = set(s5_eps)
    train_eps = [i for i, e in enumerate(episodes) if e["fold"] == "train"]
    u95_eps = [i for i in train_eps if i not in s5_set]
    val_eps = [i for i, e in enumerate(episodes) if e["fold"] == "val"]

    assert set(s5_eps).issubset(set(train_eps)), "S5 contains non-train episodes!"
    assert not (set(train_eps) & set(val_eps)), "Train/Val episode overlap!"

    # HARD ANTI-LEAKAGE: build S5-only actions (all non-S5 rows = NaN!) and separate read-only val actions!
    act_s5_only = np.full_like(act_raw, np.nan, dtype=np.float32)
    for ep in s5_eps:
        off = int(fo_np[ep])
        ln = int(el_np[ep])
        act_s5_only[off : off + ln] = act_raw[off : off + ln]

    act_val_only = np.full_like(act_raw, np.nan, dtype=np.float32)
    for ep in val_eps:
        off = int(fo_np[ep])
        ln = int(el_np[ep])
        act_val_only[off : off + ln] = act_raw[off : off + ln]

    del act_raw  # Never keep U95 GT actions in memory!

    ff_gpu = torch.from_numpy(ff_np).to(device)  # fp16 (~3.7 GB Combo, ~10.4 GB Chain)
    fo_gpu = torch.from_numpy(fo_np).to(device)
    el_gpu = torch.from_numpy(el_np).to(device)
    act_s5_gpu = torch.from_numpy(act_s5_only).to(device)
    act_val_gpu = torch.from_numpy(act_val_only).to(device)

    print(
        f"[E42 Data:{benchmark}] Loaded in {time.monotonic()-t0:.1f}s | "
        f"S5={len(s5_eps)} U95={len(u95_eps)} Val={len(val_eps)} | "
        f"VRAM_feats={ff_gpu.numel()*2/(1024**3):.2f} GB | U95_GT_actions=MASKED_NAN",
        flush=True,
    )
    return {
        "benchmark": benchmark,
        "episodes": episodes,
        "s5_eps": s5_eps,
        "u95_eps": u95_eps,
        "val_eps": val_eps,
        "frame_features": ff_gpu,
        "frame_offsets": fo_gpu,
        "ep_lengths": el_gpu,
        "ep_lengths_np": el_np,
        "frame_offsets_np": fo_np,
        "actions_s5_only": act_s5_gpu,
        "actions_val_only": act_val_gpu,
        "action_norm": action_norm,
    }


@torch.no_grad()
def encode_clips_3windows(
    encoder: nn.Module,
    ff: torch.Tensor,
    fo: torch.Tensor,
    el: torch.Tensor,
    ep_t: torch.Tensor,
    fr_t: torch.Tensor,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode `(b_prev, b_curr, b_next)` (`(B, 12, 768)`) and `z_op_curr` (`(B, 1536)`)."""
    B = ep_t.shape[0]
    dev = ep_t.device
    offs16 = torch.arange(ACTION_HORIZON, device=dev, dtype=torch.long)
    q_off = fo[ep_t]
    q_len = el[ep_t]

    bs: List[torch.Tensor] = []
    z_op_curr: Optional[torch.Tensor] = None
    amp_ctx = (
        torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
        if (use_bf16 and dev.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    for shift in (-8, 0, 8):
        st = torch.minimum((fr_t + shift).clamp_min(0), (q_len - 1).clamp_min(0))
        c_idx = st[:, None] + offs16[None, :]
        pad_mask = c_idx >= q_len[:, None]
        safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
        clip_rgb = ff[q_off[:, None] + safe_c].float()
        if pad_mask.any():
            clip_rgb = clip_rgb.masked_fill(pad_mask[:, :, None, None], 0.0)
        with amp_ctx:
            b = encoder(clip_rgb, clip_pad_mask=pad_mask)
        b_f = b.float()
        bs.append(b_f)
        if shift == 0:
            z_op_curr = b_f[:, :, :OP_DIM].reshape(B, Z_OP_DIM)
    assert z_op_curr is not None
    return torch.cat(bs, dim=1), z_op_curr  # (B, 12, 768), (B, 1536)


class S5ReuseActionBank:
    """Strictly S5-only behavioral-action bank for Cross-Demo Reuse Retrieval inside Reuse-IDM."""

    def __init__(
        self,
        *,
        data: Dict[str, Any],
        encoder: nn.Module,
        stride: int = 2,
        device: torch.device,
    ):
        t0 = time.monotonic()
        ep_l, fr_l = [], []
        el_np = data["ep_lengths_np"]
        for ep in data["s5_eps"]:
            T = int(el_np[ep])
            fs = np.arange(0, max(1, T - 1), stride, dtype=np.int64)
            ep_l.append(np.full(len(fs), ep, dtype=np.int64))
            fr_l.append(fs)
        self.ep_ids = torch.from_numpy(np.concatenate(ep_l)).to(device)
        self.frames = torch.from_numpy(np.concatenate(fr_l)).to(device)
        N = int(self.ep_ids.shape[0])

        ff = data["frame_features"]
        fo = data["frame_offsets"]
        el = data["ep_lengths"]
        act_s5 = data["actions_s5_only"]
        norm = data["action_norm"].to(device)
        offs16 = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        # Precompute normalized 1536D z_op (fp16) and normalized 16x10 GT actions (fp16) strictly on S5!
        z_bank = torch.empty((N, Z_OP_DIM), dtype=torch.float16, device=device)
        a_bank = torch.empty((N, ACTION_HORIZON, ACTION_DIM), dtype=torch.float16, device=device)
        encoder.eval()
        with torch.no_grad():
            for s in range(0, N, 1024):
                e = min(s + 1024, N)
                q_ep = self.ep_ids[s:e]
                q_fr = self.frames[s:e]
                q_off = fo[q_ep]
                q_len = el[q_ep]
                c_idx = q_fr[:, None] + offs16[None, :]
                pad = c_idx >= q_len[:, None]
                safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
                clip_rgb = ff[q_off[:, None] + safe_c].float()
                if pad.any():
                    clip_rgb = clip_rgb.masked_fill(pad[:, :, None, None], 0.0)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    b = encoder(clip_rgb, clip_pad_mask=pad)
                z = b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM)
                z_bank[s:e] = F.normalize(z, dim=-1, eps=1e-6).half()

                a_raw = act_s5[q_off[:, None] + safe_c].float()
                assert torch.isfinite(a_raw).all(), "ANTI-LEAKAGE FAIL: NaN in S5 action bank!"
                a_norm = norm.normalize(a_raw)
                a_bank[s:e] = a_norm.half()

        self.z_bank = z_bank
        self.a_bank = a_bank
        print(
            f"[S5ReuseBank] Indexed {N:,} S5 clips (stride={stride}) in {time.monotonic()-t0:.1f}s "
            f"(VRAM={(z_bank.numel()+a_bank.numel())*2/(1024**2):.1f} MB)",
            flush=True,
        )

    @torch.no_grad()
    def retrieve_topk(
        self,
        z_query: torch.Tensor,
        ep_query: Optional[torch.Tensor],
        k: int = 8,
        temp: float = 0.07,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retrieve Top-K strictly cross-episode S5 donors for `z_query (B, 1536)`.

        Returns:
          - `a_donors`: (B, K, 16, 10) float32 normalized GT actions of S5 donors
          - `a_prior`:  (B, 16, 10) float32 softmax-weighted Reuse action prior
          - `sims`:     (B, K) float32 cosine similarities
          - `weights`:  (B, K) float32 softmax weights
        """
        zq = F.normalize(z_query.float(), dim=-1, eps=1e-6).half()
        # (B, N_s5) fast fp16 GEMM on Tensor Cores (<0.5 ms!)
        sim_all = torch.matmul(zq, self.z_bank.T).float()
        if ep_query is not None:
            same_ep = ep_query[:, None] == self.ep_ids[None, :]
            sim_all = sim_all.masked_fill(same_ep, -1e4)
        top_sims, top_idx = torch.topk(sim_all, k=k, dim=-1)
        w = torch.softmax(top_sims / float(temp), dim=-1)  # (B, K)
        a_donors = self.a_bank[top_idx].float()  # (B, K, 16, 10)
        a_prior = torch.einsum("bk,bkhd->bhd", w, a_donors)  # (B, 16, 10)
        return a_donors, a_prior, top_sims, w


class ReuseHindsightIDM(nn.Module):
    """Hindsight 24-frame Visual + Behavior + S5-Reuse-Action Transformer IDM."""

    def __init__(
        self,
        *,
        idm_mode: str = "reuse_idm",
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        top_k: int = 8,
        dropout: float = 0.15,
    ):
        super().__init__()
        assert idm_mode in ("vis_only", "enc_only", "reuse_idm")
        self.idm_mode = str(idm_mode)
        self.d_model = int(d_model)
        self.top_k = int(top_k)

        # Visual per-frame encoder: [ext, wrist, ext-ext_t0, wrist-wrist_t0, d_ext, d_wrist] = 6 * 768 = 4608
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(6 * 768),
            nn.Linear(6 * 768, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.vis_pos = nn.Parameter(torch.randn(1, HINDSIGHT_LEN, d_model) * 0.02)

        if self.idm_mode in ("enc_only", "reuse_idm"):
            self.beh_proj = nn.Sequential(
                nn.LayerNorm(768),
                nn.Linear(768, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            self.beh_pos = nn.Parameter(torch.randn(1, 12, d_model) * 0.02)

        if self.idm_mode == "reuse_idm":
            # Encode each of K retrieved S5 donor action chunks + (sim, weight) into a memory token!
            self.donor_proj = nn.Sequential(
                nn.LayerNorm(ACTION_HORIZON * ACTION_DIM + 2),
                nn.Linear(ACTION_HORIZON * ACTION_DIM + 2, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            # Per-step injection of Reuse Prior A_bar_reuse(t) into the 16 target action queries
            self.prior_step_proj = nn.Sequential(
                nn.LayerNorm(ACTION_DIM),
                nn.Linear(ACTION_DIM, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            # Learnable residual gate initialized near 0.5 so model smoothly blends prior & refinement
            self.prior_alpha = nn.Parameter(torch.full((1, 1, ACTION_DIM), 0.7))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.backbone = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.action_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, ACTION_DIM),
        )
        self.grip_logit_head = nn.Linear(d_model, 1)

    def forward(
        self,
        vis_win: torch.Tensor,  # (B, 24, 2, 768)
        beh_toks: Optional[torch.Tensor] = None,  # (B, 12, 768)
        a_donors: Optional[torch.Tensor] = None,  # (B, K, 16, 10)
        a_prior: Optional[torch.Tensor] = None,   # (B, 16, 10)
        donor_sims: Optional[torch.Tensor] = None,  # (B, K)
        donor_weights: Optional[torch.Tensor] = None,  # (B, K)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = vis_win.shape[0]
        v = vis_win.float()
        v_t0 = v[:, PAST_PAD : PAST_PAD + 1]  # Frame t (start of target 16-step action chunk!)
        v_rel = v - v_t0
        v_prev = torch.cat([v[:, :1], v[:, :-1]], dim=1)
        v_vel = v - v_prev
        v_cat = torch.cat([v, v_rel, v_vel], dim=2).reshape(B, HINDSIGHT_LEN, 6 * 768)
        h_vis = self.vis_proj(v_cat) + self.vis_pos

        if self.idm_mode == "reuse_idm" and a_prior is not None:
            # Add step-aligned Reuse action prior embedding onto target action positions [PAST_PAD : PAST_PAD+16]
            h_vis = h_vis.clone()
            h_vis[:, PAST_PAD : PAST_PAD + ACTION_HORIZON] = (
                h_vis[:, PAST_PAD : PAST_PAD + ACTION_HORIZON] + self.prior_step_proj(a_prior.float())
            )

        seq_parts = [h_vis]
        if self.idm_mode in ("enc_only", "reuse_idm"):
            assert beh_toks is not None
            h_beh = self.beh_proj(beh_toks.float()) + self.beh_pos
            seq_parts.append(h_beh)
        if self.idm_mode == "reuse_idm":
            assert a_donors is not None and donor_sims is not None and donor_weights is not None
            K = a_donors.shape[1]
            d_in = torch.cat(
                [a_donors.float().reshape(B, K, ACTION_HORIZON * ACTION_DIM), donor_sims[:, :, None], donor_weights[:, :, None]],
                dim=-1,
            )
            h_don = self.donor_proj(d_in)
            seq_parts.append(h_don)

        x = torch.cat(seq_parts, dim=1)
        x = self.out_norm(self.backbone(x))
        h_act = x[:, PAST_PAD : PAST_PAD + ACTION_HORIZON]  # (B, 16, d_model)
        delta_a = self.action_head(h_act)
        grip_logit = self.grip_logit_head(h_act).squeeze(-1)  # (B, 16)

        if self.idm_mode == "reuse_idm" and a_prior is not None:
            alpha = torch.sigmoid(self.prior_alpha)
            pred_a = alpha * a_prior.float() + delta_a
        else:
            pred_a = delta_a
        return pred_a, grip_logit


def _gather_hindsight_vis(
    ff: torch.Tensor,
    fo: torch.Tensor,
    el: torch.Tensor,
    ep_t: torch.Tensor,
    fr_t: torch.Tensor,
) -> torch.Tensor:
    dev = ep_t.device
    offs = torch.arange(-PAST_PAD, ACTION_HORIZON + FUT_PAD, device=dev, dtype=torch.long)  # 24
    q_off = fo[ep_t]
    q_len = el[ep_t]
    idx = (fr_t[:, None] + offs[None, :]).clamp_min(0)
    idx = torch.minimum(idx, (q_len - 1)[:, None])
    return ff[q_off[:, None] + idx]  # (B, 24, 2, 768) fp16


def _gather_actions(
    act_tensor: torch.Tensor,
    fo: torch.Tensor,
    el: torch.Tensor,
    ep_t: torch.Tensor,
    fr_t: torch.Tensor,
) -> torch.Tensor:
    dev = ep_t.device
    offs = torch.arange(ACTION_HORIZON, device=dev, dtype=torch.long)
    q_off = fo[ep_t]
    q_len = el[ep_t]
    idx = torch.minimum(fr_t[:, None] + offs[None, :], (q_len - 1)[:, None])
    return act_tensor[q_off[:, None] + idx].float()


def compute_idm_loss(
    pred_norm: torch.Tensor,
    grip_logit: torch.Tensor,
    gt_norm: torch.Tensor,
    gt_phys: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    l_huber = F.smooth_l1_loss(pred_norm, gt_norm, beta=0.05)
    l_mse = F.mse_loss(pred_norm, gt_norm)
    # 3D position direction cosine loss on moving steps
    p_pos = pred_norm[:, :, :3]
    g_pos = gt_norm[:, :, :3]
    moving = g_pos.norm(dim=-1) > 0.05
    if moving.any():
        l_dir = (1.0 - F.cosine_similarity(p_pos[moving], g_pos[moving], dim=-1, eps=1e-6)).mean()
    else:
        l_dir = pred_norm.new_zeros(())
    grip_tgt = (gt_phys[:, :, 9] > 0.0).float()
    l_grip = F.binary_cross_entropy_with_logits(grip_logit, grip_tgt)
    total = l_huber + 0.5 * l_mse + 0.08 * l_dir + 0.12 * l_grip
    return total, {
        "loss": float(total.item()),
        "huber": float(l_huber.item()),
        "mse_norm": float(l_mse.item()),
        "grip_bce": float(l_grip.item()),
    }


@torch.inference_mode()
def evaluate_idm_on_val(
    model: ReuseHindsightIDM,
    data: Dict[str, Any],
    encoder: Optional[nn.Module],
    s5_bank: Optional[S5ReuseActionBank],
    device: torch.device,
    max_val_eps: int = 200,
) -> Dict[str, Any]:
    """Evaluate BOTH single-window chunk prediction AND overlapping-chunk ensembled full-episode
    prediction on strictly held-out validation episodes!"""
    model.eval()
    ff = data["frame_features"]
    fo = data["frame_offsets"]
    el = data["ep_lengths"]
    el_np = data["ep_lengths_np"]
    fo_np = data["frame_offsets_np"]
    act_val = data["actions_val_only"]
    norm = data["action_norm"].to(device)

    rng = np.random.default_rng(42123)
    val_eps = list(data["val_eps"])
    if len(val_eps) > max_val_eps:
        val_eps = sorted(rng.choice(val_eps, size=max_val_eps, replace=False).tolist())

    # Gaussian weights across the 16-step chunk (slightly higher weight near center, smooth edges)
    step_w = np.exp(-0.5 * ((np.arange(ACTION_HORIZON) - 6.5) / 5.5) ** 2).astype(np.float32)

    single_sq_err = 0.0
    single_prior_sq_err = 0.0
    single_pos_ae = 0.0
    single_grip_ok = 0.0
    single_n = 0

    ens_sq_err = 0.0
    ens_pos_ae = 0.0
    ens_grip_ok = 0.0
    ens_n = 0

    # Batch all stride-2 windows across `val_eps`
    ep_l, fr_l = [], []
    for ep in val_eps:
        T = int(el_np[ep])
        fs = np.arange(0, max(1, T - 1), 2, dtype=np.int64)
        ep_l.append(np.full(len(fs), ep, dtype=np.int64))
        fr_l.append(fs)
    all_ep = np.concatenate(ep_l)
    all_fr = np.concatenate(fr_l)
    N = len(all_ep)

    preds_phys = np.empty((N, ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
    prior_phys = np.empty((N, ACTION_HORIZON, ACTION_DIM), dtype=np.float32) if s5_bank is not None else None

    for s in range(0, N, 256):
        e = min(s + 256, N)
        ep_t = torch.from_numpy(all_ep[s:e]).to(device)
        fr_t = torch.from_numpy(all_fr[s:e]).to(device)
        vis_w = _gather_hindsight_vis(ff, fo, el, ep_t, fr_t)
        beh_t, z_op = (
            encode_clips_3windows(encoder, ff, fo, el, ep_t, fr_t)
            if (encoder is not None and model.idm_mode in ("enc_only", "reuse_idm"))
            else (None, None)
        )
        if s5_bank is not None and model.idm_mode == "reuse_idm":
            a_don, a_pri, d_sim, d_w = s5_bank.retrieve_topk(z_op, ep_query=None, k=model.top_k)
        else:
            a_don = a_pri = d_sim = d_w = None

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_n, _ = model(vis_w, beh_t, a_don, a_pri, d_sim, d_w)
        p_phys = norm.unnormalize(pred_n.float())
        p_phys = torch.cat([p_phys[:, :, :3], orthonormalize_rot6d(p_phys[:, :, 3:9]), p_phys[:, :, 9:10]], dim=-1)
        preds_phys[s:e] = p_phys.cpu().numpy()
        if prior_phys is not None and a_pri is not None:
            pr_p = norm.unnormalize(a_pri.float())
            prior_phys[s:e] = pr_p.cpu().numpy()

        gt_p = _gather_actions(act_val, fo, el, ep_t, fr_t)
        single_sq_err += float((p_phys - gt_p).square().mean(dim=(1, 2)).sum().item())
        single_pos_ae += float((p_phys[:, :, :3] - gt_p[:, :, :3]).abs().mean(dim=(1, 2)).sum().item())
        single_grip_ok += float(((p_phys[:, :, 9] > 0) == (gt_p[:, :, 9] > 0)).float().mean(dim=1).sum().item())
        if a_pri is not None:
            pr_p = norm.unnormalize(a_pri.float())
            single_prior_sq_err += float((pr_p - gt_p).square().mean(dim=(1, 2)).sum().item())
        single_n += (e - s)

    # Reconstruct full-episode overlapping-chunk ensembles on val_eps
    act_val_np = act_val.cpu().numpy()
    ptr = 0
    for ep in val_eps:
        T = int(el_np[ep])
        n_w = len(range(0, max(1, T - 1), 2))
        ep_preds = preds_phys[ptr : ptr + n_w]
        ep_starts = all_fr[ptr : ptr + n_w]
        ptr += n_w

        acc = np.zeros((T, ACTION_DIM), dtype=np.float64)
        wsum = np.zeros((T, 1), dtype=np.float64)
        for wi, st in enumerate(ep_starts.tolist()):
            for k in range(ACTION_HORIZON):
                t_idx = min(st + k, T - 1)
                acc[t_idx] += step_w[k] * ep_preds[wi, k]
                wsum[t_idx, 0] += step_w[k]
        ens_a = (acc / np.maximum(wsum, 1e-6)).astype(np.float32)
        # Re-orthonormalize rot6d
        r6 = orthonormalize_rot6d(torch.from_numpy(ens_a[:, 3:9])).numpy()
        ens_a[:, 3:9] = r6
        gt_ep = act_val_np[fo_np[ep] : fo_np[ep] + T]
        ens_sq_err += float(((ens_a - gt_ep) ** 2).mean()) * T
        ens_pos_ae += float(np.abs(ens_a[:, :3] - gt_ep[:, :3]).mean()) * T
        ens_grip_ok += float(((ens_a[:, 9] > 0) == (gt_ep[:, 9] > 0)).mean()) * T
        ens_n += T

    out = {
        "n_val_episodes": len(val_eps),
        "single_window_mse10": round(single_sq_err / max(single_n, 1), 6),
        "single_window_pos_mae": round(single_pos_ae / max(single_n, 1), 5),
        "single_window_grip_acc_pct": round(100.0 * single_grip_ok / max(single_n, 1), 2),
        "ensemble_full_ep_mse10": round(ens_sq_err / max(ens_n, 1), 6),
        "ensemble_full_ep_pos_mae": round(ens_pos_ae / max(ens_n, 1), 5),
        "ensemble_full_ep_grip_acc_pct": round(100.0 * ens_grip_ok / max(ens_n, 1), 2),
    }
    if s5_bank is not None:
        out["reuse_knn_prior_only_mse10"] = round(single_prior_sq_err / max(single_n, 1), 6)
    return out


@torch.inference_mode()
def generate_u95_pseudo_actions(
    model: ReuseHindsightIDM,
    data: Dict[str, Any],
    encoder: Optional[nn.Module],
    s5_bank: Optional[S5ReuseActionBank],
    out_dir: Path,
    device: torch.device,
) -> Path:
    """Pseudo-label ALL U95 training episodes with overlapping-chunk Reuse-IDM ensembling.

    Saves:
      - `pseudo_actions_10d.npy`: exact GT on S5 episodes; Reuse-IDM ensembled actions on U95;
        zeros on val/test (never used in training!).
      - `pseudo_confidence.npy`: 1.0 on S5; per-frame temporal-consistency x reuse-sim confidence on U95;
        0.0 on val/test.
      - `pseudo_meta.json`: exact provenance & quality stats.
    """
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    ff = data["frame_features"]
    fo = data["frame_offsets"]
    el = data["ep_lengths"]
    el_np = data["ep_lengths_np"]
    fo_np = data["frame_offsets_np"]
    norm = data["action_norm"].to(device)
    total_frames = int(ff.shape[0])

    # Initialize output arrays: S5 gets EXACT GT actions & conf=1.0; val/test stay 0!
    pseudo_act = np.zeros((total_frames, ACTION_DIM), dtype=np.float32)
    pseudo_conf = np.zeros((total_frames,), dtype=np.float32)

    act_s5_np = data["actions_s5_only"].cpu().numpy()
    for ep in data["s5_eps"]:
        off, ln = int(fo_np[ep]), int(el_np[ep])
        gt_slice = act_s5_np[off : off + ln]
        assert np.isfinite(gt_slice).all(), f"NaN in S5 episode {ep}!"
        pseudo_act[off : off + ln] = gt_slice
        pseudo_conf[off : off + ln] = 1.0

    # Batch-predict stride-2 overlapping chunks across ALL U95 train episodes
    u95_eps = data["u95_eps"]
    ep_l, fr_l = [], []
    for ep in u95_eps:
        T = int(el_np[ep])
        fs = np.arange(0, max(1, T - 1), 2, dtype=np.int64)
        ep_l.append(np.full(len(fs), ep, dtype=np.int64))
        fr_l.append(fs)
    all_ep = np.concatenate(ep_l)
    all_fr = np.concatenate(fr_l)
    N = len(all_ep)

    step_w = np.exp(-0.5 * ((np.arange(ACTION_HORIZON) - 6.5) / 5.5) ** 2).astype(np.float32)

    # Stream in chunks of 8,192 windows to keep CPU RAM tiny while maxing GPU throughput
    win_preds = np.empty((N, ACTION_HORIZON, ACTION_DIM), dtype=np.float16)
    win_top1_sim = np.ones((N,), dtype=np.float32)

    for s in range(0, N, 512):
        e = min(s + 512, N)
        ep_t = torch.from_numpy(all_ep[s:e]).to(device)
        fr_t = torch.from_numpy(all_fr[s:e]).to(device)
        vis_w = _gather_hindsight_vis(ff, fo, el, ep_t, fr_t)
        beh_t, z_op = (
            encode_clips_3windows(encoder, ff, fo, el, ep_t, fr_t)
            if (encoder is not None and model.idm_mode in ("enc_only", "reuse_idm"))
            else (None, None)
        )
        if s5_bank is not None and model.idm_mode == "reuse_idm":
            a_don, a_pri, d_sim, d_w = s5_bank.retrieve_topk(z_op, ep_query=None, k=model.top_k)
            win_top1_sim[s:e] = d_sim[:, 0].cpu().numpy()
        else:
            a_don = a_pri = d_sim = d_w = None

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_n, _ = model(vis_w, beh_t, a_don, a_pri, d_sim, d_w)
        p_phys = norm.unnormalize(pred_n.float())
        p_phys = torch.cat([p_phys[:, :, :3], orthonormalize_rot6d(p_phys[:, :, 3:9]), p_phys[:, :, 9:10]], dim=-1)
        win_preds[s:e] = p_phys.half().cpu().numpy()

    # Gaussian-weighted temporal ensemble + temporal disagreement confidence per U95 episode
    ptr = 0
    all_std_vals: List[float] = []
    for ep in u95_eps:
        off, T = int(fo_np[ep]), int(el_np[ep])
        n_w = len(range(0, max(1, T - 1), 2))
        ep_preds = win_preds[ptr : ptr + n_w].astype(np.float32)
        ep_starts = all_fr[ptr : ptr + n_w]
        ep_sims = win_top1_sim[ptr : ptr + n_w]
        ptr += n_w

        acc = np.zeros((T, ACTION_DIM), dtype=np.float64)
        acc_sq = np.zeros((T, ACTION_DIM), dtype=np.float64)
        wsum = np.zeros((T, 1), dtype=np.float64)
        sim_acc = np.zeros((T,), dtype=np.float64)
        for wi, st in enumerate(ep_starts.tolist()):
            for k in range(ACTION_HORIZON):
                t_idx = min(st + k, T - 1)
                w = float(step_w[k])
                v = ep_preds[wi, k]
                acc[t_idx] += w * v
                acc_sq[t_idx] += w * (v * v)
                wsum[t_idx, 0] += w
                sim_acc[t_idx] += w * float(ep_sims[wi])
        mean_a = (acc / np.maximum(wsum, 1e-6)).astype(np.float32)
        var_a = np.maximum(acc_sq / np.maximum(wsum, 1e-6) - mean_a.astype(np.float64) ** 2, 0.0)
        rms_std = np.sqrt(var_a.mean(axis=-1)).astype(np.float32)  # (T,)
        mean_sim = (sim_acc / np.maximum(wsum[:, 0], 1e-6)).astype(np.float32)

        # Orthonormalize rot6d & snap extreme gripper cleanly while keeping smooth transitions
        mean_a[:, 3:9] = orthonormalize_rot6d(torch.from_numpy(mean_a[:, 3:9])).numpy()
        mean_a[:, 9] = np.clip(mean_a[:, 9], -1.0, 1.0)
        assert np.isfinite(mean_a).all(), f"Non-finite pseudo-action in ep {ep}!"

        # Confidence in [0.25, 1.0]: penalizes high temporal disagreement or low Reuse similarity
        c_temp = np.exp(-rms_std / 0.08)
        c_sim = np.clip((mean_sim - 0.15) / 0.65, 0.35, 1.0)
        conf = np.clip(c_temp * c_sim, 0.25, 1.0).astype(np.float32)
        all_std_vals.append(float(rms_std.mean()))

        pseudo_act[off : off + T] = mean_a
        pseudo_conf[off : off + T] = conf

    np.save(out_dir / "pseudo_actions_10d.npy", pseudo_act)
    np.save(out_dir / "pseudo_confidence.npy", pseudo_conf)
    u95_confs = pseudo_conf[pseudo_conf > 0.0]
    meta = {
        "benchmark": data["benchmark"],
        "idm_mode": model.idm_mode,
        "num_s5_gt_episodes": len(data["s5_eps"]),
        "num_u95_pseudo_episodes": len(u95_eps),
        "uses_u95_gt_actions": False,
        "u95_mean_temporal_rms_std": round(float(np.mean(all_std_vals)), 5),
        "u95_mean_top1_reuse_sim": round(float(win_top1_sim.mean()), 4),
        "conf_p10_p50_p90": [round(float(x), 4) for x in np.percentile(u95_confs, [10, 50, 90])],
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(meta, out_dir / "pseudo_meta.json")
    print(
        f"[E42 PseudoLabel DONE] {data['benchmark']} ({len(u95_eps)} U95 eps, {N:,} windows) in {meta['elapsed_sec']}s | "
        f"rms_std={meta['u95_mean_temporal_rms_std']:.5f} top1_sim={meta['u95_mean_top1_reuse_sim']:.4f} "
        f"conf_p10/50/90={meta['conf_p10_p50_p90']}",
        flush=True,
    )
    return out_dir / "pseudo_actions_10d.npy"


def train_reuse_idm(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    run_dir = E42_IDM_DIR / args.benchmark / args.run_tag / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pseudo_dir = E42_PSEUDO_DIR / args.benchmark / args.run_tag / f"seed_{args.seed}"

    if args.skip_if_done and (run_dir / "best.pt").is_file() and (
        (not args.export_pseudo) or (pseudo_dir / "pseudo_actions_10d.npy").is_file()
    ):
        print(f"[E42 IDM] Skipping completed {run_dir}", flush=True)
        return run_dir / "best.pt"

    data = load_benchmark_data_strict_s5(args.benchmark, device)
    encoder: Optional[nn.Module] = None
    s5_bank: Optional[S5ReuseActionBank] = None

    if args.idm_mode in ("enc_only", "reuse_idm"):
        enc_path = Path(args.encoder_ckpt) if args.encoder_ckpt is not None else ENCODER_CKPTS[args.encoder_key]
        assert enc_path.is_file(), f"Missing encoder ckpt: {enc_path}"
        encoder = load_frozen_e29_local_encoder(enc_path, device=device)
        assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0
        if args.idm_mode == "reuse_idm":
            s5_bank = S5ReuseActionBank(data=data, encoder=encoder, stride=args.bank_stride, device=device)

    # Build S5 training start pool (strictly S5 episodes ONLY!)
    el_np = data["ep_lengths_np"]
    tr_ep_l, tr_fr_l = [], []
    for ep in data["s5_eps"]:
        T = int(el_np[ep])
        fs = np.arange(0, max(1, T - 1), dtype=np.int64)
        tr_ep_l.append(np.full(len(fs), ep, dtype=np.int64))
        tr_fr_l.append(fs)
    tr_eps = np.concatenate(tr_ep_l)
    tr_frs = np.concatenate(tr_fr_l)
    n_starts = len(tr_eps)

    model = ReuseHindsightIDM(
        idm_mode=args.idm_mode,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=8,
        top_k=args.top_k,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[E42 IDM:{args.benchmark}/{args.run_tag}] mode={args.idm_mode} params={n_params/1e6:.2f}M | "
        f"S5_eps={len(data['s5_eps'])} S5_starts={n_starts:,} steps={args.total_steps}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(100, args.total_steps // 20), args.total_steps)
    ema = EMAModel(list(model.parameters()), decay=0.995, foreach=True).to(device)

    ff = data["frame_features"]
    fo = data["frame_offsets"]
    el = data["ep_lengths"]
    act_s5 = data["actions_s5_only"]
    norm = data["action_norm"].to(device)

    rng = np.random.default_rng(args.seed + 42000)
    best_ens_mse = float("inf")
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    t_start = time.monotonic()

    if (run_dir / "best.pt").is_file() and args.skip_train_if_ckpt:
        pl = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(pl["model"], strict=True)
        best_val = pl["val_metrics"]
        print(f"[E42 IDM] Loaded existing best.pt (ens_mse10={best_val['ensemble_full_ep_mse10']:.6f})", flush=True)
    else:
        for step in range(1, args.total_steps + 1):
            model.train()
            idx = rng.integers(0, n_starts, size=args.batch_size)
            ep_t = torch.from_numpy(tr_eps[idx]).to(device, non_blocking=True)
            fr_t = torch.from_numpy(tr_frs[idx]).to(device, non_blocking=True)

            vis_w = _gather_hindsight_vis(ff, fo, el, ep_t, fr_t)
            # Mild Gaussian feature noise augmentation on CLIP inputs to prevent S5 scene overfitting!
            if args.vis_noise_std > 0.0:
                vis_w = vis_w.float() + torch.randn_like(vis_w, dtype=torch.float32) * float(args.vis_noise_std)

            beh_t, z_op = (
                encode_clips_3windows(encoder, ff, fo, el, ep_t, fr_t)
                if (encoder is not None and args.idm_mode in ("enc_only", "reuse_idm"))
                else (None, None)
            )
            if s5_bank is not None and args.idm_mode == "reuse_idm":
                # Strict cross-episode S5 retrieval during training!
                a_don, a_pri, d_sim, d_w = s5_bank.retrieve_topk(z_op, ep_query=ep_t, k=args.top_k)
                # Random donor dropout (15%) so model uses BOTH Reuse prior and visual dynamics!
                if rng.random() < 0.15:
                    a_pri = torch.zeros_like(a_pri)
                    a_don = torch.zeros_like(a_don)
            else:
                a_don = a_pri = d_sim = d_w = None

            gt_phys = _gather_actions(act_s5, fo, el, ep_t, fr_t)
            assert torch.isfinite(gt_phys).all(), "ANTI-LEAKAGE FAIL: NaN in training GT actions!"
            gt_norm = norm.normalize(gt_phys)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred_n, grip_logit = model(vis_w, beh_t, a_don, a_pri, d_sim, d_w)
                loss, _ = compute_idm_loss(pred_n.float(), grip_logit.float(), gt_norm, gt_phys)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.step(list(model.parameters()))

            if step % args.val_every == 0 or step == args.total_steps:
                ema.store(list(model.parameters()))
                ema.copy_to(list(model.parameters()))
                vm = evaluate_idm_on_val(model, data, encoder, s5_bank, device, max_val_eps=args.val_eps)
                is_best = vm["ensemble_full_ep_mse10"] < best_ens_mse
                if is_best:
                    best_ens_mse = vm["ensemble_full_ep_mse10"]
                    best_val = vm
                    atomic_torch_save(
                        {
                            "step": step,
                            "idm_mode": args.idm_mode,
                            "benchmark": args.benchmark,
                            "encoder_key": args.encoder_key,
                            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "val_metrics": vm,
                        },
                        run_dir / "best.pt",
                    )
                ema.restore(list(model.parameters()))
                history.append({"step": step, "train_loss": round(float(loss.item()), 5), "val": vm})
                atomic_write_json(
                    {
                        "benchmark": args.benchmark,
                        "run_tag": args.run_tag,
                        "idm_mode": args.idm_mode,
                        "encoder_key": args.encoder_key,
                        "best_val": best_val,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "history": history,
                    },
                    run_dir / "metrics.json",
                )
                prior_str = f" prior={vm['reuse_knn_prior_only_mse10']:.5f}" if "reuse_knn_prior_only_mse10" in vm else ""
                print(
                    f"[E42 IDM:{args.benchmark}/{args.run_tag} step {step:5d}/{args.total_steps}] "
                    f"loss={loss.item():.4f} | val_single={vm['single_window_mse10']:.5f} "
                    f"val_ens={vm['ensemble_full_ep_mse10']:.5f} posMAE={vm['ensemble_full_ep_pos_mae']:.4f} "
                    f"grip={vm['ensemble_full_ep_grip_acc_pct']:.2f}%{prior_str} {'*BEST*' if is_best else ''}",
                    flush=True,
                )

        # Reload best EMA weights for pseudo-labeling
        pl = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(pl["model"], strict=True)

    if args.export_pseudo:
        generate_u95_pseudo_actions(model, data, encoder, s5_bank, pseudo_dir, device)

    return run_dir / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--idm-mode", type=str, required=True, choices=("vis_only", "enc_only", "reuse_idm"))
    p.add_argument("--encoder-key", type=str, default="e34_d")
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total-steps", type=int, default=6000)
    p.add_argument("--val-every", type=int, default=1500)
    p.add_argument("--val-eps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--bank-stride", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--vis-noise-std", type=float, default=0.03)
    p.add_argument("--export-pseudo", action="store_true")
    p.add_argument("--skip-train-if-ckpt", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_reuse_idm(parse_args())
