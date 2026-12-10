#!/usr/bin/env python3
"""E42 Whole-Video Anti-Causal Trajectory-Relational Behavior Encoder (`E42-WholeVid`).

Architecture & Fairness Guarantees:
  - Test-time input: STILL strictly the single official test RGB demo `D_test` (`T` frames -> `M`
    stride-16 clips `[c_0, c_16, ..., c_{T-1}]`). ZERO extra test demos, ZERO actions, ZERO task labels.
  - Output interface: EXACT `(M, 4, 768)` tensor (`op_dim = 384`, `ctx_dim = 384`), 100% drop-in
    compatible with unmodified `156.1M X_Res_Vis` (`e34.train_policy` / `E30ComboBatchedEngine` /
    `E29BatchedEngine`).
  - Core Architectural Innovation — Anti-Causal Lookahead Trajectory Attention (`0 <= j - i <= W`):
      Each clip `i` attends ONLY to itself and its future lookahead window `[i, i+1, ..., i+W]`
      (`W = 4` strides = +64 frames = 3.2s) with shift-invariant relative lookahead bias (ZERO
      absolute position encoding, ZERO backward attention `j < i`):
        * `Place B` / `Skill 2` segments are MATHEMATICALLY BLOCKED from seeing `Pick A` / `Skill 1`
          (`A_leak` eliminated by construction!).
        * Mid-transport / transition segments directly observe the upcoming `Place B` / `Skill 2`
          subgoal while remaining invariant to where the trajectory started!
  - Zero-initialized residual output projection: starts at exact `LocalBehaviorEncoder` identity
    at step 0.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e9.stage1_local_model import LocalBehaviorEncoder
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS

OP_DIM = 384


class AntiCausalRelAttnBlock(nn.Module):
    """Pre-LN Transformer block with strict Anti-Causal Lookahead mask (`0 <= j - i <= W`) & rel bias."""

    def __init__(self, d_model: int = 512, nhead: int = 8, ffn_dim: int = 1536, max_window: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.max_window = int(max_window)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        # Shift-invariant relative lookahead bias for offsets d in {0, 1, ..., max_window}
        self.rel_bias = nn.Parameter(torch.zeros(nhead, self.max_window + 1))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, M, D), pad_mask: (B, M) True where padded."""
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, M, 3, self.nhead, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        # (B, H, M, M)
        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)

        idx = torch.arange(M, device=x.device)
        diff = idx[None, :] - idx[:, None]  # diff[i, j] = j - i
        valid_rel = (diff >= 0) & (diff <= self.max_window)
        rel_idx = diff.clamp(0, self.max_window)
        # Add shift-invariant relative lookahead bias
        bias = self.rel_bias[:, rel_idx]  # (H, M, M)
        attn = attn + bias.unsqueeze(0)

        # Mask out past (j < i) and beyond lookahead window (j > i + W)
        attn = attn.masked_fill(~valid_rel[None, None, :, :], -1e4)
        if pad_mask is not None:
            # Never attend to padded keys; always keep self-token (j == i) valid to prevent NaN on padded rows
            key_invalid = pad_mask[:, None, None, :] & (~torch.eye(M, device=x.device, dtype=torch.bool)[None, None, :, :])
            attn = attn.masked_fill(key_invalid, -1e4)

        w = torch.softmax(attn, dim=-1)
        w = self.attn_drop(w)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, M, D)
        x = x + self.resid_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class AntiCausalTrajectoryEncoder(nn.Module):
    """Maps local operator sequence `z_op` `(B, M, 4, 384)` -> contextualized `(B, M, 4, 384)`.

    Operates STRICTLY in the embodiment-agnostic operator subspace `z_op` (`4 x 384 = 1536`),
    leaving scene/robot context `z_ctx` untouched — 100% cross-embodiment compatible (LIBERO /
    RLBench / DROID) and structurally immune to scene-texture leakage!
    """

    def __init__(
        self,
        num_tokens: int = NUM_BEHAVIOR_TOKENS,
        op_dim: int = OP_DIM,
        d_model: int = 512,
        num_layers: int = 3,
        nhead: int = 8,
        ffn_dim: int = 1536,
        lookahead_window: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.op_dim = int(op_dim)
        self.flat_dim = self.num_tokens * self.op_dim  # 1536
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.nhead = int(nhead)
        self.ffn_dim = int(ffn_dim)
        self.lookahead_window = int(lookahead_window)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.flat_dim),
            nn.Linear(self.flat_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [
                AntiCausalRelAttnBlock(
                    d_model=d_model,
                    nhead=nhead,
                    ffn_dim=ffn_dim,
                    max_window=lookahead_window,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, self.flat_dim)
        # Zero-init residual so step 0 starts at exact `b_loc` identity!
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def config_dict(self) -> Dict[str, Any]:
        return {
            "num_tokens": self.num_tokens,
            "op_dim": self.op_dim,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "nhead": self.nhead,
            "ffn_dim": self.ffn_dim,
            "lookahead_window": self.lookahead_window,
        }

    def forward_op(self, z_op_loc: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """z_op_loc: (B, M, 4, 384) -> contextualized z_op_traj: (B, M, 4, 384)."""
        B, M, K, E = z_op_loc.shape
        x = self.in_proj(z_op_loc.reshape(B, M, K * E))
        for blk in self.blocks:
            x = blk(x, pad_mask=pad_mask)
        delta = self.out_proj(self.out_norm(x)).reshape(B, M, K, E)
        out = z_op_loc + delta
        if pad_mask is not None:
            out = out.masked_fill(pad_mask[:, :, None, None], 0.0)
        return out

    def forward(self, b_loc: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """b_loc: (B, M, 4, 768) -> contextualized b_traj: (B, M, 4, 768), keeping `z_ctx` untouched."""
        z_op = self.forward_op(b_loc[:, :, :, : self.op_dim], pad_mask=pad_mask)
        z_ctx = b_loc[:, :, :, self.op_dim :]
        out = torch.cat([z_op, z_ctx], dim=-1)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask[:, :, None, None], 0.0)
        return out


class WholeVidBehaviorEncoder(nn.Module):
    """Unified Whole-Video Encoder = `LocalBehaviorEncoder` (42.55M) + `AntiCausalTrajectoryEncoder` (~9.7M)."""

    def __init__(self, local_encoder: LocalBehaviorEncoder, traj_encoder: AntiCausalTrajectoryEncoder):
        super().__init__()
        self.local_encoder = local_encoder
        self.traj_encoder = traj_encoder

    def forward(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Drop-in compatible with `encode_demo_clips_from_features`: `(M, 16, 2, 768)` -> `(M, 4, 768)`."""
        b_loc = self.local_encoder(clips_rgb, clip_pad_mask=clip_pad_mask)
        return self.traj_encoder(b_loc.unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def encode_demo_clips(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
        *,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        dev = next(self.local_encoder.parameters()).device
        amp = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda"))
        with amp:
            b_traj = self.forward(
                clips_rgb.to(dev),
                clip_pad_mask=clip_pad_mask.to(dev) if clip_pad_mask is not None else None,
            )
        return b_traj.float()


def load_wholevid_encoder(ckpt_path: Path | str, device: torch.device | str = "cuda:0") -> WholeVidBehaviorEncoder:
    """Load frozen `WholeVidBehaviorEncoder` from a `pretrain_wholevid_reuse.py` checkpoint."""
    dev = torch.device(device)
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    local_enc = LocalBehaviorEncoder(
        embed_dim=EMBED_DIM,
        num_layers=6,
        num_heads=NUM_HEADS,
        ffn_dim=4 * EMBED_DIM,
        max_window_len=LOCAL_WINDOW_LEN,
        num_cameras=2,
        num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
        dropout=0.1,
    )
    local_enc.load_state_dict(pl["local_encoder"], strict=True)
    traj_cfg = dict(pl["traj_encoder_config"])
    traj_enc = AntiCausalTrajectoryEncoder(**traj_cfg)
    traj_enc.load_state_dict(pl["traj_encoder"], strict=True)
    enc = WholeVidBehaviorEncoder(local_enc, traj_enc).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.no_grad()
def compute_wholevid_mem_b_and_stats(
    encoder: WholeVidBehaviorEncoder,
    *,
    frame_features: torch.Tensor,
    frame_offsets: torch.Tensor,
    ep_lengths: torch.Tensor,
    mem_ep_offsets: np.ndarray,
    mem_ep_lengths: np.ndarray,
    mem_anchor_eps: np.ndarray,
    mem_anchor_steps: np.ndarray,
    train_mem_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Precompute Whole-Video contextualized `mem_b` (fp16) per episode + exact train `(z_mean, s_c)`."""
    encoder.eval()
    total_mem = len(mem_anchor_eps)
    b_loc_all = torch.empty((total_mem, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float16, device=device)
    offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    eps_t = torch.from_numpy(mem_anchor_eps.astype(np.int64)).to(device)
    steps_t = torch.from_numpy(mem_anchor_steps.astype(np.int64)).to(device)
    for s in range(0, total_mem, batch_size):
        e = min(s + batch_size, total_mem)
        be = eps_t[s:e]
        bs_st = steps_t[s:e]
        fo = frame_offsets[be]
        el = ep_lengths[be]
        fr = bs_st[:, None] + offs[None, :]
        pad = fr >= el[:, None]
        safe = torch.minimum(fr, (el - 1)[:, None])
        clips = frame_features[fo[:, None] + safe].float().masked_fill(pad[:, :, None, None], 0.0)
        with amp_ctx:
            b_loc_all[s:e] = encoder.local_encoder(clips, clip_pad_mask=pad).half()

    # Pass episodes in padded batches through `traj_encoder` (exact match to single-demo inference!)
    mem_b = torch.empty_like(b_loc_all)
    n_eps = len(mem_ep_offsets)
    ep_bs = 128
    for s in range(0, n_eps, ep_bs):
        e = min(s + ep_bs, n_eps)
        lens = mem_ep_lengths[s:e]
        offs_e = mem_ep_offsets[s:e]
        M_max = int(lens.max())
        if M_max <= 0:
            continue
        m_grid = np.arange(M_max, dtype=np.int64)[None, :]
        pad_np = m_grid >= lens[:, None]
        safe_m = np.minimum(m_grid, np.maximum(0, lens - 1)[:, None])
        g_idx = torch.from_numpy(offs_e[:, None] + safe_m).to(device)
        pad_t = torch.from_numpy(pad_np).to(device)
        b_in = b_loc_all[g_idx].float().masked_fill(pad_t[:, :, None, None], 0.0)
        with amp_ctx:
            b_out = encoder.traj_encoder(b_in, pad_mask=pad_t).half()
        for i in range(e - s):
            L = int(lens[i])
            if L > 0:
                o = int(offs_e[i])
                mem_b[o : o + L] = b_out[i, :L]

    # Exact float64 training-fold `(z_mean, s_c)` (zero val/test leakage!)
    tr_idx = torch.from_numpy(np.flatnonzero(train_mem_mask)).to(device)
    acc_sum = torch.zeros((NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float64, device=device)
    for s in range(0, len(tr_idx), 4096):
        acc_sum += mem_b[tr_idx[s : s + 4096]].double().sum(dim=0)
    z_mean_64 = (acc_sum / float(len(tr_idx))).unsqueeze(0)  # (1, 4, 768)
    sq_sum = 0.0
    for s in range(0, len(tr_idx), 4096):
        diff = mem_b[tr_idx[s : s + 4096]].double() - z_mean_64
        sq_sum += float(diff.square().sum().item())
    s_c = float(math.sqrt(sq_sum / float(len(tr_idx) * NUM_BEHAVIOR_TOKENS * EMBED_DIM)))
    return mem_b, z_mean_64.float().cpu(), s_c
