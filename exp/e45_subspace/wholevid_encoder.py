#!/usr/bin/env python3
"""E45 Residual Whole-Video Trajectory Encoder with Optional Slot-0 Continuation Gate.

Architecture invariants (preserved from E42 `WholeVidBehaviorEncoder`):
  - Single test RGB demo input `(M, 16, 2, 768)` -> exact `(M, 4, 768)` output (`op_dim=384`,
    `ctx_dim=384`), 100% drop-in compatible with unmodified `156.1M X_Res_Vis`.
  - Residual formulation: `z_op = z_op_loc + T_traj(z_op_loc)`, zero-initialized residual
    output projection (`out_proj`), `z_ctx` untouched.
  - Strict anti-causal lookahead attention (`0 <= j - m <= W`) with shift-invariant relative
    lookahead bias (zero backward attention `j < m`).
  - Optional dynamic boundary gate (`use_bgate=True` for `e45_subspace_bgate_w6`):
      * 2-layer MLP continuation gate on **Slot-0 local features** `h_t = z_op_loc[..., 0, :]`:
        `c_t = sigmoid(MLP([h_t, h_{t+1}, h_{t+1} - h_t]))`, output bias initialized to `+2.0`.
      * Reuses FP32 cumulative log-continuation `compute_log_cum_bias_fp32` and
        `AntiCausalGatedAttnBlock` from git-tracked `exp/e44/wholevid_encoder.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from e9.stage1_local_model import LocalBehaviorEncoder
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e44.wholevid_encoder import AntiCausalGatedAttnBlock, compute_log_cum_bias_fp32

OP_DIM = 384


class Slot0ContinuationGate(nn.Module):
    """2-layer MLP predicting continuation probability `c_t in (0, 1)` on Slot-0 local features."""

    def __init__(self, op_dim: int = OP_DIM, hidden_dim: int = 384, init_bias: float = 2.0):
        super().__init__()
        in_dim = 3 * int(op_dim)
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, int(hidden_dim))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(hidden_dim), 1)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.fc2.bias, float(init_bias))

    def forward(self, z_op_loc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """z_op_loc: (B, M, 4, 384) -> (c_logits, c_probs) each FP32 of shape (B, M-1)."""
        B, M = z_op_loc.shape[:2]
        if M <= 1:
            empty = torch.empty((B, 0), dtype=torch.float32, device=z_op_loc.device)
            return empty, empty
        # Strictly Slot-0 local features (B, M, 384)
        h = z_op_loc[:, :, 0, :].float()
        h0 = h[:, :-1]
        h1 = h[:, 1:]
        feat = torch.cat([h0, h1, h1 - h0], dim=-1)  # (B, M-1, 1152)
        logits = self.fc2(self.act(self.fc1(self.norm(feat)))).squeeze(-1).float()
        probs = torch.sigmoid(logits)
        return logits, probs


class E45TrajectoryEncoder(nn.Module):
    """Residual anti-causal trajectory encoder (`z_op = z_op_loc + delta`, `z_ctx` untouched)."""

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
        use_bgate: bool = False,
        gate_hidden_dim: int = 384,
        gate_init_bias: float = 2.0,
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
        self.use_bgate = bool(use_bgate)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.gate_init_bias = float(gate_init_bias)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.flat_dim),
            nn.Linear(self.flat_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.blocks = nn.ModuleList(
            [
                AntiCausalGatedAttnBlock(
                    d_model=self.d_model,
                    nhead=self.nhead,
                    ffn_dim=self.ffn_dim,
                    max_window=self.lookahead_window,
                    dropout=dropout,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.flat_dim)
        # Zero-initialized residual output projection -> step 0 is exact local base identity
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.gate: Optional[Slot0ContinuationGate] = (
            Slot0ContinuationGate(
                op_dim=self.op_dim,
                hidden_dim=self.gate_hidden_dim,
                init_bias=self.gate_init_bias,
            )
            if self.use_bgate
            else None
        )

    def config_dict(self) -> Dict[str, Any]:
        return {
            "num_tokens": self.num_tokens,
            "op_dim": self.op_dim,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "nhead": self.nhead,
            "ffn_dim": self.ffn_dim,
            "lookahead_window": self.lookahead_window,
            "use_bgate": self.use_bgate,
            "gate_hidden_dim": self.gate_hidden_dim,
            "gate_init_bias": self.gate_init_bias,
        }

    def forward_op_with_aux(
        self,
        z_op_loc: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """z_op_loc: (B, M, 4, 384) -> (z_op_out (B, M, 4, 384), aux dict)."""
        B, M, K, E = z_op_loc.shape
        gate_bias_fp32: Optional[torch.Tensor] = None
        aux: Dict[str, torch.Tensor] = {}
        if self.gate is not None:
            c_logits, c_probs = self.gate(z_op_loc)
            gate_bias_fp32 = compute_log_cum_bias_fp32(c_probs, pad_mask=pad_mask, eps=1e-4)
            aux["c_logits"] = c_logits
            aux["c_probs"] = c_probs
            aux["gate_bias_fp32"] = gate_bias_fp32

        x = self.in_proj(z_op_loc.reshape(B, M, K * E))
        for blk in self.blocks:
            x = blk(x, gate_bias_fp32=gate_bias_fp32, pad_mask=pad_mask)
        delta = self.out_proj(self.out_norm(x)).reshape(B, M, K, E)
        out = z_op_loc + delta
        if pad_mask is not None:
            out = out.masked_fill(pad_mask[:, :, None, None], 0.0)
        return out, aux

    def forward_op(self, z_op_loc: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out, _ = self.forward_op_with_aux(z_op_loc, pad_mask=pad_mask)
        return out

    def forward(self, b_loc: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """b_loc: (B, M, 4, 768) -> contextualized (B, M, 4, 768), leaving `z_ctx` untouched."""
        z_op = self.forward_op(b_loc[:, :, :, : self.op_dim], pad_mask=pad_mask)
        z_ctx = b_loc[:, :, :, self.op_dim :]
        out = torch.cat([z_op, z_ctx], dim=-1)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask[:, :, None, None], 0.0)
        return out


class E45WholeVidEncoder(nn.Module):
    """Drop-in Whole-Video Encoder = frozen `LocalBehaviorEncoder` + `E45TrajectoryEncoder`."""

    def __init__(self, local_encoder: LocalBehaviorEncoder, traj_encoder: E45TrajectoryEncoder):
        super().__init__()
        self.local_encoder = local_encoder
        self.traj_encoder = traj_encoder

    @property
    def lookahead_window(self) -> int:
        return int(self.traj_encoder.lookahead_window)

    @property
    def use_bgate(self) -> bool:
        return bool(self.traj_encoder.use_bgate)

    def encode_local(
        self, clips_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clips_rgb, clip_pad_mask=clip_pad_mask)

    def apply_traj_and_post(
        self, b_loc_batch: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compatible with `e43.audit_leakage_e43` (`encode_combo_folds`, `compute_prefix_swap_drift`)."""
        return self.traj_encoder(b_loc_batch, pad_mask=pad_mask)

    def forward(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Drop-in compatible with `encode_demo_clips_from_features`: `(M, 16, 2, 768) -> (M, 4, 768)`."""
        b_loc = self.encode_local(clips_rgb, clip_pad_mask=clip_pad_mask)
        return self.apply_traj_and_post(b_loc.unsqueeze(0)).squeeze(0)

    @torch.no_grad()
    def encode_demo_clips(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
        *,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        dev = next(self.local_encoder.parameters()).device
        amp = torch.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda")
        )
        with amp:
            b_traj = self.forward(
                clips_rgb.to(dev),
                clip_pad_mask=clip_pad_mask.to(dev) if clip_pad_mask is not None else None,
            )
        return b_traj.float()


def load_e45_encoder(ckpt_path: Path | str, device: torch.device | str = "cuda:0") -> E45WholeVidEncoder:
    """Load frozen `E45WholeVidEncoder` from an E45 pretraining checkpoint."""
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
    traj_enc = E45TrajectoryEncoder(**traj_cfg)
    traj_enc.load_state_dict(pl["traj_encoder"], strict=True)
    enc = E45WholeVidEncoder(local_enc, traj_enc).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.no_grad()
def compute_e45_mem_b_and_stats(
    encoder: E45WholeVidEncoder,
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
            b_loc_all[s:e] = encoder.encode_local(clips, clip_pad_mask=pad).half()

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
            b_out = encoder.apply_traj_and_post(b_in, pad_mask=pad_t).half()
        for i in range(e - s):
            L = int(lens[i])
            if L > 0:
                o = int(offs_e[i])
                mem_b[o : o + L] = b_out[i, :L]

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
