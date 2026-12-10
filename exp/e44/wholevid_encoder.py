#!/usr/bin/env python3
"""E44 Dynamic Boundary-Gated & Ordered-Slot Trajectory Behavior Encoder.

Supports both E44 vertical study arms under a single drop-in `(M, 4, 768)` interface:
  - Arm A (`ordered_slots=False`, `e44_bgate_frozen`):
      * Continuation gate MLP on mean-pooled local operator tokens `h_t = mean_s z_op_loc[t, s]`:
        `c_t = sigmoid(MLP([h_t, h_{t+1}, h_{t+1} - h_t]))` (output bias initialized to +2.0).
      * FP32 log-cumulative anti-causal attention bias `B_{m, j} = sum_{s=m}^{j-1} log(clamp(c_s, 1e-4))`
        added to `T_traj` attention logits (`0 <= j - m <= W_max`) in both clean and stitched passes.
  - Arm B (`ordered_slots=True`, `e44_bgate_ordered`):
      * Builds directly on Arm A while preserving exported `z_op` shape `(4, 384)`.
      * Causal slot mask (`s_k <= s_q`, so Slot 0 does not attend to Slots 1-3) paired with
        anti-causal temporal mask + FP32 log-cumulative bias `B_{m, j}`.
      * Slot 0 (`z_core`): 4-D Finite Scalar Quantization (`levels=[8, 5, 5, 5]`, STE) projected
        back to 384-D. Slots 1-3 (`z_detail`): continuous 384-D tokens.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e9.stage1_local_model import LocalBehaviorEncoder
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS

OP_DIM = 384


class ContinuationGate(nn.Module):
    """2-layer MLP predicting transition continuation probability `c_t in (0, 1)` for `t -> t+1`."""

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
        h = z_op_loc.float().mean(dim=2)  # (B, M, 384)
        h0 = h[:, :-1]
        h1 = h[:, 1:]
        feat = torch.cat([h0, h1, h1 - h0], dim=-1)  # (B, M-1, 1152)
        logits = self.fc2(self.act(self.fc1(self.norm(feat)))).squeeze(-1).float()
        probs = torch.sigmoid(logits)
        return logits, probs


def compute_log_cum_bias_fp32(
    c_probs: torch.Tensor,
    pad_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute FP32 anti-causal log-cumulative bias `B_{m, j} = sum_{s=m}^{j-1} log(clamp(c_s, eps))`.

    Args:
        c_probs: (B, M-1) continuation probabilities in (0, 1).
        pad_mask: Optional (B, M) bool tensor (True where padded).
    Returns:
        B_mat: (B, M, M) FP32 tensor with `B_{m, m} = 0` and `B_{m, j} <= 0` for `j >= m`.
    """
    B = c_probs.shape[0]
    M = c_probs.shape[1] + 1
    dev = c_probs.device
    prefix = torch.zeros((B, M), dtype=torch.float32, device=dev)
    if M > 1:
        log_c = torch.log(c_probs.float().clamp(min=eps, max=1.0))
        if pad_mask is not None:
            log_c = log_c.masked_fill(pad_mask[:, 1:], 0.0)
        prefix[:, 1:] = torch.cumsum(log_c, dim=1)
    # B_{m, j} = prefix[j] - prefix[m]
    return prefix[:, None, :] - prefix[:, :, None]


class FiniteScalarQuantizer(nn.Module):
    """Finite Scalar Quantization (levels=[8, 5, 5, 5], 1000 codes) with straight-through estimator."""

    def __init__(
        self,
        op_dim: int = OP_DIM,
        levels: Sequence[int] = (8, 5, 5, 5),
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.op_dim = int(op_dim)
        self.levels = tuple(int(v) for v in levels)
        self.code_dim = len(self.levels)
        self.codebook_size = int(math.prod(self.levels))

        self.down = nn.Sequential(
            nn.LayerNorm(self.op_dim),
            nn.Linear(self.op_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.code_dim),
        )
        self.up = nn.Sequential(
            nn.Linear(self.code_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.op_dim),
        )
        levels_f = torch.tensor(self.levels, dtype=torch.float32)
        basis = []
        acc = 1
        for lv in self.levels:
            basis.append(acc)
            acc *= lv
        self.register_buffer("levels_f", levels_f, persistent=False)
        self.register_buffer("basis", torch.tensor(basis, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """x: (..., op_dim) -> (x_quantized (..., op_dim), code_idx (...) long)."""
        u = self.down(x.float())  # (..., 4)
        max_idx = self.levels_f - 1.0  # [7, 4, 4, 4]
        s = max_idx * torch.sigmoid(u)
        q = torch.round(s)
        q_ste = s + (q - s).detach()
        q_norm = 2.0 * q_ste / max_idx - 1.0  # strictly in [-1, 1]
        code_idx = (q.long() * self.basis).sum(dim=-1)
        out = self.up(q_norm).to(x.dtype)
        return out, code_idx


class AntiCausalGatedAttnBlock(nn.Module):
    """Pre-LN Transformer block with anti-causal lookahead (`0 <= j - m <= W`) + FP32 boundary bias."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        ffn_dim: int = 1536,
        max_window: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead
        self.max_window = int(max_window)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rel_bias = nn.Parameter(torch.zeros(self.nhead, self.max_window + 1))

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(ffn_dim), self.d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        gate_bias_fp32: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: (B, M, D), gate_bias_fp32: (B, M, M) FP32, pad_mask: (B, M)."""
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, M, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)

        idx = torch.arange(M, device=x.device)
        diff = idx[None, :] - idx[:, None]  # diff[m, j] = j - m
        valid_rel = (diff >= 0) & (diff <= self.max_window)
        rel_idx = diff.clamp(0, self.max_window)
        attn = attn + self.rel_bias[:, rel_idx].float().unsqueeze(0)

        if gate_bias_fp32 is not None:
            attn = attn + gate_bias_fp32[:, None, :, :]

        attn = attn.masked_fill(~valid_rel[None, None, :, :], -1e9)
        if pad_mask is not None:
            eye = torch.eye(M, device=x.device, dtype=torch.bool)
            key_invalid = pad_mask[:, None, None, :] & (~eye[None, None, :, :])
            attn = attn.masked_fill(key_invalid, -1e9)

        w = torch.softmax(attn, dim=-1).to(v.dtype)
        w = self.attn_drop(w)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, M, D)
        x = x + self.resid_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class OrderedSlotAntiCausalBlock(nn.Module):
    """Joint `(time m, slot s)` Pre-LN Transformer block with:
      1. Anti-causal temporal window (`0 <= j - m <= W_max`) + FP32 log-cumulative bias `B_{m, j}`.
      2. Causal slot mask (`s_k <= s_q`), so Slot 0 (`z_core`) never attends to Slots 1-3 (`z_detail`).
    """

    def __init__(
        self,
        d_slot: int = 384,
        nhead: int = 8,
        ffn_dim: int = 1024,
        num_slots: int = NUM_BEHAVIOR_TOKENS,
        max_window: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_slot % nhead == 0
        self.d_slot = int(d_slot)
        self.nhead = int(nhead)
        self.head_dim = self.d_slot // self.nhead
        self.num_slots = int(num_slots)
        self.max_window = int(max_window)

        self.norm1 = nn.LayerNorm(self.d_slot)
        self.qkv = nn.Linear(self.d_slot, 3 * self.d_slot)
        self.proj = nn.Linear(self.d_slot, self.d_slot)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        self.rel_time_bias = nn.Parameter(torch.zeros(self.nhead, self.max_window + 1))
        self.slot_pair_bias = nn.Parameter(torch.zeros(self.nhead, self.num_slots, self.num_slots))

        self.norm2 = nn.LayerNorm(self.d_slot)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_slot, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(ffn_dim), self.d_slot),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        gate_bias_fp32: Optional[torch.Tensor] = None,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: (B, M, S, D_slot), gate_bias_fp32: (B, M, M) FP32, pad_mask: (B, M)."""
        B, M, S, D = x.shape
        N = M * S
        x_flat = x.reshape(B, N, D)
        h = self.norm1(x_flat)
        qkv = self.qkv(h).reshape(B, N, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, N, hd)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.reshape(B, self.nhead, M, S, M, S)

        t_idx = torch.arange(M, device=x.device)
        diff = t_idx[None, :] - t_idx[:, None]  # (M, M) = j - m
        valid_time = (diff >= 0) & (diff <= self.max_window)  # (M, M)
        rel_idx = diff.clamp(0, self.max_window)

        s_idx = torch.arange(S, device=x.device)
        valid_slot = s_idx[None, :] <= s_idx[:, None]  # (S_q, S_k): causal slot mask (Slot 0 -> Slot 0 only)

        # Add relative temporal bias + slot-pair bias + FP32 log-cumulative gate bias
        time_b = self.rel_time_bias[:, rel_idx].float()  # (H, M, M)
        slot_b = self.slot_pair_bias.float()             # (H, S, S)
        attn = attn + time_b[None, :, :, None, :, None] + slot_b[None, :, None, :, None, :]
        if gate_bias_fp32 is not None:
            attn = attn + gate_bias_fp32[:, None, :, None, :, None]

        # Combined anti-causal time + causal slot mask
        valid = valid_time[:, None, :, None] & valid_slot[None, :, None, :]  # (M, S, M, S)
        attn = attn.masked_fill(~valid[None, None, :, :, :, :], -1e9)

        if pad_mask is not None:
            # Mask padded key timesteps `j`, keeping exact self `(m == j) & (s_q == s_k)` valid
            t_eye = torch.eye(M, device=x.device, dtype=torch.bool)
            s_eye = torch.eye(S, device=x.device, dtype=torch.bool)
            self_mask = t_eye[:, None, :, None] & s_eye[None, :, None, :]
            key_pad = pad_mask[:, None, None, None, :, None] & (~self_mask[None, None, :, :, :, :])
            attn = attn.masked_fill(key_pad, -1e9)

        attn = attn.reshape(B, self.nhead, N, N)
        w = torch.softmax(attn, dim=-1).to(v.dtype)
        w = self.attn_drop(w)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, N, D)
        x_flat = x_flat + self.resid_drop(self.proj(out))
        x_flat = x_flat + self.ffn(self.norm2(x_flat))
        return x_flat.reshape(B, M, S, D)


class BoundaryGatedTrajectoryEncoder(nn.Module):
    """E44 Trajectory Encoder supporting Arm A (`ordered_slots=False`) and Arm B (`ordered_slots=True`)."""

    def __init__(
        self,
        num_tokens: int = NUM_BEHAVIOR_TOKENS,
        op_dim: int = OP_DIM,
        d_model: int = 512,
        num_layers: int = 3,
        nhead: int = 8,
        ffn_dim: int = 1536,
        lookahead_window: int = 6,
        dropout: float = 0.1,
        gate_hidden_dim: int = 384,
        gate_init_bias: float = 2.0,
        ordered_slots: bool = False,
        d_slot: int = 512,
        slot_ffn_dim: int = 1536,
        fsq_levels: Sequence[int] = (8, 5, 5, 5),
        fsq_hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.op_dim = int(op_dim)
        self.flat_dim = self.num_tokens * self.op_dim
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.nhead = int(nhead)
        self.ffn_dim = int(ffn_dim)
        self.lookahead_window = int(lookahead_window)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.gate_init_bias = float(gate_init_bias)
        self.ordered_slots = bool(ordered_slots)
        self.d_slot = int(d_slot)
        self.slot_ffn_dim = int(slot_ffn_dim)
        self.fsq_levels = tuple(int(v) for v in fsq_levels)
        self.fsq_hidden_dim = int(fsq_hidden_dim)

        self.gate = ContinuationGate(op_dim=self.op_dim, hidden_dim=self.gate_hidden_dim, init_bias=self.gate_init_bias)

        if not self.ordered_slots:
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
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            self.fsq = None
        else:
            self.slot_in_proj = nn.Sequential(
                nn.LayerNorm(self.op_dim),
                nn.Linear(self.op_dim, self.d_slot),
            )
            self.slot_emb = nn.Parameter(torch.zeros(1, 1, self.num_tokens, self.d_slot))
            nn.init.normal_(self.slot_emb, std=0.02)
            self.blocks = nn.ModuleList(
                [
                    OrderedSlotAntiCausalBlock(
                        d_slot=self.d_slot,
                        nhead=self.nhead,
                        ffn_dim=self.slot_ffn_dim,
                        num_slots=self.num_tokens,
                        max_window=self.lookahead_window,
                        dropout=dropout,
                    )
                    for _ in range(self.num_layers)
                ]
            )
            self.out_norm = nn.LayerNorm(self.d_slot)
            self.slot_out_proj = nn.Linear(self.d_slot, self.op_dim)
            nn.init.zeros_(self.slot_out_proj.weight)
            nn.init.zeros_(self.slot_out_proj.bias)
            self.fsq = FiniteScalarQuantizer(
                op_dim=self.op_dim,
                levels=self.fsq_levels,
                hidden_dim=self.fsq_hidden_dim,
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
            "gate_hidden_dim": self.gate_hidden_dim,
            "gate_init_bias": self.gate_init_bias,
            "ordered_slots": self.ordered_slots,
            "d_slot": self.d_slot,
            "slot_ffn_dim": self.slot_ffn_dim,
            "fsq_levels": list(self.fsq_levels),
            "fsq_hidden_dim": self.fsq_hidden_dim,
        }

    def forward_op_with_aux(
        self,
        z_op_loc: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """z_op_loc: (B, M, 4, 384) -> (z_op_out (B, M, 4, 384), aux dict)."""
        B, M, K, E = z_op_loc.shape
        c_logits, c_probs = self.gate(z_op_loc)
        gate_bias_fp32 = compute_log_cum_bias_fp32(c_probs, pad_mask=pad_mask)

        aux: Dict[str, torch.Tensor] = {
            "c_logits": c_logits,
            "c_probs": c_probs,
            "gate_bias_fp32": gate_bias_fp32,
        }

        if not self.ordered_slots:
            x = self.in_proj(z_op_loc.reshape(B, M, K * E))
            for blk in self.blocks:
                x = blk(x, gate_bias_fp32=gate_bias_fp32, pad_mask=pad_mask)
            delta = self.out_proj(self.out_norm(x)).reshape(B, M, K, E)
            out = z_op_loc + delta
        else:
            x = self.slot_in_proj(z_op_loc) + self.slot_emb.to(z_op_loc.dtype)
            for blk in self.blocks:
                x = blk(x, gate_bias_fp32=gate_bias_fp32, pad_mask=pad_mask)
            delta = self.slot_out_proj(self.out_norm(x))  # (B, M, 4, 384)
            h_res = z_op_loc + delta
            # Slot 0 (`z_core`): strictly quantized through 4-D FSQ [8, 5, 5, 5] with STE
            assert self.fsq is not None
            z_core, code_idx = self.fsq(h_res[:, :, 0])
            # Slots 1-3 (`z_detail`): continuous 384-D tokens
            z_detail = h_res[:, :, 1:]
            out = torch.cat([z_core.unsqueeze(2), z_detail], dim=2)
            aux["fsq_code_idx"] = code_idx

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


class E44WholeVidEncoder(nn.Module):
    """Drop-in Whole-Video Encoder = frozen `LocalBehaviorEncoder` + `BoundaryGatedTrajectoryEncoder`."""

    def __init__(
        self,
        local_encoder: LocalBehaviorEncoder,
        traj_encoder: BoundaryGatedTrajectoryEncoder,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.traj_encoder = traj_encoder

    @property
    def lookahead_window(self) -> int:
        return int(self.traj_encoder.lookahead_window)

    def encode_local(
        self, clips_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clips_rgb, clip_pad_mask=clip_pad_mask)

    def encode_episode_from_local(
        self, b_loc: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.traj_encoder(b_loc, pad_mask=pad_mask)

    def forward(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b_loc = self.encode_local(clips_rgb, clip_pad_mask=clip_pad_mask)
        return self.encode_episode_from_local(b_loc.unsqueeze(0)).squeeze(0)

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


def load_e44_encoder(ckpt_path: Path | str, device: torch.device | str = "cuda:0") -> E44WholeVidEncoder:
    """Load frozen `E44WholeVidEncoder` from an E44 pretraining checkpoint."""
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
    traj_enc = BoundaryGatedTrajectoryEncoder(**traj_cfg)
    traj_enc.load_state_dict(pl["traj_encoder"], strict=True)
    enc = E44WholeVidEncoder(local_enc, traj_enc).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.no_grad()
def compute_e44_mem_b_and_stats(
    encoder: E44WholeVidEncoder,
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
            b_out = encoder.encode_episode_from_local(b_in, pad_mask=pad_t).half()
        for i in range(e - s):
            L = int(lens[i])
            if L > 0:
                o = int(offs_e[i])
                mem_b[o : o + L] = b_out[i, :L]

    tr_idx = torch.from_numpy(np.flatnonzero(train_mem_mask)).to(device)
    acc_sum = torch.zeros((NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float64, device=device)
    for s in range(0, len(tr_idx), 4096):
        acc_sum += mem_b[tr_idx[s : s + 4096]].double().sum(dim=0)
    z_mean_64 = (acc_sum / float(len(tr_idx))).unsqueeze(0)
    sq_sum = 0.0
    for s in range(0, len(tr_idx), 4096):
        diff = mem_b[tr_idx[s : s + 4096]].double() - z_mean_64
        sq_sum += float(diff.square().sum().item())
    s_c = float(math.sqrt(sq_sum / float(len(tr_idx) * NUM_BEHAVIOR_TOKENS * EMBED_DIM)))
    return mem_b, z_mean_64.float().cpu(), s_c
