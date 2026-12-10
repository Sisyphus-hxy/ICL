#!/usr/bin/env python3
"""E43 Whole-Video Anti-Causal Trajectory-Relational Behavior Encoder.

Extends E42's `WholeVidBehaviorEncoder` with two clean, modular capabilities while keeping
the exact `(M, 16, 2, 768) -> (M, 4, 768)` interface 100% drop-in compatible with unmodified
`156.1M X_Res_Vis` (`e30.eval_combination_cl`, `e21.eval_closed_loop`):
  1. Optional `TopLoRA` on `LocalBehaviorEncoder`'s top-K Transformer blocks (`z_op` branch ONLY,
     leaving frozen `z_ctx` mathematically bit-identical to the base `LocalBehaviorEncoder`).
  2. Optional closed-form post-hoc oblique `LEACE` projection `(P_leace, mu_leace)` applied strictly
     to the exported `z_op` subspace (`4 * 384 = 1536`), leaving `z_ctx` untouched.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e9.stage1_local_model import LocalBehaviorEncoder
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS

OP_DIM = 384


class LoRALinearDelta(nn.Module):
    """Low-rank residual adapter `scale * (x @ A.T @ B.T)` with zero-initialized `B`."""

    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.scale = float(alpha) / float(max(1, rank))
        self.A = nn.Linear(self.in_features, self.rank, bias=False)
        self.B = nn.Linear(self.rank, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x)) * self.scale


class TopBlockOpLoRAAdapter(nn.Module):
    """Rank-r LoRA wrapper around the top `num_top_layers` TransformerEncoderLayers of
    `LocalBehaviorEncoder`, producing an adapted `z_op` while keeping `z_ctx` frozen.
    """

    def __init__(
        self,
        local_encoder: LocalBehaviorEncoder,
        num_top_layers: int = 2,
        rank: int = 16,
        alpha: float = 16.0,
    ):
        super().__init__()
        total_layers = len(local_encoder.transformer.layers)
        assert 1 <= num_top_layers <= total_layers
        self.num_top_layers = int(num_top_layers)
        self.start_layer = total_layers - self.num_top_layers
        self.rank = int(rank)
        self.alpha = float(alpha)

        self.q_loras = nn.ModuleList()
        self.k_loras = nn.ModuleList()
        self.v_loras = nn.ModuleList()
        self.out_loras = nn.ModuleList()
        self.ff1_loras = nn.ModuleList()
        self.ff2_loras = nn.ModuleList()
        for idx in range(self.start_layer, total_layers):
            layer: nn.TransformerEncoderLayer = local_encoder.transformer.layers[idx]
            d = layer.linear1.in_features
            ff = layer.linear1.out_features
            self.q_loras.append(LoRALinearDelta(d, d, rank=rank, alpha=alpha))
            self.k_loras.append(LoRALinearDelta(d, d, rank=rank, alpha=alpha))
            self.v_loras.append(LoRALinearDelta(d, d, rank=rank, alpha=alpha))
            self.out_loras.append(LoRALinearDelta(d, d, rank=rank, alpha=alpha))
            self.ff1_loras.append(LoRALinearDelta(d, ff, rank=rank, alpha=alpha))
            self.ff2_loras.append(LoRALinearDelta(ff, d, rank=rank, alpha=alpha))

    def config_dict(self) -> Dict[str, Any]:
        return {
            "num_top_layers": self.num_top_layers,
            "rank": self.rank,
            "alpha": self.alpha,
        }

    def _run_lora_layer(
        self,
        layer: nn.TransformerEncoderLayer,
        li: int,
        x: torch.Tensor,
        full_pad_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # Exact Pre-LN TransformerEncoderLayer forward + rank-r LoRA residuals
        B, S, D = x.shape
        h = layer.norm1(x)
        mha = layer.self_attn
        nhead = mha.num_heads
        head_dim = D // nhead

        qkv = F.linear(h, mha.in_proj_weight, mha.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q + self.q_loras[li](h)
        k = k + self.k_loras[li](h)
        v = v + self.v_loras[li](h)

        q = q.reshape(B, S, nhead, head_dim).transpose(1, 2)
        k = k.reshape(B, S, nhead, head_dim).transpose(1, 2)
        v = v.reshape(B, S, nhead, head_dim).transpose(1, 2)

        attn_mask = None
        if full_pad_mask is not None:
            # True where masked out -> float additive mask matching PyTorch MHA semantics
            attn_mask = torch.zeros((B, 1, 1, S), dtype=q.dtype, device=q.device)
            attn_mask = attn_mask.masked_fill(full_pad_mask[:, None, None, :], float("-inf"))

        drop_p = float(mha.dropout) if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        attn_out = attn_out.transpose(1, 2).reshape(B, S, D)
        proj_out = F.linear(attn_out, mha.out_proj.weight, mha.out_proj.bias) + self.out_loras[li](attn_out)
        x = x + layer.dropout1(proj_out)

        h2 = layer.norm2(x)
        ff_h = layer.linear1(h2) + self.ff1_loras[li](h2)
        ff_h = layer.activation(ff_h)
        ff_h = layer.dropout(ff_h)
        ff_out = layer.linear2(ff_h) + self.ff2_loras[li](ff_h)
        x = x + layer.dropout2(ff_out)
        return x

    def forward_from_hidden(
        self,
        local_encoder: LocalBehaviorEncoder,
        h_mid: torch.Tensor,
        full_pad_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Runs LoRA top layers on `h_mid` (output of frozen layers `0..start_layer-1`) -> adapted `z_op` `(B, 4, 384)`."""
        x = h_mid
        for li, idx in enumerate(range(self.start_layer, len(local_encoder.transformer.layers))):
            x = self._run_lora_layer(local_encoder.transformer.layers[idx], li, x, full_pad_mask)
        b_all = local_encoder.out_norm(x[:, : local_encoder.num_behavior_tokens, :])
        return b_all[:, :, :OP_DIM]


def encode_local_with_optional_lora(
    local_encoder: LocalBehaviorEncoder,
    clips_rgb: torch.Tensor,
    clip_pad_mask: Optional[torch.Tensor] = None,
    op_lora: Optional[TopBlockOpLoRAAdapter] = None,
) -> torch.Tensor:
    """Runs `LocalBehaviorEncoder` and, when `op_lora` is provided, replaces ONLY `z_op` (`[:, :, :384]`)
    with the LoRA-adapted top-block output while keeping `z_ctx` (`[:, :, 384:]`) bit-identical to frozen base."""
    if op_lora is None:
        return local_encoder(clips_rgb, clip_pad_mask=clip_pad_mask)

    B, L, C, D = clips_rgb.shape
    with torch.no_grad():
        x = local_encoder.in_norm(clips_rgb)
        x = x + local_encoder.temporal_pos_emb[:, :L, :, :] + local_encoder.camera_emb
        full_pad_mask: Optional[torch.Tensor] = None
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=x.device, dtype=torch.bool)
            x = x.masked_fill(pad_b[:, :, None, None], 0.0)
            video_pad_mask = pad_b.unsqueeze(-1).expand(B, L, C).reshape(B, L * C)
            lat_pad_mask = torch.zeros((B, local_encoder.num_behavior_tokens), device=x.device, dtype=torch.bool)
            full_pad_mask = torch.cat([lat_pad_mask, video_pad_mask], dim=1)
        video_tokens = x.reshape(B, L * C, D)
        lat_tokens = local_encoder.behavior_tokens.expand(B, local_encoder.num_behavior_tokens, D).to(
            dtype=video_tokens.dtype
        )
        seq = torch.cat([lat_tokens, video_tokens], dim=1)
        for idx in range(op_lora.start_layer):
            seq = local_encoder.transformer.layers[idx](seq, src_key_padding_mask=full_pad_mask)
        h_mid = seq.detach()

        # Frozen base path for bit-identical `z_ctx`
        x_base = h_mid
        for idx in range(op_lora.start_layer, len(local_encoder.transformer.layers)):
            x_base = local_encoder.transformer.layers[idx](x_base, src_key_padding_mask=full_pad_mask)
        z_ctx = local_encoder.out_norm(x_base[:, : local_encoder.num_behavior_tokens, :])[:, :, OP_DIM:]

    z_op = op_lora.forward_from_hidden(local_encoder, h_mid, full_pad_mask)
    return torch.cat([z_op, z_ctx.to(dtype=z_op.dtype)], dim=-1)


class AntiCausalRelAttnBlock(nn.Module):
    """Pre-LN Transformer block with strict Anti-Causal Lookahead mask (`0 <= j - i <= W`) & rel bias."""

    def __init__(self, d_model: int = 512, nhead: int = 8, ffn_dim: int = 1536, max_window: int = 6, dropout: float = 0.1):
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
        B, M, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, M, 3, self.nhead, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)

        idx = torch.arange(M, device=x.device)
        diff = idx[None, :] - idx[:, None]
        valid_rel = (diff >= 0) & (diff <= self.max_window)
        rel_idx = diff.clamp(0, self.max_window)
        bias = self.rel_bias[:, rel_idx]
        attn = attn + bias.unsqueeze(0)

        attn = attn.masked_fill(~valid_rel[None, None, :, :], -1e4)
        if pad_mask is not None:
            key_invalid = pad_mask[:, None, None, :] & (~torch.eye(M, device=x.device, dtype=torch.bool)[None, None, :, :])
            attn = attn.masked_fill(key_invalid, -1e4)

        w = torch.softmax(attn, dim=-1)
        w = self.attn_drop(w)
        out = torch.matmul(w, v).transpose(1, 2).reshape(B, M, D)
        x = x + self.resid_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class AntiCausalTrajectoryEncoder(nn.Module):
    """Maps local operator sequence `z_op` `(B, M, 4, 384)` -> contextualized `(B, M, 4, 384)`."""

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
        z_op = self.forward_op(b_loc[:, :, :, : self.op_dim], pad_mask=pad_mask)
        z_ctx = b_loc[:, :, :, self.op_dim :]
        out = torch.cat([z_op, z_ctx], dim=-1)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask[:, :, None, None], 0.0)
        return out


class LEACEOpProjector(nn.Module):
    """Post-hoc closed-form oblique LEACE projection on flattened `z_op` (`1536`), leaving `z_ctx` untouched."""

    def __init__(self, P: torch.Tensor, mu: torch.Tensor):
        super().__init__()
        self.register_buffer("P", P.float())    # (1536, 1536)
        self.register_buffer("mu", mu.float())  # (1536,)

    def forward(self, b_traj: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        orig_dtype = b_traj.dtype
        z_op = b_traj[..., :OP_DIM].float()
        z_ctx = b_traj[..., OP_DIM:]
        lead = z_op.shape[:-2]
        flat = z_op.reshape(-1, NUM_BEHAVIOR_TOKENS * OP_DIM)
        erased = self.mu.unsqueeze(0) + (flat - self.mu.unsqueeze(0)) @ self.P.T
        z_op_new = erased.reshape(*lead, NUM_BEHAVIOR_TOKENS, OP_DIM).to(dtype=orig_dtype)
        out = torch.cat([z_op_new, z_ctx], dim=-1)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask.unsqueeze(-1).unsqueeze(-1), 0.0)
        return out


class WholeVidBehaviorEncoder(nn.Module):
    """Unified E43 Whole-Video Encoder: `LocalBehaviorEncoder` (+ optional `TopLoRA`) + `AntiCausalTrajectoryEncoder` (+ optional `LEACE`)."""

    def __init__(
        self,
        local_encoder: LocalBehaviorEncoder,
        traj_encoder: Optional[AntiCausalTrajectoryEncoder] = None,
        op_lora: Optional[TopBlockOpLoRAAdapter] = None,
        leace: Optional[LEACEOpProjector] = None,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.traj_encoder = traj_encoder
        self.op_lora = op_lora
        self.leace = leace

    @property
    def lookahead_window(self) -> int:
        return int(self.traj_encoder.lookahead_window) if self.traj_encoder is not None else 0

    def encode_local(self, clips_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return encode_local_with_optional_lora(self.local_encoder, clips_rgb, clip_pad_mask=clip_pad_mask, op_lora=self.op_lora)

    def apply_traj_and_post(self, b_loc_batch: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.traj_encoder(b_loc_batch, pad_mask=pad_mask) if self.traj_encoder is not None else b_loc_batch
        if self.leace is not None:
            out = self.leace(out, pad_mask=pad_mask)
        return out

    def forward(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
        amp = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(use_bf16 and dev.type == "cuda"))
        with amp:
            b_traj = self.forward(
                clips_rgb.to(dev),
                clip_pad_mask=clip_pad_mask.to(dev) if clip_pad_mask is not None else None,
            )
        return b_traj.float()


def load_wholevid_encoder(ckpt_path: Path | str, device: torch.device | str = "cuda:0") -> WholeVidBehaviorEncoder:
    """Load any E34 / E42 / E43 checkpoint (isolated 16f, WholeVid, TopLoRA, or LEACE wrapper)."""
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

    op_lora: Optional[TopBlockOpLoRAAdapter] = None
    if "op_lora" in pl and pl["op_lora"] is not None:
        lora_cfg = dict(pl["op_lora_config"])
        op_lora = TopBlockOpLoRAAdapter(local_enc, **lora_cfg)
        op_lora.load_state_dict(pl["op_lora"], strict=True)

    traj_enc: Optional[AntiCausalTrajectoryEncoder] = None
    if "traj_encoder" in pl and pl["traj_encoder"] is not None:
        traj_cfg = dict(pl["traj_encoder_config"])
        traj_enc = AntiCausalTrajectoryEncoder(**traj_cfg)
        traj_enc.load_state_dict(pl["traj_encoder"], strict=True)

    leace: Optional[LEACEOpProjector] = None
    if "leace" in pl and pl["leace"] is not None:
        leace = LEACEOpProjector(pl["leace"]["P"], pl["leace"]["mu"])

    enc = WholeVidBehaviorEncoder(local_enc, traj_enc, op_lora=op_lora, leace=leace).to(dev).eval()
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
    z_mean_64 = (acc_sum / float(len(tr_idx))).unsqueeze(0)
    sq_sum = 0.0
    for s in range(0, len(tr_idx), 4096):
        diff = mem_b[tr_idx[s : s + 4096]].double() - z_mean_64
        sq_sum += float(diff.square().sum().item())
    s_c = float(math.sqrt(sq_sum / float(len(tr_idx) * NUM_BEHAVIOR_TOKENS * EMBED_DIM)))
    return mem_b, z_mean_64.float().cpu(), s_c
