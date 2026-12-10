#!/usr/bin/env python3
"""E44 XALAM Encoder — Cross-Demo Algebraic Operators on Frozen E34-D Local Tokens.

Architecture (~9.76M trainable params in S_theta + E_theta, matching E42 T_traj ~9.71M):
  1. LocalStateHead S_theta(h_t) -> s_t of shape (..., 2, 384), flattened D=768:
     - 2-layer Pre-LN MLP operating strictly on single segment h_t (4, 384)
       (no future lookahead, no L2 sphere projection).
  2. PairwiseTransitionOperatorHead E_theta(h_a, h_b) -> e_{a->b} of shape (..., 2, 384), D=768:
     - Concatenates [h_a + role_emb_0, h_b + role_emb_1] (8 tokens of width 384),
       passes through a 3-layer Pre-LN Transformer (d_model=512, nhead=8, ffn_dim=1536),
       and pools via 2-slot learned attention pooling to (2, 384) without L2 normalization.
  3. ResidualTransitionAdapter G_psi(sg(s_a), e) -> delta_s of shape (..., 768):
     - Lightweight gated block conditioned on stop_grad(s_a) and operator e with
       zero bias on the e gate:
         delta_s = W_2(GELU(W_s(sg(s_a)) + W_e(e))) * W_g(e)
       so e = 0 yields delta_s = 0 identically.
  4. Downstream Export Interface (z_op shape (4, 384), full latent (4, 768)):
     - For segment m in {0..M-1}, set h_next = h_{m+1} if m + 1 < M else h_m,
       compute s_m = S_theta(h_m), e_m = E_theta(h_m, h_next),
       and export z_op[m] = cat([s_m, e_m], dim=-2) of shape (4, 384).
     - Keep z_ctx[m] from frozen E34-D LocalBehaviorEncoder strictly untouched.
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
STATE_TOKENS = 2
TRANS_TOKENS = 2
STATE_DIM = STATE_TOKENS * OP_DIM  # 768
OP_FLAT_DIM = NUM_BEHAVIOR_TOKENS * OP_DIM  # 1536


class LocalStateHead(nn.Module):
    """2-layer Pre-LN MLP mapping single segment h_t (..., 4, 384) -> s_t (..., 2, 384).

    Strictly local (no future lookahead) and Euclidean (no L2 sphere projection).
    """

    def __init__(
        self,
        num_in_tokens: int = NUM_BEHAVIOR_TOKENS,
        op_dim: int = OP_DIM,
        hidden_dim: int = 640,
        out_tokens: int = STATE_TOKENS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_in_tokens = int(num_in_tokens)
        self.op_dim = int(op_dim)
        self.in_dim = self.num_in_tokens * self.op_dim  # 1536
        self.hidden_dim = int(hidden_dim)
        self.out_tokens = int(out_tokens)
        self.out_dim = self.out_tokens * self.op_dim  # 768

        self.norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim)

    def forward(self, h_t: torch.Tensor) -> torch.Tensor:
        """h_t: (..., 4, 384) -> s_t: (..., 2, 384)."""
        lead = h_t.shape[:-2]
        x = h_t.reshape(*lead, self.in_dim)
        x = self.fc2(self.drop(self.act(self.fc1(self.norm(x)))))
        return x.reshape(*lead, self.out_tokens, self.op_dim)


class PreLNTransformerBlock(nn.Module):
    """Standard 8-token Pre-LN Transformer block (full self-attention)."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        ffn_dim: int = 1536,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.head_dim = self.d_model // self.nhead

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, S, D) -> (N, S, D)."""
        N, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(N, S, 3, self.nhead, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(N, S, D)
        x = x + self.resid_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class PairwiseTransitionOperatorHead(nn.Module):
    """Pairwise transition operator E_theta(h_a, h_b) -> e_{a->b} of shape (..., 2, 384).

    Concatenates [h_a + role_emb_0, h_b + role_emb_1] (8 tokens of width 384), passes through
    a 3-layer Pre-LN Transformer (d_model=512, nhead=8, ffn_dim=1536), and pools to (2, 384)
    without L2 normalization.
    """

    def __init__(
        self,
        num_in_tokens: int = NUM_BEHAVIOR_TOKENS,
        op_dim: int = OP_DIM,
        d_model: int = 512,
        num_layers: int = 3,
        nhead: int = 8,
        ffn_dim: int = 1536,
        out_tokens: int = TRANS_TOKENS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_in_tokens = int(num_in_tokens)
        self.op_dim = int(op_dim)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.nhead = int(nhead)
        self.ffn_dim = int(ffn_dim)
        self.out_tokens = int(out_tokens)

        self.role_emb = nn.Parameter(torch.randn(2, 1, op_dim) * 0.02)
        self.slot_emb = nn.Parameter(torch.randn(1, num_in_tokens, op_dim) * 0.02)

        self.in_norm = nn.LayerNorm(op_dim)
        self.in_proj = nn.Linear(op_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        # 2-slot learned attention pooling over the 8 tokens -> (..., 2, d_model) -> (..., 2, 384)
        self.pool_logits = nn.Linear(d_model, out_tokens)
        self.out_proj = nn.Linear(d_model, op_dim)

    def forward(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        """h_a, h_b: (..., 4, 384) -> e_{a->b}: (..., 2, 384) (unnormalized)."""
        lead = h_a.shape[:-2]
        N = math.prod(lead) if lead else 1
        ha = h_a.reshape(N, self.num_in_tokens, self.op_dim) + self.slot_emb + self.role_emb[0]
        hb = h_b.reshape(N, self.num_in_tokens, self.op_dim) + self.slot_emb + self.role_emb[1]
        x = torch.cat([ha, hb], dim=1)  # (N, 8, 384)
        x = self.in_proj(self.in_norm(x))  # (N, 8, d_model)
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)  # (N, 8, d_model)
        attn_w = torch.softmax(self.pool_logits(x), dim=1)  # (N, 8, 2)
        pooled = torch.einsum("nsd,nsk->nkd", x, attn_w)  # (N, 2, d_model)
        e = self.out_proj(pooled)  # (N, 2, 384)
        return e.reshape(*lead, self.out_tokens, self.op_dim)


class ResidualTransitionAdapter(nn.Module):
    """Gated transition predictor G_psi(sg(s_a), e) -> delta_s (D=768).

    delta_s = W_2(GELU(W_s(sg(s_a)) + W_e(e))) * W_g(e)
    with bias=False on W_g so e = 0 guarantees delta_s = 0 identically.
    """

    def __init__(self, state_dim: int = STATE_DIM, hidden_dim: int = 512):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)

        self.w_s = nn.Linear(self.state_dim, self.hidden_dim)
        self.w_e = nn.Linear(self.state_dim, self.hidden_dim)
        self.w_2 = nn.Linear(self.hidden_dim, self.state_dim)
        self.w_g = nn.Linear(self.state_dim, self.state_dim, bias=False)

    def forward(self, s_a: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """s_a, e: (..., 768) or (..., 2, 384) -> delta_s: (..., 768)."""
        if s_a.shape[-1] == OP_DIM and s_a.ndim >= 2 and s_a.shape[-2] == STATE_TOKENS:
            s_a_flat = s_a.reshape(*s_a.shape[:-2], self.state_dim)
        else:
            s_a_flat = s_a
        if e.shape[-1] == OP_DIM and e.ndim >= 2 and e.shape[-2] == TRANS_TOKENS:
            e_flat = e.reshape(*e.shape[:-2], self.state_dim)
        else:
            e_flat = e
        s_a_sg = s_a_flat.detach()
        h = F.gelu(self.w_s(s_a_sg) + self.w_e(e_flat))
        return self.w_2(h) * self.w_g(e_flat)


class XalamOperatorModule(nn.Module):
    """Combined trainable algebraic operator module: S_theta + E_theta (~9.76M) + G_psi (pretrain)."""

    def __init__(
        self,
        state_hidden_dim: int = 640,
        d_model: int = 512,
        num_layers: int = 3,
        nhead: int = 8,
        ffn_dim: int = 1536,
        adapter_hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.state_hidden_dim = int(state_hidden_dim)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.nhead = int(nhead)
        self.ffn_dim = int(ffn_dim)
        self.adapter_hidden_dim = int(adapter_hidden_dim)
        self.dropout = float(dropout)

        self.state_head = LocalStateHead(
            num_in_tokens=NUM_BEHAVIOR_TOKENS,
            op_dim=OP_DIM,
            hidden_dim=state_hidden_dim,
            out_tokens=STATE_TOKENS,
            dropout=dropout,
        )
        self.trans_head = PairwiseTransitionOperatorHead(
            num_in_tokens=NUM_BEHAVIOR_TOKENS,
            op_dim=OP_DIM,
            d_model=d_model,
            num_layers=num_layers,
            nhead=nhead,
            ffn_dim=ffn_dim,
            out_tokens=TRANS_TOKENS,
            dropout=dropout,
        )
        self.adapter = ResidualTransitionAdapter(
            state_dim=STATE_DIM,
            hidden_dim=adapter_hidden_dim,
        )

    def config_dict(self) -> Dict[str, Any]:
        return {
            "state_hidden_dim": self.state_hidden_dim,
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "nhead": self.nhead,
            "ffn_dim": self.ffn_dim,
            "adapter_hidden_dim": self.adapter_hidden_dim,
            "dropout": self.dropout,
        }

    def export_op_sequence(
        self, h_seq: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """h_seq: (B, M, 4, 384) -> (z_op (B, M, 4, 384), s_seq (B, M, 2, 384), e_seq (B, M, 2, 384))."""
        B, M, K, E = h_seq.shape
        idx = torch.arange(M, device=h_seq.device)
        next_idx = (idx + 1).clamp_max(M - 1)
        h_next = h_seq[:, next_idx]
        if pad_mask is not None:
            next_is_pad = pad_mask[:, next_idx]
            h_next = torch.where(next_is_pad[:, :, None, None], h_seq, h_next)

        s_seq = self.state_head(h_seq)  # (B, M, 2, 384)
        e_seq = self.trans_head(h_seq, h_next)  # (B, M, 2, 384)
        z_op = torch.cat([s_seq, e_seq], dim=-2)  # (B, M, 4, 384)
        if pad_mask is not None:
            m = pad_mask[:, :, None, None]
            s_seq = s_seq.masked_fill(m, 0.0)
            e_seq = e_seq.masked_fill(m, 0.0)
            z_op = z_op.masked_fill(m, 0.0)
        return z_op, s_seq, e_seq

    def export_sequence(
        self, b_loc: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """b_loc: (B, M, 4, 768) -> b_out: (B, M, 4, 768), keeping z_ctx strictly untouched."""
        h_seq = b_loc[:, :, :, :OP_DIM]
        z_ctx = b_loc[:, :, :, OP_DIM:]
        z_op, _, _ = self.export_op_sequence(h_seq, pad_mask=pad_mask)
        out = torch.cat([z_op, z_ctx], dim=-1)
        if pad_mask is not None:
            out = out.masked_fill(pad_mask[:, :, None, None], 0.0)
        return out


class XalamBehaviorEncoder(nn.Module):
    """Unified drop-in behavior encoder: frozen E34-D LocalBehaviorEncoder + XalamOperatorModule.

    Drop-in compatible with `encode_demo_clips_from_features` and unmodified `156.1M X_Res_Vis`
    (`e30.eval_combination_cl`, `e21.eval_closed_loop`): `(M, 16, 2, 768) -> (M, 4, 768)`.
    """

    def __init__(self, local_encoder: LocalBehaviorEncoder, xalam: XalamOperatorModule):
        super().__init__()
        self.local_encoder = local_encoder
        self.xalam = xalam

    def encode_local(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.local_encoder(clips_rgb, clip_pad_mask=clip_pad_mask)

    def apply_xalam(
        self, b_loc: torch.Tensor, pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.xalam.export_sequence(b_loc, pad_mask=pad_mask)

    def forward(
        self,
        clips_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-demo forward `(M, 16, 2, 768) -> (M, 4, 768)`."""
        b_loc = self.local_encoder(clips_rgb, clip_pad_mask=clip_pad_mask)
        return self.xalam.export_sequence(b_loc.unsqueeze(0)).squeeze(0)


def load_xalam_encoder(
    ckpt_path: Path | str, device: torch.device | str = "cuda:0"
) -> XalamBehaviorEncoder:
    """Load frozen `XalamBehaviorEncoder` from a `pretrain_xalam.py` checkpoint."""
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
    xalam_cfg = dict(pl["xalam_config"])
    xalam = XalamOperatorModule(**xalam_cfg)
    xalam.load_state_dict(pl["xalam"], strict=True)
    enc = XalamBehaviorEncoder(local_enc, xalam).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.no_grad()
def compute_xalam_mem_b_and_stats(
    encoder: XalamBehaviorEncoder,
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
    """Precompute per-episode XALAM `mem_b` (fp16) + exact float64 train `(z_mean, s_c)`."""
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
            b_out = encoder.apply_xalam(b_in, pad_mask=pad_t).half()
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
