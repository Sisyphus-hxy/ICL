#!/usr/bin/env python3
"""Step 1: Modular Slim BPP Architecture for Video-Only DINOv2 Spatial Patches (Zero W).

Submodules:
  1. `FactorizedPatchTokenizer` (shared 768 -> 384 projection + LayerNorm + 2D spatial row/col + view embeddings).
  2. `ChunkEncoder` (3-layer Pre-LN Perceiver, 8 slots x 384, SDPA cross-attn Q=8, KV=2048, 8x8 self-attn, FFN=1536).
  3. `CurObsEncoder` (2-layer Pre-LN Perceiver, 8 query slots x 384, over 2-frame [t-4, t] x 2 views x 256 patches = 1024 tokens).
  4. `PromptReader` (4-layer Pre-LN BPP `TransformerDecoderWithAttn` + 4 Attention Sink Tokens + 1D sinusoidal chunk PE -> global `cond` dim=1536).
  5. `ActionDecoder` (Slim `ConditionalUnet1D` with `down_dims=[128, 256, 512]`, `global_cond_dim=1536`, DDIM 50->16 steps).

Video-only contract:
  - Prompt chunks consume ONLY cached DINOv2 spatial patches `(4, 2, 256, 768)` (zero actions, zero proprio).
  - Strictly independent 16-frame chunks (`W = 0`, zero cross-chunk lookahead).
  - No L2 sphere clamping on chunk latents `p_m` of shape `(8, 384)`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as grad_checkpoint

_FLASH_SDPA_PRIORITY = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components
from e5.diffusion import DDIMScheduler

from exp_d.d0 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COND_DIM,
    DINO_DIM,
    FFN_DIM,
    MODEL_DIM,
    NUM_CAMERAS,
    NUM_HEADS,
    NUM_PATCHES,
    NUM_SINK_TOKENS,
    NUM_SLOTS,
    PATCH_GRID,
)

_BPP = import_bpp_components()
ConditionalUnet1D = _BPP["ConditionalUnet1D"]
TransformerDecoderLayerWithAttn = _BPP["TransformerDecoderLayerWithAttn"]
TransformerDecoderWithAttn = _BPP["TransformerDecoderWithAttn"]
bpp_init_weights = _BPP["init_weights"]


def sinusoidal_chunk_pos_encoding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    """Standard 1D sinusoidal positional encoding of shape `(1, length, dim)` in float32."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / float(dim))
    )
    pe = torch.zeros((1, length, dim), device=device, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div)
    return pe


class FactorizedPatchTokenizer(nn.Module):
    """Shared 768 -> 384 patch projection + LayerNorm + factorized 2D spatial (16+16) & view (2) embeddings."""

    def __init__(
        self,
        in_dim: int = DINO_DIM,
        embed_dim: int = MODEL_DIM,
        patch_grid: int = PATCH_GRID,
        num_cameras: int = NUM_CAMERAS,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.embed_dim = int(embed_dim)
        self.patch_grid = int(patch_grid)
        self.num_patches = self.patch_grid * self.patch_grid
        self.num_cameras = int(num_cameras)

        self.proj = nn.Linear(self.in_dim, self.embed_dim)
        self.norm = nn.LayerNorm(self.embed_dim)

        self.row_emb = nn.Parameter(torch.empty(self.patch_grid, self.embed_dim))
        self.col_emb = nn.Parameter(torch.empty(self.patch_grid, self.embed_dim))
        self.view_emb = nn.Parameter(torch.empty(self.num_cameras, self.embed_dim))
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.bias)
        nn.init.normal_(self.row_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.col_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.view_emb, mean=0.0, std=0.02)

    def spatial_2d_emb(self) -> torch.Tensor:
        """Return `(256, 384)` factorized `row + col` embedding over the `16x16` patch grid."""
        return (self.row_emb[:, None, :] + self.col_emb[None, :, :]).reshape(
            self.num_patches, self.embed_dim
        )

    def forward(
        self,
        patches: torch.Tensor,
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            patches: `(B, T, V, P, 768)` DINOv2 spatial patches (`V=2, P=256`).
            time_emb: `(T, 384)` learnable temporal embedding (intra-chunk frame or 2-frame history).
        Returns:
            tokens: `(B, T * V * P, 384)` tokenized sequence.
        """
        B, T, V, P, Din = patches.shape
        assert V == self.num_cameras and P == self.num_patches and Din == self.in_dim, (
            f"Unexpected patches shape {tuple(patches.shape)}"
        )
        x = self.norm(self.proj(patches))  # (B, T, V, P, D)
        sp = self.spatial_2d_emb().to(dtype=x.dtype)  # (P, D)
        vw = self.view_emb.to(dtype=x.dtype)  # (V, D)
        tm = time_emb[:T].to(dtype=x.dtype)  # (T, D)
        # Pre-combine small (T, V, P, D) positional tensor (~1.5 MB) to avoid multiple full-batch HBM passes
        pos = tm[:, None, None, :] + vw[None, :, None, :] + sp[None, None, :, :]
        x = x + pos.unsqueeze(0)
        return x.reshape(B, T * V * P, self.embed_dim)


class PerceiverLayer(nn.Module):
    """Single Pre-LN Perceiver block: SDPA Cross-Attention + Slot Self-Attention + FFN."""

    def __init__(
        self,
        embed_dim: int = MODEL_DIM,
        num_heads: int = NUM_HEADS,
        ffn_dim: int = FFN_DIM,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.dropout = float(dropout)

        # Cross-Attention (Q=slots, KV=patch tokens)
        self.ca_q_norm = nn.LayerNorm(self.embed_dim)
        self.ca_kv_norm = nn.LayerNorm(self.embed_dim)
        self.ca_q = nn.Linear(self.embed_dim, self.embed_dim)
        self.ca_kv = nn.Linear(self.embed_dim, 2 * self.embed_dim)
        self.ca_out = nn.Linear(self.embed_dim, self.embed_dim)
        self.ca_drop = nn.Dropout(self.dropout)

        # Slot Self-Attention (8x8)
        self.sa_norm = nn.LayerNorm(self.embed_dim)
        self.sa_qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim)
        self.sa_out = nn.Linear(self.embed_dim, self.embed_dim)
        self.sa_drop = nn.Dropout(self.dropout)

        # FFN
        self.ffn_norm = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(int(ffn_dim), self.embed_dim),
            nn.Dropout(self.dropout),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in (self.ca_q, self.ca_kv, self.ca_out, self.sa_qkv, self.sa_out):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            nn.init.zeros_(m.bias)
        for m in self.ffn:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        slots: torch.Tensor,
        context: torch.Tensor,
        ctx_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            slots: `(B, K, D)` learnable latent slots (`K=8`).
            context: `(B, L, D)` patch tokens (`L=2048` or `1024`).
            ctx_attn_mask: optional bool mask `(B, 1, 1, L)` where True = attend (SDPA convention),
                or float additive mask.
        """
        B, K, D = slots.shape
        L = context.shape[1]
        H, Dh = self.num_heads, self.head_dim
        p_drop = self.dropout if self.training else 0.0

        # 1. Pre-LN Cross-Attention via F.scaled_dot_product_attention
        q = self.ca_q(self.ca_q_norm(slots)).view(B, K, H, Dh).transpose(1, 2)
        kv = self.ca_kv(self.ca_kv_norm(context)).view(B, L, 2, H, Dh)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            with sdpa_kernel(_FLASH_SDPA_PRIORITY, set_priority=True):
                ca = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_attn_mask, dropout_p=p_drop)
        else:
            ca = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_attn_mask, dropout_p=p_drop)
        ca = ca.transpose(1, 2).contiguous().view(B, K, D)
        slots = slots + self.ca_drop(self.ca_out(ca))

        # 2. Pre-LN Slot Self-Attention (8x8)
        qkv = self.sa_qkv(self.sa_norm(slots)).view(B, K, 3, H, Dh)
        sq, sk, sv = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        if sq.is_cuda and sq.dtype in (torch.bfloat16, torch.float16):
            with sdpa_kernel(_FLASH_SDPA_PRIORITY, set_priority=True):
                sa = F.scaled_dot_product_attention(sq, sk, sv, dropout_p=p_drop)
        else:
            sa = F.scaled_dot_product_attention(sq, sk, sv, dropout_p=p_drop)
        sa = sa.transpose(1, 2).contiguous().view(B, K, D)
        slots = slots + self.sa_drop(self.sa_out(sa))

        # 3. Pre-LN FFN
        slots = slots + self.ffn(self.ffn_norm(slots))
        return slots


class ChunkEncoder(nn.Module):
    """Independent 16-frame Chunk Encoder (`AttentionPoolLatent` 3-layer Pre-LN Perceiver).

    Maps single-chunk patches `(N, 4, 2, 256, 768)` -> `p_m` of shape `(N, 8, 384)`.
    Strictly independent per chunk (`W=0`, no cross-chunk lookahead) and no L2 sphere clamping.
    """

    def __init__(
        self,
        tokenizer: FactorizedPatchTokenizer,
        embed_dim: int = MODEL_DIM,
        num_slots: int = NUM_SLOTS,
        num_layers: int = 3,
        num_heads: int = NUM_HEADS,
        ffn_dim: int = FFN_DIM,
        chunk_frames: int = CHUNK_FRAMES_S4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.embed_dim = int(embed_dim)
        self.num_slots = int(num_slots)
        self.chunk_frames = int(chunk_frames)

        self.chunk_frame_emb = nn.Parameter(torch.empty(self.chunk_frames, self.embed_dim))
        self.slot_queries = nn.Parameter(torch.empty(1, self.num_slots, self.embed_dim))
        self.layers = nn.ModuleList(
            [
                PerceiverLayer(
                    embed_dim=self.embed_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(int(num_layers))
            ]
        )
        nn.init.normal_(self.chunk_frame_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_queries, mean=0.0, std=0.02)

    def _forward_flat(
        self,
        chunk_patches: torch.Tensor,
        frame_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `(N, 4, 2, 256, 768)` -> `(N, 8, 384)`."""
        N, T, V, P, _ = chunk_patches.shape
        ctx = self.tokenizer(chunk_patches, self.chunk_frame_emb)  # (N, 2048, 384)
        ctx_attn_mask: Optional[torch.Tensor] = None
        if frame_pad_mask is not None:
            # SDPA bool mask: True = allowed to attend, False = masked out
            valid_frames = ~frame_pad_mask.to(device=ctx.device, dtype=torch.bool)  # (N, T)
            valid_frames = valid_frames.clone()
            valid_frames[:, 0] = True
            valid_toks = valid_frames[:, :, None, None].expand(N, T, V, P).reshape(N, T * V * P)
            ctx_attn_mask = valid_toks[:, None, None, :]  # (N, 1, 1, 2048)

        slots = self.slot_queries.to(dtype=ctx.dtype).expand(N, self.num_slots, self.embed_dim)
        for layer in self.layers:
            slots = layer(slots, ctx, ctx_attn_mask=ctx_attn_mask)
        return slots

    def _run_grouped(
        self,
        chunk_patches: torch.Tensor,
        frame_pad_mask: Optional[torch.Tensor],
        *,
        use_checkpoint: bool,
        checkpoint_group_size: int,
    ) -> torch.Tensor:
        N = chunk_patches.shape[0]
        if not (use_checkpoint and self.training and torch.is_grad_enabled()):
            return self._forward_flat(chunk_patches, frame_pad_mask)
        g = max(1, int(checkpoint_group_size))
        outs = []
        for s in range(0, N, g):
            e = min(s + g, N)
            cp = chunk_patches[s:e]
            fp = frame_pad_mask[s:e] if frame_pad_mask is not None else None
            if fp is None:
                out_g = grad_checkpoint(self._forward_flat, cp, use_reentrant=False)
            else:
                out_g = grad_checkpoint(self._forward_flat, cp, fp, use_reentrant=False)
            outs.append(out_g)
        return torch.cat(outs, dim=0)

    def _run_grouped_indexed(
        self,
        patch_store: torch.Tensor,
        frame_idx: torch.Tensor,
        frame_pad_mask: Optional[torch.Tensor],
        *,
        use_checkpoint: bool,
        checkpoint_group_size: int,
    ) -> torch.Tensor:
        """Slice `patch_store[fidx_g]` INSIDE each checkpoint group so full-batch patches are never materialized."""
        N = frame_idx.shape[0]
        dev = self.slot_queries.device
        store_on_dev = patch_store.device == dev
        g = max(1, int(checkpoint_group_size))
        outs = []

        def _group_fn(fidx_g: torch.Tensor, fpad_g: Optional[torch.Tensor] = None) -> torch.Tensor:
            cp = patch_store[fidx_g]
            if not store_on_dev:
                cp = cp.to(device=dev, non_blocking=True)
            return self._forward_flat(cp, fpad_g)

        do_ckpt = use_checkpoint and self.training and torch.is_grad_enabled()
        for s in range(0, N, g):
            e = min(s + g, N)
            fg = frame_idx[s:e]
            fp = frame_pad_mask[s:e] if frame_pad_mask is not None else None
            if do_ckpt:
                # Pass a dummy requires_grad tensor so `use_reentrant=False` runs checkpoint cleanly
                # even when `fg` is integer indices (which don't require grad).
                if fp is None:
                    out_g = grad_checkpoint(_group_fn, fg, use_reentrant=False)
                else:
                    out_g = grad_checkpoint(_group_fn, fg, fp, use_reentrant=False)
            else:
                out_g = _group_fn(fg, fp)
            outs.append(out_g)
        return torch.cat(outs, dim=0)

    def encode_indexed(
        self,
        patch_store: torch.Tensor,
        frame_idx: torch.Tensor,
        frame_pad_mask: Optional[torch.Tensor] = None,
        *,
        use_checkpoint: bool = False,
        checkpoint_group_size: int = 128,
    ) -> torch.Tensor:
        """Encode chunks specified by `(N, 4)` index tensor into `patch_store`, without allocating `(N, 4, 2, 256, 768)`."""
        if frame_pad_mask is None:
            return self._run_grouped_indexed(
                patch_store, frame_idx, None, use_checkpoint=use_checkpoint, checkpoint_group_size=checkpoint_group_size
            )
        has_pad = frame_pad_mask.any(dim=-1)
        if not bool(has_pad.any().item()):
            return self._run_grouped_indexed(
                patch_store, frame_idx, None, use_checkpoint=use_checkpoint, checkpoint_group_size=checkpoint_group_size
            )
        if bool(has_pad.all().item()):
            return self._run_grouped_indexed(
                patch_store, frame_idx, frame_pad_mask, use_checkpoint=use_checkpoint, checkpoint_group_size=checkpoint_group_size
            )

        dev = self.slot_queries.device
        full_idx_dev = torch.nonzero(~has_pad, as_tuple=False).squeeze(-1)
        pad_idx_dev = torch.nonzero(has_pad, as_tuple=False).squeeze(-1)
        full_idx_f = full_idx_dev.to(device=frame_idx.device)
        pad_idx_f = pad_idx_dev.to(device=frame_idx.device)

        out_full = self._run_grouped_indexed(
            patch_store,
            frame_idx[full_idx_f],
            None,
            use_checkpoint=use_checkpoint,
            checkpoint_group_size=checkpoint_group_size,
        )
        out_pad = self._run_grouped_indexed(
            patch_store,
            frame_idx[pad_idx_f],
            frame_pad_mask[pad_idx_dev],
            use_checkpoint=use_checkpoint,
            checkpoint_group_size=checkpoint_group_size,
        )
        out = torch.zeros(
            (frame_idx.shape[0], self.num_slots, self.embed_dim),
            device=dev,
            dtype=out_full.dtype,
        )
        out = out.index_copy(0, full_idx_dev, out_full)
        out = out.index_copy(0, pad_idx_dev, out_pad.to(dtype=out_full.dtype))
        return out

    def forward(
        self,
        chunk_patches: torch.Tensor,
        frame_pad_mask: Optional[torch.Tensor] = None,
        *,
        use_checkpoint: bool = False,
        checkpoint_group_size: int = 128,
    ) -> torch.Tensor:
        """Encode `(N, 4, 2, 256, 768)` -> `(N, 8, 384)`.

        Partitions unpadded full chunks (~92% of chunks) from padded tail chunks (~8%) so
        unpadded chunks execute with `attn_mask=None` (fast FlashAttention-2 SDPA) while
        padded chunks receive exact frame-level masking.
        """
        if frame_pad_mask is None:
            return self._run_grouped(
                chunk_patches,
                None,
                use_checkpoint=use_checkpoint,
                checkpoint_group_size=checkpoint_group_size,
            )

        has_pad = frame_pad_mask.any(dim=-1)  # (N,)
        if not bool(has_pad.any().item()):
            return self._run_grouped(
                chunk_patches,
                None,
                use_checkpoint=use_checkpoint,
                checkpoint_group_size=checkpoint_group_size,
            )
        if bool(has_pad.all().item()):
            return self._run_grouped(
                chunk_patches,
                frame_pad_mask,
                use_checkpoint=use_checkpoint,
                checkpoint_group_size=checkpoint_group_size,
            )

        full_idx = torch.nonzero(~has_pad, as_tuple=False).squeeze(-1)
        pad_idx = torch.nonzero(has_pad, as_tuple=False).squeeze(-1)
        out_full = self._run_grouped(
            chunk_patches[full_idx],
            None,
            use_checkpoint=use_checkpoint,
            checkpoint_group_size=checkpoint_group_size,
        )
        out_pad = self._run_grouped(
            chunk_patches[pad_idx],
            frame_pad_mask[pad_idx],
            use_checkpoint=use_checkpoint,
            checkpoint_group_size=checkpoint_group_size,
        )
        out = torch.zeros(
            (chunk_patches.shape[0], self.num_slots, self.embed_dim),
            device=out_full.device,
            dtype=out_full.dtype,
        )
        out = out.index_copy(0, full_idx, out_full)
        out = out.index_copy(0, pad_idx, out_pad.to(dtype=out_full.dtype))
        return out


class CurObsEncoder(nn.Module):
    """Live Query Observation Tokenizer (2-layer Pre-LN Perceiver).

    Consumes `[t-4, t]` (2 frames x 2 views x 256 patches = 1,024 tokens) using the shared
    `FactorizedPatchTokenizer` plus a 2-frame history embedding, pooling into `q_t` `(B, 8, 384)`.
    """

    def __init__(
        self,
        tokenizer: FactorizedPatchTokenizer,
        embed_dim: int = MODEL_DIM,
        num_slots: int = NUM_SLOTS,
        num_layers: int = 2,
        num_heads: int = NUM_HEADS,
        ffn_dim: int = FFN_DIM,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.embed_dim = int(embed_dim)
        self.num_slots = int(num_slots)

        self.obs_hist_emb = nn.Parameter(torch.empty(2, self.embed_dim))
        self.query_tokens = nn.Parameter(torch.empty(1, self.num_slots, self.embed_dim))
        self.layers = nn.ModuleList(
            [
                PerceiverLayer(
                    embed_dim=self.embed_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(int(num_layers))
            ]
        )
        nn.init.normal_(self.obs_hist_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)

    def forward(self, obs_patches: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs_patches: `(B, 2, 2, 256, 768)` patches for `[t-4, t]` (2 frames x 2 views).
        Returns:
            q_t: `(B, 8, 384)`
        """
        B = obs_patches.shape[0]
        ctx = self.tokenizer(obs_patches, self.obs_hist_emb)  # (B, 1024, 384)
        slots = self.query_tokens.to(dtype=ctx.dtype).expand(B, self.num_slots, self.embed_dim)
        for layer in self.layers:
            slots = layer(slots, ctx, ctx_attn_mask=None)
        return slots


class PromptReader(nn.Module):
    """BPP 4-layer Pre-LN `TransformerDecoderWithAttn` + 4 Attention Sink Tokens.

    Reads `M` prompt chunks `(B, M, 8, 384)` with 1D sinusoidal chunk-position embeddings,
    cross-attends from `q_t` `(B, 8, 384)` over `[sink_tokens (4), prompt_tokens (8*M)]`,
    and pools `(reader_out, q_t)` into global conditioning vector `cond` (`dim=1536`).
    """

    def __init__(
        self,
        embed_dim: int = MODEL_DIM,
        num_slots: int = NUM_SLOTS,
        num_layers: int = 4,
        num_heads: int = NUM_HEADS,
        ffn_dim: int = FFN_DIM,
        num_sink_tokens: int = NUM_SINK_TOKENS,
        cond_dim: int = COND_DIM,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_slots = int(num_slots)
        self.num_sink_tokens = int(num_sink_tokens)
        self.cond_dim = int(cond_dim)
        assert self.cond_dim == 2 * self.num_slots * (self.cond_dim // (2 * self.num_slots))
        self.slot_cond_dim = self.cond_dim // (2 * self.num_slots)  # 1536 / 16 = 96

        decoder_layer = TransformerDecoderLayerWithAttn(
            d_model=self.embed_dim,
            nhead=int(num_heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = TransformerDecoderWithAttn(
            decoder_layer=decoder_layer,
            num_layers=int(num_layers),
        )
        self.chunk_slot_emb = nn.Parameter(torch.empty(1, 1, self.num_slots, self.embed_dim))
        self.query_pos_emb = nn.Parameter(torch.empty(1, self.num_slots, self.embed_dim))
        self.attention_sink_tokens = nn.Parameter(torch.empty(1, self.num_sink_tokens, self.embed_dim))

        # Per-slot orthogonal-style projection of (reader_out, q_t) -> (768 + 768 = 1536)
        self.r_cond_norm = nn.LayerNorm(self.embed_dim)
        self.r_cond_proj = nn.Linear(self.embed_dim, self.slot_cond_dim)
        self.q_cond_norm = nn.LayerNorm(self.embed_dim)
        self.q_cond_proj = nn.Linear(self.embed_dim, self.slot_cond_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        self.decoder.apply(bpp_init_weights)
        nn.init.normal_(self.chunk_slot_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.query_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.attention_sink_tokens, mean=0.0, std=0.02)
        nn.init.normal_(self.r_cond_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.r_cond_proj.bias)
        nn.init.normal_(self.q_cond_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.q_cond_proj.bias)

    def prepare_prompt_memory(
        self,
        p_mem: torch.Tensor,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Add 1D sinusoidal chunk PE + slot emb, flatten to `(B, 8*M, 384)`, prepend 4 sinks."""
        B, M, S, D = p_mem.shape
        assert S == self.num_slots and D == self.embed_dim
        pe = sinusoidal_chunk_pos_encoding(M, D, p_mem.device).to(dtype=p_mem.dtype)  # (1, M, D)
        mem = (p_mem + pe.unsqueeze(2) + self.chunk_slot_emb.to(dtype=p_mem.dtype)).reshape(B, M * S, D)

        sink = self.attention_sink_tokens.to(dtype=mem.dtype).expand(B, self.num_sink_tokens, D)
        memory = torch.cat([sink, mem], dim=1)  # (B, 4 + 8*M, D)

        mem_mask: Optional[torch.Tensor] = None
        if chunk_pad_mask is not None:
            tok_pad = (
                chunk_pad_mask.to(device=p_mem.device, dtype=torch.bool)
                .unsqueeze(-1)
                .expand(B, M, S)
                .reshape(B, M * S)
            )
            sink_pad = torch.zeros((B, self.num_sink_tokens), device=p_mem.device, dtype=torch.bool)
            mem_mask = torch.cat([sink_pad, tok_pad], dim=1)
        return memory, mem_mask

    def forward(
        self,
        q_t: torch.Tensor,
        p_mem: Optional[torch.Tensor],
        chunk_pad_mask: Optional[torch.Tensor] = None,
        *,
        precomputed_memory: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        no_demo: bool = False,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            q_t: `(B, 8, 384)` live query observation slots.
            p_mem: `(B, M, 8, 384)` prompt chunk latents (optional if `precomputed_memory` or `no_demo`).
            chunk_pad_mask: `(B, M)` bool where True = padded chunk.
        Returns:
            dict with `cond` `(B, 1536)`, `reader_out` `(B, 8, 384)`,
            `chunk_weights` `(B, M)` (excluding sinks), and `sink_mass` `(B,)`.
        """
        B, S, D = q_t.shape
        q_flat = self.q_cond_proj(self.q_cond_norm(q_t)).reshape(B, self.cond_dim // 2)

        if no_demo:
            M = int(p_mem.shape[1]) if p_mem is not None else 1
            r_out = torch.zeros_like(q_t)
            r_flat = torch.zeros_like(q_flat)
            cond = torch.cat([r_flat, q_flat], dim=-1)
            return {
                "cond": cond,
                "reader_out": r_out,
                "chunk_weights": torch.zeros((B, M), device=q_t.device, dtype=torch.float32),
                "sink_mass": torch.ones((B,), device=q_t.device, dtype=torch.float32),
            }

        if precomputed_memory is not None:
            memory, mem_mask = precomputed_memory
            M = (memory.shape[1] - self.num_sink_tokens) // self.num_slots
        else:
            assert p_mem is not None
            M = int(p_mem.shape[1])
            memory, mem_mask = self.prepare_prompt_memory(p_mem, chunk_pad_mask=chunk_pad_mask)

        tgt = q_t + self.query_pos_emb.to(dtype=q_t.dtype)
        ret = self.decoder(
            tgt=tgt,
            memory=memory,
            memory_key_padding_mask=mem_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        if need_weights:
            r_out, attn = ret  # attn: (L, B, 8, 4 + 8*M)
            last_attn = attn[-1].float()  # (B, 8, 4 + 8*M)
            sink_mass = last_attn[:, :, : self.num_sink_tokens].sum(dim=-1).mean(dim=-1)  # (B,)
            prompt_attn = last_attn[:, :, self.num_sink_tokens :]  # (B, 8, 8*M)
            # Average across the 8 query tokens, sum across the 8 slots per chunk, then renormalize excluding sinks
            chunk_w = prompt_attn.mean(dim=1).reshape(B, M, self.num_slots).sum(dim=-1)  # (B, M)
            chunk_weights = chunk_w / chunk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            r_out = ret
            if chunk_pad_mask is not None:
                valid = (~chunk_pad_mask.to(device=q_t.device, dtype=torch.bool)).float()
                chunk_weights = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                chunk_weights = torch.full((B, M), 1.0 / max(M, 1), device=q_t.device, dtype=torch.float32)
            sink_mass = torch.zeros((B,), device=q_t.device, dtype=torch.float32)

        r_flat = self.r_cond_proj(self.r_cond_norm(r_out)).reshape(B, self.cond_dim // 2)
        cond = torch.cat([r_flat, q_flat], dim=-1)  # (B, 1536)
        return {
            "cond": cond,
            "reader_out": r_out,
            "chunk_weights": chunk_weights,
            "sink_mass": sink_mass,
        }


def build_slim_action_decoder(
    global_cond_dim: int = COND_DIM,
    down_dims: Tuple[int, ...] = (128, 256, 512),
) -> Any:
    """Slim `ConditionalUnet1D` with `down_dims=[128, 256, 512]` matching BPP diffusion settings."""
    return ConditionalUnet1D(
        input_dim=ACTION_DIM_10D,
        local_cond_dim=None,
        global_cond_dim=int(global_cond_dim),
        diffusion_step_embed_dim=128,
        down_dims=list(down_dims),
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
    )


class D0BPPDINOv2Policy(nn.Module):
    """Complete D0 Video-Only DINOv2-Patch Slim BPP Policy (Zero W).

    Supports both:
      - Arm 1 (`freeze_chunk_encoder=False`): end-to-end training of all 4 submodules on S5.
      - Arm 2 (`freeze_chunk_encoder=True`): frozen pretrained `ChunkEncoder` (and shared tokenizer),
        accepting pre-cached `(B, M, 8, 384)` prompt chunk latents directly during training/inference.
    """

    def __init__(
        self,
        action_normalizer: ActionNormalizer,
        *,
        freeze_chunk_encoder: bool = False,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
    ):
        super().__init__()
        self.freeze_chunk_encoder = bool(freeze_chunk_encoder)
        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.input_pertub = float(input_pertub)
        self.action_normalizer = action_normalizer

        self.tokenizer = FactorizedPatchTokenizer(
            in_dim=DINO_DIM,
            embed_dim=MODEL_DIM,
            patch_grid=PATCH_GRID,
            num_cameras=NUM_CAMERAS,
        )
        self.chunk_encoder = ChunkEncoder(
            tokenizer=self.tokenizer,
            embed_dim=MODEL_DIM,
            num_slots=NUM_SLOTS,
            num_layers=3,
            num_heads=NUM_HEADS,
            ffn_dim=FFN_DIM,
            chunk_frames=CHUNK_FRAMES_S4,
            dropout=dropout,
        )
        self.cur_obs_encoder = CurObsEncoder(
            tokenizer=self.tokenizer,
            embed_dim=MODEL_DIM,
            num_slots=NUM_SLOTS,
            num_layers=2,
            num_heads=NUM_HEADS,
            ffn_dim=FFN_DIM,
            dropout=dropout,
        )
        self.prompt_reader = PromptReader(
            embed_dim=MODEL_DIM,
            num_slots=NUM_SLOTS,
            num_layers=4,
            num_heads=NUM_HEADS,
            ffn_dim=FFN_DIM,
            num_sink_tokens=NUM_SINK_TOKENS,
            cond_dim=COND_DIM,
            dropout=dropout,
        )
        self.action_decoder = build_slim_action_decoder(
            global_cond_dim=COND_DIM,
            down_dims=(128, 256, 512),
        )
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=self.num_train_timesteps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )

        if self.freeze_chunk_encoder:
            self.set_chunk_encoder_frozen(True)

    def set_chunk_encoder_frozen(self, frozen: bool = True) -> None:
        self.freeze_chunk_encoder = bool(frozen)
        for p in self.chunk_encoder.parameters():
            p.requires_grad_(not self.freeze_chunk_encoder)
        # Tokenizer is shared via `self.chunk_encoder.tokenizer`; enforce explicitly
        for p in self.tokenizer.parameters():
            p.requires_grad_(not self.freeze_chunk_encoder)
        if self.freeze_chunk_encoder:
            self.chunk_encoder.eval()
            self.tokenizer.eval()

    def train(self, mode: bool = True) -> "D0BPPDINOv2Policy":
        super().train(mode)
        if self.freeze_chunk_encoder:
            self.chunk_encoder.eval()
            self.tokenizer.eval()
        return self

    def encode_prompt_chunks(
        self,
        prompt_patches: torch.Tensor,
        chunk_frame_pad_mask: Optional[torch.Tensor] = None,
        *,
        use_checkpoint: bool = True,
        checkpoint_group_size: int = 128,
    ) -> torch.Tensor:
        """Encode `(B, M, 4, 2, 256, 768)` -> `(B, M, 8, 384)`."""
        B, M, T, V, P, Din = prompt_patches.shape
        flat_p = prompt_patches.reshape(B * M, T, V, P, Din)
        flat_fp = chunk_frame_pad_mask.reshape(B * M, T) if chunk_frame_pad_mask is not None else None
        if self.freeze_chunk_encoder:
            with torch.no_grad():
                out = self.chunk_encoder(flat_p, flat_fp, use_checkpoint=False)
        else:
            out = self.chunk_encoder(
                flat_p,
                flat_fp,
                use_checkpoint=use_checkpoint,
                checkpoint_group_size=checkpoint_group_size,
            )
        return out.reshape(B, M, NUM_SLOTS, MODEL_DIM)

    def compute_cond(
        self,
        obs_patches: torch.Tensor,
        *,
        p_mem: Optional[torch.Tensor] = None,
        prompt_patches: Optional[torch.Tensor] = None,
        chunk_frame_pad_mask: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_memory: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        no_demo: bool = False,
        need_weights: bool = False,
        use_checkpoint: bool = True,
        checkpoint_group_size: int = 128,
    ) -> Dict[str, torch.Tensor]:
        q_t = self.cur_obs_encoder(obs_patches)  # (B, 8, 384)
        if (not no_demo) and (precomputed_memory is None) and (p_mem is None):
            assert prompt_patches is not None
            p_mem = self.encode_prompt_chunks(
                prompt_patches,
                chunk_frame_pad_mask=chunk_frame_pad_mask,
                use_checkpoint=use_checkpoint,
                checkpoint_group_size=checkpoint_group_size,
            )
        out = self.prompt_reader(
            q_t=q_t,
            p_mem=p_mem,
            chunk_pad_mask=chunk_pad_mask,
            precomputed_memory=precomputed_memory,
            no_demo=no_demo,
            need_weights=need_weights,
        )
        out["q_t"] = q_t
        return out

    def diffusion_loss(
        self,
        cond: torch.Tensor,
        actions_10d: torch.Tensor,
        *,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = actions_10d.shape[0]
        device = actions_10d.device
        a_norm = self.action_normalizer.normalize(actions_10d.float())
        if noise is None:
            noise = torch.randn_like(a_norm)
        if pertub is None:
            pertub = torch.randn_like(a_norm)
        if timesteps is None:
            timesteps = torch.randint(
                0, self.num_train_timesteps, (B,), device=device, dtype=torch.long
            )
        noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
        pred = self.action_decoder(noisy, timesteps, global_cond=cond.to(dtype=noisy.dtype))
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    @torch.inference_mode()
    def sample_actions(
        self,
        cond: torch.Tensor,
        *,
        init_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = cond.shape[0]
        device = cond.device
        x = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn((B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32)
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            eps = self.action_decoder(x.to(dtype=cond.dtype), t, global_cond=cond).float()
            x = self.noise_scheduler.step(eps, t, x).prev_sample
        return self.action_normalizer.unnormalize(x)

    @torch.inference_mode()
    def predict_action(
        self,
        obs_patches: torch.Tensor,
        *,
        p_mem: Optional[torch.Tensor] = None,
        prompt_patches: Optional[torch.Tensor] = None,
        chunk_frame_pad_mask: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_memory: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        out = self.compute_cond(
            obs_patches,
            p_mem=p_mem,
            prompt_patches=prompt_patches,
            chunk_frame_pad_mask=chunk_frame_pad_mask,
            chunk_pad_mask=chunk_pad_mask,
            precomputed_memory=precomputed_memory,
            no_demo=no_demo,
            need_weights=need_weights,
            use_checkpoint=False,
        )
        action_10d = self.sample_actions(out["cond"], init_noise=init_noise)
        return {"action_10d": action_10d, **out}

    def parameter_summary(self) -> Dict[str, Any]:
        """Exact unique parameter breakdown across all 4 submodules (avoiding double-counting shared tokenizer)."""
        tok_ids = {id(p) for p in self.tokenizer.parameters()}

        def _cnt(mod: nn.Module, exclude_ids: Optional[set] = None) -> Dict[str, int]:
            ps = [p for p in mod.parameters() if (exclude_ids is None or id(p) not in exclude_ids)]
            return {
                "total": int(sum(p.numel() for p in ps)),
                "trainable": int(sum(p.numel() for p in ps if p.requires_grad)),
            }

        tok_cnt = _cnt(self.tokenizer)
        ce_only = _cnt(self.chunk_encoder, exclude_ids=tok_ids)
        ce_with_tok = {
            "total": ce_only["total"] + tok_cnt["total"],
            "trainable": ce_only["trainable"] + tok_cnt["trainable"],
        }
        cur_obs_only = _cnt(self.cur_obs_encoder, exclude_ids=tok_ids)
        reader_cnt = _cnt(self.prompt_reader)
        decoder_cnt = _cnt(self.action_decoder)

        unique_all = list({id(p): p for p in self.parameters()}.values())
        total_all = int(sum(p.numel() for p in unique_all))
        trainable_all = int(sum(p.numel() for p in unique_all if p.requires_grad))

        assert (
            ce_with_tok["total"] + cur_obs_only["total"] + reader_cnt["total"] + decoder_cnt["total"]
            == total_all
        ), "Parameter accounting mismatch!"

        return {
            "shared_tokenizer": tok_cnt,
            "submodules": {
                "chunk_encoder_incl_tokenizer": ce_with_tok,
                "chunk_encoder_excl_tokenizer": ce_only,
                "cur_obs_encoder_excl_tokenizer": cur_obs_only,
                "prompt_reader": reader_cnt,
                "action_decoder": decoder_cnt,
            },
            "total_params": total_all,
            "trainable_params": trainable_all,
            "total_params_M": round(total_all / 1e6, 3),
            "trainable_params_M": round(trainable_all / 1e6, 3),
        }


def _self_test() -> None:
    import json

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = ActionNormalizer()
    policy = D0BPPDINOv2Policy(action_normalizer=norm, freeze_chunk_encoder=False).to(dev)
    ps = policy.parameter_summary()
    print("[D0BPPDINOv2Policy Parameter Summary]")
    print(json.dumps(ps, indent=2))

    # Forward + backward + checkpointing + no_demo smoke check
    B, M = 2, 5
    obs = torch.randn(B, 2, 2, 256, 768, device=dev, dtype=torch.bfloat16)
    prompt = torch.randn(B, M, 4, 2, 256, 768, device=dev, dtype=torch.bfloat16)
    chunk_pad = torch.zeros(B, M, device=dev, dtype=torch.bool)
    chunk_pad[1, 3:] = True
    frame_pad = torch.zeros(B, M, 4, device=dev, dtype=torch.bool)
    frame_pad[0, 4, 2:] = True
    acts = torch.randn(B, ACTION_HORIZON, ACTION_DIM_10D, device=dev)

    policy.train()
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        out = policy.compute_cond(
            obs,
            prompt_patches=prompt,
            chunk_frame_pad_mask=frame_pad,
            chunk_pad_mask=chunk_pad,
            need_weights=True,
            use_checkpoint=True,
            checkpoint_group_size=4,
        )
        loss = policy.diffusion_loss(out["cond"], acts).mean()
    loss.backward()
    assert out["cond"].shape == (B, COND_DIM)
    assert out["chunk_weights"].shape == (B, M)
    assert out["sink_mass"].shape == (B,)
    assert torch.allclose(out["chunk_weights"].sum(dim=-1), torch.ones(B, device=dev), atol=1e-4)

    policy.eval()
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
        pred = policy.predict_action(
            obs, prompt_patches=prompt, chunk_frame_pad_mask=frame_pad, chunk_pad_mask=chunk_pad, need_weights=True
        )
        pred_nd = policy.predict_action(obs, no_demo=True, need_weights=True)
    assert pred["action_10d"].shape == (B, ACTION_HORIZON, ACTION_DIM_10D)
    assert pred_nd["action_10d"].shape == (B, ACTION_HORIZON, ACTION_DIM_10D)
    assert float(pred_nd["sink_mass"].mean().item()) == 1.0
    print(
        f"[SelfTest PASS] loss={loss.item():.4f} cond={tuple(out['cond'].shape)} "
        f"mean_max_w={out['chunk_weights'].max(dim=-1).values.mean().item():.4f} "
        f"sink_mass={out['sink_mass'].mean().item():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    _self_test()
