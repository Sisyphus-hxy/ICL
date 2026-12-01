"""E21 Unified Modular Policy Architectures for Behavior-Conditioned Closed-Loop ICL.

Supports all architectures in E21 via one clean, strictly-controlled `E21Policy`:
  1. Readers:
     - `convex`      : `ContextualTemporalReader` (exact E20, 16.35M), strict convex readout
                       `z_c = sum_i w_i * b_i`.
     - `xattn`       : `CrossAttnBehaviorReader` (~17.7M for Exp 1, ~44.9M for Exp 2 Matched),
                       query-conditioned multi-head cross-attention over normalized frozen
                       behavior tokens `b_mem_norm`. Strictly ZERO `h_mem` value leakage
                       (`V` comes exclusively from `b_mem_norm` with `bias=False`) and ZERO
                       `h_q` residual shortcut into `z_c_norm`.
     - `bpp_scratch` : `BPPScratchReader` (44.94M, from-scratch `AnchorPromptPooler` + 4-layer
                       BPP `ReferenceReader` with attention sinks), reading raw Demo visual
                       anchors `h_mem` ONLY (no frozen behavior encoder).
  2. Adapters:
     - `residual` : exact E20 3-layer `ResidualTransformer` (28.96M), zero-init out_proj:
                    `z_hat_norm = z_c_norm + G(z_c_norm, h_q)`.
     - `direct`   : parameter-identical 3-layer `DirectLatentAdapter` (28.96M), normal-init:
                    `z_hat_norm = G(z_c_norm, h_q)` (NO residual skip).
     - `none`     : removed (`z_hat_norm = z_c_norm`, used by Exp 2 Direct & Exp 3 BPP-Scratch).
  3. Decoders:
     - `latent_only` : exact E20 107.04M `ConditionalUnet1D(global_cond_dim=3072)` on `z_hat_norm`.
     - `visual_skip` : exact same 107.04M `ConditionalUnet1D(global_cond_dim=3072)` fed by
                       `VisualSkipConditioner(z_hat_norm, h_q)` (2.36M, per-token orthonormal-init
                       768->384 projections on each of 4 behavior tokens and 4 query visual tokens,
                       concatenated into orthogonal 1536+1536=3072 conditioning space).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components
from e5.diffusion import DDIMScheduler
from e5.model import ReferenceReader, ResidualTransformer
from e20.encoders import build_action_decoder
from e20.policy import (
    ContextualTemporalReader,
    _sinusoidal_pos_encoding,
    compute_fair_alignment_loss,
)
from e20_1.policy import AnchorPromptPooler

from . import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ARCH_REGISTRY,
    ArchSpec,
    EMBED_DIM,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    NUM_QUERY_TOKENS,
)

_BPP = import_bpp_components()
bpp_init_weights = _BPP["init_weights"]


class _BehaviorCrossAttnLayer(nn.Module):
    """Single cross-attention layer reading strictly from `v_demo` (frozen `b_mem_norm`).

    Strict isolation invariant:
      - `v_proj` and `out_proj` have `bias=False`.
      - When `is_first_layer=True`, output has NO residual connection from `h_q`, so when
        `b_mem_norm == 0`, the cross-attention output is identically 0 independent of `h_q`
        and `h_mem` (`grad w.r.t. h_q == 0` and `grad w.r.t. h_mem == 0`).
      - When `is_first_layer=False`, `h_q` only modulates attention queries `Q` (never added
        to the residual stream `u`), preserving exact isolation across all layers.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        *,
        is_first_layer: bool = False,
    ):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} not divisible by num_heads={num_heads}")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.is_first_layer = bool(is_first_layer)

        if not self.is_first_layer:
            self.sa_norm = nn.LayerNorm(self.embed_dim)
            self.sa_attn = nn.MultiheadAttention(
                self.embed_dim, self.num_heads, dropout=dropout, batch_first=True
            )
            self.ca_u_norm = nn.LayerNorm(self.embed_dim)
            self.ca_h_norm = nn.LayerNorm(self.embed_dim)
            self.q_cond_proj = nn.Linear(self.embed_dim, self.embed_dim)
        else:
            self.ca_h_norm = nn.LayerNorm(self.embed_dim)

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(ffn_dim), self.embed_dim),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        if not self.is_first_layer:
            nn.init.normal_(self.q_cond_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.q_cond_proj.bias)
        for m in self.ffn:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                nn.init.zeros_(m.bias)

    def _cross_attend(
        self,
        q_in: torch.Tensor,
        k_demo: torch.Tensor,
        v_demo: torch.Tensor,
        tok_pad_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Lq, D = q_in.shape
        Lk = k_demo.shape[1]
        H = self.num_heads
        Dh = self.head_dim

        q = self.q_proj(q_in).view(B, Lq, H, Dh).transpose(1, 2)  # (B, H, Lq, Dh)
        k = self.k_proj(k_demo).view(B, Lk, H, Dh).transpose(1, 2)  # (B, H, Lk, Dh)
        v = self.v_proj(v_demo).view(B, Lk, H, Dh).transpose(1, 2)  # (B, H, Lk, Dh)

        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # (B, H, Lq, Lk)
        if tok_pad_mask is not None:
            mask_b = tok_pad_mask.to(device=logits.device, dtype=torch.bool)
            if mask_b.all(dim=-1).any():
                raise ValueError("tok_pad_mask has an entry with zero valid Demo tokens")
            logits = logits.masked_fill(mask_b[:, None, None, :], float("-inf"))
        attn = torch.softmax(logits, dim=-1)  # (B, H, Lq, Lk) float32
        attn_dropped = self.attn_drop(attn)

        out = torch.matmul(attn_dropped.to(dtype=v.dtype), v)  # (B, H, Lq, Dh)
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        out = self.proj_drop(self.out_proj(out))
        return out, attn

    def forward(
        self,
        u: Optional[torch.Tensor],
        h_q: torch.Tensor,
        q_pos_emb: torch.Tensor,
        k_demo: torch.Tensor,
        v_demo: torch.Tensor,
        tok_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.is_first_layer:
            q_in = self.ca_h_norm(h_q) + q_pos_emb
            x, attn = self._cross_attend(q_in, k_demo, v_demo, tok_pad_mask)
            x = x + self.ffn(self.ffn_norm(x))
            return x, attn

        assert u is not None
        sa_in = self.sa_norm(u)
        sa_out, _ = self.sa_attn(sa_in, sa_in, sa_in, need_weights=False)
        x = u + sa_out
        q_in = self.ca_u_norm(x) + self.q_cond_proj(self.ca_h_norm(h_q) + q_pos_emb)
        ca_out, attn = self._cross_attend(q_in, k_demo, v_demo, tok_pad_mask)
        x = x + ca_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, attn


class CrossAttnBehaviorReader(nn.Module):
    """Query-conditioned Multi-Head Cross-Attention Reader over frozen Demo behavior tokens.

    Lifts Strict Convex Reader's single-scalar simplex constraint (`z_c = sum_i w_i * b_i`)
    by allowing multi-head, per-token, multi-layer query-conditioned attention and value
    recombination across all `4*M` Demo behavior tokens `{b_{i,k}}`, while strictly enforcing:
      1. ZERO `h_mem` value leakage (`V` comes strictly from normalized frozen `b_mem_norm`).
      2. ZERO `h_q` residual shortcut into `z_c_norm` (`h_q` only forms Attention Queries).
    """

    def __init__(
        self,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        num_behavior_tokens: int = NUM_BEHAVIOR_TOKENS,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        demo_context_layers: int = 1,
        cross_layers: int = 2,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_query_tokens = int(num_query_tokens)
        self.num_behavior_tokens = int(num_behavior_tokens)
        self.embed_dim = int(embed_dim)
        self.in_dim = self.num_query_tokens * self.embed_dim  # 3072

        # Demo-side visual temporal context encoder (matches Convex Reader's temporal key coding)
        self.k_in_norm = nn.LayerNorm(self.in_dim)
        self.k_in_proj = nn.Linear(self.in_dim, self.embed_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=int(num_heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.demo_context = nn.TransformerEncoder(enc_layer, num_layers=int(demo_context_layers))

        # Per-token key construction combining visual anchor context + token pos + behavior key
        self.b_key_norm = nn.LayerNorm(self.embed_dim)
        self.b_key_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.tok_key_emb = nn.Parameter(torch.randn(1, 1, self.num_behavior_tokens, self.embed_dim))
        self.k_tok_norm = nn.LayerNorm(self.embed_dim)

        self.q_pos_emb = nn.Parameter(torch.randn(1, self.num_query_tokens, self.embed_dim))
        self.layers = nn.ModuleList(
            [
                _BehaviorCrossAttnLayer(
                    embed_dim=self.embed_dim,
                    num_heads=int(num_heads),
                    ffn_dim=int(ffn_dim),
                    dropout=float(dropout),
                    is_first_layer=(i == 0),
                )
                for i in range(int(cross_layers))
            ]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.k_in_proj, self.b_key_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(proj.bias)
        nn.init.normal_(self.tok_key_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.q_pos_emb, mean=0.0, std=0.02)

    def encode_demo(
        self,
        h_mem: torch.Tensor,
        b_mem_norm: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute `(k_demo, v_demo)` of shape `(B, 4*M, D)` once per Demo."""
        B, M, K, D = b_mem_norm.shape
        x = self.k_in_proj(self.k_in_norm(h_mem.reshape(B, M, self.in_dim)))
        pe = _sinusoidal_pos_encoding(M, self.embed_dim, x.device).to(dtype=x.dtype)
        x = x + pe
        if mem_pad_mask is not None:
            mask_b = mem_pad_mask.to(device=x.device, dtype=torch.bool)
            k_vis = self.demo_context(x, src_key_padding_mask=mask_b)
        else:
            k_vis = self.demo_context(x)

        b_key = self.b_key_proj(self.b_key_norm(b_mem_norm))
        k_tok = self.k_tok_norm(k_vis.unsqueeze(2) + self.tok_key_emb + b_key)
        k_demo = k_tok.reshape(B, M * K, D)
        v_demo = b_mem_norm.reshape(B, M * K, D)
        return k_demo, v_demo

    def forward(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem_norm: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, K, _ = b_mem_norm.shape
        if precomputed_demo is not None:
            k_demo, v_demo = precomputed_demo
        else:
            k_demo, v_demo = self.encode_demo(h_mem, b_mem_norm, mem_pad_mask=mem_pad_mask)

        tok_pad_mask: Optional[torch.Tensor] = None
        if mem_pad_mask is not None:
            tok_pad_mask = (
                mem_pad_mask.to(device=h_q.device, dtype=torch.bool)
                .unsqueeze(-1)
                .expand(B, M, K)
                .reshape(B, M * K)
            )

        u: Optional[torch.Tensor] = None
        last_attn: Optional[torch.Tensor] = None
        for layer in self.layers:
            u, last_attn = layer(u, h_q, self.q_pos_emb, k_demo, v_demo, tok_pad_mask=tok_pad_mask)
        assert u is not None and last_attn is not None

        # Aggregate slot-level attention mass `(B, M)` (sums to 1 over valid slots) for diagnostics
        slot_weights = last_attn.mean(dim=(1, 2)).reshape(B, M, K).sum(dim=-1)
        return u, slot_weights


class BPPScratchReader(nn.Module):
    """From-scratch BPP-style Reader (`AnchorPromptPooler` + N-layer `ReferenceReader`).

    Reads raw Demo dual-camera CLIP anchor features `h_mem` directly with zero pretrained
    BPP weights and zero frozen Behavior Encoder. Matched in parameter count to E20's ICL head.
    """

    def __init__(
        self,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        embed_dim: int = EMBED_DIM,
        num_layers: int = 4,
        num_heads: int = NUM_HEADS,
        max_prompt_tokens: int = MAX_DEMO_LEN,
        dropout: float = 0.1,
        use_attention_sink: bool = True,
        num_attention_sink_tokens: int = NUM_ATTENTION_SINKS,
    ):
        super().__init__()
        self.prompt_pooler = AnchorPromptPooler(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=4.0,
        )
        self.reference_reader = ReferenceReader(
            embed_dim=embed_dim,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            max_prompt_tokens=int(max_prompt_tokens),
            num_query_tokens=int(num_query_tokens),
            dropout=float(dropout),
            use_attention_sink=bool(use_attention_sink),
            num_attention_sink_tokens=int(num_attention_sink_tokens),
        )

    def encode_demo(
        self,
        h_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.prompt_pooler(h_mem, mem_pad_mask=mem_pad_mask)

    def forward(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        precomputed_demo: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M = h_mem.shape[0], h_mem.shape[1]
        M_d = precomputed_demo if precomputed_demo is not None else self.encode_demo(h_mem, mem_pad_mask)
        z_ref, attn = self.reference_reader(
            M_d,
            h_q,
            demo_pad_mask=mem_pad_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        if attn is not None:
            # attn: (L, B, 4, M) with attention sinks stripped -> last layer mean over 4 queries
            w = attn[-1].float().mean(dim=1)  # (B, M)
            w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            weights = w / w_sum
        else:
            if mem_pad_mask is not None:
                valid = (~mem_pad_mask.to(device=h_q.device, dtype=torch.bool)).float()
                weights = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                weights = torch.full((B, M), 1.0 / max(M, 1), device=h_q.device, dtype=torch.float32)
        return z_ref, weights


class DirectLatentAdapter(nn.Module):
    """Parameter-identical 3-layer Transformer Decoder mapping `(z_c_norm, h_q) -> z_hat_norm`
    DIRECTLY (NO residual skip `+ z_c_norm`, standard normal-init `out_proj`).

    Exact same parameter count (28,956,672) and architecture as `e5.model.ResidualTransformer`.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_layers: int = 3,
        num_heads: int = NUM_HEADS,
        ffn_dim: int = 3072,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_query_tokens = int(num_query_tokens)

        layer = nn.TransformerDecoderLayer(
            d_model=self.embed_dim,
            nhead=int(num_heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ref_in_norm = nn.LayerNorm(self.embed_dim)
        self.query_in_norm = nn.LayerNorm(self.embed_dim)
        self.decoder = nn.TransformerDecoder(decoder_layer=layer, num_layers=int(num_layers))
        self.ref_pos_emb = nn.Parameter(torch.randn(1, self.num_query_tokens, self.embed_dim))
        self.query_pos_emb = nn.Parameter(torch.randn(1, self.num_query_tokens, self.embed_dim))
        self.out_norm = nn.LayerNorm(self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.init_weights()

    def init_weights(self) -> None:
        self.decoder.apply(bpp_init_weights)
        for norm in (self.ref_in_norm, self.query_in_norm, self.out_norm):
            nn.init.ones_(norm.weight)
            nn.init.zeros_(norm.bias)
        nn.init.normal_(self.ref_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.query_pos_emb, mean=0.0, std=0.02)
        # Standard normal init (NOT zero-init, since there is no residual skip connection)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, z_ref: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        if z_ref.shape != h_q.shape:
            raise ValueError(f"z_ref {tuple(z_ref.shape)} and h_q {tuple(h_q.shape)} must match")
        h = self.decoder(
            tgt=self.ref_in_norm(z_ref) + self.ref_pos_emb,
            memory=self.query_in_norm(h_q) + self.query_pos_emb,
        )
        return self.out_proj(self.out_norm(h))


class VisualSkipConditioner(nn.Module):
    """Parameter-fair dual-stream conditioning fusion `(z_cond, h_q) -> global_cond (B, 3072)`.

    Projects each of the 4 behavior tokens `768 -> 384` (1536 dims total; >13x E19 G2 erank)
    and each of the 4 LayerNormed query visual tokens `768 -> 384` (1536 dims total) via
    independent per-token orthonormal-initialized linear maps, concatenating them into
    disjoint halves of the exact 3072-dim `ConditionalUnet1D` conditioning vector.
    Adds only 2.36M parameters (+1.5% of 152M policy) so `latent_only` vs `visual_skip`
    is strictly free of the +44M UNet FiLM parameter confounder.
    """

    def __init__(
        self,
        num_behavior_tokens: int = NUM_BEHAVIOR_TOKENS,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        embed_dim: int = EMBED_DIM,
    ):
        super().__init__()
        self.num_behavior_tokens = int(num_behavior_tokens)
        self.num_query_tokens = int(num_query_tokens)
        self.embed_dim = int(embed_dim)
        self.half_dim = self.embed_dim // 2  # 384

        self.z_projs = nn.ModuleList(
            [nn.Linear(self.embed_dim, self.half_dim) for _ in range(self.num_behavior_tokens)]
        )
        self.h_norm = nn.LayerNorm(self.embed_dim)
        self.h_projs = nn.ModuleList(
            [nn.Linear(self.embed_dim, self.half_dim) for _ in range(self.num_query_tokens)]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        # Orthonormal rows (384 x 768) preserve exact unit variance on unit-variance inputs
        for mod in (*self.z_projs, *self.h_projs):
            nn.init.orthogonal_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, z_cond: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        B = z_cond.shape[0]
        h_n = self.h_norm(h_q)
        z_parts = [proj(z_cond[:, k]) for k, proj in enumerate(self.z_projs)]
        h_parts = [proj(h_n[:, k]) for k, proj in enumerate(self.h_projs)]
        c_z = torch.cat(z_parts, dim=-1)  # (B, 1536)
        c_h = torch.cat(h_parts, dim=-1)  # (B, 1536)
        return torch.cat([c_z, c_h], dim=-1).reshape(B, -1)  # (B, 3072)


class E21Policy(nn.Module):
    """Unified modular policy covering all E21 architectures under identical I/O & diffusion head."""

    def __init__(
        self,
        *,
        arch_spec: ArchSpec,
        z_mean: torch.Tensor,
        latent_std_s_c: float,
        action_normalizer: ActionNormalizer,
        lambda_align: Optional[float] = None,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
    ):
        super().__init__()
        self.arch_spec = arch_spec
        self.arch_key = arch_spec.arch_key
        self.reader_type = arch_spec.reader_type
        self.adapter_type = arch_spec.adapter_type
        self.decoder_type = arch_spec.decoder_type
        self.uses_behavior_encoder = bool(arch_spec.uses_behavior_encoder)

        resolved_lam = (
            float(arch_spec.default_lambda_align) if lambda_align is None else float(lambda_align)
        )
        if self.adapter_type == "none" or not self.uses_behavior_encoder:
            resolved_lam = 0.0
        self.lambda_align = resolved_lam
        self.use_align_loss = self.lambda_align > 0.0

        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.input_pertub = float(input_pertub)

        zm = z_mean.detach().clone().float().reshape(1, NUM_BEHAVIOR_TOKENS, EMBED_DIM)
        self.register_buffer("z_mean", zm)
        self.register_buffer(
            "latent_std_s_c", torch.tensor(float(latent_std_s_c), dtype=torch.float32)
        )
        self.action_normalizer = action_normalizer

        # 1. Reader
        if self.reader_type == "convex":
            self.reader: nn.Module = ContextualTemporalReader(
                num_query_tokens=NUM_QUERY_TOKENS,
                embed_dim=EMBED_DIM,
                attn_dim=EMBED_DIM,
                context_layers=int(arch_spec.reader_demo_layers),
                context_heads=NUM_HEADS,
                context_ffn_dim=2048,
                dropout=dropout,
            )
        elif self.reader_type == "xattn":
            self.reader = CrossAttnBehaviorReader(
                num_query_tokens=NUM_QUERY_TOKENS,
                num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
                embed_dim=EMBED_DIM,
                num_heads=NUM_HEADS,
                demo_context_layers=int(arch_spec.reader_demo_layers),
                cross_layers=int(arch_spec.reader_cross_layers),
                ffn_dim=int(arch_spec.reader_ffn_dim),
                dropout=dropout,
            )
        elif self.reader_type == "bpp_scratch":
            self.reader = BPPScratchReader(
                num_query_tokens=NUM_QUERY_TOKENS,
                embed_dim=EMBED_DIM,
                num_layers=int(arch_spec.bpp_reader_layers),
                num_heads=NUM_HEADS,
                max_prompt_tokens=MAX_DEMO_LEN,
                dropout=dropout,
                use_attention_sink=True,
                num_attention_sink_tokens=NUM_ATTENTION_SINKS,
            )
        else:
            raise ValueError(f"Unsupported reader_type={self.reader_type!r}")

        # 2. Adapter
        if self.adapter_type == "residual":
            self.spatial_adapter: Optional[nn.Module] = ResidualTransformer(
                embed_dim=EMBED_DIM,
                num_layers=3,
                num_heads=NUM_HEADS,
                ffn_dim=3072,
                num_query_tokens=NUM_QUERY_TOKENS,
                dropout=dropout,
            )
        elif self.adapter_type == "direct":
            self.spatial_adapter = DirectLatentAdapter(
                embed_dim=EMBED_DIM,
                num_layers=3,
                num_heads=NUM_HEADS,
                ffn_dim=3072,
                num_query_tokens=NUM_QUERY_TOKENS,
                dropout=dropout,
            )
        elif self.adapter_type == "none":
            self.spatial_adapter = None
        else:
            raise ValueError(f"Unsupported adapter_type={self.adapter_type!r}")

        # 3. Decoder Conditioner + Exact Shared 107.04M ConditionalUnet1D
        if self.decoder_type == "visual_skip":
            self.visual_skip_cond: Optional[nn.Module] = VisualSkipConditioner(
                num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
                num_query_tokens=NUM_QUERY_TOKENS,
                embed_dim=EMBED_DIM,
            )
        elif self.decoder_type == "latent_only":
            self.visual_skip_cond = None
        else:
            raise ValueError(f"Unsupported decoder_type={self.decoder_type!r}")

        self.action_decoder = build_action_decoder()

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

    def normalize_z(self, z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw.float() - self.z_mean.to(device=z_raw.device)) / self.latent_std_s_c.to(
            device=z_raw.device
        )

    def denormalize_z(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.z_mean.to(device=z_norm.device) + self.latent_std_s_c.to(
            device=z_norm.device
        ) * z_norm.float()

    def precompute_demo(
        self,
        h_mem: torch.Tensor,
        b_mem: Optional[torch.Tensor] = None,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> Any:
        """Precompute Demo-side representations once per Demo for fast closed-loop serving."""
        if self.reader_type == "convex":
            assert isinstance(self.reader, ContextualTemporalReader)
            return self.reader.encode_demo_keys(h_mem, mem_pad_mask=mem_pad_mask)
        if self.reader_type == "xattn":
            assert isinstance(self.reader, CrossAttnBehaviorReader)
            assert b_mem is not None
            b_norm = self.normalize_z(b_mem).to(dtype=h_mem.dtype)
            return self.reader.encode_demo(h_mem, b_norm, mem_pad_mask=mem_pad_mask)
        if self.reader_type == "bpp_scratch":
            assert isinstance(self.reader, BPPScratchReader)
            return self.reader.encode_demo(h_mem, mem_pad_mask=mem_pad_mask)
        raise RuntimeError(f"Unexpected reader_type={self.reader_type!r}")

    def _build_decoder_cond(self, z_hat_norm: torch.Tensor, h_q: torch.Tensor) -> torch.Tensor:
        if self.visual_skip_cond is not None:
            return self.visual_skip_cond(z_hat_norm.to(dtype=h_q.dtype), h_q)
        return z_hat_norm.reshape(z_hat_norm.shape[0], -1)

    def predict_latent(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: Optional[torch.Tensor],
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        no_demo: bool = False,
        apply_adapter: bool = True,
        override_weights: Optional[torch.Tensor] = None,
        precomputed_demo: Any = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = h_q.shape[0]
        M = h_mem.shape[1]

        if no_demo:
            z_c_norm = torch.zeros(
                (B, NUM_BEHAVIOR_TOKENS, EMBED_DIM), device=h_q.device, dtype=h_q.dtype
            )
            weights = torch.zeros((B, M), device=h_q.device, dtype=torch.float32)
        elif self.reader_type == "convex":
            assert isinstance(self.reader, ContextualTemporalReader)
            assert b_mem is not None
            z_c_raw, weights = self.reader(
                h_q,
                h_mem,
                b_mem,
                mem_pad_mask=mem_pad_mask,
                override_weights=override_weights,
                precomputed_k=precomputed_demo,
            )
            z_c_norm = self.normalize_z(z_c_raw).to(dtype=h_q.dtype)
        elif self.reader_type == "xattn":
            assert isinstance(self.reader, CrossAttnBehaviorReader)
            assert b_mem is not None
            b_norm = self.normalize_z(b_mem).to(dtype=h_q.dtype)
            if override_weights is not None:
                weights = override_weights.float()
                z_c_norm = torch.einsum("bm,bmkd->bkd", weights.to(dtype=b_norm.dtype), b_norm)
            else:
                z_c_norm, weights = self.reader(
                    h_q,
                    h_mem,
                    b_norm,
                    mem_pad_mask=mem_pad_mask,
                    precomputed_demo=precomputed_demo,
                )
        elif self.reader_type == "bpp_scratch":
            assert isinstance(self.reader, BPPScratchReader)
            z_c_norm, weights = self.reader(
                h_q,
                h_mem,
                mem_pad_mask=mem_pad_mask,
                precomputed_demo=precomputed_demo,
                need_weights=need_weights,
            )
        else:
            raise RuntimeError(f"Unexpected reader_type={self.reader_type!r}")

        if self.spatial_adapter is not None and apply_adapter:
            if self.adapter_type == "residual":
                delta_norm = self.spatial_adapter(z_c_norm, h_q)
                z_hat_norm = z_c_norm + delta_norm
            elif self.adapter_type == "direct":
                z_hat_norm = self.spatial_adapter(z_c_norm, h_q)
                delta_norm = z_hat_norm - z_c_norm
            else:
                raise RuntimeError(f"Unexpected adapter_type={self.adapter_type!r}")
        else:
            delta_norm = torch.zeros_like(z_c_norm)
            z_hat_norm = z_c_norm

        return {
            "z_c_norm": z_c_norm,
            "delta_norm": delta_norm,
            "z_hat_norm": z_hat_norm,
            "weights": weights,
        }

    def diffusion_loss(
        self,
        z_hat_norm: torch.Tensor,
        h_q: torch.Tensor,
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
        global_cond = self._build_decoder_cond(z_hat_norm, h_q).to(dtype=noisy.dtype)
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    def compute_loss(
        self,
        *,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: Optional[torch.Tensor],
        mem_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        z_self: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        compute_align_diag: bool = False,
    ) -> Dict[str, torch.Tensor]:
        lat = self.predict_latent(h_q, h_mem, b_mem, mem_pad_mask, need_weights=compute_align_diag)
        z_hat_norm = lat["z_hat_norm"]

        l_action = self.diffusion_loss(
            z_hat_norm, h_q, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
        ).mean()

        if (self.use_align_loss or compute_align_diag) and z_self is not None and self.uses_behavior_encoder:
            z_gt_norm = self.normalize_z(z_self.detach())
            align_dict = compute_fair_alignment_loss(z_hat_norm, z_gt_norm)
            l_align = align_dict["align_loss"]
            l_align_mse = align_dict["align_mse"]
            l_align_cos = align_dict["align_cos_sim"]
        else:
            l_align = torch.zeros((), device=h_q.device, dtype=torch.float32)
            l_align_mse = torch.zeros((), device=h_q.device, dtype=torch.float32)
            l_align_cos = torch.zeros((), device=h_q.device, dtype=torch.float32)

        total_loss = l_action + self.lambda_align * l_align if self.use_align_loss else l_action

        return {
            "loss": total_loss,
            "action_loss": l_action,
            "align_loss": l_align.detach() if not self.use_align_loss else l_align,
            "align_mse": l_align_mse.detach(),
            "align_cos_sim": l_align_cos.detach(),
            "delta_rms": lat["delta_norm"].detach().float().square().mean().sqrt(),
            "z_c_rms": lat["z_c_norm"].detach().float().square().mean().sqrt(),
            "z_hat_rms": z_hat_norm.detach().float().square().mean().sqrt(),
            "weights": lat["weights"].detach(),
        }

    @torch.inference_mode()
    def sample_actions_from_latent(
        self,
        z_hat_norm: torch.Tensor,
        h_q: torch.Tensor,
        *,
        init_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = z_hat_norm.shape[0]
        device = z_hat_norm.device
        global_cond = self._build_decoder_cond(z_hat_norm, h_q)
        x = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn(
                (B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32
            )
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            eps = self.action_decoder(
                x.to(dtype=global_cond.dtype), t, global_cond=global_cond
            ).float()
            x = self.noise_scheduler.step(eps, t, x).prev_sample
        return self.action_normalizer.unnormalize(x)

    @torch.inference_mode()
    def predict_action(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: Optional[torch.Tensor],
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        apply_adapter: bool = True,
        override_weights: Optional[torch.Tensor] = None,
        precomputed_demo: Any = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        lat = self.predict_latent(
            h_q,
            h_mem,
            b_mem,
            mem_pad_mask=mem_pad_mask,
            no_demo=no_demo,
            apply_adapter=apply_adapter,
            override_weights=override_weights,
            precomputed_demo=precomputed_demo,
            need_weights=need_weights,
        )
        action_10d = self.sample_actions_from_latent(lat["z_hat_norm"], h_q, init_noise=init_noise)
        return {"action_10d": action_10d, **lat}

    def parameter_summary(self) -> Dict[str, Any]:
        def _cnt(mod: Optional[nn.Module]) -> Dict[str, int]:
            if mod is None:
                return {"total": 0, "trainable": 0}
            return {
                "total": sum(p.numel() for p in mod.parameters()),
                "trainable": sum(p.numel() for p in mod.parameters() if p.requires_grad),
            }

        reader_cnt = _cnt(self.reader)
        adapter_cnt = _cnt(self.spatial_adapter)
        vskip_cnt = _cnt(self.visual_skip_cond)
        decoder_cnt = _cnt(self.action_decoder)
        return {
            "arch_key": self.arch_key,
            "modules": {
                "reader": reader_cnt,
                "spatial_adapter": adapter_cnt,
                "visual_skip_cond": vskip_cnt,
                "action_decoder": decoder_cnt,
            },
            "icl_head_trainable": reader_cnt["trainable"] + adapter_cnt["trainable"],
            "decoder_total_trainable": vskip_cnt["trainable"] + decoder_cnt["trainable"],
            "policy_total": sum(p.numel() for p in self.parameters()),
            "policy_trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }


def build_e21_policy(
    *,
    arch_key: str,
    z_mean: torch.Tensor,
    latent_std_s_c: float,
    action_normalizer: ActionNormalizer,
    lambda_align: Optional[float] = None,
    dropout: float = 0.1,
) -> E21Policy:
    if arch_key not in ARCH_REGISTRY:
        raise KeyError(f"Unknown arch_key={arch_key!r}; valid={list(ARCH_REGISTRY.keys())}")
    return E21Policy(
        arch_spec=ARCH_REGISTRY[arch_key],
        z_mean=z_mean,
        latent_std_s_c=latent_std_s_c,
        action_normalizer=action_normalizer,
        lambda_align=lambda_align,
        dropout=dropout,
    )
