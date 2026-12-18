#!/usr/bin/env python3
"""Fixed Slim 4x4 Spatial-Grid DINOv2 (Stride-4) BPP Policy (`d0_2_fix_qknorm`, ~44.68M).

Strict minimal diff over `exp_d/d0_2_slim4x4/policy.py` (`44.67M`):
  1. `reader_in_proj`: retains `demo_in_norm (LayerNorm)` and multiplies demo output by a learnable
     scalar `alpha_m` initialized to `0.1` (matching `D0_1`'s ~0.09 input scale).
  2. `QKNormReferenceReader`: per-head `RMSNorm(head_dim=48)` with learnable `weight` (init `1.0`)
     applied to split-head `Q` and `K` before cross-attention dot product in all 4 decoder layers.
  3. Unbound query-side positional embeddings: `query_{frame,cam,spatial}_pos_emb` are completely
     independent from `demo_{frame,cam,spatial}_pos_emb` & `AnchorPromptPooler4x4`, so freezing
     the demo encoder in Stage 1 (`D1`) leaves 100% of query-side parameters trainable.
  4. Native support for BOTH end-to-end Scratch (`demo_chunks`) AND frozen `D1` precomputed
     `(M, 4, 768)` chunk features (`precomputed_demo_768`) via the exact same downstream interface.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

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

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components
from e5.diffusion import DDIMScheduler

from exp_d.d0_1.p4x4_policy import OnlineDINOv2P4x4Encoder, verify_p4x4_parity
from exp_d.d0_2_fix import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    GLOBAL_COND_DIM,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_QUERY_TOKENS_4X4,
    POOLER_HEADS,
    QUERY_FRAMES,
    QUERY_VIEWS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)
from exp_d.d0_2_slim4x4.policy import AnchorPromptPooler4x4, SlimSpatialVisualSkipConditioner

ConditionalUnet1D = import_bpp_components()["ConditionalUnet1D"]


class QKNormCrossAttention(nn.Module):
    """Multi-head cross-attention with optional per-head QK-RMSNorm (`head_dim = d_model // nhead`)."""

    def __init__(
        self,
        embed_dim: int = READER_DIM,
        num_heads: int = READER_HEADS,
        dropout: float = 0.1,
        use_qk_rmsnorm: bool = True,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, f"embed_dim={embed_dim} not divisible by num_heads={num_heads}"
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.attn_dropout = float(dropout)
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

        if self.use_qk_rmsnorm:
            self.q_norm: nn.Module = nn.RMSNorm(self.head_dim, eps=rms_eps)
            self.k_norm: nn.Module = nn.RMSNorm(self.head_dim, eps=rms_eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def init_weights(self) -> None:
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(proj.bias)
        if self.use_qk_rmsnorm:
            nn.init.ones_(self.q_norm.weight)
            nn.init.ones_(self.k_norm.weight)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        return_diagnostics: bool = False,
        num_sink_tokens: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, float]]]:
        """
        Args:
            query: `(B, L_q, D)`
            memory: `(B, L_m, D)`
            key_padding_mask: `(B, L_m)` bool, True = padded / ignore.
        Returns:
            out: `(B, L_q, D)`
            attn_weights: optional `(B, L_q, L_m)` (averaged) or `(B, H, L_q, L_m)`
            diag: optional dict of per-layer Q/K/V norms, entropy, and sink mass
        """
        B, L_q, D = query.shape
        L_m = memory.shape[1]

        q = self.q_proj(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L_q, dh)
        k = self.k_proj(memory).view(B, L_m, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L_m, dh)
        v = self.v_proj(memory).view(B, L_m, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, L_m, dh)

        diag: Optional[Dict[str, float]] = None
        if return_diagnostics:
            q_pre_norm = float(q.detach().float().norm(dim=-1).mean().item())
            k_pre_norm = float(k.detach().float().norm(dim=-1).mean().item())
            v_norm = float(v.detach().float().norm(dim=-1).mean().item())
            if num_sink_tokens > 0 and L_m > num_sink_tokens:
                k_sink_pre = float(k[:, :, :num_sink_tokens].detach().float().norm(dim=-1).mean().item())
                k_demo_pre = float(k[:, :, num_sink_tokens:].detach().float().norm(dim=-1).mean().item())
                v_sink = float(v[:, :, :num_sink_tokens].detach().float().norm(dim=-1).mean().item())
                v_demo = float(v[:, :, num_sink_tokens:].detach().float().norm(dim=-1).mean().item())
            else:
                k_sink_pre = k_demo_pre = v_sink = v_demo = 0.0

        # Per-head QK-RMSNorm applied strictly BEFORE dot product
        q = self.q_norm(q)
        k = self.k_norm(k)

        if (not need_weights) and (not return_diagnostics):
            sdpa_mask: Optional[torch.Tensor] = None
            if key_padding_mask is not None:
                # PyTorch SDPA bool mask: True = attend, False = mask out
                sdpa_mask = (~key_padding_mask)[:, None, None, :]
            if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
                with sdpa_kernel(_FLASH_SDPA_PRIORITY, set_priority=True):
                    out = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        attn_mask=sdpa_mask,
                        dropout_p=self.attn_dropout if self.training else 0.0,
                    )
            else:
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=sdpa_mask,
                    dropout_p=self.attn_dropout if self.training else 0.0,
                )
            attn_weights = None
        else:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # (B, H, L_q, L_m)
            if key_padding_mask is not None:
                scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
            attn_probs = F.softmax(scores, dim=-1)  # (B, H, L_q, L_m) fp32
            if return_diagnostics:
                ent = -(attn_probs * torch.log(attn_probs.clamp_min(1e-12))).sum(dim=-1).mean().item()
                s_mass = (
                    float(attn_probs[:, :, :, :num_sink_tokens].sum(dim=-1).mean().item())
                    if num_sink_tokens > 0
                    else 0.0
                )
                diag = {
                    "q_pre_norm": round(q_pre_norm, 4),
                    "k_pre_norm": round(k_pre_norm, 4),
                    "k_sink_pre_norm": round(k_sink_pre, 4),
                    "k_demo_pre_norm": round(k_demo_pre, 4),
                    "q_post_norm": round(float(q.detach().float().norm(dim=-1).mean().item()), 4),
                    "k_post_norm": round(float(k.detach().float().norm(dim=-1).mean().item()), 4),
                    "v_norm": round(v_norm, 4),
                    "v_sink_norm": round(v_sink, 4),
                    "v_demo_norm": round(v_demo, 4),
                    "attn_entropy": round(float(ent), 4),
                    "sink_mass": round(s_mass, 4),
                }
            probs_drop = F.dropout(attn_probs, p=self.attn_dropout, training=self.training)
            out = torch.matmul(probs_drop.to(dtype=v.dtype), v)
            if need_weights:
                attn_weights = attn_probs.mean(dim=1) if average_attn_weights else attn_probs
            else:
                attn_weights = None

        out = out.transpose(1, 2).contiguous().view(B, L_q, D)
        out = self.out_proj(out)
        return out, attn_weights, diag


class QKNormTransformerDecoderLayer(nn.Module):
    """Pre-LN TransformerDecoderLayer matching BPP `TransformerDecoderLayerWithAttn` + QK-RMSNorm cross-attn."""

    def __init__(
        self,
        d_model: int = READER_DIM,
        nhead: int = READER_HEADS,
        dim_feedforward: int = 4 * READER_DIM,
        dropout: float = 0.1,
        use_qk_rmsnorm: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.nhead = int(nhead)

        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = QKNormCrossAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            use_qk_rmsnorm=use_qk_rmsnorm,
        )
        self.dropout2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout3 = nn.Dropout(dropout)

    def init_weights(self) -> None:
        # Match `bpp_init_weights` exactly across all submodules
        for norm in (self.norm1, self.norm2, self.norm3):
            nn.init.ones_(norm.weight)
            nn.init.zeros_(norm.bias)
        for name in ("in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"):
            w = getattr(self.self_attn, name, None)
            if w is not None:
                nn.init.normal_(w, mean=0.0, std=0.02)
        for name in ("in_proj_bias", "bias_k", "bias_v"):
            b = getattr(self.self_attn, name, None)
            if b is not None:
                nn.init.zeros_(b)
        nn.init.normal_(self.self_attn.out_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.self_attn.out_proj.bias)

        self.cross_attn.init_weights()

        for lin in (self.linear1, self.linear2):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            nn.init.zeros_(lin.bias)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        *,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        return_diagnostics: bool = False,
        num_sink_tokens: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict[str, float]]]:
        x = tgt
        x_sa_in = self.norm1(x)
        sa_out, _ = self.self_attn(x_sa_in, x_sa_in, x_sa_in, need_weights=False)
        x = x + self.dropout1(sa_out)

        ca_out, ca_w, diag = self.cross_attn(
            self.norm2(x),
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=average_attn_weights,
            return_diagnostics=return_diagnostics,
            num_sink_tokens=num_sink_tokens,
        )
        x = x + self.dropout2(ca_out)

        ff = self.linear2(self.dropout(self.activation(self.linear1(self.norm3(x)))))
        x = x + self.dropout3(ff)
        return x, ca_w, diag


class QKNormReferenceReader(nn.Module):
    """4-layer Pre-LN ReferenceReader with attention sinks and per-head QK-RMSNorm cross-attention."""

    def __init__(
        self,
        embed_dim: int = READER_DIM,
        num_layers: int = READER_LAYERS,
        num_heads: int = READER_HEADS,
        max_prompt_tokens: int = MAX_DEMO_LEN * DEMO_LATENT_SLOTS,
        num_query_tokens: int = NUM_QUERY_TOKENS_4X4,
        dropout: float = 0.1,
        use_attention_sink: bool = True,
        num_attention_sink_tokens: int = NUM_ATTENTION_SINKS,
        use_qk_rmsnorm: bool = True,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.num_query_tokens = int(num_query_tokens)
        self.use_attention_sink = bool(use_attention_sink)
        self.num_attention_sink_tokens = int(num_attention_sink_tokens) if self.use_attention_sink else 0
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        self.layers = nn.ModuleList(
            [
                QKNormTransformerDecoderLayer(
                    d_model=self.embed_dim,
                    nhead=self.num_heads,
                    dim_feedforward=4 * self.embed_dim,
                    dropout=float(dropout),
                    use_qk_rmsnorm=self.use_qk_rmsnorm,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.prompt_pos_emb = nn.Parameter(torch.empty(1, self.max_prompt_tokens, self.embed_dim))
        self.prompt_current_obs_pos_emb = nn.Parameter(
            torch.empty(1, self.num_query_tokens, self.embed_dim)
        )
        if self.use_attention_sink:
            self.attention_sink_tokens = nn.Parameter(
                torch.empty(1, self.num_attention_sink_tokens, self.embed_dim)
            )
        else:
            self.attention_sink_tokens = None

        self.init_weights()

    def init_weights(self) -> None:
        for layer in self.layers:
            layer.init_weights()
        nn.init.normal_(self.prompt_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.prompt_current_obs_pos_emb, mean=0.0, std=0.02)
        if self.attention_sink_tokens is not None:
            nn.init.normal_(self.attention_sink_tokens, mean=0.0, std=0.02)

    def forward(
        self,
        M_d: torch.Tensor,
        h_q: torch.Tensor,
        *,
        demo_pad_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        average_attn_weights: bool = True,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]] | Tuple[torch.Tensor, Optional[torch.Tensor], List[Dict[str, float]]]:
        B, P, D = M_d.shape
        if P > self.max_prompt_tokens:
            raise ValueError(f"Demo length {P} exceeds max_prompt_tokens {self.max_prompt_tokens}")
        if h_q.shape != (B, self.num_query_tokens, D):
            raise ValueError(f"Expected h_q ({B}, {self.num_query_tokens}, {D}), got {tuple(h_q.shape)}")

        memory = M_d + self.prompt_pos_emb[:, :P, :]
        mask = demo_pad_mask
        n_sinks = self.num_attention_sink_tokens
        if self.attention_sink_tokens is not None:
            sink = self.attention_sink_tokens.expand(B, n_sinks, D)
            memory = torch.cat([sink, memory], dim=1)
            if mask is not None:
                sink_mask = torch.zeros((B, n_sinks), device=mask.device, dtype=torch.bool)
                mask = torch.cat([sink_mask, mask], dim=1)

        x = h_q + self.prompt_current_obs_pos_emb
        attn_list: List[torch.Tensor] = []
        diag_list: List[Dict[str, float]] = []

        for l_idx, layer in enumerate(self.layers):
            x, ca_w, diag = layer(
                x,
                memory,
                memory_key_padding_mask=mask,
                need_weights=need_weights,
                average_attn_weights=average_attn_weights,
                return_diagnostics=return_diagnostics,
                num_sink_tokens=n_sinks,
            )
            if need_weights and ca_w is not None:
                attn_list.append(ca_w[..., n_sinks:] if n_sinks > 0 else ca_w)
            if return_diagnostics and diag is not None:
                diag["layer"] = l_idx
                diag_list.append(diag)

        attn_out = torch.stack(attn_list, dim=0) if need_weights else None
        if return_diagnostics:
            return x, attn_out, diag_list
        return x, attn_out


class FixedSlimSpatialBPPPolicy(nn.Module):
    """Fixed Slim 4x4 DINOv2 (stride-4) BPP policy (`d0_2_fix_qknorm`, ~44.68M params).

    Supports BOTH:
      - Stage 0 Scratch (`frozen_demo_encoder=False`): trains `AnchorPromptPooler4x4` + demo pos embs
        end-to-end together with the downstream policy.
      - Stage 1 D1 Frozen (`frozen_demo_encoder=True`): skips `AnchorPromptPooler4x4` + demo pos embs
        and ingests precomputed frozen `(B, M, 4, 768)` chunk features directly via
        `project_demo_tokens(...)` while keeping 100% of query-side pos embeddings trainable.
    """

    def __init__(
        self,
        *,
        action_normalizer: ActionNormalizer,
        latent_slots: int = DEMO_LATENT_SLOTS,
        reader_dim: int = READER_DIM,
        reader_heads: int = READER_HEADS,
        reader_layers: int = READER_LAYERS,
        cond_proj_dim: int = COND_PROJ_DIM,
        unet_down_dims: Sequence[int] = UNET_DOWN_DIMS,
        diffusion_step_embed_dim: int = UNET_DIFFUSION_STEP_DIM,
        kernel_size: int = UNET_KERNEL_SIZE,
        n_groups: int = UNET_N_GROUPS,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
        use_query_in_norm: bool = True,
        use_demo_in_norm: bool = True,
        demo_alpha_init: Optional[float] = DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm: bool = True,
        frozen_demo_encoder: bool = False,
        max_params_limit: Optional[int] = MAX_PARAMS_LIMIT,
    ):
        super().__init__()
        self.action_normalizer = action_normalizer
        self.latent_slots = int(latent_slots)
        self.reader_dim = int(reader_dim)
        self.reader_heads = int(reader_heads)
        self.reader_layers = int(reader_layers)
        self.cond_proj_dim = int(cond_proj_dim)
        self.unet_down_dims = tuple(int(x) for x in unet_down_dims)
        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.input_pertub = float(input_pertub)
        self.use_query_in_norm = bool(use_query_in_norm)
        self.use_demo_in_norm = bool(use_demo_in_norm)
        self.demo_alpha_init = float(demo_alpha_init) if demo_alpha_init is not None else None
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)
        self.frozen_demo_encoder = bool(frozen_demo_encoder)

        # 1a. UNBOUND query-side factorized positional embeddings (ALWAYS trainable, even in D1!)
        self.query_frame_pos_emb = nn.Parameter(torch.empty(1, QUERY_FRAMES, 1, 1, DINO_DIM))
        self.query_cam_pos_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, DINO_DIM))
        self.query_spatial_pos_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, DINO_DIM))
        for p in (self.query_frame_pos_emb, self.query_cam_pos_emb, self.query_spatial_pos_emb):
            nn.init.normal_(p, mean=0.0, std=0.02)

        # 1b. Reader-interface slot positional embedding (ALWAYS trainable, added before demo_in_norm)
        self.slot_pos_emb = nn.Parameter(torch.empty(1, 1, self.latent_slots, DINO_DIM))
        nn.init.normal_(self.slot_pos_emb, mean=0.0, std=0.02)

        # 2. Demo-side encoder & independent demo pos embeddings (ONLY for Scratch mode; omitted in frozen D1)
        if not self.frozen_demo_encoder:
            self.demo_frame_pos_emb = nn.Parameter(
                torch.empty(1, 1, CHUNK_FRAMES_S4, 1, 1, DINO_DIM)
            )
            self.demo_cam_pos_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_CAMERAS, 1, DINO_DIM))
            self.demo_spatial_pos_emb = nn.Parameter(
                torch.empty(1, 1, 1, 1, NUM_PATCHES_4X4, DINO_DIM)
            )
            for p in (self.demo_frame_pos_emb, self.demo_cam_pos_emb, self.demo_spatial_pos_emb):
                nn.init.normal_(p, mean=0.0, std=0.02)

            self.prompt_pooler: Optional[AnchorPromptPooler4x4] = AnchorPromptPooler4x4(
                embed_dim=DINO_DIM,
                num_heads=POOLER_HEADS,
                mlp_ratio=4.0,
                latent_len=self.latent_slots,
            )
        else:
            self.register_parameter("demo_frame_pos_emb", None)
            self.register_parameter("demo_cam_pos_emb", None)
            self.register_parameter("demo_spatial_pos_emb", None)
            self.prompt_pooler = None

        # 3. Alignment projections (768 -> 384) + learnable scalar `alpha_m` on demo output
        self.query_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_query_in_norm else nn.Identity()
        self.demo_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_demo_in_norm else nn.Identity()
        self.query_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
        self.demo_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
        for lin in (self.query_in_proj, self.demo_in_proj):
            nn.init.orthogonal_(lin.weight)
            nn.init.zeros_(lin.bias)

        if self.demo_alpha_init is not None:
            self.alpha_m: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(self.demo_alpha_init, dtype=torch.float32)
            )
        else:
            self.register_parameter("alpha_m", None)

        # 4. Fixed 4-layer ReferenceReader (d=384, h=8, ffn=1536, 4 sinks, per-head QK-RMSNorm)
        self.reference_reader = QKNormReferenceReader(
            embed_dim=self.reader_dim,
            num_layers=self.reader_layers,
            num_heads=self.reader_heads,
            max_prompt_tokens=MAX_DEMO_LEN * self.latent_slots,
            num_query_tokens=NUM_QUERY_TOKENS_4X4,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
            use_qk_rmsnorm=self.use_qk_rmsnorm,
        )

        # 5. Position-preserving dual-stream conditioner -> global_cond_dim = 1536
        self.visual_skip_cond = SlimSpatialVisualSkipConditioner(
            num_views=QUERY_VIEWS,
            num_patches=NUM_PATCHES_4X4,
            z_dim=self.reader_dim,
            h_dim=DINO_DIM,
            proj_dim=self.cond_proj_dim,
        )
        self.global_cond_dim = int(self.visual_skip_cond.out_dim)
        if self.cond_proj_dim == COND_PROJ_DIM:
            assert self.global_cond_dim == GLOBAL_COND_DIM

        # 6. Slimmed ConditionalUnet1D ([128, 256, 512], global_cond_dim=1536)
        self.action_decoder = ConditionalUnet1D(
            input_dim=ACTION_DIM_10D,
            local_cond_dim=None,
            global_cond_dim=self.global_cond_dim,
            diffusion_step_embed_dim=int(diffusion_step_embed_dim),
            down_dims=list(self.unet_down_dims),
            kernel_size=int(kernel_size),
            n_groups=int(n_groups),
            cond_predict_scale=True,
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

        if max_params_limit is not None:
            tot = self.parameter_summary()["total_trainable"]
            assert tot <= int(max_params_limit), (
                f"Total trainable params {tot:,} exceeds limit {int(max_params_limit):,}!"
            )

    def parameter_summary(self) -> Dict[str, Any]:
        q_pos_n = sum(
            p.numel()
            for p in (
                self.query_frame_pos_emb,
                self.query_cam_pos_emb,
                self.query_spatial_pos_emb,
                self.slot_pos_emb,
            )
            if p is not None and p.requires_grad
        )
        d_pos_n = sum(
            p.numel()
            for p in (
                self.demo_frame_pos_emb,
                self.demo_cam_pos_emb,
                self.demo_spatial_pos_emb,
            )
            if p is not None and p.requires_grad
        )
        pool_n = (
            sum(p.numel() for p in self.prompt_pooler.parameters() if p.requires_grad)
            if self.prompt_pooler is not None
            else 0
        )
        proj_n = sum(
            p.numel()
            for m in (self.query_in_norm, self.query_in_proj, self.demo_in_norm, self.demo_in_proj)
            for p in m.parameters()
            if p.requires_grad
        ) + (self.alpha_m.numel() if (self.alpha_m is not None and self.alpha_m.requires_grad) else 0)
        read_n = sum(p.numel() for p in self.reference_reader.parameters() if p.requires_grad)
        cond_n = sum(p.numel() for p in self.visual_skip_cond.parameters() if p.requires_grad)
        unet_n = sum(p.numel() for p in self.action_decoder.parameters() if p.requires_grad)
        tot = q_pos_n + d_pos_n + pool_n + proj_n + read_n + cond_n + unet_n
        actual_tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert tot == actual_tot, f"Param accounting mismatch: {tot} != {actual_tot}"
        return {
            "query_and_slot_pos_emb": q_pos_n,
            "demo_pos_emb": d_pos_n,
            "pos_embeddings": q_pos_n + d_pos_n,
            "prompt_pooler": pool_n,
            "reader_in_proj": proj_n,
            "reference_reader": read_n,
            "visual_skip_cond": cond_n,
            "action_decoder": unet_n,
            "total_trainable": tot,
        }

    def format_parameter_table(self) -> str:
        ps = self.parameter_summary()
        tot = ps["total_trainable"]
        mode = "FROZEN_D1_DOWNSTREAM" if self.frozen_demo_encoder else "SCRATCH_E2E"
        rows = [
            ("query_and_slot_pos_emb (unbound query + slot)", ps["query_and_slot_pos_emb"]),
            ("demo_pos_emb (demo frame/cam/4x4)", ps["demo_pos_emb"]),
            ("prompt_pooler (AnchorPromptPooler4x4, 768d, K=4)", ps["prompt_pooler"]),
            (
                f"reader_in_proj (qLN={self.use_query_in_norm}, dLN={self.use_demo_in_norm}, alpha_m={self.demo_alpha_init})",
                ps["reader_in_proj"],
            ),
            (
                f"reference_reader ({self.reader_layers}L, d={self.reader_dim}, h={self.reader_heads}, qk_rms={self.use_qk_rmsnorm})",
                ps["reference_reader"],
            ),
            (f"visual_skip_cond (pos-preserving -> {self.global_cond_dim})", ps["visual_skip_cond"]),
            (
                f"action_decoder (ConditionalUnet1D {list(self.unet_down_dims)}, cond={self.global_cond_dim})",
                ps["action_decoder"],
            ),
        ]
        lines = [f"[D0_2_Fix Policy Parameter Breakdown | mode={mode}]"]
        for label, n in rows:
            lines.append(f"  - {label:64s}: {n:11,d} ({n/1e6:6.3f}M, {100.0*n/max(tot,1):5.1f}%)")
        lines.append(f"  => {'TOTAL TRAINABLE':63s}: {tot:11,d} ({tot/1e6:6.3f}M)")
        return "\n".join(lines)

    def encode_query(self, obs_4x4: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `obs_4x4 (B, 2, 2, 16, 768)` using UNBOUND query positional embeddings."""
        B = obs_4x4.shape[0]
        h_q_raw = (
            obs_4x4
            + self.query_frame_pos_emb
            + self.query_cam_pos_emb
            + self.query_spatial_pos_emb
        ).reshape(B, NUM_QUERY_TOKENS_4X4, DINO_DIM)
        h_q_reader = self.query_in_proj(self.query_in_norm(h_q_raw))
        return h_q_raw, h_q_reader

    def project_demo_tokens(
        self,
        m_d_768: torch.Tensor,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project `(B, M, 4, 768)` pooled chunk tokens (Scratch or frozen D1) -> `(B, M, 4, 384)`."""
        m_d_in = m_d_768 + self.slot_pos_emb
        m_d = self.demo_in_proj(self.demo_in_norm(m_d_in))
        if self.alpha_m is not None:
            m_d = m_d * self.alpha_m
        if chunk_pad_mask is not None:
            m_d = m_d.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)
        return m_d

    def encode_demo(
        self,
        demo_chunks: torch.Tensor,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode raw `demo_chunks (B, M, 4, 2, 16, 768)` -> `M_d (B, M, 4, 384)` (Scratch mode)."""
        assert self.prompt_pooler is not None and self.demo_frame_pos_emb is not None, (
            "encode_demo(demo_chunks) requires frozen_demo_encoder=False; pass precomputed_demo_768 instead."
        )
        B, M, Tf, C, P, D = demo_chunks.shape
        x = (
            demo_chunks
            + self.demo_frame_pos_emb[:, :, :Tf]
            + self.demo_cam_pos_emb
            + self.demo_spatial_pos_emb
        ).reshape(B, M, Tf * C * P, D)
        tok_pad: Optional[torch.Tensor] = None
        if demo_frame_pad is not None:
            tok_pad = (
                demo_frame_pad[:, :, :, None, None]
                .expand(B, M, Tf, C, P)
                .reshape(B, M, Tf * C * P)
            )
        m_d_768 = self.prompt_pooler(x, token_pad_mask=tok_pad, chunk_pad_mask=chunk_pad_mask)
        return self.project_demo_tokens(m_d_768, chunk_pad_mask=chunk_pad_mask)

    def read_demo(
        self,
        h_q_reader: torch.Tensor,
        *,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Dict[str, float]]]:
        B = h_q_reader.shape[0]
        if no_demo:
            M = chunk_pad_mask.shape[1] if chunk_pad_mask is not None else 1
            z_ref = torch.zeros_like(h_q_reader)
            weights = torch.zeros((B, M), device=h_q_reader.device, dtype=torch.float32)
            sink_mass = torch.zeros((B,), device=h_q_reader.device, dtype=torch.float32)
            if return_diagnostics:
                return z_ref, weights, sink_mass, []
            return z_ref, weights, sink_mass

        if precomputed_demo is not None:
            m_d = precomputed_demo  # already projected (B, M, 4, 384)
        elif precomputed_demo_768 is not None:
            m_d = self.project_demo_tokens(precomputed_demo_768, chunk_pad_mask=chunk_pad_mask)
        else:
            assert demo_chunks is not None
            m_d = self.encode_demo(
                demo_chunks, demo_frame_pad=demo_frame_pad, chunk_pad_mask=chunk_pad_mask
            )

        M = m_d.shape[1]
        K = self.latent_slots
        m_flat = m_d.reshape(B, M * K, self.reader_dim)
        pad_flat = (
            chunk_pad_mask[:, :, None].expand(B, M, K).reshape(B, M * K)
            if chunk_pad_mask is not None
            else None
        )

        rr_out = self.reference_reader(
            m_flat,
            h_q_reader,
            demo_pad_mask=pad_flat,
            need_weights=need_weights,
            average_attn_weights=True,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            z_ref, attn, diag_list = rr_out
        else:
            z_ref, attn = rr_out
            diag_list = []

        if attn is not None:
            raw_slot = attn[-1].float().mean(dim=1)  # (B, M*K)
            demo_mass = raw_slot.sum(dim=-1)
            sink_mass = (1.0 - demo_mass).clamp(0.0, 1.0)
            chunk_w = raw_slot.reshape(B, M, K).sum(dim=-1)
            weights = chunk_w / chunk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            sink_mass = torch.zeros((B,), device=h_q_reader.device, dtype=torch.float32)
            if chunk_pad_mask is not None:
                valid = (~chunk_pad_mask).float()
                weights = valid / valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            else:
                weights = torch.full(
                    (B, M), 1.0 / max(M, 1), device=h_q_reader.device, dtype=torch.float32
                )
        if return_diagnostics:
            return z_ref, weights, sink_mass, diag_list
        return z_ref, weights, sink_mass

    def diffusion_loss(
        self,
        z_ref: torch.Tensor,
        h_q_raw: torch.Tensor,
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
        global_cond = self.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw).to(
            dtype=noisy.dtype
        )
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    def forward(
        self,
        *,
        obs_4x4: torch.Tensor,
        actions_10d: torch.Tensor,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        return self.compute_loss(
            obs_4x4=obs_4x4,
            actions_10d=actions_10d,
            demo_chunks=demo_chunks,
            demo_frame_pad=demo_frame_pad,
            chunk_pad_mask=chunk_pad_mask,
            precomputed_demo_768=precomputed_demo_768,
            noise=noise,
            pertub=pertub,
            timesteps=timesteps,
            need_weights=need_weights,
        )

    def compute_loss(
        self,
        *,
        obs_4x4: torch.Tensor,
        actions_10d: torch.Tensor,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h_q_raw, h_q_reader = self.encode_query(obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            demo_chunks=demo_chunks,
            demo_frame_pad=demo_frame_pad,
            chunk_pad_mask=chunk_pad_mask,
            precomputed_demo_768=precomputed_demo_768,
            need_weights=need_weights,
        )
        per_sample = self.diffusion_loss(
            z_ref, h_q_raw, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
        )
        loss = per_sample.mean()
        return {
            "loss": loss,
            "action_loss": loss,
            "weights": weights,
            "sink_mass": sink_mass,
        }

    def diagnose_reader(
        self,
        *,
        obs_4x4: torch.Tensor,
        actions_10d: torch.Tensor,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Compute per-layer Q/K/V norms, attention entropy, sink mass, and sink token gradient."""
        was_training = self.training
        self.eval()
        self.zero_grad(set_to_none=True)
        with torch.enable_grad():
            h_q_raw, h_q_reader = self.encode_query(obs_4x4)
            if precomputed_demo_768 is not None:
                m_d = self.project_demo_tokens(precomputed_demo_768, chunk_pad_mask=chunk_pad_mask)
            else:
                assert demo_chunks is not None
                m_d = self.encode_demo(
                    demo_chunks, demo_frame_pad=demo_frame_pad, chunk_pad_mask=chunk_pad_mask
                )
            valid_md = m_d[~chunk_pad_mask] if chunk_pad_mask is not None else m_d.reshape(-1, self.reader_dim)
            md_std = float(valid_md.detach().float().std().item())
            hq_std = float(h_q_reader.detach().float().std().item())

            z_ref, weights, sink_mass, layer_diags = self.read_demo(
                h_q_reader,
                chunk_pad_mask=chunk_pad_mask,
                precomputed_demo=m_d,
                need_weights=True,
                return_diagnostics=True,
            )
            loss = self.diffusion_loss(z_ref, h_q_raw, actions_10d).mean()
            loss.backward()

            sink_grad_norm = 0.0
            sink_param_norm = 0.0
            if self.reference_reader.attention_sink_tokens is not None:
                st = self.reference_reader.attention_sink_tokens
                sink_param_norm = float(st.detach().float().norm().item())
                if st.grad is not None:
                    sink_grad_norm = float(st.grad.detach().float().norm().item())

            alpha_val = float(self.alpha_m.detach().item()) if self.alpha_m is not None else None
            alpha_grad = (
                float(self.alpha_m.grad.detach().item())
                if (self.alpha_m is not None and self.alpha_m.grad is not None)
                else None
            )
        self.zero_grad(set_to_none=True)
        if was_training:
            self.train()
        return {
            "hq_reader_std": round(hq_std, 4),
            "md_reader_std": round(md_std, 4),
            "alpha_m": round(alpha_val, 5) if alpha_val is not None else None,
            "alpha_m_grad": round(alpha_grad, 6) if alpha_grad is not None else None,
            "sink_param_norm": round(sink_param_norm, 5),
            "sink_grad_norm": round(sink_grad_norm, 6),
            "last_layer_sink_mass": round(float(sink_mass.mean().item()), 5),
            "last_layer_max_w": round(float(weights.max(dim=-1).values.mean().item()), 5),
            "layers": layer_diags,
        }

    @torch.inference_mode()
    def predict_action(
        self,
        obs_4x4: torch.Tensor,
        *,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo_768: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B = obs_4x4.shape[0]
        device = obs_4x4.device
        h_q_raw, h_q_reader = self.encode_query(obs_4x4)
        z_ref, weights, sink_mass = self.read_demo(
            h_q_reader,
            demo_chunks=demo_chunks,
            demo_frame_pad=demo_frame_pad,
            chunk_pad_mask=chunk_pad_mask,
            precomputed_demo_768=precomputed_demo_768,
            precomputed_demo=precomputed_demo,
            no_demo=no_demo,
            need_weights=need_weights,
        )
        global_cond = self.visual_skip_cond(z_ref.to(dtype=h_q_raw.dtype), h_q_raw)

        traj = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn(
                (B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32
            )
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            t_b = t.expand(B) if t.ndim == 0 else t
            eps = self.action_decoder(
                traj.to(dtype=global_cond.dtype), t_b, global_cond=global_cond
            ).float()
            traj = self.noise_scheduler.step(eps, t, traj).prev_sample

        action_10d = self.action_normalizer.unnormalize(traj)
        return {
            "action_10d": action_10d,
            "weights": weights,
            "sink_mass": sink_mass,
        }


__all__ = [
    "AnchorPromptPooler4x4",
    "FixedSlimSpatialBPPPolicy",
    "OnlineDINOv2P4x4Encoder",
    "QKNormCrossAttention",
    "QKNormReferenceReader",
    "QKNormTransformerDecoderLayer",
    "SlimSpatialVisualSkipConditioner",
    "verify_p4x4_parity",
]
