#!/usr/bin/env python3
"""E42-v2 `ReuseACLPolicy`: Reuse-Action-Conditioned In-Context Manipulation Policy.

Extends `X_Res_Vis` with three strictly zero-leakage, Reuse-driven upgrades:
  1. Demo-Side Reuse-IDM Action Memory (`a_mem_norm`, shape `(B, M, 16, 10)`):
     Inferred purely from the RGB Demo video via the frozen 5%-S5-trained `Reuse-IDM`.
     Fused into both the Reader's keys/values AND directly read out via the Reader's
     cross-attention weights `w_anchor` as a soft Demo action-chunk prior `a_readout`.
  2. Strict `no_demo` isolation invariant:
     All action-memory projections use bias-free linear layers + RMSNorm, so when
     `b_mem == 0` and `a_mem_norm == 0`, both `z_c_norm` and `a_readout` are identically 0.
  3. Visual-Skip Conditioning Dropout (training only):
     Prevents the diffusion decoder from memorizing seen `(Phase 1 -> Phase 2)` visual
     shortcuts on compositional benchmarks, forcing faithful conditioning on Demo tokens.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.actions import ActionNormalizer
from e5.diffusion import DDIMScheduler
from e5.model import ResidualTransformer
from e20.encoders import build_action_decoder
from e20.policy import _sinusoidal_pos_encoding, compute_fair_alignment_loss
from e21 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    EMBED_DIM,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    NUM_QUERY_TOKENS,
)
from e21.policy import VisualSkipConditioner, _BehaviorCrossAttnLayer


class _BiasFreeRMSNorm(nn.Module):
    """RMSNorm without shift/bias so `norm(0) == 0` identically."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class ReuseActionCrossAttnReader(nn.Module):
    """Cross-Attention Behavior + Reuse-Action Reader with direct `a_readout` prior."""

    def __init__(
        self,
        *,
        embed_dim: int = EMBED_DIM,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        num_behavior_tokens: int = NUM_BEHAVIOR_TOKENS,
        num_heads: int = NUM_HEADS,
        demo_context_layers: int = 2,
        cross_layers: int = 2,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        action_chunk_dim: int = ACTION_HORIZON * ACTION_DIM_10D,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_query_tokens = int(num_query_tokens)
        self.num_behavior_tokens = int(num_behavior_tokens)
        self.in_dim = self.num_query_tokens * self.embed_dim
        self.action_chunk_dim = int(action_chunk_dim)

        # Demo-side visual temporal context encoder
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

        # Behavior key + bias-free Reuse-Action memory encoder (exact 0 on zero input!)
        self.b_key_norm = nn.LayerNorm(self.embed_dim)
        self.b_key_proj = nn.Linear(self.embed_dim, self.embed_dim)

        self.a_mem_enc = nn.Sequential(
            _BiasFreeRMSNorm(self.action_chunk_dim),
            nn.Linear(self.action_chunk_dim, self.embed_dim, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, self.num_behavior_tokens * self.embed_dim, bias=False),
        )
        self.a_key_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.gamma_act_v = nn.Parameter(torch.tensor(0.25))
        self.gamma_act_k = nn.Parameter(torch.tensor(0.25))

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
        for proj in (self.k_in_proj, self.b_key_proj, self.a_key_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)
        for m in self.a_mem_enc:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.tok_key_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.q_pos_emb, mean=0.0, std=0.02)

    def encode_demo(
        self,
        h_mem: torch.Tensor,
        b_mem_norm: torch.Tensor,
        a_mem_norm: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute `(k_demo, v_demo, a_mem_norm)` once per Demo."""
        B, M, K, D = b_mem_norm.shape
        x = self.k_in_proj(self.k_in_norm(h_mem.reshape(B, M, self.in_dim)))
        pe = _sinusoidal_pos_encoding(M, self.embed_dim, x.device).to(dtype=x.dtype)
        x = x + pe
        if mem_pad_mask is not None:
            mask_b = mem_pad_mask.to(device=x.device, dtype=torch.bool)
            k_vis = self.demo_context(x, src_key_padding_mask=mask_b)
        else:
            k_vis = self.demo_context(x)

        a_flat = a_mem_norm.reshape(B, M, self.action_chunk_dim).to(dtype=b_mem_norm.dtype)
        a_tok = self.a_mem_enc(a_flat).reshape(B, M, K, D)
        if mem_pad_mask is not None:
            a_tok = a_tok.masked_fill(mem_pad_mask[:, :, None, None], 0.0)

        b_key = self.b_key_proj(self.b_key_norm(b_mem_norm)) + self.gamma_act_k * self.a_key_proj(a_tok)
        k_tok = self.k_tok_norm(k_vis.unsqueeze(2) + self.tok_key_emb + b_key)
        k_demo = k_tok.reshape(B, M * K, D)
        v_demo = (b_mem_norm + self.gamma_act_v * a_tok).reshape(B, M * K, D)
        return k_demo, v_demo, a_mem_norm

    def forward(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem_norm: torch.Tensor,
        a_mem_norm: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, K, _ = b_mem_norm.shape
        if precomputed_demo is not None:
            k_demo, v_demo, a_mem_use = precomputed_demo
        else:
            k_demo, v_demo, a_mem_use = self.encode_demo(
                h_mem, b_mem_norm, a_mem_norm, mem_pad_mask=mem_pad_mask
            )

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
        q_pos = self.q_pos_emb.to(dtype=h_q.dtype)
        for layer in self.layers:
            u, last_attn = layer(u, h_q, q_pos, k_demo, v_demo, tok_pad_mask=tok_pad_mask)
        assert u is not None and last_attn is not None

        # Aggregate per-anchor weights: (B, H, Q, M*K) -> (B, M) summing to 1 over valid anchors
        w_tok = last_attn.mean(dim=(1, 2))  # (B, M*K)
        w_anchor = w_tok.reshape(B, M, K).sum(dim=-1)  # (B, M)
        if mem_pad_mask is not None:
            w_anchor = w_anchor.masked_fill(mem_pad_mask, 0.0)
        w_anchor = w_anchor / w_anchor.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        a_readout = torch.einsum("bm,bmhd->bhd", w_anchor.float(), a_mem_use.float())  # (B, 16, 10)
        return u, w_anchor, a_readout


class ReuseACLPolicy(nn.Module):
    """E42-v2 Reuse-Action-Conditioned In-Context Diffusion Policy."""

    def __init__(
        self,
        *,
        z_mean: torch.Tensor,
        latent_std_s_c: float,
        action_normalizer: ActionNormalizer,
        lambda_align: float = 0.1,
        dropout: float = 0.1,
        visual_skip_drop_prob: float = 0.25,
        demo_stride: int = 8,
    ):
        super().__init__()
        self.arch_key = "ReuseACL_X_Res_Vis"
        self.reader_type = "reuse_acl_xattn"
        self.uses_behavior_encoder = True
        self.lambda_align = float(lambda_align)
        self.use_align_loss = self.lambda_align > 0.0
        self.visual_skip_drop_prob = float(visual_skip_drop_prob)
        self.demo_stride = int(demo_stride)

        zm = z_mean.detach().float().clone()
        if zm.ndim == 2:
            zm = zm.unsqueeze(0)
        self.register_buffer("z_mean", zm)  # (1, 4, 768)
        self.register_buffer("latent_std_s_c", torch.tensor(float(latent_std_s_c), dtype=torch.float32))
        self.action_normalizer = ActionNormalizer(
            scale=action_normalizer.scale.detach().clone(),
            offset=action_normalizer.offset.detach().clone(),
        )

        self.reader = ReuseActionCrossAttnReader(
            embed_dim=EMBED_DIM,
            num_query_tokens=NUM_QUERY_TOKENS,
            num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
            num_heads=NUM_HEADS,
            demo_context_layers=2,
            cross_layers=2,
            ffn_dim=1024,
            dropout=dropout,
        )
        self.spatial_adapter = ResidualTransformer(
            embed_dim=EMBED_DIM,
            num_layers=3,
            num_heads=NUM_HEADS,
            ffn_dim=3072,
            num_query_tokens=NUM_QUERY_TOKENS,
            dropout=dropout,
        )
        self.visual_skip_cond = VisualSkipConditioner(
            embed_dim=EMBED_DIM,
            num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
            num_query_tokens=NUM_QUERY_TOKENS,
        )

        # Bias-free zero-init Action-Prior conditioner: `a_readout (B, 16, 10) -> (B, 3072)`
        act_dim_flat = ACTION_HORIZON * ACTION_DIM_10D
        self.action_prior_cond = nn.Sequential(
            _BiasFreeRMSNorm(act_dim_flat),
            nn.Linear(act_dim_flat, EMBED_DIM, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(EMBED_DIM, NUM_BEHAVIOR_TOKENS * EMBED_DIM, bias=False),
        )
        nn.init.normal_(self.action_prior_cond[1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.action_prior_cond[4].weight)

        self.action_decoder = build_action_decoder()
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
        )
        self.num_train_timesteps = 100
        self.num_inference_steps = 16
        self.input_pertub = 0.1

    def normalize_z(self, z: torch.Tensor) -> torch.Tensor:
        zm = self.z_mean.to(device=z.device, dtype=z.dtype)
        sc = self.latent_std_s_c.to(device=z.device, dtype=z.dtype)
        if z.ndim == 4:
            zm = zm.unsqueeze(1)
        return (z - zm) / sc

    def precompute_demo(
        self,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        a_mem_norm: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_mem_norm = self.normalize_z(b_mem)
        if mem_pad_mask is not None:
            b_mem_norm = b_mem_norm.masked_fill(mem_pad_mask[:, :, None, None], 0.0)
            a_mem_norm = a_mem_norm.masked_fill(mem_pad_mask[:, :, None, None], 0.0)
        return self.reader.encode_demo(h_mem, b_mem_norm, a_mem_norm, mem_pad_mask=mem_pad_mask)

    def predict_latent(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        a_mem_norm: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        no_demo: bool = False,
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        B = h_q.shape[0]
        M = h_mem.shape[1]
        if no_demo:
            z_c_norm = torch.zeros((B, NUM_BEHAVIOR_TOKENS, EMBED_DIM), device=h_q.device, dtype=h_q.dtype)
            w_anchor = torch.zeros((B, M), device=h_q.device, dtype=torch.float32)
            a_readout = torch.zeros((B, ACTION_HORIZON, ACTION_DIM_10D), device=h_q.device, dtype=torch.float32)
        else:
            b_mem_norm = self.normalize_z(b_mem)
            if mem_pad_mask is not None:
                b_mem_norm = b_mem_norm.masked_fill(mem_pad_mask[:, :, None, None], 0.0)
                a_mem_norm = a_mem_norm.masked_fill(mem_pad_mask[:, :, None, None], 0.0)
            z_c_norm, w_anchor, a_readout = self.reader(
                h_q,
                h_mem,
                b_mem_norm,
                a_mem_norm,
                mem_pad_mask=mem_pad_mask,
                precomputed_demo=precomputed_demo,
            )

        delta_norm = self.spatial_adapter(z_c_norm, h_q)
        z_hat_norm = z_c_norm + delta_norm
        return {
            "z_c_norm": z_c_norm,
            "delta_norm": delta_norm,
            "z_hat_norm": z_hat_norm,
            "weights": w_anchor,
            "a_readout": a_readout,
        }

    def _build_decoder_cond(
        self,
        z_hat_norm: torch.Tensor,
        h_q: torch.Tensor,
        a_readout: torch.Tensor,
        *,
        apply_vis_drop: bool = False,
    ) -> torch.Tensor:
        if apply_vis_drop and self.training and self.visual_skip_drop_prob > 0.0:
            drop_mask = (torch.rand((h_q.shape[0], 1, 1), device=h_q.device) < self.visual_skip_drop_prob)
            h_q_use = h_q.masked_fill(drop_mask, 0.0)
        else:
            h_q_use = h_q
        c_vis = self.visual_skip_cond(z_hat_norm, h_q_use)
        c_act = self.action_prior_cond(a_readout.reshape(a_readout.shape[0], -1).to(dtype=c_vis.dtype))
        return c_vis + c_act

    def diffusion_loss(
        self,
        z_hat_norm: torch.Tensor,
        h_q: torch.Tensor,
        a_readout: torch.Tensor,
        actions_10d: torch.Tensor,
        *,
        apply_vis_drop: bool = True,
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
            timesteps = torch.randint(0, self.num_train_timesteps, (B,), device=device, dtype=torch.long)

        noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
        global_cond = self._build_decoder_cond(
            z_hat_norm, h_q, a_readout, apply_vis_drop=apply_vis_drop
        ).to(dtype=noisy.dtype)
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    @torch.inference_mode()
    def sample_actions_from_latent(
        self,
        z_hat_norm: torch.Tensor,
        h_q: torch.Tensor,
        a_readout: torch.Tensor,
        *,
        init_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = z_hat_norm.shape[0]
        device = z_hat_norm.device
        global_cond = self._build_decoder_cond(z_hat_norm, h_q, a_readout, apply_vis_drop=False)
        x = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn((B, ACTION_HORIZON, ACTION_DIM_10D), device=device, dtype=torch.float32)
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            eps = self.action_decoder(x.to(dtype=global_cond.dtype), t, global_cond=global_cond).float()
            x = self.noise_scheduler.step(eps, t, x).prev_sample
        return self.action_normalizer.unnormalize(x)

    @torch.inference_mode()
    def predict_action(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        a_mem_norm: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        lat = self.predict_latent(
            h_q,
            h_mem,
            b_mem,
            a_mem_norm,
            mem_pad_mask=mem_pad_mask,
            no_demo=no_demo,
            precomputed_demo=precomputed_demo,
        )
        action_10d = self.sample_actions_from_latent(
            lat["z_hat_norm"], h_q, lat["a_readout"], init_noise=init_noise
        )
        return {"action_10d": action_10d, **lat}
