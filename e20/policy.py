"""E20 Unified Closed-Loop 1-Shot ICL Policy Architecture.

Components:
  1. Frozen Behavior Encoder `E` (strictly frozen; pre-encodes Demo at stride-16 into `{b_i}`).
  2. `ContextualTemporalReader`:
     - 2-layer Transformer Encoder over Demo visual anchor keys `h_mem` with sinusoidal slot PE
       (strictly Demo-internal context; zero Query future leakage).
     - Scaled dot-product Q/K attention `w_i = softmax(Q(h_q) K_ctx(h_i^D)^T / sqrt(d))`.
     - Strict convex-combination readout `z_c = sum_i w_i * b_i` (NO V proj, NO `h_ref` bypass).
     - Clean hooks for `no_demo=True` control (`z_c_norm = 0`) and `override_weights` (Oracle
       Temporal Alignment diagnostic ONLY).
  3. `SpatialAdapter`:
     - 3-layer Transformer Decoder (`d=768, 8 heads, ffn=3072`) with zero-init residual skip in
       centered unit-variance normalized latent space:
         z_c_norm = (z_c - z_mean) / s_c
         z_hat_norm = z_c_norm + G_theta(z_c_norm, h_q)
         z_hat_raw  = z_mean + s_c * z_hat_norm
  4. `ActionDecoder` (`ConditionalUnet1D`, 107.04M params, conditioned ONLY on `z_hat`):
     - Joint mode (`freeze_decoder=False`): trained jointly from scratch on `z_hat_norm`.
     - Frozen mode (`freeze_decoder=True`): frozen `dec100` evaluated on `z_hat_raw`.

Fair Scale/Dimension/Discrete-Invariant Alignment Loss:
  L_align = 0.5 * MSE(z_hat_norm, z_gt_norm) + 0.5 * mean_k(1 - cos(z_hat_norm_k, z_gt_norm_k))
where z_gt_norm = (z_self - z_mean) / s_c is centered & unit-variance normalized per encoder.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from e5.actions import ActionNormalizer
from e5.diffusion import DDIMScheduler
from e5.model import ResidualTransformer
from e7.model import compute_attention_stats

from . import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    EMBED_DIM,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    NUM_QUERY_TOKENS,
)
from .encoders import build_action_decoder


def _sinusoidal_pos_encoding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    """Standard sinusoidal positional encoding `(1, length, dim)` float32."""
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, dim, 2, device=device, dtype=torch.float32)[None, :]
    div = torch.exp(i * (-math.log(10000.0) / float(dim)))
    pe = torch.zeros((length, dim), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class ContextualTemporalReader(nn.Module):
    """Demo-contextualized Q/K Temporal Alignment Reader with strict convex-hull readout `z_c`."""

    def __init__(
        self,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        embed_dim: int = EMBED_DIM,
        attn_dim: int = EMBED_DIM,
        context_layers: int = 2,
        context_heads: int = NUM_HEADS,
        context_ffn_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_query_tokens = int(num_query_tokens)
        self.embed_dim = int(embed_dim)
        self.in_dim = self.num_query_tokens * self.embed_dim  # 3072
        self.attn_dim = int(attn_dim)
        self.scale = 1.0 / math.sqrt(float(self.attn_dim))

        self.q_norm = nn.LayerNorm(self.in_dim)
        self.q_proj = nn.Linear(self.in_dim, self.attn_dim)

        self.k_in_norm = nn.LayerNorm(self.in_dim)
        self.k_in_proj = nn.Linear(self.in_dim, self.attn_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.attn_dim,
            nhead=int(context_heads),
            dim_feedforward=int(context_ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.demo_context = nn.TransformerEncoder(enc_layer, num_layers=int(context_layers))
        self.k_out_norm = nn.LayerNorm(self.attn_dim)
        self.k_out_proj = nn.Linear(self.attn_dim, self.attn_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.q_proj, self.k_in_proj, self.k_out_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(proj.bias)

    def encode_demo_keys(
        self,
        h_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Contextualize Demo anchor visual keys `(B, M, 4, 768) -> (B, M, attn_dim)`."""
        B, M, _, _ = h_mem.shape
        x = self.k_in_proj(self.k_in_norm(h_mem.reshape(B, M, self.in_dim)))
        pe = _sinusoidal_pos_encoding(M, self.attn_dim, x.device).to(dtype=x.dtype)
        x = x + pe
        if mem_pad_mask is not None:
            mask_b = mem_pad_mask.to(device=x.device, dtype=torch.bool)
            x = self.demo_context(x, src_key_padding_mask=mask_b)
        else:
            x = self.demo_context(x)
        return self.k_out_proj(self.k_out_norm(x))

    def encode_query(self, h_q: torch.Tensor) -> torch.Tensor:
        B = h_q.shape[0]
        return self.q_proj(self.q_norm(h_q.reshape(B, self.in_dim)))

    def forward(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        override_weights: Optional[torch.Tensor] = None,
        precomputed_k: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _, _ = b_mem.shape
        if override_weights is not None:
            weights = override_weights.float()
        else:
            q = self.encode_query(h_q)  # (B, d)
            k = precomputed_k if precomputed_k is not None else self.encode_demo_keys(h_mem, mem_pad_mask)
            logits = torch.einsum("bd,bmd->bm", q.float(), k.float()) * self.scale
            if mem_pad_mask is not None:
                mask_b = mem_pad_mask.to(device=logits.device, dtype=torch.bool)
                if mask_b.all(dim=-1).any():
                    raise ValueError("mem_pad_mask has an entry with zero valid Demo slots")
                logits = logits.masked_fill(mask_b, float("-inf"))
            weights = torch.softmax(logits, dim=-1)  # (B, M) float32

        z_c = torch.einsum("bm,bmkd->bkd", weights.to(dtype=b_mem.dtype), b_mem)
        return z_c, weights


class SimpleConvexReader(nn.Module):
    """Minimal single-layer linear Q/K Attention Reader (4.73M params, 0 Transformer layers).

    Mathematically equivalent to `e7.model.SimpleBehaviorReader` with identical strict
    convex-hull readout `z_c = sum_i w_i * b_i` and compatible `encode_demo_keys` /
    `precomputed_k` / `override_weights` interface for `E20BatchedEngine`.
    """

    def __init__(
        self,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        embed_dim: int = EMBED_DIM,
        attn_dim: int = EMBED_DIM,
    ):
        super().__init__()
        self.num_query_tokens = int(num_query_tokens)
        self.embed_dim = int(embed_dim)
        self.in_dim = self.num_query_tokens * self.embed_dim  # 3072
        self.attn_dim = int(attn_dim)
        self.scale = 1.0 / math.sqrt(float(self.attn_dim))

        self.q_norm = nn.LayerNorm(self.in_dim)
        self.q_proj = nn.Linear(self.in_dim, self.attn_dim)
        self.k_norm = nn.LayerNorm(self.in_dim)
        self.k_proj = nn.Linear(self.in_dim, self.attn_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.q_proj, self.k_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(proj.bias)

    def encode_demo_keys(
        self,
        h_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, M, _, _ = h_mem.shape
        k = self.k_proj(self.k_norm(h_mem.reshape(B, M, self.in_dim)))
        if mem_pad_mask is not None:
            k = k.masked_fill(mem_pad_mask.to(device=k.device, dtype=torch.bool).unsqueeze(-1), 0.0)
        return k

    def encode_query(self, h_q: torch.Tensor) -> torch.Tensor:
        B = h_q.shape[0]
        return self.q_proj(self.q_norm(h_q.reshape(B, self.in_dim)))

    def forward(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        override_weights: Optional[torch.Tensor] = None,
        precomputed_k: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _, _ = b_mem.shape
        if override_weights is not None:
            weights = override_weights.float()
        else:
            q = self.encode_query(h_q)
            k = precomputed_k if precomputed_k is not None else self.encode_demo_keys(h_mem, mem_pad_mask)
            logits = torch.einsum("bd,bmd->bm", q.float(), k.float()) * self.scale
            if mem_pad_mask is not None:
                mask_b = mem_pad_mask.to(device=logits.device, dtype=torch.bool)
                if mask_b.all(dim=-1).any():
                    raise ValueError("mem_pad_mask has an entry with zero valid Demo slots")
                logits = logits.masked_fill(mask_b, float("-inf"))
            weights = torch.softmax(logits, dim=-1)

        z_c = torch.einsum("bm,bmkd->bkd", weights.to(dtype=b_mem.dtype), b_mem)
        return z_c, weights


class LightweightResidualAdapter(nn.Module):
    """Lightweight bottleneck Transformer Decoder adapter (e.g. 2L, d=384 -> ~5.6M params).

    Preserves exact zero-initialized RMS-scaled residual semantics of `ResidualTransformer`.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        hidden_dim: int = 384,
        num_layers: int = 2,
        num_heads: int = NUM_HEADS,
        ffn_dim: int = 1536,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_query_tokens = int(num_query_tokens)

        self.ref_in_norm = nn.LayerNorm(self.embed_dim)
        self.ref_in_proj = nn.Linear(self.embed_dim, self.hidden_dim)
        self.query_in_norm = nn.LayerNorm(self.embed_dim)
        self.query_in_proj = nn.Linear(self.embed_dim, self.hidden_dim)

        self.ref_pos_emb = nn.Parameter(torch.randn(1, self.num_query_tokens, self.hidden_dim))
        self.query_pos_emb = nn.Parameter(torch.randn(1, self.num_query_tokens, self.hidden_dim))

        layer = nn.TransformerDecoderLayer(
            d_model=self.hidden_dim,
            nhead=int(num_heads),
            dim_feedforward=int(ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer=layer, num_layers=int(num_layers))
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.ref_in_proj, self.query_in_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(proj.bias)
        nn.init.normal_(self.ref_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.query_pos_emb, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        z_ref: torch.Tensor,
        h_q: torch.Tensor,
        *,
        output_scale: Optional[float] = None,
    ) -> torch.Tensor:
        if z_ref.shape != h_q.shape:
            raise ValueError(f"z_ref {tuple(z_ref.shape)} and h_q {tuple(h_q.shape)} must match")
        tgt = self.ref_in_proj(self.ref_in_norm(z_ref)) + self.ref_pos_emb
        mem = self.query_in_proj(self.query_in_norm(h_q)) + self.query_pos_emb
        h = self.decoder(tgt=tgt, memory=mem)
        out = self.out_proj(self.out_norm(h))
        if output_scale is None:
            ref_scale = (
                z_ref.detach()
                .float()
                .square()
                .mean(dim=(-2, -1), keepdim=True)
                .clamp_min(1e-6)
                .sqrt()
            )
            return out * ref_scale.to(dtype=h.dtype)
        return out * float(output_scale)


def compute_fair_alignment_loss(
    z_hat_norm: torch.Tensor,
    z_gt_norm: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Scale-, dimension-, and discrete/continuous-fair alignment loss.

    Inputs are already centered & normalized by each encoder's training-fold `(z_mean, s_c)`:
      - `mse`: exact unit baseline (=1.0 when predicting mean) for every encoder.
      - `cos`: per-token directional distance `mean_{k=1..4}(1 - cos(z_hat_k, z_gt_k))`,
        invariant to norm, rank, and discrete quantization magnitude.
    """
    zh = z_hat_norm.float()
    zg = z_gt_norm.float()
    mse = F.mse_loss(zh, zg)
    cos_sim = F.cosine_similarity(zh, zg, dim=-1, eps=1e-6)  # (B, 4)
    cos_loss = (1.0 - cos_sim).mean()
    total = 0.5 * mse + 0.5 * cos_loss
    return {
        "align_loss": total,
        "align_mse": mse,
        "align_cos_loss": cos_loss,
        "align_cos_sim": cos_sim.mean(),
    }


class E20ICLPolicy(nn.Module):
    """Unified E20 1-Shot ICL Policy over a strictly frozen Behavior Encoder.

    Supports all 4 supervision & freezing modes:
      - `joint_action_align`  (Main Method): train Reader + SpatialAdapter + ActionDecoder
        jointly with `L_action + lambda_align * L_align`.
      - `joint_action_only`   (Ablation):    train jointly with `L_action` only.
      - `frozen_align_only`   (Ablation):    frozen `dec100`, train Reader + SpatialAdapter
        with `L_align` only.
      - `frozen_action_align` (Ablation):    frozen `dec100`, train Reader + SpatialAdapter
        with `L_action + lambda_align * L_align`.
    """

    def __init__(
        self,
        *,
        z_mean: torch.Tensor,
        latent_std_s_c: float,
        action_normalizer: ActionNormalizer,
        train_mode: str = "joint_action_align",
        lambda_align: float = 0.1,
        action_decoder: Optional[nn.Module] = None,
        reader_context_layers: int = 2,
        adapter_layers: int = 3,
        adapter_hidden_dim: int = EMBED_DIM,
        adapter_heads: int = NUM_HEADS,
        adapter_ffn_dim: Optional[int] = None,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
    ):
        super().__init__()
        if train_mode not in (
            "joint_action_align",
            "joint_action_only",
            "frozen_align_only",
            "frozen_action_align",
        ):
            raise ValueError(f"Unsupported train_mode={train_mode!r}")

        self.train_mode = str(train_mode)
        self.freeze_decoder = train_mode in ("frozen_align_only", "frozen_action_align")
        self.use_action_loss = train_mode != "frozen_align_only"
        self.use_align_loss = train_mode != "joint_action_only"
        self.lambda_align = float(lambda_align) if self.use_align_loss else 0.0
        self.num_train_timesteps = int(num_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        self.input_pertub = float(input_pertub)
        self.reader_context_layers = int(reader_context_layers)
        self.adapter_layers = int(adapter_layers)
        self.adapter_hidden_dim = int(adapter_hidden_dim)
        resolved_ffn = int(adapter_ffn_dim) if adapter_ffn_dim is not None else 4 * self.adapter_hidden_dim
        self.adapter_ffn_dim = resolved_ffn

        # Register per-encoder centering & scale statistics (non-trainable buffers)
        zm = z_mean.detach().float().reshape(1, NUM_BEHAVIOR_TOKENS, EMBED_DIM)
        self.register_buffer("z_mean", zm)
        self.register_buffer("latent_std_s_c", torch.tensor(float(latent_std_s_c), dtype=torch.float32))
        self.action_normalizer = action_normalizer

        # 1. Temporal Alignment Reader (0 layers = minimal 4.73M linear Q/K; >0 = ContextualTemporalReader)
        if self.reader_context_layers == 0:
            self.reader: nn.Module = SimpleConvexReader(
                num_query_tokens=NUM_QUERY_TOKENS,
                embed_dim=EMBED_DIM,
                attn_dim=EMBED_DIM,
            )
        else:
            self.reader = ContextualTemporalReader(
                num_query_tokens=NUM_QUERY_TOKENS,
                embed_dim=EMBED_DIM,
                attn_dim=EMBED_DIM,
                context_layers=self.reader_context_layers,
                context_heads=adapter_heads,
                context_ffn_dim=2048,
                dropout=dropout,
            )

        # 2. Residual Spatial Adapter in normalized latent space (zero-init output)
        if self.adapter_hidden_dim == EMBED_DIM:
            self.spatial_adapter: nn.Module = ResidualTransformer(
                embed_dim=EMBED_DIM,
                num_layers=self.adapter_layers,
                num_heads=adapter_heads,
                ffn_dim=resolved_ffn,
                num_query_tokens=NUM_QUERY_TOKENS,
                dropout=dropout,
            )
        else:
            self.spatial_adapter = LightweightResidualAdapter(
                embed_dim=EMBED_DIM,
                hidden_dim=self.adapter_hidden_dim,
                num_layers=self.adapter_layers,
                num_heads=adapter_heads,
                ffn_dim=resolved_ffn,
                num_query_tokens=NUM_QUERY_TOKENS,
                dropout=dropout,
            )

        # 3. Action Decoder (ConditionalUnet1D)
        self.action_decoder = action_decoder if action_decoder is not None else build_action_decoder()
        if self.freeze_decoder:
            for p in self.action_decoder.parameters():
                p.requires_grad_(False)
            self.action_decoder.eval()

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

    def train(self, mode: bool = True) -> "E20ICLPolicy":
        super().train(mode)
        if self.freeze_decoder:
            self.action_decoder.eval()
        return self

    def normalize_z(self, z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw.float() - self.z_mean.to(device=z_raw.device)) / self.latent_std_s_c.to(device=z_raw.device)

    def denormalize_z(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.z_mean.to(device=z_norm.device) + self.latent_std_s_c.to(device=z_norm.device) * z_norm.float()

    def _decoder_cond(self, z_hat_norm: torch.Tensor) -> torch.Tensor:
        """Conditioning vector `(B, 3072)` passed to `ConditionalUnet1D`:
          - Frozen `dec100`: expects raw encoder scale `z_hat_raw`.
          - Jointly trained decoder: uses unit-variance normalized `z_hat_norm` (uniform across encoders!).
        """
        if self.freeze_decoder:
            z_cond = self.denormalize_z(z_hat_norm)
        else:
            z_cond = z_hat_norm
        return z_cond.reshape(z_cond.shape[0], -1)

    def predict_latent(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        no_demo: bool = False,
        apply_adapter: bool = True,
        override_weights: Optional[torch.Tensor] = None,
        precomputed_k: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = h_q.shape[0]
        if no_demo:
            z_c = self.z_mean.to(device=h_q.device, dtype=h_q.dtype).expand(B, -1, -1).contiguous()
            M = b_mem.shape[1]
            weights = torch.zeros((B, M), device=h_q.device, dtype=torch.float32)
        else:
            z_c, weights = self.reader(
                h_q,
                h_mem,
                b_mem,
                mem_pad_mask=mem_pad_mask,
                override_weights=override_weights,
                precomputed_k=precomputed_k,
            )

        z_c_norm = self.normalize_z(z_c).to(dtype=h_q.dtype)
        if apply_adapter:
            delta_norm = self.spatial_adapter(z_c_norm, h_q)
            z_hat_norm = z_c_norm + delta_norm
        else:
            delta_norm = torch.zeros_like(z_c_norm)
            z_hat_norm = z_c_norm

        return {
            "z_c": z_c,
            "z_c_norm": z_c_norm,
            "delta_norm": delta_norm,
            "z_hat_norm": z_hat_norm,
            "z_hat_raw": self.denormalize_z(z_hat_norm),
            "weights": weights,
        }

    def diffusion_loss(
        self,
        z_hat_norm: torch.Tensor,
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
            timesteps = torch.randint(0, self.num_train_timesteps, (B,), device=device, dtype=torch.long)

        noisy = self.noise_scheduler.add_noise(a_norm, noise + self.input_pertub * pertub, timesteps)
        global_cond = self._decoder_cond(z_hat_norm).to(dtype=noisy.dtype)
        pred = self.action_decoder(noisy, timesteps, global_cond=global_cond)
        return F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2))

    def compute_loss(
        self,
        *,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        z_self: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        lat = self.predict_latent(h_q, h_mem, b_mem, mem_pad_mask)
        z_hat_norm = lat["z_hat_norm"]

        if self.use_action_loss:
            l_action = self.diffusion_loss(
                z_hat_norm, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
            ).mean()
        else:
            l_action = torch.zeros((), device=h_q.device, dtype=torch.float32)

        if self.use_align_loss:
            if z_self is None:
                raise ValueError(f"z_self target is required for train_mode={self.train_mode!r}")
            z_gt_norm = self.normalize_z(z_self.detach())
            align_dict = compute_fair_alignment_loss(z_hat_norm, z_gt_norm)
            l_align = align_dict["align_loss"]
            l_align_mse = align_dict["align_mse"]
            l_align_cos = align_dict["align_cos_sim"]
        else:
            l_align = torch.zeros((), device=h_q.device, dtype=torch.float32)
            l_align_mse = torch.zeros((), device=h_q.device, dtype=torch.float32)
            l_align_cos = torch.zeros((), device=h_q.device, dtype=torch.float32)

        if self.train_mode == "frozen_align_only":
            total_loss = l_align
        elif self.train_mode == "joint_action_only":
            total_loss = l_action
        else:
            total_loss = l_action + self.lambda_align * l_align

        return {
            "loss": total_loss,
            "action_loss": l_action,
            "align_loss": l_align,
            "align_mse": l_align_mse,
            "align_cos_sim": l_align_cos,
            "delta_rms": lat["delta_norm"].detach().float().square().mean().sqrt(),
            "weights": lat["weights"],
        }

    @torch.inference_mode()
    def sample_actions_from_latent(
        self,
        z_hat_norm: torch.Tensor,
        *,
        init_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run 16-step DDIM sampling strictly conditioned on `z_hat_norm`."""
        B = z_hat_norm.shape[0]
        device = z_hat_norm.device
        global_cond = self._decoder_cond(z_hat_norm)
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
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        init_noise: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        apply_adapter: bool = True,
        override_weights: Optional[torch.Tensor] = None,
        precomputed_k: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        lat = self.predict_latent(
            h_q,
            h_mem,
            b_mem,
            mem_pad_mask=mem_pad_mask,
            no_demo=no_demo,
            apply_adapter=apply_adapter,
            override_weights=override_weights,
            precomputed_k=precomputed_k,
        )
        action_10d = self.sample_actions_from_latent(lat["z_hat_norm"], init_noise=init_noise)
        return {"action_10d": action_10d, **lat}

    def get_optim_groups(self, *, lr: float, weight_decay: float) -> List[Dict[str, Any]]:
        """BPP-style weight decay grouping (no WD on 1D params, bias, norm, or pos_emb)."""
        decay: List[nn.Parameter] = []
        no_decay: List[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if (
                param.ndim < 2
                or name.endswith(".bias")
                or "norm" in name.lower()
                or "pos_emb" in name
            ):
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "lr": lr, "weight_decay": weight_decay},
            {"params": no_decay, "lr": lr, "weight_decay": 0.0},
        ]

    def parameter_summary(self) -> Dict[str, Any]:
        def _cnt(mod: nn.Module) -> Dict[str, int]:
            return {
                "total": sum(p.numel() for p in mod.parameters()),
                "trainable": sum(p.numel() for p in mod.parameters() if p.requires_grad),
            }

        reader_cnt = _cnt(self.reader)
        adapter_cnt = _cnt(self.spatial_adapter)
        decoder_cnt = _cnt(self.action_decoder)
        return {
            "modules": {
                "reader": reader_cnt,
                "spatial_adapter": adapter_cnt,
                "action_decoder": decoder_cnt,
            },
            "icl_head_trainable": reader_cnt["trainable"] + adapter_cnt["trainable"],
            "policy_total": sum(p.numel() for p in self.parameters()),
            "policy_trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
