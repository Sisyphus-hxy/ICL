"""E20_1 BPP-Aligned 1-Shot ICL Policy over Strictly Frozen E19 G2 Behavior Encoder.

Preserves E20's core representation bottleneck (strict convex-combination readout over frozen
behavior latents `z_c = sum_i w_i * b_i` + `SpatialAdapter` + fair alignment loss `L_align`)
while aligning points 1, 2, 3 with `bpp_rgb_only_fullpass`:
  1. ActionDecoder (`ConditionalUnet1D`, 151.08M) takes `global_cond = cat([h_q, z_hat_norm])` (6144-dim).
  2. Reader uses `AttentionPoolLatent` (7.09M) + BPP pretrained 6-layer `ReferenceReader` (56.76M,
     loaded from `liberogen_goal_chain_behavior_prompting.ckpt`) to compute strictly normalized
     convex-combination weights `w_i` over frozen `{b_i}` — neither `M_d` nor `r_q` bypasses `{b_i}`.
  3. Matched trainable capacity (~246.8M) and BPP weight-decay optimization groups.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.attention_pool import AttentionPoolLatent

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components, load_bpp_pretrained_weights
from e5.diffusion import DDIMScheduler
from e5.model import ReferenceReader, ResidualTransformer
from e20.policy import compute_fair_alignment_loss

from . import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    BPP_CKPT,
    EMBED_DIM,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    NUM_QUERY_TOKENS,
)

_BPP = import_bpp_components()
ConditionalUnet1D = _BPP["ConditionalUnet1D"]


class AnchorPromptPooler(nn.Module):
    """BPP AttentionPoolLatent pooling each stride-16 Demo anchor `(4, 768)` -> `(768,)`.

    Identical module & parameter count (7,085,568) to `e5.model.RGBPromptPooler`, generalized
    to pool all 4 dual-camera tokens `[t_i-1:av, t_i-1:eh, t_i:av, t_i:eh]` per anchor.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.prompt_attention_pool = AttentionPoolLatent(
            in_features=self.embed_dim,
            num_heads=int(num_heads),
            mlp_ratio=float(mlp_ratio),
            pool_type="token",
        )

    def forward(
        self,
        h_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if h_mem.ndim != 4 or h_mem.shape[-1] != self.embed_dim:
            raise ValueError(
                f"Expected h_mem (B, M, C, {self.embed_dim}), got {tuple(h_mem.shape)}"
            )
        B, M, C, D = h_mem.shape
        pooled = self.prompt_attention_pool(h_mem.reshape(B * M, C, D)).reshape(B, M, D)
        if mem_pad_mask is not None:
            pooled = pooled.masked_fill(mem_pad_mask.unsqueeze(-1), 0.0)
        return pooled


class PretrainedBPPConvexReader(nn.Module):
    """BPP Pretrained 6-Layer ReferenceReader producing strict convex weights over `{b_i}`.

    Information-flow invariant:
      - `M_d = AnchorPromptPooler(h_mem)` -> `(B, M, 768)`
      - `r_q = ReferenceReader(M_d, h_q)` -> `(B, 4, 768)` (6-layer BPP pretrained decoder)
      - `q = Q(r_q.flatten)` `(B, 768)`, `k = K(M_d + prompt_pos_emb[:M])` `(B, M, 768)`
      - `w = softmax(q @ k^T / sqrt(d))` -> strict simplex weights over valid Demo slots
      - `z_c = sum_i w_i * b_i` -> STRICT convex combination of frozen behavior latents!
    Neither `M_d` nor `r_q` ever bypasses the frozen `{b_i}` bottleneck into Adapter or UNet.
    """

    def __init__(
        self,
        *,
        num_query_tokens: int = NUM_QUERY_TOKENS,
        embed_dim: int = EMBED_DIM,
        num_layers: int = 6,
        num_heads: int = NUM_HEADS,
        max_prompt_tokens: int = MAX_DEMO_LEN,
        dropout: float = 0.1,
        use_attention_sink: bool = True,
        num_attention_sink_tokens: int = NUM_ATTENTION_SINKS,
    ):
        super().__init__()
        self.num_query_tokens = int(num_query_tokens)
        self.embed_dim = int(embed_dim)
        self.in_dim = self.num_query_tokens * self.embed_dim  # 3072
        self.scale = 1.0 / math.sqrt(float(self.embed_dim))

        self.prompt_pooler = AnchorPromptPooler(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            mlp_ratio=4.0,
        )
        self.reference_reader = ReferenceReader(
            embed_dim=self.embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            max_prompt_tokens=max_prompt_tokens,
            num_query_tokens=self.num_query_tokens,
            dropout=dropout,
            use_attention_sink=use_attention_sink,
            num_attention_sink_tokens=num_attention_sink_tokens,
        )

        # Lightweight Q/K readout head mapping (r_q, M_d + pos) -> convex weights w_i
        self.q_norm = nn.LayerNorm(self.in_dim)
        self.q_proj = nn.Linear(self.in_dim, self.embed_dim)
        self.k_norm = nn.LayerNorm(self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self._init_head()

    def _init_head(self) -> None:
        for proj in (self.q_proj, self.k_proj):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(proj.bias)

    def load_from_bpp_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        return self.reference_reader.load_from_bpp_bundle(bundle)

    def precompute_demo(
        self,
        h_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute `(M_d, k_mem)` once per Demo for fast closed-loop inference."""
        B, M, _, _ = h_mem.shape
        M_d = self.prompt_pooler(h_mem, mem_pad_mask=mem_pad_mask)
        k_in = M_d + self.reference_reader.prompt_pos_emb[:, :M, :]
        k_mem = self.k_proj(self.k_norm(k_in))
        return M_d, k_mem

    def forward(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor] = None,
        *,
        override_weights: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, _, _ = b_mem.shape
        if override_weights is not None:
            weights = override_weights.float()
        else:
            if precomputed_demo is not None:
                M_d, k_mem = precomputed_demo
            else:
                M_d, k_mem = self.precompute_demo(h_mem, mem_pad_mask=mem_pad_mask)
            r_q, _ = self.reference_reader(
                M_d, h_q, demo_pad_mask=mem_pad_mask, need_weights=False
            )
            q = self.q_proj(self.q_norm(r_q.reshape(B, self.in_dim)))
            logits = torch.einsum("bd,bmd->bm", q.float(), k_mem.float()) * self.scale
            if mem_pad_mask is not None:
                mask_b = mem_pad_mask.to(device=logits.device, dtype=torch.bool)
                if mask_b.all(dim=-1).any():
                    raise ValueError("mem_pad_mask has an entry with zero valid Demo slots")
                logits = logits.masked_fill(mask_b, float("-inf"))
            weights = torch.softmax(logits, dim=-1)  # (B, M) float32

        z_c = torch.einsum("bm,bmkd->bkd", weights.to(dtype=b_mem.dtype), b_mem)
        return z_c, weights


def build_aligned_action_decoder() -> Any:
    """Construct exact `bpp_rgb_only_fullpass` ConditionalUnet1D (151.08M, global_cond=6144)."""
    return ConditionalUnet1D(
        input_dim=ACTION_DIM_10D,
        local_cond_dim=None,
        global_cond_dim=(NUM_QUERY_TOKENS + NUM_BEHAVIOR_TOKENS) * EMBED_DIM,  # 8 * 768 = 6144
        diffusion_step_embed_dim=128,
        down_dims=[256, 512, 1024],
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
    )


class E20_1AlignedPolicy(nn.Module):
    """E20_1 Policy aligning points 1 (direct h_q in UNet), 2 (pretrained BPP ReferenceReader),
    and 3 (matched capacity + BPP optim) on top of strictly frozen E19 G2 encoder."""

    def __init__(
        self,
        *,
        z_mean: torch.Tensor,
        latent_std_s_c: float,
        action_normalizer: ActionNormalizer,
        lambda_align: float = 0.1,
        reader_layers: int = 6,
        adapter_layers: int = 3,
        adapter_heads: int = NUM_HEADS,
        adapter_ffn_dim: int = 3072,
        dropout: float = 0.1,
        num_train_timesteps: int = 50,
        num_inference_steps: int = 16,
        input_pertub: float = 0.1,
        load_pretrained_reader: bool = True,
        pretrained_bundle: Optional[Dict[str, Any]] = None,
        ckpt_path: Path = BPP_CKPT,
    ):
        super().__init__()
        self.lambda_align = float(lambda_align)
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

        # 1. Pretrained BPP 6-Layer Convex Reader (~66.80M)
        self.reader = PretrainedBPPConvexReader(
            num_query_tokens=NUM_QUERY_TOKENS,
            embed_dim=EMBED_DIM,
            num_layers=reader_layers,
            num_heads=adapter_heads,
            max_prompt_tokens=MAX_DEMO_LEN,
            dropout=dropout,
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
        )

        # 2. Residual Spatial Adapter in centered unit-variance latent space (28.96M)
        self.spatial_adapter = ResidualTransformer(
            embed_dim=EMBED_DIM,
            num_layers=adapter_layers,
            num_heads=adapter_heads,
            ffn_dim=adapter_ffn_dim,
            num_query_tokens=NUM_QUERY_TOKENS,
            dropout=dropout,
        )

        # 3. BPP-aligned Action Decoder (151.08M, global_cond = [h_q, z_hat_norm] -> 6144)
        self.action_decoder = build_aligned_action_decoder()

        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=self.num_train_timesteps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            clip_sample_range=1.0,
            set_alpha_to_one=True,
            steps_offset=0,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )

        self.weight_compat_report: Dict[str, Any] = {
            "prompt_pooler": "retrained_from_scratch (4-token anchor pooler)",
            "spatial_adapter": "initialized_from_scratch_zero_out_proj",
            "action_decoder": "reinitialized_from_scratch (global_cond_dim=6144, direct h_q + z_hat_norm)",
            "reference_reader": {"loaded": False},
        }
        if load_pretrained_reader:
            bundle = (
                pretrained_bundle
                if pretrained_bundle is not None
                else load_bpp_pretrained_weights(ckpt_path=ckpt_path)
            )
            self.weight_compat_report["reference_reader"] = self.reader.load_from_bpp_bundle(
                bundle
            )

    def normalize_z(self, z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw.float() - self.z_mean.to(device=z_raw.device)) / self.latent_std_s_c.to(
            device=z_raw.device
        )

    def denormalize_z(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.z_mean.to(device=z_norm.device) + self.latent_std_s_c.to(
            device=z_norm.device
        ) * z_norm.float()

    def _decoder_cond(self, h_q: torch.Tensor, z_hat_norm: torch.Tensor) -> torch.Tensor:
        """Exact `bpp_rgb_only_fullpass` conditioning layout: cat([h_q, z_hat_norm], dim=1) -> (B, 6144)."""
        return torch.cat([h_q, z_hat_norm.to(dtype=h_q.dtype)], dim=1).reshape(h_q.shape[0], -1)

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
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        B = h_q.shape[0]
        if no_demo:
            z_c = (
                self.z_mean.to(device=h_q.device, dtype=h_q.dtype)
                .expand(B, -1, -1)
                .contiguous()
            )
            M = b_mem.shape[1]
            weights = torch.zeros((B, M), device=h_q.device, dtype=torch.float32)
        else:
            z_c, weights = self.reader(
                h_q,
                h_mem,
                b_mem,
                mem_pad_mask=mem_pad_mask,
                override_weights=override_weights,
                precomputed_demo=precomputed_demo,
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
        h_q: torch.Tensor,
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
            timesteps = torch.randint(
                0, self.num_train_timesteps, (B,), device=device, dtype=torch.long
            )

        noisy = self.noise_scheduler.add_noise(
            a_norm, noise + self.input_pertub * pertub, timesteps
        )
        global_cond = self._decoder_cond(h_q, z_hat_norm)
        pred = self.action_decoder(
            noisy.to(dtype=global_cond.dtype),
            timesteps,
            local_cond=None,
            global_cond=global_cond,
        )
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

        l_action = self.diffusion_loss(
            h_q, z_hat_norm, actions_10d, noise=noise, pertub=pertub, timesteps=timesteps
        ).mean()

        if self.use_align_loss:
            if z_self is None:
                raise ValueError("z_self target is required when lambda_align > 0")
            z_gt_norm = self.normalize_z(z_self.detach())
            align_dict = compute_fair_alignment_loss(z_hat_norm, z_gt_norm)
            l_align = align_dict["align_loss"]
            l_align_mse = align_dict["align_mse"]
            l_align_cos = align_dict["align_cos_sim"]
            total_loss = l_action + self.lambda_align * l_align
        else:
            l_align = torch.zeros((), device=h_q.device, dtype=torch.float32)
            l_align_mse = torch.zeros((), device=h_q.device, dtype=torch.float32)
            l_align_cos = torch.zeros((), device=h_q.device, dtype=torch.float32)
            total_loss = l_action

        return {
            "loss": total_loss,
            "action_loss": l_action,
            "align_loss": l_align,
            "align_mse": l_align_mse,
            "align_cos_sim": l_align_cos,
            "delta_rms": lat["delta_norm"].detach().float().square().mean().sqrt(),
            "weights": lat["weights"],
        }

    def forward(
        self,
        h_q: torch.Tensor,
        h_mem: torch.Tensor,
        b_mem: torch.Tensor,
        mem_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        z_self: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.compute_loss(
            h_q=h_q,
            h_mem=h_mem,
            b_mem=b_mem,
            mem_pad_mask=mem_pad_mask,
            actions_10d=actions_10d,
            z_self=z_self,
        )

    @torch.inference_mode()
    def sample_actions_from_latent(
        self,
        h_q: torch.Tensor,
        z_hat_norm: torch.Tensor,
        *,
        init_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = z_hat_norm.shape[0]
        device = z_hat_norm.device
        global_cond = self._decoder_cond(h_q, z_hat_norm)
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
                x.to(dtype=global_cond.dtype),
                t,
                local_cond=None,
                global_cond=global_cond,
            ).float()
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
        precomputed_demo: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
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
        )
        action_10d = self.sample_actions_from_latent(
            h_q, lat["z_hat_norm"], init_noise=init_noise
        )
        return {"action_10d": action_10d, **lat}

    def get_optim_groups(self, *, lr: float, weight_decay: float) -> List[Dict[str, Any]]:
        """Exact BPP-style weight decay grouping (no WD on bias, norm, or 1D/pos/sink params)."""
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
                or "sink" in name
                or "latent" in name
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

        modules = {
            "prompt_pooler": _cnt(self.reader.prompt_pooler),
            "reference_reader": _cnt(self.reader.reference_reader),
            "convex_qk_head": {
                "total": sum(
                    p.numel()
                    for m in (
                        self.reader.q_norm,
                        self.reader.q_proj,
                        self.reader.k_norm,
                        self.reader.k_proj,
                    )
                    for p in m.parameters()
                ),
                "trainable": sum(
                    p.numel()
                    for m in (
                        self.reader.q_norm,
                        self.reader.q_proj,
                        self.reader.k_norm,
                        self.reader.k_proj,
                    )
                    for p in m.parameters()
                    if p.requires_grad
                ),
            },
            "spatial_adapter": _cnt(self.spatial_adapter),
            "action_decoder": _cnt(self.action_decoder),
        }
        return {
            "modules": modules,
            "policy_total": sum(p.numel() for p in self.parameters()),
            "policy_trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }
