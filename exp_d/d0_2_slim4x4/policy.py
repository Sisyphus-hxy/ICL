#!/usr/bin/env python3
"""Slim 4x4 Spatial-Grid DINOv2 (Stride-4) BPP_Scratch Policy (`D0_2_slim4x4`, ~44.67M).

Preserves `D0_1`'s position-preserving 4x4 spatial conditioning mechanism (without reverting to
`D0`'s `CurObsEncoder` Perceiver) while slimming `ReferenceReader` and `ConditionalUnet1D`:
  1. Preserved Frontend:
       - Factorized learnable `(frame, camera, 4x4 spatial)` positional embeddings (768-d, 21.5K).
       - `AnchorPromptPooler4x4(embed_dim=768, num_heads=8, mlp_ratio=4.0, latent_len=4)` (7.09M),
         pooling each independent 16-frame (`W=0`) demo chunk (`4` s4 frames x `2` cams x `16` patches
         = `128` tokens) -> `(4, 768)`.
  2. Slimmed `ReferenceReader` (9.57M):
       - LayerNorm + orthogonal linear alignment (`768 -> 384`) for query & pooled demo tokens (0.59M).
       - 4-layer `ReferenceReader` (`d_model=384, nhead=8, dim_feedforward=1536`, 4 attention sinks,
         `max_prompt_tokens=200`, `num_query_tokens=64`).
  3. Slimmed `ConditionalUnet1D` (27.34M):
       - `SlimSpatialVisualSkipConditioner` (0.06M): preserves EVERY `(frame, cam, 4x4 patch)` slot:
         * `z_ref (B, 4, 16, 384)` -> per-`(frame, cam)` orthonormal `Linear(384, 12)` -> `(B, 768)`
         * `LN(h_q_raw) (B, 4, 16, 768)` -> per-`(frame, cam)` orthonormal `Linear(768, 12)` -> `(B, 768)`
         * Concat -> `global_cond (B, 1536)` (zero FiLM bloat).
       - `ConditionalUnet1D(input_dim=10, global_cond_dim=1536, diffusion_step_embed_dim=128,
         down_dims=[128, 256, 512], kernel_size=5, n_groups=8, cond_predict_scale=True)` + DDIM-16.
  4. Total trainable parameters: 44,665,706 (44.67M; strictly asserted <= 50M).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.attention_pool import AttentionPoolLatent

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components
from e5.diffusion import DDIMScheduler
from e5.model import ReferenceReader

from exp_d.d0_1.p4x4_policy import OnlineDINOv2P4x4Encoder, verify_p4x4_parity
from exp_d.d0_2_slim4x4 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COND_PROJ_DIM,
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    GLOBAL_COND_DIM,
    MAX_PARAMS_LIMIT,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_QUERY_TOKENS_4X4,
    POOLER_DIM,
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

ConditionalUnet1D = import_bpp_components()["ConditionalUnet1D"]


class AnchorPromptPooler4x4(nn.Module):
    """Pools each independent 16-frame demo chunk `(4 frames x 2 cams x 16 patches, D)` -> `(K_slot, D)`.

    Skips fully padded demo chunks (`chunk_pad_mask == True`) to save compute/VRAM while remaining
    mathematically identical to running all `(B*M)` chunks and zero-masking padded outputs.
    """

    def __init__(
        self,
        embed_dim: int = POOLER_DIM,
        num_heads: int = POOLER_HEADS,
        mlp_ratio: float = 4.0,
        latent_len: int = DEMO_LATENT_SLOTS,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.latent_len = int(latent_len)
        self.prompt_attention_pool = AttentionPoolLatent(
            in_features=self.embed_dim,
            num_heads=int(num_heads),
            mlp_ratio=float(mlp_ratio),
            latent_len=self.latent_len,
            pool_type="",
        )

    def forward(
        self,
        chunk_tokens: torch.Tensor,
        token_pad_mask: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            chunk_tokens: `(B, M, L_tok, D)` where `L_tok = 4 * 2 * 16 = 128`.
            token_pad_mask: optional `(B, M, L_tok)` bool, True = padded frame token.
            chunk_pad_mask: optional `(B, M)` bool, True = padded demo chunk.
        Returns:
            M_d: `(B, M, K_slot, D)`.
        """
        B, M, L_tok, D = chunk_tokens.shape
        x_flat = chunk_tokens.reshape(B * M, L_tok, D)
        tp_flat = token_pad_mask.reshape(B * M, L_tok) if token_pad_mask is not None else None

        if chunk_pad_mask is not None:
            valid_chunks = ~chunk_pad_mask.reshape(B * M)
            if bool(valid_chunks.all()):
                valid_idx = None
            else:
                valid_idx = torch.nonzero(valid_chunks, as_tuple=True)[0]
        else:
            valid_idx = None

        if valid_idx is not None:
            x_run = x_flat.index_select(0, valid_idx)
            tp_run = tp_flat.index_select(0, valid_idx) if tp_flat is not None else None
        else:
            x_run = x_flat
            tp_run = tp_flat

        attn_mask: Optional[torch.Tensor] = None
        if tp_run is not None:
            # PyTorch SDPA boolean mask: True = attend, False = mask out
            valid_tok = ~tp_run
            all_pad = ~valid_tok.any(dim=-1)
            if all_pad.any():
                valid_tok = valid_tok.clone()
                valid_tok[all_pad, 0] = True
            attn_mask = valid_tok[:, None, None, :]

        pooled_run = self.prompt_attention_pool(x_run, attn_mask=attn_mask)  # (N_run, K_slot, D)

        if valid_idx is not None:
            out_flat = torch.zeros(
                (B * M, self.latent_len, D),
                device=pooled_run.device,
                dtype=pooled_run.dtype,
            )
            out_flat.index_copy_(0, valid_idx, pooled_run)
            pooled = out_flat.reshape(B, M, self.latent_len, D)
        else:
            pooled = pooled_run.reshape(B, M, self.latent_len, D)
            if chunk_pad_mask is not None:
                pooled = pooled.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)
        return pooled


class SlimSpatialVisualSkipConditioner(nn.Module):
    """Position-preserving dual-stream conditioner mapping `(z_ref, h_q_raw) -> global_cond (B, 1536)`.

    Preserves EVERY `(frame, camera, 4x4 patch)` spatial coordinate explicitly without FiLM bloat:
      - `z_ref (B, 4, 16, z_dim)` -> per-`(frame, cam)` orthonormal `Linear(z_dim, proj_dim)` -> `(B, 768)`
      - `LN(h_q_raw) (B, 4, 16, h_dim)` -> per-`(frame, cam)` orthonormal `Linear(h_dim, proj_dim)` -> `(B, 768)`
      - Concat -> `(B, 1536)` matching `ConditionalUnet1D(global_cond_dim=1536)`.
    """

    def __init__(
        self,
        num_views: int = QUERY_VIEWS,
        num_patches: int = NUM_PATCHES_4X4,
        z_dim: int = READER_DIM,
        h_dim: int = DINO_DIM,
        proj_dim: int = COND_PROJ_DIM,
    ):
        super().__init__()
        self.num_views = int(num_views)
        self.num_patches = int(num_patches)
        self.z_dim = int(z_dim)
        self.h_dim = int(h_dim)
        self.proj_dim = int(proj_dim)
        self.out_dim = 2 * self.num_views * self.num_patches * self.proj_dim

        self.z_projs = nn.ModuleList(
            [nn.Linear(self.z_dim, self.proj_dim) for _ in range(self.num_views)]
        )
        self.h_norm = nn.LayerNorm(self.h_dim)
        self.h_projs = nn.ModuleList(
            [nn.Linear(self.h_dim, self.proj_dim) for _ in range(self.num_views)]
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (*self.z_projs, *self.h_projs):
            nn.init.orthogonal_(mod.weight)
            nn.init.zeros_(mod.bias)

    def forward(self, z_ref: torch.Tensor, h_q_raw: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_ref  : `(B, 64, z_dim)`
            h_q_raw: `(B, 64, h_dim)`
        Returns:
            global_cond: `(B, 1536)`
        """
        B = z_ref.shape[0]
        z_v = z_ref.view(B, self.num_views, self.num_patches, self.z_dim)
        h_v = self.h_norm(h_q_raw).view(B, self.num_views, self.num_patches, self.h_dim)
        z_parts = [proj(z_v[:, k]).reshape(B, -1) for k, proj in enumerate(self.z_projs)]
        h_parts = [proj(h_v[:, k]).reshape(B, -1) for k, proj in enumerate(self.h_projs)]
        return torch.cat([*z_parts, *h_parts], dim=-1)


class SlimSpatialBPPPolicy(nn.Module):
    """Slim 4x4 DINOv2 (stride-4) `BPP_Scratch` policy (~44.67M params, <= 50M)."""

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
        use_in_norm: bool = True,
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
        self.use_in_norm = bool(use_in_norm)

        # 1. Preserved factorized (frame, cam, 4x4 spatial) positional embeddings at 768-d
        self.spatial_pos_emb = nn.Parameter(torch.empty(1, 1, 1, NUM_PATCHES_4X4, DINO_DIM))
        self.cam_pos_emb = nn.Parameter(torch.empty(1, 1, NUM_CAMERAS, 1, DINO_DIM))
        self.demo_frame_pos_emb = nn.Parameter(torch.empty(1, 1, CHUNK_FRAMES_S4, 1, 1, DINO_DIM))
        self.query_frame_pos_emb = nn.Parameter(torch.empty(1, QUERY_FRAMES, 1, 1, DINO_DIM))
        self.slot_pos_emb = nn.Parameter(torch.empty(1, 1, self.latent_slots, DINO_DIM))
        for p in (
            self.spatial_pos_emb,
            self.cam_pos_emb,
            self.demo_frame_pos_emb,
            self.query_frame_pos_emb,
            self.slot_pos_emb,
        ):
            nn.init.normal_(p, mean=0.0, std=0.02)

        # 2. Preserved AnchorPromptPooler4x4(embed_dim=768, latent_len=4)
        self.prompt_pooler = AnchorPromptPooler4x4(
            embed_dim=DINO_DIM,
            num_heads=POOLER_HEADS,
            mlp_ratio=4.0,
            latent_len=self.latent_slots,
        )

        # 3. Alignment projections (768 -> reader_dim) for query & demo tokens
        self.query_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_in_norm else nn.Identity()
        self.demo_in_norm: nn.Module = nn.LayerNorm(DINO_DIM) if self.use_in_norm else nn.Identity()
        if (not self.use_in_norm) and (self.reader_dim == DINO_DIM):
            self.query_in_proj: nn.Module = nn.Identity()
            self.demo_in_proj: nn.Module = nn.Identity()
        else:
            self.query_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
            self.demo_in_proj = nn.Linear(DINO_DIM, self.reader_dim)
            for lin in (self.query_in_proj, self.demo_in_proj):
                nn.init.orthogonal_(lin.weight)
                nn.init.zeros_(lin.bias)

        # 4. Slimmed 4-layer ReferenceReader (d_model=384, nhead=8, ffn=1536, 4 sinks)
        self.reference_reader = ReferenceReader(
            embed_dim=self.reader_dim,
            num_layers=self.reader_layers,
            num_heads=self.reader_heads,
            max_prompt_tokens=MAX_DEMO_LEN * self.latent_slots,
            num_query_tokens=NUM_QUERY_TOKENS_4X4,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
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
            assert self.global_cond_dim == GLOBAL_COND_DIM, (
                f"Expected global_cond_dim={GLOBAL_COND_DIM}, got {self.global_cond_dim}"
            )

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
        pos_n = sum(
            p.numel()
            for p in (
                self.spatial_pos_emb,
                self.cam_pos_emb,
                self.demo_frame_pos_emb,
                self.query_frame_pos_emb,
                self.slot_pos_emb,
            )
        )
        pool_n = sum(p.numel() for p in self.prompt_pooler.parameters())
        proj_n = sum(
            p.numel()
            for m in (
                self.query_in_norm,
                self.query_in_proj,
                self.demo_in_norm,
                self.demo_in_proj,
            )
            for p in m.parameters()
        )
        read_n = sum(p.numel() for p in self.reference_reader.parameters())
        cond_n = sum(p.numel() for p in self.visual_skip_cond.parameters())
        unet_n = sum(p.numel() for p in self.action_decoder.parameters())
        tot = pos_n + pool_n + proj_n + read_n + cond_n + unet_n
        actual_tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert tot == actual_tot, f"Param accounting mismatch: {tot} != {actual_tot}"
        return {
            "pos_embeddings": pos_n,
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
        rows = [
            ("pos_embeddings (factorized frame/cam/4x4/slot)", ps["pos_embeddings"]),
            ("prompt_pooler (AnchorPromptPooler4x4, 768d, K=4)", ps["prompt_pooler"]),
            (f"reader_in_proj (LN+Linear 768->{self.reader_dim} x2)", ps["reader_in_proj"]),
            (
                f"reference_reader ({self.reader_layers}L, d={self.reader_dim}, h={self.reader_heads}, ffn={4*self.reader_dim})",
                ps["reference_reader"],
            ),
            (
                f"visual_skip_cond (pos-preserving -> {self.global_cond_dim})",
                ps["visual_skip_cond"],
            ),
            (
                f"action_decoder (ConditionalUnet1D {list(self.unet_down_dims)}, cond={self.global_cond_dim})",
                ps["action_decoder"],
            ),
        ]
        lines = ["[D0_2 SlimSpatialBPPPolicy Parameter Breakdown]"]
        for label, n in rows:
            lines.append(f"  - {label:58s}: {n:11,d} ({n/1e6:6.3f}M, {100.0*n/tot:5.1f}%)")
        lines.append(f"  => {'TOTAL TRAINABLE':57s}: {tot:11,d} ({tot/1e6:6.3f}M)")
        return "\n".join(lines)

    def encode_query(self, obs_4x4: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `obs_4x4 (B, 2, 2, 16, 768)` -> `(h_q_raw (B, 64, 768), h_q_reader (B, 64, reader_dim))`."""
        B = obs_4x4.shape[0]
        h_q_raw = (
            obs_4x4
            + self.query_frame_pos_emb
            + self.cam_pos_emb
            + self.spatial_pos_emb
        ).reshape(B, NUM_QUERY_TOKENS_4X4, DINO_DIM)
        h_q_reader = self.query_in_proj(self.query_in_norm(h_q_raw))
        return h_q_raw, h_q_reader

    def encode_demo(
        self,
        demo_chunks: torch.Tensor,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `demo_chunks (B, M, 4, 2, 16, 768)` -> `M_d (B, M, K_slot, reader_dim)`."""
        B, M, Tf, C, P, D = demo_chunks.shape
        x = (
            demo_chunks
            + self.demo_frame_pos_emb[:, :, :Tf]
            + self.cam_pos_emb.unsqueeze(2)
            + self.spatial_pos_emb.unsqueeze(2)
        ).reshape(B, M, Tf * C * P, D)
        tok_pad: Optional[torch.Tensor] = None
        if demo_frame_pad is not None:
            tok_pad = (
                demo_frame_pad[:, :, :, None, None]
                .expand(B, M, Tf, C, P)
                .reshape(B, M, Tf * C * P)
            )
        m_d_768 = self.prompt_pooler(x, token_pad_mask=tok_pad, chunk_pad_mask=chunk_pad_mask)
        m_d_768 = m_d_768 + self.slot_pos_emb
        m_d = self.demo_in_proj(self.demo_in_norm(m_d_768))
        if chunk_pad_mask is not None:
            m_d = m_d.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)
        return m_d

    def read_demo(
        self,
        h_q_reader: torch.Tensor,
        *,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
        precomputed_demo: Optional[torch.Tensor] = None,
        no_demo: bool = False,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = h_q_reader.shape[0]
        if no_demo:
            M = chunk_pad_mask.shape[1] if chunk_pad_mask is not None else 1
            z_ref = torch.zeros_like(h_q_reader)
            weights = torch.zeros((B, M), device=h_q_reader.device, dtype=torch.float32)
            sink_mass = torch.zeros((B,), device=h_q_reader.device, dtype=torch.float32)
            return z_ref, weights, sink_mass

        if precomputed_demo is not None:
            m_d = precomputed_demo  # (B, M, K_slot, reader_dim)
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

        z_ref, attn = self.reference_reader(
            m_flat,
            h_q_reader,
            demo_pad_mask=pad_flat,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        if attn is not None:
            raw_slot = attn[-1].float().mean(dim=1)  # (B, M*K)
            demo_mass = raw_slot.sum(dim=-1)  # (B,)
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
        demo_chunks: torch.Tensor,
        demo_frame_pad: Optional[torch.Tensor],
        chunk_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        pertub: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        return self.compute_loss(
            obs_4x4=obs_4x4,
            demo_chunks=demo_chunks,
            demo_frame_pad=demo_frame_pad,
            chunk_pad_mask=chunk_pad_mask,
            actions_10d=actions_10d,
            noise=noise,
            pertub=pertub,
            timesteps=timesteps,
            need_weights=need_weights,
        )

    def compute_loss(
        self,
        *,
        obs_4x4: torch.Tensor,
        demo_chunks: torch.Tensor,
        demo_frame_pad: Optional[torch.Tensor],
        chunk_pad_mask: Optional[torch.Tensor],
        actions_10d: torch.Tensor,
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

    @torch.inference_mode()
    def predict_action(
        self,
        obs_4x4: torch.Tensor,
        *,
        demo_chunks: Optional[torch.Tensor] = None,
        demo_frame_pad: Optional[torch.Tensor] = None,
        chunk_pad_mask: Optional[torch.Tensor] = None,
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
    "OnlineDINOv2P4x4Encoder",
    "SlimSpatialBPPPolicy",
    "SlimSpatialVisualSkipConditioner",
    "verify_p4x4_parity",
]
