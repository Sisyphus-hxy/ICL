#!/usr/bin/env python3
"""D5.2 Policy Definitions & Unified Checkpoint Loader.

Adds `Q4RawS4Policy` — the exact same-architecture Q4x4 Base baseline (no Behavior Encoder):
  - Query side: 100% identical to `D2CompactPolicy` (`Q4x4`, 64 query tokens = 2 frames x 2 cams x 4x4,
    `SlimSpatialVisualSkipConditioner`, `ConditionalUnet1D([128, 256, 512])`, pure L_diff).
  - Demo side: raw frozen 4x4 DINO stride-4 frames `(B, L_s4, 32, 768)` projected via the exact same
    `slot_pos_emb (1, 1, 32, 768)`, `demo_in_norm`, `demo_in_proj (768->384)`, and `alpha_m (init=0.1)`.
  - ReferenceReader: 4-layer Pre-LN QK-RMSNorm `FactorizedQKNormReferenceReaderRawS4` with factorized
    temporal pos emb `chunk_pos_emb[t // 4] + subframe_pos_emb[t % 4]` (`+1,536` params -> `37,540,587`
    total trainable params vs `37,539,051` for `D2CompactPolicy`, +0.004%).
  - Uses `FastQKNormTransformerDecoderLayer` (cuDNN SDPA) for fast training on `L_s4 * 32` demo tokens.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5 import MAX_DEMO_LEN, NUM_ATTENTION_SINKS
from e5.actions import ActionNormalizer

from exp_d.d0_2_fix.policy import FixedSlimSpatialBPPPolicy
from exp_d.d2.policy import D2CompactPolicy, load_d2_policy_from_ckpt
from exp_d.d5.policy import FastQKNormTransformerDecoderLayer
from exp_d.d5_1.policy import D51DualScalePolicy, load_d51_policy_from_ckpt

from . import (
    CHUNK_FRAMES_S4,
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    MAX_PARAMS_LIMIT,
    MODEL_SPECS,
    NUM_QUERY_TOKENS_4X4,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DIFFUSION_STEP_DIM,
    UNET_DOWN_DIMS,
    UNET_KERNEL_SIZE,
    UNET_N_GROUPS,
)


class FactorizedQKNormReferenceReaderRawS4(nn.Module):
    """4-layer Pre-LN QK-RMSNorm ReferenceReader for Q4x4 Query + raw stride-4 4x4 DINO Demo frames."""

    def __init__(
        self,
        embed_dim: int = READER_DIM,
        num_layers: int = READER_LAYERS,
        num_heads: int = READER_HEADS,
        max_chunks: int = MAX_DEMO_LEN,
        tokens_per_step: int = NUM_SPATIAL_TOKENS,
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
        self.max_chunks = int(max_chunks)
        self.tokens_per_step = int(tokens_per_step)
        self.max_demo_steps = self.max_chunks * CHUNK_FRAMES_S4  # 200 s4 frames (= 800 @ 20Hz)
        self.num_query_tokens = int(num_query_tokens)
        self.use_attention_sink = bool(use_attention_sink)
        self.num_attention_sink_tokens = int(num_attention_sink_tokens) if self.use_attention_sink else 0
        self.use_qk_rmsnorm = bool(use_qk_rmsnorm)

        self.layers = nn.ModuleList(
            [
                FastQKNormTransformerDecoderLayer(
                    d_model=self.embed_dim,
                    nhead=self.num_heads,
                    dim_feedforward=4 * self.embed_dim,
                    dropout=float(dropout),
                    use_qk_rmsnorm=self.use_qk_rmsnorm,
                )
                for _ in range(self.num_layers)
            ]
        )
        # Factorized temporal pos emb: t = 4*m + f
        self.chunk_pos_emb = nn.Parameter(torch.empty(1, self.max_chunks, 1, self.embed_dim))
        self.subframe_pos_emb = nn.Parameter(torch.empty(1, CHUNK_FRAMES_S4, 1, self.embed_dim))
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
        nn.init.normal_(self.chunk_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.subframe_pos_emb, mean=0.0, std=0.02)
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
        K = self.tokens_per_step
        assert P % K == 0, f"Memory len {P} not divisible by tokens_per_step={K}"
        L = P // K
        if L > self.max_demo_steps:
            raise ValueError(f"Demo steps {L} exceeds max_demo_steps {self.max_demo_steps}")
        if h_q.shape != (B, self.num_query_tokens, D):
            raise ValueError(f"Expected h_q ({B}, {self.num_query_tokens}, {D}), got {tuple(h_q.shape)}")

        t_idx = torch.arange(L, device=M_d.device, dtype=torch.long)
        c_pos = (
            self.chunk_pos_emb[:, t_idx // CHUNK_FRAMES_S4, :, :]
            + self.subframe_pos_emb[:, t_idx % CHUNK_FRAMES_S4, :, :]
        )
        c_pos = c_pos.expand(1, L, K, D).reshape(1, P, D)
        memory = M_d + c_pos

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


class Q4RawS4Policy(FixedSlimSpatialBPPPolicy):
    """Fair same-architecture Q4x4 Base Policy (NO Behavior Encoder; raw 4x4 DINO stride-4 demo frames).

    Matches `D2CompactPolicy` in every query/skip/UNet component (`64` Q4x4 query tokens,
    `SlimSpatialVisualSkipConditioner`, `ConditionalUnet1D([128,256,512])`, `slot_pos_emb (1,1,32,768)`,
    `demo_in_norm`, `demo_in_proj`, `alpha_m=0.1`, 4-layer QK-RMSNorm ReferenceReader).
    Total trainable parameters: `37,540,587` (`+1,536` vs `D2CompactPolicy` `37,539,051`).
    """

    def __init__(
        self,
        *,
        action_normalizer: ActionNormalizer,
        latent_slots: int = NUM_SPATIAL_TOKENS,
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
        max_params_limit: Optional[int] = MAX_PARAMS_LIMIT,
    ):
        super().__init__(
            action_normalizer=action_normalizer,
            latent_slots=int(latent_slots),
            reader_dim=int(reader_dim),
            reader_heads=int(reader_heads),
            reader_layers=int(reader_layers),
            cond_proj_dim=int(cond_proj_dim),
            unet_down_dims=unet_down_dims,
            diffusion_step_embed_dim=int(diffusion_step_embed_dim),
            kernel_size=int(kernel_size),
            n_groups=int(n_groups),
            dropout=float(dropout),
            num_train_timesteps=int(num_train_timesteps),
            num_inference_steps=int(num_inference_steps),
            input_pertub=float(input_pertub),
            use_query_in_norm=bool(use_query_in_norm),
            use_demo_in_norm=bool(use_demo_in_norm),
            demo_alpha_init=demo_alpha_init,
            use_qk_rmsnorm=bool(use_qk_rmsnorm),
            frozen_demo_encoder=True,
            max_params_limit=None,
        )
        self.demo_mode = "raw_s4"
        self.reference_reader = FactorizedQKNormReferenceReaderRawS4(
            embed_dim=self.reader_dim,
            num_layers=self.reader_layers,
            num_heads=self.reader_heads,
            max_chunks=MAX_DEMO_LEN,
            tokens_per_step=self.latent_slots,
            num_query_tokens=NUM_QUERY_TOKENS_4X4,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
            use_qk_rmsnorm=self.use_qk_rmsnorm,
        )
        if max_params_limit is not None:
            tot = self.parameter_summary()["total_trainable"]
            assert tot <= int(max_params_limit), (
                f"Q4RawS4Policy trainable params {tot:,} exceeds limit {int(max_params_limit):,}!"
            )


def load_q4_raw_s4_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[Q4RawS4Policy, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    an = pl["action_normalizer"]
    normalizer = ActionNormalizer(
        scale=torch.as_tensor(an["scale"], dtype=torch.float32),
        offset=torch.as_tensor(an["offset"], dtype=torch.float32),
    )
    policy = Q4RawS4Policy(
        action_normalizer=normalizer,
        latent_slots=int(cfg.get("latent_slots", NUM_SPATIAL_TOKENS)),
        reader_dim=int(cfg.get("reader_dim", READER_DIM)),
        reader_heads=int(cfg.get("reader_heads", READER_HEADS)),
        reader_layers=int(cfg.get("reader_layers", READER_LAYERS)),
        cond_proj_dim=int(cfg.get("cond_proj_dim", COND_PROJ_DIM)),
        unet_down_dims=tuple(cfg.get("unet_down_dims", UNET_DOWN_DIMS)),
        dropout=float(cfg.get("dropout", 0.1)),
        use_query_in_norm=bool(cfg.get("use_query_in_norm", True)),
        use_demo_in_norm=bool(cfg.get("use_demo_in_norm", True)),
        demo_alpha_init=cfg.get("demo_alpha_init", DEFAULT_ALPHA_M_INIT),
        use_qk_rmsnorm=bool(cfg.get("use_qk_rmsnorm", True)),
    )
    sd = pl.get("policy_state_dict") or pl.get("ema_model_state_dict") or pl["model_state_dict"]
    policy.load_state_dict(sd, strict=True)
    policy.to(device).eval()
    return policy, pl


def load_d52_policy_from_ckpt(
    model_key: str,
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Unified loader for all 7 D5.2 models (`base_q4`, `lam_base`, `d2_e38b`, `d3_cell_reuse`, `d43_unified`, `d44_arm_a`, `d51_c`)."""
    kind = MODEL_SPECS[model_key]["policy_kind"]
    if kind == "q4_raw_s4":
        return load_q4_raw_s4_policy_from_ckpt(ckpt_path, device=device)
    if kind == "d2_q4":
        return load_d2_policy_from_ckpt(ckpt_path, device=device)
    if kind == "d51_arm_c":
        return load_d51_policy_from_ckpt(ckpt_path, device=device)
    raise ValueError(f"Unsupported policy_kind={kind!r} for model_key={model_key!r}")
