#!/usr/bin/env python3
"""D2 Fixed ~40M Compact Downstream Policy adapted for 32-Token-Per-Chunk Memory Sequence.

Preserves 100% of D1's fixed downstream interface (`exp_d/d0_2_fix/policy.py`, ~37.54M trainable):
  1. `demo_in_norm` (`LayerNorm(768)`) + learnable scalar `alpha_m` (init `0.1`).
  2. Per-head `QK-RMSNorm` (`head_dim = 48`) in all 4 `ReferenceReader` cross-attention layers.
  3. Unbound query-side `(frame, cam, 4x4)` positional embeddings (100% trainable).
  4. Identical `SlimSpatialVisualSkipConditioner` (`global_cond_dim = 1536`) and
     `ConditionalUnet1D([128, 256, 512])` action decoder, trained with pure diffusion loss `L_diff`.
  5. ONLY adaptation for longer 32-token memory sequences (`M * 32` tokens vs `M * 4`):
     - `slot_pos_emb` of shape `(1, 1, 32, 768)` encoding spatial cell identity `(cam, y, x)`.
     - Factorized chunk-temporal positional embedding `chunk_pos_emb (1, MAX_DEMO_LEN, 1, 384)`
       inside `FactorizedQKNormReferenceReader` so policy parameter count stays ~37.54M (~40M)
       with zero expansion of Policy capacity!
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

from exp_d.d0_2_fix.policy import (
    FixedSlimSpatialBPPPolicy,
    OnlineDINOv2P4x4Encoder,
    QKNormTransformerDecoderLayer,
    verify_p4x4_parity,
)

from . import (
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    DINO_DIM,
    MAX_PARAMS_LIMIT,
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


class FactorizedQKNormReferenceReader(nn.Module):
    """4-layer Pre-LN QK-RMSNorm ReferenceReader with factorized chunk positional embeddings."""

    def __init__(
        self,
        embed_dim: int = READER_DIM,
        num_layers: int = READER_LAYERS,
        num_heads: int = READER_HEADS,
        max_chunks: int = MAX_DEMO_LEN,
        tokens_per_chunk: int = NUM_SPATIAL_TOKENS,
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
        self.tokens_per_chunk = int(tokens_per_chunk)
        self.max_prompt_tokens = self.max_chunks * self.tokens_per_chunk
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
        # Factorized chunk temporal pos emb (1, MAX_DEMO_LEN, 1, D) — spatial pos is in `slot_pos_emb`
        self.chunk_pos_emb = nn.Parameter(torch.empty(1, self.max_chunks, 1, self.embed_dim))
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
        K = self.tokens_per_chunk
        assert P % K == 0, f"Memory len {P} not divisible by tokens_per_chunk={K}"
        M = P // K
        if M > self.max_chunks:
            raise ValueError(f"Demo chunks {M} exceeds max_chunks {self.max_chunks}")
        if h_q.shape != (B, self.num_query_tokens, D):
            raise ValueError(f"Expected h_q ({B}, {self.num_query_tokens}, {D}), got {tuple(h_q.shape)}")

        c_pos = self.chunk_pos_emb[:, :M, :, :].expand(1, M, K, D).reshape(1, P, D)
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


class D2CompactPolicy(FixedSlimSpatialBPPPolicy):
    """Fixed ~37.5M (~40M) Compact Policy reading frozen `(M, 32, 768)` D2 Behavior Tokens."""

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
        # Swap flat `prompt_pos_emb (1, 50*32, 384)` -> factorized `chunk_pos_emb (1, 50, 1, 384)`
        self.reference_reader = FactorizedQKNormReferenceReader(
            embed_dim=self.reader_dim,
            num_layers=self.reader_layers,
            num_heads=self.reader_heads,
            max_chunks=MAX_DEMO_LEN,
            tokens_per_chunk=self.latent_slots,
            num_query_tokens=NUM_QUERY_TOKENS_4X4,
            dropout=float(dropout),
            use_attention_sink=True,
            num_attention_sink_tokens=NUM_ATTENTION_SINKS,
            use_qk_rmsnorm=self.use_qk_rmsnorm,
        )
        if max_params_limit is not None:
            tot = self.parameter_summary()["total_trainable"]
            assert tot <= int(max_params_limit), (
                f"D2CompactPolicy trainable params {tot:,} exceeds limit {int(max_params_limit):,}!"
            )


def load_d2_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[D2CompactPolicy, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    an = pl["action_normalizer"]
    normalizer = ActionNormalizer(scale=an["scale"], offset=an["offset"])
    policy = D2CompactPolicy(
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
    policy.load_state_dict(pl["policy_state_dict"], strict=True)
    policy.to(torch.device(device)).eval()
    return policy, pl


__all__ = [
    "D2CompactPolicy",
    "FactorizedQKNormReferenceReader",
    "OnlineDINOv2P4x4Encoder",
    "load_d2_policy_from_ckpt",
    "verify_p4x4_parity",
]
