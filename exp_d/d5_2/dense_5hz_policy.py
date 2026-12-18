#!/usr/bin/env python3
"""Flexible Q4x4 Policy supporting 5Hz `[raw_dino_768, z_op_384]` (1152D) with Dual-Stream LayerNorm.

When `demo_in_dim == 768`: exact `Q4RawS4Policy` (37,540,587 params).
When `demo_in_dim == 1152` (`[raw_dino_768, z_op_384]`): normalizes `raw_dino` (768D) and `z_op` (384D)
with separate LayerNorms so both streams enter `demo_in_proj(1152 -> 384)` at unit variance,
preserving `slot_pos_emb`, `alpha_m (init=0.1)`, Q4x4 Query, `SlimSpatialVisualSkipConditioner`,
4-layer QK-RMSNorm `FactorizedQKNormReferenceReaderRawS4`, and `ConditionalUnet1D` (27.34M).
Total trainable params for 1152D: `37,701,100` (+0.43% over `Q4RawS4Policy`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer

from exp_d.d2.policy import D2CompactPolicy, load_d2_policy_from_ckpt
from exp_d.d5_2 import (
    COND_PROJ_DIM,
    DEFAULT_ALPHA_M_INIT,
    DINO_DIM,
    MAX_PARAMS_LIMIT,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DOWN_DIMS,
)
from exp_d.d5_2.policy import Q4RawS4Policy, load_q4_raw_s4_policy_from_ckpt


class Q4RawS4DualStreamPolicy(Q4RawS4Policy):
    """Q4x4 5Hz Policy ingesting `[raw_dino_5hz (768D), z_op_5hz (384D)]` (1152D) with balanced LayerNorms."""

    def __init__(
        self,
        *,
        action_normalizer: ActionNormalizer,
        z_op_dim: int = DINO_DIM // 2,
        latent_slots: int = NUM_SPATIAL_TOKENS,
        reader_dim: int = READER_DIM,
        reader_heads: int = READER_HEADS,
        reader_layers: int = READER_LAYERS,
        cond_proj_dim: int = COND_PROJ_DIM,
        unet_down_dims: Sequence[int] = UNET_DOWN_DIMS,
        dropout: float = 0.1,
        use_query_in_norm: bool = True,
        use_demo_in_norm: bool = True,
        demo_alpha_init: Optional[float] = DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm: bool = True,
        max_params_limit: Optional[int] = MAX_PARAMS_LIMIT,
    ):
        super().__init__(
            action_normalizer=action_normalizer,
            latent_slots=latent_slots,
            reader_dim=reader_dim,
            reader_heads=reader_heads,
            reader_layers=reader_layers,
            cond_proj_dim=cond_proj_dim,
            unet_down_dims=unet_down_dims,
            dropout=dropout,
            use_query_in_norm=use_query_in_norm,
            use_demo_in_norm=use_demo_in_norm,
            demo_alpha_init=demo_alpha_init,
            use_qk_rmsnorm=use_qk_rmsnorm,
            max_params_limit=None,
        )
        self.raw_dim = int(DINO_DIM)
        self.z_op_dim = int(z_op_dim)
        self.demo_in_dim = self.raw_dim + self.z_op_dim  # 1152

        # Separate LayerNorms prevent raw DINO (std ~2.0) from drowning out z_op (std ~0.75)
        self.slot_pos_emb = nn.Parameter(torch.empty(1, 1, self.latent_slots, self.demo_in_dim))
        nn.init.normal_(self.slot_pos_emb, mean=0.0, std=0.02)
        self.demo_in_norm = nn.LayerNorm(self.raw_dim)
        self.demo_zop_norm = nn.LayerNorm(self.z_op_dim)
        self.demo_in_proj = nn.Linear(self.demo_in_dim, self.reader_dim)
        nn.init.normal_(self.demo_in_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.demo_in_proj.bias)

        if max_params_limit is not None:
            tot = self.parameter_summary()["total_trainable"]
            assert tot <= int(max_params_limit), f"Trainable params {tot:,} > limit {int(max_params_limit):,}"

    def parameter_summary(self) -> Dict[str, Any]:
        # Include `demo_zop_norm` inside reader_in_proj accounting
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
        proj_n = sum(
            p.numel()
            for m in (
                self.query_in_norm,
                self.query_in_proj,
                self.demo_in_norm,
                self.demo_zop_norm,
                self.demo_in_proj,
            )
            for p in m.parameters()
            if p.requires_grad
        ) + (self.alpha_m.numel() if (self.alpha_m is not None and self.alpha_m.requires_grad) else 0)
        read_n = sum(p.numel() for p in self.reference_reader.parameters() if p.requires_grad)
        cond_n = sum(p.numel() for p in self.visual_skip_cond.parameters() if p.requires_grad)
        unet_n = sum(p.numel() for p in self.action_decoder.parameters() if p.requires_grad)
        tot = q_pos_n + proj_n + read_n + cond_n + unet_n
        actual = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert tot == actual, f"Param accounting mismatch: {tot} != {actual}"
        return {
            "query_and_slot_pos_emb": q_pos_n,
            "reader_in_proj": proj_n,
            "reference_reader": read_n,
            "visual_skip_cond": cond_n,
            "action_decoder": unet_n,
            "total_trainable": tot,
        }

    def project_demo_tokens(
        self,
        m_d_in: torch.Tensor,
        chunk_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project `(B, L, 32, 1152)` -> `(B, L, 32, 384)` with dual-stream LayerNorm + `alpha_m`."""
        x = m_d_in + self.slot_pos_emb
        x_raw = self.demo_in_norm(x[..., : self.raw_dim])
        x_zop = self.demo_zop_norm(x[..., self.raw_dim :])
        out = self.demo_in_proj(torch.cat([x_raw, x_zop], dim=-1))
        if self.alpha_m is not None:
            out = out * self.alpha_m
        if chunk_pad_mask is not None:
            out = out.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)
        return out


def load_dense_5hz_policy_from_ckpt(
    arm_mode: str,
    ckpt_path: Path | str,
    device: torch.device | str = "cuda:0",
) -> Tuple[nn.Module, Dict[str, Any]]:
    if arm_mode == "base_1_25hz":
        return load_d2_policy_from_ckpt(ckpt_path, device=device)
    if arm_mode == "enc_5hz":
        return load_q4_raw_s4_policy_from_ckpt(ckpt_path, device=device)
    if arm_mode == "enc_5hz_rawctx":
        pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        cfg = pl.get("config", {})
        an = pl["action_normalizer"]
        normalizer = ActionNormalizer(
            scale=torch.as_tensor(an["scale"], dtype=torch.float32),
            offset=torch.as_tensor(an["offset"], dtype=torch.float32),
        )
        policy = Q4RawS4DualStreamPolicy(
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
    raise ValueError(f"Unsupported arm_mode={arm_mode!r}")
