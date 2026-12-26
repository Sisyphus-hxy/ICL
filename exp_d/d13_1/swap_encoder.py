#!/usr/bin/env python3
"""Swapped Frozen Behavior Encoder for Phase 3 E0 Counterfactual Experiments.

Strictly preserves the Behavior Encoder's raw `local_encoder` outputs (`z_ctx`, `z_op`)
and ONLY swaps the Anchor `E0` and/or Active-Cell masking mode (`global_top8` vs
`per_cam_top4`, keeping total active cells = 8 and `bg_floor = 0.05`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    STATIC_ALPHA,
)
from exp_d.d2.model import D2SpatialBehaviorEncoder, make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3FrozenBehaviorEncoder, compute_self_supervised_saliency
from exp_d.d13 import resolve_model_artifacts
from exp_d.d13_1 import SWAP_ARMS


def compute_saliency_with_mode(
    tgt_reuse: torch.Tensor,
    *,
    mask_mode: str = "global_top8",
    top_k: int = TOP_K_ACTIVE_CELLS,
    bg_floor: float = BG_SALIENCY_FLOOR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Active-Cell saliency gate under either `global_top8` or `per_cam_top4`."""
    if mask_mode == "global_top8":
        return compute_self_supervised_saliency(tgt_reuse, top_k=top_k, bg_floor=bg_floor)
    assert mask_mode == "per_cam_top4", f"Unsupported mask_mode={mask_mode!r}"
    assert top_k == 8, f"per_cam_top4 expects top_k=8, got {top_k}"
    s_raw = tgt_reuse.float().norm(dim=-1)  # (B, 32)
    s_norm = s_raw / s_raw.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
    _, idx0 = torch.topk(s_raw[:, :NUM_PATCHES_4X4], k=4, dim=-1, sorted=True)
    _, idx1 = torch.topk(s_raw[:, NUM_PATCHES_4X4:], k=4, dim=-1, sorted=True)
    top_idx = torch.cat([idx0, idx1 + NUM_PATCHES_4X4], dim=-1)  # (B, 8)
    is_top = torch.zeros_like(s_raw, dtype=torch.bool).scatter_(1, top_idx, True)
    gate = torch.where(is_top, s_norm, float(bg_floor) * s_norm)
    return gate, top_idx, is_top, s_norm


class SwappedFrozenBehaviorEncoder(D3FrozenBehaviorEncoder):
    """Drop-in `D3FrozenBehaviorEncoder` subclass supporting swapped Anchor E0 & mask mode."""

    def __init__(
        self,
        local_encoder: D2SpatialBehaviorEncoder,
        anchor_encoder: D2SpatialBehaviorEncoder,
        *,
        mask_mode: str = "global_top8",
        target_y_rms: float = 1.0,
        static_alpha: float = STATIC_ALPHA,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
    ):
        super().__init__(
            local_encoder=local_encoder,
            active_cell_reuse=True,
            struct_code=False,
            struct_bottleneck=None,
            anchor_encoder=anchor_encoder,
            target_y_rms=target_y_rms,
            static_alpha=static_alpha,
            top_k_active_cells=top_k_active_cells,
            bg_floor=bg_floor,
        )
        assert mask_mode in ("global_top8", "per_cam_top4")
        self.mask_mode = mask_mode

    @torch.inference_mode()
    def forward_chunks(
        self,
        clip_curr: torch.Tensor,
        clip_fut: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        dev = next(self.local_encoder.parameters()).device
        cc = clip_curr.to(device=dev, dtype=torch.float32)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_raw = self.local_encoder(cc).float()
        z_ctx = b_raw[:, :, :CTX_DIM]
        z_op = b_raw[:, :, CTX_DIM:]

        gate: Optional[torch.Tensor] = None
        top_idx: Optional[torch.Tensor] = None
        if self.anchor_encoder is not None and clip_fut is not None:
            cf = clip_fut.to(device=dev, dtype=torch.float32)
            sf = make_static_twin_p4x4(cf, None)
            with amp_ctx:
                z0_fut = self.anchor_encoder(cf)[:, :, CTX_DIM:].float()
                c0_fut = self.anchor_encoder(sf)[:, :, CTX_DIM:].float()
            tgt = (z0_fut - self.static_alpha * c0_fut) / max(self.target_y_rms, 1e-3)
            gate, top_idx, _, _ = compute_saliency_with_mode(
                tgt,
                mask_mode=self.mask_mode,
                top_k=self.top_k_active_cells,
                bg_floor=self.bg_floor,
            )
            z_op = z_op * gate.unsqueeze(-1)

        b_full = torch.cat([z_ctx, z_op], dim=-1)
        return {
            "b_full": b_full,
            "z_ctx": z_ctx,
            "z_op": z_op,
            "z_proto": None,
            "z_geom": None,
            "gate": gate,
            "top_idx": top_idx,
            "code_idx": None,
        }


def _build_enc(state_dict: Dict[str, Any], cfg: Dict[str, Any]) -> D2SpatialBehaviorEncoder:
    enc = D2SpatialBehaviorEncoder(
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=4 * DINO_DIM,
        max_frames=CHUNK_FRAMES_S4,
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
    )
    enc.load_state_dict(state_dict, strict=True)
    return enc


def load_swapped_encoder(
    arm_key: str,
    device: torch.device | str = "cuda:0",
    *,
    seed: int = 42,
) -> Tuple[SwappedFrozenBehaviorEncoder, Dict[str, Any]]:
    """Build a `SwappedFrozenBehaviorEncoder` from the original `d3_cell_reuse` & `d13_reuse` ckpts."""
    spec = SWAP_ARMS[arm_key]
    beh_ckpt = Path(resolve_model_artifacts(spec["behavior_model"], seed=seed)["encoder_ckpt"])
    anc_ckpt = Path(resolve_model_artifacts(spec["anchor_model"], seed=seed)["encoder_ckpt"])

    beh_pl = torch.load(beh_ckpt, map_location="cpu", weights_only=False)
    anc_pl = torch.load(anc_ckpt, map_location="cpu", weights_only=False)

    local_enc = _build_enc(beh_pl["encoder_state_dict"], beh_pl.get("config", {}))
    anchor_enc = _build_enc(anc_pl["anchor_encoder_state_dict"], anc_pl.get("config", {}))

    wrapper = SwappedFrozenBehaviorEncoder(
        local_encoder=local_enc,
        anchor_encoder=anchor_enc,
        mask_mode=str(spec["mask_mode"]),
        target_y_rms=float(anc_pl.get("target_y_rms", 1.0)),
        static_alpha=float(anc_pl.get("config", {}).get("static_alpha", STATIC_ALPHA)),
        top_k_active_cells=int(anc_pl.get("config", {}).get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=BG_SALIENCY_FLOOR,
    )
    wrapper.to(torch.device(device)).eval()
    meta = {
        "arm_key": arm_key,
        "arm": spec["arm"],
        "label": spec["label"],
        "behavior_model": spec["behavior_model"],
        "behavior_ckpt": str(beh_ckpt),
        "anchor_model": spec["anchor_model"],
        "anchor_ckpt": str(anc_ckpt),
        "mask_mode": spec["mask_mode"],
        "target_y_rms": float(anc_pl.get("target_y_rms", 1.0)),
        "bg_floor": BG_SALIENCY_FLOOR,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
    }
    return wrapper, meta
