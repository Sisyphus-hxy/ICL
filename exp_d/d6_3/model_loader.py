"""Frozen EMA model loading utilities for D6.3 diagnostics (zero retraining)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d2 import (
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import D2BehaviorModel, D2SpatialBehaviorEncoder
from exp_d.d3 import CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel
from exp_d.d4_1.model import D41BehaviorModel
from exp_d.d4_3.correspondence import CorrespondenceConfig
from exp_d.d4_3.model import D43BehaviorModel
from exp_d.d6.model import D6BehaviorModel
from exp_d.d6_3 import MODEL_SPECS


def _apply_ema_shadow(model: torch.nn.Module, pl: Dict[str, Any], device: torch.device, model_key: str) -> None:
    trainable = [p for p in model.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow), f"{model_key}: trainable {len(trainable)} != shadow {len(shadow)}"
    with torch.no_grad():
        for p, s in zip(trainable, shadow):
            p.data.copy_(s.to(device=device, dtype=p.dtype))


def load_model_ema(model_key: str, device: torch.device) -> Optional[torch.nn.Module]:
    """Load exact frozen EMA weights for any of the 8 D6.3 models.

    Returns:
      - `None` for `raw_125hz`
      - `D2SpatialBehaviorEncoder` for `lam_base`
      - Full behavior model (`D2` / `D3` / `D6` / `D41` / `D43`) with EMA weights active for Reuse models.
    """
    spec = MODEL_SPECS[model_key]
    kind = spec["kind"]

    if kind == "raw_125hz":
        return None

    if kind == "lam_base":
        ckpt = torch.load(spec["encoder_ckpt"], map_location="cpu", weights_only=False)
        enc = D2SpatialBehaviorEncoder(
            num_st_layers=ENC_NUM_ST_LAYERS,
            dropout=ENC_DROPOUT,
        ).to(device)
        enc.load_state_dict(ckpt["encoder_state_dict"], strict=True)
        enc.eval()
        return enc

    if kind == "d2":
        pl = torch.load(spec["full_ckpt"], map_location="cpu", weights_only=False)
        m = D2BehaviorModel(
            init_seed=42,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            top_k_donors=16,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(pl["model"], strict=True)
        _apply_ema_shadow(m, pl, device, model_key)
        m.eval()
        return m

    if kind == "d3":
        pl = torch.load(spec["full_ckpt"], map_location="cpu", weights_only=False)
        m = D3BehaviorModel(
            active_cell_reuse=True,
            struct_code=False,
            top_k_active_cells=TOP_K_ACTIVE_CELLS,
            init_seed=42,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            top_k_donors=CELL_TOP_K_DONORS,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(pl["model"], strict=True)
        _apply_ema_shadow(m, pl, device, model_key)
        m.eval()
        return m

    if kind == "d6":
        pl = torch.load(spec["full_ckpt"], map_location="cpu", weights_only=False)
        m = D6BehaviorModel(
            grad_mode="passthrough",
            top_k_active_cells=TOP_K_ACTIVE_CELLS,
            init_seed=42,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            top_k_donors=CELL_TOP_K_DONORS,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(pl["model"], strict=True)
        _apply_ema_shadow(m, pl, device, model_key)
        m.eval()
        return m

    if kind == "d41":
        ckpt = torch.load(spec["full_ckpt"], map_location="cpu", weights_only=False)
        m = D41BehaviorModel(
            init_seed=42,
            rel_distill_enabled=True,
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        m.eval()
        return m

    if kind == "d43":
        ckpt = torch.load(spec["full_ckpt"], map_location="cpu", weights_only=False)
        corr_cfg = CorrespondenceConfig(**ckpt["config"]["corr_cfg"])
        m = D43BehaviorModel(
            init_seed=42,
            corr_cfg=corr_cfg,
            rel_distill_enabled=True,
            correspondence_in_rel_distill=bool(ckpt["config"].get("correspondence_in_rel_distill", True)),
            num_st_layers=ENC_NUM_ST_LAYERS,
            state_dim=STATE_DIM,
            static_alpha=STATIC_ALPHA,
            dropout=ENC_DROPOUT,
        ).to(device)
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        m.eval()
        return m

    raise ValueError(f"Unknown model kind={kind} for {model_key}")


def get_ema_encoder(model_key: str, model: torch.nn.Module) -> torch.nn.Module:
    kind = MODEL_SPECS[model_key]["kind"]
    if kind == "lam_base":
        return model
    if kind in ("d41", "d43"):
        return model.local_encoder_ema
    return model.local_encoder


def get_ema_reuse_module(model_key: str, model: torch.nn.Module) -> torch.nn.Module:
    kind = MODEL_SPECS[model_key]["kind"]
    if kind in ("d41", "d43"):
        return model.reuse_module_ema
    return model.reuse_module
