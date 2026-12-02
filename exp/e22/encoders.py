"""Unified strictly frozen Behavior Encoder loader for all E22 methods."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from e9.stage1_local_model import LocalBehaviorEncoder
from e20.encoders import _extract_local_encoder_sd

from . import E22_METHODS, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS, REPO_ROOT


def load_e22_frozen_encoder(
    method_key: str,
    device: torch.device | str = "cpu",
    *,
    ckpt_override: Optional[Path | str] = None,
) -> Optional[nn.Module]:
    """Load strictly frozen LocalBehaviorEncoder for `method_key` (or None for BPP-Scratch)."""
    if method_key not in E22_METHODS:
        raise KeyError(f"Unknown E22 method_key={method_key!r}; valid={list(E22_METHODS.keys())}")
    spec = E22_METHODS[method_key]
    if spec.encoder_ckpt is None and ckpt_override is None:
        return None

    ckpt_path = Path(ckpt_override) if ckpt_override is not None else (REPO_ROOT / str(spec.encoder_ckpt))
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Encoder checkpoint not found for {method_key}: {ckpt_path}")

    enc = LocalBehaviorEncoder(
        embed_dim=EMBED_DIM,
        num_layers=6,
        num_heads=NUM_HEADS,
        ffn_dim=4 * EMBED_DIM,
        max_window_len=LOCAL_WINDOW_LEN,
        num_cameras=2,
        num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
        dropout=0.1,
    )
    payload: Dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = _extract_local_encoder_sd(payload)
    enc.load_state_dict(sd, strict=True)
    for p in enc.parameters():
        p.requires_grad_(False)
    enc.eval()
    return enc.to(torch.device(device))
