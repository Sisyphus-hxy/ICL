"""E20_1 — BPP-Aligned Closed-Loop ICL Validation on Best E20 Representation (E19 G2).

Aligns E20's downstream policy & training protocol with the end-to-end `bpp_rgb_only_fullpass`
baseline (81.2% Default / 82.89% 3-Proto Mean) along the three main factors identified in audit:
  1. Direct `h_q` conditioning in ActionDecoder (`global_cond = [h_q, z_hat_norm]`, 6144-dim, 151.08M UNet).
  2. Official BPP pretrained 6-layer `ReferenceReader` initialization (56.71M loaded weights),
     strictly routed through a convex-hull readout over frozen E19 G2 behavior latents `{b_i}`
     (`z_c = sum_i w_i b_i`, preserving zero direct bypass of Demo raw RGB into Adapter/UNet).
  3. Matched trainable capacity (~246.8M), 8-epoch / ~42.9k-step budget, and BPP optimizer/EMA
     hyperparameters (`lr=1e-4`, cosine warmup 5%, `betas=(0.95, 0.999)`, `wd=1e-6`, `clip=0.3`,
     `ema_decay=0.9998`) via 2-GPU DDP on physical GPUs 0 & 1 (RTX A6000).
"""

from __future__ import annotations

from pathlib import Path

from e20 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    BEHAVIOR_STRIDE,
    BPP_CKPT,
    DENSE_CACHE_DIR,
    E5_CACHE_DIR,
    EMBED_DIM,
    EXEC_HORIZON,
    GPU_EGL_IDS,
    GPU_UUIDS,
    LOCAL_WINDOW_LEN,
    MODEL_REGISTRY,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    NUM_QUERY_TOKENS,
    REPO_ROOT,
    STAGE2_MEM_H_DIR,
)

E20_1_ROOT = Path(__file__).resolve().parent
E20_1_OUTPUT_DIR = E20_1_ROOT / "outputs"
DEFAULT_MODEL_KEY = "e19_g2"

__all__ = [
    "ACTION_DIM_10D",
    "ACTION_HORIZON",
    "BEHAVIOR_STRIDE",
    "BPP_CKPT",
    "DEFAULT_MODEL_KEY",
    "DENSE_CACHE_DIR",
    "E5_CACHE_DIR",
    "E20_1_OUTPUT_DIR",
    "E20_1_ROOT",
    "EMBED_DIM",
    "EXEC_HORIZON",
    "GPU_EGL_IDS",
    "GPU_UUIDS",
    "LOCAL_WINDOW_LEN",
    "MODEL_REGISTRY",
    "NUM_BEHAVIOR_TOKENS",
    "NUM_HEADS",
    "NUM_QUERY_TOKENS",
    "REPO_ROOT",
    "STAGE2_MEM_H_DIR",
]
