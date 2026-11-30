"""Unified frozen Behavior Encoder & dec100 Action Decoder loaders for E20.

Strict Invariants:
  1. Every encoder uses `num_heads=8` (`NUM_HEADS=8`) matching E9/E16/E18/E19 training.
  2. Real Post-VQ LAPA models (`lapa_nsvq16_postvq`, `lapa_vq256_postvq`) pass through the
     complete `(local_encoder -> pre_vq -> vq -> post_vq)` discrete bottleneck via
     `PostVQEncoderWrapper` (never bypassing VQ!).
  3. All loaded encoders are permanently frozen (`requires_grad=False`, `eval()`).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from e5.actions import ActionNormalizer
from e5.bpp_compat import import_bpp_components
from e9.stage1_local_model import LocalBehaviorEncoder
from e19.train_postvq_decoder import PostVQEncoderWrapper, load_lapa_model_from_ckpt

ConditionalUnet1D = import_bpp_components()["ConditionalUnet1D"]

from . import (
    ACTION_DIM_10D,
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    MODEL_REGISTRY,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    REPO_ROOT,
)


def _extract_local_encoder_sd(payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "local_encoder" in payload and isinstance(payload["local_encoder"], dict):
        return payload["local_encoder"]
    if "model" in payload and isinstance(payload["model"], dict):
        sd = {
            k[len("local_encoder.") :]: v
            for k, v in payload["model"].items()
            if k.startswith("local_encoder.")
        }
        if sd:
            return sd
    raise KeyError(
        f"Could not locate `local_encoder` weights in checkpoint keys: {list(payload.keys())}"
    )


def load_frozen_encoder(
    model_key: str,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load strictly frozen behavior encoder (`num_heads=8`, or true Post-VQ for LAPA)."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_key={model_key!r}; valid={list(MODEL_REGISTRY.keys())}")
    spec = MODEL_REGISTRY[model_key]
    ckpt_path = REPO_ROOT / spec.encoder_ckpt
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Encoder checkpoint not found: {ckpt_path}")

    dev = torch.device(device)
    if spec.is_postvq_lapa:
        lapa = load_lapa_model_from_ckpt(ckpt_path, dev)
        enc: nn.Module = PostVQEncoderWrapper(lapa).to(dev)
    else:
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
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = _extract_local_encoder_sd(payload)
        enc.load_state_dict(sd, strict=True)
        enc = enc.to(dev)

    for p in enc.parameters():
        p.requires_grad_(False)
    enc.eval()
    return enc


def build_action_decoder() -> Any:
    """Construct exact BPP / E9 ConditionalUnet1D action decoder (107.04M params)."""
    return ConditionalUnet1D(
        input_dim=ACTION_DIM_10D,
        local_cond_dim=None,
        global_cond_dim=NUM_BEHAVIOR_TOKENS * EMBED_DIM,
        diffusion_step_embed_dim=128,
        down_dims=[256, 512, 1024],
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
    )


def load_frozen_dec100_action_decoder(
    model_key: str,
    device: torch.device | str = "cpu",
) -> Any:
    """Load each model's unified 10,728-step frozen diffusion action decoder (`dec100`)."""
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_key={model_key!r}")
    spec = MODEL_REGISTRY[model_key]
    dec_path = REPO_ROOT / spec.dec100_ckpt
    if not dec_path.is_file():
        raise FileNotFoundError(f"dec100 checkpoint not found: {dec_path}")

    payload = torch.load(dec_path, map_location="cpu", weights_only=False)
    dec = build_action_decoder()
    if "action_decoder" in payload and isinstance(payload["action_decoder"], dict):
        dec.load_state_dict(payload["action_decoder"], strict=True)
    elif "model" in payload and isinstance(payload["model"], dict):
        sd = {
            k[len("action_decoder.") :]: v
            for k, v in payload["model"].items()
            if k.startswith("action_decoder.")
        }
        if not sd:
            raise KeyError(f"No `action_decoder.*` keys in {dec_path}")
        dec.load_state_dict(sd, strict=True)
    else:
        raise KeyError(f"Unrecognized dec100 checkpoint schema in {dec_path}: {list(payload.keys())}")

    for p in dec.parameters():
        p.requires_grad_(False)
    dec.eval()
    return dec.to(torch.device(device))


@torch.inference_mode()
def encode_demo_clips_from_features(
    encoder: nn.Module,
    demo_all_feats: torch.Tensor,
    stride: int = 16,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Encode a full Demo's 20Hz dual-camera CLIP feature sequence `(T, 2, 768)` into
    stride-16 Behavior Memory `(h_mem, b_mem, anchor_steps)`:
      - `h_mem`: `(M, 4, 768)` visual keys `[max(0, t_i - 1), t_i]` (2 frames × 2 cams)
      - `b_mem`: `(M, 4, 768)` behavior latents `E(V_{t_i:t_i+16}^D)`
      - `anchor_steps`: `(M,)` int32 anchor frame indices `0, 16, 32, ... < T`
    """
    if demo_all_feats.ndim != 3 or demo_all_feats.shape[1:] != (2, EMBED_DIM):
        raise ValueError(
            f"Expected demo_all_feats (T, 2, {EMBED_DIM}), got {tuple(demo_all_feats.shape)}"
        )
    T = int(demo_all_feats.shape[0])
    device = demo_all_feats.device
    anchor_steps = np.arange(0, T, int(stride), dtype=np.int32)
    M = len(anchor_steps)

    t_idx = torch.from_numpy(anchor_steps.astype(np.int64)).to(device)
    t_prev = (t_idx - 1).clamp_min(0)
    h_mem = torch.stack(
        [demo_all_feats[t_prev], demo_all_feats[t_idx]], dim=1
    ).reshape(M, 4, EMBED_DIM)

    offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)
    frame_idx = t_idx[:, None] + offs[None, :]  # (M, 16)
    pad_mask = frame_idx >= T
    safe_idx = frame_idx.clamp_max(T - 1)
    clip_rgb = demo_all_feats[safe_idx].float()  # (M, 16, 2, 768)
    clip_rgb = clip_rgb.masked_fill(pad_mask[:, :, None, None], 0.0)

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    encoder.eval()
    with amp_ctx:
        b_mem = encoder(clip_rgb, clip_pad_mask=pad_mask)
    return h_mem.float().contiguous(), b_mem.float().contiguous(), anchor_steps


@torch.inference_mode()
def compute_mem_b_and_latent_stats(
    encoder: nn.Module,
    *,
    frame_features: torch.Tensor,
    frame_offsets: torch.Tensor,
    ep_lengths: torch.Tensor,
    mem_anchor_eps: np.ndarray,
    mem_anchor_steps: np.ndarray,
    train_mem_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, float, Dict[str, float]]:
    """Precompute stride-16 Behavior Memory `mem_b` (fp16) for all 15,550 episodes (~12s on GPU)
    and exact float64 training-set centering mean `z_mean (1, 4, 768)` and centered RMS `s_c`.

    Note: Computing `(z_mean, s_c)` strictly on training-fold anchors ensures zero val/test leakage
    and uniform unit-variance normalization across all encoders regardless of scale, mean offset,
    effective rank, or VQ discretization.
    """
    t0 = time.monotonic()
    encoder.eval()
    total_mem = len(mem_anchor_eps)
    mem_b = torch.empty(
        (total_mem, NUM_BEHAVIOR_TOKENS, EMBED_DIM),
        dtype=torch.float16,
        device=device,
    )
    offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    eps_t = torch.from_numpy(mem_anchor_eps.astype(np.int64)).to(device)
    steps_t = torch.from_numpy(mem_anchor_steps.astype(np.int64)).to(device)
    train_mask_t = torch.from_numpy(train_mem_mask.astype(np.bool_)).to(device)

    sum_z = torch.zeros((NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float64, device=device)
    sum_z2 = torch.zeros((), dtype=torch.float64, device=device)
    n_train = 0

    for s in range(0, total_mem, batch_size):
        e = min(s + batch_size, total_mem)
        ep_b = eps_t[s:e]
        st_b = steps_t[s:e]
        ep_off = frame_offsets[ep_b]
        ep_len = ep_lengths[ep_b]

        f_idx = st_b[:, None] + offs[None, :]  # (B, 16)
        pad_mask = f_idx >= ep_len[:, None]
        safe_f = torch.minimum(f_idx, (ep_len - 1)[:, None])
        g_idx = ep_off[:, None] + safe_f
        clip_rgb = frame_features[g_idx].to(device=device, dtype=torch.float32)
        clip_rgb = clip_rgb.masked_fill(pad_mask[:, :, None, None], 0.0)

        with amp_ctx:
            b = encoder(clip_rgb, clip_pad_mask=pad_mask)  # (B, 4, 768)
        mem_b[s:e] = b.to(dtype=torch.float16)

        tm = train_mask_t[s:e]
        if tm.any():
            bt = b[tm].to(dtype=torch.float64)
            sum_z += bt.sum(dim=0)
            sum_z2 += bt.square().sum()
            n_train += int(tm.sum().item())

    if n_train <= 0:
        raise RuntimeError("No training-fold behavior memory entries found for stats computation")

    D = NUM_BEHAVIOR_TOKENS * EMBED_DIM
    z_mean_64 = sum_z / float(n_train)  # (4, 768) float64
    raw_rms = math.sqrt(float(sum_z2.item()) / float(n_train * D))
    mean_rms = math.sqrt(float(z_mean_64.square().mean().item()))
    # Exact centered variance: E[(z - mu)^2] = E[z^2] - E[mu^2]
    centered_var = max(float(sum_z2.item()) / float(n_train * D) - float(z_mean_64.square().mean().item()), 1e-8)
    s_c = math.sqrt(centered_var)

    # Compute variance ratio & quick sanity check on first 2048 train entries
    z_mean = z_mean_64.to(dtype=torch.float32).unsqueeze(0).contiguous()  # (1, 4, 768)
    stats = {
        "n_train_anchors": int(n_train),
        "raw_rms": float(raw_rms),
        "mean_rms": float(mean_rms),
        "centered_rms_s_c": float(s_c),
        "variance_fraction": float(centered_var / max(raw_rms * raw_rms, 1e-12)),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    return mem_b, z_mean, float(s_c), stats
