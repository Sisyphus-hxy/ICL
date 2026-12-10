#!/usr/bin/env python3
"""Visualize Attention Across All Layers of the Pure-Video Behavior Encoder Stack.

Extracts and visualizes exact attention weights and spatial attributions on local
dual-camera LIBERO RGB HDF5 videos (zero downloads required):
  1. Visual Backbone (`BPPVisualEncoder`, CLIP ViT-B/16, dual-camera `agentview_rgb` &
     `eye_in_hand_rgb`): exact last-layer CLS-to-patch attention (`14x14`) AND
     `z_op`-guided Grad×Attn spatial attribution backpropagated from `LocalBehaviorEncoder`.
  2. Local Behavior Encoder (`LocalBehaviorEncoder`, `Rel-Reuse-v2`, 6 layers x 8 heads):
     exact attention of the 4 behavior tokens (`b_0..b_3`) over `16 frames x 2 cameras`.
  3. Whole-Video Trajectory Encoder (`T_traj`, 3 layers x 8 heads, `M x M` anti-causal):
     side-by-side comparison of:
       - `E42 WholeVid-RelReuse v1 (W=4, H=3)`
       - `E42 WholeVid-RelReuse v3 (W=6, H=5)`
       - `E43-Ctrl-SingleVidCI (W=6)`
       - `E44 Arm A (e44_bgate_frozen, W_max=6)` + continuation gate `1 - c_t`
       - `E44 Arm B (e44_bgate_ordered, W_max=6)` + `4x4` slot routing & FSQ codes
  4. Aggregate quantitative statistics across all 20 official test tasks (10 Combination +
     10 Goal Chain) + 2 synced animated MP4 visualizations.

Usage:
  CUDA_VISIBLE_DEVICES=GPU-e0914423-1b44-589b-fdb3-0360e8f79b43 \
    PYTHONPATH=/data2/huangxiangyun/project/icl/exp \
    /data2/huangxiangyun/project/icl/bpp/env/bpp-sm120/bin/python \
    /data2/huangxiangyun/project/icl/exp/e44/visualize_encoder_attention.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import h5py
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from e5.vision import (
    BPPVisualEncoder,
    CLIP_MEAN,
    CLIP_STD,
    CROP_SIZE,
    IMAGE_SIZE,
    preprocess_float_224_nchw,
)
from e7.model import compute_behavior_anchor_steps
from e20 import BEHAVIOR_STRIDE, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS
from e42.wholevid_encoder import load_wholevid_encoder as load_e42_wholevid_encoder
from e43.wholevid_encoder import load_wholevid_encoder as load_e43_wholevid_encoder
from e44.wholevid_encoder import compute_log_cum_bias_fp32, load_e44_encoder

REPO_EXP = Path("/data2/huangxiangyun/project/icl/exp")
LIBERO_ROOT = Path("/data2/huangxiangyun/project/icl/bpp/datasets/libero")
COMBO_DIR = LIBERO_ROOT / "libero_spatial_selected_combinations_view"
CHAIN_DIR = LIBERO_ROOT / "libero_goal_chain_selected_view"
OUT_DIR = REPO_EXP / "e44/outputs/attn_vis"

CKPTS = {
    "E42 v1 (W=4)": (
        "e42",
        REPO_EXP / "e42/outputs/encoders/wholevid_relreuse/seed_42/last_ema.pt",
    ),
    "E42 v3 (W=6)": (
        "e42",
        REPO_EXP / "e42/outputs/encoders/wholevid_relreuse_v3_h5/seed_42/last_ema.pt",
    ),
    "E43-Ctrl-SingleVidCI (W=6)": (
        "e43",
        REPO_EXP / "e43/outputs/encoders/ctrl_singlevid_ci/seed_42/last_ema.pt",
    ),
    "E44 Arm A (bgate)": (
        "e44",
        REPO_EXP / "e44/outputs/encoders/e44_bgate_frozen/seed_42/last_ema.pt",
    ),
    "E44 Arm B (ordered)": (
        "e44",
        REPO_EXP / "e44/outputs/encoders/e44_bgate_ordered/seed_42/last_ema.pt",
    ),
}

FEATURED_VIDEOS = [
    (
        "combo_center_cookie",
        "Combination: Bowl (table center) -> Cookie Box",
        COMBO_DIR / "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box_demo.hdf5",
        "demo_0",
    ),
    (
        "combo_plate_stove",
        "Combination: Bowl (next to plate) -> Stove",
        COMBO_DIR / "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove_demo.hdf5",
        "demo_0",
    ),
    (
        "chain_bowl_creamcheese",
        "Goal Chain (2-Step): Bowl -> Plate, then Cream Cheese -> Bowl",
        CHAIN_DIR / "put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_in_the_bowl_demo.hdf5",
        "demo_0",
    ),
    (
        "chain_drawer_creamcheese",
        "Goal Chain (2-Step): Open Middle Drawer, then Cream Cheese -> Stove",
        CHAIN_DIR / "open_the_middle_drawer_of_the_cabinet_and_then_put_the_cream_cheese_on_the_stove_demo.hdf5",
        "demo_0",
    ),
]


# ---------------------------------------------------------------------------
# 1. Exact RGB Loading & CLIP Spatial Attention / z_op Grad×Attn Extraction
# ---------------------------------------------------------------------------


def load_libero_demo(hdf5_path: Path, demo_key: str = "demo_0") -> Dict[str, Any]:
    """Load raw dual-camera RGB frames, upright 224x224 cropped frames matching CLIP,
    and gripper signals from a local LIBERO HDF5 file."""
    with h5py.File(hdf5_path, "r") as f:
        g = f["data"][demo_key]
        av_raw = np.asarray(g["obs/agentview_rgb"][:], dtype=np.uint8)
        eh_raw = np.asarray(g["obs/eye_in_hand_rgb"][:], dtype=np.uint8)
        grip_states = np.asarray(g["obs/gripper_states"][:], dtype=np.float32)
        actions = np.asarray(g["actions"][:], dtype=np.float32)

    T = av_raw.shape[0]
    # OpenGL vertical flip + resize 224 + CenterCrop(212) -> Resize(224) to align 1:1 with CLIP patches
    def _to_clip_display_uint8(arr: np.ndarray) -> Tuple[np.ndarray, torch.Tensor]:
        x = torch.from_numpy(np.ascontiguousarray(arr[:, ::-1, :, :]))  # upright NHWC
        x = x.permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        x_crop = TF.center_crop(x, [CROP_SIZE, CROP_SIZE])
        x_224 = TF.resize(x_crop, [IMAGE_SIZE, IMAGE_SIZE], antialias=True).clamp(0.0, 1.0)
        disp = (x_224.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
        mean = x_224.new_tensor(CLIP_MEAN).view(1, 3, 1, 1)
        std = x_224.new_tensor(CLIP_STD).view(1, 3, 1, 1)
        x_norm = (x_224 - mean) / std
        return disp, x_norm

    av_disp, av_norm = _to_clip_display_uint8(av_raw)
    eh_disp, eh_norm = _to_clip_display_uint8(eh_raw)

    # Gripper opening scalar (finger distance) and action flips
    grip_open = np.abs(grip_states[:, 0] - grip_states[:, 1])
    act_grip = actions[:, -1]
    flip_frames = (np.where(np.diff(np.sign(act_grip)) != 0)[0] + 1).tolist()
    anchors = compute_behavior_anchor_steps(T, stride=BEHAVIOR_STRIDE)
    flip_segs = [int(fr // BEHAVIOR_STRIDE) for fr in flip_frames]

    return {
        "T": T,
        "M": len(anchors),
        "anchors": anchors,
        "av_disp": av_disp,   # (T, 224, 224, 3) uint8 upright & cropped identically to CLIP
        "eh_disp": eh_disp,
        "av_norm": av_norm,   # (T, 3, 224, 224) float32 CLIP-normalized
        "eh_norm": eh_norm,
        "grip_open": grip_open,
        "act_grip": act_grip,
        "flip_frames": flip_frames,
        "flip_segs": flip_segs,
    }


def _clip_forward_with_last_attn(
    vit: nn.Module,
    x_norm: torch.Tensor,
    need_grad: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run timm CLIP ViT-B/16 and return (CLS_feat (N, 768), last_block_attn (N, H, 197, 197)).

    Matches `vit(x_norm)[:, 0, :]` bit-for-bit while exposing the explicit last-block attention
    tensor (with optional gradient retention for z_op Grad×Attn attribution).
    """
    x = vit.patch_embed(x_norm)
    x = vit._pos_embed(x)
    x = vit.patch_drop(x)
    x = vit.norm_pre(x)

    for blk in vit.blocks[:-1]:
        x = blk(x)

    # Explicit final block to capture exact attention weights
    blk = vit.blocks[-1]
    h = blk.norm1(x)
    attn_mod = blk.attn
    B, N, C = h.shape
    qkv = attn_mod.qkv(h).reshape(B, N, 3, attn_mod.num_heads, attn_mod.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn_mod.q_norm(q), attn_mod.k_norm(k)
    attn = (q * attn_mod.scale) @ k.transpose(-2, -1)
    attn = attn.softmax(dim=-1)
    if need_grad:
        attn.retain_grad()
    attn_out = (attn @ v).transpose(1, 2).reshape(B, N, C)
    attn_out = attn_mod.proj(attn_mod.norm(attn_out))
    x = x + blk.drop_path1(blk.ls1(attn_out))
    x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
    x = vit.norm(x)
    cls_feat = x[:, 0, :]
    return cls_feat, attn


def extract_clip_features_and_spatial_maps(
    visual_enc: BPPVisualEncoder,
    local_enc: nn.Module,
    demo: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Encode all frames -> (T, 2, 768) features, plus exact CLIP CLS spatial maps (T, 2, 14, 14)
    and LocalBehaviorEncoder z_op-guided Grad×Attn spatial maps (T, 2, 14, 14)."""
    T = demo["T"]
    av_norm = demo["av_norm"].to(device)
    eh_norm = demo["eh_norm"].to(device)

    av_vit = visual_enc.key_model_map["agentview_rgb"]
    eh_vit = visual_enc.key_model_map["eye_in_hand_rgb"]

    feats = torch.empty((T, 2, 768), dtype=torch.float32, device=device)
    cls_maps = np.zeros((T, 2, 14, 14), dtype=np.float32)

    bs = 64
    with torch.no_grad():
        for s in range(0, T, bs):
            e = min(s + bs, T)
            f_av, a_av = _clip_forward_with_last_attn(av_vit, av_norm[s:e], need_grad=False)
            f_eh, a_eh = _clip_forward_with_last_attn(eh_vit, eh_norm[s:e], need_grad=False)
            feats[s:e, 0] = f_av.float()
            feats[s:e, 1] = f_eh.float()
            # CLS (token 0) -> 196 patches (tokens 1..196), mean over 12 heads
            cls_maps[s:e, 0] = a_av[:, :, 0, 1:].mean(dim=1).reshape(-1, 14, 14).cpu().numpy()
            cls_maps[s:e, 1] = a_eh[:, :, 0, 1:].mean(dim=1).reshape(-1, 14, 14).cpu().numpy()

    # Exact z_op Grad×Attn attribution on every segment (16 frames per stride-16 clip):
    # Measures which spatial patches in agentview / wrist specifically drive the operator latent z_op!
    anchors = demo["anchors"]
    M = len(anchors)
    zop_maps = np.zeros((T, 2, 14, 14), dtype=np.float32)
    zop_counts = np.zeros((T,), dtype=np.float32)

    for m, t0 in enumerate(anchors):
        t1 = min(int(t0) + LOCAL_WINDOW_LEN, T)
        L_valid = t1 - int(t0)
        av_in = av_norm[t0:t1].detach().clone().requires_grad_(True)
        eh_in = eh_norm[t0:t1].detach().clone().requires_grad_(True)

        f_av, a_av = _clip_forward_with_last_attn(av_vit, av_in, need_grad=True)
        f_eh, a_eh = _clip_forward_with_last_attn(eh_vit, eh_in, need_grad=True)
        clip_feat = torch.stack([f_av, f_eh], dim=1)  # (L_valid, 2, 768)
        pad_mask = torch.zeros((1, LOCAL_WINDOW_LEN), dtype=torch.bool, device=device)
        if L_valid < LOCAL_WINDOW_LEN:
            pad_len = LOCAL_WINDOW_LEN - L_valid
            clip_feat = torch.cat([clip_feat, torch.zeros((pad_len, 2, 768), device=device)], dim=0)
            pad_mask[0, L_valid:] = True
        b_loc = local_enc(clip_feat.unsqueeze(0), clip_pad_mask=pad_mask)  # (1, 4, 768)
        z_op = b_loc[0, :, :384]
        # Scalar operator energy (sum of L2 norms across 4 operator slots)
        obj = z_op.norm(dim=-1).sum()
        obj.backward()

        # Chefer-style positive Grad × Attn on CLS -> patches, averaged over heads
        g_av = (a_av.grad[:, :, 0, 1:].clamp(min=0.0) * a_av[:, :, 0, 1:]).mean(dim=1).detach().reshape(L_valid, 14, 14).cpu().numpy()
        g_eh = (a_eh.grad[:, :, 0, 1:].clamp(min=0.0) * a_eh[:, :, 0, 1:]).mean(dim=1).detach().reshape(L_valid, 14, 14).cpu().numpy()
        zop_maps[t0:t1, 0] += g_av
        zop_maps[t0:t1, 1] += g_eh
        zop_counts[t0:t1] += 1.0

        # Clear any stray grads
        visual_enc.zero_grad(set_to_none=True)
        local_enc.zero_grad(set_to_none=True)

    zop_maps /= np.maximum(zop_counts[:, None, None, None], 1.0)

    # Assemble stride-16 clips tensor (M, 16, 2, 768) & clip_pad_mask (M, 16)
    clips = torch.zeros((M, LOCAL_WINDOW_LEN, 2, 768), dtype=torch.float32, device=device)
    clip_pad = torch.zeros((M, LOCAL_WINDOW_LEN), dtype=torch.bool, device=device)
    for m, t0 in enumerate(anchors):
        t1 = min(int(t0) + LOCAL_WINDOW_LEN, T)
        L_valid = t1 - int(t0)
        clips[m, :L_valid] = feats[t0:t1]
        if L_valid < LOCAL_WINDOW_LEN:
            clip_pad[m, L_valid:] = True

    return {
        "feats": feats,
        "clips": clips,
        "clip_pad": clip_pad,
        "cls_maps": cls_maps,
        "zop_maps": zop_maps,
    }


# ---------------------------------------------------------------------------
# 2. Exact Attention Extraction for LocalBehaviorEncoder & All T_traj Models
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_local_encoder_attention(
    local_enc: nn.Module,
    clips: torch.Tensor,
    clip_pad: torch.Tensor,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Run LocalBehaviorEncoder manually to capture exact per-layer, per-head attention
    weights `(M, 6, 8, 36, 36)` and verify equivalence with `local_enc(clips, clip_pad)`."""
    B, L, C, D = clips.shape
    x = local_enc.in_norm(clips)
    x = x + local_enc.temporal_pos_emb[:, :L, :, :] + local_enc.camera_emb
    x = x.masked_fill(clip_pad[:, :, None, None], 0.0)
    video_pad = clip_pad.unsqueeze(-1).expand(B, L, C).reshape(B, L * C)
    lat_pad = torch.zeros((B, local_enc.num_behavior_tokens), device=x.device, dtype=torch.bool)
    full_pad = torch.cat([lat_pad, video_pad], dim=1)

    video_tokens = x.reshape(B, L * C, D)
    lat_tokens = local_enc.behavior_tokens.expand(B, local_enc.num_behavior_tokens, D).to(video_tokens.dtype)
    seq = torch.cat([lat_tokens, video_tokens], dim=1)  # (M, 36, 768)

    layer_attns = []
    for layer in local_enc.transformer.layers:
        h = layer.norm1(seq)
        sa_out, w = layer.self_attn(
            h, h, h,
            key_padding_mask=full_pad,
            need_weights=True,
            average_attn_weights=False,
        )
        layer_attns.append(w.float().cpu().numpy())  # (M, H=8, 36, 36)
        seq = seq + layer.dropout1(sa_out)
        h2 = layer.norm2(seq)
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(h2))))
        seq = seq + layer.dropout2(ff)

    b_loc = local_enc.out_norm(seq[:, : local_enc.num_behavior_tokens, :])
    prev_fp = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        ref = local_enc(clips, clip_pad_mask=clip_pad)
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fp)
    diff = float((b_loc - ref).abs().max().item())
    assert diff < 1e-4, f"LocalBehaviorEncoder attention extraction mismatch: {diff}"
    return b_loc, np.stack(layer_attns, axis=1)  # (M, 6, 8, 36, 36)


@torch.no_grad()
def extract_traj_attention(
    kind: str,
    encoder: nn.Module,
    b_loc: torch.Tensor,
) -> Dict[str, Any]:
    """Extract exact per-layer, per-head trajectory self-attention from E42 / E43 / E44 encoders.
    Verifies exact numerical match against `encoder.traj_encoder(b_loc.unsqueeze(0))`."""
    z_op_loc = b_loc.unsqueeze(0)[:, :, :, :384]  # (1, M, 4, 384)
    B, M, K, E = z_op_loc.shape
    traj = encoder.traj_encoder
    device = z_op_loc.device

    if kind in ("e42", "e43"):
        x = traj.in_proj(z_op_loc.reshape(B, M, K * E))
        layer_ws = []
        for blk in traj.blocks:
            h = blk.norm1(x)
            qkv = blk.qkv(h).reshape(B, M, 3, blk.nhead, blk.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            attn = torch.matmul(q, k.transpose(-2, -1)) * (blk.head_dim ** -0.5)
            idx = torch.arange(M, device=device)
            diff = idx[None, :] - idx[:, None]
            valid_rel = (diff >= 0) & (diff <= blk.max_window)
            rel_idx = diff.clamp(0, blk.max_window)
            attn = attn + blk.rel_bias[:, rel_idx].unsqueeze(0)
            attn = attn.masked_fill(~valid_rel[None, None, :, :], -1e4)
            w = torch.softmax(attn, dim=-1)
            layer_ws.append(w[0].float().cpu().numpy())  # (H=8, M, M)
            out = torch.matmul(w, v).transpose(1, 2).reshape(B, M, blk.d_model)
            x = x + blk.proj(out)
            x = x + blk.ffn(blk.norm2(x))
        delta = traj.out_proj(traj.out_norm(x)).reshape(B, M, K, E)
        z_out = z_op_loc + delta
        ref = traj.forward_op(z_op_loc)
        assert float((z_out - ref).abs().max().item()) < 1e-4
        ws = np.stack(layer_ws, axis=0)  # (3, 8, M, M)
        return {
            "attn_time": ws,          # (L=3, H=8, M, M)
            "window": int(traj.lookahead_window),
            "c_probs": None,
            "slot_routing": None,
            "fsq_codes": None,
        }

    # E44 Arm A or Arm B
    c_logits, c_probs = traj.gate(z_op_loc)
    gate_bias = compute_log_cum_bias_fp32(c_probs, pad_mask=None)
    if not traj.ordered_slots:
        x = traj.in_proj(z_op_loc.reshape(B, M, K * E))
        layer_ws = []
        for blk in traj.blocks:
            h = blk.norm1(x)
            qkv = blk.qkv(h).reshape(B, M, 3, blk.nhead, blk.head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (blk.head_dim ** -0.5)
            idx = torch.arange(M, device=device)
            diff = idx[None, :] - idx[:, None]
            valid_rel = (diff >= 0) & (diff <= blk.max_window)
            rel_idx = diff.clamp(0, blk.max_window)
            attn = attn + blk.rel_bias[:, rel_idx].float().unsqueeze(0) + gate_bias[:, None, :, :]
            attn = attn.masked_fill(~valid_rel[None, None, :, :], -1e9)
            w = torch.softmax(attn, dim=-1).to(v.dtype)
            layer_ws.append(w[0].float().cpu().numpy())  # (8, M, M)
            out = torch.matmul(w, v).transpose(1, 2).reshape(B, M, blk.d_model)
            x = x + blk.proj(out)
            x = x + blk.ffn(blk.norm2(x))
        delta = traj.out_proj(traj.out_norm(x)).reshape(B, M, K, E)
        z_out = z_op_loc + delta
        ref, _ = traj.forward_op_with_aux(z_op_loc)
        assert float((z_out - ref).abs().max().item()) < 1e-4
        return {
            "attn_time": np.stack(layer_ws, axis=0),  # (3, 8, M, M)
            "window": int(traj.lookahead_window),
            "c_probs": c_probs[0].float().cpu().numpy(),  # (M-1,)
            "slot_routing": None,
            "fsq_codes": None,
        }

    # E44 Arm B (ordered slots: M*4 tokens)
    x = traj.slot_in_proj(z_op_loc) + traj.slot_emb.to(z_op_loc.dtype)
    layer_time_ws = []
    layer_slot_mats = []
    layer_slot0_time = []
    for blk in traj.blocks:
        S = blk.num_slots
        N = M * S
        x_flat = x.reshape(B, N, blk.d_slot)
        h = blk.norm1(x_flat)
        qkv = blk.qkv(h).reshape(B, N, 3, blk.nhead, blk.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (blk.head_dim ** -0.5)
        attn = attn.reshape(B, blk.nhead, M, S, M, S)
        t_idx = torch.arange(M, device=device)
        diff = t_idx[None, :] - t_idx[:, None]
        valid_time = (diff >= 0) & (diff <= blk.max_window)
        rel_idx = diff.clamp(0, blk.max_window)
        s_idx = torch.arange(S, device=device)
        valid_slot = s_idx[None, :] <= s_idx[:, None]
        time_b = blk.rel_time_bias[:, rel_idx].float()
        slot_b = blk.slot_pair_bias.float()
        attn = attn + time_b[None, :, :, None, :, None] + slot_b[None, :, None, :, None, :] + gate_bias[:, None, :, None, :, None]
        valid = valid_time[:, None, :, None] & valid_slot[None, :, None, :]
        attn = attn.masked_fill(~valid[None, None, :, :, :, :], -1e9)
        w_flat = torch.softmax(attn.reshape(B, blk.nhead, N, N), dim=-1).to(v.dtype)
        w_4d = w_flat.reshape(B, blk.nhead, M, S, M, S)[0].float().cpu().numpy()  # (H, M_q, S_q, M_k, S_k)
        # Marginal time attention: average over S_q, sum over S_k -> (H, M_q, M_k)
        layer_time_ws.append(w_4d.sum(axis=-1).mean(axis=2))
        layer_slot0_time.append(w_4d[:, :, 0, :, 0])  # Slot 0 -> Slot 0 only
        # Marginal 4x4 slot routing: mean over (H, M_q), sum over M_k -> (S_q, S_k)
        layer_slot_mats.append(w_4d.sum(axis=3).mean(axis=(0, 1)))

        out = torch.matmul(w_flat, v).transpose(1, 2).reshape(B, N, blk.d_slot)
        x_flat = x_flat + blk.proj(out)
        x_flat = x_flat + blk.ffn(blk.norm2(x_flat))
        x = x_flat.reshape(B, M, S, blk.d_slot)

    delta = traj.slot_out_proj(traj.out_norm(x))
    h_res = z_op_loc + delta
    z_core, code_idx = traj.fsq(h_res[:, :, 0])
    z_out = torch.cat([z_core.unsqueeze(2), h_res[:, :, 1:]], dim=2)
    ref, _ = traj.forward_op_with_aux(z_op_loc)
    assert float((z_out - ref).abs().max().item()) < 1e-4

    return {
        "attn_time": np.stack(layer_time_ws, axis=0),         # (3, 8, M, M)
        "attn_slot0_time": np.stack(layer_slot0_time, axis=0),# (3, 8, M, M)
        "window": int(traj.lookahead_window),
        "c_probs": c_probs[0].float().cpu().numpy(),          # (M-1,)
        "slot_routing": np.stack(layer_slot_mats, axis=0),    # (3, 4, 4)
        "fsq_codes": code_idx[0].cpu().numpy(),               # (M,)
    }


# ---------------------------------------------------------------------------
# 3. Rendering Utilities
# ---------------------------------------------------------------------------


def overlay_heatmap(rgb_uint8: np.ndarray, grid_14: np.ndarray, alpha: float = 0.52) -> np.ndarray:
    """Upsample a (14, 14) attention/attribution map to (224, 224) and alpha-blend on RGB."""
    g = np.asarray(grid_14, dtype=np.float32)
    g = g - g.min()
    mx = float(g.max())
    if mx > 1e-12:
        g = g / mx
    up = cv2.resize(g, (rgb_uint8.shape[1], rgb_uint8.shape[0]), interpolation=cv2.INTER_CUBIC)
    up = np.clip(up, 0.0, 1.0)
    cmap = plt.get_cmap("inferno")(up)[..., :3]  # RGB float [0, 1]
    base = rgb_uint8.astype(np.float32) / 255.0
    # Modulate alpha slightly by heat intensity so cold background stays clear
    w = alpha * (0.25 + 0.75 * up)[..., None]
    blend = (1.0 - w) * base + w * cmap
    return (np.clip(blend, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def compute_lookahead_stats(attn_lhm: np.ndarray, flip_segs: List[int], max_window: int) -> Dict[str, Any]:
    """Given (L, H, M, M) attention weights, compute effective lookahead horizon, self mass,
    offset distribution P(d), and cross-boundary leakage mass before GT gripper flips."""
    M = attn_lhm.shape[-1]
    mean_m = attn_lhm.mean(axis=(0, 1))  # (M, M)
    idx = np.arange(M)
    diff = idx[None, :] - idx[:, None]  # diff[m, j] = j - m
    eff_horizon = (mean_m * np.maximum(diff, 0)).sum(axis=-1)  # (M,)
    self_mass = np.diag(mean_m)

    # Offset distribution P(d = 0..6) on interior segments with full lookahead available
    max_d = 6
    offset_dist = np.zeros(max_d + 1, dtype=np.float64)
    offset_count = np.zeros(max_d + 1, dtype=np.float64)
    for m in range(M):
        if m + max_d >= M:
            continue
        for d in range(max_d + 1):
            offset_dist[d] += mean_m[m, m + d]
            offset_count[d] += 1.0
    offset_prob = (offset_dist / np.maximum(offset_count, 1.0)).tolist()

    # Cross-boundary attention mass: for m in [b-3, b-1], fraction of attention placed on j >= b
    cross_vals = []
    for b in sorted(set(flip_segs)):
        for m in range(max(0, b - 3), min(b, M)):
            if b < M:
                cross_vals.append(float(mean_m[m, b:].sum()))
    cross_leak = float(np.mean(cross_vals)) if cross_vals else float("nan")

    return {
        "mean_attn": mean_m,
        "eff_horizon": eff_horizon,
        "self_mass": self_mass,
        "offset_prob": offset_prob,
        "cross_boundary_mass": cross_leak,
        "mean_eff_horizon": float(eff_horizon[: max(1, M - 4)].mean()),
        "mean_self_mass": float(self_mass[: max(1, M - 4)].mean()),
    }


# ---------------------------------------------------------------------------
# 4. Figure Generators
# ---------------------------------------------------------------------------


def plot_spatial_clip_fig(
    tag: str,
    title: str,
    demo: Dict[str, Any],
    clip_data: Dict[str, Any],
) -> Path:
    M = demo["M"]
    anchors = demo["anchors"]
    n_cols = min(8, M)
    sel_segs = np.linspace(0, M - 1, n_cols, dtype=int)
    # Snap nearest selected segment to each GT gripper flip so transitions are visible
    for fs in demo["flip_segs"]:
        fs_c = max(0, min(M - 1, fs))
        nearest = int(np.argmin(np.abs(sel_segs - fs_c)))
        sel_segs[nearest] = fs_c
    sel_segs = np.unique(sel_segs)
    n_cols = len(sel_segs)

    fig, axes = plt.subplots(6, n_cols, figsize=(2.1 * n_cols, 11.4), dpi=170)
    if n_cols == 1:
        axes = axes[:, None]

    row_labels = [
        "Agentview RGB",
        "Agentview\nCLIP CLS Attn",
        "Agentview\nz_op Grad×Attn",
        "Wrist RGB",
        "Wrist\nCLIP CLS Attn",
        "Wrist\nz_op Grad×Attn",
    ]
    for col, seg in enumerate(sel_segs):
        fr = min(int(anchors[seg]) + 8, demo["T"] - 1)
        is_flip = any(abs(fr - ff) <= 10 for ff in demo["flip_frames"])
        av = demo["av_disp"][fr]
        eh = demo["eh_disp"][fr]
        imgs = [
            av,
            overlay_heatmap(av, clip_data["cls_maps"][fr, 0]),
            overlay_heatmap(av, clip_data["zop_maps"][fr, 0]),
            eh,
            overlay_heatmap(eh, clip_data["cls_maps"][fr, 1]),
            overlay_heatmap(eh, clip_data["zop_maps"][fr, 1]),
        ]
        for r, im in enumerate(imgs):
            ax = axes[r, col]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#e74c3c" if is_flip else "#cccccc")
                sp.set_linewidth(2.2 if is_flip else 0.7)
            if r == 0:
                flip_tag = " [FLIP]" if is_flip else ""
                ax.set_title(f"seg {seg} (t={fr}){flip_tag}", fontsize=8.5, color=("#c0392b" if is_flip else "black"))
            if col == 0:
                ax.set_ylabel(row_labels[r], fontsize=8.5, fontweight="bold")

    fig.suptitle(
        f"Spatial Visual Attention (Frozen CLIP ViT-B/16 CLS vs. Trained Encoder z_op Grad×Attn)\n{title}",
        fontsize=11,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = OUT_DIR / f"fig1_spatial_attn_{tag}.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_local_encoder_fig(
    tag: str,
    title: str,
    demo: Dict[str, Any],
    local_attn: np.ndarray,
) -> Path:
    """local_attn: (M, 6, 8, 36, 36). Tokens 0..3 = b_0..b_3; 4..35 = interleaved (av, eh) for f=0..15."""
    M = local_attn.shape[0]
    # Behavior tokens queries: indices 0..3 -> (M, 6, 8, 4, 36)
    ba = local_attn[:, :, :, :4, :]
    beh_share = ba[:, :, :, :, :4].sum(axis=-1)            # (M, 6, 8, 4)
    av_frames = ba[:, :, :, :, 4::2]                       # (M, 6, 8, 4, 16)
    eh_frames = ba[:, :, :, :, 5::2]                       # (M, 6, 8, 4, 16)
    av_share = av_frames.sum(axis=-1)
    eh_share = eh_frames.sum(axis=-1)

    fig = plt.figure(figsize=(15.5, 4.7), dpi=170)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.35, 1.3], wspace=0.28)

    # Panel A: Layer-by-layer camera share averaged across M, heads, 4 behavior tokens
    ax0 = fig.add_subplot(gs[0])
    layers = np.arange(1, 7)
    av_l = av_share.mean(axis=(0, 2, 3)) * 100.0
    eh_l = eh_share.mean(axis=(0, 2, 3)) * 100.0
    bh_l = beh_share.mean(axis=(0, 2, 3)) * 100.0
    ax0.bar(layers, av_l, label="Agentview (16f)", color="#2980b9")
    ax0.bar(layers, eh_l, bottom=av_l, label="Wrist / Eye-in-Hand (16f)", color="#e67e22")
    ax0.bar(layers, bh_l, bottom=av_l + eh_l, label="Behavior Tokens (b0..b3)", color="#95a5a6")
    for i, lv in enumerate(layers):
        ax0.text(lv, av_l[i] / 2, f"{av_l[i]:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax0.text(lv, av_l[i] + eh_l[i] / 2, f"{eh_l[i]:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax0.set_xticks(layers)
    ax0.set_xticklabels([f"L{i}" for i in layers])
    ax0.set_ylim(0, 122)
    ax0.set_ylabel("Attention Weight Share (%)")
    ax0.set_title("A. LocalBehaviorEncoder Modality Share (L1–L6)")
    ax0.legend(frameon=False, fontsize=7.6, loc="upper center", ncol=1)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel B: Final Layer (L6) 4 tokens × 16 frames temporal profile (Agentview top, Wrist bottom)
    ax1 = fig.add_subplot(gs[1])
    l6_av = av_frames[:, -1].mean(axis=(0, 1))  # (4, 16)
    l6_eh = eh_frames[:, -1].mean(axis=(0, 1))  # (4, 16)
    comb = np.vstack([l6_av, l6_eh])            # (8, 16)
    im = ax1.imshow(comb * 100.0, aspect="auto", cmap="viridis")
    ax1.axhline(3.5, color="white", linewidth=2.0)
    ax1.set_yticks(np.arange(8))
    ax1.set_yticklabels([f"b{k} -> Agentview" for k in range(4)] + [f"b{k} -> Wrist" for k in range(4)], fontsize=8)
    ax1.set_xticks(np.arange(0, 16, 2))
    ax1.set_xticklabels([f"+{t}" for t in range(0, 16, 2)], fontsize=8)
    ax1.set_xlabel("Frame Offset Inside 16-Frame Clip")
    ax1.set_title("B. Layer-6 Token-to-Frame Attention (%)")
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("% weight", fontsize=8)

    # Panel C: Per-segment Wrist-Camera Attention Ratio over the full video
    ax2 = fig.add_subplot(gs[2])
    segs = np.arange(M)
    # Exclude padded last segment if very short
    eh_seg_tok = eh_share[:, -1].mean(axis=1)  # (M, 4)
    av_seg_tok = av_share[:, -1].mean(axis=1)  # (M, 4)
    wrist_ratio = eh_seg_tok / np.maximum(eh_seg_tok + av_seg_tok, 1e-6) * 100.0
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    for k in range(4):
        ax2.plot(segs, wrist_ratio[:, k], marker="o", ms=3.5, lw=1.6, color=colors[k], label=f"Token b{k}")
    for fs in demo["flip_segs"]:
        ax2.axvline(fs, color="#e74c3c", linestyle="--", lw=1.2, alpha=0.85)
    ax2.set_xlabel("Video Segment Index m (stride=16)")
    ax2.set_ylabel("Wrist / (Wrist + Agentview) Share (%)")
    ax2.set_title("C. Layer-6 Wrist Camera Reliance Along Video (red = gripper flip)")
    ax2.set_ylim(0, 100)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=7.8, ncol=2, loc="best")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(f"LocalBehaviorEncoder (Rel-Reuse-v2) Internal Attention — {title}", fontsize=11, fontweight="bold", y=1.02)
    out_path = OUT_DIR / f"fig2_local_attn_{tag}.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_traj_comparison_fig(
    tag: str,
    title: str,
    demo: Dict[str, Any],
    traj_results: Dict[str, Dict[str, Any]],
) -> Path:
    """Hero comparison of Whole-Video Anti-Causal Trajectory Attention across all 5 encoders."""
    M = demo["M"]
    anchors = demo["anchors"]
    flip_segs = demo["flip_segs"]
    armA = traj_results["E44 Arm A (bgate)"]
    armB = traj_results["E44 Arm B (ordered)"]

    fig = plt.figure(figsize=(18.5, 13.8), dpi=170)
    gs = gridspec.GridSpec(4, 1, height_ratios=[1.05, 1.05, 2.05, 1.65], hspace=0.34)

    # Row 0: Aligned RGB Filmstrip (up to 12 evenly spaced segments)
    n_film = min(12, M)
    film_segs = np.linspace(0, M - 1, n_film, dtype=int)
    for fs in flip_segs:
        fs_c = max(0, min(M - 1, fs))
        film_segs[int(np.argmin(np.abs(film_segs - fs_c)))] = fs_c
    film_segs = np.unique(film_segs)
    gs0 = gridspec.GridSpecFromSubplotSpec(1, len(film_segs), subplot_spec=gs[0], wspace=0.05)
    for idx_c, seg in enumerate(film_segs):
        ax = fig.add_subplot(gs0[idx_c])
        fr = min(int(anchors[seg]) + 8, demo["T"] - 1)
        ax.imshow(demo["av_disp"][fr])
        ax.set_xticks([])
        ax.set_yticks([])
        is_f = any(abs(seg - fs) == 0 for fs in flip_segs)
        for sp in ax.spines.values():
            sp.set_edgecolor("#e74c3c" if is_f else "#cccccc")
            sp.set_linewidth(2.3 if is_f else 0.7)
        ax.set_title(f"m={seg}" + ("*" if is_f else ""), fontsize=8, color=("#c0392b" if is_f else "black"))

    # Row 1: Timeline — Left: E44 Arm A Boundary Score (1 - c_t) & Gripper; Right: Effective Lookahead Horizon E[j-m]
    gs1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.22)
    ax_tl = fig.add_subplot(gs1[0])
    t_seg = np.arange(M - 1) + 0.5
    b_score_A = 1.0 - armA["c_probs"]
    b_score_B = 1.0 - armB["c_probs"]
    ax_tl.plot(t_seg, b_score_A, "-o", ms=4, lw=2.0, color="#1b4f72", label="Arm A Boundary Score (1 - c_t)")
    ax_tl.plot(t_seg, b_score_B, "--s", ms=3.5, lw=1.4, color="#5dade2", label="Arm B Boundary Score (1 - c_t)")
    for fs in flip_segs:
        ax_tl.axvline(fs, color="#e74c3c", linestyle="--", lw=1.5, alpha=0.85, label="GT Gripper Flip" if fs == flip_segs[0] else None)
    ax_tl.set_xlim(-0.3, M - 0.7)
    ax_tl.set_ylim(-0.05, 1.08)
    ax_tl.set_xlabel("Segment Transition m -> m+1")
    ax_tl.set_ylabel("Boundary Score (1 - c_t)")
    ax_tl.set_title("A. Learned Self-Supervised Boundary Gate vs. Gripper Transitions")
    ax_tl.grid(True, linestyle="--", alpha=0.35)
    ax_tl.legend(frameon=False, fontsize=8, loc="upper right")
    ax_tl.spines["top"].set_visible(False)
    ax_tl.spines["right"].set_visible(False)

    ax_hz = fig.add_subplot(gs1[1])
    model_colors = {
        "E42 v1 (W=4)": "#5499c7",
        "E42 v3 (W=6)": "#2471a3",
        "E43-Ctrl-SingleVidCI (W=6)": "#8e44ad",
        "E44 Arm A (bgate)": "#1e8449",
        "E44 Arm B (ordered)": "#e67e22",
    }
    segs = np.arange(M)
    for mname, res in traj_results.items():
        st = compute_lookahead_stats(res["attn_time"], flip_segs, res["window"])
        ax_hz.plot(segs, st["eff_horizon"], "-o", ms=3.2, lw=1.8, color=model_colors[mname], label=f"{mname} (avg={st['mean_eff_horizon']:.2f})")
    for fs in flip_segs:
        ax_hz.axvline(fs, color="#e74c3c", linestyle="--", lw=1.3, alpha=0.8)
    ax_hz.set_xlim(-0.3, M - 0.7)
    ax_hz.set_xlabel("Query Segment Index m")
    ax_hz.set_ylabel("Effective Lookahead E[j - m] (segments)")
    ax_hz.set_title("B. Effective Future Lookahead Horizon Along Episode")
    ax_hz.grid(True, linestyle="--", alpha=0.35)
    ax_hz.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax_hz.spines["top"].set_visible(False)
    ax_hz.spines["right"].set_visible(False)

    # Row 2: 5 side-by-side M x M mean trajectory attention heatmaps
    gs2 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[2], wspace=0.18)
    for i, (mname, res) in enumerate(traj_results.items()):
        ax = fig.add_subplot(gs2[i])
        st = compute_lookahead_stats(res["attn_time"], flip_segs, res["window"])
        mat = st["mean_attn"]
        im = ax.imshow(mat, cmap="magma", vmin=0.0, vmax=max(0.65, float(mat.max())), aspect="equal")
        for fs in flip_segs:
            ax.axvline(fs - 0.5, color="#00e5ff", linestyle="--", lw=1.0, alpha=0.9)
            ax.axhline(fs - 0.5, color="#00e5ff", linestyle="--", lw=1.0, alpha=0.9)
        ax.set_title(
            f"{mname}\nE[d]={st['mean_eff_horizon']:.2f} | self={st['mean_self_mass']*100:.0f}% | xBnd={st['cross_boundary_mass']*100:.0f}%",
            fontsize=8.3,
            fontweight="bold",
        )
        ax.set_xlabel("Key Future Segment j", fontsize=8)
        if i == 0:
            ax.set_ylabel("Query Segment m", fontsize=8)
        ticks = np.arange(0, M, max(1, M // 6))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=7.5)
        if i == 4:
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Attn Weight", fontsize=7.5)

    # Row 3: Per-layer breakdown (L1/L2/L3 for E42 v3 vs E44 Arm A) + Arm B Slot-0 Attention & 4x4 Slot Routing + FSQ codes
    gs3 = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=gs[3], wspace=0.42)
    for li in range(3):
        ax = fig.add_subplot(gs3[li])
        # Show side-by-side layer difference: Arm A - E42 v3 (blue = Arm A suppresses, red = Arm A boosts)
        w_a = armA["attn_time"][li].mean(axis=0)
        w_v3 = traj_results["E42 v3 (W=6)"]["attn_time"][li].mean(axis=0)
        diff_m = w_a - w_v3
        lim = max(0.25, float(np.abs(diff_m).max()))
        im = ax.imshow(diff_m, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="equal")
        for fs in flip_segs:
            ax.axvline(fs - 0.5, color="black", linestyle="--", lw=0.9, alpha=0.8)
            ax.axhline(fs - 0.5, color="black", linestyle="--", lw=0.9, alpha=0.8)
        ax.set_title(f"Layer {li+1}: Arm A − E42 v3\n(blue=gated off, red=local boost)", fontsize=8.0)
        ax.set_xlabel("Key j", fontsize=7.5)
        if li == 0:
            ax.set_ylabel("Query m", fontsize=7.5)
        ticks = np.arange(0, M, max(1, M // 6))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=7.5)
        if li == 2:
            cbar3 = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar3.ax.tick_params(labelsize=7.2)

    # Panel 3.3: Arm B 4x4 Slot-to-Slot Routing Matrix (mean across 3 layers)
    ax_sl = fig.add_subplot(gs3[3])
    smat = armB["slot_routing"].mean(axis=0) * 100.0  # (4, 4)
    im_s = ax_sl.imshow(smat, cmap="Blues", vmin=0.0, vmax=100.0)
    for r in range(4):
        for c in range(4):
            val = smat[r, c]
            ax_sl.text(c, r, f"{val:.1f}%", ha="center", va="center", color=("white" if val > 55 else "black"), fontsize=8, fontweight="bold")
    ax_sl.set_xticks(range(4))
    ax_sl.set_yticks(range(4))
    ax_sl.set_xticklabels(["S0(FSQ)", "S1", "S2", "S3"], fontsize=8)
    ax_sl.set_yticklabels(["S0(FSQ)", "S1", "S2", "S3"], fontsize=8)
    ax_sl.set_xlabel("Key Slot")
    ax_sl.set_ylabel("Query Slot")
    ax_sl.set_title("Arm B: 4×4 Causal Slot Routing\n(Slot 0 isolated from S1–S3)", fontsize=8.0)

    # Panel 3.4: Arm B Slot-0 FSQ Discrete Code Trajectory along the episode
    ax_fsq = fig.add_subplot(gs3[4])
    codes = armB["fsq_codes"]
    uniq = sorted(set(codes.tolist()))
    rank_map = {c: i for i, c in enumerate(uniq)}
    y_c = [rank_map[c] for c in codes]
    ax_fsq.step(np.arange(M), y_c, where="mid", lw=2.0, color="#2e86c1")
    ax_fsq.scatter(np.arange(M), y_c, c=y_c, cmap="tab20", s=38, edgecolors="black", lw=0.5, zorder=3)
    for fs in flip_segs:
        ax_fsq.axvline(fs, color="#e74c3c", linestyle="--", lw=1.2, alpha=0.85)
    ax_fsq.set_yticks(range(len(uniq)))
    ax_fsq.set_yticklabels([f"#{c}" for c in uniq], fontsize=7)
    ax_fsq.set_xlabel("Segment m", fontsize=8)
    ax_fsq.set_title(f"Arm B FSQ Codes ({len(uniq)} unique / M={M})", fontsize=8.0)
    ax_fsq.grid(True, linestyle="--", alpha=0.35)
    ax_fsq.spines["top"].set_visible(False)
    ax_fsq.spines["right"].set_visible(False)

    fig.suptitle(
        f"Whole-Video Trajectory Attention Comparison (Cyan/Red Dashed = GT Gripper Flips)\n{title}",
        fontsize=12,
        fontweight="bold",
        y=0.992,
    )
    out_path = OUT_DIR / f"fig3_traj_attn_{tag}.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_aggregate_summary(agg_data: Dict[str, Any]) -> Path:
    """Aggregate attention profiles across all 20 official LIBERO test tasks (10 Combo + 10 Chain)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=170)

    model_colors = {
        "E42 v1 (W=4)": "#5499c7",
        "E42 v3 (W=6)": "#2471a3",
        "E43-Ctrl-SingleVidCI (W=6)": "#8e44ad",
        "E44 Arm A (bgate)": "#1e8449",
        "E44 Arm B (ordered)": "#e67e22",
    }

    # Panel A: Mean lookahead offset distribution P(d = 0..6)
    ax = axes[0, 0]
    ds = np.arange(7)
    for mname, d in agg_data["models"].items():
        probs = np.array(d["offset_prob"]) * 100.0
        ax.plot(ds, probs, "-o", ms=5, lw=2.0, color=model_colors[mname], label=mname)
    ax.set_xticks(ds)
    ax.set_xticklabels([f"d=+{k}" for k in ds])
    ax.set_xlabel("Future Lookahead Offset d = j − m (segments)")
    ax.set_ylabel("Mean Attention Weight (%)")
    ax.set_title("A. Mean Lookahead Weight Distribution (20 LIBERO Test Videos)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Cross-boundary leakage mass vs Effective Lookahead Horizon (Combo vs Chain)
    ax = axes[0, 1]
    names = list(agg_data["models"].keys())
    x = np.arange(len(names))
    w = 0.34
    cb_combo = [agg_data["models"][k]["cross_boundary_combo"] * 100.0 for k in names]
    cb_chain = [agg_data["models"][k]["cross_boundary_chain"] * 100.0 for k in names]
    b1 = ax.bar(x - w / 2, cb_combo, w, label="Combination (10 tasks)", color="#2980b9")
    b2 = ax.bar(x + w / 2, cb_chain, w, label="Goal Chain (10 tasks)", color="#e67e22")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7.8)
    ax.set_ylim(0, 75)
    ax.set_ylabel("Attention Crossing GT Gripper Flip (%)")
    ax.set_title("B. Pre-Boundary Attention Crossing Gripper Contact Flips")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: LocalBehaviorEncoder Modality Share across 4 tokens (Layer 6, 20 videos)
    ax = axes[1, 0]
    toks = np.arange(4)
    av_t = np.array(agg_data["local_l6_av_per_tok"]) * 100.0
    eh_t = np.array(agg_data["local_l6_eh_per_tok"]) * 100.0
    bh_t = np.array(agg_data["local_l6_bh_per_tok"]) * 100.0
    ax.bar(toks, av_t, label="Agentview (16f)", color="#2980b9")
    ax.bar(toks, eh_t, bottom=av_t, label="Wrist / Eye-in-Hand (16f)", color="#e67e22")
    ax.bar(toks, bh_t, bottom=av_t + eh_t, label="Behavior Tokens (b0..b3)", color="#95a5a6")
    for i in range(4):
        ax.text(i, av_t[i] / 2, f"{av_t[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(i, av_t[i] + eh_t[i] / 2, f"{eh_t[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.set_xticks(toks)
    ax.set_xticklabels([f"Behavior Token b{i}" for i in range(4)], fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Layer-6 Attention Weight Share (%)")
    ax.set_title("C. LocalBehaviorEncoder Token Specialization (20 Videos)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Arm B Mean 4x4 Slot Routing Matrix across 20 videos
    ax = axes[1, 1]
    smat = np.array(agg_data["armB_slot_routing"]) * 100.0
    im = ax.imshow(smat, cmap="Blues", vmin=0.0, vmax=100.0)
    for r in range(4):
        for c in range(4):
            val = smat[r, c]
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color=("white" if val > 55 else "black"), fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(["Slot 0 (FSQ)", "Slot 1", "Slot 2", "Slot 3"], fontsize=8.5)
    ax.set_yticklabels(["Slot 0 (FSQ)", "Slot 1", "Slot 2", "Slot 3"], fontsize=8.5)
    ax.set_xlabel("Key Operator Slot")
    ax.set_ylabel("Query Operator Slot")
    ax.set_title("D. E44 Arm B Mean 4×4 Causal Slot Routing (20 Videos)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% weight")

    fig.suptitle("Aggregate Encoder Attention Statistics Across All 20 Official LIBERO Test Tasks", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = OUT_DIR / "fig4_aggregate_encoder_attention.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_attention_video(
    tag: str,
    title: str,
    demo: Dict[str, Any],
    clip_data: Dict[str, Any],
    traj_results: Dict[str, Dict[str, Any]],
    fps: int = 10,
    frame_step: int = 2,
) -> Path:
    """Render synced MP4 showing RGB + spatial heatmaps + real-time trajectory lookahead bars."""
    T = demo["T"]
    M = demo["M"]
    flip_segs = demo["flip_segs"]

    w_v3 = traj_results["E42 v3 (W=6)"]["attn_time"].mean(axis=(0, 1))
    w_ci = traj_results["E43-Ctrl-SingleVidCI (W=6)"]["attn_time"].mean(axis=(0, 1))
    w_a = traj_results["E44 Arm A (bgate)"]["attn_time"].mean(axis=(0, 1))
    b_a = 1.0 - traj_results["E44 Arm A (bgate)"]["c_probs"]

    frames_out = []
    fig = plt.figure(figsize=(11.2, 6.8), dpi=100)
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.05, 1.0], hspace=0.32, wspace=0.14)

    for fr in range(0, T, frame_step):
        fig.clf()
        seg = min(int(fr // BEHAVIOR_STRIDE), M - 1)
        av = demo["av_disp"][fr]
        eh = demo["eh_disp"][fr]

        top_panels = [
            (av, f"Agentview RGB (t={fr}/{T-1})"),
            (overlay_heatmap(av, clip_data["zop_maps"][fr, 0]), "Agentview + z_op Grad×Attn"),
            (eh, f"Wrist RGB (seg m={seg}/{M-1})"),
            (overlay_heatmap(eh, clip_data["zop_maps"][fr, 1]), "Wrist + z_op Grad×Attn"),
        ]
        for ci, (img, lbl) in enumerate(top_panels):
            ax = fig.add_subplot(gs[0, ci])
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(lbl, fontsize=8.5, fontweight="bold")

        # Bottom left (cols 0..1): Future Lookahead Attention from current segment m
        ax_l = fig.add_subplot(gs[1, :2])
        js = np.arange(seg, min(M, seg + 7))
        bw = 0.26
        ax_l.bar(js - bw, w_v3[seg, js] * 100.0, bw, label="E42 v3 (W=6)", color="#2471a3")
        ax_l.bar(js, w_ci[seg, js] * 100.0, bw, label="E43-Ctrl-SingleVidCI", color="#8e44ad")
        ax_l.bar(js + bw, w_a[seg, js] * 100.0, bw, label="E44 Arm A (bgate)", color="#1e8449")
        for fs in flip_segs:
            if seg <= fs <= min(M - 1, seg + 6):
                ax_l.axvline(fs - 0.5, color="#e74c3c", linestyle="--", lw=1.4)
        ax_l.set_xticks(js)
        ax_l.set_xticklabels([f"m+{j-seg}\n(s{j})" for j in js], fontsize=8)
        ax_l.set_ylim(0, 100)
        ax_l.set_ylabel("Attention Weight (%)")
        ax_l.set_title(f"Future Lookahead Attention from Current Segment m={seg}", fontsize=9, fontweight="bold")
        ax_l.legend(frameon=False, fontsize=7.8, loc="upper right")
        ax_l.grid(axis="y", linestyle="--", alpha=0.35)
        ax_l.spines["top"].set_visible(False)
        ax_l.spines["right"].set_visible(False)

        # Bottom right (cols 2..3): Arm A Boundary Score (1 - c_t) + Current Playhead
        ax_r = fig.add_subplot(gs[1, 2:])
        t_tr = np.arange(M - 1) + 0.5
        ax_r.plot(t_tr, b_a, "-o", ms=4, lw=2.0, color="#1b4f72", label="Arm A Boundary Score (1 - c_t)")
        for fs in flip_segs:
            ax_r.axvline(fs, color="#e74c3c", linestyle="--", lw=1.3, alpha=0.8, label="GT Gripper Flip" if fs == flip_segs[0] else None)
        ax_r.axvline(fr / float(BEHAVIOR_STRIDE), color="#f39c12", lw=2.5, label="Current Video Time")
        ax_r.set_xlim(-0.3, M - 0.7)
        ax_r.set_ylim(-0.05, 1.08)
        ax_r.set_xlabel("Segment Index m")
        ax_r.set_ylabel("Boundary Score (1 - c_t)")
        ax_r.set_title("Arm A Self-Supervised Boundary Gate & Playhead", fontsize=9, fontweight="bold")
        ax_r.legend(frameon=False, fontsize=7.5, loc="upper right")
        ax_r.grid(True, linestyle="--", alpha=0.35)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(False)

        fig.suptitle(title, fontsize=10.5, fontweight="bold", y=0.985)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()
        # Ensure even height/width for libx264 compatibility
        h_b, w_b = buf.shape[:2]
        buf = buf[: h_b - (h_b % 2), : w_b - (w_b % 2)]
        frames_out.append(buf)

    plt.close(fig)
    out_mp4 = OUT_DIR / f"video_attn_{tag}.mp4"
    imageio.mimsave(out_mp4, frames_out, fps=fps, macro_block_size=1)
    return out_mp4


# ---------------------------------------------------------------------------
# 5. Main Execution
# ---------------------------------------------------------------------------


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[AttnVis] Running on {device} -> {OUT_DIR}")

    visual_enc = BPPVisualEncoder().to(device).eval()

    encoders: Dict[str, Tuple[str, nn.Module]] = {}
    for name, (kind, ckpt_p) in CKPTS.items():
        if kind == "e42":
            enc = load_e42_wholevid_encoder(ckpt_p, device=device)
        elif kind == "e43":
            enc = load_e43_wholevid_encoder(ckpt_p, device=device)
        else:
            enc = load_e44_encoder(ckpt_p, device=device)
        encoders[name] = (kind, enc)
        print(f"  Loaded {name}: {ckpt_p.name}")

    # Shared frozen Rel-Reuse-v2 local encoder (identical across E42 v3, E43-Ctrl-SingleVidCI, E44 A/B)
    shared_local_enc = encoders["E44 Arm A (bgate)"][1].local_encoder

    metrics_out: Dict[str, Any] = {"featured_videos": {}, "aggregate_20_tasks": {}}

    # 1. Featured 4 videos: full spatial + local + trajectory + 2 MP4 animations
    video_tags_for_mp4 = {"combo_plate_stove", "chain_bowl_creamcheese"}
    for tag, title, hdf5_p, dkey in FEATURED_VIDEOS:
        print(f"\n[AttnVis] Processing featured video: {tag} ({hdf5_p.name})")
        demo = load_libero_demo(hdf5_p, dkey)
        clip_data = extract_clip_features_and_spatial_maps(visual_enc, shared_local_enc, demo, device)
        b_loc_shared, local_attn = extract_local_encoder_attention(shared_local_enc, clip_data["clips"], clip_data["clip_pad"])

        traj_results: Dict[str, Dict[str, Any]] = {}
        vid_stats: Dict[str, Any] = {"T": demo["T"], "M": demo["M"], "flip_frames": demo["flip_frames"], "flip_segs": demo["flip_segs"], "models": {}}
        for mname, (kind, enc) in encoders.items():
            with torch.no_grad():
                b_loc_m = enc.local_encoder(clip_data["clips"], clip_pad_mask=clip_data["clip_pad"])
            res = extract_traj_attention(kind, enc, b_loc_m)
            traj_results[mname] = res
            st = compute_lookahead_stats(res["attn_time"], demo["flip_segs"], res["window"])
            vid_stats["models"][mname] = {
                "mean_eff_horizon": round(st["mean_eff_horizon"], 3),
                "mean_self_mass": round(st["mean_self_mass"], 4),
                "cross_boundary_mass": round(st["cross_boundary_mass"], 4) if not math.isnan(st["cross_boundary_mass"]) else None,
            }
            if res["c_probs"] is not None:
                vid_stats["models"][mname]["c_mean"] = round(float(res["c_probs"].mean()), 4)
            if res["fsq_codes"] is not None:
                vid_stats["models"][mname]["unique_fsq_codes"] = int(len(set(res["fsq_codes"].tolist())))

        p1 = plot_spatial_clip_fig(tag, title, demo, clip_data)
        p2 = plot_local_encoder_fig(tag, title, demo, local_attn)
        p3 = plot_traj_comparison_fig(tag, title, demo, traj_results)
        print(f"  Saved {p1.name}, {p2.name}, {p3.name}")

        if tag in video_tags_for_mp4:
            mp4_target = OUT_DIR / f"video_attn_{tag}.mp4"
            if not mp4_target.is_file():
                p4 = render_attention_video(tag, title, demo, clip_data, traj_results, fps=10, frame_step=2)
                print(f"  Saved MP4: {p4.name}")
            else:
                print(f"  Kept existing MP4: {mp4_target.name}")

        metrics_out["featured_videos"][tag] = vid_stats

    # 2. Aggregate quantitative attention stats over all 20 official test tasks (10 Combo + 10 Chain)
    print("\n[AttnVis] Aggregating exact attention metrics across all 20 official test tasks...")
    all_tasks = [("combo", p) for p in sorted(COMBO_DIR.glob("*.hdf5"))] + [("chain", p) for p in sorted(CHAIN_DIR.glob("*.hdf5"))]

    agg_offsets = {k: [] for k in CKPTS}
    agg_cb_combo = {k: [] for k in CKPTS}
    agg_cb_chain = {k: [] for k in CKPTS}
    agg_eh_combo = {k: [] for k in CKPTS}
    agg_eh_chain = {k: [] for k in CKPTS}
    agg_self = {k: [] for k in CKPTS}
    local_av_list, local_eh_list, local_bh_list = [], [], []
    slot_mats = []

    for bench, hdf5_p in all_tasks:
        demo = load_libero_demo(hdf5_p, "demo_0")
        T = demo["T"]
        anchors = demo["anchors"]
        M = demo["M"]
        with torch.no_grad():
            av_f = visual_enc.encode_camera_preprocessed("agentview_rgb", demo["av_norm"].to(device))
            eh_f = visual_enc.encode_camera_preprocessed("eye_in_hand_rgb", demo["eh_norm"].to(device))
            feats = torch.stack([av_f, eh_f], dim=1)
            clips = torch.zeros((M, LOCAL_WINDOW_LEN, 2, 768), dtype=torch.float32, device=device)
            clip_pad = torch.zeros((M, LOCAL_WINDOW_LEN), dtype=torch.bool, device=device)
            for m, t0 in enumerate(anchors):
                t1 = min(int(t0) + LOCAL_WINDOW_LEN, T)
                Lv = t1 - int(t0)
                clips[m, :Lv] = feats[t0:t1]
                if Lv < LOCAL_WINDOW_LEN:
                    clip_pad[m, Lv:] = True

        _, l_attn = extract_local_encoder_attention(shared_local_enc, clips, clip_pad)
        ba = l_attn[:, -1, :, :4, :]  # Layer 6: (M, 8, 4, 36)
        local_bh_list.append(ba[:, :, :, :4].sum(axis=-1).mean(axis=(0, 1)))
        local_av_list.append(ba[:, :, :, 4::2].sum(axis=-1).mean(axis=(0, 1)))
        local_eh_list.append(ba[:, :, :, 5::2].sum(axis=-1).mean(axis=(0, 1)))

        for mname, (kind, enc) in encoders.items():
            with torch.no_grad():
                b_loc_m = enc.local_encoder(clips, clip_pad_mask=clip_pad)
            res = extract_traj_attention(kind, enc, b_loc_m)
            st = compute_lookahead_stats(res["attn_time"], demo["flip_segs"], res["window"])
            agg_offsets[mname].append(st["offset_prob"])
            agg_self[mname].append(st["mean_self_mass"])
            if not math.isnan(st["cross_boundary_mass"]):
                if bench == "combo":
                    agg_cb_combo[mname].append(st["cross_boundary_mass"])
                    agg_eh_combo[mname].append(st["mean_eff_horizon"])
                else:
                    agg_cb_chain[mname].append(st["cross_boundary_mass"])
                    agg_eh_chain[mname].append(st["mean_eff_horizon"])
            if res["slot_routing"] is not None:
                slot_mats.append(res["slot_routing"].mean(axis=0))

    agg_summary = {
        "models": {},
        "local_l6_av_per_tok": np.mean(local_av_list, axis=0).tolist(),
        "local_l6_eh_per_tok": np.mean(local_eh_list, axis=0).tolist(),
        "local_l6_bh_per_tok": np.mean(local_bh_list, axis=0).tolist(),
        "armB_slot_routing": np.mean(slot_mats, axis=0).tolist(),
    }
    print("\n=== AGGREGATE ATTENTION METRICS (20 OFFICIAL TEST TASKS) ===")
    for mname in CKPTS:
        rec = {
            "offset_prob": np.mean(agg_offsets[mname], axis=0).tolist(),
            "mean_self_mass": float(np.mean(agg_self[mname])),
            "eff_horizon_combo": float(np.mean(agg_eh_combo[mname])),
            "eff_horizon_chain": float(np.mean(agg_eh_chain[mname])),
            "cross_boundary_combo": float(np.mean(agg_cb_combo[mname])),
            "cross_boundary_chain": float(np.mean(agg_cb_chain[mname])),
        }
        agg_summary["models"][mname] = rec
        print(
            f"  {mname:<28} | self={rec['mean_self_mass']*100:5.1f}% | "
            f"E[d] Combo={rec['eff_horizon_combo']:.2f} Chain={rec['eff_horizon_chain']:.2f} | "
            f"CrossBnd Combo={rec['cross_boundary_combo']*100:5.1f}% Chain={rec['cross_boundary_chain']*100:5.1f}%"
        )

    metrics_out["aggregate_20_tasks"] = agg_summary
    p_agg = plot_aggregate_summary(agg_summary)
    (OUT_DIR / "attn_vis_metrics.json").write_text(json.dumps(metrics_out, indent=2))
    print(f"\nSaved {p_agg.name} and attn_vis_metrics.json in {OUT_DIR}")


if __name__ == "__main__":
    main()
