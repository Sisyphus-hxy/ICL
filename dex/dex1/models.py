"""Phase 1 & Phase 2 Models for DEX1: Multi-View Dexterous Behavior Representation.

Implements:
  1. `DEXBehaviorEncoder`:
       - Shared frozen visual backbone inputs (CLS + 4x4 spatial patches per view)
       - Learnable Spatial Patch Attention Tokenizer (preserves spatial geometry, not CLS-only)
       - View Identity Embedding (`front`, `wrist_left`, `wrist_right`)
       - Per-View Local Temporal Transformer Encoder
       - Configurable Multi-View Fusion:
           * `main_only`: Main View (`front`) only
           * `late_fusion`: Independent per-view temporal encoding -> Late view fusion (no cross-view attn)
           * `cross_attn`: Synchronized Frame-Level Cross-View Attention + Spatiotemporal Fusion
       - Behavior Queries (`K=4`) Decoder producing Dual-Rank representation `z = [z_op, z_res]`
  2. `MultiViewSpatialDynamicsPredictor`:
       - Factorized FiLM-conditioned forward predictor predicting 4-segment multi-view
         global CLS + 2x2 spatial quadrant visual state changes `delta_v_seg`
  3. `DEXCrossDemoReuseModule`:
       - Faithful adaptation of E19 G2 ControlledReuseModule:
         strictly cross-episode donor routing on `z_op`, load-balancing entropy,
         self + soft-reuse + top-1 straight-through reuse dynamics prediction,
         displacement equivariance, and VICReg anti-collapse.
  4. `DEXPretrainModel`:
       - Unified model covering all 5 Phase 3 controlled ablations:
         (1) main_only, (2) late_fusion, (3) xattn_compact, (4) xattn_noreuse, (5) xattn_preserve_res.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import (
    DINO_DIM,
    EMBED_DIM,
    NUM_BEHAVIOR_QUERIES,
    NUM_HEADS,
    NUM_SPATIAL_PATCHES,
    NUM_SPATIAL_QUERIES,
    NUM_VIEWS,
    OP_DIM,
    WINDOW_LEN,
)


def _off_diag_mask(n: int, device: torch.device) -> torch.Tensor:
    return ~torch.eye(n, device=device, dtype=torch.bool)


def pairwise_cosine_sim(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xn = F.normalize(x.float(), dim=-1, eps=eps)
    return xn @ xn.T


def compute_vicreg_loss(
    z: torch.Tensor,
    *,
    std_target: float = 0.70,
    cov_weight: float = 1.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale-invariant variance floor + correlation-matrix whitening (strictly prevents rank collapse!).

    Using the normalized correlation matrix `R = corr(x)` instead of raw covariance ensures
    off-diagonal decorrelation has unit scale even early in training when `std << std_target`,
    preventing `var_loss` from acting as rank-1 power iteration.
    """
    B = z.shape[0]
    x = z.float().reshape(B, -1)
    D = x.shape[1]
    if D > 512:
        n_grp = D // 512
        xg = x[:, : n_grp * 512].reshape(B, n_grp, 512)
        xg = xg - xg.mean(dim=0, keepdim=True)
        std = torch.sqrt(xg.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(std_target - std).mean()
        xu = xg / std.unsqueeze(0)
        eye = torch.eye(512, device=x.device, dtype=torch.bool)
        corr_losses = []
        for g in range(n_grp):
            r = (xu[:, g].T @ xu[:, g]) / max(B - 1, 1)
            corr_losses.append(r[~eye].square().mean())
        cov_loss = torch.stack(corr_losses).mean()
    else:
        xc = x - x.mean(dim=0, keepdim=True)
        std = torch.sqrt(xc.var(dim=0, unbiased=False) + eps)
        var_loss = F.relu(std_target - std).mean()
        xu = xc / std.unsqueeze(0)
        r = (xu.T @ xu) / max(B - 1, 1)
        eye = torch.eye(D, device=x.device, dtype=torch.bool)
        cov_loss = r[~eye].square().mean()
    return 0.25 * var_loss + cov_weight * cov_loss, var_loss.detach(), cov_loss.detach()


def compute_displacement_equivariance_loss(
    z_target: torch.Tensor,
    u_canon: torch.Tensor,
    *,
    norm_weight: float = 0.25,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """E16/E19 self-supervised displacement equivariance loss (ZERO GT actions)."""
    B = z_target.shape[0]
    M = B // 2
    if M < 4:
        zero = z_target.sum() * 0.0
        return zero, {"equiv_dir": zero.detach(), "equiv_scale": zero.detach()}

    z = z_target[: 2 * M].float().reshape(M, 2, -1)
    u = u_canon[: 2 * M].float().detach().reshape(M, 2, -1)
    dz = z[:, 1] - z[:, 0]
    du = u[:, 1] - u[:, 0]

    with torch.no_grad():
        du_norm = torch.linalg.norm(du, dim=-1)
        thresh = du_norm.median() * 0.25
        active = du_norm > thresh.clamp_min(1e-4)
        S_du = pairwise_cosine_sim(du)

    S_dz = pairwise_cosine_sim(dz)
    off = _off_diag_mask(M, z.device)
    valid = off & active[:, None] & active[None, :]
    if int(valid.sum().item()) > 0:
        dir_loss = F.mse_loss(S_dz[valid], S_du[valid])
    else:
        dir_loss = F.mse_loss(S_dz[off], S_du[off])

    dz_norm = torch.linalg.norm(dz, dim=-1)
    dz_rel = dz_norm / dz_norm.mean().clamp_min(eps)
    du_rel = du_norm / du_norm.mean().clamp_min(eps)
    scale_loss = F.mse_loss(dz_rel, du_rel)
    total = dir_loss + float(norm_weight) * scale_loss
    return total, {"equiv_dir": dir_loss.detach(), "equiv_scale": scale_loss.detach()}


# DINOv3 frame-delta RMS is ~0.125 (var ~0.016); scaling delta_v_seg by 8.0 brings
# targets to exact unit variance (~1.0), matching E19's CLIP dynamics scale cleanly.
DV_TARGET_SCALE = 8.0


def compute_dex_state_change_targets(
    clip_cls: torch.Tensor,
    clip_spatial: torch.Tensor,
    clip_pad_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute 4-segment multi-view spatial-aware visual state-change targets purely from RGB.

    Combines global CLS + 2x2 quadrant-pooled spatial features -> 5 spatial slots per view:
      slot 0: global CLS
      slots 1..4: TL, TR, BL, BR spatial quadrants of the 4x4 DINOv3 patch grid.

    Args:
        clip_cls:     (B, L, V, 768)
        clip_spatial: (B, L, V, 16, 768)
        clip_pad_mask: optional (B, L) bool, True = padded tail frame

    Returns:
        v0:          (B, V, 5, 768) initial visual state
        delta_v_seg: (B, 4, V, 5, 768) unit-scaled 4-segment visual state change minus v0
        seg_valid:   (B, 4) float mask
    """
    B, L, V, D = clip_cls.shape
    cls_f = clip_cls.float().unsqueeze(3)  # (B, L, V, 1, 768)
    # Pool 4x4 spatial grid -> 2x2 quadrants (B, L, V, 4, 768)
    sp_grid = clip_spatial.float().reshape(B, L, V, 4, 4, D)
    sp_quad = sp_grid.reshape(B, L, V, 2, 2, 2, 2, D).mean(dim=(4, 6)).reshape(B, L, V, 4, D)
    feat = torch.cat([cls_f, sp_quad], dim=3)  # (B, L, V, 5, 768)

    v0 = feat[:, 0]  # (B, V, 5, 768)
    valid = (
        (~clip_pad_mask.to(dtype=torch.bool))
        if clip_pad_mask is not None
        else torch.ones((B, L), device=feat.device, dtype=torch.bool)
    )
    dv = (feat - v0[:, None, :, :, :]) * valid[:, :, None, None, None].float()

    n_seg = 4
    seg_len = L // n_seg
    dv_seg = dv.reshape(B, n_seg, seg_len, V, 5, D)
    val_seg = valid.reshape(B, n_seg, seg_len).float()
    cnt_seg = val_seg.sum(dim=2).clamp_min(1.0)
    seg_valid = (val_seg.sum(dim=2) > 0).float()
    delta_v_seg = (dv_seg.sum(dim=2) / cnt_seg[:, :, None, None, None]) * DV_TARGET_SCALE

    return {
        "v0": v0,
        "delta_v_seg": delta_v_seg,
        "seg_valid": seg_valid,
    }


class CrossAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Cross-Attention + FFN block."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.drop = nn.Dropout(dropout)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        attn_out, _ = self.attn(
            qn, kvn, kvn, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = q + self.drop(attn_out)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class SelfAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + FFN block."""

    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xn = self.norm1(x)
        out, _ = self.attn(
            xn, xn, xn, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + self.drop(out)
        x = x + self.ffn(self.norm2(x))
        return x


class SpatialPatchTokenizer(nn.Module):
    """Shared spatial patch encoder extracting K_sp spatial-aware tokens from [CLS, 16 patches].

    Retains fine-grained 2D patch geometry (fingertip regions, contact zones, object edges)
    rather than collapsing each frame to a single CLS vector.
    """

    def __init__(
        self,
        in_dim: int = DINO_DIM,
        embed_dim: int = EMBED_DIM,
        num_patches: int = NUM_SPATIAL_PATCHES,
        num_spatial_queries: int = NUM_SPATIAL_QUERIES,
        num_heads: int = NUM_HEADS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_spatial_queries = int(num_spatial_queries)
        self.cls_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, embed_dim))
        self.patch_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, embed_dim))
        # Pure-RGB temporal-delta branch amplifies fine finger/contact motion relative to static v0
        self.dcls_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, embed_dim))
        self.dpatch_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, embed_dim))
        self.patch_pos_emb = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.cls_type_emb = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.spatial_queries = nn.Parameter(torch.zeros(1, num_spatial_queries, embed_dim))

        self.spatial_xattn = CrossAttentionBlock(
            embed_dim=embed_dim, num_heads=num_heads, ffn_dim=2 * embed_dim, dropout=dropout
        )
        nn.init.normal_(self.patch_pos_emb, std=0.02)
        nn.init.normal_(self.cls_type_emb, std=0.02)
        nn.init.normal_(self.spatial_queries, std=0.02)

    def forward(
        self,
        clip_cls: torch.Tensor,
        clip_spatial: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            clip_cls:     (B, L, V, 768)
            clip_spatial: (B, L, V, 16, 768)
            clip_pad_mask: optional (B, L) bool, True = padded tail frame
        Returns:
            tokens:       (B, L, V, K_sp, embed_dim)
        """
        B, L, V, P, _ = clip_spatial.shape
        d_cls = (clip_cls - clip_cls[:, 0:1]) * 4.0
        d_sp = (clip_spatial - clip_spatial[:, 0:1]) * 4.0
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=clip_cls.device, dtype=torch.bool)
            d_cls = d_cls.masked_fill(pad_b[:, :, None, None], 0.0)
            d_sp = d_sp.masked_fill(pad_b[:, :, None, None, None], 0.0)

        N = B * L * V
        c = self.cls_proj(clip_cls.reshape(N, 1, -1)) + self.dcls_proj(d_cls.reshape(N, 1, -1)) + self.cls_type_emb
        p = self.patch_proj(clip_spatial.reshape(N, P, -1)) + self.dpatch_proj(d_sp.reshape(N, P, -1)) + self.patch_pos_emb
        kv = torch.cat([c, p], dim=1)  # (N, 17, D)
        q = self.spatial_queries.expand(N, -1, -1).to(dtype=kv.dtype)
        out = self.spatial_xattn(q, kv)  # (N, K_sp, D)
        return out.reshape(B, L, V, self.num_spatial_queries, self.embed_dim)


class DEXBehaviorEncoder(nn.Module):
    """Synchronized Multi-View Dexterous Behavior Encoder with Dual-Rank Output.

    Supports three strictly controlled architectural regimes:
      - `main_only`:   V=1 (`front`), Spatial Patches -> Local Temporal -> Behavior Queries
      - `late_fusion`: V=3, Spatial Patches + View Emb -> Independent Per-View Temporal ->
                       Independent View Pooling -> Late Linear Fusion -> Behavior Queries
      - `cross_attn`:  V=3, Spatial Patches + View Emb -> Per-View Local Temporal ->
                       Synchronized Cross-View Attention Fusion -> Behavior Queries
    """

    def __init__(
        self,
        *,
        fusion_mode: str = "cross_attn",
        num_views: int = NUM_VIEWS,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        num_spatial_queries: int = NUM_SPATIAL_QUERIES,
        num_behavior_queries: int = NUM_BEHAVIOR_QUERIES,
        max_window_len: int = WINDOW_LEN,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert fusion_mode in ("main_only", "late_fusion", "cross_attn")
        self.fusion_mode = str(fusion_mode)
        self.num_views = 1 if fusion_mode == "main_only" else int(num_views)
        self.embed_dim = int(embed_dim)
        self.num_spatial_queries = int(num_spatial_queries)
        self.num_behavior_queries = int(num_behavior_queries)
        self.max_window_len = int(max_window_len)

        # 1. Shared Spatial Patch Tokenizer (preserves 4x4 spatial geometry across all views)
        self.spatial_tokenizer = SpatialPatchTokenizer(
            in_dim=DINO_DIM,
            embed_dim=embed_dim,
            num_patches=NUM_SPATIAL_PATCHES,
            num_spatial_queries=num_spatial_queries,
            num_heads=num_heads,
            dropout=dropout,
        )

        # 2. View Identity, Temporal, and Spatial-Slot Embeddings
        self.view_emb = nn.Parameter(torch.zeros(1, 1, self.num_views, 1, embed_dim))
        self.temporal_pos_emb = nn.Parameter(torch.zeros(1, max_window_len, 1, 1, embed_dim))
        self.slot_pos_emb = nn.Parameter(torch.zeros(1, 1, 1, num_spatial_queries, embed_dim))

        # 3. Shared Per-View Local Temporal Encoder
        # To keep capacity closely matched across main_only / late_fusion / cross_attn:
        #   cross_attn:  2 local temporal layers + 2 cross-view fusion layers = 4 backbone layers
        #   late_fusion: 4 local temporal layers + late view fusion MLP       = 4 backbone layers
        #   main_only:   4 local temporal layers                              = 4 backbone layers
        n_local_layers = 2 if fusion_mode == "cross_attn" else 4
        self.local_temporal_layers = nn.ModuleList(
            [
                SelfAttentionBlock(embed_dim, num_heads, 4 * embed_dim, dropout=dropout)
                for _ in range(n_local_layers)
            ]
        )

        # 4. Multi-View Fusion Stage
        if fusion_mode == "cross_attn":
            # Synchronized Frame-Level Cross-View Attention (at each synchronized t, fuse 3*S tokens)
            # interleaved with Temporal Refinement so wrist-main interactions propagate in time!
            self.cross_view_layers = nn.ModuleList(
                [
                    SelfAttentionBlock(embed_dim, num_heads, 4 * embed_dim, dropout=dropout)
                    for _ in range(2)
                ]
            )
            self.post_cv_temporal = SelfAttentionBlock(
                embed_dim, num_heads, 4 * embed_dim, dropout=dropout
            )
            self.late_fuse_proj = None
        elif fusion_mode == "late_fusion":
            self.cross_view_layers = None
            self.post_cv_temporal = None
            # Late fusion: each view independently extracts its own K_beh view summary queries,
            # then concatenates and projects the 3 views together (zero cross-view attention!)
            self.view_queries = nn.Parameter(torch.zeros(1, num_behavior_queries, embed_dim))
            self.view_query_xattn = CrossAttentionBlock(
                embed_dim, num_heads, 4 * embed_dim, dropout=dropout
            )
            self.late_fuse_proj = nn.Sequential(
                nn.LayerNorm(self.num_views * embed_dim),
                nn.Linear(self.num_views * embed_dim, 2 * embed_dim),
                nn.GELU(),
                nn.Linear(2 * embed_dim, embed_dim),
            )
            nn.init.normal_(self.view_queries, std=0.02)
        else:
            self.cross_view_layers = None
            self.post_cv_temporal = None
            self.late_fuse_proj = None

        # 5. Behavior Queries Decoder (2 layers: Cross-Attn from Behavior Queries + Query Self-Attn)
        self.behavior_queries = nn.Parameter(torch.zeros(1, num_behavior_queries, embed_dim))
        self.beh_xattn_layers = nn.ModuleList(
            [
                CrossAttentionBlock(embed_dim, num_heads, 4 * embed_dim, dropout=dropout)
                for _ in range(2)
            ]
        )
        self.beh_sattn_layers = nn.ModuleList(
            [
                SelfAttentionBlock(embed_dim, num_heads, 4 * embed_dim, dropout=dropout)
                for _ in range(2)
            ]
        )
        self.out_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        nn.init.normal_(self.view_emb, std=0.02)
        nn.init.normal_(self.temporal_pos_emb, std=0.02)
        nn.init.normal_(self.slot_pos_emb, std=0.02)
        nn.init.normal_(self.behavior_queries, std=0.02)

    def forward(
        self,
        clip_cls: torch.Tensor,
        clip_spatial: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
        return_view_summaries: bool = False,
    ) -> Any:
        """
        Args:
            clip_cls:     (B, L, V_in, 768)
            clip_spatial: (B, L, V_in, 16, 768)
            clip_pad_mask: optional (B, L) bool, True = padded tail frame
        Returns:
            b_t: (B, K_beh, embed_dim) where z_op = b_t[:, :, :op_dim], z_res = b_t[:, :, op_dim:]
            (optional) view_summaries: (B, V, embed_dim) per-view temporal summaries before cross-view fusion
        """
        if self.fusion_mode == "main_only":
            clip_cls = clip_cls[:, :, :1, :]
            clip_spatial = clip_spatial[:, :, :1, :, :]

        B, L, V, _ = clip_cls.shape
        assert V == self.num_views, f"Expected V={self.num_views}, got {V}"
        S = self.num_spatial_queries
        D = self.embed_dim

        # 1. Shared spatial patch tokenization: (B, L, V, S, D)
        x = self.spatial_tokenizer(clip_cls, clip_spatial, clip_pad_mask=clip_pad_mask)
        x = (
            x
            + self.view_emb
            + self.temporal_pos_emb[:, :L, :, :, :]
            + self.slot_pos_emb
        )

        pad_b: Optional[torch.Tensor] = None
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=x.device, dtype=torch.bool)
            if pad_b.all(dim=-1).any():
                raise ValueError("clip_pad_mask contains an all-padded clip!")
            x = x.masked_fill(pad_b[:, :, None, None, None], 0.0)

        # 2. Per-view local temporal encoding: reshape to (B*V, L*S, D)
        x_v = x.permute(0, 2, 1, 3, 4).contiguous().reshape(B * V, L * S, D)
        local_pad: Optional[torch.Tensor] = None
        if pad_b is not None:
            local_pad = pad_b[:, None, :, None].expand(B, V, L, S).reshape(B * V, L * S)

        for layer in self.local_temporal_layers:
            x_v = layer(x_v, key_padding_mask=local_pad)

        # Reshape back to (B, L, V, S, D)
        x_local = x_v.reshape(B, V, L, S, D).permute(0, 2, 1, 3, 4).contiguous()

        # Compute clean per-view temporal summaries BEFORE cross-view fusion (for calibration-free CV sync loss)
        if return_view_summaries:
            if pad_b is not None:
                valid_w = (~pad_b).float()[:, :, None, None, None]  # (B, L, 1, 1, 1)
                v_sum = (x_local * valid_w).sum(dim=(1, 3)) / (
                    valid_w.sum(dim=1).squeeze(-1).squeeze(-1).clamp_min(1.0) * float(S)
                ).unsqueeze(-1)
            else:
                v_sum = x_local.mean(dim=(1, 3))  # (B, V, D)
        else:
            v_sum = None

        # 3. Multi-view fusion + Behavior Queries extraction
        if self.fusion_mode == "cross_attn":
            # Synchronized Frame-Level Cross-View Attention:
            # At every synchronized timestep t, tokens across all 3 views (V*S = 12) attend to each other!
            assert self.cross_view_layers is not None and self.post_cv_temporal is not None
            x_cv = x_local.reshape(B * L, V * S, D)
            for cv_layer in self.cross_view_layers:
                x_cv = cv_layer(x_cv)
            x_cv = x_cv.reshape(B, L, V, S, D)
            if pad_b is not None:
                x_cv = x_cv.masked_fill(pad_b[:, :, None, None, None], 0.0)

            # Temporal refinement per view after cross-view exchange
            x_t = x_cv.permute(0, 2, 1, 3, 4).contiguous().reshape(B * V, L * S, D)
            x_t = self.post_cv_temporal(x_t, key_padding_mask=local_pad)
            x_fused = x_t.reshape(B, V, L, S, D).permute(0, 2, 1, 3, 4).contiguous()

            # Flatten fused spatiotemporal multi-view tokens: (B, L*V*S, D)
            mem = x_fused.reshape(B, L * V * S, D)
            mem_pad = (
                pad_b[:, :, None, None].expand(B, L, V, S).reshape(B, L * V * S)
                if pad_b is not None
                else None
            )
            q = self.behavior_queries.expand(B, -1, -1).to(dtype=mem.dtype)
            for x_blk, s_blk in zip(self.beh_xattn_layers, self.beh_sattn_layers):
                q = x_blk(q, mem, key_padding_mask=mem_pad)
                q = s_blk(q)

        elif self.fusion_mode == "late_fusion":
            # Independent per-view Behavior Query extraction -> Late Fusion (NO cross-view attention!)
            assert self.late_fuse_proj is not None
            q_v = self.view_queries.expand(B * V, -1, -1).to(dtype=x_v.dtype)
            v_lat = self.view_query_xattn(q_v, x_v, key_padding_mask=local_pad)  # (B*V, K_beh, D)
            v_lat = v_lat.reshape(B, V, self.num_behavior_queries, D)
            # Concatenate across views at each query slot and late-fuse
            cat_lat = v_lat.permute(0, 2, 1, 3).contiguous().reshape(B, self.num_behavior_queries, V * D)
            fused_mem = self.late_fuse_proj(cat_lat)  # (B, K_beh, D)
            q = self.behavior_queries.expand(B, -1, -1).to(dtype=fused_mem.dtype)
            for x_blk, s_blk in zip(self.beh_xattn_layers, self.beh_sattn_layers):
                q = x_blk(q, fused_mem, key_padding_mask=None)
                q = s_blk(q)

        else:  # main_only
            mem = x_local.reshape(B, L * S, D)
            mem_pad = (
                pad_b[:, :, None].expand(B, L, S).reshape(B, L * S)
                if pad_b is not None
                else None
            )
            q = self.behavior_queries.expand(B, -1, -1).to(dtype=mem.dtype)
            for x_blk, s_blk in zip(self.beh_xattn_layers, self.beh_sattn_layers):
                q = x_blk(q, mem, key_padding_mask=mem_pad)
                q = s_blk(q)

        b_t = self.out_proj(self.out_norm(q))  # (B, K_beh, D)
        if return_view_summaries:
            return b_t, v_sum
        return b_t


class MultiViewSpatialDynamicsPredictor(nn.Module):
    """Expressive factorized FiLM-conditioned forward visual dynamics predictor.

    Predicts 4 temporal segments × V views × 5 spatial slots (CLS + 2x2 quadrants) × 768D.
    Each (segment, view, spatial-slot) receives its OWN independent 128D latent vector from h
    before decoding to 768D, allowing completely distinct trajectories across time, views,
    and spatial quadrants while keeping parameter count compact (~6M).
    """

    def __init__(
        self,
        z_dim: int,
        num_views: int = NUM_VIEWS,
        num_slots: int = 5,
        feat_dim: int = DINO_DIM,
        hidden_dim: int = 768,
        slot_latent_dim: int = 128,
    ):
        super().__init__()
        self.num_views = int(num_views)
        self.num_slots = int(num_slots)
        self.feat_dim = int(feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.slot_latent_dim = int(slot_latent_dim)
        self.total_slots = 4 * self.num_views * self.num_slots

        # Compact scene encoder over v0: (B, V, 5, 768) -> (B, hidden_dim)
        self.slot_in_proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 256), nn.GELU())
        self.scene_enc = nn.Sequential(
            nn.Linear(num_views * num_slots * 256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.z_enc = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, hidden_dim),
            nn.GELU(),
        )
        self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.trunk = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        # Independent 128D latent per (4 segments x V views x 5 spatial slots) -> 768D output!
        self.slot_head = nn.Linear(hidden_dim, self.total_slots * self.slot_latent_dim)
        self.out_head = nn.Sequential(
            nn.LayerNorm(self.slot_latent_dim),
            nn.GELU(),
            nn.Linear(self.slot_latent_dim, feat_dim),
        )
        # Small init on final output projection so initial pred_dv ≈ 0 (r2 ≈ 0 instead of -20)
        nn.init.normal_(self.out_head[-1].weight, std=0.02)
        nn.init.zeros_(self.out_head[-1].bias)

    def forward(self, v0: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            v0: (B, V, 5, 768)
            z:  (B, D_z)
        Returns:
            delta_v_seg: (B, 4, V, 5, 768)
        """
        B = v0.shape[0]
        s_tok = self.slot_in_proj(v0.float()).reshape(B, -1)
        hs = self.scene_enc(s_tok)
        hz = self.z_enc(z.float().reshape(B, -1))
        gamma, beta = self.film(hz).chunk(2, dim=-1)
        h = self.trunk(hs * (1.0 + 0.5 * torch.tanh(gamma)) + beta + hz)  # (B, H)

        u = self.slot_head(h).reshape(B, self.total_slots, self.slot_latent_dim)
        out = self.out_head(u)
        return out.reshape(B, 4, self.num_views, self.num_slots, self.feat_dim)


class DEXCrossDemoReuseModule(nn.Module):
    """Cross-Episode Behavior Donor Retrieval & Reuse Module (faithful to E19 G2).

    STRICTLY PURE VIDEO: routes ONLY across different episodes (`ep_i != ep_j`),
    uses ZERO action labels, ZERO task labels, and ZERO manual pairs!
    """

    def __init__(
        self,
        z_op_dim: int,
        num_views: int = NUM_VIEWS,
        proj_dim: int = 256,
        hidden_dim: int = 768,
        top_k_donors: int = 16,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        equiv_weight: float = 0.15,
        pred_v0_dropout: float = 0.15,
        vic_std_target: float = 0.50,
        vic_cov_weight: float = 0.005,
    ):
        super().__init__()
        self.z_op_dim = int(z_op_dim)
        self.num_views = int(num_views)
        self.top_k_donors = int(top_k_donors)
        self.top1_reuse_weight = float(top1_reuse_weight)
        self.equiv_weight = float(equiv_weight)
        self.pred_v0_dropout = float(pred_v0_dropout)
        self.vic_std_target = float(vic_std_target)
        self.vic_cov_weight = float(vic_cov_weight)

        self.q_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, proj_dim))
        self.k_proj = nn.Sequential(nn.LayerNorm(z_op_dim), nn.Linear(z_op_dim, proj_dim))
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.forward_pred = MultiViewSpatialDynamicsPredictor(
            z_dim=z_op_dim, num_views=num_views, hidden_dim=hidden_dim
        )

    def _apply_v0_dropout(self, v0: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.pred_v0_dropout <= 0.0:
            return v0
        B = v0.shape[0]
        keep = (torch.rand((B, 1, 1, 1), device=v0.device) >= self.pred_v0_dropout).to(dtype=v0.dtype)
        v0_mean = v0.mean(dim=0, keepdim=True)
        return keep * v0 + (1.0 - keep) * v0_mean

    def _masked_pred_loss(
        self,
        pred_dv: torch.Tensor,
        tgt_dv: torch.Tensor,
        seg_valid: torch.Tensor,
    ) -> torch.Tensor:
        w = seg_valid[:, :, None, None, None]
        denom = w.sum().clamp_min(1.0) * float(self.num_views * 5 * DINO_DIM)
        return ((pred_dv - tgt_dv).square() * w).sum() / denom

    def forward_loss(
        self,
        z_op: torch.Tensor,
        tgts: Dict[str, torch.Tensor],
        ep_ids: torch.Tensor,
        *,
        bal_weight: float = 0.05,
        vic_weight: float = 0.03,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = z_op.shape[0]
        zr = z_op.float().reshape(B, -1)
        v0 = tgts["v0"]
        dv_tgt = tgts["delta_v_seg"]
        seg_valid = tgts["seg_valid"]
        v0_pred = self._apply_v0_dropout(v0)

        qn = F.normalize(self.q_proj(zr), dim=-1)
        kn = F.normalize(self.k_proj(zr), dim=-1)

        # Strictly cross-episode candidate mask (ZERO task labels!)
        valid_mask = ep_ids[:, None] != ep_ids[None, :]
        empty = ~valid_mask.any(dim=1)
        if empty.any():
            valid_mask = torch.where(empty[:, None], _off_diag_mask(B, zr.device), valid_mask)

        temp = self.log_temp.exp().clamp(0.05, 0.5)
        raw_cos = qn @ kn.T
        logits = (raw_cos / temp).masked_fill(~valid_mask, -1e4)

        min_valid = int(valid_mask.sum(dim=-1).min().clamp_min(1).item())
        k_eff = min(self.top_k_donors, min_valid)
        if k_eff < B - 1:
            topk_val, _ = torch.topk(logits, k=k_eff, dim=-1)
            logits = logits.masked_fill(logits < topk_val[:, -1:].detach(), -1e4)

        W = torch.softmax(logits, dim=-1)

        # Column load-balancing entropy (prevents hub collapse)
        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(B))).sum()

        # 1. Self state-change prediction
        pred_self = self.forward_pred(v0_pred, zr)
        l_self = self._masked_pred_loss(pred_self, dv_tgt, seg_valid)

        # 2a. Soft cross-demo donor reuse prediction
        z_soft = W @ zr
        pred_soft = self.forward_pred(v0_pred, z_soft)
        l_reuse_soft = self._masked_pred_loss(pred_soft, dv_tgt, seg_valid)

        # 2b. Top-1 straight-through single-donor reuse prediction
        top1_idx = torch.argmax(W, dim=-1)
        one_hot = F.one_hot(top1_idx, num_classes=B).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())
        z_top1 = W_st @ zr
        pred_top1 = self.forward_pred(v0_pred, z_top1)
        l_reuse_top1 = self._masked_pred_loss(pred_top1, dv_tgt, seg_valid)

        # 3. Displacement equivariance across 4 canonical reference scenes
        l_equiv = zr.new_zeros(())
        if self.equiv_weight > 0.0 and B >= 8:
            with torch.no_grad():
                ref_idx = torch.linspace(0, B - 1, 4, device=zr.device).long()
                # Evaluate every z_op in 4 reference scenes (only CLS slot for fast canonicalization)
                v_refs = v0[ref_idx][:, None, :, :, :].expand(4, B, self.num_views, 5, DINO_DIM).reshape(
                    4 * B, self.num_views, 5, DINO_DIM
                )
                z_rep = zr.detach()[None, :, :].expand(4, B, -1).reshape(4 * B, -1)
                e_dv = self.forward_pred(v_refs, z_rep)[:, :, :, 0, :]  # CLS deltas (4B, 4, V, 768)
                e_canon = e_dv.reshape(4, B, -1).mean(dim=0)
            l_equiv, _ = compute_displacement_equivariance_loss(z_op, e_canon, norm_weight=0.25)

        # 4. Anti-collapse VICReg variance floor
        l_vic, _, _ = compute_vicreg_loss(
            z_op, std_target=self.vic_std_target, cov_weight=self.vic_cov_weight
        )

        total = (
            0.5 * l_self
            + 0.8 * l_reuse_soft
            + self.top1_reuse_weight * l_reuse_top1
            + self.equiv_weight * l_equiv
            + bal_weight * l_bal
            + vic_weight * l_vic
        )

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = W.max(dim=-1).values.mean()
            s_max = raw_cos.masked_fill(~valid_mask, -1.0).max(dim=-1).values.mean()

        return total, {
            "reuse_total": total.detach(),
            "reuse_self": l_self.detach(),
            "reuse_soft": l_reuse_soft.detach(),
            "reuse_top1": l_reuse_top1.detach(),
            "reuse_equiv": l_equiv.detach(),
            "reuse_bal": l_bal.detach(),
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "s_max": s_max.detach(),
            "temp": temp.detach(),
        }


class DEXPretrainModel(nn.Module):
    """Unified DEX1 Pretraining Model supporting all 5 Phase 3 controlled ablations."""

    def __init__(
        self,
        *,
        variant: str = "xattn_preserve_res",
        embed_dim: int = EMBED_DIM,
        op_dim: int = OP_DIM,
        num_behavior_queries: int = NUM_BEHAVIOR_QUERIES,
        num_spatial_queries: int = NUM_SPATIAL_QUERIES,
        num_heads: int = NUM_HEADS,
        top_k_donors: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert variant in (
            "main_only",
            "late_fusion",
            "xattn_compact",
            "xattn_noreuse",
            "xattn_preserve_res",
        )
        self.variant = str(variant)
        self.embed_dim = int(embed_dim)
        self.op_dim = int(op_dim)
        self.res_dim = self.embed_dim - self.op_dim
        self.num_behavior_queries = int(num_behavior_queries)

        if variant == "main_only":
            fusion_mode = "main_only"
            self.preserve_res_rank = True
            self.use_reuse = True
            self.use_cv_sync = False
        elif variant == "late_fusion":
            fusion_mode = "late_fusion"
            self.preserve_res_rank = True
            self.use_reuse = True
            self.use_cv_sync = True
        elif variant == "xattn_compact":
            fusion_mode = "cross_attn"
            self.preserve_res_rank = False
            self.use_reuse = True
            self.use_cv_sync = True
        elif variant == "xattn_noreuse":
            fusion_mode = "cross_attn"
            self.preserve_res_rank = True
            self.use_reuse = False
            self.use_cv_sync = True
        else:  # xattn_preserve_res (Main Method)
            fusion_mode = "cross_attn"
            self.preserve_res_rank = True
            self.use_reuse = True
            self.use_cv_sync = True

        self.fusion_mode = fusion_mode
        self.num_views = 1 if fusion_mode == "main_only" else NUM_VIEWS

        self.encoder = DEXBehaviorEncoder(
            fusion_mode=fusion_mode,
            num_views=self.num_views,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_spatial_queries=num_spatial_queries,
            num_behavior_queries=num_behavior_queries,
            max_window_len=WINDOW_LEN,
            dropout=dropout,
        )

        z_full_dim = num_behavior_queries * embed_dim  # 4 * 512 = 2048
        z_op_dim = num_behavior_queries * op_dim       # 4 * 256 = 1024

        # Exact E19 Compact G2 vs Preserve-Res Dual-Rank Dynamics Head
        if not self.preserve_res_rank:
            # Compact G2: crush full z through 256D bottleneck + L2 shrink on z_res
            self.lam_bottleneck: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(z_full_dim),
                nn.Linear(z_full_dim, 256),
                nn.GELU(),
                nn.LayerNorm(256),
            )
            self.lam_predictor = MultiViewSpatialDynamicsPredictor(
                z_dim=256, num_views=self.num_views, hidden_dim=768
            )
        else:
            # Preserve-Res: NO 256D crush on full z, preserve high-rank z_res!
            self.lam_bottleneck = None
            self.lam_predictor = MultiViewSpatialDynamicsPredictor(
                z_dim=z_full_dim, num_views=self.num_views, hidden_dim=768
            )

        # Compact z_op dynamics branch (identical across all variants -> ensures compact z_op!)
        self.lam_dyn_proj = nn.Sequential(
            nn.LayerNorm(z_op_dim),
            nn.Linear(z_op_dim, 256),
        )
        self.lam_dyn_pred = MultiViewSpatialDynamicsPredictor(
            z_dim=256, num_views=self.num_views, hidden_dim=640
        )

        # Cross-Demo Reuse Module on z_op
        self.reuse_module: Optional[DEXCrossDemoReuseModule] = None
        if self.use_reuse:
            self.reuse_module = DEXCrossDemoReuseModule(
                z_op_dim=z_op_dim,
                num_views=self.num_views,
                proj_dim=256,
                hidden_dim=768,
                top_k_donors=top_k_donors,
                init_temp=0.07,
                top1_reuse_weight=0.40,
                equiv_weight=0.15,
                pred_v0_dropout=0.15,
                vic_std_target=0.50,
                vic_cov_weight=1.0,
            )

        # Calibration-Free Cross-View Synchronization Consistency (Main <-> Hands InfoNCE)
        if self.use_cv_sync:
            self.cv_main_proj = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, 256))
            self.cv_hands_proj = nn.Sequential(nn.LayerNorm(2 * embed_dim), nn.Linear(2 * embed_dim, 256))
        else:
            self.cv_main_proj = None
            self.cv_hands_proj = None

    def encode(
        self,
        clip_cls: torch.Tensor,
        clip_spatial: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
        return_view_summaries: bool = False,
    ) -> Any:
        return self.encoder(
            clip_cls,
            clip_spatial,
            clip_pad_mask=clip_pad_mask,
            return_view_summaries=return_view_summaries,
        )

    def predict_state_change_from_b(self, v0: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
        B = b_t.shape[0]
        z_flat = b_t.float().reshape(B, -1)
        z_in = self.lam_bottleneck(z_flat) if self.lam_bottleneck is not None else z_flat
        return self.lam_predictor(v0, z_in)

    def compute_lam_loss(
        self,
        b_t: torch.Tensor,
        tgts: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = b_t.shape[0]
        v0 = tgts["v0"]
        dv_tgt = tgts["delta_v_seg"]
        seg_valid = tgts["seg_valid"]
        w = seg_valid[:, :, None, None, None]
        denom = w.sum().clamp_min(1.0) * float(self.num_views * 5 * DINO_DIM)

        # 1. Full z dynamics prediction (targets already unit-scaled by DV_TARGET_SCALE=8.0)
        pred_dv = self.predict_state_change_from_b(v0, b_t)
        l_dv = ((pred_dv - dv_tgt).square() * w).sum() / denom

        # 2. Compact z_op dynamics prediction
        z_op = b_t[:, :, : self.op_dim].float()
        z_res = b_t[:, :, self.op_dim :].float()
        u_dyn = self.lam_dyn_proj(z_op.reshape(B, -1))
        pred_dv_bot = self.lam_dyn_pred(v0, u_dyn)
        l_bot = ((pred_dv_bot - dv_tgt).square() * w).sum() / denom

        # 3. Dual-Rank regularization (exact E19 G2 Preserve-Res vs Compact G2)
        l_vic_op, _, _ = compute_vicreg_loss(z_op, std_target=0.50, cov_weight=2.0)
        l_op_l2 = 0.002 * z_op.square().mean()

        if self.preserve_res_rank:
            # Preserve-Res: correlation-whitening VICReg on z_res, NO heavy L2 shrinkage!
            l_res_vic, _, _ = compute_vicreg_loss(z_res, std_target=0.70, cov_weight=2.0)
            l_res_reg = 0.05 * l_res_vic + 0.0005 * z_res.square().mean()
        else:
            # Compact G2: L2 shrinkage compressing z_res!
            l_res_reg = 0.03 * z_res.square().mean()

        total = l_dv + 0.65 * l_bot + 0.03 * l_vic_op + l_res_reg + l_op_l2
        return total, {
            "lam_total": total.detach(),
            "lam_dv": l_dv.detach(),
            "lam_bot": l_bot.detach(),
            "lam_vic_op": l_vic_op.detach(),
            "res_reg": l_res_reg.detach(),
        }

    def compute_cv_sync_loss(
        self, view_summaries: Optional[torch.Tensor], temp: float = 0.10
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Symmetric InfoNCE aligning synchronized Main View <-> Bimanual Wrist Views (calibration-free)."""
        if (not self.use_cv_sync) or view_summaries is None or self.cv_main_proj is None or self.cv_hands_proj is None:
            zero = torch.tensor(0.0, device=next(self.parameters()).device)
            return zero, {"cv_loss": zero, "cv_acc": zero}

        B = view_summaries.shape[0]
        h_main = F.normalize(self.cv_main_proj(view_summaries[:, 0].float()), dim=-1)
        h_hands = F.normalize(
            self.cv_hands_proj(view_summaries[:, 1:].float().reshape(B, -1)), dim=-1
        )
        logits = (h_main @ h_hands.T) / float(temp)
        labels = torch.arange(B, device=logits.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        with torch.no_grad():
            acc = 0.5 * (
                (logits.argmax(dim=-1) == labels).float().mean()
                + (logits.T.argmax(dim=-1) == labels).float().mean()
            )
        return loss, {"cv_loss": loss.detach(), "cv_acc": acc.detach()}
