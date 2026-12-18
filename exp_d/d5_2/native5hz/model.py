#!/usr/bin/env python3
"""Native-5Hz Spatial Behavior Encoder & Pretraining Model (`exp_d/d5_2/native5hz/model.py`).

Key architectural contract:
  1. `Native5HzSpatialBehaviorEncoder`:
     - Frozen DINOv2 4x4, stride-4, W=0, chunk input `(B, L, 2, 16, 768)` (`1 <= L <= 4`).
     - Retains exact 4-layer Pre-LN Spatio-Temporal Transformer (`st_transformer`).
     - Cancels 4->1 temporal aggregation on the export path.
     - Applies shared 1-layer `spatial_refine` + `out_norm` independently to every frame `(B*L, 32, 768)`
       -> outputs `(B, L, 32, 768)` with `[z_ctx (384D), z_op (384D)]` per frame.
     - `forward(...)` temporally aggregates `forward_frames(...)` via masked mean pooling to `(B, 32, 768)`
       for chunk-level LAM / Anchor / Active-Cell Reuse objectives.
  2. `FrameDynAuxHead` (pretraining-only, discarded at export):
     - Independently takes each frame's `z_op` `(B, L, 32, 384)` -> predicts that frame's DINO feature
       deviation from the chunk temporal mean `x_f - mean_f(x)` `(B, L, 32, 768)`.
     - Scale-normalized MSE loss (`1 - R^2`) prevents 4-frame collapse or static visual copying.
  3. `Native5HzBehaviorModel`:
     - Extends `D3BehaviorModel` (`struct_code=False`), swapping `local_encoder`, `local_encoder_ema`,
       and `anchor_encoder` to `Native5HzSpatialBehaviorEncoder` and adding `frame_dyn_head`.
  4. `Native5HzFrozenBehaviorEncoder`:
     - Non-overlapping window export `(L_s4, 2, 16, 768)` -> `(L_s4, 32, 768)` (exact 5Hz parity with
       Raw DINO 5Hz, 4x fewer FLOPs than sliding-window 5Hz). Auxiliary head is discarded on save/load.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d2.model import bpp_init_weights, make_static_twin_p4x4
from exp_d.d3.model import (
    D3BehaviorModel,
    D3CellReuseModule,
    compute_self_supervised_saliency,
)

from exp_d.d5_2.native5hz import (
    BG_SALIENCY_FLOOR,
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_FFN_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    LAMBDA_FRAME_DYN,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
)

_FLASH_SDPA_PRIORITY = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


class Native5HzSpatialBehaviorEncoder(nn.Module):
    """Native-5Hz Spatially-Anchored DINO Behavior Encoder outputting `(B, L, 32, 768)` per chunk."""

    def __init__(
        self,
        *,
        embed_dim: int = DINO_DIM,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        num_heads: int = ENC_NUM_HEADS,
        ffn_dim: int = ENC_FFN_DIM,
        max_frames: int = CHUNK_FRAMES_S4,
        num_cameras: int = NUM_CAMERAS,
        num_patches: int = NUM_PATCHES_4X4,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_st_layers = int(num_st_layers)
        self.num_heads = int(num_heads)
        self.ffn_dim = int(ffn_dim)
        self.max_frames = int(max_frames)
        self.num_cameras = int(num_cameras)
        self.num_patches = int(num_patches)
        self.num_spatial_tokens = self.num_cameras * self.num_patches  # 32

        self.in_norm = nn.LayerNorm(self.embed_dim)
        self.temporal_pos_emb = nn.Parameter(
            torch.zeros(1, self.max_frames, 1, 1, self.embed_dim)
        )
        self.camera_emb = nn.Parameter(
            torch.zeros(1, 1, self.num_cameras, 1, self.embed_dim)
        )
        self.spatial_pos_emb = nn.Parameter(
            torch.zeros(1, 1, 1, self.num_patches, self.embed_dim)
        )

        # Stage A: exact 4-layer Pre-LN Spatio-Temporal Transformer over (L * 32) tokens
        st_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ffn_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.st_transformer = nn.TransformerEncoder(
            encoder_layer=st_layer,
            num_layers=self.num_st_layers,
            enable_nested_tensor=False,
        )

        # Stage B (4->1 temporal aggregation) intentionally REMOVED on export path.
        # Stage C: frame-shared 1-layer Spatial Refinement across each frame's 32 spatial tokens
        self.spatial_refine = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ffn_dim,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.out_norm = nn.LayerNorm(self.embed_dim)
        self.init_weights()

    def init_weights(self) -> None:
        self.in_norm.apply(bpp_init_weights)
        self.st_transformer.apply(bpp_init_weights)
        self.spatial_refine.apply(bpp_init_weights)
        self.out_norm.apply(bpp_init_weights)
        nn.init.normal_(self.temporal_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.camera_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.spatial_pos_emb, mean=0.0, std=0.02)

    def forward_frames(
        self,
        clip_patches: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode `(B, L, 2, 16, 768)` -> `(B, L, 32, 768)` with per-frame `[z_ctx, z_op]`."""
        if clip_patches.ndim != 5 or clip_patches.shape[2:] != (
            self.num_cameras,
            self.num_patches,
            self.embed_dim,
        ):
            raise ValueError(
                f"Expected clip_patches (B, L, {self.num_cameras}, {self.num_patches}, {self.embed_dim}), "
                f"got {tuple(clip_patches.shape)}"
            )
        B, L, C, P, D = clip_patches.shape
        S = C * P  # 32
        if L < 1 or L > self.max_frames:
            raise ValueError(f"Clip length L={L} out of range [1, {self.max_frames}]")

        x = self.in_norm(clip_patches)
        x = (
            x
            + self.temporal_pos_emb[:, :L, :, :, :]
            + self.camera_emb
            + self.spatial_pos_emb
        )

        st_pad_mask: Optional[torch.Tensor] = None
        pad_b: Optional[torch.Tensor] = None
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=x.device, dtype=torch.bool)
            if pad_b.shape != (B, L):
                raise ValueError(f"Expected clip_pad_mask ({B}, {L}), got {tuple(pad_b.shape)}")
            if pad_b.all(dim=-1).any():
                raise ValueError("clip_pad_mask contains a clip with zero valid frames")
            x = x.masked_fill(pad_b[:, :, None, None, None], 0.0)
            st_pad_mask = pad_b[:, :, None].expand(B, L, S).reshape(B, L * S)

        st_seq = x.reshape(B, L * S, D)
        if st_seq.is_cuda:
            with sdpa_kernel(_FLASH_SDPA_PRIORITY, set_priority=True):
                st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)
                ref_in = st_out.reshape(B * L, S, D)
                refined = self.spatial_refine(ref_in)
        else:
            st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)
            ref_in = st_out.reshape(B * L, S, D)
            refined = self.spatial_refine(ref_in)

        out = self.out_norm(refined).reshape(B, L, S, D)
        if pad_b is not None:
            out = out.masked_fill(pad_b[:, :, None, None], 0.0)
        return out

    @staticmethod
    def temporal_aggregate(
        b_frames: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Masked mean-pool `(B, L, 32, 768)` -> `(B, 32, 768)` for chunk-level pretraining losses."""
        if clip_pad_mask is None:
            return b_frames.mean(dim=1)
        valid = (~clip_pad_mask.to(device=b_frames.device, dtype=torch.bool)).to(dtype=b_frames.dtype)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (b_frames * valid[:, :, None, None]).sum(dim=1) / denom[:, :, None]

    def forward(
        self,
        clip_patches: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Chunk-pooled `(B, 32, 768)` interface used by LAM / Anchor / CellReuse."""
        b_frames = self.forward_frames(clip_patches, clip_pad_mask=clip_pad_mask)
        return self.temporal_aggregate(b_frames, clip_pad_mask=clip_pad_mask)


class FrameDynAuxHead(nn.Module):
    """Pretraining-only per-frame dynamic reconstruction head (discarded on export).

    Independently maps each frame's `z_op` `(B, L, 32, 384)` -> predicted DINO temporal deviation
    `(B, L, 32, 768)` relative to the chunk's temporal mean `x_f - mean_f(x)`.
    Zero cross-frame mixing and zero access to `z_ctx` or raw DINO.
    """

    def __init__(self, op_dim: int = OP_DIM, dino_dim: int = DINO_DIM, hidden_dim: int = OP_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(op_dim)),
            nn.Linear(int(op_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(dino_dim)),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z_op_frames: torch.Tensor) -> torch.Tensor:
        return self.net(z_op_frames)


class Native5HzBehaviorModel(D3BehaviorModel):
    """Native-5Hz Pretraining Model supporting both `Native5Hz-LAM` and `Native5Hz-CellReuse`."""

    def __init__(
        self,
        *,
        active_cell_reuse: bool = True,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top_k_donors: int = 16,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__(
            active_cell_reuse=active_cell_reuse,
            struct_code=False,
            top_k_active_cells=top_k_active_cells,
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=top_k_donors,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )

        # Replace encoder & EMA/anchor copies with Native5HzSpatialBehaviorEncoder
        torch.manual_seed(int(init_seed))
        self.local_encoder = Native5HzSpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(num_st_layers),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            max_frames=CHUNK_FRAMES_S4,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=float(dropout),
        )
        self.local_encoder_ema = copy.deepcopy(self.local_encoder)
        for p in self.local_encoder_ema.parameters():
            p.requires_grad_(False)
        self.local_encoder_ema.eval()

        self.anchor_encoder = copy.deepcopy(self.local_encoder)
        for p in self.anchor_encoder.parameters():
            p.requires_grad_(False)
        self.anchor_encoder.eval()
        self.anchor_frozen_ready.zero_()
        self.target_y_rms.fill_(1.0)

        # Pretraining-only auxiliary head (discarded on export!)
        self.frame_dyn_head = FrameDynAuxHead(op_dim=OP_DIM, dino_dim=DINO_DIM, hidden_dim=OP_DIM)

    def compute_frame_dyn_loss(
        self,
        b_frames: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Each frame's `z_op` independently predicts `x_f - mean_f(x)` (normalized MSE = 1 - R^2)."""
        B, L, C, P, D = clip_curr.shape
        x = clip_curr.float().reshape(B, L, C * P, D)
        z_op_f = b_frames[:, :, :, self.ctx_dim :].float()  # (B, L, 32, 384)

        if pad_curr is not None:
            valid = (~pad_curr.to(device=x.device, dtype=torch.bool)).float()
            denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
            x_mean = (x * valid[:, :, None, None]).sum(dim=1, keepdim=True) / denom[:, :, None, None]
            delta_x = (x - x_mean) * valid[:, :, None, None]
        else:
            x_mean = x.mean(dim=1, keepdim=True)
            delta_x = x - x_mean

        pred_delta = self.frame_dyn_head(z_op_f)
        if pad_curr is not None:
            valid_f = (~pad_curr.to(device=x.device, dtype=torch.bool)).float()[:, :, None, None]
            n_el = (valid_f.sum() * C * P * D).clamp_min(1.0)
            mse = ((pred_delta - delta_x).square() * valid_f).sum() / n_el
            tgt_var = (delta_x.square() * valid_f).sum() / n_el
        else:
            mse = (pred_delta - delta_x).square().mean()
            tgt_var = delta_x.square().mean()

        norm_mse = mse / tgt_var.clamp_min(1e-4).detach()

        with torch.no_grad():
            r2 = 1.0 - norm_mse
            # Within-chunk adjacent-frame cosine similarity of z_op (monitors collapse vs diversity)
            zn = F.normalize(z_op_f, dim=-1, eps=1e-6)
            adj_cos = (zn[:, :-1] * zn[:, 1:]).sum(dim=-1).mean() if L > 1 else z_op_f.new_ones(())
            # Within-chunk temporal variance vs total variance of z_op
            z_mean_t = z_op_f.mean(dim=1, keepdim=True)
            temp_var = (z_op_f - z_mean_t).square().mean()
            tot_var = (z_op_f - z_op_f.mean(dim=(0, 1), keepdim=True)).square().mean().clamp_min(1e-6)
            temp_var_ratio = temp_var / tot_var

        stats = {
            "frame_dyn_loss": norm_mse.detach(),
            "frame_dyn_r2": r2.detach(),
            "zop_adj_cos": adj_cos.detach(),
            "zop_temp_var": temp_var.detach(),
            "zop_temp_var_ratio": temp_var_ratio.detach(),
        }
        return norm_mse, stats

    def forward(
        self,
        *,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        clip_neg: torch.Tensor,
        pad_neg: Optional[torch.Tensor],
        ep_local: torch.Tensor,
        task_local_diag: Optional[torch.Tensor] = None,
        w_lam: float,
        w_reuse: float,
        reuse_active: bool,
        reuse_self_weight: float,
        w_anchor: float,
        w_reg: float,
        w_frame_dyn: float = LAMBDA_FRAME_DYN,
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_frames = self.local_encoder.forward_frames(clip_curr, pad_curr)  # (B, 4, 32, 768)
        b_curr = self.local_encoder.temporal_aggregate(b_frames, pad_curr)  # (B, 32, 768)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        # 1. Chunk-level LAM
        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=48
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        # 2. Per-frame dynamic reconstruction auxiliary loss (shared by both LAM & CellReuse)
        if w_frame_dyn > 0.0:
            raw_fdyn, fdyn_stats = self.compute_frame_dyn_loss(b_frames, clip_curr, pad_curr)
            weighted_fdyn = float(w_frame_dyn) * raw_fdyn
        else:
            raw_fdyn = zero
            weighted_fdyn = zero
            fdyn_stats = {
                "frame_dyn_loss": zero,
                "frame_dyn_r2": zero,
                "zop_adj_cos": zero,
                "zop_temp_var": zero,
                "zop_temp_var_ratio": zero,
            }

        # 3. Chunk-level Active-Cell Reuse & Anchor
        raw_reu = zero
        weighted_reu = zero
        raw_anc = zero
        weighted_anc = zero
        raw_reg = zero
        weighted_reg = zero
        reu_stats: Dict[str, torch.Tensor] = {
            "reuse_soft": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "reuse_soft_r2": zero,
            "same_task_w_frac": zero,
            "same_task_top1_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
                assert self.active_cell_reuse and isinstance(self.reuse_module, D3CellReuseModule)
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    tgt_local, top_k=self.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                )
                B, K_act = top_idx.shape
                z_op_g = z_op_local * gate.unsqueeze(-1)
                z_route_cells = z_op_g.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                ctx_cells = ctx_local.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                tgt_cells = tgt_local.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                cell_local = top_idx.reshape(B * K_act)
                ep_cells = ep_local[:, None].expand(B, K_act).reshape(B * K_act)
                task_cells = (
                    task_local_diag[:, None].expand(B, K_act).reshape(B * K_act)
                    if task_local_diag is not None
                    else None
                )

                raw_reu, reu_stats = self.reuse_module.forward_loss(
                    z_route_cells,
                    z_route_cells,
                    cell_local,
                    cell_local,
                    ep_cells,
                    ep_cells,
                    ctx_cells,
                    tgt_cells,
                    geom_local=None,
                    task_local_diag=task_cells,
                    task_global_diag=task_cells,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
                )
                weighted_reu = float(w_reuse) * raw_reu

            if w_anchor > 0.0:
                raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
                weighted_anc = float(w_anchor) * raw_anc

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg

        total_loss = weighted_lam + weighted_fdyn + weighted_reu + weighted_anc + weighted_reg
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "b_frames": b_frames,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_fdyn": raw_fdyn,
            "weighted_fdyn": weighted_fdyn,
            "raw_reu": raw_reu,
            "weighted_reu": weighted_reu,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "fdyn_stats": fdyn_stats,
            "reu_stats": reu_stats,
        }


class Native5HzFrozenBehaviorEncoder(nn.Module):
    """Export-only wrapper for Native-5Hz `encoder_ema.pt` (auxiliary head discarded).

    Encodes episodes using strictly non-overlapping 4-frame chunks -> `(L_s4, 32, 768)`.
    """

    def __init__(
        self,
        local_encoder: Native5HzSpatialBehaviorEncoder,
        *,
        active_cell_reuse: bool = False,
        anchor_encoder: Optional[Native5HzSpatialBehaviorEncoder] = None,
        target_y_rms: float = 1.0,
        static_alpha: float = STATIC_ALPHA,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.active_cell_reuse = bool(active_cell_reuse)
        self.anchor_encoder = anchor_encoder
        self.target_y_rms = float(target_y_rms)
        self.static_alpha = float(static_alpha)
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_floor = float(bg_floor)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward_chunks_5hz(
        self,
        clip_curr: torch.Tensor,
        clip_fut: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Encode `(B, 4, 2, 16, 768)` -> per-frame `(B, 4, 32, 768)` + pooled `(B, 32, 768)`."""
        dev = next(self.local_encoder.parameters()).device
        cc = clip_curr.to(device=dev, dtype=torch.float32)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_frames = self.local_encoder.forward_frames(cc).float()  # (B, L, 32, 768)

        z_ctx = b_frames[:, :, :, :CTX_DIM]
        z_op = b_frames[:, :, :, CTX_DIM:]

        gate: Optional[torch.Tensor] = None
        top_idx: Optional[torch.Tensor] = None
        if self.active_cell_reuse and self.anchor_encoder is not None and clip_fut is not None:
            cf = clip_fut.to(device=dev, dtype=torch.float32)
            sf = make_static_twin_p4x4(cf, None)
            with amp_ctx:
                z0_fut = self.anchor_encoder(cf)[:, :, CTX_DIM:].float()
                c0_fut = self.anchor_encoder(sf)[:, :, CTX_DIM:].float()
            tgt = (z0_fut - self.static_alpha * c0_fut) / max(self.target_y_rms, 1e-3)
            gate, top_idx, _, _ = compute_self_supervised_saliency(
                tgt, top_k=self.top_k_active_cells, bg_floor=self.bg_floor
            )
            z_op = z_op * gate[:, None, :, None]

        b_full_frames = torch.cat([z_ctx, z_op], dim=-1)  # (B, L, 32, 768)
        b_full_chunk = b_full_frames.mean(dim=1)  # (B, 32, 768)
        return {
            "b_frames": b_full_frames,
            "b_chunk": b_full_chunk,
            "z_ctx_frames": z_ctx,
            "z_op_frames": z_op,
            "z_op_chunk": z_op.mean(dim=1),
            "gate": gate,
            "top_idx": top_idx,
        }

    @torch.inference_mode()
    def encode_s4_episode_to_5hz(
        self,
        s4_feats: torch.Tensor,
        *,
        batch_chunks: int = 128,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        """Non-overlapping Native-5Hz export: `(L_s4, 2, 16, 768)` -> `(L_s4, 32, 768)` float32."""
        ln = int(s4_feats.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base_c = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long
        )[None, :]
        safe_c = base_c.clamp_max(ln - 1)
        safe_f = (base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)

        dev = next(self.local_encoder.parameters()).device
        chunks_c = s4_feats[safe_c].to(device=dev, dtype=torch.float32)  # (M, 4, 2, 16, 768)
        chunks_f = (
            s4_feats[safe_f].to(device=dev, dtype=torch.float32) if self.active_cell_reuse else None
        )

        outs = []
        for s in range(0, m, batch_chunks):
            e = min(s + batch_chunks, m)
            cf_b = chunks_f[s:e] if chunks_f is not None else None
            res = self.forward_chunks_5hz(chunks_c[s:e], cf_b)
            outs.append(res["b_frames"].float())  # (b, 4, 32, 768)
        cat = torch.cat(outs, dim=0).reshape(m * CHUNK_FRAMES_S4, NUM_SPATIAL_TOKENS, DINO_DIM)
        return cat[:ln].contiguous()


def load_frozen_native5hz_encoder(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda:0",
) -> Tuple[Native5HzFrozenBehaviorEncoder, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    local_enc = Native5HzSpatialBehaviorEncoder(
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=ENC_FFN_DIM,
        max_frames=CHUNK_FRAMES_S4,
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
    )
    local_enc.load_state_dict(pl["encoder_state_dict"], strict=True)

    active_cell_reuse = bool(cfg.get("active_cell_reuse", False))
    anchor_enc = None
    if active_cell_reuse and "anchor_encoder_state_dict" in pl:
        anchor_enc = Native5HzSpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            max_frames=CHUNK_FRAMES_S4,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=0.0,
        )
        anchor_enc.load_state_dict(pl["anchor_encoder_state_dict"], strict=True)

    wrapper = Native5HzFrozenBehaviorEncoder(
        local_encoder=local_enc,
        active_cell_reuse=active_cell_reuse,
        anchor_encoder=anchor_enc,
        target_y_rms=float(pl.get("target_y_rms", 1.0)),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=BG_SALIENCY_FLOOR,
    )
    wrapper.to(torch.device(device)).eval()
    return wrapper, pl
