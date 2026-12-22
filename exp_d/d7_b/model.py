"""D7.B Model: Full-Window Multi-Group Behavior Encoder & Window-Paired Active-Cell Reuse.

Architecture built on the locked `D3-CellReuse` base (`active_cell_reuse=True, struct_code=False`):
  - `D7BSpatialBehaviorEncoder`:
      * Input : Full non-overlapping behavior window `V` of shape `(B, L, 2, 16, 768)` where
                `L in {6, 8, 12}` s4-frames (`24, 32, 48` original 20Hz frames).
      * Stage A: 4-layer Pre-LN Spatio-Temporal Transformer over ALL `L * 32` tokens using
                 PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION`).
      * Stage B: Chronological equal-split per-cell temporal aggregation across `G` temporal
                 groups (`F_g = L // G` frames per group), sharing `temporal_pool` and
                 `spatial_anchor_query` across groups while preserving local temporal order.
      * Stage C: Shared 1-layer Spatial Refinement + `out_norm` -> `(B, G, 32, 768)`
                 where `z_ctx = b[..., :384]` and `z_op = b[..., 384:]`.
  - `D7BCellReuseModule`:
      * Pairs COMPLETE windows at Active-Cell granularity (`K_act = 8`, `bg_floor = 0.05`).
      * 2D-detrended concatenated ordered group descriptors `(N_c, G * 384)` feed a single
        Global Cell Router (`K = 16`, cross-episode) so all `G` temporal groups share the
        EXACT SAME donor candidates and routing weights `W`.
      * `D7BCellFuturePredictor` applies chronological sequential temporal FiLM rollout over
        donor payloads `[d_0, ..., d_{G-1}]`, advancing from Query's window frame-0 static
        context `ctx_reuse = E_0(V_{k:k+1}).z_op` to predict the post-window next-16-frame
        frozen Anchor E0 dynamic target `tgt_reuse = (E_0(V_{k+L:k+L+4}) - 0.5 E_0(S(...))) / y_rms`.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from e5.train import seed_everything
from e16.video_relations import compute_vicreg_loss
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_FFN_DIM,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import (
    D2SpatialBehaviorEncoder,
    make_static_twin_p4x4,
    module_sha256,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d3.model import (
    D3BehaviorModel,
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
)


def interpolate_temporal_pos_emb(src_tp: torch.Tensor, target_len: int) -> torch.Tensor:
    """Smoothly interpolate Stage-1 `(1, 4, 1, 1, D)` temporal pos emb to `(1, target_len, 1, 1, D)`."""
    if int(src_tp.shape[1]) == int(target_len):
        return src_tp.clone()
    D = int(src_tp.shape[-1])
    x = src_tp.float().reshape(1, int(src_tp.shape[1]), D).permute(0, 2, 1)  # (1, D, L_src)
    y = F.interpolate(x, size=int(target_len), mode="linear", align_corners=True)
    return y.permute(0, 2, 1).reshape(1, int(target_len), 1, 1, D).to(dtype=src_tp.dtype)


class D7BSpatialBehaviorEncoder(D2SpatialBehaviorEncoder):
    """Full-window multi-group Spatially-Anchored DINO Behavior Encoder outputting `(B, G, 32, 768)`."""

    def __init__(
        self,
        *,
        window_frames_s4: int = 8,
        num_groups: int = 2,
        embed_dim: int = DINO_DIM,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        num_heads: int = ENC_NUM_HEADS,
        ffn_dim: int = ENC_FFN_DIM,
        num_cameras: int = NUM_CAMERAS,
        num_patches: int = NUM_PATCHES_4X4,
        dropout: float = ENC_DROPOUT,
    ):
        self.window_frames_s4 = int(window_frames_s4)
        self.num_groups = int(num_groups)
        assert self.window_frames_s4 >= 1 and self.num_groups >= 1
        assert self.window_frames_s4 % self.num_groups == 0, (
            f"window_frames_s4={self.window_frames_s4} must be divisible by num_groups={self.num_groups}"
        )
        self.frames_per_group = self.window_frames_s4 // self.num_groups
        super().__init__(
            embed_dim=embed_dim,
            num_st_layers=num_st_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            max_frames=self.window_frames_s4,
            num_cameras=num_cameras,
            num_patches=num_patches,
            dropout=dropout,
        )

    def forward(
        self,
        clip_patches: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            clip_patches : `(B, L, 2, 16, 768)` chronological full window (`L == window_frames_s4`).
            clip_pad_mask: optional `(B, L)` bool mask (`True` = padded frame).
        Returns:
            b_win: `(B, G, 32, 768)` ordered temporal groups `[g=0 .. G-1]`,
                   with `z_ctx = b_win[..., :384]` and `z_op = b_win[..., 384:]`.
        """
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
        G = self.num_groups
        if L != self.window_frames_s4:
            raise ValueError(f"Expected window length L={self.window_frames_s4}, got L={L}")
        F_g = self.frames_per_group

        x = self.in_norm(clip_patches)
        x = (
            x
            + self.temporal_pos_emb[:, :L, :, :, :]
            + self.camera_emb
            + self.spatial_pos_emb
        )

        st_pad_mask: Optional[torch.Tensor] = None
        tp_pad_g: Optional[torch.Tensor] = None
        if clip_pad_mask is not None:
            pad_b = clip_pad_mask.to(device=x.device, dtype=torch.bool)
            if pad_b.shape != (B, L):
                raise ValueError(f"Expected clip_pad_mask ({B}, {L}), got {tuple(pad_b.shape)}")
            pad_g = pad_b.reshape(B, G, F_g)
            if pad_g.all(dim=-1).any():
                raise ValueError("clip_pad_mask contains a temporal group with zero valid frames")
            if pad_b.any():
                x = x.masked_fill(pad_b[:, :, None, None, None], 0.0)
                st_pad_mask = pad_b[:, :, None].expand(B, L, S).reshape(B, L * S)
                tp_pad_g = pad_g[:, :, None, :].expand(B, G, S, F_g).permute(1, 0, 2, 3).reshape(G, B * S, F_g)

        # Stage A: Full-window 4-layer Pre-LN Spatio-Temporal Transformer over ALL L*32 tokens
        st_seq = x.reshape(B, L * S, D)
        if st_seq.is_cuda and (
            st_seq.dtype in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled("cuda")
        ):
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)
        else:
            st_out = self.st_transformer(st_seq, src_key_padding_mask=st_pad_mask)

        # Stage B: Chronological equal-split per-cell temporal aggregation -> (B*G, 32, 768)
        # Run per-group (batch = B*S = 8,192 at B=256) with EFFICIENT/MATH SDPA because L_q=1
        # cross-attention with B*G*S=24,576 triggers cuDNN MHA batch-size overflow on Blackwell.
        st_grouped = st_out.reshape(B, G, F_g, S, D)
        cam_sp = (self.camera_emb + self.spatial_pos_emb).reshape(1, S, D)
        q_anchor = (self.spatial_anchor_query + cam_sp).expand(B, S, D).to(dtype=st_grouped.dtype)
        q_flat = q_anchor.reshape(B * S, 1, D)
        pooled_groups = []
        if st_grouped.is_cuda:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                for g in range(G):
                    kv_g = st_grouped[:, g].permute(0, 2, 1, 3).reshape(B * S, F_g, D)
                    pm_g = tp_pad_g[g] if tp_pad_g is not None else None
                    pooled_groups.append(
                        self.temporal_pool(q_flat, kv_g, key_padding_mask=pm_g).reshape(B, S, D)
                    )
        else:
            for g in range(G):
                kv_g = st_grouped[:, g].permute(0, 2, 1, 3).reshape(B * S, F_g, D)
                pm_g = tp_pad_g[g] if tp_pad_g is not None else None
                pooled_groups.append(
                    self.temporal_pool(q_flat, kv_g, key_padding_mask=pm_g).reshape(B, S, D)
                )
        pooled = torch.stack(pooled_groups, dim=1).reshape(B * G, S, D)

        # Stage C: Shared 1-layer Spatial Refinement per group + out_norm -> (B, G, 32, 768)
        if pooled.is_cuda and (
            pooled.dtype in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled("cuda")
        ):
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                refined = self.spatial_refine(pooled)
        else:
            refined = self.spatial_refine(pooled)
        return self.out_norm(refined).reshape(B, G, S, D)


class D7BCellFuturePredictor(nn.Module):
    """Chronological Sequential Temporal FiLM Predictor for Multi-Segment Donor Payloads.

    Starts from Query's window frame-0 static context `ctx_cell` + spatial coordinate `cell_id`,
    and sequentially rolls out FiLM state transitions over ordered donor segment payloads
    `[d_0, d_1, ..., d_{G-1}]` (strictly preserving temporal order; non-commutative composition).
    Reduces identically to `D3CellFuturePredictor` when `num_groups == 1`.
    """

    def __init__(
        self,
        ctx_dim: int = OP_DIM,
        donor_dim: int = OP_DIM,
        num_groups: int = 2,
        out_dim: int = OP_DIM,
        hidden_dim: int = 512,
        num_cells: int = NUM_SPATIAL_TOKENS,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.donor_dim = int(donor_dim)
        self.num_groups = int(num_groups)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)

        self.q_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Embedding(int(num_cells), self.hidden_dim)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

        self.d_proj = nn.Sequential(
            nn.LayerNorm(self.donor_dim),
            nn.Linear(self.donor_dim, self.hidden_dim),
            nn.GELU(),
        )
        self.film = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)

        if self.num_groups > 1:
            self.seg_pos_emb = nn.Parameter(torch.zeros(self.num_groups, self.donor_dim))
            nn.init.normal_(self.seg_pos_emb, mean=0.0, std=0.02)
            self.step_norm = nn.LayerNorm(self.hidden_dim)
        else:
            self.seg_pos_emb = None
            self.step_norm = None

        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.out_dim),
        )

    def forward(
        self,
        ctx_cell: torch.Tensor,
        donor_cells: torch.Tensor,
        cell_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            ctx_cell   : `(N_c, 384)` Query frame-0 static context `E_0(V_{k:k+1}).z_op`.
            donor_cells: `(N_c, G, 384)` chronologically ordered donor payloads `[d_0 .. d_{G-1}]`.
            cell_id    : `(N_c,)` spatial cell index in `[0, 31]`.
        Returns:
            pred_tgt   : `(N_c, 384)` predicted post-window next-16-frame E0 dynamic target.
        """
        assert donor_cells.ndim == 3 and donor_cells.shape[1] == self.num_groups, (
            f"Expected donor_cells (N, {self.num_groups}, {self.donor_dim}), got {tuple(donor_cells.shape)}"
        )
        h = self.q_proj(ctx_cell.float()) + self.pos_emb(cell_id)
        if self.num_groups == 1:
            hd = self.d_proj(donor_cells[:, 0].float())
            gamma, beta = self.film(hd).chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd
        else:
            assert self.seg_pos_emb is not None and self.step_norm is not None
            for g in range(self.num_groups):
                x_d = donor_cells[:, g].float() + self.seg_pos_emb[g]
                hd_g = self.d_proj(x_d)
                gamma_g, beta_g = self.film(hd_g).chunk(2, dim=-1)
                h_in = h if g == 0 else self.step_norm(h)
                h = h_in * (1.0 + 0.5 * torch.tanh(gamma_g)) + beta_g + 0.5 * hd_g
        return self.head(h)


class D7BCellReuseModule(nn.Module):
    """Full-Window Cross-Position Active-Cell Global Router + Sequential Multi-Segment FiLM Predictor.

    All `G` temporal groups within a window share a SINGLE routing matrix `W` (identical donor
    candidates and weights), computed from the 2D-detrended concatenated ordered window descriptor
    `(N_c, G * 384)`.
    """

    def __init__(
        self,
        num_groups: int = 2,
        router_dim: int = OP_DIM,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = CELL_TOP_K_DONORS,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.num_groups = int(num_groups)
        self.router_dim = int(router_dim)
        self.full_router_dim = self.num_groups * self.router_dim
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.top_k_donors = int(top_k_donors)
        self.top1_reuse_weight = float(top1_reuse_weight)

        self.q_proj = nn.Sequential(
            nn.LayerNorm(self.full_router_dim),
            nn.Linear(self.full_router_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.proj_dim),
        )
        self.k_proj = nn.Sequential(
            nn.LayerNorm(self.full_router_dim),
            nn.Linear(self.full_router_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.proj_dim),
        )
        self.cam_emb = nn.Embedding(NUM_CAMERAS, self.proj_dim)
        nn.init.normal_(self.cam_emb.weight, mean=0.0, std=0.02)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.forward_pred = D7BCellFuturePredictor(
            ctx_dim=OP_DIM,
            donor_dim=self.router_dim,
            num_groups=self.num_groups,
            out_dim=OP_DIM,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    @staticmethod
    def per_cell_pred_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        mse = (p - t).square().mean(dim=-1)
        cos = F.cosine_similarity(p, t, dim=-1, eps=1e-6)
        return mse + 0.25 * (1.0 - cos)

    def project_qk(
        self,
        z_cells: torch.Tensor,
        cell_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute L2-normalized router `(qn, kn)` from `(N_c, G, 384)` cell-window descriptors."""
        N_c = int(z_cells.shape[0])
        assert z_cells.shape == (N_c, self.num_groups, self.router_dim), (
            f"Expected z_cells ({N_c}, {self.num_groups}, {self.router_dim}), got {tuple(z_cells.shape)}"
        )
        sp = cell_ids % NUM_PATCHES_4X4
        cam = cell_ids // NUM_PATCHES_4X4
        # Elementwise 2D detrend removes static (row, col) bias independently for every (group, dim)
        z_det = detrend_2d_spatial_position(z_cells.float().reshape(N_c, self.full_router_dim), sp)
        cam_e = self.cam_emb(cam)
        qn = F.normalize(self.q_proj(z_det) + cam_e, dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(z_det) + cam_e, dim=-1, eps=1e-6)
        return qn, kn

    def compute_relation_weights(
        self,
        z_query: torch.Tensor,
        z_donor: torch.Tensor,
        cell_query: torch.Tensor,
        cell_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        *,
        top_k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full-window Cross-Position Global Router: strips 2D (row, col), keeps Camera ID, excludes same ep."""
        N_q, N_d = int(z_query.shape[0]), int(z_donor.shape[0])
        sp_q = cell_query % NUM_PATCHES_4X4
        sp_d = cell_donor % NUM_PATCHES_4X4
        cam_q = cell_query // NUM_PATCHES_4X4
        cam_d = cell_donor // NUM_PATCHES_4X4

        zq_det = detrend_2d_spatial_position(z_query.float().reshape(N_q, self.full_router_dim), sp_q)
        zd_det = detrend_2d_spatial_position(z_donor.float().reshape(N_d, self.full_router_dim), sp_d)

        qn = F.normalize(self.q_proj(zq_det) + self.cam_emb(cam_q), dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(zd_det) + self.cam_emb(cam_d), dim=-1, eps=1e-6)

        valid = ep_query.to(qn.device)[:, None] != ep_donor.to(kn.device)[None, :]
        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = torch.ones_like(valid)
            if N_q == N_d:
                fallback = ~torch.eye(N_q, device=valid.device, dtype=torch.bool)
            valid = torch.where(empty[:, None], fallback, valid)

        temp = self.log_temp.exp().clamp(0.05, 0.50)
        scores = (qn @ kn.T) / temp
        scores_masked = scores.masked_fill(~valid, -1e9)

        k_req = int(top_k_override if top_k_override is not None else self.top_k_donors)
        min_valid = int(valid.sum(dim=-1).min().clamp_min(1).item())
        k_eff = min(k_req, min_valid)

        _, topk_idx = torch.topk(scores_masked, k=k_eff, dim=-1)
        topk_mask = torch.zeros_like(valid)
        topk_mask.scatter_(1, topk_idx, True)
        logits_k = scores.masked_fill(~topk_mask, -1e9)
        W = torch.softmax(logits_k, dim=-1)
        W = W * topk_mask.to(dtype=W.dtype)
        W = W / W.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        top1_idx = topk_idx[:, 0]
        one_hot = F.one_hot(top1_idx, num_classes=N_d).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())

        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(N_d))).sum()
        return W, W_st, valid, l_bal, top1_idx

    def forward_loss(
        self,
        z_local: torch.Tensor,
        z_global: torch.Tensor,
        cell_local: torch.Tensor,
        cell_global: torch.Tensor,
        ep_local: torch.Tensor,
        ep_global: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        *,
        task_local_diag: Optional[torch.Tensor] = None,
        task_global_diag: Optional[torch.Tensor] = None,
        self_weight: float = 0.0,
        null_weight: float = 0.25,
        bal_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zl = z_local.float()   # (N_c, G, 384)
        zg = z_global.float()  # (N_c, G, 384)
        cl = ctx_local.float() # (N_c, 384)
        tgt = tgt_local.float()

        W, W_st, _, l_bal, top1_idx = self.compute_relation_weights(
            zl, zg, cell_local, cell_global, ep_local, ep_global
        )
        # All G temporal groups share the EXACT same donor candidates and routing weights W
        z_tilde_soft = torch.einsum("ij,jgd->igd", W, zg)
        pred_soft = self.forward_pred(cl, z_tilde_soft, cell_local)
        l_soft = self.per_cell_pred_loss(pred_soft, tgt).mean()

        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = torch.einsum("ij,jgd->igd", W_st, zg)
            pred_t1 = self.forward_pred(cl, z_tilde_t1, cell_local)
            l_top1 = self.per_cell_pred_loss(pred_t1, tgt).mean()

        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl), cell_local)
        l_null = self.per_cell_pred_loss(pred_null, tgt).mean()

        if self_weight > 0.0:
            pred_self = self.forward_pred(cl, zl, cell_local)
            l_self = self.per_cell_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                pred_self = self.forward_pred(cl, zl.detach(), cell_local)
                l_self_diag = self.per_cell_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + self.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        total = term_pred + term_self + null_weight * l_null + bal_weight * l_bal

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            n_eff = torch.exp(-(W * W.clamp_min(1e-8).log()).sum(dim=-1)).mean()
            w_max = W.max(dim=-1).values.mean()
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = 1.0 - (pred_soft - tgt).square().mean() / tgt_var
            null_r2 = 1.0 - (pred_null - tgt).square().mean() / tgt_var

            sp_q = cell_local % NUM_PATCHES_4X4
            sp_d = cell_global % NUM_PATCHES_4X4
            cam_q = cell_local // NUM_PATCHES_4X4
            cam_d = cell_global // NUM_PATCHES_4X4
            cross_pos_frac = (sp_q != sp_d[top1_idx]).float().mean()
            same_cam_frac = (cam_q == cam_d[top1_idx]).float().mean()

            if task_local_diag is not None and task_global_diag is not None:
                st_mat = (task_local_diag[:, None] == task_global_diag[None, :]).float()
                same_task_w = (W * st_mat).sum(dim=-1).mean()
                same_task_t1 = (task_local_diag == task_global_diag[top1_idx]).float().mean()
            else:
                same_task_w = zl.new_zeros(())
                same_task_t1 = zl.new_zeros(())

        stats = {
            "reuse_total": total.detach(),
            "reuse_soft": l_soft.detach(),
            "reuse_top1": l_top1.detach(),
            "reuse_null": l_null.detach(),
            "reuse_self": l_self.detach() if self_weight > 0.0 else l_self_diag.detach(),
            "reuse_bal": l_bal.detach(),
            "reuse_soft_r2": soft_r2.detach(),
            "reuse_null_r2": null_r2.detach(),
            "reuse_gain_over_null": (l_null - l_soft).detach(),
            "same_task_w_frac": same_task_w.detach(),
            "same_task_top1_frac": same_task_t1.detach(),
            "cross_pos_top1_frac": cross_pos_frac.detach(),
            "same_cam_top1_frac": same_cam_frac.detach(),
            "w_entropy": w_ent.detach(),
            "n_eff_neighbors": n_eff.detach(),
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
        }
        return total, stats


class D7BBehaviorModel(D3BehaviorModel):
    """D7.B Behavior Model: Full-Window Multi-Group Encoder + Window-Paired CellReuse on D3 Base."""

    def __init__(
        self,
        *,
        window_frames_s4: int = 8,
        num_groups: int = 2,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top_k_donors: int = CELL_TOP_K_DONORS,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__(
            active_cell_reuse=True,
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
        self.window_frames_s4 = int(window_frames_s4)
        self.num_groups = int(num_groups)
        assert self.window_frames_s4 % self.num_groups == 0
        self.frames_per_group = self.window_frames_s4 // self.num_groups

        # Replace local_encoder & local_encoder_ema with D7BSpatialBehaviorEncoder;
        # keep anchor_encoder (E0) strictly as W=0 4-frame D2SpatialBehaviorEncoder!
        seed_everything(int(init_seed))
        self.local_encoder = D7BSpatialBehaviorEncoder(
            window_frames_s4=self.window_frames_s4,
            num_groups=self.num_groups,
            embed_dim=DINO_DIM,
            num_st_layers=int(num_st_layers),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=ENC_FFN_DIM,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=float(dropout),
        )
        self.local_encoder_ema = copy.deepcopy(self.local_encoder)
        for p in self.local_encoder_ema.parameters():
            p.requires_grad_(False)
        self.local_encoder_ema.eval()

        # Replace reuse_module with Full-Window Multi-Group CellReuseModule
        self.reuse_module = D7BCellReuseModule(
            num_groups=self.num_groups,
            router_dim=OP_DIM,
            proj_dim=256,
            hidden_dim=512,
            top_k_donors=int(top_k_donors),
            init_temp=float(init_temp),
            top1_reuse_weight=float(top1_reuse_weight),
            dropout=float(dropout),
        )

    def extract_z_ctx(self, b_t: torch.Tensor) -> torch.Tensor:
        return b_t[..., : self.ctx_dim]

    def extract_z_op(self, b_t: torch.Tensor) -> torch.Tensor:
        return b_t[..., self.ctx_dim :]

    @torch.no_grad()
    def encode_d7b_anchor_signals(
        self,
        clip_curr: torch.Tensor,
        clip_fut_4: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute frozen Anchor E0 signals with zero future leakage:
          - `ctx_reuse`: `(B, 32, 384)` Window frame-0 static `E_0(V_{k:k+1}).z_op`
          - `tgt_reuse`: `(B, 32, 384)` Post-window next-16-frame E0 dynamic target
                         `(E_0(V_{k+L:k+L+4}) - 0.5 E_0(S(V_{k+L:k+L+4}))).z_op / y_rms`
          - `z0_curr`  : `(B, G, 32, 384)` Per-group aligned E0 anchor target
        """
        enc = self.anchor_encoder
        enc.eval()
        B, L = int(clip_curr.shape[0]), int(clip_curr.shape[1])
        assert L == self.window_frames_s4
        assert int(clip_fut_4.shape[1]) == CHUNK_FRAMES_S4
        G = self.num_groups
        F_g = self.frames_per_group

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            # 1. Window frame-0 static Query condition (strictly frame k only)
            ctx_reuse = enc(clip_curr[:, :1])[..., self.ctx_dim :].float()

            # 2. Post-window next 16-frame (4 s4-frame) E0 dynamic target
            z0_fut = enc(clip_fut_4)[..., self.ctx_dim :].float()
            st_fut = make_static_twin_p4x4(clip_fut_4, None)
            c0_fut = enc(st_fut)[..., self.ctx_dim :].float()
            tgt_reuse = (z0_fut - self.static_alpha * c0_fut) / self.target_y_rms.clamp_min(1e-3)

            # 3. Group-aligned E0 anchor target
            if F_g <= CHUNK_FRAMES_S4:
                seg_clips = clip_curr.reshape(B * G, F_g, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
                z0_curr = enc(seg_clips)[..., self.ctx_dim :].float().reshape(B, G, NUM_SPATIAL_TOKENS, OP_DIM)
            else:
                # Compact 8-frame single group: average the two in-distribution 4-frame E0 halves
                assert L % CHUNK_FRAMES_S4 == 0
                n_sub = L // CHUNK_FRAMES_S4
                sub_clips = clip_curr.reshape(B * n_sub, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
                z0_sub = enc(sub_clips)[..., self.ctx_dim :].float().reshape(
                    B, n_sub, NUM_SPATIAL_TOKENS, OP_DIM
                )
                z0_curr = z0_sub.mean(dim=1, keepdim=True)  # (B, 1, 32, 384)

        return {
            "z0_curr": z0_curr.detach(),
            "ctx_reuse": ctx_reuse.detach(),
            "tgt_reuse": tgt_reuse.detach(),
        }

    def compute_lam_loss_d7b(
        self,
        b_curr: torch.Tensor,
        clip_curr: torch.Tensor,
        clip_fut_win: torch.Tensor,
        clip_neg_win: torch.Tensor,
        *,
        n_rev: int = 48,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """E37/D2/D3 LAM loss generalized cleanly to full windows `(B, L, 2, 16, 768)` -> `(B, G, 32, 768)`.

        Reuses 100% of Stage-1 `state_encoder`, `lam_full_*`, `lam_op_*`, and `lam_future_*` weights
        with exact D2/D3 loss coefficients and zero extra LAM parameters.
        """
        B, L = int(clip_curr.shape[0]), int(clip_curr.shape[1])
        G = self.num_groups
        F_g = self.frames_per_group
        assert L == self.window_frames_s4
        assert b_curr.shape == (B, G, NUM_SPATIAL_TOKENS, DINO_DIM)
        dev = clip_curr.device

        # ---- 1. Internal State Encoder TCN over all L+1 frames [k .. k+L] ----
        frames_all = torch.cat([clip_curr, clip_fut_win[:, :1]], dim=1)  # (B, L+1, 2, 16, 768)
        s_online = self.state_encoder(frames_all)
        with torch.no_grad():
            s_ema = self.state_encoder_ema(frames_all)
            s_neg_ema = self.state_encoder_ema(clip_neg_win[:, 1])

        s_neg_n = F.normalize(s_neg_ema, dim=-1, eps=1e-6)
        l_tcn_acc = b_curr.new_zeros(())
        far_shift = max(3, (L + 1) // 2)
        for tau in range(L):
            q_s = F.normalize(s_online[:, tau], dim=-1, eps=1e-6)
            k_pos = F.normalize(s_ema[:, tau + 1], dim=-1, eps=1e-6)
            far_tau = (tau + far_shift) % (L + 1)
            k_far = F.normalize(s_ema[:, far_tau], dim=-1, eps=1e-6)
            logits_b = (q_s @ k_pos.T) / 0.10
            logit_far = (q_s * k_far).sum(dim=-1, keepdim=True) / 0.10
            logit_epneg = (q_s * s_neg_n).sum(dim=-1, keepdim=True) / 0.10
            logits_all = torch.cat([logits_b, logit_far, logit_epneg], dim=1)
            l_tcn_acc = l_tcn_acc + F.cross_entropy(logits_all, torch.arange(B, device=dev))
        l_state_tcn = l_tcn_acc / float(L)
        l_state_vic, _, _ = compute_vicreg_loss(
            s_online[:, :L].reshape(B * L, self.state_dim),
            std_target=0.80,
            cov_weight=0.04,
        )
        l_state = 0.50 * l_state_tcn + 0.25 * l_state_vic

        # ---- 2. Per-Group Self-Generated Latent State Transition Targets ----
        z_ctx = self.extract_z_ctx(b_curr).float()  # (B, G, 32, 384)
        z_op = self.extract_z_op(b_curr).float()    # (B, G, 32, 384)

        l_dyn_full_acc = b_curr.new_zeros(())
        l_dyn_op_acc = b_curr.new_zeros(())
        nce_op_acc = b_curr.new_zeros(())
        ds_rms_list = []
        z_op_bots = []

        for g in range(G):
            t0 = g * F_g
            with torch.no_grad():
                s0_g = s_ema[:, t0]
                if F_g <= CHUNK_FRAMES_S4:
                    n_st = F_g
                    s_steps_g = s_ema[:, t0 + 1 : t0 + 1 + F_g]  # (B, F_g, 256)
                else:
                    # Compact G=1, L=8: 4 evenly spaced checkpoints [2, 4, 6, 8]
                    n_st = CHUNK_FRAMES_S4
                    ckpts = [t0 + int(round((i + 1) * F_g / CHUNK_FRAMES_S4)) for i in range(CHUNK_FRAMES_S4)]
                    s_steps_g = s_ema[:, ckpts]
                ds_raw = s_steps_g - s0_g[:, None, :]
                ds_rms = ds_raw.square().mean().sqrt().clamp_min(0.05)
                ds_tgt = ds_raw / ds_rms
                s_end_n = F.normalize(s_steps_g[:, n_st - 1], dim=-1, eps=1e-6)
                s0_n = F.normalize(s0_g, dim=-1, eps=1e-6)
                ds_rms_list.append(ds_rms)

            def _dyn_pred_loss_g(pred_ds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                p = pred_ds[:, :n_st]
                mse = (p - ds_tgt).square().mean()
                cos_l = (1.0 - F.cosine_similarity(p, ds_tgt, dim=-1, eps=1e-6)).mean()
                pred_end_n = F.normalize(s0_g + ds_rms * p[:, n_st - 1], dim=-1, eps=1e-6)
                logits_b = (pred_end_n @ s_end_n.T) / 0.12
                logit_s0 = (pred_end_n * s0_n).sum(dim=-1, keepdim=True) / 0.12
                logit_neg = (pred_end_n * s_neg_n).sum(dim=-1, keepdim=True) / 0.12
                logits_end = torch.cat([logits_b, logit_s0, logit_neg], dim=1)
                l_nce = F.cross_entropy(logits_end, torch.arange(B, device=dev))
                return mse + 0.35 * cos_l + 0.25 * l_nce, l_nce.detach()

            z_full_bot_g = self.lam_full_bot(b_curr[:, g].float())
            pred_ds_full_g = self.lam_full_pred(s0_g, z_full_bot_g)
            ld_f, _ = _dyn_pred_loss_g(pred_ds_full_g)
            l_dyn_full_acc = l_dyn_full_acc + ld_f

            z_op_bot_g = self.lam_op_bot(z_op[:, g])
            z_op_bots.append(z_op_bot_g)
            pred_ds_op_g = self.lam_op_pred(s0_g, z_op_bot_g)
            ld_o, nce_o = _dyn_pred_loss_g(pred_ds_op_g)
            l_dyn_op_acc = l_dyn_op_acc + ld_o
            nce_op_acc = nce_op_acc + nce_o

        l_dyn_full = l_dyn_full_acc / float(G)
        l_dyn_op = l_dyn_op_acc / float(G)
        nce_op = nce_op_acc / float(G)
        ds_rms_mean = torch.stack(ds_rms_list).mean()

        # ---- 3. Forward-Backward Temporal Reversal on full current window (zero future leakage) ----
        l_rev = b_curr.new_zeros(())
        m_rev = min(int(n_rev), B)
        if m_rev >= 8:
            sub_clip = clip_curr[:m_rev].flip(dims=[1])  # (m_rev, L, 2, 16, 768)
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                b_rev = self.local_encoder(sub_clip, clip_pad_mask=None)  # (m_rev, G, 32, 768)
            with torch.no_grad():
                s_rev = s_ema[:m_rev, :L].flip(dims=[1])  # [L-1, L-2, ..., 0]

            l_rev_acc = b_curr.new_zeros(())
            for g in range(G):
                t0 = g * F_g
                z_rev_op_g = self.lam_op_bot(self.extract_z_op(b_rev[:, g]).float())
                with torch.no_grad():
                    s0_r = s_rev[:, t0]
                    if F_g <= CHUNK_FRAMES_S4:
                        n_r = F_g - 1  # 2 for F_g=3, 3 for F_g=4
                        s_r_steps = s_rev[:, t0 + 1 : t0 + F_g]
                    else:
                        # Compact G=1, L=8: [5, 3, 1, 0] relative to frame 7
                        n_r = CHUNK_FRAMES_S4
                        ckpts_r = [2, 4, 6, L - 1]
                        s_r_steps = s_rev[:, ckpts_r]
                    ds_r_tgt = (s_r_steps - s0_r[:, None, :]) / ds_rms_mean
                    s_end_rn = F.normalize(s_r_steps[:, n_r - 1], dim=-1, eps=1e-6)
                    s0_rn = F.normalize(s0_r, dim=-1, eps=1e-6)
                pred_ds_r = self.lam_op_pred(s0_r, z_rev_op_g)[:, :n_r]
                mse_r = (pred_ds_r - ds_r_tgt).square().mean()
                cos_r = (1.0 - F.cosine_similarity(pred_ds_r, ds_r_tgt, dim=-1, eps=1e-6)).mean()
                pred_end_rn = F.normalize(s0_r + ds_rms_mean * pred_ds_r[:, n_r - 1], dim=-1, eps=1e-6)
                logits_r = torch.cat(
                    [(pred_end_rn @ s_end_rn.T) / 0.12, (pred_end_rn * s0_rn).sum(dim=-1, keepdim=True) / 0.12],
                    dim=1,
                )
                nce_r = F.cross_entropy(logits_r, torch.arange(m_rev, device=dev))
                l_rev_acc = l_rev_acc + (mse_r + 0.35 * cos_r + 0.25 * nce_r)
            l_rev = l_rev_acc / float(G)

        # ---- 4. Future-Window Latent Dynamics (EMA target on next non-overlapping full window) ----
        with torch.no_grad():
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                z_ema_curr = self.extract_z_op(self.local_encoder_ema(clip_curr, clip_pad_mask=None)).float()
                z_ema_fut = self.extract_z_op(self.local_encoder_ema(clip_fut_win, clip_pad_mask=None)).float()
                z_ema_neg = self.extract_z_op(self.local_encoder_ema(clip_neg_win, clip_pad_mask=None)).float()

        sp_emb = self.lam_future_spatial_emb.expand(B, -1, -1)
        l_fut_acc = b_curr.new_zeros(())
        dz_rms_list = []
        for g in range(G):
            t0 = g * F_g
            with torch.no_grad():
                s0_g = s_ema[:, t0]
                dz_ema_g = z_ema_fut[:, g] - z_ema_curr[:, g]
                dz_rms_g = dz_ema_g.square().mean().sqrt().clamp_min(0.05)
                dz_tgt_g = dz_ema_g / dz_rms_g
                z_fut_n = F.normalize(z_ema_fut[:, g].flatten(1), dim=-1, eps=1e-6)
                z_cur_n = F.normalize(z_ema_curr[:, g].flatten(1), dim=-1, eps=1e-6)
                z_neg_n = F.normalize(z_ema_neg[:, g].flatten(1), dim=-1, eps=1e-6)
                dz_rms_list.append(dz_rms_g)

            h_fut = self.lam_future_cond(torch.cat([s0_g, z_op_bots[g]], dim=-1))[:, None, :].expand(
                B, NUM_SPATIAL_TOKENS, -1
            )
            pred_dz_fut = self.lam_future_head(torch.cat([h_fut, sp_emb], dim=-1))
            l_fut_mse = (pred_dz_fut - dz_tgt_g).square().mean()
            l_fut_cos = (
                1.0 - F.cosine_similarity(pred_dz_fut.flatten(1), dz_tgt_g.flatten(1), dim=-1, eps=1e-6)
            ).mean()
            pred_z_fut_n = F.normalize((z_ema_curr[:, g] + dz_rms_g * pred_dz_fut).flatten(1), dim=-1, eps=1e-6)
            logits_fut = torch.cat(
                [
                    (pred_z_fut_n @ z_fut_n.T) / 0.12,
                    (pred_z_fut_n * z_cur_n).sum(dim=-1, keepdim=True) / 0.12,
                    (pred_z_fut_n * z_neg_n).sum(dim=-1, keepdim=True) / 0.12,
                ],
                dim=1,
            )
            l_fut_nce = F.cross_entropy(logits_fut, torch.arange(B, device=dev))
            l_fut_acc = l_fut_acc + (0.50 * l_fut_mse + 0.25 * l_fut_cos + 0.20 * l_fut_nce)
        l_future = l_fut_acc / float(G)
        dz_rms_mean = torch.stack(dz_rms_list).mean()

        # ---- 5. Compact Manifold Regularization across ALL G*32 tokens ----
        l_vic_op, _, _ = compute_vicreg_loss(
            z_op.reshape(B * G * NUM_SPATIAL_TOKENS, self.op_dim), std_target=0.50, cov_weight=0.005
        )
        l_vic_ctx, _, _ = compute_vicreg_loss(
            z_ctx.reshape(B * G * NUM_SPATIAL_TOKENS, self.ctx_dim), std_target=0.50, cov_weight=0.005
        )
        l_vic = l_vic_op + 0.50 * l_vic_ctx
        l_ctx_l2 = 0.003 * z_ctx.square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()

        total = (
            l_state
            + 0.70 * l_dyn_full
            + 0.70 * l_dyn_op
            + 0.35 * l_rev
            + 0.35 * l_future
            + 0.04 * l_vic
            + l_ctx_l2
            + l_op_l2
        )
        stats = {
            "lam_total": total.detach(),
            "lam_state_tcn": l_state_tcn.detach(),
            "lam_dyn_full": l_dyn_full.detach(),
            "lam_dyn_op": l_dyn_op.detach(),
            "lam_end_nce": nce_op.detach(),
            "lam_rev": l_rev.detach(),
            "lam_future": l_future.detach(),
            "lam_vic": l_vic.detach(),
            "lam_ds_rms": ds_rms_mean.detach(),
            "lam_dz_rms": dz_rms_mean.detach(),
        }
        return total, stats

    def compute_anticollapse_reg(self, b_curr: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Variance / Covariance Anti-Collapse Regularization over `(B, G, 32, 768)`."""
        z_ctx = self.extract_z_ctx(b_curr).float()
        z_op = self.extract_z_op(b_curr).float()
        l_vic_op, l_var, l_cov = compute_vicreg_loss(
            z_op.reshape(-1, self.op_dim), std_target=0.50, cov_weight=0.01
        )
        l_vic_ctx, _, _ = compute_vicreg_loss(
            z_ctx.reshape(-1, self.ctx_dim), std_target=0.50, cov_weight=0.01
        )
        l_l2 = 0.003 * (z_op.square().mean() + z_ctx.square().mean())
        total = l_vic_op + 0.50 * l_vic_ctx + l_l2
        return total, {
            "reg_vic": l_vic_op.detach(),
            "reg_var": l_var.detach(),
            "reg_cov": l_cov.detach(),
            "reg_ctx": l_vic_ctx.detach(),
        }

    def forward(
        self,
        *,
        clip_curr: torch.Tensor,
        clip_fut: torch.Tensor,
        clip_neg: torch.Tensor,
        ep_local: torch.Tensor,
        task_local_diag: Optional[torch.Tensor] = None,
        w_lam: float,
        w_reuse: float,
        reuse_active: bool,
        reuse_self_weight: float,
        w_anchor: float,
        w_reg: float,
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        """Full forward pass for D7.B full-window training.

        Args:
            clip_curr: `(B, L, 2, 16, 768)` current behavior window `[k .. k+L-1]`.
            clip_fut : `(B, L, 2, 16, 768)` next non-overlapping window `[k+L .. k+2L-1]`,
                       whose first 4 frames `clip_fut[:, :4]` are the exact post-window 16f E0 target.
            clip_neg : `(B, L, 2, 16, 768)` distant same-episode negative window.
        """
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr = self.local_encoder(clip_curr, clip_pad_mask=None)  # (B, G, 32, 768)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()  # (B, G, 32, 384)
        zero = z_op_local.new_zeros(())

        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss_d7b(
                b_curr, clip_curr, clip_fut, clip_neg, n_rev=48
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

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
            "n_eff_neighbors": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            # Post-window next 16 original frames = first 4 s4-frames of clip_fut ([k+L .. k+L+3])
            clip_fut_4 = clip_fut[:, :CHUNK_FRAMES_S4]
            anc = self.encode_d7b_anchor_signals(clip_curr, clip_fut_4)
            z0_local = anc["z0_curr"]     # (B, G, 32, 384)
            ctx_local = anc["ctx_reuse"]  # (B, 32, 384) — window frame-0 static ONLY
            tgt_local = anc["tgt_reuse"]  # (B, 32, 384) — post-window 16f E0 dynamic target

            if reuse_active and w_reuse > 0.0:
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    tgt_local, top_k=self.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                )
                B, K_act = top_idx.shape
                G = self.num_groups
                # Soft saliency gate applied to all G groups of the window
                z_op_g = z_op_local * gate[:, None, :, None]  # (B, G, 32, 384)
                # Permute to (B, 32, G, 384) and gather Top-K active cells -> (B*K_act, G, 384)
                z_sp = z_op_g.permute(0, 2, 1, 3)  # (B, 32, G, 384)
                idx_g = top_idx[:, :, None, None].expand(B, K_act, G, OP_DIM)
                z_route_cells = z_sp.gather(1, idx_g).reshape(B * K_act, G, OP_DIM)

                idx_1 = top_idx[:, :, None].expand(B, K_act, OP_DIM)
                ctx_cells = ctx_local.gather(1, idx_1).reshape(B * K_act, OP_DIM)
                tgt_cells = tgt_local.gather(1, idx_1).reshape(B * K_act, OP_DIM)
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

        total_loss = weighted_lam + weighted_reu + weighted_anc + weighted_reg
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_reu": raw_reu,
            "weighted_reu": weighted_reu,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "reu_stats": reu_stats,
        }


class D7BFrozenBehaviorEncoder(nn.Module):
    """Inference-only wrapper for D7.B `encoder_ema.pt` exporting non-overlapping `(M_win*G, 32, 768)`."""

    def __init__(
        self,
        local_encoder: D7BSpatialBehaviorEncoder,
        *,
        window_frames_s4: int,
        num_groups: int,
        active_cell_reuse: bool = True,
        anchor_encoder: Optional[D2SpatialBehaviorEncoder] = None,
        target_y_rms: float = 1.0,
        static_alpha: float = STATIC_ALPHA,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.window_frames_s4 = int(window_frames_s4)
        self.num_groups = int(num_groups)
        self.frames_per_group = self.window_frames_s4 // self.num_groups
        self.active_cell_reuse = bool(active_cell_reuse)
        self.struct_code = False
        self.anchor_encoder = anchor_encoder
        self.target_y_rms = float(target_y_rms)
        self.static_alpha = float(static_alpha)
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_floor = float(bg_floor)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward_windows(
        self,
        clip_win: torch.Tensor,
        clip_fut_4: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Encode `(B, L, 2, 16, 768)` -> dict with `b_full (B, G, 32, 768)`, `z_ctx`, `z_op`, `gate`, `top_idx`."""
        dev = next(self.local_encoder.parameters()).device
        cc = clip_win.to(device=dev, dtype=torch.float32)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_raw = self.local_encoder(cc, clip_pad_mask=None).float()  # (B, G, 32, 768)
        z_ctx = b_raw[..., :CTX_DIM]
        z_op = b_raw[..., CTX_DIM:]

        gate: Optional[torch.Tensor] = None
        top_idx: Optional[torch.Tensor] = None
        if self.active_cell_reuse and self.anchor_encoder is not None and clip_fut_4 is not None:
            cf = clip_fut_4[:, :CHUNK_FRAMES_S4].to(device=dev, dtype=torch.float32)
            sf = make_static_twin_p4x4(cf, None)
            with amp_ctx:
                z0_fut = self.anchor_encoder(cf)[..., CTX_DIM:].float()
                c0_fut = self.anchor_encoder(sf)[..., CTX_DIM:].float()
            tgt = (z0_fut - self.static_alpha * c0_fut) / max(self.target_y_rms, 1e-3)
            gate, top_idx, _, _ = compute_self_supervised_saliency(
                tgt, top_k=self.top_k_active_cells, bg_floor=self.bg_floor
            )
            z_op = z_op * gate[:, None, :, None]

        b_full = torch.cat([z_ctx, z_op], dim=-1)  # (B, G, 32, 768)
        return {
            "b_full": b_full,
            "z_ctx": z_ctx,
            "z_op": z_op,
            "gate": gate,
            "top_idx": top_idx,
        }

    @torch.inference_mode()
    def encode_s4_episode_to_chunks(
        self,
        s4_feats: torch.Tensor,
        *,
        batch_chunks: int = 128,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        """Encode one demo episode `(L_s4, 2, 16, 768)` -> `(M_win * G, 32, 768)` non-overlapping blocks."""
        ln = int(s4_feats.shape[0])
        L = self.window_frames_s4
        G = self.num_groups
        m_win = (ln + L - 1) // L
        starts = torch.arange(m_win, dtype=torch.long) * L
        step_w = torch.arange(L, dtype=torch.long)[None, :]
        safe_c = (starts[:, None] + step_w).clamp_max(ln - 1)

        dev = next(self.local_encoder.parameters()).device
        chunks_c = s4_feats[safe_c].to(device=dev, dtype=torch.float32)

        chunks_f = None
        if self.active_cell_reuse:
            step_f = torch.arange(CHUNK_FRAMES_S4, dtype=torch.long)[None, :]
            safe_f = (starts[:, None] + L + step_f).clamp_max(ln - 1)
            chunks_f = s4_feats[safe_f].to(device=dev, dtype=torch.float32)

        outs = []
        for s in range(0, m_win, batch_chunks):
            e = min(s + batch_chunks, m_win)
            cf_b = chunks_f[s:e] if chunks_f is not None else None
            res = self.forward_windows(chunks_c[s:e], cf_b)
            outs.append(res["b_full"].float().reshape((e - s) * G, NUM_SPATIAL_TOKENS, DINO_DIM))
        return torch.cat(outs, dim=0).contiguous()


def load_frozen_d7b_encoder(
    ckpt_path: Any,
    device: torch.device | str = "cuda",
) -> Tuple[D7BFrozenBehaviorEncoder, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    L = int(cfg["window_frames_s4"])
    G = int(cfg["num_groups"])
    local_enc = D7BSpatialBehaviorEncoder(
        window_frames_s4=L,
        num_groups=G,
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=ENC_FFN_DIM,
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
    )
    local_enc.load_state_dict(pl["encoder_state_dict"], strict=True)

    active_cell_reuse = bool(cfg.get("active_cell_reuse", True))
    anchor_enc = None
    if active_cell_reuse and "anchor_encoder_state_dict" in pl:
        anchor_enc = D2SpatialBehaviorEncoder(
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

    wrapper = D7BFrozenBehaviorEncoder(
        local_encoder=local_enc,
        window_frames_s4=L,
        num_groups=G,
        active_cell_reuse=active_cell_reuse,
        anchor_encoder=anchor_enc,
        target_y_rms=float(pl.get("target_y_rms", 1.0)),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=float(cfg.get("bg_floor", BG_SALIENCY_FLOOR)),
    )
    wrapper.to(torch.device(device)).eval()
    return wrapper, pl


def load_d7b_full_model_ema(
    full_ckpt: Any,
    device: torch.device | str = "cuda",
) -> D7BBehaviorModel:
    pl = torch.load(full_ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    L = int(cfg["window_frames_s4"])
    G = int(cfg["num_groups"])
    dev = torch.device(device)
    m = D7BBehaviorModel(
        window_frames_s4=L,
        num_groups=G,
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        init_seed=int(cfg.get("seed", 42)),
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        state_dim=STATE_DIM,
        top_k_donors=int(cfg.get("top_k_donors", CELL_TOP_K_DONORS)),
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        dropout=0.0,
    ).to(dev)
    m.load_state_dict(pl["model"], strict=True)
    # Apply EMA shadow weights onto trainable params
    trainable = [p for p in m.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow), f"EMA len mismatch: {len(trainable)} vs {len(shadow)}"
    with torch.no_grad():
        for p, s in zip(trainable, shadow):
            p.data.copy_(s.to(device=dev, dtype=p.dtype))
    m.eval()
    return m
