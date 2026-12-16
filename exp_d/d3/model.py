"""D3 Model: Active-Cell Coordinate-Decoupled Reuse & FSQ+Geometry Residual Factorization.

Implements the controlled 2x2 matrix on top of the locked D2 DINO-32 base:
  - `d3_cell_reuse`  : Active Cell Reuse ON,  StructCode OFF
  - `d3_struct_code` : Active Cell Reuse OFF, StructCode ON
  - `d3_full`        : Active Cell Reuse ON,  StructCode ON
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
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
    D2BehaviorModel,
    D2SpatialBehaviorEncoder,
    SpatialTokenProjector,
    make_static_twin_p4x4,
    module_sha256,
)

from . import (
    BG_SALIENCY_FLOOR,
    FSQ_LEVELS,
    GEOM_DIM,
    PROTO_DIM,
    TOP_K_ACTIVE_CELLS,
)
from .fsq import D3StructCodeBottleneck


def compute_self_supervised_saliency(
    tgt_reuse: torch.Tensor,
    *,
    top_k: int = TOP_K_ACTIVE_CELLS,
    bg_floor: float = BG_SALIENCY_FLOOR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute self-supervised interaction saliency `s_{t,c} = ||y^{op}_{t,c}||_2` and Soft Gate.

    Args:
        tgt_reuse: `(B, 32, 384)` Frozen Anchor Future Dynamic Target `y^{op}_{t,c}`.
    Returns:
        gate     : `(B, 32)` soft saliency gate in `(0, 1]`.
        top_idx  : `(B, top_k)` original spatial cell indices in `[0, 31]`.
        is_top   : `(B, 32)` bool mask of Top-K active cells.
        s_norm   : `(B, 32)` block-normalized saliency energy in `(0, 1]`.
    """
    s_raw = tgt_reuse.float().norm(dim=-1)  # (B, 32)
    s_norm = s_raw / s_raw.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
    _, top_idx = torch.topk(s_raw, k=int(top_k), dim=-1, sorted=True)
    is_top = torch.zeros_like(s_raw, dtype=torch.bool).scatter_(1, top_idx, True)
    gate = torch.where(is_top, s_norm, float(bg_floor) * s_norm)
    return gate, top_idx, is_top, s_norm


def detrend_2d_spatial_position(
    z_cell: torch.Tensor,
    spatial_idx: torch.Tensor,
    num_positions: int = NUM_PATCHES_4X4,
) -> torch.Tensor:
    """Strip static 2D `(row, col)` positional bias from cell descriptors before Router matching."""
    zf = z_cell.float()
    sums = torch.zeros((num_positions, zf.shape[-1]), device=zf.device, dtype=torch.float32)
    cnts = torch.zeros((num_positions, 1), device=zf.device, dtype=torch.float32)
    sums.index_add_(0, spatial_idx, zf)
    cnts.index_add_(0, spatial_idx, torch.ones((zf.shape[0], 1), device=zf.device, dtype=torch.float32))
    means = (sums / cnts.clamp_min(1.0)).detach()
    return zf - means[spatial_idx]


class D3CellFuturePredictor(nn.Module):
    """Per-cell FiLM Future Dynamic Predictor for Active-Cell-Level Reuse.

    Combines Donor's local reusable behavior (`z_op_donor` or `z_proto_donor`) with
    Query's own initial static context (`ctx_cell`), Query's own continuous geometry residual
    (`z_geom_cell` when StructCode is ON), and Query's original spatial coordinate (`cell_id`).
    """

    def __init__(
        self,
        ctx_dim: int = OP_DIM,
        donor_dim: int = OP_DIM,
        geom_dim: int = 0,
        out_dim: int = OP_DIM,
        hidden_dim: int = 512,
        num_cells: int = NUM_SPATIAL_TOKENS,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.donor_dim = int(donor_dim)
        self.geom_dim = int(geom_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)

        q_in_dim = self.ctx_dim + self.geom_dim
        self.q_proj = nn.Sequential(
            nn.LayerNorm(q_in_dim),
            nn.Linear(q_in_dim, self.hidden_dim),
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
        donor_cell: torch.Tensor,
        cell_id: torch.Tensor,
        geom_cell: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_in = ctx_cell.float() if self.geom_dim == 0 else torch.cat([ctx_cell.float(), geom_cell.float()], dim=-1)
        hc = self.q_proj(q_in) + self.pos_emb(cell_id)
        hd = self.d_proj(donor_cell.float())
        gamma, beta = self.film(hd).chunk(2, dim=-1)
        h = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd
        return self.head(h)


class D3CellReuseModule(nn.Module):
    """Cross-Position Active-Cell Global Router + Per-Cell FiLM Future Predictor."""

    def __init__(
        self,
        router_dim: int = OP_DIM,
        geom_dim: int = 0,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = 16,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.router_dim = int(router_dim)
        self.geom_dim = int(geom_dim)
        self.proj_dim = int(proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.top_k_donors = int(top_k_donors)
        self.top1_reuse_weight = float(top1_reuse_weight)

        self.q_proj = nn.Sequential(
            nn.LayerNorm(self.router_dim),
            nn.Linear(self.router_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.proj_dim),
        )
        self.k_proj = nn.Sequential(
            nn.LayerNorm(self.router_dim),
            nn.Linear(self.router_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.proj_dim),
        )
        self.cam_emb = nn.Embedding(NUM_CAMERAS, self.proj_dim)
        nn.init.normal_(self.cam_emb.weight, mean=0.0, std=0.02)
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.forward_pred = D3CellFuturePredictor(
            ctx_dim=OP_DIM,
            donor_dim=self.router_dim,
            geom_dim=self.geom_dim,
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
        """Cross-position Global Router: strips 2D (row, col) pos, preserves Camera ID, excludes same episode."""
        sp_q = cell_query % NUM_PATCHES_4X4
        sp_d = cell_donor % NUM_PATCHES_4X4
        cam_q = cell_query // NUM_PATCHES_4X4
        cam_d = cell_donor // NUM_PATCHES_4X4

        zq_det = detrend_2d_spatial_position(z_query, sp_q)
        zd_det = detrend_2d_spatial_position(z_donor, sp_d)

        qn = F.normalize(self.q_proj(zq_det) + self.cam_emb(cam_q), dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(zd_det) + self.cam_emb(cam_d), dim=-1, eps=1e-6)

        valid = ep_query.to(qn.device)[:, None] != ep_donor.to(kn.device)[None, :]
        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = torch.ones_like(valid)
            if z_query.shape[0] == z_donor.shape[0]:
                fallback = ~torch.eye(z_query.shape[0], device=valid.device, dtype=torch.bool)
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
        one_hot = F.one_hot(top1_idx, num_classes=z_donor.shape[0]).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())

        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(z_donor.shape[0]))).sum()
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
        geom_local: Optional[torch.Tensor] = None,
        task_local_diag: Optional[torch.Tensor] = None,
        task_global_diag: Optional[torch.Tensor] = None,
        self_weight: float = 0.0,
        null_weight: float = 0.25,
        bal_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zl = z_local.float()
        zg = z_global.float()
        cl = ctx_local.float()
        tgt = tgt_local.float()
        gl = geom_local.float() if geom_local is not None else None

        W, W_st, _, l_bal, top1_idx = self.compute_relation_weights(
            zl, zg, cell_local, cell_global, ep_local, ep_global
        )
        z_tilde_soft = W @ zg

        pred_soft = self.forward_pred(cl, z_tilde_soft, cell_local, gl)
        l_soft = self.per_cell_pred_loss(pred_soft, tgt).mean()

        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = W_st @ zg
            pred_t1 = self.forward_pred(cl, z_tilde_t1, cell_local, gl)
            l_top1 = self.per_cell_pred_loss(pred_t1, tgt).mean()

        gl_det = gl.detach() if gl is not None else None
        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl), cell_local, gl_det)
        l_null = self.per_cell_pred_loss(pred_null, tgt).mean()

        if self_weight > 0.0:
            pred_self = self.forward_pred(cl, zl, cell_local, gl)
            l_self = self.per_cell_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                pred_self = self.forward_pred(cl, zl.detach(), cell_local, gl_det)
                l_self_diag = self.per_cell_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + self.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        total = term_pred + term_self + null_weight * l_null + bal_weight * l_bal

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = W.max(dim=-1).values.mean()
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = 1.0 - (pred_soft - tgt).square().mean() / tgt_var
            null_r2 = 1.0 - (pred_null - tgt).square().mean() / tgt_var

            sp_q = cell_local % NUM_PATCHES_4X4
            sp_d = cell_global % NUM_PATCHES_4X4
            cam_q = cell_local // NUM_CAMERAS if False else (cell_local // NUM_PATCHES_4X4)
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
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
        }
        return total, stats


class D3StructChunkFuturePredictor(nn.Module):
    """Chunk-level FiLM Predictor for D3-StructCode (Active Cell Reuse OFF, StructCode ON).

    Donor provides ONLY `z_proto_donor` (192D); Query provides frame-0 static `ctx_tok` (384D).
    Query's 4-frame continuous `z_geom` is deliberately excluded from the Reuse Predictor so it
    cannot shortcut `L_reuse`; instead `LAM + Anchor` supervise full `[z_proto, z_geom]`.
    """

    def __init__(
        self,
        ctx_dim: int = OP_DIM,
        proto_dim: int = PROTO_DIM,
        geom_dim: int = 0,
        out_dim: int = OP_DIM,
        hidden_dim: int = 512,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.c_proj = nn.Sequential(
            nn.LayerNorm(int(ctx_dim)),
            nn.Linear(int(ctx_dim), int(hidden_dim)),
            nn.GELU(),
        )
        self.d_proj = nn.Sequential(
            nn.LayerNorm(int(proto_dim)),
            nn.Linear(int(proto_dim), int(hidden_dim)),
            nn.GELU(),
        )
        self.d_global = nn.Linear(int(hidden_dim), int(hidden_dim))
        self.film = nn.Linear(int(hidden_dim), 2 * int(hidden_dim))
        self.head = nn.Sequential(
            nn.LayerNorm(int(hidden_dim)),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )

    def forward(
        self,
        ctx_tok: torch.Tensor,
        geom_tok: Optional[torch.Tensor],
        donor_proto: torch.Tensor,
    ) -> torch.Tensor:
        hc = self.c_proj(ctx_tok.float())
        hd_loc = self.d_proj(donor_proto.float())
        hd = hd_loc + self.d_global(hd_loc.mean(dim=1, keepdim=True))
        gamma, beta = self.film(hd).chunk(2, dim=-1)
        h = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd
        return self.head(h)


class D3StructChunkReuseModule(nn.Module):
    """Chunk-level Global Router using ONLY `z_proto` (192D) for D3-StructCode."""

    def __init__(
        self,
        proto_dim: int = PROTO_DIM,
        geom_dim: int = GEOM_DIM,
        num_tokens: int = NUM_SPATIAL_TOKENS,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = 16,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.proto_dim = int(proto_dim)
        self.geom_dim = int(geom_dim)
        self.num_tokens = int(num_tokens)
        self.proj_dim = int(proj_dim)
        self.top_k_donors = int(top_k_donors)
        self.top1_reuse_weight = float(top1_reuse_weight)

        self.q_proj = SpatialTokenProjector(
            in_dim=self.proto_dim, out_dim=self.proj_dim, token_hidden=64, num_tokens=self.num_tokens
        )
        self.k_proj = SpatialTokenProjector(
            in_dim=self.proto_dim, out_dim=self.proj_dim, token_hidden=64, num_tokens=self.num_tokens
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.forward_pred = D3StructChunkFuturePredictor(
            ctx_dim=OP_DIM,
            proto_dim=self.proto_dim,
            geom_dim=self.geom_dim,
            out_dim=OP_DIM,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    @staticmethod
    def per_sample_pred_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float()
        t = target.float()
        mse = (p - t).square().mean(dim=(-2, -1))
        cos = F.cosine_similarity(p.flatten(1), t.flatten(1), dim=-1, eps=1e-6)
        return mse + 0.25 * (1.0 - cos)

    def compute_relation_weights(
        self,
        z_proto_q: torch.Tensor,
        z_proto_d: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        *,
        top_k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zq = z_proto_q.float()
        zd = z_proto_d.float()
        B_q, N_d = zq.shape[0], zd.shape[0]
        qn = F.normalize(self.q_proj(zq), dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(zd), dim=-1, eps=1e-6)

        valid = ep_query.to(qn.device)[:, None] != ep_donor.to(kn.device)[None, :]
        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = torch.ones_like(valid)
            if B_q == N_d:
                fallback = ~torch.eye(B_q, device=valid.device, dtype=torch.bool)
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
        z_proto_local: torch.Tensor,
        z_proto_global: torch.Tensor,
        z_geom_local: torch.Tensor,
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
        zl = z_proto_local.float()
        zg = z_proto_global.float()
        gl = z_geom_local.float()
        cl = ctx_local.float()
        tgt = tgt_local.float()

        W, W_st, _, l_bal, top1_idx = self.compute_relation_weights(zl, zg, ep_local, ep_global)
        z_tilde_soft = torch.einsum("bn,nsd->bsd", W, zg)

        pred_soft = self.forward_pred(cl, gl, z_tilde_soft)
        l_soft = self.per_sample_pred_loss(pred_soft, tgt).mean()

        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = torch.einsum("bn,nsd->bsd", W_st, zg)
            pred_t1 = self.forward_pred(cl, gl, z_tilde_t1)
            l_top1 = self.per_sample_pred_loss(pred_t1, tgt).mean()

        pred_null = self.forward_pred(cl.detach(), gl.detach(), torch.zeros_like(zl))
        l_null = self.per_sample_pred_loss(pred_null, tgt).mean()

        if self_weight > 0.0:
            pred_self = self.forward_pred(cl, gl, zl)
            l_self = self.per_sample_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                pred_self = self.forward_pred(cl, gl.detach(), zl.detach())
                l_self_diag = self.per_sample_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + self.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        total = term_pred + term_self + null_weight * l_null + bal_weight * l_bal

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = W.max(dim=-1).values.mean()
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = 1.0 - (pred_soft - tgt).square().mean() / tgt_var
            null_r2 = 1.0 - (pred_null - tgt).square().mean() / tgt_var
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
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
        }
        return total, stats


class D3BehaviorModel(D2BehaviorModel):
    """D3 Behavior Model extending D2BehaviorModel with Active-Cell Reuse & StructCode FSQ."""

    def __init__(
        self,
        *,
        active_cell_reuse: bool = True,
        struct_code: bool = False,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        fsq_levels: Tuple[int, ...] = FSQ_LEVELS,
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
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=top_k_donors,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.active_cell_reuse = bool(active_cell_reuse)
        self.struct_code = bool(struct_code)
        self.top_k_active_cells = int(top_k_active_cells)
        self.fsq_levels = tuple(int(l) for l in fsq_levels)

        if self.struct_code:
            self.struct_bottleneck = D3StructCodeBottleneck(
                proto_dim=PROTO_DIM, geom_dim=GEOM_DIM, levels=self.fsq_levels
            )
            self.struct_bottleneck_ema = copy.deepcopy(self.struct_bottleneck)
            for p in self.struct_bottleneck_ema.parameters():
                p.requires_grad_(False)
            self.struct_bottleneck_ema.eval()
        else:
            self.struct_bottleneck = None
            self.struct_bottleneck_ema = None

        # Replace D2 chunk reuse_module with appropriate D3 reuse_module
        # Note: geom_dim=0 in Reuse Predictor so 4-frame z_geom cannot shortcut z_proto in L_reuse;
        # z_geom is instead supervised by LAM + Anchor on full [z_proto, z_geom].
        if self.active_cell_reuse:
            router_dim = PROTO_DIM if self.struct_code else OP_DIM
            self.reuse_module = D3CellReuseModule(
                router_dim=router_dim,
                geom_dim=0,
                proj_dim=256,
                hidden_dim=512,
                top_k_donors=int(top_k_donors),
                init_temp=float(init_temp),
                top1_reuse_weight=float(top1_reuse_weight),
                dropout=float(dropout),
            )
        elif self.struct_code:
            self.reuse_module = D3StructChunkReuseModule(
                proto_dim=PROTO_DIM,
                geom_dim=0,
                num_tokens=NUM_SPATIAL_TOKENS,
                proj_dim=256,
                hidden_dim=512,
                top_k_donors=int(top_k_donors),
                init_temp=float(init_temp),
                top1_reuse_weight=float(top1_reuse_weight),
                dropout=float(dropout),
            )

    @torch.no_grad()
    def update_internal_ema(self, decay: float = 0.996) -> None:
        super().update_internal_ema(decay=decay)
        if self.struct_bottleneck is not None and self.struct_bottleneck_ema is not None:
            for p_ema, p in zip(self.struct_bottleneck_ema.parameters(), self.struct_bottleneck.parameters()):
                p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def apply_struct_code(
        self, b_raw: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Apply FSQ+Geometry factorization to `(B, 32, 768)` if `struct_code=True`."""
        z_ctx = self.extract_z_ctx(b_raw)
        z_op_raw = self.extract_z_op(b_raw)
        if not self.struct_code or self.struct_bottleneck is None:
            return b_raw, None, None, None
        z_op_struct, z_proto, z_geom, code_idx = self.struct_bottleneck(z_op_raw)
        b_out = torch.cat([z_ctx, z_op_struct], dim=-1)
        return b_out, z_proto, z_geom, code_idx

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
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_raw = self.encode_local_behavior(clip_curr, pad_curr)
        b_curr, z_proto_tok, z_geom_tok, code_idx = self.apply_struct_code(b_raw)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=48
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
        }
        fsq_stats: Dict[str, float] = {}
        if self.struct_code and code_idx is not None and self.struct_bottleneck is not None:
            fsq_stats = self.struct_bottleneck.fsq.compute_code_stats(code_idx)

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
                if self.active_cell_reuse:
                    gate, top_idx, _, _ = compute_self_supervised_saliency(
                        tgt_local, top_k=self.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                    )
                    B, K_act = top_idx.shape
                    if self.struct_code:
                        assert z_proto_tok is not None and z_geom_tok is not None
                        z_proto_g = z_proto_tok.float() * gate.unsqueeze(-1)
                        z_geom_g = z_geom_tok.float() * gate.unsqueeze(-1)
                        z_route_cells = z_proto_g.gather(
                            1, top_idx[..., None].expand(B, K_act, PROTO_DIM)
                        ).reshape(B * K_act, PROTO_DIM)
                        geom_cells = z_geom_g.gather(
                            1, top_idx[..., None].expand(B, K_act, GEOM_DIM)
                        ).reshape(B * K_act, GEOM_DIM)
                    else:
                        z_op_g = z_op_local * gate.unsqueeze(-1)
                        z_route_cells = z_op_g.gather(
                            1, top_idx[..., None].expand(B, K_act, OP_DIM)
                        ).reshape(B * K_act, OP_DIM)
                        geom_cells = None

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
                        geom_local=geom_cells,
                        task_local_diag=task_cells,
                        task_global_diag=task_cells,
                        self_weight=reuse_self_weight,
                        null_weight=0.25,
                        bal_weight=0.05,
                    )
                else:
                    assert self.struct_code and z_proto_tok is not None and z_geom_tok is not None
                    raw_reu, reu_stats = self.reuse_module.forward_loss(
                        z_proto_tok.float(),
                        z_proto_tok.float(),
                        z_geom_tok.float(),
                        ep_local,
                        ep_local,
                        ctx_local,
                        tgt_local,
                        task_local_diag=task_local_diag,
                        task_global_diag=task_local_diag,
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
            "fsq_stats": fsq_stats,
        }


class D3FrozenBehaviorEncoder(nn.Module):
    """Inference-only wrapper for D3 `encoder_ema.pt` (encode_s4_episode_to_chunks & diagnostics)."""

    def __init__(
        self,
        local_encoder: D2SpatialBehaviorEncoder,
        *,
        active_cell_reuse: bool = False,
        struct_code: bool = False,
        struct_bottleneck: Optional[D3StructCodeBottleneck] = None,
        anchor_encoder: Optional[D2SpatialBehaviorEncoder] = None,
        target_y_rms: float = 1.0,
        static_alpha: float = STATIC_ALPHA,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
    ):
        super().__init__()
        self.local_encoder = local_encoder
        self.active_cell_reuse = bool(active_cell_reuse)
        self.struct_code = bool(struct_code)
        self.struct_bottleneck = struct_bottleneck
        self.anchor_encoder = anchor_encoder
        self.target_y_rms = float(target_y_rms)
        self.static_alpha = float(static_alpha)
        self.top_k_active_cells = int(top_k_active_cells)
        self.bg_floor = float(bg_floor)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward_chunks(
        self,
        clip_curr: torch.Tensor,
        clip_fut: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Encode `(B, 4, 2, 16, 768)` -> dict with `b_full`, `z_ctx`, `z_op`, `z_proto`, `z_geom`, `gate`, `top_idx`, `code_idx`."""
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

        z_proto: Optional[torch.Tensor] = None
        z_geom: Optional[torch.Tensor] = None
        code_idx: Optional[torch.Tensor] = None
        if self.struct_code and self.struct_bottleneck is not None:
            z_op, z_proto, z_geom, code_idx = self.struct_bottleneck(z_op)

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
            z_op = z_op * gate.unsqueeze(-1)
            if z_proto is not None:
                z_proto = z_proto * gate.unsqueeze(-1)
            if z_geom is not None:
                z_geom = z_geom * gate.unsqueeze(-1)

        b_full = torch.cat([z_ctx, z_op], dim=-1)
        return {
            "b_full": b_full,
            "z_ctx": z_ctx,
            "z_op": z_op,
            "z_proto": z_proto,
            "z_geom": z_geom,
            "gate": gate,
            "top_idx": top_idx,
            "code_idx": code_idx,
        }

    @torch.inference_mode()
    def encode_s4_episode_to_chunks(
        self,
        s4_feats: torch.Tensor,
        *,
        batch_chunks: int = 128,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        """Encode one demo episode `(L_s4, 2, 16, 768)` -> `(M, 32, 768)` float32 on encoder device."""
        ln = int(s4_feats.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base_c = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long
        )[None, :]
        safe_c = base_c.clamp_max(ln - 1)
        safe_f = (base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)

        dev = next(self.local_encoder.parameters()).device
        chunks_c = s4_feats[safe_c].to(device=dev, dtype=torch.float32)
        chunks_f = s4_feats[safe_f].to(device=dev, dtype=torch.float32) if self.active_cell_reuse else None

        outs = []
        for s in range(0, m, batch_chunks):
            e = min(s + batch_chunks, m)
            cf_b = chunks_f[s:e] if chunks_f is not None else None
            res = self.forward_chunks(chunks_c[s:e], cf_b)
            outs.append(res["b_full"].float())
        return torch.cat(outs, dim=0).contiguous()


def load_frozen_d3_encoder(
    ckpt_path: Any,
    device: torch.device | str = "cuda",
) -> Tuple[D3FrozenBehaviorEncoder, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    local_enc = D2SpatialBehaviorEncoder(
        embed_dim=DINO_DIM,
        num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
        num_heads=ENC_NUM_HEADS,
        ffn_dim=4 * DINO_DIM,
        max_frames=CHUNK_FRAMES_S4,
        num_cameras=NUM_CAMERAS,
        num_patches=NUM_PATCHES_4X4,
        dropout=0.0,
    )
    local_enc.load_state_dict(pl["encoder_state_dict"], strict=True)

    struct_code = bool(cfg.get("struct_code", False))
    struct_bot = None
    if struct_code and "struct_bottleneck_state_dict" in pl:
        struct_bot = D3StructCodeBottleneck(
            proto_dim=PROTO_DIM,
            geom_dim=GEOM_DIM,
            levels=tuple(cfg.get("fsq_levels", FSQ_LEVELS)),
        )
        struct_bot.load_state_dict(pl["struct_bottleneck_state_dict"], strict=True)

    active_cell_reuse = bool(cfg.get("active_cell_reuse", False))
    anchor_enc = None
    if active_cell_reuse and "anchor_encoder_state_dict" in pl:
        anchor_enc = D2SpatialBehaviorEncoder(
            embed_dim=DINO_DIM,
            num_st_layers=int(cfg.get("num_st_layers", ENC_NUM_ST_LAYERS)),
            num_heads=ENC_NUM_HEADS,
            ffn_dim=4 * DINO_DIM,
            max_frames=CHUNK_FRAMES_S4,
            num_cameras=NUM_CAMERAS,
            num_patches=NUM_PATCHES_4X4,
            dropout=0.0,
        )
        anchor_enc.load_state_dict(pl["anchor_encoder_state_dict"], strict=True)

    wrapper = D3FrozenBehaviorEncoder(
        local_encoder=local_enc,
        active_cell_reuse=active_cell_reuse,
        struct_code=struct_code,
        struct_bottleneck=struct_bot,
        anchor_encoder=anchor_enc,
        target_y_rms=float(pl.get("target_y_rms", 1.0)),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        bg_floor=BG_SALIENCY_FLOOR,
    )
    wrapper.to(torch.device(device)).eval()
    return wrapper, pl
