"""D13.2 Unified Multi-Dataset Behavior Model: Same-Domain vs Cross-Domain Reuse & DINO Top-2+6 Saliency.

Strictly preserves the unmodified 42.57M (`42,573,312`) `D2SpatialBehaviorEncoder`, shared across
all domains with ZERO Dataset ID Embeddings, ZERO domain-specific networks, ZERO external teachers,
and ZERO action/task supervision.

Key D13.2 additions cleanly controlled across the 5-arm matrix:
  1. Per-sample per-domain `target_y_rms` normalization keyed strictly by Query domain (`0=LIBERO`,
     `1=DROID`) inside Mixed Batches (`B=256 = 128 LIBERO + 128 DROID`).
  2. Routing scope switch (`routing_scope`):
       - `"same_domain"` (A / C): masks `domain_query == domain_donor` (LIBERO Chain <-> Combo allowed;
         LIBERO <-> DROID blocked).
       - `"global"`      (B / D): unrestricted across the full global `B=256` (`2,048` active cells)
         pool (`ep_query != ep_donor` only), enabling L<-L, L<-D, D<-L, D<-D autonomously.
     Full DDP `all_gather` of `(z_route, cell_id, ep_id, domain_id, task_id)` ensures multi-GPU
     candidate pools NEVER silently degrade to local per-GPU pools.
  3. Active-Cell saliency selection switch (`saliency_mode`):
       - `"e0_native"`   (A / B): original frozen 4K E0 future-dynamic global Top-8 saliency.
       - `"dino_top2_6"` (C / D): frozen DINOv2 adjacent-subframe L2 difference (`clip_curr[:, 1:] -
         clip_curr[:, :-1]`), cam0 independent Top-2 + cam1 independent Top-6, per-camera max
         normalization, exact `bg_floor=0.05` soft gating form. Dynamic target `tgt_reuse` and
         Anchor `L_anchor` still strictly use shared frozen 4K E0.
  4. Unified `D13_2FrozenBehaviorEncoder` applying the exact same saliency rule at export & inference
     time (with optional `apply_gating=False` for pre-gate representation diagnostics).
  5. Extended token geometry (`compute_token_geom_full`) reporting std, BOTH `EV_eRank` and `SV_eRank`,
     and anisotropy.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e37.model import ddp_all_gather_no_grad, ddp_all_gather_with_grad
from exp_d.d2.model import (
    D2SpatialBehaviorEncoder,
    make_static_twin_p4x4,
    module_sha256,
)
from exp_d.d3.model import (
    D3CellReuseModule,
    D3FrozenBehaviorEncoder,
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
)
from exp_d.d13.model import (
    D13MultiSourceModel,
    compute_router_coverage_stats,
    sdpa_cudnn_context,
)

from . import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    DINO_TOP_K_CAM0,
    DINO_TOP_K_CAM1,
    DOMAIN_DROID,
    DOMAIN_LIBERO,
    ENC_DROPOUT,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    EXPECTED_ENCODER_PARAMS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
)


def compute_token_geom_full(Z: torch.Tensor) -> Dict[str, float]:
    """Compute std, EV_eRank (eigenvalue), SV_eRank (singular-value), and cosine anisotropy on `(N, S, C)`."""
    zf = Z.detach().float()
    N, S, C = zf.shape
    flat_tok = zf.reshape(N * S, C)
    std_per_ch = flat_tok.std(dim=0, unbiased=True)
    std_mean = float(std_per_ch.mean().item())
    std_min = float(std_per_ch.min().item())

    # Token-level covariance spectrum (N*S, C)
    zc = flat_tok - flat_tok.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N * S - 1), 1.0)
    ev = torch.linalg.eigvalsh(cov.double()).clamp_min(0.0)
    p_ev = (ev / ev.sum().clamp_min(1e-12)).clamp_min(1e-12)
    ev_erank_tok = float(torch.exp(-(p_ev * torch.log(p_ev)).sum()).item())

    sv = torch.sqrt(ev.clamp_min(0.0))
    p_sv = (sv / sv.sum().clamp_min(1e-12)).clamp_min(1e-12)
    sv_erank_tok = float(torch.exp(-(p_sv * torch.log(p_sv)).sum()).item())

    # Clip-level flattened (N, S*C) anisotropy + EV_eRank + SV_eRank
    clip_vec = zf.reshape(N, S * C)
    zn = F.normalize(clip_vec, dim=-1, eps=1e-6)
    aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))
    cc = clip_vec - clip_vec.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(cc.double()).clamp_min(0.0)
    ev_c = (svals * svals).clamp_min(0.0)
    pc_ev = (ev_c / ev_c.sum().clamp_min(1e-12)).clamp_min(1e-12)
    ev_erank_clip = float(torch.exp(-(pc_ev * torch.log(pc_ev)).sum()).item())
    pc_sv = (svals / svals.sum().clamp_min(1e-12)).clamp_min(1e-12)
    sv_erank_clip = float(torch.exp(-(pc_sv * torch.log(pc_sv)).sum()).item())

    return {
        "std_mean": round(std_mean, 4),
        "std_min": round(std_min, 4),
        "ev_erank_tok": round(ev_erank_tok, 2),
        "sv_erank_tok": round(sv_erank_tok, 2),
        "ev_erank_clip": round(ev_erank_clip, 2),
        "sv_erank_clip": round(sv_erank_clip, 2),
        # Legacy key aliases for compatibility with D12/D13 tools
        "erank_tok": round(ev_erank_tok, 2),
        "erank_clip": round(ev_erank_clip, 2),
        "aniso": round(aniso, 4),
    }


def compute_dino_motion_saliency(
    clip_curr: torch.Tensor,
    *,
    top_k_cam0: int = DINO_TOP_K_CAM0,
    top_k_cam1: int = DINO_TOP_K_CAM1,
    bg_floor: float = BG_SALIENCY_FLOOR,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute frozen DINOv2 adjacent-subframe motion saliency: cam0 Top-2 + cam1 Top-6, per-camera normalized.

    Args:
        clip_curr: `(B, L, 2, 16, 768)` DINOv2 4x4 patch chunk (`L=4` standard).
    Returns:
        gate    : `(B, 32)` soft saliency gate (`s_norm` on Top-8, `bg_floor * s_norm` on Bot-24).
        top_idx : `(B, 8)` active cell indices in `[0, 31]` (2 in `0..15` + 6 in `16..31`).
        is_top  : `(B, 32)` bool mask with exact 8 True cells per sample.
        s_norm  : `(B, 32)` per-camera max-normalized saliency in `[0, 1]`.
    """
    B, L, C, P, D = clip_curr.shape
    assert C == NUM_CAMERAS and P == NUM_PATCHES_4X4, f"Unexpected clip_curr shape {tuple(clip_curr.shape)}"

    if L >= 2:
        diff = clip_curr[:, 1:].float() - clip_curr[:, :-1].float()  # (B, L-1, 2, 16, 768)
        s_raw = diff.norm(dim=-1).mean(dim=1)                        # (B, 2, 16)
    else:
        s_raw = clip_curr[:, 0].float().norm(dim=-1)                 # (B, 2, 16)

    s0 = s_raw[:, 0, :]  # (B, 16) cam0 exterior
    s1 = s_raw[:, 1, :]  # (B, 16) cam1 wrist

    s0_norm = s0 / s0.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
    s1_norm = s1 / s1.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
    s_norm = torch.cat([s0_norm, s1_norm], dim=-1)  # (B, 32)

    _, top0 = torch.topk(s0, k=int(top_k_cam0), dim=-1, sorted=True)  # (B, 2) in [0, 15]
    _, top1 = torch.topk(s1, k=int(top_k_cam1), dim=-1, sorted=True)  # (B, 6) in [0, 15]
    top_idx = torch.cat([top0, top1 + NUM_PATCHES_4X4], dim=-1)       # (B, 8) in [0, 31]

    is_top = torch.zeros((B, NUM_SPATIAL_TOKENS), device=clip_curr.device, dtype=torch.bool)
    is_top.scatter_(1, top_idx, True)
    gate = torch.where(is_top, s_norm, float(bg_floor) * s_norm)
    return gate, top_idx, is_top, s_norm


def compute_active_cell_stats_from_mask(
    gate: torch.Tensor,
    top_idx: torch.Tensor,
    is_top: torch.Tensor,
    s_norm: torch.Tensor,
) -> Dict[str, Any]:
    """Summarize camera share, foreground/background ratios, and 32-cell selection distribution."""
    with torch.no_grad():
        cam_of_top = top_idx // NUM_PATCHES_4X4
        cam0_frac = float((cam_of_top == 0).float().mean().item())
        cam1_frac = 1.0 - cam0_frac

        top8_mean_sal = float(s_norm[is_top].mean().item())
        bot24_mean_sal = float(s_norm[~is_top].mean().item())
        bot24_over_top8_raw = bot24_mean_sal / max(top8_mean_sal, 1e-8)

        gate_top = float(gate[is_top].mean().item())
        gate_bot = float(gate[~is_top].mean().item())
        bot24_over_top8_gated = gate_bot / max(gate_top, 1e-8)

        counts = torch.bincount(top_idx.reshape(-1), minlength=NUM_SPATIAL_TOKENS).float()
        probs = (counts / counts.sum().clamp_min(1.0)).clamp_min(1e-12)
        spatial_ent = float(-(probs * probs.log()).sum().item())
        spatial_eff_cells = float(math.exp(spatial_ent))

    return {
        "cam0_top8_frac": round(cam0_frac, 4),
        "cam1_top8_frac": round(cam1_frac, 4),
        "bot24_over_top8_raw_sal": round(bot24_over_top8_raw, 4),
        "bot24_over_top8_gated": round(bot24_over_top8_gated, 4),
        "spatial_entropy": round(spatial_ent, 4),
        "spatial_eff_cells": round(spatial_eff_cells, 2),
        "cell_selection_probs": [round(float(x), 4) for x in probs.cpu().tolist()],
    }


class D13_2CellReuseModule(D3CellReuseModule):
    """D3CellReuseModule extended with same_domain vs global routing mask & 4-direction diagnostics.

    Parameter set is 100% IDENTICAL to `D3CellReuseModule` (zero extra learnable parameters!).
    """

    def compute_relation_weights(
        self,
        z_query: torch.Tensor,
        z_donor: torch.Tensor,
        cell_query: torch.Tensor,
        cell_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        *,
        domain_query: Optional[torch.Tensor] = None,
        domain_donor: Optional[torch.Tensor] = None,
        routing_scope: str = "global",
        extra_valid_mask: Optional[torch.Tensor] = None,
        top_k_override: Optional[int] = None,
        return_topk_idx: bool = False,
    ) -> Tuple[Any, ...]:
        """Cross-position Global Router with optional same-domain restriction (`A/C`) or unrestricted (`B/D`)."""
        assert routing_scope in ("global", "same_domain", "cross_domain_only"), (
            f"Invalid routing_scope={routing_scope!r}"
        )
        sp_q = cell_query % NUM_PATCHES_4X4
        sp_d = cell_donor % NUM_PATCHES_4X4
        cam_q = cell_query // NUM_PATCHES_4X4
        cam_d = cell_donor // NUM_PATCHES_4X4

        zq_det = detrend_2d_spatial_position(z_query, sp_q)
        zd_det = detrend_2d_spatial_position(z_donor, sp_d)

        qn = F.normalize(self.q_proj(zq_det) + self.cam_emb(cam_q), dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(zd_det) + self.cam_emb(cam_d), dim=-1, eps=1e-6)

        valid = ep_query.to(qn.device)[:, None] != ep_donor.to(kn.device)[None, :]
        if routing_scope == "same_domain":
            assert domain_query is not None and domain_donor is not None, (
                "same_domain routing requires domain_query and domain_donor!"
            )
            valid = valid & (domain_query.to(qn.device)[:, None] == domain_donor.to(kn.device)[None, :])
        elif routing_scope == "cross_domain_only":
            assert domain_query is not None and domain_donor is not None, (
                "cross_domain_only routing requires domain_query and domain_donor!"
            )
            valid = valid & (domain_query.to(qn.device)[:, None] != domain_donor.to(kn.device)[None, :])

        if extra_valid_mask is not None:
            valid = valid & extra_valid_mask.to(device=qn.device, dtype=torch.bool)

        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = ep_query.to(qn.device)[:, None] != ep_donor.to(kn.device)[None, :]
            if (~fallback.any(dim=1)).any():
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
        if return_topk_idx:
            return W, W_st, valid, l_bal, top1_idx, topk_idx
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
        domain_local: Optional[torch.Tensor] = None,
        domain_global: Optional[torch.Tensor] = None,
        routing_scope: str = "global",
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

        W, W_st, valid, l_bal, top1_idx, topk_idx = self.compute_relation_weights(
            zl,
            zg,
            cell_local,
            cell_global,
            ep_local,
            ep_global,
            domain_query=domain_local,
            domain_donor=domain_global,
            routing_scope=routing_scope,
            return_topk_idx=True,
        )
        z_tilde_soft = W @ zg

        pred_soft = self.forward_pred(cl, z_tilde_soft, cell_local, gl)
        l_soft_vec = self.per_cell_pred_loss(pred_soft, tgt)
        l_soft = l_soft_vec.mean()

        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = W_st @ zg
            pred_t1 = self.forward_pred(cl, z_tilde_t1, cell_local, gl)
            l_top1 = self.per_cell_pred_loss(pred_t1, tgt).mean()

        gl_det = gl.detach() if gl is not None else None
        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl), cell_local, gl_det)
        l_null_vec = self.per_cell_pred_loss(pred_null, tgt)
        l_null = l_null_vec.mean()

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
            cam_q = cell_local // NUM_PATCHES_4X4
            cam_d = cell_global // NUM_PATCHES_4X4
            cross_pos_frac = (sp_q != sp_d[top1_idx]).float().mean()
            same_cam_frac = (cam_q == cam_d[top1_idx]).float().mean()

            if task_local_diag is not None and task_global_diag is not None:
                valid_t = (task_local_diag >= 0)[:, None] & (task_global_diag >= 0)[None, :]
                st_mat = ((task_local_diag[:, None] == task_global_diag[None, :]) & valid_t).float()
                same_task_w = (W * st_mat).sum(dim=-1).mean()
                same_task_t1 = (
                    (task_local_diag == task_global_diag[top1_idx]) & (task_local_diag >= 0)
                ).float().mean()
            else:
                same_task_w = zl.new_zeros(())
                same_task_t1 = zl.new_zeros(())

            # Per-domain loss, R^2, GainNull, and 4-direction cross-domain routing stats
            zero = zl.new_zeros(())
            dom_stats: Dict[str, torch.Tensor] = {
                "libero_reuse_soft": zero,
                "libero_reuse_null": zero,
                "libero_reuse_gain": zero,
                "libero_reuse_r2": zero,
                "droid_reuse_soft": zero,
                "droid_reuse_null": zero,
                "droid_reuse_gain": zero,
                "droid_reuse_r2": zero,
                "w_L_from_D": zero,
                "w_D_from_L": zero,
                "topk_L_from_D": zero,
                "topk_D_from_L": zero,
                "top1_L_from_D": zero,
                "top1_D_from_L": zero,
                "pool_size_global": torch.tensor(float(zg.shape[0]), device=zl.device),
            }
            if domain_local is not None and domain_global is not None:
                dl = domain_local.to(zl.device)
                dg = domain_global.to(zl.device)
                m_l = dl == DOMAIN_LIBERO
                m_d = dl == DOMAIN_DROID
                dg_is_d = (dg == DOMAIN_DROID).float()
                dg_is_l = (dg == DOMAIN_LIBERO).float()
                topk_dom = dg[topk_idx]  # (Q, K)

                if m_l.any():
                    ls_l = l_soft_vec[m_l].mean()
                    ln_l = l_null_vec[m_l].mean()
                    tv_l = (tgt[m_l] - tgt[m_l].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    r2_l = 1.0 - (pred_soft[m_l] - tgt[m_l]).square().mean() / tv_l
                    dom_stats["libero_reuse_soft"] = ls_l.detach()
                    dom_stats["libero_reuse_null"] = ln_l.detach()
                    dom_stats["libero_reuse_gain"] = (ln_l - ls_l).detach()
                    dom_stats["libero_reuse_r2"] = r2_l.detach()
                    dom_stats["w_L_from_D"] = (W[m_l] * dg_is_d[None, :]).sum(dim=-1).mean().detach()
                    dom_stats["topk_L_from_D"] = (topk_dom[m_l] == DOMAIN_DROID).float().mean().detach()
                    dom_stats["top1_L_from_D"] = (dg[top1_idx[m_l]] == DOMAIN_DROID).float().mean().detach()

                if m_d.any():
                    ls_d = l_soft_vec[m_d].mean()
                    ln_d = l_null_vec[m_d].mean()
                    tv_d = (tgt[m_d] - tgt[m_d].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    r2_d = 1.0 - (pred_soft[m_d] - tgt[m_d]).square().mean() / tv_d
                    dom_stats["droid_reuse_soft"] = ls_d.detach()
                    dom_stats["droid_reuse_null"] = ln_d.detach()
                    dom_stats["droid_reuse_gain"] = (ln_d - ls_d).detach()
                    dom_stats["droid_reuse_r2"] = r2_d.detach()
                    dom_stats["w_D_from_L"] = (W[m_d] * dg_is_l[None, :]).sum(dim=-1).mean().detach()
                    dom_stats["topk_D_from_L"] = (topk_dom[m_d] == DOMAIN_LIBERO).float().mean().detach()
                    dom_stats["top1_D_from_L"] = (dg[top1_idx[m_d]] == DOMAIN_LIBERO).float().mean().detach()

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
            **dom_stats,
        }
        return total, stats


class D13_2MultiSourceModel(D13MultiSourceModel):
    """Unified D13.2 Mixed-Batch Model supporting A/B/C/D and LAM with exact 42.57M shared Encoder."""

    def __init__(
        self,
        *,
        active_cell_reuse: bool = True,
        routing_scope: str = "global",
        saliency_mode: str = "e0_native",
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        top_k_donors: int = CELL_TOP_K_DONORS,
        y_rms_mode: str = "per_domain",
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        assert routing_scope in ("none", "same_domain", "global"), f"Invalid routing_scope={routing_scope!r}"
        assert saliency_mode in ("none", "e0_native", "dino_top2_6"), f"Invalid saliency_mode={saliency_mode!r}"
        super().__init__(
            active_cell_reuse=active_cell_reuse,
            top_k_active_cells=top_k_active_cells,
            top_k_donors=top_k_donors,
            y_rms_mode=y_rms_mode,
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.routing_scope = str(routing_scope)
        self.saliency_mode = str(saliency_mode)

        # Always use D13_2CellReuseModule when active_cell_reuse=True (exact same param shapes!)
        if self.active_cell_reuse:
            self.reuse_module = D13_2CellReuseModule(
                router_dim=OP_DIM,
                geom_dim=0,
                proj_dim=256,
                hidden_dim=512,
                top_k_donors=int(top_k_donors),
                init_temp=float(init_temp),
                top1_reuse_weight=float(top1_reuse_weight),
                dropout=float(dropout),
            )

        enc_n = sum(p.numel() for p in self.local_encoder.parameters())
        assert enc_n == EXPECTED_ENCODER_PARAMS, (
            f"Encoder param count mismatch: got {enc_n:,}, expected {EXPECTED_ENCODER_PARAMS:,}"
        )

    @torch.no_grad()
    def encode_e38b_anchor_signals_mixed(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        *,
        domain_ids: Optional[torch.Tensor] = None,
        domain: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute stop-gradient frozen 4K E0 signals with per-sample per-domain `target_y_rms` normalization."""
        enc = self.anchor_encoder
        enc.eval()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with sdpa_cudnn_context(clip_curr.is_cuda), amp_ctx:
            z0_curr = self.extract_z_op(enc(clip_curr, clip_pad_mask=pad_curr)).float()
            z0_fut = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()
            pad_c1 = pad_curr[:, :1] if pad_curr is not None else None
            ctx_reuse = self.extract_z_op(enc(clip_curr[:, :1], clip_pad_mask=pad_c1)).float()
            st_fut = make_static_twin_p4x4(clip_fut, pad_fut)
            c0_fut = self.extract_z_op(enc(st_fut, clip_pad_mask=pad_fut)).float()

        y_raw = z0_fut - self.static_alpha * c0_fut  # (B, 32, 384)
        if bool(self.use_per_domain_y_rms.item()) and domain_ids is not None:
            dom_t = domain_ids.to(device=y_raw.device)
            rl = self.target_y_rms_libero.clamp_min(1e-3)
            rd = self.target_y_rms_droid.clamp_min(1e-3)
            denom = torch.where(dom_t == DOMAIN_LIBERO, rl, rd)  # (B,)
            tgt_reuse = y_raw / denom[:, None, None]
        else:
            denom = self.get_domain_y_rms(domain)
            tgt_reuse = y_raw / denom

        return {
            "z0_curr": z0_curr.detach(),
            "ctx_reuse": ctx_reuse.detach(),
            "tgt_reuse": tgt_reuse.detach(),
            "y_raw": y_raw.detach(),
            "y_raw_rms": y_raw.square().mean().sqrt().clamp_min(1e-6).detach(),
            "y_norm_rms": tgt_reuse.square().mean().sqrt().detach(),
        }

    def compute_saliency_and_cells(
        self,
        clip_curr: torch.Tensor,
        tgt_local: torch.Tensor,
        *,
        saliency_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch active-cell selection according to `saliency_mode` (`e0_native` vs `dino_top2_6`)."""
        mode = self.saliency_mode if saliency_mode is None else str(saliency_mode)
        if mode == "dino_top2_6":
            return compute_dino_motion_saliency(
                clip_curr,
                top_k_cam0=DINO_TOP_K_CAM0,
                top_k_cam1=DINO_TOP_K_CAM1,
                bg_floor=BG_SALIENCY_FLOOR,
            )
        return compute_self_supervised_saliency(
            tgt_local,
            top_k=self.top_k_active_cells,
            bg_floor=BG_SALIENCY_FLOOR,
        )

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
        domain_local: Optional[torch.Tensor] = None,
        task_local_diag: Optional[torch.Tensor] = None,
        domain: Optional[str] = None,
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
            b_curr = self.encode_local_behavior(clip_curr, pad_curr)
        self._last_b_curr = b_curr

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        if w_lam > 0.0:
            with sdpa_cudnn_context(clip_curr.is_cuda):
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
            "libero_reuse_soft": zero,
            "libero_reuse_gain": zero,
            "libero_reuse_r2": zero,
            "droid_reuse_soft": zero,
            "droid_reuse_gain": zero,
            "droid_reuse_r2": zero,
            "w_L_from_D": zero,
            "w_D_from_L": zero,
            "topk_L_from_D": zero,
            "topk_D_from_L": zero,
            "top1_L_from_D": zero,
            "top1_D_from_L": zero,
            "cross_pos_top1_frac": zero,
            "same_cam_top1_frac": zero,
            "w_entropy": zero,
            "w_max": zero,
            "temp": zero,
            "pool_size_global": zero,
        }
        domain_diag: Dict[str, float] = {}

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Multi-source Fixed Anchor E0 must be frozen first!"
            anc = self.encode_e38b_anchor_signals_mixed(
                clip_curr,
                pad_curr,
                clip_fut,
                pad_fut,
                domain_ids=domain_local,
                domain=domain,
            )
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]
            domain_diag["y_raw_rms"] = float(anc["y_raw_rms"].item())
            domain_diag["y_norm_rms"] = float(anc["y_norm_rms"].item())
            if domain_local is not None:
                m_l = domain_local.to(tgt_local.device) == DOMAIN_LIBERO
                m_d = domain_local.to(tgt_local.device) == DOMAIN_DROID
                if m_l.any():
                    domain_diag["y_norm_rms_libero"] = float(tgt_local[m_l].square().mean().sqrt().item())
                if m_d.any():
                    domain_diag["y_norm_rms_droid"] = float(tgt_local[m_d].square().mean().sqrt().item())

            if reuse_active and w_reuse > 0.0 and self.active_cell_reuse:
                gate, top_idx, _, _ = self.compute_saliency_and_cells(clip_curr, tgt_local)
                B, K_act = top_idx.shape
                z_op_g = z_op_local * gate.unsqueeze(-1)
                z_route_local = z_op_g.gather(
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
                dom_cells = (
                    domain_local[:, None].expand(B, K_act).reshape(B * K_act)
                    if domain_local is not None
                    else None
                )
                task_cells = (
                    task_local_diag[:, None].expand(B, K_act).reshape(B * K_act)
                    if task_local_diag is not None
                    else None
                )

                if use_ddp_gather:
                    z_route_global = ddp_all_gather_with_grad(z_route_local)
                    cell_global = ddp_all_gather_no_grad(cell_local)
                    ep_global = ddp_all_gather_no_grad(ep_cells)
                    dom_global = (
                        ddp_all_gather_no_grad(dom_cells) if dom_cells is not None else None
                    )
                    task_global = (
                        ddp_all_gather_no_grad(task_cells) if task_cells is not None else None
                    )
                else:
                    z_route_global = z_route_local
                    cell_global = cell_local
                    ep_global = ep_cells
                    dom_global = dom_cells
                    task_global = task_cells

                raw_reu, reu_stats = self.reuse_module.forward_loss(
                    z_route_local,
                    z_route_global,
                    cell_local,
                    cell_global,
                    ep_cells,
                    ep_global,
                    ctx_cells,
                    tgt_cells,
                    domain_local=dom_cells,
                    domain_global=dom_global,
                    routing_scope=self.routing_scope,
                    geom_local=None,
                    task_local_diag=task_cells,
                    task_global_diag=task_global,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
                )
                weighted_reu = float(w_reuse) * raw_reu

                with torch.no_grad():
                    cam0_m = (top_idx // NUM_PATCHES_4X4) == 0
                    domain_diag["active_cam0_frac"] = round(float(cam0_m.float().mean().item()), 4)
                    if domain_local is not None:
                        dl_d = domain_local.to(top_idx.device)
                        if (dl_d == DOMAIN_LIBERO).any():
                            domain_diag["active_cam0_frac_libero"] = round(
                                float(cam0_m[dl_d == DOMAIN_LIBERO].float().mean().item()), 4
                            )
                        if (dl_d == DOMAIN_DROID).any():
                            domain_diag["active_cam0_frac_droid"] = round(
                                float(cam0_m[dl_d == DOMAIN_DROID].float().mean().item()), 4
                            )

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
            "domain_diag": domain_diag,
        }


class D13_2FrozenBehaviorEncoder(D3FrozenBehaviorEncoder):
    """Unified inference & export wrapper supporting `none` (LAM), `e0_native` (A/B), and `dino_top2_6` (C/D)."""

    def __init__(
        self,
        local_encoder: D2SpatialBehaviorEncoder,
        *,
        active_cell_reuse: bool = False,
        saliency_mode: str = "none",
        anchor_encoder: Optional[D2SpatialBehaviorEncoder] = None,
        target_y_rms: float = 1.0,
        static_alpha: float = STATIC_ALPHA,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        top_k_cam0: int = DINO_TOP_K_CAM0,
        top_k_cam1: int = DINO_TOP_K_CAM1,
        bg_floor: float = BG_SALIENCY_FLOOR,
    ):
        super().__init__(
            local_encoder=local_encoder,
            active_cell_reuse=active_cell_reuse,
            struct_code=False,
            struct_bottleneck=None,
            anchor_encoder=anchor_encoder,
            target_y_rms=target_y_rms,
            static_alpha=static_alpha,
            top_k_active_cells=top_k_active_cells,
            bg_floor=bg_floor,
        )
        assert saliency_mode in ("none", "e0_native", "dino_top2_6"), f"Invalid saliency_mode={saliency_mode!r}"
        self.saliency_mode = str(saliency_mode)
        self.top_k_cam0 = int(top_k_cam0)
        self.top_k_cam1 = int(top_k_cam1)

    @torch.inference_mode()
    def forward_chunks(
        self,
        clip_curr: torch.Tensor,
        clip_fut: Optional[torch.Tensor] = None,
        *,
        apply_gating: bool = True,
    ) -> Dict[str, Any]:
        """Encode `(B, 4, 2, 16, 768)` -> dict with `b_full`, `z_ctx`, `z_op`, `z_op_ungated`, `gate`, `top_idx`."""
        dev = next(self.local_encoder.parameters()).device
        cc = clip_curr.to(device=dev, dtype=torch.float32)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if dev.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with sdpa_cudnn_context(dev.type == "cuda"), amp_ctx:
            b_raw = self.local_encoder(cc).float()
        z_ctx = b_raw[:, :, :CTX_DIM]
        z_op_ungated = b_raw[:, :, CTX_DIM:]
        z_op = z_op_ungated

        gate: Optional[torch.Tensor] = None
        top_idx: Optional[torch.Tensor] = None
        is_top: Optional[torch.Tensor] = None
        s_norm: Optional[torch.Tensor] = None

        if self.active_cell_reuse and self.saliency_mode == "dino_top2_6":
            gate, top_idx, is_top, s_norm = compute_dino_motion_saliency(
                cc,
                top_k_cam0=self.top_k_cam0,
                top_k_cam1=self.top_k_cam1,
                bg_floor=self.bg_floor,
            )
            if apply_gating:
                z_op = z_op_ungated * gate.unsqueeze(-1)
        elif (
            self.active_cell_reuse
            and self.saliency_mode == "e0_native"
            and self.anchor_encoder is not None
            and clip_fut is not None
        ):
            cf = clip_fut.to(device=dev, dtype=torch.float32)
            sf = make_static_twin_p4x4(cf, None)
            with sdpa_cudnn_context(dev.type == "cuda"), amp_ctx:
                z0_fut = self.anchor_encoder(cf)[:, :, CTX_DIM:].float()
                c0_fut = self.anchor_encoder(sf)[:, :, CTX_DIM:].float()
            tgt = (z0_fut - self.static_alpha * c0_fut) / max(self.target_y_rms, 1e-3)
            gate, top_idx, is_top, s_norm = compute_self_supervised_saliency(
                tgt, top_k=self.top_k_active_cells, bg_floor=self.bg_floor
            )
            if apply_gating:
                z_op = z_op_ungated * gate.unsqueeze(-1)

        b_full = torch.cat([z_ctx, z_op], dim=-1)
        return {
            "b_full": b_full,
            "z_ctx": z_ctx,
            "z_op": z_op,
            "z_op_ungated": z_op_ungated,
            "z_proto": None,
            "z_geom": None,
            "gate": gate,
            "top_idx": top_idx,
            "is_top": is_top,
            "s_norm": s_norm,
            "code_idx": None,
        }

    @torch.inference_mode()
    def encode_s4_episode_to_chunks(
        self,
        s4_feats: torch.Tensor,
        *,
        batch_chunks: int = 128,
        use_bf16: bool = True,
        apply_gating: bool = True,
    ) -> torch.Tensor:
        """Encode one demo episode `(L_s4, 2, 16, 768)` -> `(M, 32, 768)` float32 on encoder device."""
        ln = int(s4_feats.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base_c = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long
        )[None, :]
        safe_c = base_c.clamp_max(ln - 1)
        need_fut = bool(self.active_cell_reuse and self.saliency_mode == "e0_native")
        safe_f = (base_c + CHUNK_FRAMES_S4).clamp_max(ln - 1)

        dev = next(self.local_encoder.parameters()).device
        chunks_c = s4_feats[safe_c].to(device=dev, dtype=torch.float32)
        chunks_f = s4_feats[safe_f].to(device=dev, dtype=torch.float32) if need_fut else None

        outs = []
        for s in range(0, m, batch_chunks):
            e = min(s + batch_chunks, m)
            cf_b = chunks_f[s:e] if chunks_f is not None else None
            res = self.forward_chunks(chunks_c[s:e], cf_b, apply_gating=apply_gating)
            outs.append(res["b_full"].float())
        return torch.cat(outs, dim=0).contiguous()


def save_d13_2_encoder_ema(
    raw_model: D13_2MultiSourceModel,
    config: Dict[str, Any],
    step: int,
    val_metrics: Dict[str, Any],
    out_path: Any,
) -> None:
    """Save `encoder_ema.pt` with explicit `saliency_mode` & `routing_scope` metadata."""
    from e5.train import atomic_torch_save

    payload: Dict[str, Any] = {
        "encoder_state_dict": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "config": config,
        "step": int(step),
        "val_metrics": val_metrics,
        "saliency_mode": str(raw_model.saliency_mode),
        "routing_scope": str(raw_model.routing_scope),
        "target_y_rms": float(raw_model.target_y_rms.item()),
        "target_y_rms_by_domain": {
            "libero": float(raw_model.target_y_rms_libero.item()),
            "droid": float(raw_model.target_y_rms_droid.item()),
            "pooled": float(raw_model.target_y_rms_pooled.item()),
            "use_per_domain": bool(raw_model.use_per_domain_y_rms.item()),
        },
        "anchor_e0_sha256": module_sha256(raw_model.anchor_encoder) if bool(raw_model.anchor_frozen_ready.item()) else "",
    }
    if bool(raw_model.anchor_frozen_ready.item()):
        # Save frozen anchor E0 for E0-native export (A/B) AND for offline diagnostics (all arms)
        payload["anchor_encoder_state_dict"] = {
            k: v.detach().cpu() for k, v in raw_model.anchor_encoder.state_dict().items()
        }
    atomic_torch_save(payload, out_path)


def load_d13_2_frozen_encoder(
    ckpt_path: Any,
    device: torch.device | str = "cuda",
) -> Tuple[D13_2FrozenBehaviorEncoder, Dict[str, Any]]:
    """Load ANY D2 / D3 / D13 / D13.2 `encoder_ema.pt` cleanly with exact saliency mode dispatch."""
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

    active_cell_reuse = bool(cfg.get("active_cell_reuse", False))
    saliency_mode = str(
        pl.get("saliency_mode")
        or cfg.get("saliency_mode")
        or ("e0_native" if active_cell_reuse else "none")
    )

    anchor_enc = None
    if "anchor_encoder_state_dict" in pl:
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

    wrapper = D13_2FrozenBehaviorEncoder(
        local_encoder=local_enc,
        active_cell_reuse=active_cell_reuse,
        saliency_mode=saliency_mode,
        anchor_encoder=anchor_enc,
        target_y_rms=float(pl.get("target_y_rms", 1.0)),
        static_alpha=float(cfg.get("static_alpha", STATIC_ALPHA)),
        top_k_active_cells=int(cfg.get("top_k_active_cells", TOP_K_ACTIVE_CELLS)),
        top_k_cam0=int(cfg.get("dino_top_k_cam0", DINO_TOP_K_CAM0)),
        top_k_cam1=int(cfg.get("dino_top_k_cam1", DINO_TOP_K_CAM1)),
        bg_floor=float(cfg.get("bg_floor_export", BG_SALIENCY_FLOOR)),
    )
    wrapper.to(torch.device(device)).eval()
    return wrapper, pl
