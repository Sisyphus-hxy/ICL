#!/usr/bin/env python3
"""D8.1 Behavior Model: Strictly Locked D3-CellReuse with Context-Assisted Auxiliary Re-ranking.

Architecture & Loss Invariants (100% identical to `D3-CellReuse`):
  - Encoder: exact `D2SpatialBehaviorEncoder` (`42,573,312` params, fixed 16 frames = 4 s4-frames, `W=0`).
  - Total trainable parameters: exact `53,933,377` (+0 params vs `D3-CellReuse`!).
  - Active-Cell Reuse: `K_act = 8`, `bg_floor = 0.05`, `Router K = 16`, `top1_reuse_weight = 0.40`,
    `null_weight = 0.25`, `bal_weight = 0.05`.
  - ZERO extra prediction branches, ZERO auxiliary losses, ZERO task/action/stage supervision.
  - Context compatibility matrix `ctx_compat` (`(B, B)`, strictly no-grad) is used ONLY inside
    `D81CellReuseModule.compute_relation_weights` to re-rank the local-first Top-`M_cand` shortlist
    before choosing Top-16 cross-demo donors.
  - When `ctx_compat is None` or `ctx_rel == 0` (insufficient context or unreliable boundary),
    routing falls back identically to pure D3 local Router selection.
  - At export, context matching is completely discarded: exported `encoder_ema.pt` loads directly
    via `exp_d.d3.model.load_frozen_d3_encoder`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from exp_d.d2 import (
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_PATCHES_4X4,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import (
    D3BehaviorModel,
    D3CellReuseModule,
    D3FrozenBehaviorEncoder,
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
    load_frozen_d3_encoder,
)


class D81CellReuseModule(D3CellReuseModule):
    """Exact `D3CellReuseModule` (+0 trainable params) with local-first context-assisted re-ranking."""

    def __init__(
        self,
        *,
        router_dim: int = OP_DIM,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = CELL_TOP_K_DONORS,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
        shortlist_m: int = 96,
        rerank_beta: float = 0.75,
        soft_beta: float = 0.0,
        sigma_floor: float = 0.01,
    ):
        super().__init__(
            router_dim=router_dim,
            geom_dim=0,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            top_k_donors=top_k_donors,
            init_temp=init_temp,
            top1_reuse_weight=top1_reuse_weight,
            dropout=dropout,
        )
        self.shortlist_m = int(shortlist_m)
        self.rerank_beta = float(rerank_beta)
        self.soft_beta = float(soft_beta)
        self.sigma_floor = float(sigma_floor)
        self._last_rerank_diag: Dict[str, torch.Tensor] = {}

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
        ctx_compat: Optional[torch.Tensor] = None,
        ctx_rel: Optional[torch.Tensor] = None,
        clip_idx_query: Optional[torch.Tensor] = None,
        clip_idx_donor: Optional[torch.Tensor] = None,
        shortlist_m_override: Optional[int] = None,
        rerank_beta_override: Optional[float] = None,
        soft_beta_override: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cross-position Global Router with optional local-first no-grad context re-ranking.

        When `ctx_compat is None` or `rerank_beta == 0`, behaves bit-identically to D3-CellReuse.
        """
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
        cos_loc = qn @ kn.T
        scores = cos_loc / temp
        scores_masked = scores.masked_fill(~valid, -1e9)

        k_req = int(top_k_override if top_k_override is not None else self.top_k_donors)
        min_valid = int(valid.sum(dim=-1).min().clamp_min(1).item())
        k_eff = min(k_req, min_valid)

        beta = float(self.rerank_beta if rerank_beta_override is None else rerank_beta_override)
        soft_b = float(self.soft_beta if soft_beta_override is None else soft_beta_override)
        m_req = int(self.shortlist_m if shortlist_m_override is None else shortlist_m_override)

        use_ctx = (ctx_compat is not None) and (beta > 0.0)
        if not use_ctx:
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
            zero = scores.new_zeros(())
            self._last_rerank_diag = {
                "donor_change_top1_frac": zero,
                "donor_change_topk_frac": zero,
                "active_ctx_query_frac": zero,
                "rerank_ctx_mean": zero,
                "d3_ctx_mean": zero,
                "rerank_loc_cos_mean": cos_loc.detach().gather(1, topk_idx).mean(),
            }
            return W, W_st, valid, l_bal, top1_idx

        # Local-first two-stage auxiliary re-ranking (strictly no-grad context selection,
        # strictly preserving differentiable local Router logits `scores` in `W` & `W_st`).
        m_eff = min(max(m_req, k_eff), min_valid)
        with torch.no_grad():
            cos_det = cos_loc.detach()
            cand_loc, cand_idx = torch.topk(cos_det.masked_fill(~valid, -1e9), k=m_eff, dim=-1)
            d3_topk_idx = cand_idx[:, :k_eff]

            ctx_mat = ctx_compat.detach().to(device=qn.device, dtype=torch.float32)
            B_q, B_d = ctx_mat.shape
            if clip_idx_query is None:
                assert z_query.shape[0] % B_q == 0
                cq = torch.arange(B_q, device=qn.device).repeat_interleave(z_query.shape[0] // B_q)
            else:
                cq = clip_idx_query.to(device=qn.device, dtype=torch.long)
            if clip_idx_donor is None:
                assert z_donor.shape[0] % B_d == 0
                cd = torch.arange(B_d, device=qn.device).repeat_interleave(z_donor.shape[0] // B_d)
            else:
                cd = clip_idx_donor.to(device=qn.device, dtype=torch.long)

            cand_cd = cd[cand_idx]  # (N_q, m_eff)
            cand_ctx = ctx_mat[cq[:, None], cand_cd]  # (N_q, m_eff)

            if ctx_rel is not None:
                rel_v = ctx_rel.detach().to(device=qn.device, dtype=torch.float32).clamp(0.0, 1.0)
                rel_q = rel_v[cq][:, None]     # (N_q, 1)
                rel_d = rel_v[cand_cd]         # (N_q, m_eff)
                cand_rel = torch.sqrt((rel_q * rel_d).clamp_min(0.0))
            else:
                cand_rel = torch.ones_like(cand_ctx)

            # Standardize within each query's local shortlist so local:context ratio (1 : beta)
            # remains bounded & scale-invariant across training steps; fallback cleanly when rel==0.
            loc_mu = cand_loc.mean(dim=-1, keepdim=True)
            loc_sd = cand_loc.std(dim=-1, keepdim=True).clamp_min(1e-3)
            loc_z = (cand_loc - loc_mu) / loc_sd

            ctx_mu = cand_ctx.mean(dim=-1, keepdim=True)
            ctx_sd = cand_ctx.std(dim=-1, keepdim=True).clamp_min(self.sigma_floor)
            ctx_z = ((cand_ctx - ctx_mu) / ctx_sd).clamp(-3.0, 3.0)

            rerank_score = loc_z + beta * cand_rel * ctx_z
            # Exact fallback: wherever row has cand_rel.max() == 0, keep original D3 topk order verbatim
            has_rel = (cand_rel.max(dim=-1).values > 0.0)
            _, sub_topk = torch.topk(rerank_score, k=k_eff, dim=-1)
            reranked_topk_idx = cand_idx.gather(1, sub_topk)
            topk_idx = torch.where(has_rel[:, None], reranked_topk_idx, d3_topk_idx)

            # Diagnostics: donor change rate vs pure local D3 Top-1 / Top-16
            top1_changed = (topk_idx[:, 0] != d3_topk_idx[:, 0]).float().mean()
            # Fraction of Top-16 slots NOT present in D3's original Top-16
            in_d3 = (topk_idx[:, :, None] == d3_topk_idx[:, None, :]).any(dim=-1)
            topk_changed = (~in_d3).float().mean()
            d3_ctx_m = cand_ctx[:, :k_eff].mean()
            rr_ctx_m = cand_ctx.gather(1, sub_topk).mean()
            rr_loc_m = cos_det.gather(1, topk_idx).mean()

            self._last_rerank_diag = {
                "donor_change_top1_frac": top1_changed,
                "donor_change_topk_frac": topk_changed,
                "active_ctx_query_frac": has_rel.float().mean(),
                "rerank_ctx_mean": rr_ctx_m,
                "d3_ctx_mean": d3_ctx_m,
                "rerank_loc_cos_mean": rr_loc_m,
            }

            soft_bias_topk: Optional[torch.Tensor] = None
            if soft_b > 0.0:
                sel_rel = cand_rel.gather(1, sub_topk)
                sel_ctx_z = ctx_z.gather(1, sub_topk)
                # Scale-matched detached bias in logit space (kept mild so S_loc retains full gradient)
                soft_bias_topk = torch.where(
                    has_rel[:, None],
                    soft_b * sel_rel * sel_ctx_z * (loc_sd / temp.detach()),
                    torch.zeros_like(sel_ctx_z),
                )

        # Differentiable softmax strictly over selected Top-16 donors using local Router `scores`
        topk_mask = torch.zeros_like(valid)
        topk_mask.scatter_(1, topk_idx, True)
        if soft_bias_topk is not None:
            bias_mat = torch.zeros_like(scores)
            bias_mat.scatter_(1, topk_idx, soft_bias_topk)
            logits_k = (scores + bias_mat).masked_fill(~topk_mask, -1e9)
        else:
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
        ctx_compat: Optional[torch.Tensor] = None,
        ctx_rel: Optional[torch.Tensor] = None,
        clip_idx_local: Optional[torch.Tensor] = None,
        clip_idx_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zl = z_local.float()
        zg = z_global.float()
        cl = ctx_local.float()
        tgt = tgt_local.float()
        gl = geom_local.float() if geom_local is not None else None

        W, W_st, _, l_bal, top1_idx = self.compute_relation_weights(
            zl,
            zg,
            cell_local,
            cell_global,
            ep_local,
            ep_global,
            ctx_compat=ctx_compat,
            ctx_rel=ctx_rel,
            clip_idx_query=clip_idx_local,
            clip_idx_donor=clip_idx_global,
        )
        # Payload is STRICTLY original 16-frame donor `z_op` (unchanged D3 interface!)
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
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
            **self._last_rerank_diag,
        }
        return total, stats


class D81BehaviorModel(D3BehaviorModel):
    """Exact `D3-CellReuse` model with `D81CellReuseModule` for context-assisted pretraining pairing."""

    def __init__(
        self,
        *,
        top_k_active_cells: int = TOP_K_ACTIVE_CELLS,
        bg_floor: float = BG_SALIENCY_FLOOR,
        init_seed: int = 42,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        top_k_donors: int = CELL_TOP_K_DONORS,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
        shortlist_m: int = 96,
        rerank_beta: float = 0.75,
        soft_beta: float = 0.0,
        sigma_floor: float = 0.01,
    ):
        super().__init__(
            active_cell_reuse=True,
            struct_code=False,
            top_k_active_cells=int(top_k_active_cells),
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=int(top_k_donors),
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.bg_floor = float(bg_floor)
        self.reuse_module = D81CellReuseModule(
            router_dim=OP_DIM,
            proj_dim=256,
            hidden_dim=512,
            top_k_donors=int(top_k_donors),
            init_temp=float(init_temp),
            top1_reuse_weight=float(top1_reuse_weight),
            dropout=float(dropout),
            shortlist_m=int(shortlist_m),
            rerank_beta=float(rerank_beta),
            soft_beta=float(soft_beta),
            sigma_floor=float(sigma_floor),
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
        task_local_diag: Optional[torch.Tensor] = None,
        w_lam: float,
        w_reuse: float,
        reuse_active: bool,
        reuse_self_weight: float,
        w_anchor: float,
        w_reg: float,
        use_ddp_gather: bool = False,
        ctx_compat: Optional[torch.Tensor] = None,
        ctx_rel: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        # Encoder sees ONLY fixed-16 `clip_curr` (`W=0`) — NEVER any long-range context!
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
            "donor_change_top1_frac": zero,
            "donor_change_topk_frac": zero,
            "active_ctx_query_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    tgt_local, top_k=self.top_k_active_cells, bg_floor=self.bg_floor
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
                clip_cells = torch.arange(B, device=z_op_local.device, dtype=torch.long).repeat_interleave(K_act)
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
                    ctx_compat=ctx_compat,
                    ctx_rel=ctx_rel,
                    clip_idx_local=clip_cells,
                    clip_idx_global=clip_cells,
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


__all__ = [
    "D81CellReuseModule",
    "D81BehaviorModel",
    "D3FrozenBehaviorEncoder",
    "load_frozen_d3_encoder",
]
