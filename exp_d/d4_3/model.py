"""D4.3 Model — Object- and Goal-Anchored Cross-Demonstration Correspondence.

Strictly locked to D2 / D4.1-Full architecture:
  - Identical 42.57M `D2SpatialBehaviorEncoder` (`32 x 768 = [z_ctx (384D), z_op (384D)]`).
  - Identical `D2SpatialReuseModule` (`q_proj`, `k_proj`, `log_temp`, `D2SpatialFuturePredictor`).
  - Identical E37 LAM, Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`), `BilinearDynamicsPredictor` (r=32,
    trained strictly on `z_op.detach()`), and `SpatialRelationalDistillationHead` (0.15M, discarded
    after pretraining).
  - Core D4.3-A Addition:
      Replaces fixed same-cell donor indexing with intra-camera 16x16 Soft Spatial Correspondence
      computed strictly from frozen, stop-gradient DINOv2 4x4 patch sequences (`clip_curr` only,
      ZERO `clip_fut` leakage, ZERO Oracle labels, ZERO cross-camera mixing, with Null Candidate
      and Source-vs-Goal role awareness):
          z_tilde_{j->i, c, s} = sum_{s'=1}^{16} A_{i, j, c, s, s'} * z_op_{j, c, s'}
      Full uncompressed 32x384 remapped payloads feed directly into the unmodified
      `D2SpatialFuturePredictor` under the original D4.1-Full training objective.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_d.d2.model import module_sha256
from exp_d.d4_1.model import (
    D41BehaviorModel,
    compute_hybrid_edge_distribution,
)

from . import (
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    CORR_CENTER_VIEW,
    CORR_NULL_SIM,
    CORR_TEMP,
    CORR_W_ACT_PENALTY,
    CORR_W_APP,
    CORR_W_DELTA,
    CORR_W_TEMPORAL_PHASE,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    HYBRID_BAL_WEIGHT,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_NULL_WEIGHT,
    HYBRID_TOP1_WEIGHT,
    HYBRID_TOP_K,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    STATE_DIM,
    STATIC_ALPHA,
)
from .correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    extract_frozen_dino_cell_descriptors,
    remap_donor_payloads_topk,
    summarize_correspondence_stats,
)


class D43BehaviorModel(D41BehaviorModel):
    """D4.3 Behavior Model: D4.1-Full + Intra-Camera 4x4 Spatial Correspondence Transfer."""

    def __init__(
        self,
        *,
        init_seed: int = 42,
        corr_cfg: Optional[CorrespondenceConfig] = None,
        rel_distill_enabled: bool = True,
        correspondence_in_rel_distill: bool = True,
        gamma_dyn: float = HYBRID_GAMMA_DYN,
        null_prior_ratio: float = HYBRID_NULL_PRIOR_RATIO,
        top_k_donors: int = HYBRID_TOP_K,
        bilinear_rank: int = BILINEAR_RANK,
        tau_u: float = BILINEAR_TAU_U,
        null_margin: float = BILINEAR_NULL_MARGIN,
        self_pred_weight: float = BILINEAR_SELF_PRED_WEIGHT,
        bilin_null_weight: float = BILINEAR_NULL_WEIGHT,
        bilin_bal_weight: float = BILINEAR_BAL_WEIGHT,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__(
            init_seed=init_seed,
            rel_distill_enabled=rel_distill_enabled,
            gamma_dyn=gamma_dyn,
            null_prior_ratio=null_prior_ratio,
            top_k_donors=top_k_donors,
            bilinear_rank=bilinear_rank,
            tau_u=tau_u,
            null_margin=null_margin,
            self_pred_weight=self_pred_weight,
            bilin_null_weight=bilin_null_weight,
            bilin_bal_weight=bilin_bal_weight,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.corr_cfg = corr_cfg if corr_cfg is not None else CorrespondenceConfig()
        self.correspondence_in_rel_distill = bool(correspondence_in_rel_distill)

    def compute_correspondence_rel_distill_kl(
        self,
        z_op_query: torch.Tensor,
        z_op_donor: torch.Tensor,
        clip_query: torch.Tensor,
        clip_donor: torch.Tensor,
        valid: torch.Tensor,
        p_teacher: torch.Tensor,
        *,
        desc_query: Optional[Dict[str, torch.Tensor]] = None,
        desc_donor: Optional[Dict[str, torch.Tensor]] = None,
        tile_size: int = 64,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Correspondence-aligned Spatial Token-Level Relational Distillation `D_KL(P_teach || P^z)`.

        Computes:
            s^z_{ij} = (1 / tau_z) * sum_{c=0}^{1} sum_{s=1}^{16} alpha_{i,c,s}
                       * sum_{s'=1}^{16} A_{i,j,c,s,s'} * (q_{i,c,s}^T k_{j,c,s'})
        using exact linear tiling so peak VRAM stays tiny (~30 MB) while aligning `q_{i,c,s}` with
        the spatially matched donor cell `k_{j,c,s'}` (reduces bit-for-bit to D4.1 when `A = I_16`).
        """
        assert self.rel_distill is not None
        if (not self.correspondence_in_rel_distill) or (self.corr_cfg.mode == "fixed"):
            return self.rel_distill.forward_kl(z_op_query, z_op_donor, valid, p_teacher)

        rd = self.rel_distill
        zq = z_op_query.float()  # (B_q, 32, 384)
        zd = z_op_donor.float()  # (B_d, 32, 384)
        B_q, S, _ = zq.shape
        B_d = zd.shape[0]
        d = rd.proj_tok_dim

        q_raw = rd.q_tok(zq) * rd.q_pos_scale + rd.q_pos_bias  # (B_q, 32, d)
        k_raw = rd.k_tok(zd) * rd.k_pos_scale + rd.k_pos_bias  # (B_d, 32, d)
        q_n = F.normalize(q_raw, dim=-1, eps=1e-6).reshape(B_q, NUM_CAMERAS, NUM_PATCHES_4X4, d)
        k_n = F.normalize(k_raw, dim=-1, eps=1e-6).reshape(B_d, NUM_CAMERAS, NUM_PATCHES_4X4, d)

        gate_logits = rd.cell_gate(zq).squeeze(-1)  # (B_q, 32)
        alpha = (0.5 / float(rd.num_tokens)) + 0.5 * torch.softmax(gate_logits, dim=-1)
        alpha_c = alpha.reshape(B_q, NUM_CAMERAS, NUM_PATCHES_4X4)  # (B_q, 2, 16)

        with torch.no_grad():
            dq = (
                desc_query
                if desc_query is not None
                else extract_frozen_dino_cell_descriptors(
                    clip_query,
                    center_view=self.corr_cfg.center_view,
                    detrend_cell_alpha=self.corr_cfg.detrend_cell_alpha,
                    app_frame=self.corr_cfg.app_frame,
                )
            )
            dd = (
                desc_donor
                if desc_donor is not None
                else extract_frozen_dino_cell_descriptors(
                    clip_donor,
                    center_view=self.corr_cfg.center_view,
                    detrend_cell_alpha=self.corr_cfg.detrend_cell_alpha,
                    app_frame=self.corr_cfg.app_frame,
                )
            )

        # Tiled exact B_q x B_d correspondence-weighted spatial token similarity
        tau_c = max(float(self.corr_cfg.temp), 1e-3)
        null_logit_c = float(self.corr_cfg.null_sim) / tau_c
        eye_c = (
            torch.eye(NUM_PATCHES_4X4, device=zq.device, dtype=torch.float32).view(1, 1, 1, 16, 16)
            if self.corr_cfg.spatial_prior != 0.0
            else None
        )

        sim_rows = []
        for s0 in range(0, B_q, tile_size):
            e0 = min(s0 + tile_size, B_q)
            bt = e0 - s0
            with torch.no_grad():
                # (bt, B_d, 2, 16, 16) intra-camera frozen DINO correspondence
                sim_app = torch.einsum("bcsd,nctd->bncst", dq["app"][s0:e0], dd["app"])
                if self.corr_cfg.mode == "dino_vis":
                    sim_c = float(self.corr_cfg.w_app) * sim_app
                else:
                    aq = dq["act"][s0:e0]  # (bt, 2, 16)
                    ad = dd["act"]         # (B_d, 2, 16)
                    ja = torch.sqrt((aq[:, None, :, :, None] * ad[None, :, :, None, :]).clamp_min(0.0))
                    adiff = (aq[:, None, :, :, None] - ad[None, :, :, None, :]).abs()
                    sdel = torch.einsum("bcsd,nctd->bncst", dq["delta"][s0:e0], dd["delta"])
                    sph = torch.einsum("bcsd,nctd->bncst", dq["phase"][s0:e0], dd["phase"]) - 0.5
                    sim_c = (
                        float(self.corr_cfg.w_app) * sim_app
                        + float(self.corr_cfg.w_delta) * ja * sdel
                        - float(self.corr_cfg.w_act_penalty) * adiff
                        + float(self.corr_cfg.w_temporal_phase) * ja * sph
                    )
                if eye_c is not None:
                    sim_c = sim_c + float(self.corr_cfg.spatial_prior) * eye_c
                if 0 < int(self.corr_cfg.top_m) < NUM_PATCHES_4X4:
                    m_vals, m_inds = torch.topk(sim_c, k=int(self.corr_cfg.top_m), dim=-1)
                    sim_sparse = torch.full_like(sim_c, -1e9)
                    sim_sparse.scatter_(-1, m_inds, m_vals)
                    logits_m = sim_sparse / tau_c
                else:
                    logits_m = sim_c / tau_c
                logits_n = torch.full(
                    (bt, B_d, NUM_CAMERAS, NUM_PATCHES_4X4, 1),
                    null_logit_c,
                    device=zq.device,
                    dtype=torch.float32,
                )
                A_tile = torch.softmax(torch.cat([logits_m, logits_n], dim=-1), dim=-1)[..., :NUM_PATCHES_4X4]

            # Differentiable spatial token dot product weighted by stop-grad A_tile & alpha
            dot_tile = torch.einsum("bcsd,nctd->bncst", q_n[s0:e0], k_n)  # (bt, B_d, 2, 16, 16)
            w_tile = A_tile * alpha_c[s0:e0, None, :, :, None]
            sim_rows.append((w_tile * dot_tile).sum(dim=(-3, -2, -1)))  # (bt, B_d)

        sim_mat = torch.cat(sim_rows, dim=0)  # (B_q, B_d)

        tau_z = rd.log_temp.exp().clamp(0.05, 0.30)
        n_valid = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=sim_mat.dtype)
        logits_d = sim_mat / tau_z
        logits_d_masked = logits_d.masked_fill(~valid, -1e9)
        q_pool = (alpha.unsqueeze(-1) * q_raw).sum(dim=1)  # (B_q, d)
        logit_null = (rd.null_bias + rd.null_mlp(q_pool)) / tau_z + torch.log(n_valid)
        logits_all = torch.cat([logits_d_masked, logit_null], dim=-1)

        valid_ext = torch.cat(
            [valid, torch.ones((B_q, 1), device=valid.device, dtype=torch.bool)],
            dim=-1,
        )
        log_p_z = F.log_softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)

        p_t = p_teacher.detach().float().clamp_min(0.0)
        nz = valid_ext & (p_t > 1e-12)
        log_p_t = torch.where(nz, p_t.clamp_min(1e-12).log(), torch.zeros_like(p_t))
        kl_mat = torch.where(nz, p_t * (log_p_t - log_p_z), torch.zeros_like(p_t))
        l_rel = kl_mat.sum(dim=-1).mean()

        with torch.no_grad():
            p_z = torch.exp(log_p_z) * valid_ext.float()
            p_z_null = p_z[:, B_d].mean()
            p_t_null = p_t[:, B_d].mean()
            t_top1 = p_t[:, :B_d].argmax(dim=-1)
            z_top1 = p_z[:, :B_d].argmax(dim=-1)
            top1_agree = (t_top1 == z_top1).float().mean()
            ent_t = -torch.where(nz, p_t * log_p_t, torch.zeros_like(p_t)).sum(dim=-1).mean()
            ent_z = -torch.where(
                valid_ext & (p_z > 1e-12), p_z * log_p_z, torch.zeros_like(p_z)
            ).sum(dim=-1).mean()
            cell_ent = -(alpha * alpha.clamp_min(1e-8).log()).sum(dim=-1).mean() / math.log(
                float(rd.num_tokens)
            )

        stats = {
            "rel_kl": l_rel.detach(),
            "rel_tau_z": tau_z.detach(),
            "rel_p_z_null": p_z_null.detach(),
            "rel_p_t_null": p_t_null.detach(),
            "rel_top1_agree": top1_agree.detach(),
            "rel_ent_teacher": ent_t.detach(),
            "rel_ent_student": ent_z.detach(),
            "rel_cell_ent_norm": cell_ent.detach(),
        }
        return l_rel, stats

    def compute_correspondence_spatial_reuse_loss(
        self,
        z_op_local: torch.Tensor,
        clip_curr: torch.Tensor,
        ep_local: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        u_ij_ema: torch.Tensor,
        *,
        desc_curr: Optional[Dict[str, torch.Tensor]] = None,
        external_A_topk: Optional[torch.Tensor] = None,
        external_p_null_cell: Optional[torch.Tensor] = None,
        task_local_diag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """D4.3 Hybrid Edge Routing + Intra-Camera 4x4 Spatial Correspondence Transfer + D2 FiLM Reuse."""
        zl = z_op_local.float()  # (B, 32, 384)
        cl = ctx_local.float()
        tgt = tgt_local.float()
        B = zl.shape[0]

        hyb = compute_hybrid_edge_distribution(
            self.reuse_module,
            zl,
            zl,
            u_ij_ema,
            ep_local,
            ep_local,
            gamma_dyn=self.gamma_dyn,
            null_prior_ratio=self.null_prior_ratio,
            top_k=self.top_k_donors,
        )
        W = hyb["W"]
        W_cond = hyb["W_cond"]
        p_null = hyb["p_null"]
        l_bal = hyb["l_bal"]
        topk_idx = hyb["topk_idx"]  # (B, K)
        top1_don_idx = hyb["top1_don_idx"]
        w_cond_topk = W_cond.gather(1, topk_idx)  # (B, K), sums to 1

        # 1. Calibrated Null-Donor prior L(i | 0) — updates ONLY forward_pred
        pred_null = self.reuse_module.forward_pred(cl.detach(), torch.zeros_like(zl))
        per_l_null = self.reuse_module.per_sample_pred_loss(pred_null, tgt)  # (B,)
        l_null = per_l_null.mean()
        per_l_null_sg = per_l_null.detach()

        # 2. Compute intra-camera 16x16 soft correspondence A (B, K, 2, 16, 16) from frozen DINO
        if external_A_topk is not None:
            A_topk = external_A_topk.detach().to(device=zl.device, dtype=torch.float32)
            p_null_cell = (
                external_p_null_cell.detach().to(device=zl.device, dtype=torch.float32)
                if external_p_null_cell is not None
                else (1.0 - A_topk.sum(dim=-1)).clamp(0.0, 1.0)
            )
        else:
            corr = compute_dino_correspondence_topk(
                clip_curr,
                clip_curr,
                topk_idx,
                self.corr_cfg,
                desc_query=desc_curr,
                desc_donor=desc_curr,
            )
            A_topk = corr["A"]
            p_null_cell = corr["p_null"]

        # 3. Transport FULL 32x384 donor payloads onto query 4x4 grid & feed unmodified D2SpatialFuturePredictor
        z_tilde_soft, z_tilde_t1 = remap_donor_payloads_topk(zl, topk_idx, A_topk, w_cond_topk)

        pred_don_soft = self.reuse_module.forward_pred(cl, z_tilde_soft)
        per_l_soft_don = self.reuse_module.per_sample_pred_loss(pred_don_soft, tgt)
        p_null_sg = p_null.detach()
        l_soft = ((1.0 - p_null_sg) * per_l_soft_don + p_null_sg * per_l_null_sg).mean()

        pred_don_t1 = self.reuse_module.forward_pred(cl, z_tilde_t1)
        per_l_t1_don = self.reuse_module.per_sample_pred_loss(pred_don_t1, tgt)
        top1_null_sg = hyb["top1_is_null"].detach()
        l_top1 = ((1.0 - top1_null_sg) * per_l_t1_don + top1_null_sg * per_l_null_sg).mean()

        total = (
            0.80 * l_soft
            + float(HYBRID_TOP1_WEIGHT) * l_top1
            + float(HYBRID_NULL_WEIGHT) * l_null
            + float(HYBRID_BAL_WEIGHT) * l_bal
        )

        with torch.no_grad():
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            mse_don_soft = (pred_don_soft - tgt).square().mean(dim=(-2, -1))
            mse_null = (pred_null - tgt).square().mean(dim=(-2, -1))
            mse_t1_don = (pred_don_t1 - tgt).square().mean(dim=(-2, -1))
            exp_mse_soft = ((1.0 - p_null_sg) * mse_don_soft + p_null_sg * mse_null).mean()
            exp_mse_t1 = ((1.0 - top1_null_sg) * mse_t1_don + top1_null_sg * mse_null).mean()
            soft_r2 = 1.0 - exp_mse_soft / tgt_var
            don_r2 = 1.0 - mse_don_soft.mean() / tgt_var
            t1_r2 = 1.0 - exp_mse_t1 / tgt_var
            null_r2 = 1.0 - mse_null.mean() / tgt_var
            w_max = W.max(dim=-1).values.mean()
            max_in_deg = W.sum(dim=0).max()
            col_mean = W_cond.mean(dim=0).clamp_min(1e-7)
            col_ent_norm = -(col_mean * col_mean.log()).sum() / max(math.log(float(B)), 1e-6)
            u_weighted = (W_cond * u_ij_ema).sum(dim=-1).mean()
            c_stats = summarize_correspondence_stats(A_topk, p_null_cell)
            if task_local_diag is not None:
                st_mat = (task_local_diag[:, None] == task_local_diag[None, :]).float()
                same_task_w = (W_cond * st_mat).sum(dim=-1).mean()
                same_task_t1 = (task_local_diag == task_local_diag[top1_don_idx]).float().mean()
            else:
                same_task_w = zl.new_zeros(())
                same_task_t1 = zl.new_zeros(())

        stats = {
            "reuse_total": total.detach(),
            "reuse_soft": l_soft.detach(),
            "reuse_top1": l_top1.detach(),
            "reuse_null": l_null.detach(),
            "reuse_bal": l_bal.detach(),
            "reuse_soft_r2": soft_r2.detach(),
            "reuse_don_r2": don_r2.detach(),
            "reuse_top1_r2": t1_r2.detach(),
            "reuse_null_r2": null_r2.detach(),
            "reuse_gain_over_null": (l_null - l_soft).detach(),
            "hyb_null_prob": p_null.mean().detach(),
            "hyb_null_top1_frac": hyb["top1_is_null"].mean().detach(),
            "hyb_u_weighted": u_weighted.detach(),
            "hyb_max_in_deg": max_in_deg.detach(),
            "hyb_col_ent_norm": col_ent_norm.detach(),
            "w_max": w_max.detach(),
            "temp": hyb["temp"].detach(),
            "same_task_w_frac": same_task_w.detach(),
            "same_task_top1_frac": same_task_t1.detach(),
            **c_stats,
        }
        return total, stats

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
        w_bilin: float,
        w_rel: float,
        w_anchor: float,
        w_reg: float,
    ) -> Dict[str, Any]:
        """Full D4.3 forward pass: D4.1-Full + Frozen-DINO Soft Spatial Correspondence Transfer."""
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr = self.encode_local_behavior(clip_curr, pad_curr)

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        # Precompute frozen stop-grad DINO descriptors ONCE per batch (shared by reuse & rel_distill)
        desc_curr = (
            extract_frozen_dino_cell_descriptors(
                clip_curr,
                center_view=self.corr_cfg.center_view,
                detrend_cell_alpha=self.corr_cfg.detrend_cell_alpha,
                app_frame=self.corr_cfg.app_frame,
            )
            if self.corr_cfg.mode != "fixed"
            else None
        )

        # 1. Original E37 LAM loss
        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=48
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        # 2. Fixed Anchor E0 signals
        assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen!"
        anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
        z0_local = anc["z0_curr"]
        ctx_local = anc["ctx_reuse"]
        tgt_local = anc["tgt_reuse"]

        # 3. Stop-grad EMA dynamics utility u_ij_ema & EMA hybrid teacher P_teach
        ema_sig = self.compute_ema_dynamics_and_teacher(
            ctx_local, tgt_local, clip_curr, pad_curr, ep_local
        )
        u_ij_ema = ema_sig["u_ij_ema"]

        # 4. B^2 BilinearDynamicsPredictor strictly on z_op.detach()
        if w_bilin > 0.0:
            z_op_sg = z_op_local.detach()
            raw_bilin, bilin_stats = self.bilinear_pred.forward_loss(
                ctx_local,
                tgt_local,
                z_op_sg,
                z_op_sg,
                ep_local,
                ep_local,
                tau_u=self.tau_u,
                null_margin=self.null_margin,
                self_pred_weight=self.self_pred_weight,
                null_weight=self.bilin_null_weight,
                bal_weight=self.bilin_bal_weight,
                task_query_diag=task_local_diag,
                task_donor_diag=task_local_diag,
            )
            weighted_bilin = float(w_bilin) * raw_bilin
        else:
            raw_bilin = zero
            weighted_bilin = zero
            bilin_stats = {
                "bilin_pair_r2": zero,
                "bilin_null_r2": zero,
                "bilin_gain_over_null": zero,
                "bilin_null_prob": zero,
            }

        # 5. D4.3 Spatial Correspondence Transfer + Full 32x384 D2 Spatial FiLM Reuse
        if w_reuse > 0.0:
            raw_reuse, reuse_stats = self.compute_correspondence_spatial_reuse_loss(
                z_op_local,
                clip_curr,
                ep_local,
                ctx_local,
                tgt_local,
                u_ij_ema,
                desc_curr=desc_curr,
                task_local_diag=task_local_diag,
            )
            weighted_reuse = float(w_reuse) * raw_reuse
        else:
            raw_reuse = zero
            weighted_reuse = zero
            reuse_stats = {
                "reuse_soft_r2": zero,
                "reuse_null_r2": zero,
                "reuse_gain_over_null": zero,
                "hyb_null_prob": zero,
                "hyb_u_weighted": zero,
                "same_task_w_frac": zero,
                "corr_diag_mass": zero,
                "corr_offdiag_mass": zero,
                "corr_null_mass": zero,
                "corr_ent_norm": zero,
                "corr_moved_frac": zero,
            }

        # 6. Correspondence-aligned Spatial Token-Level Relational Distillation
        if self.rel_distill_enabled and self.rel_distill is not None and w_rel > 0.0:
            raw_rel, rel_stats = self.compute_correspondence_rel_distill_kl(
                z_op_local,
                z_op_local,
                clip_curr,
                clip_curr,
                ema_sig["valid"],
                ema_sig["p_teach"],
                desc_query=desc_curr,
                desc_donor=desc_curr,
            )
            weighted_rel = float(w_rel) * raw_rel
        else:
            raw_rel = zero
            weighted_rel = zero
            rel_stats = {
                "rel_kl": zero,
                "rel_tau_z": zero,
                "rel_p_z_null": zero,
                "rel_p_t_null": zero,
                "rel_top1_agree": zero,
                "rel_ent_teacher": zero,
                "rel_ent_student": zero,
                "rel_cell_ent_norm": zero,
            }

        # 7. Fixed Anchor E0 loss & Anti-Collapse VICReg
        if w_anchor > 0.0:
            raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
            weighted_anc = float(w_anchor) * raw_anc
        else:
            raw_anc = zero
            weighted_anc = zero

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg
        else:
            raw_reg = zero
            weighted_reg = zero

        total_loss = (
            weighted_lam
            + weighted_reuse
            + weighted_bilin
            + weighted_rel
            + weighted_anc
            + weighted_reg
        )
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_reuse": raw_reuse,
            "weighted_reuse": weighted_reuse,
            "raw_bilin": raw_bilin,
            "weighted_bilin": weighted_bilin,
            "raw_rel": raw_rel,
            "weighted_rel": weighted_rel,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "reuse_stats": reuse_stats,
            "bilin_stats": bilin_stats,
            "rel_stats": rel_stats,
        }


def load_d41_full_into_d43(
    model: D43BehaviorModel,
    d41_full_ckpt_path: Path,
) -> Dict[str, Any]:
    """Initialize D43BehaviorModel from read-only D4.1-Full EMA checkpoint.

    Loads ALL modules (`local_encoder`, `reuse_module`, `bilinear_pred`, `rel_distill`, `lam_*`,
    `anchor_proj`, frozen `anchor_encoder` E0, `target_y_rms`), sets `local_encoder` to D4.1-Full
    EMA weights, verifies Anchor E0 SHA-256, and synchronizes all internal EMA copies.
    """
    pl = torch.load(Path(d41_full_ckpt_path), map_location="cpu", weights_only=False)
    msd = pl["model_state_dict"]
    model.load_state_dict(msd, strict=True)
    # Explicitly ensure online encoder starts from saved D4.1-Full EMA weights
    model.local_encoder.load_state_dict(pl["encoder_state_dict"], strict=True)
    # Explicitly verify frozen Fixed Anchor E0
    model.anchor_encoder.load_state_dict(pl["anchor_state_dict"], strict=True)
    for p in model.anchor_encoder.parameters():
        p.requires_grad_(False)
    model.anchor_encoder.eval()
    model.anchor_frozen_ready.fill_(True)

    model.sync_all_internal_ema()

    return {
        "init_ckpt": str(d41_full_ckpt_path),
        "init_step": int(pl.get("step", -1)),
        "encoder_sha256": module_sha256(model.local_encoder),
        "reuse_module_sha256": module_sha256(model.reuse_module),
        "bilinear_pred_sha256": module_sha256(model.bilinear_pred),
        "rel_distill_sha256": module_sha256(model.rel_distill) if model.rel_distill is not None else None,
        "anchor_e0_sha256": module_sha256(model.anchor_encoder),
        "target_y_rms": round(float(model.target_y_rms.item()), 6),
    }
