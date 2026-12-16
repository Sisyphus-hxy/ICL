"""D4.2 Model — Phase-aware Behavioral Correspondence Learning (`D4.2-L` & `D4.2-LN`).

Strictly locks D4.1-Full / D2 E38-B base architecture:
  - 42.57M `D2SpatialBehaviorEncoder`, `(B, 32, 768) = [z_ctx (384D), z_op (384D)]`, `W=0`.
  - E37 LAM + permanently frozen Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`).
  - Original `t+16` Future Dynamic Target `y_local`.
  - B^2 `BilinearDynamicsPredictor` (trained strictly on `z_op.detach()`, zero 32D bottleneck
    gradient into `local_encoder`) + D2 `D2SpatialReuseModule` (32x384 Spatial FiLM Payload)
    + unchanged 32-token `SpatialRelationalDistillationHead` (0.15M, `lambda_rel=0.03`).

Incremental Phase-aware Additions (auxiliary pretraining heads ONLY — discarded after pretraining;
downstream `32 x 768` interface and `37.54M D2CompactPolicy` remain 100% untouched):
  1. `D4.2-L` (Stage-level Target):
       - Frozen Fixed Anchor `E0` encodes the detected stage endpoint window `V_{stage}` with the
         EXACT same `32 x 384` Future Dynamic Target interface:
           `y_stage = sg[E_0(V_stage) - 0.5 E_0(S(V_stage))].z_op / target_y_stage_rms`.
       - Dedicated `stage_pred` (`D2SpatialFuturePredictor`, initialized from D2 `forward_pred`)
         predicts `y_stage` from `(ctx_local, z_tilde_soft / z_tilde_t1)` routed by the SAME B^2
         hybrid edges, weighted by unsupervised boundary confidence `stage_conf`, plus an honest
         calibrated Null baseline `stage_pred(ctx.detach(), 0)`.
       - `L = L_local + lambda_s * L_stage + lambda_r * L_rel` (+ LAM, Bilin-detached, Anchor, Reg).
  2. `D4.2-LN` (Process Counterfactual Margin Ranking Loss — activated ONLY in Phase 2):
       - Mines 3 task-ID-free, manual-label-free process counterfactual hard negatives per query:
           (a) Same-BG, Different-Stage (`neg_bg`) from same episode in a different pseudo-stage;
           (b) Same-Object / Same-Static-Scene, Different-Goal (`neg_obj`, highest `cos(ctx_i, ctx_j)`);
           (c) High-Behavior-Similarity, Different-Execution (`neg_exec`, highest `s_beh_ij` with `u_ema < 0`).
       - Strictly filters out behaviorally compatible false negatives via BOTH EMA dynamics utility
         (`u_ema <= compat_u_max`) AND frozen `E0` local/stage target cosine (`<= compat_tgt_cos_max`).
       - Computes `L_cf = max(0, m + e(i, j^+) - e(i, j^-))` through FROZEN EMA spatial FiLM predictors
         (`reuse_module_ema.forward_pred` + `stage_pred_ema`) so predictor weights CANNOT cheat by
         inflating negative errors — 100% of `L_cf` gradients shape `z_op` (`local_encoder`).
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_d.d2.model import (
    D2BehaviorModel,
    D2SpatialFuturePredictor,
    make_static_twin_p4x4,
    module_sha256,
)
from exp_d.d4.model import BilinearDynamicsPredictor
from exp_d.d4_1.model import (
    D41BehaviorModel,
    compute_hybrid_edge_distribution,
    load_d2_and_d4_warmup_into_d41,
)

from . import (
    BILINEAR_BAL_WEIGHT,
    BILINEAR_CTX_HIDDEN,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    BILINEAR_U_BOTTLENECK,
    BILINEAR_V_HIDDEN,
    D42_CF_COMPAT_TGT_COS_MAX,
    D42_CF_COMPAT_U_MAX,
    D42_CF_COS_MARGIN,
    D42_CF_COS_WEIGHT,
    D42_CF_MARGIN,
    D42_CF_POS_MIN_U,
    D42_STAGE_NULL_WEIGHT,
    D42_STAGE_TOP1_WEIGHT,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    HYBRID_BAL_WEIGHT,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_NULL_WEIGHT,
    HYBRID_TOP1_WEIGHT,
    HYBRID_TOP_K,
    NUM_SPATIAL_TOKENS,
    STATE_DIM,
    STATIC_ALPHA,
)


class D42BehaviorModel(D41BehaviorModel):
    """D4.2 Model extending D4.1-Full with Stage-level Target (`D4.2-L`) and optional Process CF (`D4.2-LN`)."""

    def __init__(
        self,
        *,
        init_seed: int = 42,
        rel_distill_enabled: bool = True,
        stage_enabled: bool = True,
        stage_bilinear_enabled: bool = False,
        stage_horizon_cond: bool = False,
        cf_enabled: bool = False,
        stage_top1_weight: float = D42_STAGE_TOP1_WEIGHT,
        stage_null_weight: float = D42_STAGE_NULL_WEIGHT,
        cf_margin: float = D42_CF_MARGIN,
        cf_cos_margin: float = D42_CF_COS_MARGIN,
        cf_cos_weight: float = D42_CF_COS_WEIGHT,
        cf_pos_min_u: float = D42_CF_POS_MIN_U,
        cf_compat_u_max: float = D42_CF_COMPAT_U_MAX,
        cf_compat_tgt_cos_max: float = D42_CF_COMPAT_TGT_COS_MAX,
        cf_stage_weight: float = 0.50,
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
        self.stage_enabled = bool(stage_enabled)
        self.stage_bilinear_enabled = bool(stage_bilinear_enabled)
        self.stage_horizon_cond = bool(stage_horizon_cond)
        self.cf_enabled = bool(cf_enabled)
        self.stage_top1_weight = float(stage_top1_weight)
        self.stage_null_weight = float(stage_null_weight)
        self.cf_margin = float(cf_margin)
        self.cf_cos_margin = float(cf_cos_margin)
        self.cf_cos_weight = float(cf_cos_weight)
        self.cf_pos_min_u = float(cf_pos_min_u)
        self.cf_compat_u_max = float(cf_compat_u_max)
        self.cf_compat_tgt_cos_max = float(cf_compat_tgt_cos_max)
        self.cf_stage_weight = float(cf_stage_weight)

        self.register_buffer("target_y_stage_rms", torch.ones(1, dtype=torch.float32))

        if self.stage_enabled:
            self.stage_pred: Optional[D2SpatialFuturePredictor] = D2SpatialFuturePredictor(
                tok_dim=self.op_dim,
                hidden_dim=512,
                dropout=float(dropout),
            )
            self.stage_pred_ema: Optional[D2SpatialFuturePredictor] = copy.deepcopy(self.stage_pred)
            for p in self.stage_pred_ema.parameters():
                p.requires_grad_(False)
            self.stage_pred_ema.eval()
        else:
            self.stage_pred = None
            self.stage_pred_ema = None

        if self.stage_enabled and self.stage_horizon_cond:
            self.stage_dt_emb: Optional[nn.Module] = nn.Sequential(
                nn.Linear(1, 64),
                nn.GELU(),
                nn.Linear(64, self.op_dim),
            )
            nn.init.zeros_(self.stage_dt_emb[-1].weight)
            nn.init.zeros_(self.stage_dt_emb[-1].bias)
            self.stage_dt_emb_ema: Optional[nn.Module] = copy.deepcopy(self.stage_dt_emb)
            for p in self.stage_dt_emb_ema.parameters():
                p.requires_grad_(False)
            self.stage_dt_emb_ema.eval()
        else:
            self.stage_dt_emb = None
            self.stage_dt_emb_ema = None

        if self.stage_enabled and self.stage_bilinear_enabled:
            self.bilinear_stage_pred: Optional[BilinearDynamicsPredictor] = BilinearDynamicsPredictor(
                tok_dim=self.op_dim,
                num_tokens=NUM_SPATIAL_TOKENS,
                rank=int(bilinear_rank),
                ctx_hidden=BILINEAR_CTX_HIDDEN,
                u_bottleneck=BILINEAR_U_BOTTLENECK,
                v_hidden=BILINEAR_V_HIDDEN,
                dropout=float(dropout),
            )
            self.bilinear_stage_pred_ema: Optional[BilinearDynamicsPredictor] = copy.deepcopy(
                self.bilinear_stage_pred
            )
            for p in self.bilinear_stage_pred_ema.parameters():
                p.requires_grad_(False)
            self.bilinear_stage_pred_ema.eval()
        else:
            self.bilinear_stage_pred = None
            self.bilinear_stage_pred_ema = None

    @torch.no_grad()
    def sync_all_internal_ema(self) -> None:
        super().sync_all_internal_ema()
        for src, dst in (
            (self.stage_pred, self.stage_pred_ema),
            (self.stage_dt_emb, self.stage_dt_emb_ema),
            (self.bilinear_stage_pred, self.bilinear_stage_pred_ema),
        ):
            if src is not None and dst is not None:
                dst.load_state_dict(src.state_dict(), strict=True)
                for p in dst.parameters():
                    p.requires_grad_(False)
                dst.eval()

    @torch.no_grad()
    def update_internal_ema(self, decay: float = 0.996) -> None:
        super().update_internal_ema(decay=decay)
        for src, dst in (
            (self.stage_pred, self.stage_pred_ema),
            (self.stage_dt_emb, self.stage_dt_emb_ema),
            (self.bilinear_stage_pred, self.bilinear_stage_pred_ema),
        ):
            if src is not None and dst is not None:
                for p_ema, p in zip(dst.parameters(), src.parameters()):
                    p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def _cond_stage_ctx(
        self, ctx: torch.Tensor, stage_dt: Optional[torch.Tensor], *, use_ema: bool = False
    ) -> torch.Tensor:
        emb_mod = self.stage_dt_emb_ema if use_ema else self.stage_dt_emb
        if emb_mod is None or stage_dt is None:
            return ctx
        dt_vec = emb_mod(stage_dt.float().unsqueeze(-1)).unsqueeze(1)  # (B, 1, 384)
        return ctx + dt_vec

    @torch.no_grad()
    def compute_ema_phase_dynamics_and_teacher(
        self,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        ep_local: torch.Tensor,
        *,
        tgt_stage: Optional[torch.Tensor] = None,
        stage_conf: Optional[torch.Tensor] = None,
        stage_dt: Optional[torch.Tensor] = None,
        stage_u_beta: float = 0.0,
    ) -> Dict[str, Any]:
        """Compute EMA `u_local_ema`, optional `u_stage_ema`, and phase-aware hybrid teacher `P_teach`."""
        self.local_encoder_ema.eval()
        self.reuse_module_ema.eval()
        self.bilinear_pred_ema.eval()

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            z_op_ema = self.extract_z_op(
                self.local_encoder_ema(clip_curr, clip_pad_mask=pad_curr)
            ).float()

        pw_loc = self.bilinear_pred_ema.compute_pairwise_matrix(ctx_local, tgt_local, z_op_ema)
        u_loc_ema = pw_loc["u_ij"].detach()
        u_eff_ema = u_loc_ema
        u_st_ema = None

        if (
            self.stage_bilinear_enabled
            and self.bilinear_stage_pred_ema is not None
            and tgt_stage is not None
            and float(stage_u_beta) > 0.0
        ):
            self.bilinear_stage_pred_ema.eval()
            ctx_st_ema = self._cond_stage_ctx(ctx_local, stage_dt, use_ema=True)
            pw_st = self.bilinear_stage_pred_ema.compute_pairwise_matrix(ctx_st_ema, tgt_stage, z_op_ema)
            u_st_ema = pw_st["u_ij"].detach().clamp(-1.0, 1.0)
            cw = (
                stage_conf.float().clamp(0.0, 1.0)[:, None]
                if stage_conf is not None
                else torch.ones((ctx_local.shape[0], 1), device=ctx_local.device)
            )
            u_eff_ema = u_loc_ema + float(stage_u_beta) * cw * u_st_ema

        hyb_ema = compute_hybrid_edge_distribution(
            self.reuse_module_ema,
            z_op_ema,
            z_op_ema,
            u_eff_ema,
            ep_local,
            ep_local,
            gamma_dyn=self.gamma_dyn,
            null_prior_ratio=self.null_prior_ratio,
            top_k=self.top_k_donors,
        )
        return {
            "z_op_ema": z_op_ema,
            "u_loc_ema": u_loc_ema,
            "u_stage_ema": u_st_ema,
            "u_ij_ema": u_eff_ema,
            "p_teach": hyb_ema["P_ext"].detach(),
            "valid": hyb_ema["valid"],
            "hyb_ema": hyb_ema,
        }

    @torch.no_grad()
    def encode_stage_anchor_target(
        self,
        clip_stage: torch.Tensor,
        pad_stage: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode stage-endpoint window using permanently frozen Fixed Anchor `E0` (exact `t+16` interface)."""
        enc = self.anchor_encoder
        enc.eval()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_stage.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            z0_st = self.extract_z_op(enc(clip_stage, clip_pad_mask=pad_stage)).float()
            st_twin = make_static_twin_p4x4(clip_stage, pad_stage)
            c0_st = self.extract_z_op(enc(st_twin, clip_pad_mask=pad_stage)).float()
            y_raw = z0_st - self.static_alpha * c0_st
            tgt_stage = y_raw / self.target_y_stage_rms.clamp_min(1e-3)
        return tgt_stage.detach()

    @torch.no_grad()
    def encode_local_dynamic_target_only(
        self,
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode local Future Dynamic Target `y_local` using permanently frozen Fixed Anchor `E0`."""
        enc = self.anchor_encoder
        enc.eval()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_fut.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            z0_f = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()
            st_f = make_static_twin_p4x4(clip_fut, pad_fut)
            c0_f = self.extract_z_op(enc(st_f, clip_pad_mask=pad_fut)).float()
            y_raw = z0_f - self.static_alpha * c0_f
            tgt = y_raw / self.target_y_rms.clamp_min(1e-3)
        return tgt.detach()

    def compute_hybrid_local_and_stage_loss(
        self,
        z_op_local: torch.Tensor,
        ep_local: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        u_ij_ema: torch.Tensor,
        *,
        tgt_stage: Optional[torch.Tensor] = None,
        stage_conf: Optional[torch.Tensor] = None,
        stage_dt: Optional[torch.Tensor] = None,
        compute_stage: bool = False,
        task_local_diag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Jointly compute D4.1 `L_local` and D4.2-L `L_stage` over the shared B^2 Hybrid Spatial Reuse graph."""
        zl = z_op_local.float()  # (B, 32, 384)
        cl = ctx_local.float()
        tgt = tgt_local.float()
        B = zl.shape[0]
        zero = zl.new_zeros(())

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
        W_cond_st = hyb["W_cond_st"]
        p_null = hyb["p_null"]
        l_bal = hyb["l_bal"]
        top1_don_idx = hyb["top1_don_idx"]
        p_null_sg = p_null.detach()
        top1_null_sg = hyb["top1_is_null"].detach()

        # Shared full 32x384 routed spatial payloads (ZERO compression!)
        z_tilde_soft = torch.einsum("bn,nsd->bsd", W_cond, zl)
        z_tilde_t1 = torch.einsum("bn,nsd->bsd", W_cond_st, zl)

        # ---- A. Original t+16 Local Spatial FiLM Reuse Loss (100% identical to D4.1) ----
        pred_null = self.reuse_module.forward_pred(cl.detach(), torch.zeros_like(zl))
        per_l_null = self.reuse_module.per_sample_pred_loss(pred_null, tgt)
        l_null = per_l_null.mean()
        per_l_null_sg = per_l_null.detach()

        pred_don_soft = self.reuse_module.forward_pred(cl, z_tilde_soft)
        per_l_soft_don = self.reuse_module.per_sample_pred_loss(pred_don_soft, tgt)
        l_soft = ((1.0 - p_null_sg) * per_l_soft_don + p_null_sg * per_l_null_sg).mean()

        pred_don_t1 = self.reuse_module.forward_pred(cl, z_tilde_t1)
        per_l_t1_don = self.reuse_module.per_sample_pred_loss(pred_don_t1, tgt)
        l_top1 = ((1.0 - top1_null_sg) * per_l_t1_don + top1_null_sg * per_l_null_sg).mean()

        raw_local = (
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
            if task_local_diag is not None:
                st_mat = (task_local_diag[:, None] == task_local_diag[None, :]).float()
                same_task_w = (W_cond * st_mat).sum(dim=-1).mean()
                same_task_t1 = (task_local_diag == task_local_diag[top1_don_idx]).float().mean()
            else:
                same_task_w = zero
                same_task_t1 = zero

        local_stats = {
            "reuse_total": raw_local.detach(),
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
        }

        # ---- B. D4.2-L Stage-Level Endpoint Prediction Loss (confidence-weighted, honest Null) ----
        if compute_stage and self.stage_enabled and self.stage_pred is not None and tgt_stage is not None:
            ts = tgt_stage.float()
            cw = (
                stage_conf.float().clamp(0.0, 1.0)
                if stage_conf is not None
                else torch.ones((B,), device=zl.device, dtype=torch.float32)
            )
            valid_st = cw > 0.0
            c_sum = cw.sum().clamp_min(1e-6)

            cl_st = self._cond_stage_ctx(cl, stage_dt, use_ema=False)
            pred_st_null = self.stage_pred(cl_st.detach(), torch.zeros_like(zl))
            per_ls_null = self.reuse_module.per_sample_pred_loss(pred_st_null, ts)
            ls_null = (cw * per_ls_null).sum() / c_sum
            per_ls_null_sg = per_ls_null.detach()

            pred_st_soft = self.stage_pred(cl_st, z_tilde_soft)
            per_ls_soft = self.reuse_module.per_sample_pred_loss(pred_st_soft, ts)
            ls_soft = (cw * ((1.0 - p_null_sg) * per_ls_soft + p_null_sg * per_ls_null_sg)).sum() / c_sum

            pred_st_t1 = self.stage_pred(cl_st, z_tilde_t1)
            per_ls_t1 = self.reuse_module.per_sample_pred_loss(pred_st_t1, ts)
            ls_t1 = (cw * ((1.0 - top1_null_sg) * per_ls_t1 + top1_null_sg * per_ls_null_sg)).sum() / c_sum

            raw_stage = (
                0.80 * ls_soft
                + self.stage_top1_weight * ls_t1
                + self.stage_null_weight * ls_null
            )

            with torch.no_grad():
                if valid_st.any():
                    ts_v = ts[valid_st]
                    st_var = (ts_v - ts_v.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    mse_s_soft = (pred_st_soft[valid_st] - ts_v).square().mean(dim=(-2, -1))
                    mse_s_null = (pred_st_null[valid_st] - ts_v).square().mean(dim=(-2, -1))
                    mse_s_t1 = (pred_st_t1[valid_st] - ts_v).square().mean(dim=(-2, -1))
                    pn_v = p_null_sg[valid_st]
                    tn_v = top1_null_sg[valid_st]
                    st_soft_r2 = 1.0 - ((1.0 - pn_v) * mse_s_soft + pn_v * mse_s_null).mean() / st_var
                    st_don_r2 = 1.0 - mse_s_soft.mean() / st_var
                    st_t1_r2 = 1.0 - ((1.0 - tn_v) * mse_s_t1 + tn_v * mse_s_null).mean() / st_var
                    st_null_r2 = 1.0 - mse_s_null.mean() / st_var
                else:
                    st_soft_r2 = st_don_r2 = st_t1_r2 = st_null_r2 = zero

            stage_stats = {
                "stage_total": raw_stage.detach(),
                "stage_soft": ls_soft.detach(),
                "stage_top1": ls_t1.detach(),
                "stage_null": ls_null.detach(),
                "stage_soft_r2": st_soft_r2.detach(),
                "stage_don_r2": st_don_r2.detach(),
                "stage_top1_r2": st_t1_r2.detach(),
                "stage_null_r2": st_null_r2.detach(),
                "stage_gain_over_null": (ls_null - ls_soft).detach(),
                "stage_valid_frac": valid_st.float().mean().detach(),
                "stage_conf_mean": cw[valid_st].mean().detach() if valid_st.any() else zero,
            }
        else:
            raw_stage = zero
            stage_stats = {
                "stage_total": zero,
                "stage_soft": zero,
                "stage_top1": zero,
                "stage_null": zero,
                "stage_soft_r2": zero,
                "stage_don_r2": zero,
                "stage_top1_r2": zero,
                "stage_null_r2": zero,
                "stage_gain_over_null": zero,
                "stage_valid_frac": zero,
                "stage_conf_mean": zero,
            }

        return raw_local, raw_stage, hyb, local_stats, stage_stats

    def _eval_ema_pair_error(
        self,
        ctx_q: torch.Tensor,
        z_op_donor: torch.Tensor,
        tgt_local_q: torch.Tensor,
        tgt_stage_q: Optional[torch.Tensor],
        stage_conf_q: Optional[torch.Tensor],
        stage_dt_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Differentiable behavioral error `e(i, j)` through FROZEN EMA FiLM predictors (anti-shortcut).

        All predictor parameters are frozen (`requires_grad=False`), so gradients flow strictly
        through `z_op_donor` into `local_encoder` (predictors cannot artificially inflate errors).
        """
        pred_loc = self.reuse_module_ema.forward_pred(ctx_q.detach(), z_op_donor.float())
        err = self.reuse_module.per_sample_pred_loss(pred_loc, tgt_local_q.detach())
        if (
            self.stage_enabled
            and self.stage_pred_ema is not None
            and tgt_stage_q is not None
            and self.cf_stage_weight > 0.0
        ):
            cw = (
                stage_conf_q.float().clamp(0.0, 1.0).detach()
                if stage_conf_q is not None
                else torch.ones_like(err)
            )
            ctx_st = self._cond_stage_ctx(ctx_q.detach(), stage_dt_q, use_ema=True)
            pred_st = self.stage_pred_ema(ctx_st, z_op_donor.float())
            err_st = self.reuse_module.per_sample_pred_loss(pred_st, tgt_stage_q.detach())
            err = err + self.cf_stage_weight * cw * err_st
        return err

    def compute_process_cf_loss(
        self,
        *,
        z_op_local: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        tgt_stage: Optional[torch.Tensor],
        stage_conf: Optional[torch.Tensor],
        stage_dt: Optional[torch.Tensor] = None,
        ep_local: torch.Tensor,
        u_ij_ema: torch.Tensor,
        u_loc_ema: Optional[torch.Tensor] = None,
        p_teach: torch.Tensor,
        s_beh: torch.Tensor,
        valid_cross: torch.Tensor,
        clip_bg_neg: Optional[torch.Tensor] = None,
        clip_bg_neg_fut: Optional[torch.Tensor] = None,
        bg_neg_valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Phase 2 (`D4.2-LN`) Process Counterfactual Margin Ranking Loss: `max(0, m + e(i, j^+) - e(i, j^-))`.

        Covers all 3 task-ID-free process counterfactual negative types with strict false-negative filtering:
          1. `neg_bg`  : Same-background (same episode), different pseudo-stage clip (`clip_bg_neg`).
          2. `neg_obj` : Same-object / visual-context (highest `cos(ctx_i, ctx_j)`), incompatible dynamics.
          3. `neg_exec`: High router/behavior similarity (`s_beh_ij`), harmful execution (`u_ema < 0`).
        """
        zl = z_op_local.float()
        B = zl.shape[0]
        dev = zl.device
        zero = zl.new_zeros(())

        # 1. Select positive cross-episode donor `j^+` from EMA hybrid teacher with verified positive utility
        with torch.no_grad():
            p_don = p_teach[:, :B].masked_fill(~valid_cross, -1.0)
            pos_idx = p_don.argmax(dim=-1)  # (B,)
            u_pos = u_ij_ema.gather(1, pos_idx[:, None]).squeeze(-1)  # (B,)
            pos_valid = (u_pos >= self.cf_pos_min_u) & valid_cross.gather(1, pos_idx[:, None]).squeeze(-1)

            # Target compatibility matrices for strict false-negative exclusion (ZERO Task IDs!)
            tl_n = F.normalize(tgt_local.detach().float().flatten(1), dim=-1, eps=1e-6)
            tgt_loc_cos = tl_n @ tl_n.T  # (B, B)

            if tgt_stage is not None and stage_conf is not None:
                ts_n = F.normalize(tgt_stage.detach().float().flatten(1), dim=-1, eps=1e-6)
                tgt_st_cos = ts_n @ ts_n.T
                both_st_val = (stage_conf[:, None] > 0.0) & (stage_conf[None, :] > 0.0)
                st_compat = both_st_val & (tgt_st_cos > self.cf_compat_tgt_cos_max)
            else:
                st_compat = torch.zeros((B, B), device=dev, dtype=torch.bool)

            # Strict false-negative exclusion across batch pairs (both local & phase utility must be non-positive)
            u_loc_chk = u_loc_ema if u_loc_ema is not None else u_ij_ema
            incompat_batch = (
                valid_cross
                & (u_ij_ema <= self.cf_compat_u_max)
                & (u_loc_chk <= self.cf_compat_u_max)
                & (tgt_loc_cos <= self.cf_compat_tgt_cos_max)
                & (~st_compat)
            )
            # Exclude positive donor itself
            incompat_batch.scatter_(1, pos_idx[:, None], False)

            # Type 2 (`neg_obj`): Same-object / visual context (highest cos(ctx_i, ctx_j)), different goal
            ctx_n = F.normalize(ctx_local.detach().float().flatten(1), dim=-1, eps=1e-6)
            ctx_sim = (ctx_n @ ctx_n.T).masked_fill(~incompat_batch, -1e9)
            neg_obj_idx = ctx_sim.argmax(dim=-1)
            neg_obj_valid = pos_valid & incompat_batch.any(dim=-1)

            # Type 3 (`neg_exec`): High behavior router similarity (`s_beh`), harmful execution (`u_ema < 0`)
            incompat_exec = incompat_batch & (u_ij_ema < 0.0) & (u_loc_chk < 0.0)
            s_beh_masked = s_beh.detach().masked_fill(~incompat_exec, -1e9)
            neg_exec_idx = s_beh_masked.argmax(dim=-1)
            neg_exec_valid = pos_valid & incompat_exec.any(dim=-1)

        def _tok_cos_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            an = F.normalize(a, dim=-1, eps=1e-6)
            bn = F.normalize(b, dim=-1, eps=1e-6)
            return 1.0 - (an * bn).sum(dim=-1).mean(dim=-1)

        # Positive pair error `e(i, j^+)` (EMA FiLM prediction error + 32-token spatial mismatch distance)
        e_pos = self._eval_ema_pair_error(ctx_local, zl[pos_idx], tgt_local, tgt_stage, stage_conf, stage_dt)
        d_pos = _tok_cos_dist(zl, zl[pos_idx])

        # Type 2 error & margin loss (`neg_obj`)
        e_neg_obj = self._eval_ema_pair_error(ctx_local, zl[neg_obj_idx], tgt_local, tgt_stage, stage_conf, stage_dt)
        d_neg_obj = _tok_cos_dist(zl, zl[neg_obj_idx])
        m_obj_raw = F.relu(self.cf_margin + e_pos - e_neg_obj)
        mc_obj_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_obj)
        l_cf_obj = (
            m_obj_raw[neg_obj_valid].mean() + self.cf_cos_weight * mc_obj_raw[neg_obj_valid].mean()
            if neg_obj_valid.any()
            else zero
        )

        # Type 3 error & margin loss (`neg_exec`)
        e_neg_exec = self._eval_ema_pair_error(ctx_local, zl[neg_exec_idx], tgt_local, tgt_stage, stage_conf, stage_dt)
        d_neg_exec = _tok_cos_dist(zl, zl[neg_exec_idx])
        m_exec_raw = F.relu(self.cf_margin + e_pos - e_neg_exec)
        mc_exec_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_exec)
        l_cf_exec = (
            m_exec_raw[neg_exec_valid].mean() + self.cf_cos_weight * mc_exec_raw[neg_exec_valid].mean()
            if neg_exec_valid.any()
            else zero
        )

        # Type 1 (`neg_bg`): Same-BG, Different-Stage (encode `clip_bg_neg` online + strict FN filter)
        if clip_bg_neg is not None and bg_neg_valid is not None and bg_neg_valid.any():
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_bg_neg.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                z_op_bg = self.extract_z_op(self.encode_local_behavior(clip_bg_neg)).float()

            with torch.no_grad():
                # Check compatibility via EMA bilinear utility (1-to-1 diagonal) AND frozen E0 local target cos
                with amp_ctx:
                    z_op_bg_ema = self.extract_z_op(self.local_encoder_ema(clip_bg_neg)).float()
                pw_bg = self.bilinear_pred_ema.compute_pairwise_matrix(ctx_local, tgt_local, z_op_bg_ema)
                u_bg_ema = pw_bg["u_ij"].diagonal()  # (B,)

                if clip_bg_neg_fut is not None:
                    tgt_bg_loc = self.encode_local_dynamic_target_only(clip_bg_neg_fut)
                    bg_loc_n = F.normalize(tgt_bg_loc.flatten(1), dim=-1, eps=1e-6)
                    bg_tgt_cos = (tl_n * bg_loc_n).sum(dim=-1)
                else:
                    bg_tgt_cos = torch.zeros((B,), device=dev, dtype=torch.float32)

                bg_pass_fn = (u_bg_ema <= self.cf_compat_u_max) & (bg_tgt_cos <= self.cf_compat_tgt_cos_max)
                neg_bg_valid = pos_valid & bg_neg_valid.bool() & bg_pass_fn
                fn_filtered_bg_frac = (
                    (~bg_pass_fn)[bg_neg_valid.bool()].float().mean()
                    if bg_neg_valid.bool().any()
                    else zero
                )

            e_neg_bg = self._eval_ema_pair_error(ctx_local, z_op_bg, tgt_local, tgt_stage, stage_conf, stage_dt)
            d_neg_bg = _tok_cos_dist(zl, z_op_bg)
            m_bg_raw = F.relu(self.cf_margin + e_pos - e_neg_bg)
            mc_bg_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_bg)
            l_cf_bg = (
                m_bg_raw[neg_bg_valid].mean() + self.cf_cos_weight * mc_bg_raw[neg_bg_valid].mean()
                if neg_bg_valid.any()
                else zero
            )
        else:
            neg_bg_valid = torch.zeros((B,), device=dev, dtype=torch.bool)
            e_neg_bg = e_pos.detach()
            d_neg_bg = d_pos.detach()
            m_bg_raw = zero.expand(B)
            mc_bg_raw = zero.expand(B)
            l_cf_bg = zero
            fn_filtered_bg_frac = zero

        # Equal weight across the 3 process counterfactual types (only averaging types with valid triplets)
        terms = []
        if neg_bg_valid.any():
            terms.append(l_cf_bg)
        if neg_obj_valid.any():
            terms.append(l_cf_obj)
        if neg_exec_valid.any():
            terms.append(l_cf_exec)
        raw_cf = sum(terms) / float(len(terms)) if terms else zero

        with torch.no_grad():
            stats = {
                "cf_total": raw_cf.detach(),
                "cf_loss_bg": l_cf_bg.detach(),
                "cf_loss_obj": l_cf_obj.detach(),
                "cf_loss_exec": l_cf_exec.detach(),
                "cf_pos_valid_frac": pos_valid.float().mean().detach(),
                "cf_bg_valid_frac": neg_bg_valid.float().mean().detach(),
                "cf_bg_fn_filtered_frac": fn_filtered_bg_frac.detach(),
                "cf_bg_active_frac": (m_bg_raw[neg_bg_valid] > 0).float().mean().detach() if neg_bg_valid.any() else zero,
                "cf_obj_active_frac": (m_obj_raw[neg_obj_valid] > 0).float().mean().detach() if neg_obj_valid.any() else zero,
                "cf_exec_active_frac": (m_exec_raw[neg_exec_valid] > 0).float().mean().detach() if neg_exec_valid.any() else zero,
                "cf_cos_bg_active_frac": (mc_bg_raw[neg_bg_valid] > 0).float().mean().detach() if neg_bg_valid.any() else zero,
                "cf_cos_obj_active_frac": (mc_obj_raw[neg_obj_valid] > 0).float().mean().detach() if neg_obj_valid.any() else zero,
                "cf_cos_exec_active_frac": (mc_exec_raw[neg_exec_valid] > 0).float().mean().detach() if neg_exec_valid.any() else zero,
                "cf_err_pos": e_pos[pos_valid].mean().detach() if pos_valid.any() else zero,
                "cf_margin_bg": (e_neg_bg - e_pos)[neg_bg_valid].mean().detach() if neg_bg_valid.any() else zero,
                "cf_margin_obj": (e_neg_obj - e_pos)[neg_obj_valid].mean().detach() if neg_obj_valid.any() else zero,
                "cf_margin_exec": (e_neg_exec - e_pos)[neg_exec_valid].mean().detach() if neg_exec_valid.any() else zero,
                "cf_cos_gap_bg": (d_neg_bg - d_pos)[neg_bg_valid].mean().detach() if neg_bg_valid.any() else zero,
                "cf_cos_gap_obj": (d_neg_obj - d_pos)[neg_obj_valid].mean().detach() if neg_obj_valid.any() else zero,
                "cf_cos_gap_exec": (d_neg_exec - d_pos)[neg_exec_valid].mean().detach() if neg_exec_valid.any() else zero,
            }
        return raw_cf, stats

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
        clip_stage: Optional[torch.Tensor] = None,
        stage_conf: Optional[torch.Tensor] = None,
        stage_dt: Optional[torch.Tensor] = None,
        stage_u_beta: float = 0.0,
        clip_bg_neg: Optional[torch.Tensor] = None,
        clip_bg_neg_fut: Optional[torch.Tensor] = None,
        bg_neg_valid: Optional[torch.Tensor] = None,
        task_local_diag: Optional[torch.Tensor] = None,
        w_lam: float,
        w_reuse: float,
        w_stage: float,
        w_bilin: float,
        w_rel: float,
        w_cf: float,
        w_anchor: float,
        w_reg: float,
    ) -> Dict[str, Any]:
        """Full D4.2 forward pass (`L = L_local + lambda_s * L_stage + lambda_r * L_rel + lambda_cf * L_cf + ...`)."""
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr = self.encode_local_behavior(clip_curr, pad_curr)

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        # 1. Original E37 LAM loss
        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=48
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        # 2. Permanently Frozen Fixed Anchor E0 signals (local t+16 + stage endpoint)
        assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen!"
        anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
        z0_local = anc["z0_curr"]
        ctx_local = anc["ctx_reuse"]
        tgt_local = anc["tgt_reuse"]

        tgt_stage: Optional[torch.Tensor] = None
        if self.stage_enabled and clip_stage is not None:
            tgt_stage = self.encode_stage_anchor_target(clip_stage)

        # 3. Stop-grad EMA phase-aware dynamics utility `u_ij_ema` & EMA hybrid teacher `P_teach`
        ema_sig = self.compute_ema_phase_dynamics_and_teacher(
            ctx_local,
            tgt_local,
            clip_curr,
            pad_curr,
            ep_local,
            tgt_stage=tgt_stage,
            stage_conf=stage_conf,
            stage_dt=stage_dt,
            stage_u_beta=stage_u_beta,
        )
        u_ij_ema = ema_sig["u_ij_ema"]

        # 4. Train B^2 BilinearDynamicsPredictor(s) STRICTLY on `z_op.detach()` (zero 32D bottleneck grad!)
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
            if (
                self.stage_bilinear_enabled
                and self.bilinear_stage_pred is not None
                and tgt_stage is not None
                and stage_conf is not None
            ):
                vm = stage_conf.float() > 0.0
                if int(vm.sum().item()) >= 16:
                    ctx_st_b = self._cond_stage_ctx(ctx_local, stage_dt, use_ema=False).detach()
                    raw_bilin_st, bilin_st_stats = self.bilinear_stage_pred.forward_loss(
                        ctx_st_b[vm],
                        tgt_stage[vm],
                        z_op_sg[vm],
                        z_op_sg,
                        ep_local[vm],
                        ep_local,
                        tau_u=self.tau_u,
                        null_margin=self.null_margin,
                        self_pred_weight=self.self_pred_weight,
                        null_weight=self.bilin_null_weight,
                        bal_weight=self.bilin_bal_weight,
                    )
                    raw_bilin = raw_bilin + 0.50 * raw_bilin_st
                    bilin_stats["bilin_stage_r2"] = bilin_st_stats["bilin_pair_r2"]
            weighted_bilin = float(w_bilin) * raw_bilin
        else:
            raw_bilin = weighted_bilin = zero
            bilin_stats = {"bilin_pair_r2": zero, "bilin_null_r2": zero, "bilin_gain_over_null": zero}

        # 5. Shared B^2 Hybrid Edge Routing + Local (t+16) & Stage-Level Spatial FiLM Reuse
        need_local = w_reuse > 0.0
        need_stage = self.stage_enabled and (w_stage > 0.0) and (tgt_stage is not None)
        need_cf = self.cf_enabled and (w_cf > 0.0)
        if need_local or need_stage or need_cf:
            raw_reuse, raw_stage, hyb, reuse_stats, stage_stats = self.compute_hybrid_local_and_stage_loss(
                z_op_local,
                ep_local,
                ctx_local,
                tgt_local,
                u_ij_ema,
                tgt_stage=tgt_stage,
                stage_conf=stage_conf,
                stage_dt=stage_dt,
                compute_stage=need_stage,
                task_local_diag=task_local_diag,
            )
            weighted_reuse = float(w_reuse) * raw_reuse if need_local else zero
            weighted_stage = float(w_stage) * raw_stage if need_stage else zero
        else:
            raw_reuse = weighted_reuse = raw_stage = weighted_stage = zero
            hyb = None
            reuse_stats = {"reuse_soft_r2": zero, "reuse_null_r2": zero, "reuse_gain_over_null": zero, "hyb_null_prob": zero, "hyb_u_weighted": zero}
            stage_stats = {"stage_soft_r2": zero, "stage_null_r2": zero, "stage_gain_over_null": zero, "stage_valid_frac": zero}

        # 6. D4.1 Unchanged Spatial Token-Level Relational Distillation
        if self.rel_distill_enabled and self.rel_distill is not None and w_rel > 0.0:
            raw_rel, rel_stats = self.rel_distill.forward_kl(
                z_op_local,
                z_op_local,
                ema_sig["valid"],
                ema_sig["p_teach"],
            )
            weighted_rel = float(w_rel) * raw_rel
        else:
            raw_rel = weighted_rel = zero
            rel_stats = {"rel_kl": zero, "rel_top1_agree": zero, "rel_cell_ent_norm": zero}

        # 7. Phase 2 (`D4.2-LN`) Process Counterfactual Margin Ranking Loss
        if need_cf and hyb is not None:
            raw_cf, cf_stats = self.compute_process_cf_loss(
                z_op_local=z_op_local,
                ctx_local=ctx_local,
                tgt_local=tgt_local,
                tgt_stage=tgt_stage,
                stage_conf=stage_conf,
                stage_dt=stage_dt,
                ep_local=ep_local,
                u_ij_ema=u_ij_ema,
                u_loc_ema=ema_sig["u_loc_ema"],
                p_teach=ema_sig["p_teach"],
                s_beh=hyb["s_beh"],
                valid_cross=ema_sig["valid"],
                clip_bg_neg=clip_bg_neg,
                clip_bg_neg_fut=clip_bg_neg_fut,
                bg_neg_valid=bg_neg_valid,
            )
            weighted_cf = float(w_cf) * raw_cf
        else:
            raw_cf = weighted_cf = zero
            cf_stats = {"cf_total": zero, "cf_loss_bg": zero, "cf_loss_obj": zero, "cf_loss_exec": zero}

        # 8. Fixed Anchor E0 & Anti-Collapse VICReg
        if w_anchor > 0.0:
            raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
            weighted_anc = float(w_anchor) * raw_anc
        else:
            raw_anc = weighted_anc = zero

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg
        else:
            raw_reg = weighted_reg = zero

        total_loss = (
            weighted_lam
            + weighted_reuse
            + weighted_stage
            + weighted_bilin
            + weighted_rel
            + weighted_cf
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
            "raw_stage": raw_stage,
            "weighted_stage": weighted_stage,
            "raw_bilin": raw_bilin,
            "weighted_bilin": weighted_bilin,
            "raw_rel": raw_rel,
            "weighted_rel": weighted_rel,
            "raw_cf": raw_cf,
            "weighted_cf": weighted_cf,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "reuse_stats": reuse_stats,
            "stage_stats": stage_stats,
            "bilin_stats": bilin_stats,
            "rel_stats": rel_stats,
            "cf_stats": cf_stats,
        }


def load_d2_and_d4_warmup_into_d42(
    model: D42BehaviorModel,
    d2_ckpt_path: Path,
    d4_warmup_ckpt_path: Path,
) -> Dict[str, Any]:
    """Initialize D42BehaviorModel from D2 E38-B 16K EMA + D4 validated Bilinear Warmup.

    Identical init to D4.1-Full, plus clean initialization of `stage_pred` from pretrained
    D2 `reuse_module.forward_pred` so stage FiLM predictions start well-conditioned in E0 space.
    """
    d2_pl = torch.load(Path(d2_ckpt_path), map_location="cpu", weights_only=False)
    w_pl = torch.load(Path(d4_warmup_ckpt_path), map_location="cpu", weights_only=False)
    gate_pass = bool(w_pl.get("extra_state", {}).get("gate_pass", False))
    if not gate_pass:
        raise RuntimeError(f"D4 Bilinear warmup checkpoint did not pass gate: {d4_warmup_ckpt_path}")

    msd = d2_pl["model_state_dict"]
    skip_prefixes = (
        "reuse_module_ema.",
        "bilinear_pred.",
        "bilinear_pred_ema.",
        "bilinear_stage_pred.",
        "bilinear_stage_pred_ema.",
        "rel_distill.",
        "stage_pred.",
        "stage_pred_ema.",
        "stage_dt_emb.",
        "stage_dt_emb_ema.",
        "target_y_stage_rms",
    )
    d2_keys = {k: v for k, v in msd.items() if not k.startswith(skip_prefixes)}
    missing, unexpected = model.load_state_dict(d2_keys, strict=False)
    bad_missing = [k for k in missing if not k.startswith(skip_prefixes)]
    if bad_missing or unexpected:
        raise RuntimeError(f"Unexpected D2 E38-B mismatch: bad_missing={bad_missing}, unexpected={unexpected}")

    # Load EMA encoder into online local_encoder (exact match to D4 / D4.1 init)
    model.local_encoder.load_state_dict(d2_pl["encoder_state_dict"], strict=True)
    model.anchor_encoder.load_state_dict(d2_pl["anchor_state_dict"], strict=True)
    for p in model.anchor_encoder.parameters():
        p.requires_grad_(False)
    model.anchor_encoder.eval()
    model.anchor_frozen_ready.fill_(True)

    # Load gate-verified D4 Bilinear Dynamics Predictor (and warm-start stage bilinear judge if enabled)
    model.bilinear_pred.load_state_dict(w_pl["bilinear_pred"], strict=True)
    if model.bilinear_stage_pred is not None:
        model.bilinear_stage_pred.load_state_dict(w_pl["bilinear_pred"], strict=True)

    # Warm-start stage_pred from D2's pretrained FiLM predictor (exact same E0 spatial target space!)
    if model.stage_pred is not None:
        model.stage_pred.load_state_dict(model.reuse_module.forward_pred.state_dict(), strict=True)

    model.sync_all_internal_ema()

    return {
        "d2_ckpt": str(d2_ckpt_path),
        "d2_step": int(d2_pl.get("step", -1)),
        "d4_warmup_ckpt": str(d4_warmup_ckpt_path),
        "d4_warmup_step": int(w_pl.get("step", -1)),
        "d4_warmup_gate_pass": gate_pass,
        "encoder_sha256": module_sha256(model.local_encoder),
        "reuse_module_sha256": module_sha256(model.reuse_module),
        "bilinear_pred_sha256": module_sha256(model.bilinear_pred),
        "anchor_e0_sha256": module_sha256(model.anchor_encoder),
        "target_y_rms": round(float(model.target_y_rms.item()), 6),
    }


def load_d2_for_continue(
    model: D2BehaviorModel,
    d2_ckpt_path: Path,
) -> Dict[str, Any]:
    """Initialize D2BehaviorModel from D2 E38-B 16K EMA for 12K budget-control continuation (`d2_continue`)."""
    d2_pl = torch.load(Path(d2_ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(d2_pl["model_state_dict"], strict=True)
    model.local_encoder.load_state_dict(d2_pl["encoder_state_dict"], strict=True)
    model.anchor_encoder.load_state_dict(d2_pl["anchor_state_dict"], strict=True)
    for p in model.anchor_encoder.parameters():
        p.requires_grad_(False)
    model.anchor_encoder.eval()
    model.anchor_frozen_ready.fill_(True)
    model.local_encoder_ema.load_state_dict(model.local_encoder.state_dict(), strict=True)
    model.state_encoder_ema.load_state_dict(model.state_encoder.state_dict(), strict=True)
    for mod in (model.local_encoder_ema, model.state_encoder_ema):
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.eval()
    return {
        "d2_ckpt": str(d2_ckpt_path),
        "d2_step": int(d2_pl.get("step", -1)),
        "encoder_sha256": module_sha256(model.local_encoder),
        "reuse_module_sha256": module_sha256(model.reuse_module),
        "anchor_e0_sha256": module_sha256(model.anchor_encoder),
        "target_y_rms": round(float(model.target_y_rms.item()), 6),
    }
