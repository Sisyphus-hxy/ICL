"""D4.2.1 Model — Rank-Preserving Process Discrimination (`D421BehaviorModel`).

Strictly subclasses `D42BehaviorModel` with ZERO architectural changes to:
  - 42.57M `D2SpatialBehaviorEncoder`, `32 x 768 = [z_ctx, z_op]`, `W=0`.
  - E37 LAM, permanently frozen Fixed Anchor `E0`, `t+16` local + high-conf Stage Target.
  - B^2 `BilinearDynamicsPredictor` (strictly detached `z_op`), 32x384 Spatial FiLM Reuse,
    and 32-token `SpatialRelationalDistillationHead`.

Implements ONLY the three D4.2.1 pretraining modifications:
  A. Pure prediction-error ranking (`w_cos = 0.0`):
       `L_cf = max(0, m_pred + e^+ - e^-)` via frozen EMA FiLM predictors (zero cosine repulsion
       gradient into 32x384 spatial tokens; cosine gaps logged under `torch.no_grad()`).
  B. Conditional stage routing (`stage_route_mask`):
       `u_eff[i, :] = u_loc[i, :] + beta * c_i * u_stage[i, :]` iff `stage_route_mask[i]` is True
       (strictly False for ALL Combination episodes and for short episodes with `< 3` high-conf
       boundaries; bit-exact `u_eff[i, :] == u_loc[i, :]` when False).
  C. Divergence-gated `neg_obj` counterfactual filtering:
       Preserves D4.2's double false-negative filter (`incompat_batch`), and activates `neg_obj`
       ONLY when query has entered the post-grasp goal-divergence stage (`stage_id >= 1`), BOTH
       clips have high-confidence divergent stage endpoints (`both_st_val & tgt_st_cos <= 0.25`),
       high-confidence dynamics incompatibility holds (`u_loc <= -0.10 & u_eff <= -0.10 & tgt_loc_cos <= 0.25`),
       and meaningful static scene/object overlap exists (`ctx_sim >= 0.50`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from exp_d.d4_1.model import compute_hybrid_edge_distribution
from exp_d.d4_2.model import D42BehaviorModel, load_d2_and_d4_warmup_into_d42

from . import (
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    D42_CF_COMPAT_TGT_COS_MAX,
    D42_CF_COMPAT_U_MAX,
    D42_CF_COS_MARGIN,
    D42_CF_POS_MIN_U,
    D42_STAGE_NULL_WEIGHT,
    D42_STAGE_TOP1_WEIGHT,
    D421_CF_COS_WEIGHT,
    D421_CF_OBJ_LOC_COS_MAX,
    D421_CF_OBJ_MIN_CTX_SIM,
    D421_CF_OBJ_MIN_STAGE_ID,
    D421_CF_OBJ_STAGE_COS_MAX,
    D421_CF_OBJ_U_MAX,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    STATE_DIM,
    STATIC_ALPHA,
)


class D421BehaviorModel(D42BehaviorModel):
    """D4.2.1 Model extending `D42BehaviorModel` with rank-preserving CF, conditional beta, and neg_obj filtering."""

    def __init__(
        self,
        *,
        init_seed: int = 42,
        rel_distill_enabled: bool = True,
        stage_enabled: bool = True,
        stage_bilinear_enabled: bool = True,
        stage_horizon_cond: bool = True,
        cf_enabled: bool = True,
        stage_top1_weight: float = D42_STAGE_TOP1_WEIGHT,
        stage_null_weight: float = D42_STAGE_NULL_WEIGHT,
        cf_margin: float = 0.45,
        cf_cos_margin: float = D42_CF_COS_MARGIN,
        cf_cos_weight: float = D421_CF_COS_WEIGHT,
        cf_pos_min_u: float = D42_CF_POS_MIN_U,
        cf_compat_u_max: float = D42_CF_COMPAT_U_MAX,
        cf_compat_tgt_cos_max: float = D42_CF_COMPAT_TGT_COS_MAX,
        cf_stage_weight: float = 0.50,
        cf_obj_div_filter: bool = True,
        cf_obj_min_stage_id: int = D421_CF_OBJ_MIN_STAGE_ID,
        cf_obj_u_max: float = D421_CF_OBJ_U_MAX,
        cf_obj_loc_cos_max: float = D421_CF_OBJ_LOC_COS_MAX,
        cf_obj_stage_cos_max: float = D421_CF_OBJ_STAGE_COS_MAX,
        cf_obj_min_ctx_sim: float = D421_CF_OBJ_MIN_CTX_SIM,
        cf_tangent_proj: bool = False,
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
            stage_enabled=stage_enabled,
            stage_bilinear_enabled=stage_bilinear_enabled,
            stage_horizon_cond=stage_horizon_cond,
            cf_enabled=cf_enabled,
            stage_top1_weight=stage_top1_weight,
            stage_null_weight=stage_null_weight,
            cf_margin=cf_margin,
            cf_cos_margin=cf_cos_margin,
            cf_cos_weight=cf_cos_weight,
            cf_pos_min_u=cf_pos_min_u,
            cf_compat_u_max=cf_compat_u_max,
            cf_compat_tgt_cos_max=cf_compat_tgt_cos_max,
            cf_stage_weight=cf_stage_weight,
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
        self.cf_obj_div_filter = bool(cf_obj_div_filter)
        self.cf_obj_min_stage_id = int(cf_obj_min_stage_id)
        self.cf_obj_u_max = float(cf_obj_u_max)
        self.cf_obj_loc_cos_max = float(cf_obj_loc_cos_max)
        self.cf_obj_stage_cos_max = float(cf_obj_stage_cos_max)
        self.cf_obj_min_ctx_sim = float(cf_obj_min_ctx_sim)
        self.cf_tangent_proj = bool(cf_tangent_proj)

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
        stage_route_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Mod B: Conditionally inject `beta * c_i * u_stage` ONLY for eligible long-horizon episodes."""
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

        has_any_route = True if stage_route_mask is None else bool(stage_route_mask.any().item())
        if (
            self.stage_bilinear_enabled
            and self.bilinear_stage_pred_ema is not None
            and tgt_stage is not None
            and float(stage_u_beta) > 0.0
            and has_any_route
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
            u_blended = u_loc_ema + float(stage_u_beta) * cw * u_st_ema
            if stage_route_mask is not None:
                rm = stage_route_mask.to(device=ctx_local.device, dtype=torch.bool)[:, None]
                # Bit-exact `u_loc_ema` whenever `stage_route_mask` is False (100% of Combination & short eps)
                u_eff_ema = torch.where(rm, u_blended, u_loc_ema)
            else:
                u_eff_ema = u_blended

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

    def compute_process_cf_loss(
        self,
        *,
        z_op_local: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        tgt_stage: Optional[torch.Tensor],
        stage_conf: Optional[torch.Tensor],
        stage_dt: Optional[torch.Tensor] = None,
        stage_id: Optional[torch.Tensor] = None,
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
        """Mod A (`w_cos=0` pure prediction-error ranking) + Mod C (divergence-gated `neg_obj`)."""
        zl = z_op_local.float()
        B = zl.shape[0]
        dev = zl.device
        zero = zl.new_zeros(())
        use_cos = self.cf_cos_weight > 0.0

        # 1. Select positive cross-episode donor `j^+` & build strict false-negative filters (ZERO Task IDs)
        with torch.no_grad():
            p_don = p_teach[:, :B].masked_fill(~valid_cross, -1.0)
            pos_idx = p_don.argmax(dim=-1)  # (B,)
            u_pos = u_ij_ema.gather(1, pos_idx[:, None]).squeeze(-1)  # (B,)
            pos_valid = (u_pos >= self.cf_pos_min_u) & valid_cross.gather(1, pos_idx[:, None]).squeeze(-1)

            tl_n = F.normalize(tgt_local.detach().float().flatten(1), dim=-1, eps=1e-6)
            tgt_loc_cos = tl_n @ tl_n.T  # (B, B)

            if tgt_stage is not None and stage_conf is not None:
                ts_n = F.normalize(tgt_stage.detach().float().flatten(1), dim=-1, eps=1e-6)
                tgt_st_cos = ts_n @ ts_n.T
                both_st_val = (stage_conf[:, None] > 0.0) & (stage_conf[None, :] > 0.0)
                st_compat = both_st_val & (tgt_st_cos > self.cf_compat_tgt_cos_max)
            else:
                tgt_st_cos = torch.zeros((B, B), device=dev, dtype=torch.float32)
                both_st_val = torch.zeros((B, B), device=dev, dtype=torch.bool)
                st_compat = torch.zeros((B, B), device=dev, dtype=torch.bool)

            # Preserved existing D4.2 double false-negative exclusion across batch pairs
            u_loc_chk = u_loc_ema if u_loc_ema is not None else u_ij_ema
            incompat_batch = (
                valid_cross
                & (u_ij_ema <= self.cf_compat_u_max)
                & (u_loc_chk <= self.cf_compat_u_max)
                & (tgt_loc_cos <= self.cf_compat_tgt_cos_max)
                & (~st_compat)
            )
            incompat_batch.scatter_(1, pos_idx[:, None], False)

            # Type 2 (`neg_obj`): Same-object / visual-context counterfactual with Mod C divergence gate
            ctx_n = F.normalize(ctx_local.detach().float().flatten(1), dim=-1, eps=1e-6)
            ctx_sim_raw = ctx_n @ ctx_n.T
            base_obj_has = pos_valid & incompat_batch.any(dim=-1)

            if self.cf_obj_div_filter:
                if stage_id is not None:
                    in_div_stage = (stage_id.to(device=dev)[:, None] >= self.cf_obj_min_stage_id)
                else:
                    in_div_stage = torch.ones((B, 1), device=dev, dtype=torch.bool)
                st_divergent = both_st_val & (tgt_st_cos <= self.cf_obj_stage_cos_max)
                incompat_obj = (
                    incompat_batch
                    & in_div_stage
                    & st_divergent
                    & (u_loc_chk <= self.cf_obj_u_max)
                    & (u_ij_ema <= self.cf_obj_u_max)
                    & (tgt_loc_cos <= self.cf_obj_loc_cos_max)
                    & (ctx_sim_raw >= self.cf_obj_min_ctx_sim)
                )
            else:
                incompat_obj = incompat_batch

            ctx_sim = ctx_sim_raw.masked_fill(~incompat_obj, -1e9)
            neg_obj_idx = ctx_sim.argmax(dim=-1)
            neg_obj_valid = pos_valid & incompat_obj.any(dim=-1)
            obj_filtered_frac = (
                (~neg_obj_valid)[base_obj_has].float().mean() if base_obj_has.any() else zero
            )

            # Type 3 (`neg_exec`): High router/behavior similarity (`s_beh`), harmful execution (`u_ema < 0`)
            incompat_exec = incompat_batch & (u_ij_ema < 0.0) & (u_loc_chk < 0.0)
            s_beh_masked = s_beh.detach().masked_fill(~incompat_exec, -1e9)
            neg_exec_idx = s_beh_masked.argmax(dim=-1)
            neg_exec_valid = pos_valid & incompat_exec.any(dim=-1)

        def _tok_cos_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            an = F.normalize(a, dim=-1, eps=1e-6)
            bn = F.normalize(b, dim=-1, eps=1e-6)
            return 1.0 - (an * bn).sum(dim=-1).mean(dim=-1)

        def _cf_donor_view(z_don: torch.Tensor) -> torch.Tensor:
            if not self.cf_tangent_proj:
                return z_don
            # Value-preserving per-token RMS tangent projection: identical forward input to frozen EMA FiLM,
            # strictly orthogonal gradient (<grad_cf, z> == 0) so -e_neg cannot inflate token norms / compress eRank.
            rms = z_don.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
            return z_don * (rms.detach() / rms)

        # Positive pair error `e(i, j^+)` through FROZEN EMA spatial FiLM predictors
        e_pos = self._eval_ema_pair_error(ctx_local, _cf_donor_view(zl[pos_idx]), tgt_local, tgt_stage, stage_conf, stage_dt)

        # Type 2 (`neg_obj`): pure prediction-error margin ranking (plus optional cos ONLY if w_cos > 0)
        e_neg_obj = self._eval_ema_pair_error(ctx_local, _cf_donor_view(zl[neg_obj_idx]), tgt_local, tgt_stage, stage_conf, stage_dt)
        m_obj_raw = F.relu(self.cf_margin + e_pos - e_neg_obj)
        if use_cos:
            d_pos = _tok_cos_dist(zl, zl[pos_idx])
            d_neg_obj = _tok_cos_dist(zl, zl[neg_obj_idx])
            mc_obj_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_obj)
            l_cf_obj = (
                m_obj_raw[neg_obj_valid].mean() + self.cf_cos_weight * mc_obj_raw[neg_obj_valid].mean()
                if neg_obj_valid.any()
                else zero
            )
        else:
            with torch.no_grad():
                d_pos = _tok_cos_dist(zl.detach(), zl[pos_idx].detach())
                d_neg_obj = _tok_cos_dist(zl.detach(), zl[neg_obj_idx].detach())
                mc_obj_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_obj)
            l_cf_obj = m_obj_raw[neg_obj_valid].mean() if neg_obj_valid.any() else zero

        # Type 3 (`neg_exec`)
        e_neg_exec = self._eval_ema_pair_error(ctx_local, _cf_donor_view(zl[neg_exec_idx]), tgt_local, tgt_stage, stage_conf, stage_dt)
        m_exec_raw = F.relu(self.cf_margin + e_pos - e_neg_exec)
        if use_cos:
            d_neg_exec = _tok_cos_dist(zl, zl[neg_exec_idx])
            mc_exec_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_exec)
            l_cf_exec = (
                m_exec_raw[neg_exec_valid].mean() + self.cf_cos_weight * mc_exec_raw[neg_exec_valid].mean()
                if neg_exec_valid.any()
                else zero
            )
        else:
            with torch.no_grad():
                d_neg_exec = _tok_cos_dist(zl.detach(), zl[neg_exec_idx].detach())
                mc_exec_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_exec)
            l_cf_exec = m_exec_raw[neg_exec_valid].mean() if neg_exec_valid.any() else zero

        # Type 1 (`neg_bg`): Same-BG, Different-Stage (preserved existing double FN filter)
        if clip_bg_neg is not None and bg_neg_valid is not None and bg_neg_valid.any():
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_bg_neg.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                z_op_bg = self.extract_z_op(self.encode_local_behavior(clip_bg_neg)).float()

            with torch.no_grad():
                with amp_ctx:
                    z_op_bg_ema = self.extract_z_op(self.local_encoder_ema(clip_bg_neg)).float()
                pw_bg = self.bilinear_pred_ema.compute_pairwise_matrix(ctx_local, tgt_local, z_op_bg_ema)
                u_bg_ema = pw_bg["u_ij"].diagonal()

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

            e_neg_bg = self._eval_ema_pair_error(ctx_local, _cf_donor_view(z_op_bg), tgt_local, tgt_stage, stage_conf, stage_dt)
            m_bg_raw = F.relu(self.cf_margin + e_pos - e_neg_bg)
            if use_cos:
                d_neg_bg = _tok_cos_dist(zl, z_op_bg)
                mc_bg_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_bg)
                l_cf_bg = (
                    m_bg_raw[neg_bg_valid].mean() + self.cf_cos_weight * mc_bg_raw[neg_bg_valid].mean()
                    if neg_bg_valid.any()
                    else zero
                )
            else:
                with torch.no_grad():
                    d_neg_bg = _tok_cos_dist(zl.detach(), z_op_bg.detach())
                    mc_bg_raw = F.relu(self.cf_cos_margin + d_pos - d_neg_bg)
                l_cf_bg = m_bg_raw[neg_bg_valid].mean() if neg_bg_valid.any() else zero
        else:
            neg_bg_valid = torch.zeros((B,), device=dev, dtype=torch.bool)
            e_neg_bg = e_pos.detach()
            d_neg_bg = d_pos.detach()
            m_bg_raw = zero.expand(B)
            mc_bg_raw = zero.expand(B)
            l_cf_bg = zero
            fn_filtered_bg_frac = zero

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
                "cf_obj_valid_frac": neg_obj_valid.float().mean().detach(),
                "cf_exec_valid_frac": neg_exec_valid.float().mean().detach(),
                "cf_bg_fn_filtered_frac": fn_filtered_bg_frac.detach(),
                "cf_obj_filtered_frac": obj_filtered_frac.detach(),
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
        stage_id: Optional[torch.Tensor] = None,
        stage_u_beta: float = 0.0,
        stage_route_mask: Optional[torch.Tensor] = None,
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
        """Full D4.2.1 forward pass (inherits all locked D4.1/D4.2 components + Mods A, B, C)."""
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

        # 3. Stop-grad EMA phase-aware dynamics utility (Mod B: conditional stage routing!)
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
            stage_route_mask=stage_route_mask,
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

        # 7. Mod A + Mod C: Rank-Preserving Process Counterfactual Ranking Loss
        if need_cf and hyb is not None:
            raw_cf, cf_stats = self.compute_process_cf_loss(
                z_op_local=z_op_local,
                ctx_local=ctx_local,
                tgt_local=tgt_local,
                tgt_stage=tgt_stage,
                stage_conf=stage_conf,
                stage_dt=stage_dt,
                stage_id=stage_id,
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


__all__ = ["D421BehaviorModel", "load_d2_and_d4_warmup_into_d42"]
