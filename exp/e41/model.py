"""E41 Task-Constrained Cross-Demo Reuse Model.

Subclasses `E38BehaviorModel` cleanly WITHOUT modifying `exp/e38/` or `exp/e37/`:
  - Fixes E38-B settings: `dynamic_input=False`, `dynamic_target=True`, `static_alpha=0.5`,
    Metric Loss strictly OFF (`w_metric=0.0`), zero Camera Dropout, zero Multi-Head.
  - Preserves exact 42.55M `LocalBehaviorEncoder`, internal LAM heads, Fixed Anchor `E0`,
    `LatentFutureDeltaPredictor`, Router (`q_proj`, `k_proj`, `log_temp`), and Loss weights.
  - Supports all 5 controlled E41 arms with matched effective donor count `K = top_k_donors` (8):
      * `no_reuse`      : Reuse OFF (continuous Base LAM)
      * `global_router` : valid = (ep_i != ep_j), E38-B Router Top-K
      * `group_random`  : valid = (task_i == task_j) & (ep_i != ep_j), Uniform Random K + Random Top-1
      * `group_router`  : valid = (task_i == task_j) & (ep_i != ep_j), E38-B Router Top-K (Core)
      * `group_cos`     : valid = (task_i == task_j) & (ep_i != ep_j), Cosine Top-K
  - Hard assertion on minimum valid donors per query during training (ZERO silent fallback!).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from e37.model import ddp_all_gather_no_grad, ddp_all_gather_with_grad
from e38.model import E38BehaviorModel

from . import STATIC_ALPHA, TOP_K_DONORS, VARIANT_SPECS


class E41BehaviorModel(E38BehaviorModel):
    """E41 Task-Constrained Cross-Demo Reuse model based strictly on E38-B."""

    def __init__(
        self,
        *,
        reuse_mode: str = "group_router",
        init_seed: int = 42,
        state_dim: int = 256,
        top_k_donors: int = TOP_K_DONORS,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        dropout: float = 0.10,
    ):
        valid_modes = {"none", "global_router", "group_random", "group_router", "group_cos"}
        assert reuse_mode in valid_modes, f"Invalid reuse_mode={reuse_mode!r}; expected one of {valid_modes}"
        # Exact E38-B configuration: dynamic_input=False, dynamic_target=True, static_alpha=0.5
        super().__init__(
            dynamic_input=False,
            dynamic_target=True,
            static_alpha=float(STATIC_ALPHA),
            init_seed=init_seed,
            state_dim=state_dim,
            top_k_donors=int(top_k_donors),
            top1_reuse_weight=float(top1_reuse_weight),
            init_temp=float(init_temp),
            dropout=float(dropout),
        )
        self.reuse_mode = str(reuse_mode)

    @staticmethod
    def build_candidate_mask(
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        task_query: Optional[torch.Tensor],
        task_donor: Optional[torch.Tensor],
        *,
        group_constrained: bool,
    ) -> torch.Tensor:
        """Return `(B_q, N_d)` bool candidate mask D_i.

        - Global: `ep_j != ep_i`
        - Group : `(task_j == task_i) & (ep_j != ep_i)`
        """
        valid = ep_query[:, None] != ep_donor[None, :]
        if group_constrained:
            assert task_query is not None and task_donor is not None, (
                "task_query and task_donor are REQUIRED for task-constrained reuse!"
            )
            valid = valid & (task_query[:, None] == task_donor[None, :])
        return valid

    def compute_e41_relation_weights(
        self,
        z_query: torch.Tensor,
        z_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        task_query: Optional[torch.Tensor] = None,
        task_donor: Optional[torch.Tensor] = None,
        *,
        mode_override: Optional[str] = None,
        top_k_override: Optional[int] = None,
        strict_min_donors: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(W, W_st, valid, l_bal, top1_idx)` strictly respecting D_i and K.

        When `strict_min_donors=True` (ALL training steps!), raises AssertionError if any
        query has fewer than `k_eff` valid donors — NEVER silently falls back!
        """
        mode = str(mode_override if mode_override is not None else self.reuse_mode)
        group_constrained = mode in ("group_router", "group_cos", "group_random")
        rm = self.reuse_module
        zq = z_query.float().reshape(z_query.shape[0], -1)
        zd = z_donor.float().reshape(z_donor.shape[0], -1)
        B_q, N_d = zq.shape[0], zd.shape[0]
        k_req = int(top_k_override if top_k_override is not None else rm.top_k_donors)

        valid = self.build_candidate_mask(
            ep_query, ep_donor, task_query, task_donor, group_constrained=group_constrained
        )
        valid_counts = valid.sum(dim=-1)
        min_valid = int(valid_counts.min().item())

        if strict_min_donors:
            assert min_valid >= k_req, (
                f"[E41:{mode}] Query has only {min_valid} valid donors (< K={k_req}); "
                f"silent fallback is strictly forbidden!"
            )
            k_eff = k_req
        else:
            assert min_valid >= 1, (
                f"[E41:{mode}] Eval query has 0 valid donors; filter valid queries explicitly!"
            )
            k_eff = min(k_req, min_valid)

        if mode in ("global_router", "group_router"):
            qn = F.normalize(rm.q_proj(zq), dim=-1, eps=1e-6)
            kn = F.normalize(rm.k_proj(zd), dim=-1, eps=1e-6)
            temp = rm.log_temp.exp().clamp(0.05, 0.5)
            scores = (qn @ kn.T) / temp
            scores_masked = scores.masked_fill(~valid, -1e9)
            _, topk_idx = torch.topk(scores_masked, k=k_eff, dim=-1)
            topk_mask = torch.zeros_like(valid)
            topk_mask.scatter_(1, topk_idx, True)
            assert int((topk_mask & ~valid).sum().item()) == 0, "Invalid donor entered Top-K!"
            logits_k = scores.masked_fill(~topk_mask, -1e9)
            W = torch.softmax(logits_k, dim=-1)
            # Zero out exact numerical dust outside topk_mask and renormalize
            W = W * topk_mask.to(dtype=W.dtype)
            W = W / W.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            top1_idx = topk_idx[:, 0]
            one_hot = F.one_hot(top1_idx, num_classes=N_d).to(dtype=W.dtype)
            W_st = one_hot + (W - W.detach())

        elif mode == "group_cos":
            zn_q = F.normalize(zq, dim=-1, eps=1e-6)
            zn_d = F.normalize(zd, dim=-1, eps=1e-6)
            temp = rm.log_temp.exp().clamp(0.05, 0.5)
            scores = (zn_q @ zn_d.T) / temp
            scores_masked = scores.masked_fill(~valid, -1e9)
            _, topk_idx = torch.topk(scores_masked, k=k_eff, dim=-1)
            topk_mask = torch.zeros_like(valid)
            topk_mask.scatter_(1, topk_idx, True)
            assert int((topk_mask & ~valid).sum().item()) == 0, "Invalid donor entered Top-K!"
            logits_k = scores.masked_fill(~topk_mask, -1e9)
            W = torch.softmax(logits_k, dim=-1)
            W = W * topk_mask.to(dtype=W.dtype)
            W = W / W.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            top1_idx = topk_idx[:, 0]
            one_hot = F.one_hot(top1_idx, num_classes=N_d).to(dtype=W.dtype)
            W_st = one_hot + (W - W.detach())

        elif mode == "group_random":
            # Uniform random selection of K distinct valid donors (without replacement) + 1 random Top-1
            rand_scores = torch.rand((B_q, N_d), device=zq.device, dtype=torch.float32)
            rand_scores = rand_scores.masked_fill(~valid, -1.0)
            _, topk_idx = torch.topk(rand_scores, k=k_eff, dim=-1)
            topk_mask = torch.zeros_like(valid)
            topk_mask.scatter_(1, topk_idx, True)
            assert int((topk_mask & ~valid).sum().item()) == 0, "Invalid donor entered Random Top-K!"
            W = torch.zeros((B_q, N_d), device=zq.device, dtype=torch.float32)
            W.scatter_(1, topk_idx, 1.0 / float(k_eff))
            top1_idx = topk_idx[:, 0]
            W_st = F.one_hot(top1_idx, num_classes=N_d).to(dtype=W.dtype)

        else:
            raise ValueError(f"Unsupported reuse_mode for relation weights: {mode!r}")

        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(N_d))).sum()
        return W, W_st, valid, l_bal, top1_idx

    def forward_e41_reuse_loss(
        self,
        z_local: torch.Tensor,
        z_global: torch.Tensor,
        ep_local: torch.Tensor,
        ep_global: torch.Tensor,
        task_local: torch.Tensor,
        task_global: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        *,
        self_weight: float = 0.0,
        null_weight: float = 0.25,
        bal_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact E38-B Reuse Loss with E41 candidate pool D_i and matched effective donor count K."""
        rm = self.reuse_module
        B_loc = z_local.shape[0]
        zl = z_local.float().reshape(B_loc, -1)
        zg = z_global.float().reshape(z_global.shape[0], -1)
        cl = ctx_local.float().reshape(B_loc, -1)
        tgt = tgt_local.float().reshape(B_loc, -1)

        W, W_st, valid, l_bal, top1_idx = self.compute_e41_relation_weights(
            zl, zg, ep_local, ep_global, task_local, task_global, strict_min_donors=True
        )
        z_tilde_soft = W @ zg

        # 1. Soft Top-K cross-demo reuse loss
        pred_soft = rm.forward_pred(cl, z_tilde_soft)
        l_soft = rm.per_sample_pred_loss(pred_soft, tgt).mean()

        # 2. Hard Top-1 straight-through single-donor reuse loss
        l_top1 = zl.new_zeros(())
        if rm.top1_reuse_weight > 0.0:
            z_tilde_t1 = W_st @ zg
            pred_t1 = rm.forward_pred(cl, z_tilde_t1)
            l_top1 = rm.per_sample_pred_loss(pred_t1, tgt).mean()

        # 3. Calibrated Null-Donor prior L(i | ∅) — updates ONLY forward_pred
        pred_null = rm.forward_pred(cl.detach(), torch.zeros_like(zl))
        l_null = rm.per_sample_pred_loss(pred_null, tgt).mean()

        # 4. Stage-2 self-transition warmup (strictly 0.0 in Stage 3!)
        if self_weight > 0.0:
            pred_self = rm.forward_pred(cl, zl)
            l_self = rm.per_sample_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                pred_self = rm.forward_pred(cl, zl.detach())
                l_self_diag = rm.per_sample_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + rm.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        term_null = null_weight * l_null
        term_bal = bal_weight * l_bal
        total = term_pred + term_self + term_null + term_bal

        with torch.no_grad():
            same_task_mat = (task_local[:, None] == task_global[None, :]).float()
            same_task_w_frac = (W * same_task_mat).sum(dim=-1).mean()
            same_task_top1_frac = (task_local == task_global[top1_idx]).float().mean()
            eff_donors = (W > 1e-6).float().sum(dim=-1).mean()
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = W.max(dim=-1).values.mean()
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_r2 = 1.0 - (pred_soft - tgt).square().mean() / tgt_var
            null_r2 = 1.0 - (pred_null - tgt).square().mean() / tgt_var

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
            "same_task_w_frac": same_task_w_frac.detach(),
            "same_task_top1_frac": same_task_top1_frac.detach(),
            "eff_donors_k": eff_donors.detach(),
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "temp": rm.log_temp.exp().detach(),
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
        task_local: torch.Tensor,
        ds_local: torch.Tensor,
        w_lam: float,
        w_reuse: float,
        reuse_active: bool,
        reuse_self_weight: float,
        w_anchor: float,
        w_reg: float,
        w_metric: float = 0.0,
        metric_active: bool = False,
        use_fixed_anchor: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Forward pass for E41 (Stage-1 LAM and all 5 Stage-2/3 arms)."""
        assert (not metric_active) and float(w_metric) == 0.0, (
            "E41 strictly disables Metric Loss (w_metric must be 0.0)!"
        )
        assert use_fixed_anchor, "E41 requires permanently frozen Fixed Anchor E0!"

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

        # 1. Exact Base LAM Loss (unmodified from E37/E38-B)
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

        reu_stats = {
            "reuse_soft": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "reuse_soft_r2": zero,
            "same_task_w_frac": zero,
            "same_task_top1_frac": zero,
            "eff_donors_k": zero,
        }
        met_stats = {
            "metric_rank_acc": zero,
            "metric_pos_frac": zero,
            "metric_neg_frac": zero,
            "metric_asym_masked_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            anc = self.encode_e38_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0 and self.reuse_mode != "none":
                z_global = ddp_all_gather_with_grad(z_op_local)
                ep_global = ddp_all_gather_no_grad(ep_local)
                task_global = ddp_all_gather_no_grad(task_local)
                raw_reu, reu_stats = self.forward_e41_reuse_loss(
                    z_op_local,
                    z_global,
                    ep_local,
                    ep_global,
                    task_local,
                    task_global,
                    ctx_local,
                    tgt_local,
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
            "raw_met": zero,
            "weighted_met": zero,
            "lam_stats": lam_stats,
            "reu_stats": reu_stats,
            "met_stats": met_stats,
        }
