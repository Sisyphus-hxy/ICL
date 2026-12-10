"""E38 Context-Conditioned Dynamic Reuse Model.

Subclasses E37BehaviorMetricModel cleanly WITHOUT modifying exp/e37:
  - Preserves exact 42.55M LocalBehaviorEncoder (1536D z_op) and 100% state_dict / optimizer
    compatibility with E37's Stage-1 4K checkpoint (stage1_4000.pt, Anchor E0 sha=e0f56fbaf623d537).
  - Adds Static-Twin Dynamic Representation:
      c_t = sg(E_0(S(V_t)))
      d_t = E_theta(V_t) - alpha * c_t   (alpha = 0.5)
  - Adds Future Dynamic Target:
      y_t = sg[E_0(V_{t+16}) - alpha * E_0(S(V_{t+16}))] / target_y_rms
  - Supports exact 2x2 factorial ablation:
      * e37_0x : dynamic_input=False, dynamic_target=False
      * e38_a  : dynamic_input=True,  dynamic_target=False
      * e38_b  : dynamic_input=False, dynamic_target=True
      * e38_c  : dynamic_input=True,  dynamic_target=True
  - Stage 1/2/3 Metric Loss strictly OFF (w_metric=0.0, metric_active=False), zero Camera Dropout,
    zero Multi-Head, zero external teachers, zero action/state/task labels.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from e37.model import (
    E37BehaviorMetricModel,
    ddp_all_gather_no_grad,
    ddp_all_gather_with_grad,
)

from . import STATIC_ALPHA


def make_static_twin(
    clip: torch.Tensor, pad: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Construct Static-Twin S(V_t) by repeating initial frame v_0 across all L timesteps,
    strictly preserving exact valid padding mask (padded frames stay zero)."""
    static = clip[:, :1, :, :].expand_as(clip).clone()
    if pad is not None and pad.any():
        static = static.masked_fill(pad[:, :, None, None], 0.0)
    return static


class E38BehaviorModel(E37BehaviorMetricModel):
    """E38 2x2 Context-Conditioned Dynamic Reuse model with exact E37 Stage-1 compatibility."""

    def __init__(
        self,
        *,
        dynamic_input: bool = True,
        dynamic_target: bool = True,
        static_alpha: float = STATIC_ALPHA,
        init_seed: int = 42,
        state_dim: int = 256,
        top_k_donors: int = 16,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        dropout: float = 0.10,
    ):
        super().__init__(
            init_seed=init_seed,
            state_dim=state_dim,
            top_k_donors=top_k_donors,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            dropout=dropout,
        )
        self.dynamic_input = bool(dynamic_input)
        self.dynamic_target = bool(dynamic_target)
        self.static_alpha = float(static_alpha)
        # Fixed RMS scale buffer for Future Dynamic Target y_t (calibrated once on frozen E0!)
        self.register_buffer("target_y_rms", torch.ones(1, dtype=torch.float32))

    def load_e37_stage1_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Strictly load E37 stage1_4000.pt model state_dict (allowing only our extra buffer `target_y_rms`)."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        allowed_missing = {"target_y_rms"}
        bad_missing = [k for k in missing if k not in allowed_missing]
        assert not bad_missing, f"Unexpected missing keys loading E37 Stage-1: {bad_missing}"
        assert not unexpected, f"Unexpected extra keys loading E37 Stage-1: {unexpected}"
        for p in self.anchor_encoder.parameters():
            p.requires_grad_(False)
        self.anchor_encoder.eval()

    @torch.no_grad()
    def encode_e38_anchor_signals(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute all strictly stop-gradient frozen E0 signals:
          - `z0_curr`:  E_0(V_t)                                      (for Anchor Loss & E37 target)
          - `c0_curr`:  E_0(S(V_t))                                   (Static-Twin Context c_t)
          - `ctx_reuse`: c0_curr if dynamic_input else E_0(V_{t:t+2}) (Query Context for Predictor & Null)
          - `tgt_reuse`: normalized y_t if dynamic_target else normalized Δz_t^0
        """
        enc = self.anchor_encoder
        enc.eval()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            z0_curr = self.extract_z_op(enc(clip_curr, clip_pad_mask=pad_curr)).float()
            z0_fut = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()

            if self.dynamic_input:
                st_curr = make_static_twin(clip_curr, pad_curr)
                c0_curr = self.extract_z_op(enc(st_curr, clip_pad_mask=pad_curr)).float()
                ctx_reuse = c0_curr
            else:
                c0_curr = None
                pad_c2 = pad_curr[:, :2] if pad_curr is not None else None
                ctx_reuse = self.extract_z_op(enc(clip_curr[:, :2], clip_pad_mask=pad_c2)).float()

            if self.dynamic_target:
                st_fut = make_static_twin(clip_fut, pad_fut)
                c0_fut = self.extract_z_op(enc(st_fut, clip_pad_mask=pad_fut)).float()
                y_raw = z0_fut - self.static_alpha * c0_fut
                tgt_reuse = y_raw / self.target_y_rms.clamp_min(1e-3)
            else:
                dz0 = z0_fut - z0_curr
                tgt_reuse = dz0 / self.delta_z0_rms.clamp_min(1e-3)

        out: Dict[str, torch.Tensor] = {
            "z0_curr": z0_curr.detach(),
            "ctx_reuse": ctx_reuse.detach(),
            "tgt_reuse": tgt_reuse.detach(),
        }
        if c0_curr is not None:
            out["c0_curr"] = c0_curr.detach()
        return out

    def compute_dynamic_input(
        self, z_op: torch.Tensor, c0_curr: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Return d_t = E_theta(V_t) - 0.5 * sg(c_t) when dynamic_input=True, else E_theta(V_t)."""
        if self.dynamic_input:
            assert c0_curr is not None, "c0_curr required when dynamic_input=True"
            return z_op.float() - self.static_alpha * c0_curr.detach().float()
        return z_op.float()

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
        """Forward pass for E38 (Metric Loss strictly OFF in Phase 1)."""
        assert (not metric_active) and float(w_metric) == 0.0, (
            "E38 Phase 1 strictly disables Metric Loss (w_metric must be 0.0)!"
        )
        assert use_fixed_anchor, "E38 requires permanently frozen Fixed Anchor E0!"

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

        # 1. Self-Generated Latent Dynamics LAM Loss (exact E37)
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
            dyn_local = self.compute_dynamic_input(z_op_local, anc.get("c0_curr"))

            if reuse_active and w_reuse > 0.0:
                dyn_global = ddp_all_gather_with_grad(dyn_local)
                ep_global = ddp_all_gather_no_grad(ep_local)
                raw_reu, reu_stats, _ = self.reuse_module.forward_loss(
                    dyn_local,
                    dyn_global,
                    ep_local,
                    ep_global,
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
