"""D6 Model: Selective Behavior Reuse via Per-Cell Donor-Payload Gradient Projection.

Strictly locked on `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`):
  - Identical `D2SpatialBehaviorEncoder` (42,573,312 params), LAM heads, Fixed Anchor E0,
    Global Cell Router (`K=16`), Per-Cell FiLM Future Predictor, and export interface (`32x768`).
  - Zero forward-pass changes; zero auxiliary parameters; zero second-order gradients.
  - Pure video self-supervised pretraining (zero actions, task labels, or Oracle).

Two minimal ablations branching from the shared D2 Stage-1 4K Bootstrap (`stage1_4000.pt`):
  - `conflict_project` (`d6_proj`):
      Projects ONLY the donor-payload Reuse gradient `g_reuse` per active cell against the
      donor cell's own same-predictor self-prediction reference gradient `g_self_pred`:
          g_reuse' = g_reuse - min(0, dot(g_reuse, g_self_pred)) / (||g_self_pred||^2 + eps) * g_self_pred
  - `norm_matched` (`d6_norm`):
      Scales `g_reuse` per active cell to match `||g_reuse'||` while keeping the original
      direction of `g_reuse`, isolating directional conflict removal from pure strength attenuation.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from exp_d.d2 import (
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d3 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    TOP_K_ACTIVE_CELLS,
)
from exp_d.d3.model import (
    D3BehaviorModel,
    D3CellReuseModule,
    compute_self_supervised_saliency,
)

GRAD_MODE_CODES: Dict[str, int] = {
    "passthrough": 0,
    "conflict_project": 1,
    "norm_matched": 2,
}


class _DonorPayloadGradMod(torch.autograd.Function):
    """Identity forward; modifies ONLY the donor-payload backward gradient per active cell."""

    @staticmethod
    def forward(
        ctx: Any,
        z_cells: torch.Tensor,
        g_ref: torch.Tensor,
        mode_code: int,
        eps: float,
        stats_box: Optional[Dict[str, float]],
    ) -> torch.Tensor:
        ctx.save_for_backward(g_ref.detach())
        ctx.mode_code = int(mode_code)
        ctx.eps = float(eps)
        ctx.stats_box = stats_box
        return z_cells

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None, None, None, None]:
        (g_ref,) = ctx.saved_tensors
        g = grad_out.float()
        r = g_ref.float()
        eps = ctx.eps

        dot = (g * r).sum(dim=-1, keepdim=True)
        r_sq = r.square().sum(dim=-1, keepdim=True)
        neg_dot = torch.clamp(dot, max=0.0)
        g_proj = g - (neg_dot / (r_sq + eps)) * r

        if ctx.mode_code == 1:
            g_mod = g_proj
        elif ctx.mode_code == 2:
            n_orig = g.norm(dim=-1, keepdim=True)
            n_proj = g_proj.norm(dim=-1, keepdim=True)
            scale = torch.where(n_orig > 1e-12, n_proj / (n_orig + eps), torch.ones_like(n_orig))
            g_mod = g * scale
        else:
            g_mod = g

        if ctx.stats_box is not None:
            with torch.no_grad():
                n_g = g.norm(dim=-1)
                n_r = r.norm(dim=-1)
                valid = (n_g > 1e-10) & (n_r > 1e-10)
                if valid.any():
                    cos = dot.squeeze(-1)[valid] / (n_g[valid] * n_r[valid]).clamp_min(eps)
                    conf = cos < 0.0
                    n_proj_v = g_proj.norm(dim=-1)[valid]
                    n_mod_v = g_mod.norm(dim=-1)[valid]
                    ret = n_proj_v / n_g[valid].clamp_min(eps)
                    ctx.stats_box["grad_cos_mean"] = float(cos.mean().item())
                    ctx.stats_box["grad_conflict_frac"] = float(conf.float().mean().item())
                    ctx.stats_box["grad_neg_cos_mean"] = float(cos[conf].mean().item()) if conf.any() else 0.0
                    ctx.stats_box["grad_proj_retain"] = float(ret.mean().item())
                    ctx.stats_box["grad_proj_retain_conf"] = float(ret[conf].mean().item()) if conf.any() else 1.0
                    ctx.stats_box["grad_mod_norm_ratio"] = float((n_mod_v / n_g[valid].clamp_min(eps)).mean().item())
                    ctx.stats_box["grad_payload_norm_mean"] = float(n_g[valid].mean().item())
                    ctx.stats_box["grad_ref_norm_mean"] = float(n_r[valid].mean().item())

        return g_mod.to(dtype=grad_out.dtype), None, None, None, None


class D6CellReuseModule(D3CellReuseModule):
    """Exact `D3CellReuseModule` with optional per-cell donor-payload gradient modulation."""

    def __init__(
        self,
        *,
        grad_mode: str = "conflict_project",
        grad_eps: float = 1e-12,
        router_dim: int = OP_DIM,
        geom_dim: int = 0,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = CELL_TOP_K_DONORS,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        assert grad_mode in GRAD_MODE_CODES, f"Unsupported grad_mode={grad_mode!r}"
        super().__init__(
            router_dim=router_dim,
            geom_dim=geom_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            top_k_donors=top_k_donors,
            init_temp=init_temp,
            top1_reuse_weight=top1_reuse_weight,
            dropout=dropout,
        )
        self.grad_mode = str(grad_mode)
        self.grad_mode_code = int(GRAD_MODE_CODES[self.grad_mode])
        self.grad_eps = float(grad_eps)
        self.last_grad_stats: Dict[str, float] = {}

    def _compute_detached_self_pred_ref_grad(
        self,
        z_cells: torch.Tensor,
        ctx_cells: torch.Tensor,
        tgt_cells: torch.Tensor,
        cell_local: torch.Tensor,
    ) -> torch.Tensor:
        """Compute detached per-cell self-prediction gradient `g_self_pred = ∂l_self(j)/∂z_j`.

        Properties:
          - Evaluates `self.forward_pred` in deterministic `eval()` mode (zero dropout noise).
          - Uses `torch.autograd.grad(..., inputs=(z_in,), create_graph=False)` so NO `.grad`
            is written to any parameter of `forward_pred` and NO second-order graph is created.
          - Returned tensor is strictly detached (`requires_grad == False`).
        """
        was_training = self.forward_pred.training
        self.forward_pred.eval()
        try:
            with torch.enable_grad():
                z_in = z_cells.detach().float().requires_grad_(True)
                pred_ref = self.forward_pred(ctx_cells.detach().float(), z_in, cell_local, None)
                # Sum across independent cells so ∂/∂z_in[i] is independent of batch size N
                l_ref = self.per_cell_pred_loss(pred_ref, tgt_cells.detach().float()).sum()
                g_ref = torch.autograd.grad(
                    l_ref,
                    (z_in,),
                    create_graph=False,
                    retain_graph=False,
                    only_inputs=True,
                )[0].detach()
        finally:
            if was_training:
                self.forward_pred.train()
        return g_ref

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

        # 1. Original Router weights (Router params & encoder Router paths strictly untouched!)
        W, W_st, _, l_bal, top1_idx = self.compute_relation_weights(
            zl, zg, cell_local, cell_global, ep_local, ep_global
        )

        # 2. Optional per-cell donor-payload gradient modulation (identity in forward!)
        self.last_grad_stats = {}
        if self.grad_mode_code != 0 and zg.requires_grad:
            g_ref = self._compute_detached_self_pred_ref_grad(zg, cl, tgt, cell_global)
            z_payload = _DonorPayloadGradMod.apply(
                zg, g_ref, self.grad_mode_code, self.grad_eps, self.last_grad_stats
            )
        else:
            z_payload = zg

        # 3. Original Soft Top-K and Hard Top-1 ST reuse prediction losses
        z_tilde_soft = W @ z_payload
        pred_soft = self.forward_pred(cl, z_tilde_soft, cell_local, gl)
        l_soft = self.per_cell_pred_loss(pred_soft, tgt).mean()

        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = W_st @ z_payload
            pred_t1 = self.forward_pred(cl, z_tilde_t1, cell_local, gl)
            l_top1 = self.per_cell_pred_loss(pred_t1, tgt).mean()

        # 4. Null-Donor prior (updates ONLY forward_pred)
        gl_det = gl.detach() if gl is not None else None
        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl), cell_local, gl_det)
        l_null = self.per_cell_pred_loss(pred_null, tgt).mean()

        # 5. Stage-2 self-transition warmup (uses unmodulated `zl`, strictly 0.0 in Stage 3)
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

            sp_q = cell_local % 16
            sp_d = cell_global % 16
            cam_q = cell_local // 16
            cam_d = cell_global // 16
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


class D6BehaviorModel(D3BehaviorModel):
    """Exact `D3BehaviorModel(active_cell_reuse=True, struct_code=False)` with `D6CellReuseModule`."""

    def __init__(
        self,
        *,
        grad_mode: str = "conflict_project",
        grad_eps: float = 1e-12,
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
        self.grad_mode = str(grad_mode)
        self.grad_eps = float(grad_eps)
        # Replace reuse_module with D6CellReuseModule (identical architecture & parameter names!)
        old_sd = self.reuse_module.state_dict()
        self.reuse_module = D6CellReuseModule(
            grad_mode=self.grad_mode,
            grad_eps=self.grad_eps,
            router_dim=OP_DIM,
            geom_dim=0,
            proj_dim=256,
            hidden_dim=512,
            top_k_donors=int(top_k_donors),
            init_temp=float(init_temp),
            top1_reuse_weight=float(top1_reuse_weight),
            dropout=float(dropout),
        )
        self.reuse_module.load_state_dict(old_sd, strict=True)
