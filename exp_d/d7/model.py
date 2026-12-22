"""D7 Model: Interaction-Aware Cross-Demonstration Reuse (`exp_d/d7/model.py`).

Strictly locked on `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`):
  - Identical `D2SpatialBehaviorEncoder` (42,573,312 params), LAM heads, Fixed Anchor `E0`,
    Global Active-Cell Router (`K=16`, `K_act=8`, `bg_floor=0.05`), Per-Cell FiLM `forward_pred`,
    and `32x768` (`[z_ctx, z_op]`) downstream export interface.
  - Adds ONLY a lightweight pretraining-only `D7CellInteractionPredictor` (~0.66M params, discarded
    on export) predicting the stop-gradient normalized local spatio-temporal self-similarity matrix
    difference `rel3x3_ssm_ref` (`56D` per active cell: `dA_ref(t0 -> f0..f3) + dA_step(f0..f3)`
    over the 8 immediate 3x3 spatial neighbors within the same camera).
  - Strictly pure video self-supervision: predictor receives ONLY Query static frame-0 context
    `ctx_0` (`ctx_cell` + same-camera static mean `ctx_cam` + `cell_id`) and Donor `z_op`.
    Never receives Query current full motion (`clip_curr[:, 1:]`) or future features (`clip_fut`).

Two controlled arms with identical architecture, parameter count, target, and loss scale:
  - Arm A (`int_mode="self"`):
      Self-interaction prediction `f_int(ctx_0_q, z_op_q, cell_q) -> y_int_q` (+ Null prior on
      predictor only). Zero gradient from `L_interaction` to Router or cross-episode donors.
  - Arm B (`int_mode="cross"`):
      Cross-demonstration interaction reuse — independently evaluates `f_int(ctx_0_q, z_op_d, cell_q)`
      for EACH of the `K=16` routed cross-episode candidate donors (no mixing-average shortcut),
      computes robust per-donor error, and weights by differentiable Router probabilities `W_topk`:
          `L_int_cross = mean_q sum_{k=1}^K W_{q,k} * L_robust(f_int(ctx_0_q, z_{d_{q,k}}), sg(y_int_q))`
      Directly updates BOTH the original Global Router and the Donor Encoder `z_op`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_d.d2 import (
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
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
    detrend_2d_spatial_position,
)

from .interaction_signals import extract_per_cell_interaction_targets

INT_TARGET_MODE = "rel3x3_ssm_ref"
INT_TARGET_DIM = 56  # 7 temporal steps (4 ref t0->fk + 3 step fk->fk+1) x 8 immediate 3x3 neighbors
INT_LOCAL_SIGMA = 1.5
INT_MODES = ("self", "cross")


class D7CellInteractionPredictor(nn.Module):
    """Lightweight pretraining-only per-active-cell FiLM predictor for local interaction changes.

    Takes ONLY Query's frame-0 static context (`ctx_cell`, same-camera static mean `ctx_cam`,
    and `cell_id`) + Donor's active-cell `z_op`, predicting the `56D` local 3x3 SSM change target.
    """

    def __init__(
        self,
        ctx_dim: int = OP_DIM,
        donor_dim: int = OP_DIM,
        out_dim: int = INT_TARGET_DIM,
        hidden_dim: int = 256,
        num_cells: int = NUM_SPATIAL_TOKENS,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.donor_dim = int(donor_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)

        self.q_proj = nn.Sequential(
            nn.LayerNorm(2 * self.ctx_dim),
            nn.Linear(2 * self.ctx_dim, self.hidden_dim),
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

    def encode_query(
        self,
        ctx_cell: torch.Tensor,
        ctx_cam: torch.Tensor,
        cell_id: torch.Tensor,
    ) -> torch.Tensor:
        q_in = torch.cat([ctx_cell.float(), ctx_cam.float()], dim=-1)
        return self.q_proj(q_in) + self.pos_emb(cell_id)

    def encode_donor(self, donor_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hd = self.d_proj(donor_z.float())
        gamma, beta = self.film(hd).chunk(2, dim=-1)
        return hd, gamma, beta

    def combine_and_predict(
        self,
        hc: torch.Tensor,
        hd: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        h = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd
        return self.head(h)

    def forward(
        self,
        ctx_cell: torch.Tensor,
        ctx_cam: torch.Tensor,
        donor_z: torch.Tensor,
        cell_id: torch.Tensor,
    ) -> torch.Tensor:
        hc = self.encode_query(ctx_cell, ctx_cam, cell_id)
        hd, gamma, beta = self.encode_donor(donor_z)
        return self.combine_and_predict(hc, hd, gamma, beta)

    def forward_per_donor_candidates(
        self,
        ctx_cell: torch.Tensor,
        ctx_cam: torch.Tensor,
        z_donor_pool: torch.Tensor,
        topk_idx: torch.Tensor,
        cell_id: torch.Tensor,
    ) -> torch.Tensor:
        """Independently predict for EACH of the `K` candidate donors `(N, K)` — zero mixing shortcut!

        Mathematically identical to calling `forward(ctx_cell[q], ctx_cam[q], z_donor_pool[topk_idx[q, k]], cell_id[q])`
        for every `(q, k)`, while sharing query and donor projections cleanly.
        """
        hc = self.encode_query(ctx_cell, ctx_cam, cell_id)       # (N, H)
        hd_all, g_all, b_all = self.encode_donor(z_donor_pool)   # (N_pool, H)
        hd_k = hd_all[topk_idx]                                  # (N, K, H)
        g_k = g_all[topk_idx]                                    # (N, K, H)
        b_k = b_all[topk_idx]                                    # (N, K, H)
        return self.combine_and_predict(hc.unsqueeze(1), hd_k, g_k, b_k)  # (N, K, out_dim)


class D7CellReuseModule(D3CellReuseModule):
    """Exact `D3CellReuseModule` augmented with lightweight pretraining-only `D7CellInteractionPredictor`."""

    def __init__(
        self,
        *,
        int_mode: str = "cross",
        int_out_dim: int = INT_TARGET_DIM,
        int_hidden_dim: int = 256,
        router_dim: int = OP_DIM,
        geom_dim: int = 0,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = CELL_TOP_K_DONORS,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        assert int_mode in INT_MODES, f"Unsupported int_mode={int_mode!r}"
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
        self.int_mode = str(int_mode)
        self.register_buffer("target_int_rms", torch.tensor([0.19], dtype=torch.float32))
        self.interaction_pred = D7CellInteractionPredictor(
            ctx_dim=OP_DIM,
            donor_dim=self.router_dim,
            out_dim=int(int_out_dim),
            hidden_dim=int(int_hidden_dim),
            num_cells=NUM_SPATIAL_TOKENS,
            dropout=float(dropout),
        )

    @staticmethod
    def per_cell_int_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Robust Huber (SmoothL1 β=1.0) + 0.25 * cosine distance on RMS-normalized interaction targets."""
        p = pred.float()
        t = target.float()
        huber = F.smooth_l1_loss(p, t, beta=1.0, reduction="none").mean(dim=-1)
        cos = F.cosine_similarity(p, t, dim=-1, eps=1e-6)
        return huber + 0.25 * (1.0 - cos)

    def compute_relation_weights_with_topk(
        self,
        z_query: torch.Tensor,
        z_donor: torch.Tensor,
        cell_query: torch.Tensor,
        cell_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        *,
        top_k_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `D3CellReuseModule.compute_relation_weights` also returning `(topk_idx, W_topk)`."""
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

        topk_scores, topk_idx = torch.topk(scores_masked, k=k_eff, dim=-1)
        W_topk = torch.softmax(topk_scores, dim=-1)  # (N, k_eff), exact differentiable Top-K router probs!

        # Construct full dense W bit-consistent with D3CellReuseModule
        W = torch.zeros_like(scores, dtype=W_topk.dtype)
        W.scatter_(1, topk_idx, W_topk)

        top1_idx = topk_idx[:, 0]
        one_hot = F.one_hot(top1_idx, num_classes=z_donor.shape[0]).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())

        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(z_donor.shape[0]))).sum()
        return W, W_st, valid, l_bal, top1_idx, topk_idx, W_topk

    def forward_loss_with_interaction(
        self,
        z_local: torch.Tensor,
        z_global: torch.Tensor,
        cell_local: torch.Tensor,
        cell_global: torch.Tensor,
        ep_local: torch.Tensor,
        ep_global: torch.Tensor,
        ctx_local: torch.Tensor,
        ctx_cam_local: torch.Tensor,
        tgt_local: torch.Tensor,
        y_int_local: Optional[torch.Tensor],
        *,
        task_local_diag: Optional[torch.Tensor] = None,
        task_global_diag: Optional[torch.Tensor] = None,
        self_weight: float = 0.0,
        null_weight: float = 0.25,
        bal_weight: float = 0.05,
        compute_int: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute `(raw_reu, raw_int, stats)` cleanly separating original D3 Reuse and D7 Interaction."""
        zl = z_local.float()
        zg = z_global.float()
        cl = ctx_local.float()
        ccam = ctx_cam_local.float()
        tgt = tgt_local.float()

        # ---- 1. Exact Original D3 Active-Cell Reuse ----
        W, W_st, _, l_bal, top1_idx, topk_idx, W_topk = self.compute_relation_weights_with_topk(
            zl, zg, cell_local, cell_global, ep_local, ep_global
        )
        z_tilde_soft = W @ zg
        pred_soft = self.forward_pred(cl, z_tilde_soft, cell_local, None)
        l_soft = self.per_cell_pred_loss(pred_soft, tgt).mean()

        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            z_tilde_t1 = W_st @ zg
            pred_t1 = self.forward_pred(cl, z_tilde_t1, cell_local, None)
            l_top1 = self.per_cell_pred_loss(pred_t1, tgt).mean()

        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl), cell_local, None)
        l_null = self.per_cell_pred_loss(pred_null, tgt).mean()

        if self_weight > 0.0:
            pred_self = self.forward_pred(cl, zl, cell_local, None)
            l_self = self.per_cell_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                pred_self = self.forward_pred(cl, zl.detach(), cell_local, None)
                l_self_diag = self.per_cell_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + self.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        raw_reu = term_pred + term_self + null_weight * l_null + bal_weight * l_bal

        # ---- 2. D7 Local Interaction Prediction (Arm A Self vs Arm B Cross-Demo Per-Donor Weighted) ----
        zero = zl.new_zeros(())
        raw_int = zero
        int_stats: Dict[str, torch.Tensor] = {
            "int_total": zero,
            "int_main": zero,
            "int_null": zero,
            "int_self": zero,
            "int_cross": zero,
            "int_gain_over_null": zero,
            "int_main_r2": zero,
            "int_null_r2": zero,
        }

        if compute_int and y_int_local is not None:
            y_int = y_int_local.detach().float()  # Strictly stop-gradient!

            # Calibrated Null-Donor prior on interaction_pred ONLY (zero grad to Encoder or Router)
            pred_int_null = self.interaction_pred(cl.detach(), ccam.detach(), torch.zeros_like(zl), cell_local)
            l_int_null = self.per_cell_int_loss(pred_int_null, y_int).mean()

            if self.int_mode == "self":
                # Arm A: Self Interaction Prediction ONLY (zero Router or cross-donor gradient!)
                pred_int_self = self.interaction_pred(cl, ccam, zl, cell_local)
                l_int_main = self.per_cell_int_loss(pred_int_self, y_int).mean()
                l_int_self_log = l_int_main.detach()
                with torch.no_grad():
                    p_k_d = self.interaction_pred.forward_per_donor_candidates(
                        cl.detach(), ccam.detach(), zg.detach(), topk_idx, cell_local
                    )
                    e_k_d = self.per_cell_int_loss(p_k_d, y_int.unsqueeze(1).expand_as(p_k_d))
                    l_int_cross_log = (W_topk.detach() * e_k_d).sum(dim=-1).mean()
                    var_y = (y_int - y_int.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    int_main_r2 = 1.0 - (pred_int_self - y_int).square().mean() / var_y
                    int_null_r2 = 1.0 - (pred_int_null - y_int).square().mean() / var_y
            else:
                # Arm B: Cross-Demo Interaction Reuse — per-donor independent error weighted by Router W_topk!
                pred_int_k = self.interaction_pred.forward_per_donor_candidates(
                    cl, ccam, zg, topk_idx, cell_local
                )  # (N, K, 56)
                err_int_k = self.per_cell_int_loss(pred_int_k, y_int.unsqueeze(1).expand_as(pred_int_k))  # (N, K)
                l_int_main = (W_topk * err_int_k).sum(dim=-1).mean()
                l_int_cross_log = l_int_main.detach()
                with torch.no_grad():
                    p_s_d = self.interaction_pred(cl.detach(), ccam.detach(), zl.detach(), cell_local)
                    l_int_self_log = self.per_cell_int_loss(p_s_d, y_int).mean()
                    var_y = (y_int - y_int.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    # Expected per-donor MSE weighted by W_topk (not mixture MSE!)
                    mse_k = (pred_int_k - y_int.unsqueeze(1)).square().mean(dim=-1)
                    int_main_r2 = 1.0 - (W_topk * mse_k).sum(dim=-1).mean() / var_y
                    int_null_r2 = 1.0 - (pred_int_null - y_int).square().mean() / var_y

            raw_int = l_int_main + null_weight * l_int_null
            int_stats = {
                "int_total": raw_int.detach(),
                "int_main": l_int_main.detach(),
                "int_null": l_int_null.detach(),
                "int_self": l_int_self_log,
                "int_cross": l_int_cross_log,
                "int_gain_over_null": (l_int_null - l_int_main).detach(),
                "int_main_r2": int_main_r2.detach(),
                "int_null_r2": int_null_r2.detach(),
            }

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
            "reuse_total": raw_reu.detach(),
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
            **int_stats,
        }
        return raw_reu, raw_int, stats


class D7BehaviorModel(D3BehaviorModel):
    """Exact `D3BehaviorModel(active_cell_reuse=True, struct_code=False)` with `D7CellReuseModule`."""

    def __init__(
        self,
        *,
        int_mode: str = "cross",
        int_target_mode: str = INT_TARGET_MODE,
        int_out_dim: int = INT_TARGET_DIM,
        int_hidden_dim: int = 256,
        int_local_sigma: float = INT_LOCAL_SIGMA,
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
        self.int_mode = str(int_mode)
        self.int_target_mode = str(int_target_mode)
        self.int_out_dim = int(int_out_dim)
        self.int_hidden_dim = int(int_hidden_dim)
        self.int_local_sigma = float(int_local_sigma)

        # Replace reuse_module with D7CellReuseModule preserving exact D3 init for shared params
        old_sd = self.reuse_module.state_dict()
        torch.manual_seed(int(init_seed) + 700)
        self.reuse_module = D7CellReuseModule(
            int_mode=self.int_mode,
            int_out_dim=self.int_out_dim,
            int_hidden_dim=self.int_hidden_dim,
            router_dim=OP_DIM,
            geom_dim=0,
            proj_dim=256,
            hidden_dim=512,
            top_k_donors=int(top_k_donors),
            init_temp=float(init_temp),
            top1_reuse_weight=float(top1_reuse_weight),
            dropout=float(dropout),
        )
        incomp = self.reuse_module.load_state_dict(old_sd, strict=False)
        for k in incomp.missing_keys:
            assert k.startswith("interaction_pred.") or k == "target_int_rms", f"Unexpected missing key: {k}"
        assert not incomp.unexpected_keys

    @property
    def target_int_rms(self) -> torch.Tensor:
        return self.reuse_module.target_int_rms

    @torch.no_grad()
    def compute_interaction_targets(
        self,
        clip_curr: torch.Tensor,
        clip_fut: torch.Tensor,
        *,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Compute strictly stop-gradient local interaction targets `(B, 32, 56)` from frozen DINO.

        Uses ONLY `clip_curr[:, 0]` (static frame t0) and `clip_fut`. Never touches `clip_curr[:, 1:]`.
        """
        y_raw = extract_per_cell_interaction_targets(
            clip_fut,
            clip_curr[:, 0],
            mode=self.int_target_mode,
            sigma=self.int_local_sigma,
        )
        if normalize:
            y_raw = y_raw / self.target_int_rms.clamp_min(1e-3)
        return y_raw.detach()

    @staticmethod
    def extract_ctx_cam_for_cells(ctx_local: torch.Tensor, top_idx: torch.Tensor) -> torch.Tensor:
        """Compute same-camera static mean context from `ctx_0 (B, 32, 384)` for each active cell."""
        B, K_act = top_idx.shape
        ctx_cam = torch.stack([ctx_local[:, :16].mean(dim=1), ctx_local[:, 16:].mean(dim=1)], dim=1)  # (B, 2, 384)
        cam_idx = top_idx // NUM_PATCHES_4X4  # (B, K_act) in {0, 1}
        return ctx_cam.gather(1, cam_idx[..., None].expand(B, K_act, OP_DIM)).reshape(B * K_act, OP_DIM)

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
        w_int: float = 0.0,
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_raw = self.encode_local_behavior(clip_curr, pad_curr)
        b_curr = b_raw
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
        raw_int = zero
        weighted_int = zero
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
            "int_total": zero,
            "int_main": zero,
            "int_null": zero,
            "int_self": zero,
            "int_cross": zero,
            "int_gain_over_null": zero,
            "int_main_r2": zero,
            "int_null_r2": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and (w_reuse > 0.0 or w_int > 0.0):
                gate, top_idx, _, _ = compute_self_supervised_saliency(
                    tgt_local, top_k=self.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
                )
                B, K_act = top_idx.shape
                z_op_g = z_op_local * gate.unsqueeze(-1)
                z_route_cells = z_op_g.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                ctx_cells = ctx_local.gather(
                    1, top_idx[..., None].expand(B, K_act, OP_DIM)
                ).reshape(B * K_act, OP_DIM)
                ctx_cam_cells = self.extract_ctx_cam_for_cells(ctx_local, top_idx)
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

                y_int_cells: Optional[torch.Tensor] = None
                if w_int > 0.0:
                    y_int_32 = self.compute_interaction_targets(clip_curr, clip_fut, normalize=True)
                    y_int_cells = y_int_32.gather(
                        1, top_idx[..., None].expand(B, K_act, self.int_out_dim)
                    ).reshape(B * K_act, self.int_out_dim)

                raw_reu, raw_int, reu_stats = self.reuse_module.forward_loss_with_interaction(
                    z_route_cells,
                    z_route_cells,
                    cell_local,
                    cell_local,
                    ep_cells,
                    ep_cells,
                    ctx_cells,
                    ctx_cam_cells,
                    tgt_cells,
                    y_int_cells,
                    task_local_diag=task_cells,
                    task_global_diag=task_cells,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
                    compute_int=(w_int > 0.0),
                )
                weighted_reu = float(w_reuse) * raw_reu
                weighted_int = float(w_int) * raw_int

            if w_anchor > 0.0:
                raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
                weighted_anc = float(w_anchor) * raw_anc

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg

        total_loss = weighted_lam + weighted_reu + weighted_int + weighted_anc + weighted_reg
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_reu": raw_reu,
            "weighted_reu": weighted_reu,
            "raw_int": raw_int,
            "weighted_int": weighted_int,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "reu_stats": reu_stats,
            "fsq_stats": {},
        }
