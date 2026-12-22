"""D9.1 Model: Selective Cell Reuse directly on the Locked `D3-CellReuse` Base.

Strictly inherits `D3-CellReuse` (`active_cell_reuse=True, struct_code=False`):
  - Exact `D2SpatialBehaviorEncoder` (`42,573,312` params, fixed 16f, W=0, 32x768 `[z_ctx, z_op]`).
  - Exact D3 post-block future dynamic target `E_0(V_{t+16}) - 0.5 E_0(S(V_{t+16}))` (`target_y_rms`),
    Global Router MLP (`q_proj`, `k_proj`, `cam_emb`, `log_temp`), and Per-Cell FiLM `forward_pred`.
  - +0 trainable parameters (`53,933,377` total trainable params — exact match to `D3-CellReuse`).
  - Zero extra Self reconstruction loss (Self prediction under `torch.no_grad()` is used ONLY to
    compute the per-donor, per-active-cell substitution cost `Delta_ij(s)`).
  - Exact numerical & gradient equivalence to original `D3CellReuseModule` when `w == 1`.

Weight Modes:
  - `"ones"`      : `w_use = 1.0` (exact numerical + gradient parity with original `D3-CellReuse`).
  - `"shuffled"`  : Arm A (`D9.1-Shuffled`) — computes true `w_sel`, then randomly shuffles weights
                    across donors and spatial positions within matched camera view & active cells,
                    preserving weight distribution & effective coverage as an equal-strength control.
  - `"selective"` : Arm B (`D9.1-Selective`) — uses true per-donor, per-active-cell selective weights
                    `w_ij(s) = sg[exp(-beta_sel * relu(Delta_ij(s)) / sigma_ema)]`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from exp_d.d2 import (
    CTX_DIM,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import (
    D3BehaviorModel,
    D3CellReuseModule,
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
)

WEIGHT_MODES = ("ones", "shuffled", "selective")
SHUFFLE_MODES = ("flat_cam", "per_rank_cam")

_SDP_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
]


class D91SelectiveCellReuseModule(D3CellReuseModule):
    """Exact `D3CellReuseModule` augmented ONLY with stop-grad selective cell/donor weighting.

    Key Mathematical Properties:
      1. Exact D3 Equivalence at `w == 1`:
         Both forward losses (`l_soft`, `l_top1`, `l_null`, `l_self`, `l_bal`, `total`) and ALL
         gradients (`local_encoder`, Router `q_proj/k_proj/cam_emb/log_temp`, `forward_pred`)
         match original `D3CellReuseModule` to machine precision when `weight_mode == "ones"`.
      2. Zero Extra Self Supervision:
         `L_self(q)` for substitution cost `Delta(q, k) = L_cross(q, k) - L_self(q)` is evaluated
         strictly under `torch.no_grad()` in deterministic `forward_pred.eval()` mode (restoring
         training state afterward). Stage-2 `self_weight` (`0.25 -> 0.0`, strictly `0.0` in Stage 3)
         remains identical to original D3.
      3. Anti-Router-Gaming:
         - Cell loss multipliers `w_cell_soft = sum_k sg(p_k) * sg(w_k)` and `w_cell_t1 = sg(w_0)`
           are 100% detached from Router parameters (`||d(w_cell)/d(router)|| = 0`).
         - Effective-weight normalization (`denom = sg(eff_cov).clamp_min(cov_floor)`) prevents
           shrinking total cross-demo loss by lowering average weight.
         - Optional donor-level mixture reweighting `p_sel = normalize(p * sg(w))` equals
           `softmax(s + sg(log w))` which always sums to 1, so Router gradients strictly push
           logits toward better-predicting (higher-compatibility) donors, never low-weight donors.
    """

    def __init__(
        self,
        *,
        weight_mode: str = "selective",
        shuffle_mode: str = "per_rank_cam",
        reweight_mixture: bool = False,
        cov_floor: float = 0.15,
        sigma_min: float = 0.02,
        sigma_ema_decay: float = 0.98,
        k_chunk: int = 8,
        router_dim: int = OP_DIM,
        geom_dim: int = 0,
        proj_dim: int = 256,
        hidden_dim: int = 512,
        top_k_donors: int = CELL_TOP_K_DONORS,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        assert weight_mode in WEIGHT_MODES, f"Unsupported weight_mode={weight_mode!r}"
        assert shuffle_mode in SHUFFLE_MODES, f"Unsupported shuffle_mode={shuffle_mode!r}"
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
        self.weight_mode = str(weight_mode)
        self.shuffle_mode = str(shuffle_mode)
        self.reweight_mixture = bool(reweight_mixture)
        self.cov_floor = float(cov_floor)
        self.sigma_min = float(sigma_min)
        self.sigma_ema_decay = float(sigma_ema_decay)
        self.k_chunk = int(k_chunk)

        # Non-trainable EMA buffers for adaptive substitution cost scale sigma (0 extra params!)
        self.register_buffer("sigma_ema", torch.tensor(0.15, dtype=torch.float32))
        self.register_buffer("sigma_initialized", torch.zeros(1, dtype=torch.bool))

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
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Exact `D3CellReuseModule.compute_relation_weights`, also returning `(topk_idx, p_topk)`."""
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

        p_topk = W.gather(1, topk_idx)
        top1_idx = topk_idx[:, 0]
        one_hot = F.one_hot(top1_idx, num_classes=z_donor.shape[0]).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())

        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(z_donor.shape[0]))).sum()
        return W, W_st, valid, l_bal, top1_idx, topk_idx, p_topk

    @torch.no_grad()
    def compute_substitution_costs(
        self,
        zl: torch.Tensor,
        zg: torch.Tensor,
        cl: torch.Tensor,
        tgt: torch.Tensor,
        cell_local: torch.Tensor,
        topk_idx: torch.Tensor,
        *,
        geom_local: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute deterministic per-(query_cell, donor_k) substitution costs strictly under `no_grad`.

        Evaluates `self.forward_pred` in `.eval()` mode (disabling dropout noise) and restores its
        original mode on exit. Factorizes `q_proj/d_proj/film` so evaluating all K=16 donors takes <1ms.

        Returns:
            l_self_cell : `(N_c,)`      self prediction loss `L_self(i, s)`
            l_cross_qk  : `(N_c, K)`    per-donor cross prediction loss `L_cross(i, j_k, s)`
            delta_qk    : `(N_c, K)`    substitution cost `L_cross(i, j_k, s) - L_self(i, s)`
        """
        fp = self.forward_pred
        was_training = fp.training
        fp.eval()
        try:
            q_in = (
                cl.detach().float()
                if fp.geom_dim == 0
                else torch.cat([cl.detach().float(), geom_local.detach().float()], dim=-1)
            )
            hc = fp.q_proj(q_in) + fp.pos_emb(cell_local)  # (N_c, H)

            zl_d = zl.detach().float()
            zg_d = zg.detach().float()
            tgt_d = tgt.detach().float()

            hd_self = fp.d_proj(zl_d)
            g_s, b_s = fp.film(hd_self).chunk(2, dim=-1)
            h_self = hc * (1.0 + 0.5 * torch.tanh(g_s)) + b_s + 0.5 * hd_self
            pred_self = fp.head(h_self)
            l_self_cell = self.per_cell_pred_loss(pred_self, tgt_d)  # (N_c,)

            if zg_d.data_ptr() == zl_d.data_ptr() and zg_d.shape == zl_d.shape:
                hd_all, g_all, b_all = hd_self, g_s, b_s
            else:
                hd_all = fp.d_proj(zg_d)
                g_all, b_all = fp.film(hd_all).chunk(2, dim=-1)

            N_c, K = topk_idx.shape
            l_cross_chunks = []
            for ks in range(0, K, self.k_chunk):
                ke = min(ks + self.k_chunk, K)
                idx_c = topk_idx[:, ks:ke]  # (N_c, kc)
                hd_k = hd_all[idx_c]
                g_k = g_all[idx_c]
                b_k = b_all[idx_c]
                h_k = hc[:, None, :] * (1.0 + 0.5 * torch.tanh(g_k)) + b_k + 0.5 * hd_k
                pred_k = fp.head(h_k)  # (N_c, kc, OP_DIM)
                l_k = self.per_cell_pred_loss(pred_k, tgt_d[:, None, :].expand_as(pred_k))
                l_cross_chunks.append(l_k)
            l_cross_qk = torch.cat(l_cross_chunks, dim=1)  # (N_c, K)
            delta_qk = l_cross_qk - l_self_cell[:, None]
        finally:
            if was_training:
                fp.train()
        return l_self_cell, l_cross_qk, delta_qk

    @torch.no_grad()
    def _shuffle_weights_matched_cam(
        self,
        w_sel_raw: torch.Tensor,
        cell_local: torch.Tensor,
    ) -> torch.Tensor:
        """Shuffle selective weights across donors & spatial cells within matched camera & active cells."""
        cam = cell_local // NUM_PATCHES_4X4
        w_shuf = torch.empty_like(w_sel_raw)
        K = w_sel_raw.shape[1]
        for c in range(NUM_CAMERAS):
            idx = torch.nonzero(cam == c, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            if self.shuffle_mode == "flat_cam":
                flat = w_sel_raw[idx].reshape(-1)
                perm = torch.randperm(flat.numel(), device=flat.device)
                w_shuf[idx] = flat[perm].reshape(idx.numel(), K)
            elif self.shuffle_mode == "per_rank_cam":
                n_c = idx.numel()
                for k in range(K):
                    perm = torch.randperm(n_c, device=idx.device)
                    w_shuf[idx, k] = w_sel_raw[idx[perm], k]
            else:
                raise ValueError(f"Unknown shuffle_mode={self.shuffle_mode!r}")
        return w_shuf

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
        beta_sel: float = 1.0,
        update_sigma: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        zl = z_local.float()
        zg = z_global.float()
        cl = ctx_local.float()
        tgt = tgt_local.float()
        gl = geom_local.float() if geom_local is not None else None
        N_c = zl.shape[0]

        # 1. Exact original D3 Global Router MLP (unchanged architecture, detrending, K=16, l_bal)
        W, W_st, _, l_bal, top1_idx, topk_idx, p_topk = self.compute_relation_weights_with_topk(
            zl, zg, cell_local, cell_global, ep_local, ep_global
        )
        K = topk_idx.shape[1]

        # 2. Per-donor, per-active-cell substitution cost Delta_ij(s) & stop-grad selective weight w_ij(s)
        with torch.no_grad():
            l_self_ng, l_cross_qk, delta_qk = self.compute_substitution_costs(
                zl, zg, cl, tgt, cell_local, topk_idx, geom_local=gl
            )
            pos_delta_qk = F.relu(delta_qk)  # (N_c, K)
            p_det = p_topk.detach()
            batch_sigma = (pos_delta_qk * p_det).sum() / float(max(N_c, 1))
            batch_sigma = batch_sigma.clamp_min(self.sigma_min)

            if update_sigma and self.training and self.weight_mode != "ones":
                if not bool(self.sigma_initialized.item()):
                    self.sigma_ema.copy_(batch_sigma)
                    self.sigma_initialized.fill_(True)
                else:
                    self.sigma_ema.mul_(self.sigma_ema_decay).add_(
                        batch_sigma, alpha=1.0 - self.sigma_ema_decay
                    )
            sigma_use = self.sigma_ema.clamp_min(self.sigma_min)
            w_sel_raw = torch.exp(-float(beta_sel) * pos_delta_qk / sigma_use)  # (N_c, K) in (0, 1]

            if self.weight_mode == "ones":
                w_use = torch.ones_like(w_sel_raw)
            elif self.weight_mode == "selective":
                w_use = w_sel_raw.detach()
            elif self.weight_mode == "shuffled":
                w_use = self._shuffle_weights_matched_cam(w_sel_raw, cell_local).detach()
            else:
                raise ValueError(f"Unknown weight_mode={self.weight_mode!r}")

            # Strictly stop-grad cell-level selective weights (ZERO router gradient through w_cell!)
            w_cell_soft = (p_det * w_use).sum(dim=-1)  # (N_c,)
            w_cell_t1 = w_use[:, 0]                    # (N_c,)
            eff_cov_soft = w_cell_soft.mean()
            eff_cov_t1 = w_cell_t1.mean()
            denom_soft = eff_cov_soft.clamp_min(self.cov_floor)
            denom_t1 = eff_cov_t1.clamp_min(self.cov_floor)

        # 3. Selective Soft Top-16 & Hard Top-1 ST Reuse predictions (unified code path; exact D3 at w_use == 1!)
        z_donors = zg[topk_idx]  # (N_c, K, OP_DIM)
        if self.reweight_mixture:
            pw = p_topk * w_use  # p_topk has grad, w_use is strictly stop-grad
            p_sel = pw / pw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        else:
            p_sel = p_topk
        z_tilde_soft = (p_sel.unsqueeze(-1) * z_donors).sum(dim=1)
        one_hot_k0 = torch.zeros_like(p_sel)
        one_hot_k0[:, 0] = 1.0
        p_sel_st = one_hot_k0 + (p_sel - p_sel.detach())
        z_tilde_t1 = (p_sel_st.unsqueeze(-1) * z_donors).sum(dim=1)

        pred_soft = self.forward_pred(cl, z_tilde_soft, cell_local, gl)
        l_soft_vec = self.per_cell_pred_loss(pred_soft, tgt)  # (N_c,)
        l_soft = (w_cell_soft * l_soft_vec).mean() / denom_soft

        l_top1 = zl.new_zeros(())
        l_top1_raw = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            pred_t1 = self.forward_pred(cl, z_tilde_t1, cell_local, gl)
            l_top1_vec = self.per_cell_pred_loss(pred_t1, tgt)  # (N_c,)
            l_top1 = (w_cell_t1 * l_top1_vec).mean() / denom_t1
            l_top1_raw = l_top1_vec.detach().mean()

        # 4. Exact original D3 Null-Donor prior (updates ONLY forward_pred)
        gl_det = gl.detach() if gl is not None else None
        pred_null = self.forward_pred(cl.detach(), torch.zeros_like(zl), cell_local, gl_det)
        l_null = self.per_cell_pred_loss(pred_null, tgt).mean()

        # 5. Exact original D3 Stage-2 self warmup (strictly 0.0 in Stage 3; NO extra Self loss!)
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
            l_soft_raw = l_soft_vec.detach().mean()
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

            # Selective weight & substitution cost telemetry
            w_sel_mean = (p_det * w_sel_raw).sum(dim=-1).mean()
            w_use_mean = eff_cov_soft
            m_c0 = cam_q == 0
            m_c1 = cam_q == 1
            w_sel_c0 = w_sel_raw[m_c0, 0].mean() if m_c0.any() else zl.new_zeros(())
            w_sel_c1 = w_sel_raw[m_c1, 0].mean() if m_c1.any() else zl.new_zeros(())
            w_use_c0 = w_use[m_c0, 0].mean() if m_c0.any() else zl.new_zeros(())
            w_use_c1 = w_use[m_c1, 0].mean() if m_c1.any() else zl.new_zeros(())
            delta_mean = (p_det * delta_qk).sum(dim=-1).mean()
            pos_delta_flat = pos_delta_qk[:, 0]
            delta_p50 = torch.quantile(pos_delta_flat, 0.50)
            delta_p90 = torch.quantile(pos_delta_flat, 0.90)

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
            "reuse_soft_raw": l_soft_raw.detach(),
            "reuse_top1": l_top1.detach(),
            "reuse_top1_raw": l_top1_raw.detach(),
            "reuse_null": l_null.detach(),
            "reuse_self": l_self.detach() if self_weight > 0.0 else l_self_diag.detach(),
            "reuse_self_ng": l_self_ng.mean().detach(),
            "reuse_bal": l_bal.detach(),
            "reuse_soft_r2": soft_r2.detach(),
            "reuse_null_r2": null_r2.detach(),
            "reuse_gain_over_null": (l_null - l_soft_raw).detach(),
            "eff_cov_soft": eff_cov_soft.detach(),
            "eff_cov_top1": eff_cov_t1.detach(),
            "w_sel_mean": w_sel_mean.detach(),
            "w_use_mean": w_use_mean.detach(),
            "w_sel_cam0": w_sel_c0.detach(),
            "w_sel_cam1": w_sel_c1.detach(),
            "w_use_cam0": w_use_c0.detach(),
            "w_use_cam1": w_use_c1.detach(),
            "delta_mean": delta_mean.detach(),
            "delta_p50": delta_p50.detach(),
            "delta_p90": delta_p90.detach(),
            "sigma_ema": sigma_use.detach(),
            "same_task_w_frac": same_task_w.detach(),
            "same_task_top1_frac": same_task_t1.detach(),
            "cross_pos_top1_frac": cross_pos_frac.detach(),
            "same_cam_top1_frac": same_cam_frac.detach(),
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
            # Keep raw differentiable components for exact per-loss encoder/router grad auditing
            "_loss_soft_raw": l_soft,
            "_loss_top1_raw": l_top1,
            "_loss_self_raw": term_self,
            "_loss_bal_raw": bal_weight * l_bal,
        }
        return total, stats


class D91BehaviorModel(D3BehaviorModel):
    """Exact `D3BehaviorModel(active_cell_reuse=True, struct_code=False)` with `D91SelectiveCellReuseModule`."""

    def __init__(
        self,
        *,
        weight_mode: str = "selective",
        shuffle_mode: str = "per_rank_cam",
        reweight_mixture: bool = False,
        cov_floor: float = 0.15,
        sigma_min: float = 0.02,
        sigma_ema_decay: float = 0.98,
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
        self.weight_mode = str(weight_mode)
        self.shuffle_mode = str(shuffle_mode)
        self.reweight_mixture = bool(reweight_mixture)

        # Replace reuse_module with D91SelectiveCellReuseModule (identical architecture & param names!)
        old_sd = self.reuse_module.state_dict()
        self.reuse_module = D91SelectiveCellReuseModule(
            weight_mode=self.weight_mode,
            shuffle_mode=self.shuffle_mode,
            reweight_mixture=self.reweight_mixture,
            cov_floor=float(cov_floor),
            sigma_min=float(sigma_min),
            sigma_ema_decay=float(sigma_ema_decay),
            router_dim=OP_DIM,
            geom_dim=0,
            proj_dim=256,
            hidden_dim=512,
            top_k_donors=int(top_k_donors),
            init_temp=float(init_temp),
            top1_reuse_weight=float(top1_reuse_weight),
            dropout=float(dropout),
        )
        self.reuse_module.load_state_dict(old_sd, strict=False)

    def encode_local_behavior(
        self, clip_patches: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode `(B, 4, 2, 16, 768)` -> `(B, 32, 768)` using PyTorch 2.8 cuDNN FlashAttention."""
        use_cudnn = clip_patches.is_cuda and (
            clip_patches.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled("cuda")
        )
        if use_cudnn:
            with sdpa_kernel(_SDP_BACKENDS):
                return self.local_encoder(clip_patches, clip_pad_mask=clip_pad_mask)
        return self.local_encoder(clip_patches, clip_pad_mask=clip_pad_mask)

    @torch.no_grad()
    def encode_e38b_anchor_signals(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        enc = self.anchor_encoder
        enc.eval()
        use_cuda = clip_curr.is_cuda
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            if use_cuda:
                with sdpa_kernel(_SDP_BACKENDS):
                    z0_curr = self.extract_z_op(enc(clip_curr, clip_pad_mask=pad_curr)).float()
                    z0_fut = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()
                    pad_c1 = pad_curr[:, :1] if pad_curr is not None else None
                    ctx_reuse = self.extract_z_op(enc(clip_curr[:, :1], clip_pad_mask=pad_c1)).float()
                    st_fut = make_static_twin_p4x4(clip_fut, pad_fut)
                    c0_fut = self.extract_z_op(enc(st_fut, clip_pad_mask=pad_fut)).float()
            else:
                z0_curr = self.extract_z_op(enc(clip_curr, clip_pad_mask=pad_curr)).float()
                z0_fut = self.extract_z_op(enc(clip_fut, clip_pad_mask=pad_fut)).float()
                pad_c1 = pad_curr[:, :1] if pad_curr is not None else None
                ctx_reuse = self.extract_z_op(enc(clip_curr[:, :1], clip_pad_mask=pad_c1)).float()
                st_fut = make_static_twin_p4x4(clip_fut, pad_fut)
                c0_fut = self.extract_z_op(enc(st_fut, clip_pad_mask=pad_fut)).float()
            y_raw = z0_fut - self.static_alpha * c0_fut
            tgt_reuse = y_raw / self.target_y_rms.clamp_min(1e-3)
        return {
            "z0_curr": z0_curr.detach(),
            "ctx_reuse": ctx_reuse.detach(),
            "tgt_reuse": tgt_reuse.detach(),
        }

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
        beta_sel: float = 1.0,
        update_sigma: bool = True,
        use_ddp_gather: bool = False,
    ) -> Dict[str, Any]:
        del use_ddp_gather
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
            if clip_curr.is_cuda:
                with sdpa_kernel(_SDP_BACKENDS):
                    raw_lam, lam_stats = self.compute_lam_loss(
                        b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=48
                    )
            else:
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
            "reuse_top1": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "reuse_soft_r2": zero,
            "eff_cov_soft": zero,
            "eff_cov_top1": zero,
            "same_task_w_frac": zero,
            "same_task_top1_frac": zero,
        }

        if reuse_active or w_anchor > 0.0:
            assert bool(self.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen before Reuse/Anchor!"
            anc = self.encode_e38b_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
            z0_local = anc["z0_curr"]
            ctx_local = anc["ctx_reuse"]
            tgt_local = anc["tgt_reuse"]

            if reuse_active and w_reuse > 0.0:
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
                    geom_local=None,
                    task_local_diag=task_cells,
                    task_global_diag=task_cells,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
                    beta_sel=beta_sel,
                    update_sigma=update_sigma,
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
