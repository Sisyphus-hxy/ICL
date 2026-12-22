"""D10 Behavior Model: Multi-Scale Relational Reuse on Locked D3-CellReuse Base.

Strictly preserves `D3-CellReuse` (`42.57M` Encoder, LAM, Active Cell Top-8, `bg_floor=0.05`,
Global Router MLP `K=16`, Per-Cell FiLM `forward_pred`, Fixed Anchor `E0`, post-block future
dynamic target `E_0(V_{t+16})`, `32x768` exported interface, ZERO nonlinear relation adapter,
ZERO extra inference parameters).

Two Controlled Arms:
  - Arm A (`d10_diff`, `enable_diff=True, enable_relational=False`):
      Adds B^2 multi-scale heteroscedastic linear difference learning directly on
      current-block foreground-aggregated 384D `z_op`:
        Delta_z_ij = z_i - z_j,   Delta_phi_m_ij = phi_m_i - phi_m_j
        sigma_m^2(d) = sigma0_m^2 + beta_m * d_tilde^2,   d = sg[||Delta_z_ij||], beta_m >= 0
        L_diff = (1/3) Sum_m [
            mean((W_m Delta_z_ij - Delta_phi_m_ij)^2) / (2 sigma_m^2)
            + 0.5 log(sigma_m^2)
            + lambda_dir * g_dir * (1 - cos(W_m Delta_z_ij, Delta_phi_m_ij))
        ]
      where `W_m` are bias-free linear decoders discarded at export (`+0` inference params).

  - Arm B (`d10_relational`, `enable_diff=True, enable_relational=True`):
      Adds cross-demo first-order relation transport on top of Arm A:
        Zero-order (retained intact) : F(c_i, z_j) -> Y_i (original D3 CellReuse)
        First-order relation reuse   : F(c_i, z_j_view + (z_l_view - z_k_view)) -> Y_i
      Strictly reusing D3's `forward_pred` (+0 extra parameters over Arm A!), operating on
      view-aligned foreground-aggregated carriers (`z_cam0` / `z_cam1`) with:
        * Unlabeled candidate relation pool (~1024 relations from 4 neighbors/sample on B=256)
          constructed strictly from current-block visible info (`clip_curr` ONLY!).
        * Base donor `j` and Top-1 single relation `(k, l)` selected strictly from current-block
          visible info (ZERO `clip_fut` / `Y_i` leakage!).
        * Stop-gradient query residual `r_ij = sg[z_fg[i] - z_fg[j]]` matching direction & magnitude.
        * Strict 4-trajectory disjointness (`ep_i, ep_j, ep_k, ep_l` all distinct).
        * Fixed coefficient `1.0`, Top-1 single relation only (no dense basis expansion).
        * Zero-relation candidate retained (falls back cleanly to zero-order reuse when no
          valid relation reduces latent residual error).
        * Anti-cancellation constraint `d(i, l) >= d(i, j)` + online auditing of `k ≈ j`, `l ≈ i`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from exp_d.d3 import BG_SALIENCY_FLOOR, CELL_TOP_K_DONORS, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency

from .multiscale_signals import (
    COARSE_DIM,
    FINE_DIM,
    MID_DIM,
    SCALE_DIMS,
    extract_curr_context_descriptor,
    extract_multiscale_visual_targets,
    pool_zop_views,
)

SCALES = ("coarse", "mid", "fine")
_SDP_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
]


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-4)))


class D10MultiScaleDiffHead(nn.Module):
    """Training-only B^2 multi-scale bias-free heteroscedastic linear difference decoder.

    Discarded completely upon exporting `encoder_ema.pt` (zero inference overhead).
    """

    def __init__(
        self,
        in_dim: int = OP_DIM,
        *,
        lambda_dir: float = 0.25,
        sigma0_min: float = 0.10,
        sigma0_init: float = 0.50,
        beta_init: float = 0.25,
        sigma0_max: float = 10.0,
        beta_max: float = 20.0,
        ema_decay: float = 0.99,
        clip_std: float = 6.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.lambda_dir = float(lambda_dir)
        self.sigma0_min = float(sigma0_min)
        self.sigma0_max = float(sigma0_max)
        self.beta_max = float(beta_max)
        self.ema_decay = float(ema_decay)
        self.clip_std = float(clip_std)

        # Strictly bias-free linear decoders W_m: Delta_z_ij (384D) -> Delta_phi_m_ij (D_m)
        self.decoders = nn.ModuleDict(
            {s: nn.Linear(self.in_dim, SCALE_DIMS[s], bias=False) for s in SCALES}
        )
        for s in SCALES:
            nn.init.normal_(self.decoders[s].weight, mean=0.0, std=0.02)

        # Per-scale independent sigma0_m^2 and beta_m >= 0 (symmetric unbiased initialization!)
        s0_raw_init = _inv_softplus(max(sigma0_init - sigma0_min, 1e-3))
        b_raw_init = _inv_softplus(max(beta_init, 1e-3))
        self.raw_sigma0 = nn.ParameterDict(
            {s: nn.Parameter(torch.tensor(s0_raw_init, dtype=torch.float32)) for s in SCALES}
        )
        self.raw_beta = nn.ParameterDict(
            {s: nn.Parameter(torch.tensor(b_raw_init, dtype=torch.float32)) for s in SCALES}
        )

        # Per-scale loss weights balancing Encoder gradient across coarse(56D)/mid(88D)/fine(960D)
        self.scale_weights = {"coarse": 1.0, "mid": 1.0, "fine": 2.0}
        self._scale_weight_sum = sum(self.scale_weights.values())
        # Running EMA standardization buffers for each visual scale phi_m
        for s in SCALES:
            d = SCALE_DIMS[s]
            self.register_buffer(f"phi_mean_{s}", torch.zeros(d, dtype=torch.float32))
            self.register_buffer(f"phi_var_{s}", torch.ones(d, dtype=torch.float32))
        self.register_buffer("ema_ready", torch.tensor(False, dtype=torch.bool))

    def get_sigma0_sq(self, scale: str) -> torch.Tensor:
        return (F.softplus(self.raw_sigma0[scale]) + self.sigma0_min).clamp_max(self.sigma0_max)

    def get_beta(self, scale: str) -> torch.Tensor:
        return F.softplus(self.raw_beta[scale]).clamp_max(self.beta_max)

    @torch.no_grad()
    def _update_target_ema(self, phi_dict: Dict[str, torch.Tensor]) -> None:
        ready = bool(self.ema_ready.item())
        for s in SCALES:
            x = phi_dict[s].detach().float()
            bm = x.mean(dim=0)
            bv = x.var(dim=0, unbiased=False).clamp_min(1e-6)
            buf_m = getattr(self, f"phi_mean_{s}")
            buf_v = getattr(self, f"phi_var_{s}")
            if not ready:
                buf_m.copy_(bm)
                buf_v.copy_(bv)
            else:
                buf_m.mul_(self.ema_decay).add_(bm, alpha=1.0 - self.ema_decay)
                buf_v.mul_(self.ema_decay).add_(bv, alpha=1.0 - self.ema_decay)
        if not ready:
            self.ema_ready.fill_(True)

    def _standardize_phi(self, phi: torch.Tensor, scale: str) -> torch.Tensor:
        buf_m = getattr(self, f"phi_mean_{scale}")
        buf_v = getattr(self, f"phi_var_{scale}")
        sd = buf_v.sqrt().clamp_min(1e-3)
        z = (phi.detach().float() - buf_m) / sd
        return z.clamp(-self.clip_std, self.clip_std)

    def forward(
        self,
        z_fg: torch.Tensor,
        phi_dict: Dict[str, torch.Tensor],
        ep_local: torch.Tensor,
        *,
        update_ema: bool = True,
        return_bucket_losses: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute B^2 cross-trajectory multi-scale heteroscedastic difference loss.

        Uses exact upper-triangular cross-episode pairs `i < j, ep[i] != ep[j]` (mathematically
        identical to all `i != j` since `W_m` is bias-free and MSE/cosine are strictly even in sign!).
        """
        zf = z_fg.float()
        B = zf.shape[0]
        dev = zf.device

        if update_ema and self.training:
            self._update_target_ema(phi_dict)
        elif not bool(self.ema_ready.item()):
            self._update_target_ema(phi_dict)

        # All cross-episode unordered pairs i < j (exact symmetry with all i != j)
        tri_i, tri_j = torch.triu_indices(B, B, offset=1, device=dev)
        cross_m = ep_local[tri_i] != ep_local[tri_j]
        if not cross_m.any():
            cross_m = torch.ones_like(tri_i, dtype=torch.bool)
        idx_i = tri_i[cross_m]
        idx_j = tri_j[cross_m]

        # Stop-grad normalized pairwise latent distance d = sg[||Delta_z_ij||_2] / rms(d)
        with torch.no_grad():
            dz_sg = zf.detach()[idx_i] - zf.detach()[idx_j]
            d_raw = dz_sg.norm(dim=-1)
            d_rms = d_raw.square().mean().sqrt().clamp_min(1e-4)
            d_tilde_sq = (d_raw / d_rms).square()  # unit mean (~1.0), invariant to latent norm scale
            q25, q50, q75 = torch.quantile(d_raw, torch.tensor([0.25, 0.50, 0.75], device=dev))
            q_masks = (
                d_raw <= q25,
                (d_raw > q25) & (d_raw <= q50),
                (d_raw > q50) & (d_raw <= q75),
                d_raw > q75,
            )

        scale_losses: Dict[str, torch.Tensor] = {}
        stats: Dict[str, Any] = {}
        bucket_losses: Dict[str, torch.Tensor] = {}

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        # Running EMA standardization buffers for each visual scale phi_m
        for s in SCALES:
            # Algebraic exact identity: W_m (z_i - z_j) == W_m(z_i) - W_m(z_j)
            p_all = self.decoders[s](zf)                          # (B, D_m)
            dp_ij = p_all[idx_i] - p_all[idx_j]                   # (P, D_m)

            phi_std = self._standardize_phi(phi_dict[s], s)       # (B, D_m)
            dphi_ij = (phi_std[idx_i] - phi_std[idx_j]) * inv_sqrt2  # (P, D_m), unit RMS

            sigma0_sq = self.get_sigma0_sq(s)
            beta = self.get_beta(s)
            sigma2 = sigma0_sq + beta * d_tilde_sq                # (P,), >= sigma0_min

            mse_ij = (dp_ij - dphi_ij).square().mean(dim=-1)      # (P,)
            nll_ij = mse_ij / (2.0 * sigma2) + 0.5 * torch.log(sigma2)

            # Near-zero-safe directional cosine alignment
            with torch.no_grad():
                phi_n2 = dphi_ij.square().sum(dim=-1)
                eps_dir2 = (0.25 ** 2) * phi_n2.mean().clamp_min(1e-6)
                g_dir = phi_n2 / (phi_n2 + eps_dir2)
            cos_ij = F.cosine_similarity(dp_ij, dphi_ij, dim=-1, eps=1e-4)
            dir_ij = g_dir * (1.0 - cos_ij)

            per_pair = nll_ij + self.lambda_dir * dir_ij
            loss_s = per_pair.mean()
            scale_losses[s] = loss_s

            if return_bucket_losses:
                sw = self.scale_weights[s] / self._scale_weight_sum
                for qi, qm in enumerate(q_masks):
                    if qm.any():
                        # Weighted by bucket fraction (0.25) so sum of Q1..Q4 equals full loss_s
                        frac = float(qm.float().mean().item())
                        key = f"Q{qi+1}"
                        contrib = (per_pair[qm].mean() * frac) * sw
                        bucket_losses[key] = bucket_losses[key] + contrib if key in bucket_losses else contrib

            with torch.no_grad():
                w_eff = 1.0 / (2.0 * sigma2)
                w_q1 = float(w_eff[q_masks[0]].mean().item()) if q_masks[0].any() else 0.0
                w_q4 = float(w_eff[q_masks[3]].mean().item()) if q_masks[3].any() else 1e-6
                t_var = dphi_ij.square().mean().clamp_min(1e-6)
                r2_all = float((1.0 - mse_ij.mean() / t_var).item())
                r2_q1 = float((1.0 - mse_ij[q_masks[0]].mean() / dphi_ij[q_masks[0]].square().mean().clamp_min(1e-6)).item()) if q_masks[0].any() else 0.0
                r2_q4 = float((1.0 - mse_ij[q_masks[3]].mean() / dphi_ij[q_masks[3]].square().mean().clamp_min(1e-6)).item()) if q_masks[3].any() else 0.0
                stats[f"diff_{s}_loss"] = loss_s.detach()
                stats[f"diff_{s}_mse"] = mse_ij.mean().detach()
                stats[f"diff_{s}_cos"] = cos_ij.mean().detach()
                stats[f"diff_{s}_r2"] = zf.new_tensor(r2_all)
                stats[f"diff_{s}_r2_q1"] = zf.new_tensor(r2_q1)
                stats[f"diff_{s}_r2_q4"] = zf.new_tensor(r2_q4)
                stats[f"diff_{s}_sigma0_sq"] = sigma0_sq.detach()
                stats[f"diff_{s}_beta"] = beta.detach()
                stats[f"diff_{s}_w_q1"] = zf.new_tensor(w_q1)
                stats[f"diff_{s}_w_q4"] = zf.new_tensor(w_q4)
                stats[f"diff_{s}_w_ratio_q1_q4"] = zf.new_tensor(w_q1 / max(w_q4, 1e-6))

        total_diff = sum(
            self.scale_weights[s] * scale_losses[s] for s in SCALES
        ) / self._scale_weight_sum
        stats["diff_total"] = total_diff.detach()
        stats["diff_d_rms"] = d_rms.detach()
        stats["diff_n_pairs"] = zf.new_tensor(float(len(idx_i)))
        if return_bucket_losses:
            stats["_scale_losses"] = scale_losses
            stats["_bucket_losses"] = bucket_losses
        return total_diff, stats


class D10BehaviorModel(D3BehaviorModel):
    """D10 Multi-Scale Relational Reuse Model strictly locked on D3-CellReuse (`active_cell_reuse=True`)."""

    def __init__(
        self,
        *,
        enable_diff: bool = True,
        enable_relational: bool = False,
        diff_lambda_dir: float = 0.25,
        diff_sigma0_min: float = 0.10,
        diff_sigma0_init: float = 0.50,
        diff_beta_init: float = 0.25,
        rel_n_ctx_nbrs: int = 2,
        rel_n_beh_nbrs: int = 2,
        rel_min_dist_frac: float = 0.15,
        rel_zero_margin: float = 0.0,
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
        self.enable_diff = bool(enable_diff)
        self.enable_relational = bool(enable_relational)
        self.rel_n_ctx_nbrs = int(rel_n_ctx_nbrs)
        self.rel_n_beh_nbrs = int(rel_n_beh_nbrs)
        self.rel_min_dist_frac = float(rel_min_dist_frac)
        self.rel_zero_margin = float(rel_zero_margin)

        if self.enable_diff:
            self.diff_head = D10MultiScaleDiffHead(
                in_dim=OP_DIM,
                lambda_dir=diff_lambda_dir,
                sigma0_min=diff_sigma0_min,
                sigma0_init=diff_sigma0_init,
                beta_init=diff_beta_init,
            )
        else:
            self.diff_head = None

    def encode_local_behavior(
        self, clip: torch.Tensor, pad: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if clip.is_cuda:
            with sdpa_kernel(_SDP_BACKENDS):
                return super().encode_local_behavior(clip, pad)
        return super().encode_local_behavior(clip, pad)

    @torch.no_grad()
    def select_first_order_relations(
        self,
        clip_curr: torch.Tensor,
        z_fg: torch.Tensor,
        z_c0: torch.Tensor,
        z_c1: torch.Tensor,
        ep_local: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Strictly current-block-visible unlabeled relation pool & Top-1 relation selection.

        ANTI-LEAKAGE GUARANTEE:
          Takes ONLY `clip_curr`, current-block `z_fg/z_c0/z_c1`, and `ep_local`.
          NEVER touches `clip_fut`, `tgt_reuse`, or `gate_e0`!

        Returns dict with:
          - `j_idx`     : `(B,)` cross-episode zero-order base donor clip index
          - `k_sel`     : `(B,)` Top-1 relation source index `k`
          - `l_sel`     : `(B,)` Top-1 relation target index `l`
          - `use_rel`   : `(B,)` bool mask (`False` => zero-relation fallback!)
          - `k_pool`    : `(R,)` full candidate pool source indices
          - `l_pool`    : `(R,)` full candidate pool target indices
          - audit scalars (`eff_1st_order_rate`, `zero_rel_rate`, `cancel_*`, `cos_*`, etc.)
        """
        B = z_fg.shape[0]
        dev = z_fg.device
        rm = self.reuse_module

        z_fg_sg = z_fg.detach().float()
        z_c0_sg = z_c0.detach().float()
        z_c1_sg = z_c1.detach().float()
        ctx_f0 = extract_curr_context_descriptor(clip_curr).to(device=dev)  # strictly frame 0!

        diff_ep = ep_local[:, None] != ep_local[None, :]
        if not diff_ep.any(dim=1).all():
            fallback = ~torch.eye(B, device=dev, dtype=torch.bool)
            diff_ep = torch.where(diff_ep.any(dim=1, keepdim=True), diff_ep, fallback)

        # 1. Base zero-order donor clip j_i selected strictly from current-block (z_c0, z_c1)
        #    via D3's own Router projections q_proj/k_proj + cam_emb (ZERO future info!)
        c0_id = torch.zeros(B, dtype=torch.long, device=dev)
        c1_id = torch.ones(B, dtype=torch.long, device=dev)
        q0 = F.normalize(rm.q_proj(z_c0_sg) + rm.cam_emb(c0_id), dim=-1, eps=1e-6)
        k0 = F.normalize(rm.k_proj(z_c0_sg) + rm.cam_emb(c0_id), dim=-1, eps=1e-6)
        q1 = F.normalize(rm.q_proj(z_c1_sg) + rm.cam_emb(c1_id), dim=-1, eps=1e-6)
        k1 = F.normalize(rm.k_proj(z_c1_sg) + rm.cam_emb(c1_id), dim=-1, eps=1e-6)
        sim_router = 0.5 * (q0 @ k0.T) + 0.5 * (q1 @ k1.T)
        j_idx = sim_router.masked_fill(~diff_ep, -1e9).argmax(dim=-1)  # (B,)

        # 2. Construct unlabeled candidate relation pool (~512-1024 relations from 2-4 nbrs/sample)
        dist_z = torch.cdist(z_fg_sg, z_fg_sg)  # (B, B)
        med_d = dist_z[diff_ep].median().clamp_min(1e-4)
        non_trivial = (dist_z > self.rel_min_dist_frac * med_d) & diff_ep
        # Fallback if any row has too few non_trivial entries
        n_nbr_tot = self.rel_n_ctx_nbrs + self.rel_n_beh_nbrs
        too_few = non_trivial.sum(dim=-1) < n_nbr_tot
        if too_few.any():
            non_trivial = torch.where(too_few[:, None], diff_ep, non_trivial)

        sim_ctx = ctx_f0 @ ctx_f0.T
        z_unit = F.normalize(z_fg_sg, dim=-1, eps=1e-6)
        sim_beh = z_unit @ z_unit.T

        k_ctx = min(self.rel_n_ctx_nbrs, max(1, B - 1))
        score_ctx = (sim_ctx + 0.25 * sim_beh).masked_fill(~non_trivial, -1e9)
        _, nbr_ctx = torch.topk(score_ctx, k=k_ctx, dim=-1)  # (B, k_ctx)

        # Mask already-chosen context neighbors so behavior neighbors are strictly distinct!
        avail_beh = non_trivial.clone()
        avail_beh.scatter_(1, nbr_ctx, False)
        k_beh = min(self.rel_n_beh_nbrs, max(1, B - 1 - k_ctx))
        if k_beh > 0:
            fb_beh = avail_beh.sum(dim=-1) < k_beh
            if fb_beh.any():
                avail_beh = torch.where(fb_beh[:, None], diff_ep, avail_beh)
            score_beh = (sim_beh + 0.25 * sim_ctx).masked_fill(~avail_beh, -1e9)
            _, nbr_beh = torch.topk(score_beh, k=k_beh, dim=-1)
            nbr_l = torch.cat([nbr_ctx, nbr_beh], dim=-1)  # (B, n_nbr_tot)
        else:
            nbr_l = nbr_ctx

        n_per = nbr_l.shape[1]
        k_pool = torch.arange(B, device=dev)[:, None].expand(B, n_per).reshape(-1)  # (R,)
        l_pool = nbr_l.reshape(-1)                                                 # (R,)
        R = len(k_pool)

        # 3. Query residual r_ij = sg[z_fg[i] - z_fg[j]] & candidate relation vectors rel_kl = sg[z_fg[l] - z_fg[k]]
        r_ij = z_fg_sg - z_fg_sg[j_idx]                        # (B, 384)
        d_ij = dist_z[torch.arange(B, device=dev), j_idx]      # (B,)
        r_norm_sq = r_ij.square().sum(dim=-1).clamp_min(1e-6)  # (B,)
        rel_fg = z_fg_sg[l_pool] - z_fg_sg[k_pool]             # (R, 384)

        # Residual error after adding relation (simultaneously matches direction & magnitude;
        # compares directly against zero relation whose relative gain is 0.0!)
        err_sq = torch.cdist(r_ij, rel_fg).square()            # (B, R)
        rel_gain = 1.0 - err_sq / r_norm_sq[:, None]           # >0 iff ||(z_j + rel) - z_i|| < ||z_j - z_i||

        # 4. Strict 4-trajectory disjointness: ep(i), ep(j), ep(k), ep(l) ALL distinct!
        ep_i = ep_local[:, None]
        ep_j = ep_local[j_idx][:, None]
        ep_k = ep_local[k_pool][None, :]
        ep_l = ep_local[l_pool][None, :]
        disjoint4 = (
            (ep_k != ep_i)
            & (ep_k != ep_j)
            & (ep_l != ep_i)
            & (ep_l != ep_j)
            & (ep_k != ep_l)
        )

        # 5. Anti-cancellation constraint: d(i, l) >= d(i, j)
        d_il = dist_z[:, l_pool]                               # (B, R)
        anti_cancel = d_il >= d_ij[:, None]
        valid = disjoint4 & anti_cancel

        # Audit unconstrained endpoint cancellation rate (diagnostic)
        gu, ru = rel_gain.masked_fill(~disjoint4, -1e9).max(dim=-1)
        mu = disjoint4.any(dim=-1) & (gu > self.rel_zero_margin)
        if mu.any():
            iu = torch.where(mu)[0]
            l_lt_j_before = (dist_z[iu, l_pool[ru[mu]]] < d_ij[mu]).float().mean()
        else:
            l_lt_j_before = z_fg_sg.new_zeros(())

        # Top-1 single relation selection with zero-relation fallback
        best_gain, best_r = rel_gain.masked_fill(~valid, -1e9).max(dim=-1)
        has_valid = valid.any(dim=-1)
        use_rel = has_valid & (best_gain > self.rel_zero_margin)

        k_sel = k_pool[best_r]
        l_sel = l_pool[best_r]

        # Endpoint cancellation & geometry audit on active first-order selections
        if use_rel.any():
            ia = torch.where(use_rel)[0]
            ja = j_idx[ia]
            ka = k_sel[ia]
            la = l_sel[ia]
            d_ij_a = d_ij[ia].clamp_min(1e-6)
            after_l_lt_j = (dist_z[ia, la] < d_ij[ia]).float().mean()
            k_approx_j = (dist_z[ja, ka] < 0.35 * d_ij_a).float().mean()
            l_approx_i = (dist_z[ia, la] < 0.35 * d_ij_a).float().mean()
            cos_kj = F.cosine_similarity(z_fg_sg[ka], z_fg_sg[ja], dim=-1, eps=1e-6).mean()
            cos_li = F.cosine_similarity(z_fg_sg[la], z_fg_sg[ia], dim=-1, eps=1e-6).mean()
            rel_cos = F.cosine_similarity(r_ij[ia], rel_fg[best_r[ia]], dim=-1, eps=1e-6).mean()
            lat_gain = best_gain[ia].mean()
        else:
            z0 = z_fg_sg.new_zeros(())
            after_l_lt_j = z0
            k_approx_j = z0
            l_approx_i = z0
            cos_kj = z0
            cos_li = z0
            rel_cos = z0
            lat_gain = z0

        return {
            "j_idx": j_idx,
            "k_sel": k_sel,
            "l_sel": l_sel,
            "use_rel": use_rel,
            "k_pool": k_pool,
            "l_pool": l_pool,
            "pool_size": z_fg_sg.new_tensor(float(R)),
            "has_valid_4disjoint": has_valid.float().mean(),
            "eff_1st_order_rate": use_rel.float().mean(),
            "zero_rel_rate": (~use_rel).float().mean(),
            "cancel_l_lt_j_before": l_lt_j_before,
            "cancel_l_lt_j_after": after_l_lt_j,
            "cancel_k_approx_j": k_approx_j,
            "cancel_l_approx_i": l_approx_i,
            "cos_zk_zj": cos_kj,
            "cos_zl_zi": cos_li,
            "rel_lat_cos": rel_cos,
            "rel_lat_gain": lat_gain,
        }

    def compute_first_order_relation_loss(
        self,
        *,
        clip_curr: torch.Tensor,
        z_fg: torch.Tensor,
        z_c0: torch.Tensor,
        z_c1: torch.Tensor,
        ep_local: torch.Tensor,
        ctx_cells: torch.Tensor,
        tgt_cells: torch.Tensor,
        cell_local: torch.Tensor,
        gate_e0: torch.Tensor,
        top_idx: torch.Tensor,
        compute_controls: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute Arm B cross-demo first-order relation transport loss via reused D3 `forward_pred`.

        F(c_i, z_j_view + (z_l_view - z_k_view)) -> Y_i
          - Strictly reuses D3's `forward_pred` (+0 extra parameters!).
          - Fixed coefficient = 1.0, NO nonlinear relation head!
          - Operates on view-aligned foreground-aggregated `z_c0` / `z_c1` scaled by `sg[gate_e0]`.
          - Falls back cleanly to `z_j_view` when `use_rel == False` (zero-relation candidate).
        """
        B, K_act = top_idx.shape
        dev = z_fg.device
        rm = self.reuse_module
        fp = rm.forward_pred

        sel = self.select_first_order_relations(clip_curr, z_fg, z_c0, z_c1, ep_local)
        j_idx = sel["j_idx"]
        k_sel = sel["k_sel"]
        l_sel = sel["l_sel"]
        use_rel = sel["use_rel"]
        k_pool = sel["k_pool"]
        l_pool = sel["l_pool"]
        R = len(k_pool)

        # Expand clip-level selections to query i's K_act=8 active cells
        q_idx_c = torch.arange(B, device=dev)[:, None].expand(B, K_act).reshape(-1)
        cam_c = cell_local // NUM_PATCHES_4X4                        # 0 = cam0, 1 = cam1
        g_c = gate_e0.detach().gather(1, top_idx).reshape(B * K_act, 1)  # (B*8, 1)

        def _view_carrier(clip_idx: torch.Tensor) -> torch.Tensor:
            v0 = z_c0[clip_idx]
            v1 = z_c1[clip_idx]
            return torch.where((cam_c == 0).unsqueeze(-1), v0, v1) * g_c

        j_c = j_idx[q_idx_c]
        k_c = k_sel[q_idx_c]
        l_c = l_sel[q_idx_c]
        use_c = use_rel[q_idx_c].float().unsqueeze(-1)               # 1.0 if active 1st-order, 0.0 if zero-rel

        z_j_v = _view_carrier(j_c)
        z_l_v = _view_carrier(l_c)
        z_k_v = _view_carrier(k_c)
        delta_rel_v = (z_l_v - z_k_v) * use_c                        # fixed coeff = 1.0, NO nonlinear head!

        # First-order relation transport prediction (reusing D3's exact forward_pred!):
        # On active 1st-order samples (use_c=1), gradients flow into z_j, z_l, z_k and forward_pred;
        # on zero-relation fallback samples (use_c=0), z_j is detached so forward_pred still calibrates
        # to zero-order view-aligned z_j without duplicating D3's cell-level zero-order encoder gradient.
        z_j_for_1st = torch.where(use_c > 0.5, z_j_v, z_j_v.detach())
        z_1st = z_j_for_1st + delta_rel_v
        pred_rel = fp(ctx_cells, z_1st, cell_local, None)
        l_rel_per = rm.per_cell_pred_loss(pred_rel, tgt_cells)
        loss_rel = l_rel_per.mean()

        stats: Dict[str, torch.Tensor] = {
            "rel_loss": loss_rel.detach(),
            "rel_pool_size": sel["pool_size"],
            "rel_cov4d": sel["has_valid_4disjoint"],
            "rel_eff_1st_rate": sel["eff_1st_order_rate"],
            "rel_zero_rate": sel["zero_rel_rate"],
            "rel_cancel_l_lt_j_before": sel["cancel_l_lt_j_before"],
            "rel_cancel_l_lt_j_after": sel["cancel_l_lt_j_after"],
            "rel_cancel_k_approx_j": sel["cancel_k_approx_j"],
            "rel_cancel_l_approx_i": sel["cancel_l_approx_i"],
            "rel_cos_zk_zj": sel["cos_zk_zj"],
            "rel_cos_zl_zi": sel["cos_zl_zi"],
            "rel_lat_cos": sel["rel_lat_cos"],
            "rel_lat_gain": sel["rel_lat_gain"],
        }

        if compute_controls:
            with torch.no_grad():
                m_act = use_rel[q_idx_c]
                # Compare against: single donor j, single donor l, random relation, reversed relation
                pred_j = fp(ctx_cells, z_j_v.detach(), cell_local, None)
                pred_l = fp(ctx_cells, z_l_v.detach(), cell_local, None)
                pred_rev = fp(ctx_cells, (z_j_v - delta_rel_v).detach(), cell_local, None)

                rand_r = torch.randint(0, R, (B,), device=dev)
                rk_c = k_pool[rand_r][q_idx_c]
                rl_c = l_pool[rand_r][q_idx_c]
                delta_rand_v = (_view_carrier(rl_c) - _view_carrier(rk_c)) * use_c
                pred_rand = fp(ctx_cells, (z_j_v + delta_rand_v).detach(), cell_local, None)

                lj = rm.per_cell_pred_loss(pred_j, tgt_cells)
                ll = rm.per_cell_pred_loss(pred_l, tgt_cells)
                lrnd = rm.per_cell_pred_loss(pred_rand, tgt_cells)
                lrev = rm.per_cell_pred_loss(pred_rev, tgt_cells)

                var_all = (tgt_cells - tgt_cells.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                stats["rel_r2_all"] = (1.0 - (pred_rel.detach() - tgt_cells).square().mean() / var_all).detach()
                stats["rel_j_r2_all"] = (1.0 - (pred_j - tgt_cells).square().mean() / var_all).detach()
                stats["rel_l_r2_all"] = (1.0 - (pred_l - tgt_cells).square().mean() / var_all).detach()
                stats["rel_rand_r2_all"] = (1.0 - (pred_rand - tgt_cells).square().mean() / var_all).detach()
                stats["rel_rev_r2_all"] = (1.0 - (pred_rev - tgt_cells).square().mean() / var_all).detach()

                if m_act.any():
                    stats["rel_gain_vs_j_act"] = (lj[m_act] - l_rel_per.detach()[m_act]).mean()
                    stats["rel_gain_vs_l_act"] = (ll[m_act] - l_rel_per.detach()[m_act]).mean()
                    stats["rel_gain_vs_rand_act"] = (lrnd[m_act] - l_rel_per.detach()[m_act]).mean()
                    stats["rel_gain_vs_rev_act"] = (lrev[m_act] - l_rel_per.detach()[m_act]).mean()
                    var_a = (tgt_cells[m_act] - tgt_cells[m_act].mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    stats["rel_r2_act"] = (1.0 - (pred_rel.detach()[m_act] - tgt_cells[m_act]).square().mean() / var_a).detach()
                    stats["rel_j_r2_act"] = (1.0 - (pred_j[m_act] - tgt_cells[m_act]).square().mean() / var_a).detach()
                    stats["rel_rand_r2_act"] = (1.0 - (pred_rand[m_act] - tgt_cells[m_act]).square().mean() / var_a).detach()
                    stats["rel_rev_r2_act"] = (1.0 - (pred_rev[m_act] - tgt_cells[m_act]).square().mean() / var_a).detach()
                else:
                    z0 = z_fg.new_zeros(())
                    for k in (
                        "rel_gain_vs_j_act", "rel_gain_vs_l_act", "rel_gain_vs_rand_act",
                        "rel_gain_vs_rev_act", "rel_r2_act", "rel_j_r2_act", "rel_rand_r2_act", "rel_rev_r2_act",
                    ):
                        stats[k] = z0

        return loss_rel, stats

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
        w_diff: float = 0.0,
        w_rel: float = 0.0,
        update_diff_ema: bool = True,
        return_diff_buckets: bool = False,
        compute_rel_controls: bool = True,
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

        # 1. D3 LAM loss (retained intact)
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
        raw_diff = zero
        weighted_diff = zero
        raw_rel = zero
        weighted_rel = zero

        reu_stats: Dict[str, torch.Tensor] = {
            "reuse_soft": zero,
            "reuse_top1": zero,
            "reuse_null": zero,
            "reuse_gain_over_null": zero,
            "reuse_soft_r2": zero,
            "same_task_w_frac": zero,
            "same_task_top1_frac": zero,
        }
        diff_stats: Dict[str, Any] = {}
        rel_stats: Dict[str, torch.Tensor] = {}

        # Current-block view-aligned foreground pooling (ZERO future leakage!)
        need_views = (self.enable_diff and w_diff > 0.0) or (self.enable_relational and reuse_active and w_rel > 0.0)
        ms_vis: Optional[Dict[str, torch.Tensor]] = None
        z_views: Optional[Dict[str, torch.Tensor]] = None
        if need_views:
            if self.enable_diff and w_diff > 0.0:
                ms_vis = extract_multiscale_visual_targets(clip_curr, clip_fut)
                z_views = pool_zop_views(
                    z_op_local, clip_curr,
                    w_all=ms_vis["w_all"], w_cam0=ms_vis["w_cam0"], w_cam1=ms_vis["w_cam1"],
                )
            else:
                z_views = pool_zop_views(z_op_local, clip_curr)

        # 2. D3 Zero-Order Active-Cell Reuse + Anchor E0 (retained 100% intact!)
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
                )
                weighted_reu = float(w_reuse) * raw_reu

                # 3. Arm B: First-Order Cross-Demo Relation Transport (reusing D3 forward_pred!)
                if self.enable_relational and w_rel > 0.0:
                    assert z_views is not None
                    raw_rel, rel_stats = self.compute_first_order_relation_loss(
                        clip_curr=clip_curr,
                        z_fg=z_views["fg_pool"],
                        z_c0=z_views["cam0"],
                        z_c1=z_views["cam1"],
                        ep_local=ep_local,
                        ctx_cells=ctx_cells,
                        tgt_cells=tgt_cells,
                        cell_local=cell_local,
                        gate_e0=gate,
                        top_idx=top_idx,
                        compute_controls=compute_rel_controls,
                    )
                    weighted_rel = float(w_rel) * raw_rel

            if w_anchor > 0.0:
                raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
                weighted_anc = float(w_anchor) * raw_anc

        # 4. Arm A & Arm B: B^2 Multi-Scale Heteroscedastic Linear Difference Learning
        if self.enable_diff and self.diff_head is not None and w_diff > 0.0:
            assert z_views is not None and ms_vis is not None
            raw_diff, diff_stats = self.diff_head(
                z_views["fg_pool"],
                ms_vis,
                ep_local,
                update_ema=update_diff_ema,
                return_bucket_losses=return_diff_buckets,
            )
            weighted_diff = float(w_diff) * raw_diff

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg

        total_loss = (
            weighted_lam + weighted_reu + weighted_anc + weighted_reg + weighted_diff + weighted_rel
        )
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
            "raw_diff": raw_diff,
            "weighted_diff": weighted_diff,
            "raw_rel": raw_rel,
            "weighted_rel": weighted_rel,
            "lam_stats": lam_stats,
            "reu_stats": reu_stats,
            "diff_stats": diff_stats,
            "rel_stats": rel_stats,
        }
