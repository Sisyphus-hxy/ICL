"""D4.4 Model — Relational Cross-Demo Reuse (Arm A & Arm B).

Strictly locked to D2 / D4.1-Full / D4.3-Unified base:
  - Identical 42,573,312-param `D2SpatialBehaviorEncoder` (`32 x 768 = [z_ctx (384D), z_op (384D)]`).
  - Identical `D2SpatialReuseModule` (`q_proj`, `k_proj`, `log_temp`, `D2SpatialFuturePredictor`).
  - Identical E37 LAM, Fixed Anchor `E0` (`sha=7da3f4dfc0de06bb`), `BilinearDynamicsPredictor` (r=32,
    trained strictly on `z_op.detach()`), `SpatialRelationalDistillationHead`, and D4.3-Unified
    Top-3 sparse intra-camera correspondence.
  - Pure video self-supervised pretraining: ZERO actions, ZERO task labels, ZERO Oracle signals.
  - ALL new D4.4 modules are auxiliary pretraining modules ONLY and discarded upon encoder export:
      * Arm A (`RelationRepresentationHead`, ~0.06M params):
          Projects full 384D per-cell `z_op` (no dimension slicing, no direct cosine push/pull on
          full `z_op`) into a 48D relation subspace `r_op`, predicting the 20D E(2) direction-invariant
          local relative geometric change targets from frozen `clip_curr` (`diff_soft_corr`), plus
          soft cross-episode relational distribution alignment strictly inside the 48D `r_op` subspace.
      * Arm B (`LowRankRelationPayloadAdapter`, ~0.04M params):
          On top of Arm A, adapts each remapped donor payload `z_tilde_{j->i}` using Donor's remapped
          relation `r_tilde_{j->i}` and strictly STATIC frame-0 local visual geometry (`clip_curr[:, 0]`
          ONLY) via a zero-bypass rank-r linear residual operator:
              z_hat = z_tilde + 0.5 * tanh(alpha_gate) * W_up(M(cond) @ (W_down @ z_tilde))
          Guarantees:
            (1) Exact identity init (`alpha_gate = 0` -> `z_hat == z_tilde` bit-for-bit at step 0);
            (2) Exact zero-bypass / Null invariance (`z_tilde == 0` -> `z_hat == 0` identically);
            (3) Zero Query dynamic leakage (static frame-0 geometry is invariant to `clip_curr[:, 1:]`);
            (4) Trains on BOTH Hybrid Top-K donors AND relation-matched cross-demo donors (which
                naturally include orthogonal/opposite-direction pairs) so direction-conflicting
                neighbors are converted into useful donors rather than filtered out.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_d.d2.model import module_sha256

from exp_d.d4.model import build_cross_episode_mask
from exp_d.d4_1.model import compute_hybrid_edge_distribution
from exp_d.d4_3.correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    extract_frozen_dino_cell_descriptors,
    remap_donor_payloads_topk,
    summarize_correspondence_stats,
)
from exp_d.d4_3.model import D43BehaviorModel

from . import (
    BILINEAR_BAL_WEIGHT,
    BILINEAR_NULL_MARGIN,
    BILINEAR_NULL_WEIGHT,
    BILINEAR_RANK,
    BILINEAR_SELF_PRED_WEIGHT,
    BILINEAR_TAU_U,
    D44_ADAPTER_DROPOUT,
    D44_ADAPTER_PASSTHROUGH_PROB,
    D44_ADAPTER_RANK,
    D44_CORR_DETREND_ALPHA,
    D44_CORR_NULL_SIM,
    D44_CORR_SPATIAL_PRIOR,
    D44_CORR_TEMP,
    D44_CORR_TOP_M,
    D44_REL_SUBSPACE_DIM,
    DINO_DIM,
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
    OP_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)
from .rel_geom import (
    REL_TARGET_DIM,
    STATIC_GEOM_DIM,
    extract_local_relative_geom_targets,
    extract_static_frame0_geometry,
)


class RelationRepresentationHead(nn.Module):
    """Lightweight discardable head projecting full 384D `z_op` into a 48D relation subspace.

    - Takes FULL `(B, 32, 384)` `z_op` (does NOT slice dimensions of `z_op`).
    - Predicts 20D E(2) direction-invariant per-cell local relative geometric change targets.
    - Performs soft cross-episode relational distribution alignment STRICTLY inside the 48D
      projected subspace `r_op` (never applies direct cosine push/pull on full 384D `z_op`).
    - Maintains running EMA normalization statistics for the 20D geometric targets and frame-0
      DINO cell mean so evaluation works identically at any batch size.
    """

    def __init__(
        self,
        *,
        op_dim: int = OP_DIM,
        rel_dim: int = D44_REL_SUBSPACE_DIM,
        target_dim: int = REL_TARGET_DIM,
        hidden_dim: int = 128,
        tau_geom: float = 0.12,
        tau_rel: float = 0.12,
        align_weight: float = 0.25,
    ):
        super().__init__()
        self.op_dim = int(op_dim)
        self.rel_dim = int(rel_dim)
        self.target_dim = int(target_dim)
        self.tau_geom = float(tau_geom)
        self.tau_rel = float(tau_rel)
        self.align_weight = float(align_weight)

        self.proj = nn.Sequential(
            nn.LayerNorm(self.op_dim),
            nn.Linear(self.op_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.rel_dim),
        )
        self.pred_head = nn.Sequential(
            nn.LayerNorm(self.rel_dim),
            nn.GELU(),
            nn.Linear(self.rel_dim, self.target_dim),
        )
        # Running EMA target standardization stats (non-trainable buffers)
        self.register_buffer("tgt_mean", torch.zeros(1, 1, 1, self.target_dim, dtype=torch.float32))
        self.register_buffer("tgt_var", torch.ones(1, 1, 1, self.target_dim, dtype=torch.float32))
        self.register_buffer("tgt_stats_init", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("cell_mean_ema", torch.zeros(NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM, dtype=torch.float32))
        self.register_buffer("cell_mean_init", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def update_dino_cell_mean(self, clip_curr: torch.Tensor, momentum: float = 0.05) -> torch.Tensor:
        """Update pure-video running EMA of frame-0 DINO patch mean `(2, 16, 768)`."""
        if self.training and clip_curr.shape[0] >= 8:
            batch_mu = clip_curr[:, 0].detach().float().mean(dim=0)  # (2, 16, 768)
            if not bool(self.cell_mean_init.item()):
                self.cell_mean_ema.copy_(batch_mu)
                self.cell_mean_init.fill_(True)
            else:
                self.cell_mean_ema.mul_(1.0 - momentum).add_(batch_mu, alpha=momentum)
        return self.cell_mean_ema if bool(self.cell_mean_init.item()) else clip_curr[:, 0].detach().float().mean(dim=0)

    @torch.no_grad()
    def _standardize_targets(self, targets: torch.Tensor, momentum: float = 0.05) -> torch.Tensor:
        """Standardize `(B, 2, 16, 20)` geometric targets to zero-mean unit-std per dim."""
        if self.training and targets.shape[0] >= 8:
            b_mean = targets.mean(dim=(0, 1, 2), keepdim=True)
            b_var = targets.var(dim=(0, 1, 2), unbiased=False, keepdim=True).clamp_min(1e-4)
            if not bool(self.tgt_stats_init.item()):
                self.tgt_mean.copy_(b_mean)
                self.tgt_var.copy_(b_var)
                self.tgt_stats_init.fill_(True)
            else:
                self.tgt_mean.mul_(1.0 - momentum).add_(b_mean, alpha=momentum)
                self.tgt_var.mul_(1.0 - momentum).add_(b_var, alpha=momentum)
        std = self.tgt_var.sqrt().clamp_min(0.05)
        return ((targets - self.tgt_mean) / std).clamp(-5.0, 5.0)

    def encode_relation(self, z_op: torch.Tensor) -> torch.Tensor:
        """Project `(B, 32, 384)` `z_op` into `(B, 32, rel_dim)` relation subspace."""
        return self.proj(z_op.float())

    def forward_loss(
        self,
        z_op: torch.Tensor,
        geom_targets: torch.Tensor,
        cell_weight: torch.Tensor,
        ep_local: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute Arm A relation prediction + subspace alignment loss.

        Args:
            z_op        : `(B, 32, 384)` online behavior tokens.
            geom_targets: `(B, 2, 16, 20)` stop-grad E(2) invariant local relative geometry targets.
            cell_weight : `(B, 2, 16)` stop-grad active/reliability cell weights.
            ep_local    : `(B,)` episode IDs (strict cross-episode mask for alignment).

        Returns:
            `(loss, r_op (B, 32, rel_dim), stats_dict)`.
        """
        B = z_op.shape[0]
        r_op = self.encode_relation(z_op)  # (B, 32, rel_dim)
        pred = self.pred_head(r_op).reshape(B, NUM_CAMERAS, NUM_PATCHES_4X4, self.target_dim)

        tgt_std = self._standardize_targets(geom_targets.detach().float())
        w = cell_weight.detach().float()  # (B, 2, 16)

        # 1. Per-cell local relative geometry prediction loss (SmoothL1 / Huber)
        per_cell_err = F.smooth_l1_loss(pred, tgt_std, reduction="none", beta=1.0).mean(dim=-1)  # (B, 2, 16)
        l_pred = (w * per_cell_err).sum() / w.sum().clamp_min(1e-6)

        # 2. Soft cross-episode alignment STRICTLY in the 48D relation subspace r_op
        # Pool active-weighted per-camera summaries (preserves agentview vs wrist distinction,
        # invariant to absolute tabletop grid position!)
        w_norm = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # (B, 2, 16)
        r_cam = r_op.reshape(B, NUM_CAMERAS, NUM_PATCHES_4X4, self.rel_dim)
        r_pool = torch.einsum("bcs,bcsd->bcd", w_norm, r_cam).reshape(B, NUM_CAMERAS * self.rel_dim)
        r_pool_n = F.normalize(r_pool, dim=-1, eps=1e-6)

        with torch.no_grad():
            g_pool = torch.einsum("bcs,bcsd->bcd", w_norm, tgt_std).reshape(B, NUM_CAMERAS * self.target_dim)
            g_pool_n = F.normalize(g_pool, dim=-1, eps=1e-6)
            valid = build_cross_episode_mask(ep_local, ep_local)
            sim_g = (g_pool_n @ g_pool_n.T).masked_fill(~valid, -1e9)
            p_geom = F.softmax(sim_g / self.tau_geom, dim=-1)

        # Student similarity inside 48D relation subspace (stop-grad on keys for stability)
        sim_r = (r_pool_n @ r_pool_n.detach().T).masked_fill(~valid, -1e9)
        log_p_r = F.log_softmax(sim_r / self.tau_rel, dim=-1)
        nz = valid & (p_geom > 1e-12)
        log_p_g = torch.where(nz, p_geom.clamp_min(1e-12).log(), torch.zeros_like(p_geom))
        l_align = torch.where(nz, p_geom * (log_p_g - log_p_r), torch.zeros_like(p_geom)).sum(dim=-1).mean()

        total = l_pred + self.align_weight * l_align

        with torch.no_grad():
            pred_mse = (pred - tgt_std).square().mean()
            tgt_var = (tgt_std - tgt_std.mean(dim=(0, 1, 2), keepdim=True)).square().mean().clamp_min(1e-6)
            rel_r2 = 1.0 - pred_mse / tgt_var
            # Top-1 agreement between geometry-induced relation neighbor and r_op neighbor
            t1_g = sim_g.argmax(dim=-1)
            t1_r = sim_r.argmax(dim=-1)
            align_t1 = (t1_g == t1_r).float().mean()
            # Effective rank monitor inside 48D relation subspace
            rc = r_pool - r_pool.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(rc.float())
            p_sv = (sv.square() / sv.square().sum().clamp_min(1e-12)).clamp_min(1e-12)
            r_erank = torch.exp(-(p_sv * p_sv.log()).sum())

        stats = {
            "rel_geom_total": total.detach(),
            "rel_geom_pred": l_pred.detach(),
            "rel_geom_align": l_align.detach(),
            "rel_geom_r2": rel_r2.detach(),
            "rel_geom_t1_agree": align_t1.detach(),
            "rel_subspace_erank": r_erank.detach(),
        }
        return total, r_op, stats


class LowRankRelationPayloadAdapter(nn.Module):
    """Lightweight low-rank near-identity conditional donor payload adapter (Arm B ONLY, discarded after pretraining).

    Transforms remapped donor payload `z_tilde (..., 384)` into `z_hat (..., 384)` conditioned on:
      - Donor's remapped relation representation `r_tilde (..., 48)` (from `RelationRepresentationHead`),
      - Query's strictly STATIC frame-0 visual geometry `g_q0 (..., 21)` (`clip_curr[:, 0]` ONLY),
      - Donor's remapped strictly STATIC frame-0 visual geometry `g_d0 (..., 21)`.

    Mathematical guarantees:
      1. Exact identity init: `alpha_gate` initialized to 0.0 -> `z_hat == z_tilde` bit-for-bit at step 0.
      2. Exact zero-bypass / Null invariance: `W_down` and `W_up` have `bias=False`, so whenever
         `z_tilde == 0` (Null donor), `W_down(z_tilde) == 0` -> `z_hat == 0` identically! Query static
         info can NEVER inject an additive prediction bypassing Donor.
      3. Full rank-r linear operator `M(cond) in R^{r x r}` can rotate/reflect the 3D motion-direction
         subspace inside `z_op` while leaving the orthogonal `384 - r` dimensions strictly untouched.
    """

    def __init__(
        self,
        *,
        op_dim: int = OP_DIM,
        rel_dim: int = D44_REL_SUBSPACE_DIM,
        static_dim: int = STATIC_GEOM_DIM,
        rank: int = D44_ADAPTER_RANK,
        cond_hidden: int = 64,
        dropout: float = D44_ADAPTER_DROPOUT,
    ):
        super().__init__()
        self.op_dim = int(op_dim)
        self.rel_dim = int(rel_dim)
        self.static_dim = int(static_dim)
        self.rank = int(rank)

        # Strictly linear NO-BIAS low-rank projections (exact zero-bypass when z_tilde == 0!)
        self.w_down = nn.Linear(self.op_dim, self.rank, bias=False)
        self.w_up = nn.Linear(self.rank, self.op_dim, bias=False)
        nn.init.orthogonal_(self.w_down.weight, gain=0.5)
        nn.init.orthogonal_(self.w_up.weight, gain=0.5)

        self.r_norm = nn.LayerNorm(self.rel_dim)
        cond_in = self.rel_dim + 3 * self.static_dim  # [LN(r_tilde), g_q0, g_d0, g_q0 - g_d0]
        self.cond_net = nn.Sequential(
            nn.LayerNorm(cond_in),
            nn.Linear(cond_in, cond_hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(cond_hidden, cond_hidden),
            nn.GELU(),
            nn.Linear(cond_hidden, self.rank * self.rank),
        )
        nn.init.normal_(self.cond_net[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.cond_net[-1].bias)

        # Exact identity initialization: at alpha_gate = 0, gate = 0 -> z_hat == z_tilde!
        self.alpha_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(
        self,
        z_tilde: torch.Tensor,
        r_tilde: torch.Tensor,
        g_q0: torch.Tensor,
        g_d0: torch.Tensor,
        *,
        bypass_adapter: bool = False,
    ) -> torch.Tensor:
        """Apply zero-bypass low-rank relation-conditioned transformation.

        Args:
            z_tilde: `(..., 384)` remapped donor payload.
            r_tilde: `(..., 48)` remapped donor relation representation.
            g_q0   : `(..., 21)` query static frame-0 geometry.
            g_d0   : `(..., 21)` remapped donor static frame-0 geometry.
        """
        zt = z_tilde.float()
        if bypass_adapter:
            return zt

        u = self.w_down(zt)  # (..., r) — strictly 0 if zt == 0!
        cond_in = torch.cat([self.r_norm(r_tilde.float()), g_q0.float(), g_d0.float(), (g_q0 - g_d0).float()], dim=-1)
        M = torch.tanh(self.cond_net(cond_in)).reshape(*zt.shape[:-1], self.rank, self.rank)  # (..., r, r)
        u_rot = torch.einsum("...ij,...j->...i", M, u)  # (..., r)
        delta_z = self.w_up(u_rot)  # (..., 384)
        gate = 0.75 * torch.tanh(self.alpha_gate)
        return zt + gate * delta_z


class D44BehaviorModel(D43BehaviorModel):
    """D4.4 Behavior Model supporting Arm A (Relation Repr) and Arm B (Relation-Conditioned Reuse)."""

    def __init__(
        self,
        *,
        init_seed: int = 42,
        corr_cfg: Optional[CorrespondenceConfig] = None,
        rel_distill_enabled: bool = True,
        correspondence_in_rel_distill: bool = True,
        enable_relation_head: bool = True,
        enable_relation_adapter: bool = False,
        rel_subspace_dim: int = D44_REL_SUBSPACE_DIM,
        adapter_rank: int = D44_ADAPTER_RANK,
        adapter_passthrough_prob: float = D44_ADAPTER_PASSTHROUGH_PROB,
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
        if corr_cfg is None:
            corr_cfg = CorrespondenceConfig(
                mode="dino_role",
                temp=D44_CORR_TEMP,
                null_sim=D44_CORR_NULL_SIM,
                detrend_cell_alpha=D44_CORR_DETREND_ALPHA,
                spatial_prior=D44_CORR_SPATIAL_PRIOR,
                top_m=D44_CORR_TOP_M,
            )
        super().__init__(
            init_seed=init_seed,
            corr_cfg=corr_cfg,
            rel_distill_enabled=rel_distill_enabled,
            correspondence_in_rel_distill=correspondence_in_rel_distill,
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
        self.enable_relation_head = bool(enable_relation_head)
        self.enable_relation_adapter = bool(enable_relation_adapter)
        self.adapter_passthrough_prob = float(adapter_passthrough_prob)

        if self.enable_relation_head:
            self.relation_head: Optional[RelationRepresentationHead] = RelationRepresentationHead(
                op_dim=self.op_dim,
                rel_dim=int(rel_subspace_dim),
                target_dim=REL_TARGET_DIM,
            )
        else:
            self.relation_head = None

        if self.enable_relation_adapter:
            assert self.relation_head is not None, "Arm B requires RelationRepresentationHead from Arm A!"
            self.payload_adapter: Optional[LowRankRelationPayloadAdapter] = LowRankRelationPayloadAdapter(
                op_dim=self.op_dim,
                rel_dim=int(rel_subspace_dim),
                static_dim=STATIC_GEOM_DIM,
                rank=int(adapter_rank),
                dropout=D44_ADAPTER_DROPOUT,
            )
        else:
            self.payload_adapter = None

    def adapt_remapped_donors_topk(
        self,
        z_op_donor: torch.Tensor,
        r_op_donor: Optional[torch.Tensor],
        g_static_query: Optional[torch.Tensor],
        g_static_donor: Optional[torch.Tensor],
        donor_idx: torch.Tensor,
        A: torch.Tensor,
        w_cond_topk: torch.Tensor,
        *,
        use_adapter: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Remap donor payloads per-donor via `A`, optionally adapt via Arm B adapter, then mix Top-K.

        Adapts EACH donor `k in {0..K-1}` BEFORE mixing over `K` so opposite-direction donors are
        individually re-oriented to Query's frame-0 static geometry instead of cancelling out!

        Returns:
            `(z_soft (B_q, 32, 384), z_t1_st (B_q, 32, 384), adapter_delta_rms scalar)`.
        """
        B_q, K = donor_idx.shape
        D = z_op_donor.shape[-1]
        zd = z_op_donor.reshape(-1, NUM_CAMERAS, NUM_PATCHES_4X4, D)  # (B_d, 2, 16, 384)
        zd_topk = zd[donor_idx]  # (B_q, K, 2, 16, 384)
        A_sg = A.detach().to(dtype=zd_topk.dtype)
        z_remapped_k = torch.einsum("bkcst,bkctd->bkcsd", A_sg, zd_topk)  # (B_q, K, 2, 16, 384)

        if use_adapter and (self.payload_adapter is not None):
            assert r_op_donor is not None and g_static_query is not None and g_static_donor is not None
            Dr = r_op_donor.shape[-1]
            rd = r_op_donor.reshape(-1, NUM_CAMERAS, NUM_PATCHES_4X4, Dr)[donor_idx]
            r_remapped_k = torch.einsum("bkcst,bkctd->bkcsd", A_sg, rd)  # (B_q, K, 2, 16, Dr)

            # Strictly static frame-0 geometry (ZERO query dynamic info!)
            gd = g_static_donor.detach().to(dtype=zd_topk.dtype)[donor_idx]  # (B_q, K, 2, 16, 21)
            gd_remapped_k = torch.einsum("bkcst,bkctd->bkcsd", A_sg, gd)
            gq_exp = g_static_query.detach().to(dtype=zd_topk.dtype).unsqueeze(1).expand(-1, K, -1, -1, -1)

            z_adapted_k = self.payload_adapter(z_remapped_k, r_remapped_k, gq_exp, gd_remapped_k)
            with torch.no_grad():
                delta_rms = (z_adapted_k - z_remapped_k).square().mean().sqrt()
        else:
            z_adapted_k = z_remapped_k
            delta_rms = z_op_donor.new_zeros(())

        w_k = w_cond_topk.to(dtype=z_adapted_k.dtype)
        z_soft = torch.einsum("bk,bkcsd->bcsd", w_k, z_adapted_k).reshape(B_q, NUM_SPATIAL_TOKENS, D)
        z_t1_hard = z_adapted_k[:, 0].reshape(B_q, NUM_SPATIAL_TOKENS, D)
        z_t1 = z_t1_hard + (z_soft - z_soft.detach())
        return z_soft, z_t1, delta_rms

    def compute_d44_spatial_reuse_loss(
        self,
        z_op_local: torch.Tensor,
        r_op_local: Optional[torch.Tensor],
        clip_curr: torch.Tensor,
        g_static_0: Optional[torch.Tensor],
        ep_local: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        u_ij_ema: torch.Tensor,
        *,
        desc_curr: Optional[Dict[str, torch.Tensor]] = None,
        cell_weight: Optional[torch.Tensor] = None,
        task_local_diag: Optional[torch.Tensor] = None,
        w_rel_donor_aux: float = 0.20,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """D4.4 Hybrid Edge Routing + Sparse Top-3 Correspondence + Optional Arm B Low-Rank Adaptation."""
        zl = z_op_local.float()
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
        topk_idx = hyb["topk_idx"]
        top1_don_idx = hyb["top1_don_idx"]
        w_cond_topk = W_cond.gather(1, topk_idx)

        # 1. Calibrated Null-Donor prior L(i | 0) — updates ONLY forward_pred
        pred_null = self.reuse_module.forward_pred(cl.detach(), torch.zeros_like(zl))
        per_l_null = self.reuse_module.per_sample_pred_loss(pred_null, tgt)
        l_null = per_l_null.mean()
        per_l_null_sg = per_l_null.detach()

        # 2. Sparse Top-3 intra-camera correspondence A (B, K, 2, 16, 16)
        corr = compute_dino_correspondence_topk(
            clip_curr, clip_curr, topk_idx, self.corr_cfg,
            desc_query=desc_curr, desc_donor=desc_curr,
        )
        A_topk = corr["A"]
        p_null_cell = corr["p_null"]

        # 3. Transport + (Arm B) low-rank relation-conditioned adaptation
        use_adapt = self.enable_relation_adapter and (self.payload_adapter is not None)
        z_tilde_soft, z_tilde_t1, adapt_delta_rms = self.adapt_remapped_donors_topk(
            zl, r_op_local, g_static_0, g_static_0, topk_idx, A_topk, w_cond_topk, use_adapter=use_adapt
        )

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

        # Arm B extra training terms:
        #   (a) Deterministic 15% unadapted pass-through anchor so gains ALSO enter the frozen encoder `z_op`,
        #       preventing the adapter from hoarding all capacity!
        #   (b) Relation-matched cross-demo donor adaptation (`Top-4` in direction-invariant `r_op` subspace):
        #       ensures direction-conflicting (orthogonal/opposite) cross-demo neighbors with matching
        #       operation relation are actively trained to become positive-gain reusable donors!
        l_raw_pass = zl.new_zeros(())
        l_rel_donor = zl.new_zeros(())
        rel_donor_r2 = zl.new_zeros(())
        if use_adapt:
            if self.adapter_passthrough_prob > 0.0:
                z_raw_soft, _ = remap_donor_payloads_topk(zl, topk_idx, A_topk, w_cond_topk)
                pred_raw = self.reuse_module.forward_pred(cl, z_raw_soft)
                per_l_raw = self.reuse_module.per_sample_pred_loss(pred_raw, tgt)
                l_raw_pass = ((1.0 - p_null_sg) * per_l_raw + p_null_sg * per_l_null_sg).mean()
                total = total + float(self.adapter_passthrough_prob) * l_raw_pass

            if w_rel_donor_aux > 0.0 and r_op_local is not None and cell_weight is not None:
                with torch.no_grad():
                    w_n = cell_weight / cell_weight.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                    r_cam = r_op_local.detach().reshape(B, NUM_CAMERAS, NUM_PATCHES_4X4, -1)
                    rp = F.normalize(
                        torch.einsum("bcs,bcsd->bcd", w_n, r_cam).reshape(B, -1), dim=-1, eps=1e-6
                    )
                    valid = build_cross_episode_mask(ep_local, ep_local)
                    sim_rp = (rp @ rp.T).masked_fill(~valid, -1e9)
                    k_rel = min(4, max(int(valid.sum(dim=-1).min().item()), 1))
                    rel_vals, rel_idx = torch.topk(sim_rp, k=k_rel, dim=-1)
                    w_rel_k = F.softmax(rel_vals / 0.12, dim=-1)
                    corr_rel = compute_dino_correspondence_topk(
                        clip_curr, clip_curr, rel_idx, self.corr_cfg,
                        desc_query=desc_curr, desc_donor=desc_curr,
                    )
                z_rel_adapt, _, _ = self.adapt_remapped_donors_topk(
                    zl, r_op_local, g_static_0, g_static_0, rel_idx, corr_rel["A"], w_rel_k, use_adapter=True
                )
                pred_rel_don = self.reuse_module.forward_pred(cl, z_rel_adapt)
                l_rel_donor = self.reuse_module.per_sample_pred_loss(pred_rel_don, tgt).mean()
                total = total + float(w_rel_donor_aux) * l_rel_donor
                with torch.no_grad():
                    tv = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
                    rel_donor_r2 = 1.0 - (pred_rel_don - tgt).square().mean() / tv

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
            adapt_gate = (
                (0.75 * torch.tanh(self.payload_adapter.alpha_gate)).detach()
                if self.payload_adapter is not None
                else zl.new_zeros(())
            )

        stats = {
            "reuse_total": total.detach(),
            "reuse_soft": l_soft.detach(),
            "reuse_top1": l_top1.detach(),
            "reuse_null": l_null.detach(),
            "reuse_bal": l_bal.detach(),
            "reuse_raw_pass": l_raw_pass.detach(),
            "reuse_rel_donor": l_rel_donor.detach(),
            "reuse_rel_donor_r2": rel_donor_r2.detach(),
            "reuse_soft_r2": soft_r2.detach(),
            "reuse_don_r2": don_r2.detach(),
            "reuse_top1_r2": t1_r2.detach(),
            "reuse_null_r2": null_r2.detach(),
            "reuse_gain_over_null": (l_null - l_soft).detach(),
            "adapter_gate": adapt_gate,
            "adapter_delta_rms": adapt_delta_rms.detach(),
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
        w_rel_geom: float = 0.0,
        w_rel_donor_aux: float = 0.20,
        w_anchor: float,
        w_reg: float,
    ) -> Dict[str, Any]:
        """Full D4.4 forward pass (Arm A & Arm B)."""
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr = self.encode_local_behavior(clip_curr, pad_curr)

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        # Frozen stop-grad DINO descriptors (correspondence + Phase-0-verified diff_soft_corr targets + frame-0 static geom)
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

        r_op_local: Optional[torch.Tensor] = None
        cell_weight: Optional[torch.Tensor] = None
        g_static_0: Optional[torch.Tensor] = None

        if self.enable_relation_head and self.relation_head is not None:
            cell_mu = self.relation_head.update_dino_cell_mean(clip_curr)
            rel_geom_out = extract_local_relative_geom_targets(
                clip_curr, method="diff_soft_corr", cell_mean=cell_mu
            )
            cell_weight = rel_geom_out["cell_weight"]
            if self.enable_relation_adapter:
                g_static_0 = extract_static_frame0_geometry(clip_curr, cell_mean=cell_mu)

            if w_rel_geom > 0.0:
                raw_rel_geom, r_op_local, rel_geom_stats = self.relation_head.forward_loss(
                    z_op_local, rel_geom_out["targets"], cell_weight, ep_local
                )
                weighted_rel_geom = float(w_rel_geom) * raw_rel_geom
            else:
                r_op_local = self.relation_head.encode_relation(z_op_local)
                raw_rel_geom = zero
                weighted_rel_geom = zero
                rel_geom_stats = {
                    "rel_geom_total": zero,
                    "rel_geom_pred": zero,
                    "rel_geom_align": zero,
                    "rel_geom_r2": zero,
                    "rel_geom_t1_agree": zero,
                    "rel_subspace_erank": zero,
                }
        else:
            raw_rel_geom = zero
            weighted_rel_geom = zero
            rel_geom_stats = {
                "rel_geom_total": zero,
                "rel_geom_pred": zero,
                "rel_geom_align": zero,
                "rel_geom_r2": zero,
                "rel_geom_t1_agree": zero,
                "rel_subspace_erank": zero,
            }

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

        # 5. D4.4 Sparse Top-3 Spatial Correspondence + (Arm B) Low-Rank Relation-Conditioned Reuse
        if w_reuse > 0.0:
            raw_reuse, reuse_stats = self.compute_d44_spatial_reuse_loss(
                z_op_local,
                r_op_local,
                clip_curr,
                g_static_0,
                ep_local,
                ctx_local,
                tgt_local,
                u_ij_ema,
                desc_curr=desc_curr,
                cell_weight=cell_weight,
                task_local_diag=task_local_diag,
                w_rel_donor_aux=w_rel_donor_aux,
            )
            weighted_reuse = float(w_reuse) * raw_reuse
        else:
            raw_reuse = zero
            weighted_reuse = zero
            reuse_stats = {
                "reuse_soft_r2": zero,
                "reuse_null_r2": zero,
                "reuse_gain_over_null": zero,
                "reuse_rel_donor_r2": zero,
                "adapter_gate": zero,
                "adapter_delta_rms": zero,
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
            + weighted_rel_geom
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
            "raw_rel_geom": raw_rel_geom,
            "weighted_rel_geom": weighted_rel_geom,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "reuse_stats": reuse_stats,
            "bilin_stats": bilin_stats,
            "rel_stats": rel_stats,
            "rel_geom_stats": rel_geom_stats,
        }


def load_d2_and_d4_warmup_into_d44(
    model: D44BehaviorModel,
    d2_ckpt_path: Path,
    d4_warmup_ckpt_path: Path,
) -> Dict[str, Any]:
    """Initialize D44BehaviorModel strictly from D2 E38-B 16K + D4 Bilinear Warmup."""
    d2_pl = torch.load(Path(d2_ckpt_path), map_location="cpu", weights_only=False)
    w_pl = torch.load(Path(d4_warmup_ckpt_path), map_location="cpu", weights_only=False)
    gate_pass = bool(w_pl.get("extra_state", {}).get("gate_pass", False))
    if not gate_pass:
        raise RuntimeError(f"D4 Bilinear warmup checkpoint did not pass gate: {d4_warmup_ckpt_path}")

    allowed_new_prefixes = (
        "reuse_module_ema.",
        "bilinear_pred.",
        "bilinear_pred_ema.",
        "rel_distill.",
        "relation_head.",
        "payload_adapter.",
    )
    msd = d2_pl["model_state_dict"]
    d2_keys_to_load = {k: v for k, v in msd.items() if not k.startswith(allowed_new_prefixes)}
    missing, unexpected = model.load_state_dict(d2_keys_to_load, strict=False)
    bad_missing = [k for k in missing if not k.startswith(allowed_new_prefixes)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Unexpected D2 E38-B state_dict mismatch: bad_missing={bad_missing}, unexpected={unexpected}"
        )

    model.local_encoder.load_state_dict(d2_pl["encoder_state_dict"], strict=True)
    model.anchor_encoder.load_state_dict(d2_pl["anchor_state_dict"], strict=True)
    for p in model.anchor_encoder.parameters():
        p.requires_grad_(False)
    model.anchor_encoder.eval()
    model.anchor_frozen_ready.fill_(True)

    model.bilinear_pred.load_state_dict(w_pl["bilinear_pred"], strict=True)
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
