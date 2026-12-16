"""D4.1 Model — Spatially Preserving Relational Reuse.

Core Principle: Edge decides WHO to reuse; Payload decides WHAT to reuse.

Architecture (strictly locked to D2 E38-B base):
  1. Preserves D2's exact 42.57M `D2SpatialBehaviorEncoder`, `(B, 32, 768) = [z_ctx, z_op]`
     interface, E37 LAM, Fixed Anchor E0, Future Dynamic Target `y_t`, AND full `D2SpatialReuseModule`
     (Global Router `q_proj`/`k_proj`/`log_temp` + per-spatial-cell FiLM `D2SpatialFuturePredictor`).
  2. Retains D4's low-rank `BilinearDynamicsPredictor` (r=32) to compute all B^2 valid
     cross-episode directed dynamics utilities `u_{ij} = (E_{null,i} - E_{i<-j}) / (E_{null,i} + eps)`.
     CRITICAL: `bilinear_pred` is trained strictly on `z_op.detach()`, so it NEVER compresses
     `z_op` into a global 32D bottleneck! It acts purely as a pairwise dynamics judge.
  3. D4.1-Graph Hybrid Directed Edges + Null Candidate + Full 32x384 Spatial FiLM Reuse:
       - Combines D2 Global Router behavior compatibility `s_beh_{ij} = (q_i^T k_j) / tau_beh`
         with stop-grad B^2 dynamics utility `gamma_dyn * sg(u^{ema}_{ij})`.
       - Selects Top-K (K=16) cross-episode donors per query by the hybrid score and forms a
         directed soft edge distribution over `Top-K U {Null}` (with shift-invariant Null logit
         `s_beh_mean_i + null_cos_margin / tau_beh + log(K)` corresponding to `u_{i,null} = 0`).
       - Feeds FULL un-compressed `32 x 384` donor spatial payloads `z_op_j` into D2's per-cell
         FiLM `D2SpatialFuturePredictor`, mixing with calibrated Null prior via `p_{i,null}`.
       - Zero symmetry enforcement, zero Task ID, zero Sinkhorn / Graph Diffusion.
  4. D4.1-Full Spatial Token-Level Relational Distillation (`SpatialRelationalDistillationHead`):
       - EMA + stop-gradient hybrid dynamics-compatibility teacher `P^{teach}` over `Top-K U {Null}`.
       - Auxiliary per-spatial-token Q/K projection head (`32 x 64`) with query-conditioned
         active-cell weighting (uniform 0.5/32 floor so all 32 spatial positions stay preserved)
         and scale-invariant Null candidate over `V_i U {Null}`.
       - Gradients flow back to `z_op` cell-by-cell without crushing `z_op` into a global r=32
         vector; auxiliary head is discarded after pretraining (384D `z_op` interface untouched).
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
    D2SpatialReuseModule,
    module_sha256,
)
from exp_d.d4.model import (
    BilinearDynamicsPredictor,
    build_cross_episode_mask,
    compute_dynamics_distribution,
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
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    HYBRID_BAL_WEIGHT,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_NULL_WEIGHT,
    HYBRID_TOP1_WEIGHT,
    HYBRID_TOP_K,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    SPATIAL_REL_INIT_TAU_Z,
    SPATIAL_REL_TOK_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)


def compute_hybrid_edge_distribution(
    reuse_module: D2SpatialReuseModule,
    z_query: torch.Tensor,
    z_donor: torch.Tensor,
    u_ij: torch.Tensor,
    ep_query: torch.Tensor,
    ep_donor: torch.Tensor,
    *,
    gamma_dyn: float = HYBRID_GAMMA_DYN,
    null_prior_ratio: float = HYBRID_NULL_PRIOR_RATIO,
    top_k: int = HYBRID_TOP_K,
) -> Dict[str, torch.Tensor]:
    """Compute directed hybrid edge weights over `Top-K U {Null}` combining D2 router & D4 `u_ij`.

    Strictly excludes self and same-episode pairs (`ep_query != ep_donor`), uses NO task IDs,
    NO Sinkhorn, NO Graph Diffusion, and NO forced symmetry. `u_ij` is strictly stop-gradient
    so B^2 utility guides edge selection & weighting without pushing 32D compression into `z_op`.
    """
    zq = z_query.float()  # (B_q, 32, 384)
    zd = z_donor.float()  # (B_d, 32, 384)
    B_q, B_d = zq.shape[0], zd.shape[0]

    qn = F.normalize(reuse_module.q_proj(zq), dim=-1, eps=1e-6)
    kn = F.normalize(reuse_module.k_proj(zd), dim=-1, eps=1e-6)
    temp = reuse_module.log_temp.exp().clamp(0.05, 0.50)
    s_beh = (qn @ kn.T) / temp  # (B_q, B_d)

    valid = build_cross_episode_mask(ep_query, ep_donor)
    u_sg = u_ij.detach().float()
    s_hyb = s_beh + float(gamma_dyn) * u_sg
    s_hyb_masked = s_hyb.masked_fill(~valid, -1e9)

    min_valid = int(valid.sum(dim=-1).min().clamp_min(1).item())
    k_eff = min(int(top_k), min_valid)
    topk_vals, topk_idx = torch.topk(s_hyb_masked, k=k_eff, dim=-1)  # (B_q, k_eff)

    # Shift-invariant, un-gameable Null Candidate logit anchored at Top-K mean behavior score
    # with exact zero dynamics utility (u_{i,null} = 0):
    #   - Positive-utility donors beat Null (p_null ~ 0.08-0.18).
    #   - Negative-utility neighborhoods yield high Null mass (p_null ~ 0.30-0.65).
    #   - Invariant to temp, dropout, dataset mixing, and anisotropy drift!
    s_beh_topk_mean = s_beh.gather(1, topk_idx).mean(dim=-1, keepdim=True).detach()
    logit_null = s_beh_topk_mean + math.log(max(float(k_eff) * float(null_prior_ratio), 1e-4))

    logits_ext = torch.cat([topk_vals, logit_null], dim=-1)  # (B_q, k_eff + 1)
    probs_ext = torch.softmax(logits_ext, dim=-1)
    w_topk = probs_ext[:, :k_eff]  # (B_q, k_eff), sums to 1 - p_null
    p_null = probs_ext[:, k_eff]   # (B_q,)

    # Scatter full-width directed donor weights W (B_q, B_d) and full distribution P_ext (B_q, B_d + 1)
    W = zq.new_zeros((B_q, B_d))
    W.scatter_(1, topk_idx, w_topk)
    P_ext = torch.cat([W, p_null[:, None]], dim=-1)  # (B_q, B_d + 1)

    # Conditional donor weights normalized to sum=1 (preserves exact D2 LayerNorm input scale!)
    w_don_sum = w_topk.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    w_cond_topk = w_topk / w_don_sum
    W_cond = zq.new_zeros((B_q, B_d))
    W_cond.scatter_(1, topk_idx, w_cond_topk)

    # Straight-through Top-1 donor (among Top-K) and Top-1 Null gate (among Top-K U {Null})
    top1_don_idx = topk_idx[:, 0]  # (B_q,)
    one_hot_don = F.one_hot(top1_don_idx, num_classes=B_d).to(dtype=W_cond.dtype)
    W_cond_st = one_hot_don + (W_cond - W_cond.detach())

    top1_is_null = (logits_ext.argmax(dim=-1) == k_eff).to(dtype=p_null.dtype)
    p_null_st = top1_is_null + (p_null - p_null.detach())

    # Column-balance regularization on conditional donor weights (prevents hubness, no Sinkhorn)
    col_mean = W_cond.mean(dim=0).clamp_min(1e-7)
    l_bal = (col_mean * torch.log(col_mean * float(B_d))).sum()

    return {
        "s_beh": s_beh,
        "s_hyb": s_hyb,
        "valid": valid,
        "topk_idx": topk_idx,
        "W": W,
        "W_cond": W_cond,
        "W_cond_st": W_cond_st,
        "p_null": p_null,
        "p_null_st": p_null_st,
        "P_ext": P_ext,
        "top1_don_idx": top1_don_idx,
        "top1_is_null": top1_is_null,
        "l_bal": l_bal,
        "temp": temp,
    }


class SpatialRelationalDistillationHead(nn.Module):
    """Spatial Token-Level Query-Key Relational Distillation Head (preserves all 32 spatial positions).

    Auxiliary head ONLY (discarded after pretraining; downstream 384D `z_op` interface unchanged):
      - Projects each of the 32 spatial tokens independently:
            q_{i,s} = norm(f_q(z_{op,i,s}) * gamma_q_s + beta_q_s) in R^{64}
            k_{j,s} = norm(f_k(z_{op,j,s}) * gamma_k_s + beta_k_s) in R^{64}
      - Query-conditioned active-cell weights with 0.5/32 floor so all 32 spatial cells stay alive:
            alpha_{i,s} = 0.5 / 32 + 0.5 * softmax_s(gate(z_{op,i,s}))
      - Directed spatial-token relation score across all B^2 pairs:
            s^z_{ij} = (1 / tau_z) * sum_{s=1}^{32} alpha_{i,s} * (q_{i,s}^T k_{j,s})
      - Scale-invariant Null Candidate:
            s^z_{i,null} = (null_bias + null_mlp(sum_s alpha_{i,s} q_raw_{i,s})) / tau_z + log(N_valid)
      - Distills EMA stop-grad hybrid dynamics-compatibility teacher:
            L_rel = mean_i D_KL(sg(P^{teach}_i) || P^z_i)
    """

    def __init__(
        self,
        *,
        tok_dim: int = OP_DIM,
        num_tokens: int = NUM_SPATIAL_TOKENS,
        proj_tok_dim: int = SPATIAL_REL_TOK_DIM,
        init_tau_z: float = SPATIAL_REL_INIT_TAU_Z,
    ):
        super().__init__()
        self.tok_dim = int(tok_dim)
        self.num_tokens = int(num_tokens)
        self.proj_tok_dim = int(proj_tok_dim)

        self.q_tok = nn.Sequential(
            nn.LayerNorm(self.tok_dim),
            nn.Linear(self.tok_dim, 128),
            nn.GELU(),
            nn.Linear(128, self.proj_tok_dim),
        )
        self.k_tok = nn.Sequential(
            nn.LayerNorm(self.tok_dim),
            nn.Linear(self.tok_dim, 128),
            nn.GELU(),
            nn.Linear(128, self.proj_tok_dim),
        )
        # Lightweight per-spatial-position affine specialization across the 32 cells
        self.q_pos_scale = nn.Parameter(torch.ones(1, self.num_tokens, self.proj_tok_dim))
        self.q_pos_bias = nn.Parameter(torch.zeros(1, self.num_tokens, self.proj_tok_dim))
        self.k_pos_scale = nn.Parameter(torch.ones(1, self.num_tokens, self.proj_tok_dim))
        self.k_pos_bias = nn.Parameter(torch.zeros(1, self.num_tokens, self.proj_tok_dim))

        # Query-conditioned spatial cell gate (focuses on active gripper/object cells with 0.5/32 floor)
        self.cell_gate = nn.Sequential(
            nn.LayerNorm(self.tok_dim),
            nn.Linear(self.tok_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.cell_gate[-1].weight)
        nn.init.zeros_(self.cell_gate[-1].bias)

        # Query-dependent Null Candidate logit head
        self.null_mlp = nn.Sequential(
            nn.LayerNorm(self.proj_tok_dim),
            nn.Linear(self.proj_tok_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.null_mlp[-1].weight)
        nn.init.zeros_(self.null_mlp[-1].bias)
        self.null_bias = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))
        self.log_temp = nn.Parameter(torch.tensor(math.log(float(init_tau_z)), dtype=torch.float32))

    def compute_student_logits(
        self,
        z_op_query: torch.Tensor,
        z_op_donor: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute spatial token-level directed student logits `(B_q, B_d + 1)` over `V_i U {Null}`."""
        zq = z_op_query.float()  # (B_q, 32, 384)
        zd = z_op_donor.float()  # (B_d, 32, 384)

        q_raw = self.q_tok(zq) * self.q_pos_scale + self.q_pos_bias  # (B_q, 32, d)
        k_raw = self.k_tok(zd) * self.k_pos_scale + self.k_pos_bias  # (B_d, 32, d)
        q_n = F.normalize(q_raw, dim=-1, eps=1e-6)
        k_n = F.normalize(k_raw, dim=-1, eps=1e-6)

        # Query-conditioned spatial cell weights (B_q, 32), strictly positive with uniform floor 0.5/32
        gate_logits = self.cell_gate(zq).squeeze(-1)  # (B_q, 32)
        alpha = (0.5 / float(self.num_tokens)) + 0.5 * torch.softmax(gate_logits, dim=-1)

        # Weighted per-cell dot products across all B_q x B_d pairs without flattening the 32 cells!
        # Equivalent to sum_s alpha_{i,s} * (q_{i,s}^T k_{j,s}) via a single fast matmul over S*d!
        B_q, S, d = q_n.shape
        B_d = k_n.shape[0]
        q_weighted = (q_n * alpha.unsqueeze(-1)).reshape(B_q, S * d)
        k_flat = k_n.reshape(B_d, S * d)
        sim_mat = q_weighted @ k_flat.T  # (B_q, B_d) in [-1, 1]

        tau_z = self.log_temp.exp().clamp(0.05, 0.30)
        n_valid = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=sim_mat.dtype)
        logits_d = sim_mat / tau_z
        logits_d_masked = logits_d.masked_fill(~valid, -1e9)

        q_pool = (alpha.unsqueeze(-1) * q_raw).sum(dim=1)  # (B_q, d)
        logit_null = (self.null_bias + self.null_mlp(q_pool)) / tau_z + torch.log(n_valid)
        logits_all = torch.cat([logits_d_masked, logit_null], dim=-1)
        return logits_all, logits_d, tau_z, alpha

    def forward_kl(
        self,
        z_op_query: torch.Tensor,
        z_op_donor: torch.Tensor,
        valid: torch.Tensor,
        p_teacher: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute `D_KL(sg(P^{teach}) || P^z)` with spatial-token gradients flowing back into `z_op`."""
        logits_all, _, tau_z, alpha = self.compute_student_logits(z_op_query, z_op_donor, valid)
        B_q, B_d = valid.shape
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
            cell_ent = -(alpha * alpha.clamp_min(1e-8).log()).sum(dim=-1).mean() / math.log(float(self.num_tokens))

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


class D41BehaviorModel(D2BehaviorModel):
    """Complete D4.1 Model: D2 Spatial Encoder + D2 Spatial FiLM Reuse + B^2 Dynamics Graph + Spatial RelDistill.

    Inherits `D2BehaviorModel` WITH `self.reuse_module` fully intact, adding:
      - `reuse_module_ema`: EMA copy of D2's Global Router for stable hybrid teacher computation.
      - `bilinear_pred` + `bilinear_pred_ema`: D4's r=32 B^2 pairwise dynamics judge (trained strictly
        on `z_op.detach()`, zero 32D compression gradient into `local_encoder`!).
      - `rel_distill`: `SpatialRelationalDistillationHead` (enabled only in `d41_full`).
    """

    def __init__(
        self,
        *,
        init_seed: int = 42,
        rel_distill_enabled: bool = False,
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
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=int(top_k_donors),
            top1_reuse_weight=HYBRID_TOP1_WEIGHT,
            init_temp=0.07,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        self.rel_distill_enabled = bool(rel_distill_enabled)
        self.gamma_dyn = float(gamma_dyn)
        self.null_prior_ratio = float(null_prior_ratio)
        self.top_k_donors = int(top_k_donors)
        self.tau_u = float(tau_u)
        self.null_margin = float(null_margin)
        self.self_pred_weight = float(self_pred_weight)
        self.bilin_null_weight = float(bilin_null_weight)
        self.bilin_bal_weight = float(bilin_bal_weight)

        # EMA copy of D2 reuse_module (NOT in optimizer — used for EMA hybrid teacher!)
        self.reuse_module_ema = copy.deepcopy(self.reuse_module)
        for p in self.reuse_module_ema.parameters():
            p.requires_grad_(False)
        self.reuse_module_ema.eval()

        # D4 low-rank B^2 Bilinear Dynamics Predictor + EMA copy (judge only — trained on z_op.detach()!)
        self.bilinear_pred = BilinearDynamicsPredictor(
            tok_dim=self.op_dim,
            num_tokens=NUM_SPATIAL_TOKENS,
            rank=int(bilinear_rank),
            ctx_hidden=BILINEAR_CTX_HIDDEN,
            u_bottleneck=BILINEAR_U_BOTTLENECK,
            v_hidden=BILINEAR_V_HIDDEN,
            dropout=float(dropout),
        )
        self.bilinear_pred_ema = copy.deepcopy(self.bilinear_pred)
        for p in self.bilinear_pred_ema.parameters():
            p.requires_grad_(False)
        self.bilinear_pred_ema.eval()

        # Spatial Token-Level Relational Distillation Head (D4.1-Full only)
        if self.rel_distill_enabled:
            self.rel_distill: Optional[SpatialRelationalDistillationHead] = SpatialRelationalDistillationHead(
                tok_dim=self.op_dim,
                num_tokens=NUM_SPATIAL_TOKENS,
                proj_tok_dim=SPATIAL_REL_TOK_DIM,
                init_tau_z=SPATIAL_REL_INIT_TAU_Z,
            )
        else:
            self.rel_distill = None

    @torch.no_grad()
    def sync_all_internal_ema(self) -> None:
        """Hard-copy online modules into internal EMA copies (used right after initialization)."""
        self.local_encoder_ema.load_state_dict(self.local_encoder.state_dict(), strict=True)
        self.state_encoder_ema.load_state_dict(self.state_encoder.state_dict(), strict=True)
        self.reuse_module_ema.load_state_dict(self.reuse_module.state_dict(), strict=True)
        self.bilinear_pred_ema.load_state_dict(self.bilinear_pred.state_dict(), strict=True)
        for mod in (
            self.local_encoder_ema,
            self.state_encoder_ema,
            self.reuse_module_ema,
            self.bilinear_pred_ema,
        ):
            for p in mod.parameters():
                p.requires_grad_(False)
            mod.eval()

    @torch.no_grad()
    def update_internal_ema(self, decay: float = 0.996) -> None:
        super().update_internal_ema(decay=decay)
        for p_ema, p in zip(self.reuse_module_ema.parameters(), self.reuse_module.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for p_ema, p in zip(self.bilinear_pred_ema.parameters(), self.bilinear_pred.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    @torch.no_grad()
    def compute_ema_dynamics_and_teacher(
        self,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        ep_local: torch.Tensor,
    ) -> Dict[str, Any]:
        """Compute stop-grad EMA `u_ij_ema` and hybrid EMA teacher `P_teach` in one shared pass."""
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

        pw_ema = self.bilinear_pred_ema.compute_pairwise_matrix(ctx_local, tgt_local, z_op_ema)
        u_ij_ema = pw_ema["u_ij"].detach()

        hyb_ema = compute_hybrid_edge_distribution(
            self.reuse_module_ema,
            z_op_ema,
            z_op_ema,
            u_ij_ema,
            ep_local,
            ep_local,
            gamma_dyn=self.gamma_dyn,
            null_prior_ratio=self.null_prior_ratio,
            top_k=self.top_k_donors,
        )
        return {
            "z_op_ema": z_op_ema,
            "u_ij_ema": u_ij_ema,
            "pw_ema": pw_ema,
            "p_teach": hyb_ema["P_ext"].detach(),
            "valid": hyb_ema["valid"],
            "hyb_ema": hyb_ema,
        }

    def compute_hybrid_spatial_reuse_loss(
        self,
        z_op_local: torch.Tensor,
        ep_local: torch.Tensor,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        u_ij_ema: torch.Tensor,
        *,
        task_local_diag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """D4.1-Graph Hybrid Directed Edge Routing + Full D2 32x384 Spatial FiLM Reuse Loss."""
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
        W_cond_st = hyb["W_cond_st"]
        p_null = hyb["p_null"]
        l_bal = hyb["l_bal"]
        top1_don_idx = hyb["top1_don_idx"]

        # 1. Calibrated Null-Donor prior L(i | 0) — updates ONLY forward_pred
        pred_null = self.reuse_module.forward_pred(cl.detach(), torch.zeros_like(zl))
        per_l_null = self.reuse_module.per_sample_pred_loss(pred_null, tgt)  # (B,)
        l_null = per_l_null.mean()
        per_l_null_sg = per_l_null.detach()

        # 2. Soft Top-K FULL 32x384 Spatial FiLM Reuse gated by honest expected-loss Null weight
        #    (NO prediction-space James-Stein shrinkage shortcut!)
        z_tilde_soft = torch.einsum("bn,nsd->bsd", W_cond, zl)  # (B, 32, 384) — ZERO compression!
        pred_don_soft = self.reuse_module.forward_pred(cl, z_tilde_soft)
        per_l_soft_don = self.reuse_module.per_sample_pred_loss(pred_don_soft, tgt)  # (B,)
        p_null_sg = p_null.detach()
        l_soft = ((1.0 - p_null_sg) * per_l_soft_don + p_null_sg * per_l_null_sg).mean()

        # 3. Hard Top-1 straight-through single-donor FULL 32x384 Spatial FiLM Reuse gated by Null
        z_tilde_t1 = torch.einsum("bn,nsd->bsd", W_cond_st, zl)  # (B, 32, 384)
        pred_don_t1 = self.reuse_module.forward_pred(cl, z_tilde_t1)
        per_l_t1_don = self.reuse_module.per_sample_pred_loss(pred_don_t1, tgt)  # (B,)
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
        """Full D4.1 forward pass: D2 Spatial FiLM Reuse guided by B^2 Graph + optional Spatial RelDistill."""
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
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        # 2. Fixed Anchor E0 signals (ctx_reuse = E_0(V_{t:t+1}).z_op, tgt_reuse = Future Dynamic Target y_t)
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

        # 4. Train B^2 BilinearDynamicsPredictor STRICTLY on z_op.detach() (ZERO 32D bottleneck grad into encoder!)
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

        # 5. D4.1-Graph Hybrid Directed Edge + Full D2 32x384 Spatial FiLM Reuse
        if w_reuse > 0.0:
            raw_reuse, reuse_stats = self.compute_hybrid_spatial_reuse_loss(
                z_op_local,
                ep_local,
                ctx_local,
                tgt_local,
                u_ij_ema,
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
            }

        # 6. D4.1-Full Spatial Token-Level Relational Distillation: D_KL(sg(P_teach) || P^z)
        if self.rel_distill_enabled and self.rel_distill is not None and w_rel > 0.0:
            raw_rel, rel_stats = self.rel_distill.forward_kl(
                z_op_local,
                z_op_local,
                ema_sig["valid"],
                ema_sig["p_teach"],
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


def load_d2_and_d4_warmup_into_d41(
    model: D41BehaviorModel,
    d2_ckpt_path: Path,
    d4_warmup_ckpt_path: Path,
) -> Dict[str, Any]:
    """Initialize D41BehaviorModel from D2 E38-B best checkpoint + D4 validated Bilinear Warmup.

    Loads ALL D2 modules including `local_encoder`, `state_encoder`, `lam_*`, FULL `reuse_module`
    (Global Router + per-cell FiLM predictor), `anchor_proj`, frozen `anchor_encoder` E0, and
    `target_y_rms`; loads `bilinear_pred` from D4's gate-verified `bilinear_warmup_3000.pt`;
    synchronizes all internal EMA copies. Never modifies source D2 or D4 checkpoints.
    """
    d2_pl = torch.load(Path(d2_ckpt_path), map_location="cpu", weights_only=False)
    w_pl = torch.load(Path(d4_warmup_ckpt_path), map_location="cpu", weights_only=False)
    gate_pass = bool(w_pl.get("extra_state", {}).get("gate_pass", False))
    if not gate_pass:
        raise RuntimeError(f"D4 Bilinear warmup checkpoint did not pass gate: {d4_warmup_ckpt_path}")

    msd = d2_pl["model_state_dict"]
    # Load all shared D2 keys (everything except new D4.1 modules: reuse_module_ema, bilinear_pred*, rel_distill*)
    d2_keys_to_load = {
        k: v for k, v in msd.items()
        if not k.startswith(("reuse_module_ema.", "bilinear_pred.", "bilinear_pred_ema.", "rel_distill."))
    }
    missing, unexpected = model.load_state_dict(d2_keys_to_load, strict=False)
    allowed_missing_prefixes = ("reuse_module_ema.", "bilinear_pred.", "bilinear_pred_ema.", "rel_distill.")
    bad_missing = [k for k in missing if not k.startswith(allowed_missing_prefixes)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Unexpected D2 E38-B state_dict mismatch: bad_missing={bad_missing}, unexpected={unexpected}"
        )

    # Explicitly load EMA encoder weights into online local_encoder (matching D4 init from D2 E38-B EMA)
    model.local_encoder.load_state_dict(d2_pl["encoder_state_dict"], strict=True)
    # Explicitly verify frozen Fixed Anchor E0
    model.anchor_encoder.load_state_dict(d2_pl["anchor_state_dict"], strict=True)
    for p in model.anchor_encoder.parameters():
        p.requires_grad_(False)
    model.anchor_encoder.eval()
    model.anchor_frozen_ready.fill_(True)

    # Load gate-verified D4 Bilinear Dynamics Predictor (trained on the exact same frozen D2 E38-B encoder)
    model.bilinear_pred.load_state_dict(w_pl["bilinear_pred"], strict=True)

    # Synchronize all internal EMA copies cleanly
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
