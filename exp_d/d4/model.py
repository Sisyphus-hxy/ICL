"""D4 Model: Low-Rank B^2 Pairwise Dynamics Graph & Directed Relational Representation Distillation.

Strictly preserves D2's 42.57M `D2SpatialBehaviorEncoder`, `(B, 32, 768) = [z_ctx (384D), z_op (384D)]`
interface, E37 LAM, Fixed Anchor E0, and E38-B Future Dynamic Target `y_t`.

Replaces D2's Top-K similarity router + averaged-donor FiLM predictor with:
  1. `BilinearDynamicsPredictor` (rank r = 32):
       y_hat_{i <- j} = b_i + U_i v_j
       E_{i <- j} = (1 / D) * (||y_i - b_i||^2 - 2 p_i^T v_j + v_j^T G_i v_j)
       where p_i = U_i^T (y_i - b_i), G_i = U_i^T U_i.
       Computed for ALL valid cross-episode pairs (ep_i != ep_j) via pure matrix multiplications
       (NEVER constructs a (B, B, D) tensor, NEVER averages Top-K donors into one vector).
       Directed predictive utility:
         u_{ij} = (E_{null, i} - E_{i <- j}) / (E_{null, i} + eps)
  2. `RelationalDistillationHead` (D4-DynGraph only):
       Teacher: P^{dyn}_i = softmax_{j in V_i U {null}}(u^{ema}_{ij} / tau_u)  (EMA + stop-grad)
       Student: P^z_i     = softmax_{j in V_i U {null}}(q(z_{op, i})^T k(z_{op, j}) / tau_z)
       Loss   : D_KL(sg(P^{dyn}) || P^z)
       Directed, gradients flow back into online encoder `z_op`, auxiliary q/k heads discarded
       after pretraining so downstream 384D `z_op` interface is unchanged.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e37.model import LatentStateDynamicsPredictor
from e5.train import seed_everything
from exp_d.d2.model import (
    D2BehaviorModel,
    D2InternalStateEncoder,
    D2SpatialBehaviorEncoder,
    SpatialTokenProjector,
    make_static_twin_p4x4,
    module_sha256,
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
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINO_DIM,
    ENC_DROPOUT,
    ENC_NUM_HEADS,
    ENC_NUM_ST_LAYERS,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    RELDISTILL_INIT_TAU_Z,
    RELDISTILL_PROJ_DIM,
    STATE_DIM,
    STATIC_ALPHA,
)


def build_cross_episode_mask(
    ep_query: torch.Tensor, ep_donor: torch.Tensor
) -> torch.Tensor:
    """Strictly mask out self and same-episode samples (`ep_i != ep_j`), with NO task-ID mask."""
    valid = ep_query[:, None] != ep_donor[None, :]
    empty = ~valid.any(dim=1)
    if empty.any():
        B_q, B_d = valid.shape
        fallback = torch.ones_like(valid)
        if B_q == B_d:
            fallback = ~torch.eye(B_q, device=valid.device, dtype=torch.bool)
        valid = torch.where(empty[:, None], fallback, valid)
    return valid


def compute_dynamics_distribution(
    u_ij: torch.Tensor,
    valid: torch.Tensor,
    *,
    tau_u: float = BILINEAR_TAU_U,
    null_margin: float = BILINEAR_NULL_MARGIN,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build directed dynamics distribution `P_dyn` over `valid_donors U {Null}`.

    Uses scale-invariant Null logit `null_margin / tau_u + log(N_valid)` so Null competes
    against the mean exponential utility of `N_valid` candidates regardless of batch size B:
      - When no donor exceeds `null_margin`, Null naturally receives majority mass.
      - When genuinely helpful donors (`u_ij >> null_margin`) exist, they dominate `P_dyn`.

    Returns:
        P_dyn: `(B_q, B_d + 1)` distribution (`P_dyn[:, :B_d]` = donors, `P_dyn[:, -1]` = Null).
        W_don: `(B_q, B_d)` donor-only conditional distribution (strictly 0 where `~valid`).
    """
    tau = max(float(tau_u), 1e-4)
    n_valid = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=u_ij.dtype)
    logits_d = (u_ij / tau).masked_fill(~valid, -1e9)
    logit_null = (float(null_margin) / tau) + torch.log(n_valid)
    logits_all = torch.cat([logits_d, logit_null], dim=-1)
    P_dyn = torch.softmax(logits_all, dim=-1)

    # Zero out invalid entries explicitly for numerical hygiene
    valid_ext = torch.cat(
        [valid, torch.ones((valid.shape[0], 1), device=valid.device, dtype=torch.bool)],
        dim=-1,
    )
    P_dyn = P_dyn * valid_ext.to(dtype=P_dyn.dtype)
    P_dyn = P_dyn / P_dyn.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    W_don = torch.softmax(logits_d, dim=-1)
    W_don = W_don * valid.to(dtype=W_don.dtype)
    W_don = W_don / W_don.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return P_dyn, W_don


class BilinearDynamicsPredictor(nn.Module):
    """Low-Rank Bilinear Pairwise Dynamics Predictor (`r = 32`): `y_hat_{i<-j} = b_i + U_i v_j`.

    - `b_net`: dedicated Null baseline predictor from static query context `c_i = E_0(V_{t:t+1}).z_op`.
      Isolated from `U_net` and trained strictly on `L_null` so `b_i` is always an honest,
      calibrated Null baseline and cannot be gamed to inflate utility `u_ij`.
    - `U_net`: low-rank dynamics receiver `U_i in R^{D x r}` (`D = 32 * 384 = 12,288, r = 32`)
      from `c_i` with a 1-layer spatial self-attention mixer across the 32 spatial tokens.
    - `v_net`: donor behavior operator `v_j in R^r` from donor `z_op_j` `(B, 32, 384)`.
    """

    def __init__(
        self,
        *,
        tok_dim: int = OP_DIM,
        num_tokens: int = NUM_SPATIAL_TOKENS,
        rank: int = BILINEAR_RANK,
        ctx_hidden: int = BILINEAR_CTX_HIDDEN,
        u_bottleneck: int = BILINEAR_U_BOTTLENECK,
        v_hidden: int = BILINEAR_V_HIDDEN,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.tok_dim = int(tok_dim)
        self.num_tokens = int(num_tokens)
        self.target_dim = self.num_tokens * self.tok_dim  # 32 * 384 = 12,288
        self.rank = int(rank)
        self.u_scale = 1.0 / math.sqrt(float(self.rank))

        # 1. Dedicated Null baseline predictor b_i(c_i) -> (B, 32, 384)
        #    Includes 1-layer spatial self-attention + linear skip from c_i so Null baseline converges fast and cleanly.
        self.b_skip = nn.Linear(self.tok_dim, self.tok_dim)
        self.b_in = nn.Sequential(
            nn.LayerNorm(self.tok_dim),
            nn.Linear(self.tok_dim, int(ctx_hidden)),
            nn.GELU(),
        )
        self.b_spatial = nn.TransformerEncoderLayer(
            d_model=int(ctx_hidden),
            nhead=8,
            dim_feedforward=2 * int(ctx_hidden),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.b_head = nn.Sequential(
            nn.LayerNorm(int(ctx_hidden)),
            nn.Dropout(float(dropout)),
            nn.Linear(int(ctx_hidden), int(ctx_hidden)),
            nn.GELU(),
            nn.LayerNorm(int(ctx_hidden)),
            nn.Linear(int(ctx_hidden), self.tok_dim),
        )
        nn.init.zeros_(self.b_head[-1].weight)
        nn.init.zeros_(self.b_head[-1].bias)

        # 2. Low-rank receiver U_i(c_i) -> (B, 32, 384, r) -> (B, D, r)
        self.u_in = nn.Sequential(
            nn.LayerNorm(self.tok_dim),
            nn.Linear(self.tok_dim, int(ctx_hidden)),
            nn.GELU(),
        )
        self.u_spatial = nn.TransformerEncoderLayer(
            d_model=int(ctx_hidden),
            nhead=8,
            dim_feedforward=2 * int(ctx_hidden),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.u_bottleneck = nn.Sequential(
            nn.LayerNorm(int(ctx_hidden)),
            nn.Linear(int(ctx_hidden), int(u_bottleneck)),
            nn.GELU(),
        )
        self.u_out = nn.Linear(int(u_bottleneck), self.tok_dim * self.rank)
        nn.init.normal_(self.u_out.weight, mean=0.0, std=0.02 / math.sqrt(float(self.rank)))
        nn.init.zeros_(self.u_out.bias)

        # 3. Donor behavior operator v_j(z_op_j) -> (B, r), LayerNorm-constrained to fixed norm sqrt(r)
        #    so donor norm variation cannot bias quadratic term v_j^T G_i v_j or game utility u_ij.
        self.v_proj = SpatialTokenProjector(
            in_dim=self.tok_dim,
            out_dim=int(v_hidden),
            token_hidden=64,
            num_tokens=self.num_tokens,
            out_activation=True,
        )
        self.v_out = nn.Linear(int(v_hidden), self.rank)
        nn.init.normal_(self.v_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.v_out.bias)

    def predict_null(self, ctx_tok: torch.Tensor) -> torch.Tensor:
        """Predict Null baseline `b_i` of shape `(B, 32, 384)` from static context `c_i`."""
        c = ctx_tok.float()
        h = self.b_spatial(self.b_in(c))
        return self.b_skip(c) + self.b_head(h)

    def predict_receiver(self, ctx_tok: torch.Tensor) -> torch.Tensor:
        """Predict low-rank receiver `U_i` of shape `(B, D, r)` from static context `c_i`."""
        B = ctx_tok.shape[0]
        h = self.u_in(ctx_tok.float())
        h = self.u_spatial(h)
        h = self.u_bottleneck(h)
        U = self.u_out(h).reshape(B, self.target_dim, self.rank)
        return U * self.u_scale

    def encode_donor_op(self, z_op: torch.Tensor) -> torch.Tensor:
        """Map donor `z_op` `(B, 32, 384)` -> constant-norm behavior operator `v_j` `(B, r)`."""
        v_raw = self.v_out(self.v_proj(z_op.float()))
        return F.layer_norm(v_raw, (self.rank,), eps=1e-5)

    def compute_pairwise_matrix(
        self,
        ctx_query: torch.Tensor,
        tgt_query: torch.Tensor,
        z_op_donor: torch.Tensor,
        *,
        z_op_self_detached: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
    ) -> Dict[str, torch.Tensor]:
        """Exact algebraic B x B pairwise prediction MSE using pure matrix multiplications.

        NEVER constructs a `(B_q, B_d, D)` tensor:
            ||y_i - b_i - U_i v_j||^2 = ||y_i - b_i||^2 - 2 p_i^T v_j + v_j^T G_i v_j
        with `p_i = U_i^T (y_i - b_i)` and `G_i = U_i^T U_i`, and quadratic term computed via
        a single GEMM `vec(G_i)^T vec(v_j v_j^T)`.
        """
        B_q = ctx_query.shape[0]
        B_d = z_op_donor.shape[0]
        D = self.target_dim
        r = self.rank

        y_flat = tgt_query.float().reshape(B_q, D)
        b_tok = self.predict_null(ctx_query)
        b_flat = b_tok.reshape(B_q, D)
        U = self.predict_receiver(ctx_query)  # (B_q, D, r)
        v = self.encode_donor_op(z_op_donor)  # (B_d, r)

        # Honest Null residual: `r_null_grad` trains `b_net`; `r_null` (b detached) feeds pairwise errors
        r_null_grad = y_flat - b_flat
        r_null = y_flat - b_flat.detach()

        e_null_sq_grad = r_null_grad.square().sum(dim=-1)  # (B_q,)
        e_null_sq = r_null.square().sum(dim=-1)            # (B_q,)
        E_null_grad = e_null_sq_grad / float(D)            # (B_q,)
        E_null = e_null_sq / float(D)                      # (B_q,)

        # Algebraic low-rank contractions: p_i = U_i^T r_i (B_q, r), G_i = U_i^T U_i (B_q, r, r)
        p = torch.bmm(U.transpose(1, 2), r_null.unsqueeze(-1)).squeeze(-1)  # (B_q, r)
        G = torch.bmm(U.transpose(1, 2), U)                                 # (B_q, r, r)

        # Pairwise cross & quadratic terms via pure GEMMs (zero (B_q, B_d, D) broadcast!)
        cross = p @ v.T                                                     # (B_q, B_d)
        G_flat = G.reshape(B_q, r * r)                                      # (B_q, r^2)
        VV_flat = (v[:, :, None] * v[:, None, :]).reshape(B_d, r * r)       # (B_d, r^2)
        quad = G_flat @ VV_flat.T                                           # (B_q, B_d)

        E_sq = (e_null_sq[:, None] - 2.0 * cross + quad).clamp_min(0.0)
        E_ij = E_sq / float(D)                                              # (B_q, B_d)
        u_ij = (E_null[:, None] - E_ij) / (E_null[:, None] + float(eps))    # (B_q, B_d)

        out: Dict[str, torch.Tensor] = {
            "b_flat": b_flat,
            "E_null_grad": E_null_grad,
            "E_null": E_null,
            "E_ij": E_ij,
            "u_ij": u_ij,
            "p": p,
            "G": G,
            "v": v,
        }

        if z_op_self_detached is not None:
            v_self = self.encode_donor_op(z_op_self_detached.detach())      # (B_q, r)
            cross_self = (p * v_self).sum(dim=-1)
            quad_self = torch.einsum("br,brs,bs->b", v_self, G, v_self)
            E_self = (e_null_sq - 2.0 * cross_self + quad_self).clamp_min(0.0) / float(D)
            out["E_self"] = E_self

        return out

    def forward_loss(
        self,
        ctx_query: torch.Tensor,
        tgt_query: torch.Tensor,
        z_op_query: torch.Tensor,
        z_op_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
        *,
        tau_u: float = BILINEAR_TAU_U,
        null_margin: float = BILINEAR_NULL_MARGIN,
        self_pred_weight: float = BILINEAR_SELF_PRED_WEIGHT,
        null_weight: float = BILINEAR_NULL_WEIGHT,
        bal_weight: float = BILINEAR_BAL_WEIGHT,
        task_query_diag: Optional[torch.Tensor] = None,
        task_donor_diag: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute B^2 Pairwise Dynamics Graph loss over all valid cross-episode pairs."""
        pw = self.compute_pairwise_matrix(
            ctx_query,
            tgt_query,
            z_op_donor,
            z_op_self_detached=z_op_query,
        )
        E_null_grad = pw["E_null_grad"]
        E_null = pw["E_null"]
        E_ij = pw["E_ij"]
        u_ij = pw["u_ij"]
        E_self = pw["E_self"]

        valid = build_cross_episode_mask(ep_query, ep_donor)
        P_dyn, W_don = compute_dynamics_distribution(
            u_ij, valid, tau_u=tau_u, null_margin=null_margin
        )
        B_d = z_op_donor.shape[0]

        # 1. Expected pairwise error under stop-grad dynamics responsibility (NEVER averages donor vectors!)
        w_pair = P_dyn[:, :B_d].detach()
        p_null_sg = P_dyn[:, B_d].detach()
        exp_pair_err = (w_pair * E_ij).sum(dim=-1) + p_null_sg * E_null.detach()
        l_pair = exp_pair_err.mean()

        # 2. Calibrated Null baseline loss (trains b_net cleanly)
        l_null = E_null_grad.mean()

        # 3. Self-transition grounding on (U_net, v_net) ONLY (z_op strictly detached -> zero enc self-shortcut)
        l_self_pred = E_self.mean()

        # 4. Donor column-balance entropy regularization (prevents hubness, no Sinkhorn)
        col_mean = W_don.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(B_d))).sum()

        total = (
            l_pair
            + float(null_weight) * l_null
            + float(self_pred_weight) * l_self_pred
            + float(bal_weight) * l_bal
        )

        with torch.no_grad():
            tgt_var = (
                (tgt_query.float() - tgt_query.float().mean(dim=0, keepdim=True))
                .square()
                .mean()
                .clamp_min(1e-8)
            )
            e_don_exp = (W_don * E_ij).sum(dim=-1).mean()
            u_masked = u_ij.masked_fill(~valid, -1e9)
            top1_u, top1_idx = u_masked.max(dim=-1)
            e_top1 = E_ij.gather(1, top1_idx[:, None]).squeeze(-1).mean()
            e_rand = (E_ij * valid.float()).sum(dim=-1) / valid.float().sum(dim=-1).clamp_min(1.0)
            e_rand_mean = e_rand.mean()

            pair_r2 = 1.0 - exp_pair_err.mean() / tgt_var
            don_r2 = 1.0 - e_don_exp / tgt_var
            top1_r2 = 1.0 - e_top1 / tgt_var
            null_r2 = 1.0 - E_null.mean() / tgt_var
            self_r2 = 1.0 - E_self.mean() / tgt_var
            rand_r2 = 1.0 - e_rand_mean / tgt_var

            null_prob = P_dyn[:, B_d].mean()
            null_top1_frac = (P_dyn.argmax(dim=-1) == B_d).float().mean()
            pos_pair_frac = ((u_ij > 0.0) & valid).float().sum() / valid.float().sum().clamp_min(1.0)
            max_in_deg = P_dyn[:, :B_d].sum(dim=0).max()
            col_ent_norm = -(col_mean * col_mean.log()).sum() / max(math.log(float(B_d)), 1e-6)

            if task_query_diag is not None and task_donor_diag is not None:
                st_mat = (task_query_diag[:, None] == task_donor_diag[None, :]).float()
                same_task_w = (W_don * st_mat).sum(dim=-1).mean()
            else:
                same_task_w = E_null.new_zeros(())

        stats = {
            "bilin_total": total.detach(),
            "bilin_pair": l_pair.detach(),
            "bilin_null": l_null.detach(),
            "bilin_self": l_self_pred.detach(),
            "bilin_bal": l_bal.detach(),
            "bilin_pair_r2": pair_r2.detach(),
            "bilin_don_r2": don_r2.detach(),
            "bilin_top1_r2": top1_r2.detach(),
            "bilin_null_r2": null_r2.detach(),
            "bilin_self_r2": self_r2.detach(),
            "bilin_rand_r2": rand_r2.detach(),
            "bilin_gain_over_null": (E_null.mean() - exp_pair_err.mean()).detach(),
            "bilin_top1_u": top1_u.mean().detach(),
            "bilin_pos_pair_frac": pos_pair_frac.detach(),
            "bilin_null_prob": null_prob.detach(),
            "bilin_null_top1_frac": null_top1_frac.detach(),
            "bilin_max_in_deg": max_in_deg.detach(),
            "bilin_col_ent_norm": col_ent_norm.detach(),
            "same_task_w_frac": same_task_w.detach(),
        }
        return total, stats


class RelationalDistillationHead(nn.Module):
    """Directed Query-Key Relation Head for distilling `sg(P^{dyn}) -> P^z` into `z_op`.

    Auxiliary head ONLY (discarded at downstream inference; 384D `z_op` interface is unchanged):
      s_{ij}   = (q(z_{op, i})^T k(z_{op, j})) / tau_z    for j in valid cross-episode donors
      s_{i, 0} = (null_bias + null_mlp(q_raw_i)) / tau_z + log(N_valid)
      P^z_i    = softmax(s_i) over valid_donors U {Null}
      L_rel    = mean_i D_KL(sg(P^{dyn}_i) || P^z_i)
    """

    def __init__(
        self,
        *,
        tok_dim: int = OP_DIM,
        num_tokens: int = NUM_SPATIAL_TOKENS,
        proj_dim: int = RELDISTILL_PROJ_DIM,
        init_tau_z: float = RELDISTILL_INIT_TAU_Z,
    ):
        super().__init__()
        self.tok_dim = int(tok_dim)
        self.num_tokens = int(num_tokens)
        self.proj_dim = int(proj_dim)

        self.q_proj = SpatialTokenProjector(
            in_dim=self.tok_dim, out_dim=self.proj_dim, token_hidden=64, num_tokens=self.num_tokens
        )
        self.k_proj = SpatialTokenProjector(
            in_dim=self.tok_dim, out_dim=self.proj_dim, token_hidden=64, num_tokens=self.num_tokens
        )
        self.null_mlp = nn.Sequential(
            nn.LayerNorm(self.proj_dim),
            nn.Linear(self.proj_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.null_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.log_temp = nn.Parameter(torch.tensor(math.log(float(init_tau_z)), dtype=torch.float32))

    def compute_student_logits(
        self,
        z_op_query: torch.Tensor,
        z_op_donor: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute directed student logits `(B_q, B_d + 1)` over `valid_donors U {Null}`."""
        q_raw = self.q_proj(z_op_query.float())
        k_raw = self.k_proj(z_op_donor.float())
        q_n = F.normalize(q_raw, dim=-1, eps=1e-6)
        k_n = F.normalize(k_raw, dim=-1, eps=1e-6)
        tau_z = self.log_temp.exp().clamp(0.05, 0.30)

        n_valid = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=q_n.dtype)
        logits_d = (q_n @ k_n.T) / tau_z
        logits_d_masked = logits_d.masked_fill(~valid, -1e9)
        logit_null = (self.null_bias + self.null_mlp(q_raw)) / tau_z + torch.log(n_valid)
        logits_all = torch.cat([logits_d_masked, logit_null], dim=-1)
        return logits_all, logits_d, tau_z

    def forward_kl(
        self,
        z_op_query: torch.Tensor,
        z_op_donor: torch.Tensor,
        valid: torch.Tensor,
        p_dyn_teacher: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute `D_KL(sg(P^{dyn}) || P^z)` with gradients flowing through both `q(z_op)` and `k(z_op)`."""
        logits_all, _, tau_z = self.compute_student_logits(z_op_query, z_op_donor, valid)
        B_q, B_d = valid.shape
        valid_ext = torch.cat(
            [valid, torch.ones((B_q, 1), device=valid.device, dtype=torch.bool)],
            dim=-1,
        )
        log_p_z = F.log_softmax(logits_all.masked_fill(~valid_ext, -1e9), dim=-1)

        p_t = p_dyn_teacher.detach().float().clamp_min(0.0)
        nz = valid_ext & (p_t > 1e-12)
        log_p_t = torch.where(nz, p_t.clamp_min(1e-12).log(), torch.zeros_like(p_t))
        kl_mat = torch.where(nz, p_t * (log_p_t - log_p_z), torch.zeros_like(p_t))
        l_rel = kl_mat.sum(dim=-1).mean()

        with torch.no_grad():
            p_z = torch.exp(log_p_z) * valid_ext.float()
            p_z_null = p_z[:, B_d].mean()
            p_t_null = p_t[:, B_d].mean()
            # Top-1 donor agreement (among valid donors)
            t_top1 = p_t[:, :B_d].argmax(dim=-1)
            z_top1 = p_z[:, :B_d].argmax(dim=-1)
            top1_agree = (t_top1 == z_top1).float().mean()
            # Teacher & student entropy
            ent_t = -torch.where(nz, p_t * log_p_t, torch.zeros_like(p_t)).sum(dim=-1).mean()
            ent_z = -torch.where(valid_ext & (p_z > 1e-12), p_z * log_p_z, torch.zeros_like(p_z)).sum(dim=-1).mean()

        stats = {
            "rel_kl": l_rel.detach(),
            "rel_tau_z": tau_z.detach(),
            "rel_p_z_null": p_z_null.detach(),
            "rel_p_t_null": p_t_null.detach(),
            "rel_top1_agree": top1_agree.detach(),
            "rel_ent_teacher": ent_t.detach(),
            "rel_ent_student": ent_z.detach(),
        }
        return l_rel, stats


class D4BehaviorModel(D2BehaviorModel):
    """Complete D4 Model inheriting D2's exact Encoder, E37 LAM, Fixed Anchor E0, and Anti-Collapse Reg.

    Replaces `reuse_module` with:
      - `bilinear_pred` (`BilinearDynamicsPredictor`, r=32) + EMA teacher `bilinear_pred_ema`
      - `rel_distill` (`RelationalDistillationHead`, enabled only when `rel_distill_enabled=True`)
    """

    def __init__(
        self,
        *,
        init_seed: int = 42,
        rel_distill_enabled: bool = False,
        bilinear_rank: int = BILINEAR_RANK,
        tau_u: float = BILINEAR_TAU_U,
        null_margin: float = BILINEAR_NULL_MARGIN,
        self_pred_weight: float = BILINEAR_SELF_PRED_WEIGHT,
        null_weight: float = BILINEAR_NULL_WEIGHT,
        bal_weight: float = BILINEAR_BAL_WEIGHT,
        num_st_layers: int = ENC_NUM_ST_LAYERS,
        state_dim: int = STATE_DIM,
        static_alpha: float = STATIC_ALPHA,
        dropout: float = ENC_DROPOUT,
    ):
        super().__init__(
            init_seed=init_seed,
            num_st_layers=num_st_layers,
            state_dim=state_dim,
            top_k_donors=16,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            static_alpha=static_alpha,
            dropout=dropout,
        )
        # Drop unused D2 Top-K similarity reuse module so parameters & optimizer stay clean
        del self.reuse_module

        self.rel_distill_enabled = bool(rel_distill_enabled)
        self.tau_u = float(tau_u)
        self.null_margin = float(null_margin)
        self.self_pred_weight = float(self_pred_weight)
        self.null_weight = float(null_weight)
        self.bal_weight = float(bal_weight)

        # 1. Low-rank B^2 Bilinear Dynamics Predictor + EMA teacher copy (NOT in optimizer!)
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

        # 2. Auxiliary Directed Query-Key Relational Distillation Head (D4-DynGraph only)
        if self.rel_distill_enabled:
            self.rel_distill: Optional[RelationalDistillationHead] = RelationalDistillationHead(
                tok_dim=self.op_dim,
                num_tokens=NUM_SPATIAL_TOKENS,
                proj_dim=RELDISTILL_PROJ_DIM,
                init_tau_z=RELDISTILL_INIT_TAU_Z,
            )
        else:
            self.rel_distill = None

    @torch.no_grad()
    def sync_bilinear_ema(self) -> None:
        """Hard-copy `bilinear_pred` -> `bilinear_pred_ema` (used after warmup gate)."""
        self.bilinear_pred_ema.load_state_dict(self.bilinear_pred.state_dict(), strict=True)
        for p in self.bilinear_pred_ema.parameters():
            p.requires_grad_(False)
        self.bilinear_pred_ema.eval()

    @torch.no_grad()
    def update_internal_ema(self, decay: float = 0.996) -> None:
        super().update_internal_ema(decay=decay)
        for p_ema, p in zip(self.bilinear_pred_ema.parameters(), self.bilinear_pred.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    @torch.no_grad()
    def compute_ema_teacher_distribution(
        self,
        ctx_local: torch.Tensor,
        tgt_local: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        ep_local: torch.Tensor,
        *,
        z_op_ema_cached: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute stop-gradient EMA dynamics teacher distribution `P^{dyn}` over `V_i U {Null}`."""
        self.local_encoder_ema.eval()
        self.bilinear_pred_ema.eval()
        if z_op_ema_cached is None:
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                z_op_ema = self.extract_z_op(
                    self.local_encoder_ema(clip_curr, clip_pad_mask=pad_curr)
                ).float()
        else:
            z_op_ema = z_op_ema_cached.detach().float()

        pw_ema = self.bilinear_pred_ema.compute_pairwise_matrix(
            ctx_local, tgt_local, z_op_ema
        )
        valid = build_cross_episode_mask(ep_local, ep_local)
        P_dyn_teacher, _ = compute_dynamics_distribution(
            pw_ema["u_ij"], valid, tau_u=self.tau_u, null_margin=self.null_margin
        )
        return P_dyn_teacher.detach(), valid, pw_ema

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
        w_pair: float,
        w_rel: float,
        w_anchor: float,
        w_reg: float,
        freeze_encoder: bool = False,
    ) -> Dict[str, Any]:
        """Full D4 forward pass (In-Batch B^2 Pairwise Dynamics Graph + optional RelDistill)."""
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        if freeze_encoder:
            self.local_encoder.eval()
            with torch.no_grad(), amp_ctx:
                b_curr = self.encode_local_behavior(clip_curr, pad_curr)
            b_curr = b_curr.detach()
        else:
            with amp_ctx:
                b_curr = self.encode_local_behavior(clip_curr, pad_curr)

        z_op_local = self.extract_z_op(b_curr).float()
        zero = z_op_local.new_zeros(())

        # 1. Original E37 LAM loss (keeps z_ctx and z_op temporally grounded)
        if w_lam > 0.0 and (not freeze_encoder):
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

        # 3. B^2 Pairwise Dynamics Graph loss (BilinearDynamicsPredictor)
        if w_pair > 0.0:
            raw_pair, pair_stats = self.bilinear_pred.forward_loss(
                ctx_local,
                tgt_local,
                z_op_local,
                z_op_local,
                ep_local,
                ep_local,
                tau_u=self.tau_u,
                null_margin=self.null_margin,
                self_pred_weight=self.self_pred_weight,
                null_weight=self.null_weight,
                bal_weight=self.bal_weight,
                task_query_diag=task_local_diag,
                task_donor_diag=task_local_diag,
            )
            weighted_pair = float(w_pair) * raw_pair
        else:
            raw_pair = zero
            weighted_pair = zero
            pair_stats = {
                "bilin_pair": zero,
                "bilin_null": zero,
                "bilin_pair_r2": zero,
                "bilin_null_r2": zero,
                "bilin_gain_over_null": zero,
                "bilin_null_prob": zero,
                "bilin_max_in_deg": zero,
                "same_task_w_frac": zero,
            }

        # 4. Directed Relational Distillation: D_KL(sg(P^{dyn}_ema) || P^z)
        if self.rel_distill_enabled and self.rel_distill is not None and w_rel > 0.0 and (not freeze_encoder):
            p_dyn_teacher, valid, _ = self.compute_ema_teacher_distribution(
                ctx_local, tgt_local, clip_curr, pad_curr, ep_local
            )
            raw_rel, rel_stats = self.rel_distill.forward_kl(
                z_op_local, z_op_local, valid, p_dyn_teacher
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
            }

        # 5. Fixed Anchor E0 loss & Anti-Collapse VICReg
        if w_anchor > 0.0 and (not freeze_encoder):
            raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
            weighted_anc = float(w_anchor) * raw_anc
        else:
            raw_anc = zero
            weighted_anc = zero

        if w_reg > 0.0 and (not freeze_encoder):
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg
        else:
            raw_reg = zero
            weighted_reg = zero

        total_loss = weighted_lam + weighted_pair + weighted_rel + weighted_anc + weighted_reg
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_pair": raw_pair,
            "weighted_pair": weighted_pair,
            "raw_rel": raw_rel,
            "weighted_rel": weighted_rel,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "lam_stats": lam_stats,
            "pair_stats": pair_stats,
            "rel_stats": rel_stats,
        }


def load_d2_e38b_into_d4(
    model: D4BehaviorModel,
    ckpt_path: Path,
) -> Dict[str, Any]:
    """Initialize D4BehaviorModel from D2 E38-B best checkpoint (`encoder_ema.pt`).

    Loads `local_encoder`, `state_encoder`, `lam_*`, `anchor_proj`, `anchor_encoder` (frozen),
    `target_y_rms`, `anchor_frozen_ready`, and synchronizes internal EMA copies (`local_encoder_ema`,
    `state_encoder_ema`) to the EMA weights. Never modifies the source D2 checkpoint.
    """
    assert ckpt_path.is_file(), f"Missing D2 E38-B checkpoint: {ckpt_path}"
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_sd = pl["model_state_dict"]
    filtered = {k: v for k, v in src_sd.items() if not k.startswith("reuse_module.")}
    incomp = model.load_state_dict(filtered, strict=False)
    for k in incomp.missing_keys:
        assert k.startswith(("bilinear_pred.", "bilinear_pred_ema.", "rel_distill.")), (
            f"Unexpected missing key when loading D2 E38-B into D4: {k}"
        )
    assert not incomp.unexpected_keys, f"Unexpected keys loading D2 E38-B: {incomp.unexpected_keys}"

    # Synchronize internal EMA targets with the loaded EMA weights
    model.local_encoder_ema.load_state_dict(model.local_encoder.state_dict(), strict=True)
    model.state_encoder_ema.load_state_dict(model.state_encoder.state_dict(), strict=True)
    for m in (model.local_encoder_ema, model.state_encoder_ema, model.anchor_encoder, model.bilinear_pred_ema):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    assert bool(model.anchor_frozen_ready.item()), "D2 E38-B ckpt missing frozen Anchor E0!"
    anchor_sha = module_sha256(model.anchor_encoder)
    enc_sha = module_sha256(model.local_encoder)
    return {
        "source_ckpt": str(ckpt_path),
        "source_step": int(pl.get("step", -1)),
        "anchor_e0_sha256": anchor_sha,
        "init_encoder_sha256": enc_sha,
        "target_y_rms": float(model.target_y_rms.item()),
    }
