"""E37 Unified Behavioral Metric Learning Model, Self-Generated Latent LAM, Anchor, Reuse & Metric Loss.

Key Architectural Guarantees:
  1. Single shared `LocalBehaviorEncoder` (42.55M, exact E36 architecture).
  2. Exact 1536D `z_op` (`b_t[:, :, :384]`, 4 x 384) output interface for 100% downstream policy compatibility.
  3. ZERO explicit Motion / Interaction / Phase classification heads.
  4. ZERO CLIP Δv target for either LAM or Reuse; ZERO external teachers (DINO/VGGT/CoTracker).
  5. Stage 1 LAM operates strictly in self-generated internal latent dynamics space
     (Time-Contrastive internal state encoder + EMA targets + forward-backward reversal dynamics
     + future-window latent dynamics).
  6. Stage 2-3 Reuse operates strictly in Fixed LAM Anchor `E0` latent space:
       Δz_i^0 = E_0(I_{i, t+H}) - E_0(I_{i, t})
     with calibrated Null-Donor baseline `L(i | ∅)` and directed asymmetric Router `q_proj / k_proj`.
  7. Implicit Behavioral Metric Learning extracts high-confidence bidirectional positives/negatives
     from Reuse Utility `U(i, j) = L(i | ∅) - L(i | j)` (strictly masking asymmetric/uncertain
     pairs and same-episode / same-DROID-episode pairs) and optimizes raw shared `cos(z_i, z_j)`
     via Pairwise Ranking Softplus Loss directly on 1536D `z_op`.
"""

from __future__ import annotations

import copy
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from e5.train import seed_everything
from e9.stage1_local_model import LocalBehaviorEncoder
from e16.video_relations import compute_vicreg_loss

from . import (
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    OP_DIM,
    Z_OP_DIM,
)


def module_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def ddp_all_gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    """Differentiable all_gather across DDP ranks (exact global batch gradients!)."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return tensor
    import torch.distributed.nn.functional as dist_fn
    return torch.cat(list(dist_fn.all_gather(tensor.contiguous())), dim=0)


@torch.no_grad()
def ddp_all_gather_no_grad(tensor: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return tensor
    world_size = dist.get_world_size()
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor.contiguous())
    return torch.cat(gathered, dim=0)


class InternalStateEncoder(nn.Module):
    """Lightweight internal per-frame state encoder `S_theta(x_t) -> s_t in R^{state_dim}`.

    Trained purely via within-episode Time-Contrastive Learning (TCN) + VICReg so it forms
    a non-collapsed, temporally sharp, self-generated latent state space (NOT CLIP Δv!).
    """

    def __init__(self, in_dim: int = 2 * EMBED_DIM, hidden_dim: int = 512, state_dim: int = 256):
        super().__init__()
        self.in_dim = int(in_dim)
        self.state_dim = int(state_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(self.in_dim),
            nn.Linear(self.in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.state_dim),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode `(..., 2, 768)` -> `(..., state_dim)`."""
        orig_shape = frames.shape[:-2]
        x = frames.float().reshape(-1, self.in_dim)
        return self.net(x).reshape(*orig_shape, self.state_dim)


class LatentStateDynamicsPredictor(nn.Module):
    """Predicts 4-segment internal latent state changes `Δs_{0..3}` from `(s_0, z_bot)`."""

    def __init__(
        self,
        z_dim: int = 256,
        state_dim: int = 256,
        hidden_dim: int = 768,
        num_segments: int = 4,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.num_segments = int(num_segments)
        self.s_in = nn.Sequential(nn.LayerNorm(state_dim), nn.Linear(state_dim, hidden_dim))
        self.z_in = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, hidden_dim))
        # FiLM-style conditioning + residual MLP so dynamics depends cleanly on BOTH s_0 and z
        self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.num_segments * self.state_dim),
        )

    def forward(self, s0: torch.Tensor, z_in: torch.Tensor) -> torch.Tensor:
        hs = self.s_in(s0.float())
        hz = self.z_in(z_in.float())
        gamma, beta = self.film(hz).chunk(2, dim=-1)
        h = hs * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        out = self.mlp(F.gelu(h))
        return out.reshape(s0.shape[0], self.num_segments, self.state_dim)


class LatentFutureDeltaPredictor(nn.Module):
    """Predicts future behavior latent change `Δz_i^0 = E_0(I_{t+H}) - E_0(I_t)` (1536D)
    from query initial-state context `c_i` and donor behavior latent `d_j`."""

    def __init__(
        self,
        ctx_dim: int = Z_OP_DIM,
        donor_dim: int = Z_OP_DIM,
        out_dim: int = Z_OP_DIM,
        hidden_dim: int = 1024,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.donor_dim = int(donor_dim)
        self.out_dim = int(out_dim)
        self.c_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, hidden_dim),
            nn.GELU(),
        )
        self.d_proj = nn.Sequential(
            nn.LayerNorm(self.donor_dim),
            nn.Linear(self.donor_dim, hidden_dim),
            nn.GELU(),
        )
        # FiLM modulation of query initial context by donor behavior + additive residual
        self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def encode_ctx(self, c_i: torch.Tensor) -> torch.Tensor:
        return self.c_proj(c_i.float())

    def encode_donor(self, d_j: torch.Tensor) -> torch.Tensor:
        return self.d_proj(d_j.float())

    def predict_from_encoded(self, hc: torch.Tensor, hd: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(hd).chunk(2, dim=-1)
        h = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hd
        return self.head(h)

    def forward(self, c_i: torch.Tensor, d_j: torch.Tensor) -> torch.Tensor:
        return self.predict_from_encoded(self.encode_ctx(c_i), self.encode_donor(d_j))


class E37ReuseModule(nn.Module):
    """Latent-Dynamics Cross-Demonstration Reuse Module (ZERO CLIP Δv target!).

    Maintains:
      - Directed asymmetric Router (`q_proj`, `k_proj`, learnable `log_temp`, `top_k_donors=16`)
        preserving directional Donor Utility for actual Reuse.
      - `LatentFutureDeltaPredictor` predicting `Δz_i^0` from `(c_i, d_j)` plus calibrated
        Null-Donor baseline `(c_i, 0)`.
    """

    def __init__(
        self,
        z_dim: int = Z_OP_DIM,
        proj_dim: int = 256,
        hidden_dim: int = 1024,
        top_k_donors: int = 16,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.proj_dim = int(proj_dim)
        self.top_k_donors = int(top_k_donors)
        self.top1_reuse_weight = float(top1_reuse_weight)

        self.q_proj = nn.Sequential(nn.LayerNorm(self.z_dim), nn.Linear(self.z_dim, self.proj_dim))
        self.k_proj = nn.Sequential(nn.LayerNorm(self.z_dim), nn.Linear(self.z_dim, self.proj_dim))
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.forward_pred = LatentFutureDeltaPredictor(
            ctx_dim=self.z_dim,
            donor_dim=self.z_dim,
            out_dim=self.z_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    @staticmethod
    def per_sample_pred_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE + 0.25 * cosine distance in normalized Anchor latent space."""
        p = pred.float()
        t = target.float()
        mse = (p - t).square().mean(dim=-1)
        cos = F.cosine_similarity(p, t, dim=-1, eps=1e-6)
        return mse + 0.25 * (1.0 - cos)

    def compute_relation_weights(
        self,
        z_query: torch.Tensor,
        z_donor: torch.Tensor,
        ep_query: torch.Tensor,
        ep_donor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute directed `(B_q, N_d)` routing weights strictly excluding `ep_donor == ep_query`."""
        zq = z_query.float().reshape(z_query.shape[0], -1)
        zd = z_donor.float().reshape(z_donor.shape[0], -1)
        qn = F.normalize(self.q_proj(zq), dim=-1, eps=1e-6)
        kn = F.normalize(self.k_proj(zd), dim=-1, eps=1e-6)

        valid = ep_query[:, None] != ep_donor[None, :]
        # Guard against pathological single-episode batch
        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = torch.ones_like(valid)
            if valid.shape[0] == valid.shape[1]:
                fallback = ~torch.eye(valid.shape[0], device=valid.device, dtype=torch.bool)
            valid = torch.where(empty[:, None], fallback, valid)

        temp = self.log_temp.exp().clamp(0.05, 0.5)
        logits = (qn @ kn.T) / temp
        logits = logits.masked_fill(~valid, -1e4)

        N_d = zd.shape[0]
        if self.top_k_donors is not None and self.top_k_donors < N_d - 1:
            min_valid = int(valid.sum(dim=-1).min().clamp_min(1).item())
            k_eff = min(self.top_k_donors, min_valid)
            if k_eff < N_d - 1:
                topk_val = torch.topk(logits, k=k_eff, dim=-1).values
                logits = logits.masked_fill(logits < topk_val[:, -1:].detach(), -1e4)

        W = torch.softmax(logits, dim=-1)
        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(N_d))).sum()
        return W, valid, l_bal

    def forward_loss(
        self,
        z_local: torch.Tensor,
        z_global: torch.Tensor,
        ep_local: torch.Tensor,
        ep_global: torch.Tensor,
        ctx_local: torch.Tensor,
        dz_tgt_local: torch.Tensor,
        *,
        self_weight: float = 0.0,
        null_weight: float = 0.25,
        bal_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Compute Cross-Demo Latent-Dynamics Reuse Loss (Cycle & Equiv OFF)."""
        B_loc = z_local.shape[0]
        zl = z_local.float().reshape(B_loc, -1)
        zg = z_global.float().reshape(z_global.shape[0], -1)
        cl = ctx_local.float().reshape(B_loc, -1)
        tgt = dz_tgt_local.float().reshape(B_loc, -1)

        W, valid, l_bal = self.compute_relation_weights(zl, zg, ep_local, ep_global)
        z_tilde_soft = W @ zg

        # 1. Soft Top-K cross-demo reuse loss
        pred_soft = self.forward_pred(cl, z_tilde_soft)
        l_soft = self.per_sample_pred_loss(pred_soft, tgt).mean()

        # 2. Hard Top-1 straight-through single-donor reuse loss
        l_top1 = zl.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            top1_idx = torch.argmax(W, dim=-1)
            one_hot = F.one_hot(top1_idx, num_classes=zg.shape[0]).to(dtype=W.dtype)
            W_st = one_hot + (W - W.detach())
            z_tilde_t1 = W_st @ zg
            pred_t1 = self.forward_pred(cl, z_tilde_t1)
            l_top1 = self.per_sample_pred_loss(pred_t1, tgt).mean()

        # 3. Calibrated Null-Donor prior L(i | ∅) — updates ONLY forward_pred (zero grad into z_theta!)
        zeros_d = torch.zeros_like(zl)
        pred_null = self.forward_pred(cl.detach(), zeros_d)
        l_null = self.per_sample_pred_loss(pred_null, tgt).mean()

        # 4. Optional Stage 2 self-transition warmup (strictly 0.0 in Stage 3!)
        if self_weight > 0.0:
            pred_self = self.forward_pred(cl, zl)
            l_self = self.per_sample_pred_loss(pred_self, tgt).mean()
        else:
            with torch.no_grad():
                pred_self = self.forward_pred(cl, zl.detach())
                l_self_diag = self.per_sample_pred_loss(pred_self, tgt).mean()
            l_self = zl.new_zeros(())

        term_pred = 0.80 * l_soft + self.top1_reuse_weight * l_top1
        term_self = self_weight * l_self if self_weight > 0.0 else zl.new_zeros(())
        term_null = null_weight * l_null
        term_bal = bal_weight * l_bal
        total = term_pred + term_self + term_null + term_bal

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max = W.max(dim=-1).values.mean()
            # Donor R^2 in Anchor Δz^0 space
            tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
            soft_mse = (pred_soft - tgt).square().mean()
            null_mse = (pred_null - tgt).square().mean()
            soft_r2 = 1.0 - soft_mse / tgt_var
            null_r2 = 1.0 - null_mse / tgt_var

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
            "w_entropy": w_ent.detach(),
            "w_max": w_max.detach(),
            "temp": self.log_temp.exp().detach(),
        }
        terms = {
            "reuse_pred": term_pred,
            "reuse_self": term_self,
            "reuse_bal": term_bal,
            "reuse_null": term_null,
            "reuse_total": total,
        }
        return total, stats, terms


class E37BehaviorMetricModel(nn.Module):
    """Complete E37 Model: Single Shared 42.55M LocalBehaviorEncoder + Self-Generated LAM
    + Fixed Anchor E0 + Lightweight Anchor Projection + Latent Reuse + Implicit Behavioral Metric."""

    def __init__(
        self,
        *,
        init_seed: int = 42,
        state_dim: int = 256,
        top_k_donors: int = 16,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.op_dim = int(OP_DIM)
        self.z_op_dim = int(Z_OP_DIM)
        self.state_dim = int(state_dim)

        # 1. Exact unmodified 42.55M E36 LocalBehaviorEncoder (random init from scratch!)
        seed_everything(int(init_seed))
        self.local_encoder = LocalBehaviorEncoder(
            embed_dim=EMBED_DIM,
            num_layers=6,
            num_heads=NUM_HEADS,
            ffn_dim=4 * EMBED_DIM,
            max_window_len=LOCAL_WINDOW_LEN,
            num_cameras=2,
            num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
            dropout=dropout,
        )

        # 2. Internal Self-Generated Latent Dynamics LAM heads (ZERO CLIP Δv target!)
        self.state_encoder = InternalStateEncoder(
            in_dim=2 * EMBED_DIM, hidden_dim=512, state_dim=self.state_dim
        )
        self.lam_full_bot = nn.Sequential(
            nn.LayerNorm(NUM_BEHAVIOR_TOKENS * EMBED_DIM),
            nn.Linear(NUM_BEHAVIOR_TOKENS * EMBED_DIM, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )
        self.lam_full_pred = LatentStateDynamicsPredictor(
            z_dim=256, state_dim=self.state_dim, hidden_dim=768, num_segments=4
        )
        self.lam_op_bot = nn.Sequential(
            nn.LayerNorm(self.z_op_dim),
            nn.Linear(self.z_op_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )
        self.lam_op_pred = LatentStateDynamicsPredictor(
            z_dim=256, state_dim=self.state_dim, hidden_dim=768, num_segments=4
        )
        # Future-window latent dynamics predictor (trains E0 so Δz^0 = E0(I_{t+H}) - E0(I_t) is rich!)
        self.lam_future_pred = nn.Sequential(
            nn.LayerNorm(256 + self.state_dim),
            nn.Linear(256 + self.state_dim, 1024),
            nn.GELU(),
            nn.LayerNorm(1024),
            nn.Linear(1024, self.z_op_dim),
        )

        # 3. Reuse Module (strictly inactive in Stage 1, activated in Stage 2 & 3)
        self.reuse_module = E37ReuseModule(
            z_dim=self.z_op_dim,
            proj_dim=256,
            hidden_dim=1024,
            top_k_donors=top_k_donors,
            init_temp=init_temp,
            top1_reuse_weight=top1_reuse_weight,
            dropout=dropout,
        )

        # 4. Lightweight Anchor Projection P(z_theta) -> z_0 (initialized strictly to Identity!)
        self.anchor_proj = nn.Linear(self.z_op_dim, self.z_op_dim, bias=True)
        nn.init.eye_(self.anchor_proj.weight)
        nn.init.zeros_(self.anchor_proj.bias)

        # 5. Internal EMA state encoder & EMA behavior encoder (for Stage 1 self-generated targets)
        #    Note: NOT in optimizer parameters (requires_grad=False)!
        self.state_encoder_ema = copy.deepcopy(self.state_encoder)
        self.local_encoder_ema = copy.deepcopy(self.local_encoder)
        for p in self.state_encoder_ema.parameters():
            p.requires_grad_(False)
        for p in self.local_encoder_ema.parameters():
            p.requires_grad_(False)
        self.state_encoder_ema.eval()
        self.local_encoder_ema.eval()

        # 6. Fixed LAM Anchor E0 (populated & permanently frozen at end of Stage 1 = step 4,000!)
        self.anchor_encoder = copy.deepcopy(self.local_encoder)
        for p in self.anchor_encoder.parameters():
            p.requires_grad_(False)
        self.anchor_encoder.eval()
        self.register_buffer("anchor_frozen_ready", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("delta_z0_rms", torch.ones(1, dtype=torch.float32))

    def encode_local_behavior(
        self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clip_rgb, clip_pad_mask=clip_pad_mask)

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
        w_metric: float,
        metric_active: bool,
        use_fixed_anchor: bool,
        metric_subpool: int = 96,
        metric_pos_q: float = 0.80,
        metric_neg_q: float = 0.35,
        metric_margin: float = 0.25,
        metric_beta: float = 6.0,
    ) -> Dict[str, Any]:
        """Full DDP-safe forward pass returning all weighted loss terms and diagnostics."""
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

        # 1. Self-Generated Latent Dynamics LAM Loss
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
        raw_met = zero
        weighted_met = zero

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

        if reuse_active or w_anchor > 0.0 or metric_active:
            z0_local, ctx_local, dz0_local = self.encode_anchor_targets(
                clip_curr, pad_curr, clip_fut, pad_fut, use_fixed_anchor=use_fixed_anchor
            )
            z_op_global = ddp_all_gather_with_grad(z_op_local)
            ep_global = ddp_all_gather_no_grad(ep_local)

            if reuse_active and w_reuse > 0.0:
                raw_reu, reu_stats, _ = self.reuse_module.forward_loss(
                    z_op_local,
                    z_op_global,
                    ep_local,
                    ep_global,
                    ctx_local,
                    dz0_local,
                    self_weight=reuse_self_weight,
                    null_weight=0.25,
                    bal_weight=0.05,
                )
                weighted_reu = float(w_reuse) * raw_reu

            if w_anchor > 0.0:
                raw_anc = self.compute_anchor_loss(z_op_local, z0_local)
                weighted_anc = float(w_anchor) * raw_anc

            if metric_active and w_metric > 0.0:
                ds_global = ddp_all_gather_no_grad(ds_local)
                ctx_global = ddp_all_gather_no_grad(ctx_local)
                dz0_global = ddp_all_gather_no_grad(dz0_local)
                raw_met, met_stats = self.compute_behavioral_metric_loss(
                    z_op_global,
                    ep_global,
                    ds_global,
                    ctx_global,
                    dz0_global,
                    subpool_size=metric_subpool,
                    pos_quantile=metric_pos_q,
                    neg_quantile=metric_neg_q,
                    margin=metric_margin,
                    beta=metric_beta,
                )
                weighted_met = float(w_metric) * raw_met

        if w_reg > 0.0:
            raw_reg, _ = self.compute_anticollapse_reg(b_curr)
            weighted_reg = float(w_reg) * raw_reg

        total_loss = weighted_lam + weighted_reu + weighted_anc + weighted_reg + weighted_met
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
            "raw_met": raw_met,
            "weighted_met": weighted_met,
            "lam_stats": lam_stats,
            "reu_stats": reu_stats,
            "met_stats": met_stats,
        }

    def extract_z_op(self, b_t: torch.Tensor) -> torch.Tensor:
        return b_t[:, :, : self.op_dim].reshape(b_t.shape[0], self.z_op_dim)

    @torch.no_grad()
    def update_internal_ema(self, decay: float = 0.996) -> None:
        """Update internal stop-grad EMA targets (state_encoder_ema & local_encoder_ema)."""
        for p_ema, p in zip(self.state_encoder_ema.parameters(), self.state_encoder.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for p_ema, p in zip(self.local_encoder_ema.parameters(), self.local_encoder.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    @torch.no_grad()
    def freeze_anchor_from_encoder(self, src_state_dict: Dict[str, torch.Tensor]) -> str:
        """Copy Stage 1 EMA encoder into Fixed LAM Anchor `E0` and permanently freeze it."""
        self.anchor_encoder.load_state_dict(src_state_dict, strict=True)
        for p in self.anchor_encoder.parameters():
            p.requires_grad_(False)
        self.anchor_encoder.eval()
        self.anchor_frozen_ready.fill_(True)
        # Re-initialize P(z_theta) to identity at the exact Stage 1->2 handoff
        nn.init.eye_(self.anchor_proj.weight)
        nn.init.zeros_(self.anchor_proj.bias)
        return module_sha256(self.anchor_encoder)

    @torch.no_grad()
    def encode_anchor_targets(
        self,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        *,
        use_fixed_anchor: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(z_0, ctx_0, dz_0_norm)` using permanently frozen `E0` (or moving EMA in no-anchor ablation).

        - `z_0`:      `E_0(I_{i, t})`  (1536D, for Anchor Loss)
        - `ctx_0`:    `E_0(I_{i, t:t+2})` (1536D, initial 2-frame state context for Reuse Predictor)
        - `dz_0_norm`: `(E_0(I_{i, t+H}) - E_0(I_{i, t})) / delta_z0_rms` (1536D Reuse target!)
        """
        enc = self.anchor_encoder if use_fixed_anchor else self.local_encoder_ema
        enc.eval()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            b_curr = enc(clip_curr, clip_pad_mask=pad_curr)
            b_fut = enc(clip_fut, clip_pad_mask=pad_fut)
            # Initial 2-frame static context at time t (ZERO future behavior frames!)
            pad_c2 = pad_curr[:, :2] if pad_curr is not None else None
            b_ctx = enc(clip_curr[:, :2], clip_pad_mask=pad_c2)

        z0_curr = self.extract_z_op(b_curr).float()
        z0_fut = self.extract_z_op(b_fut).float()
        ctx_0 = self.extract_z_op(b_ctx).float()
        dz0 = z0_fut - z0_curr
        rms = self.delta_z0_rms.clamp_min(1e-3) if use_fixed_anchor else dz0.square().mean().sqrt().clamp_min(1e-3)
        return z0_curr, ctx_0, dz0 / rms

    def compute_lam_loss(
        self,
        b_curr: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        clip_neg: torch.Tensor,
        pad_neg: Optional[torch.Tensor],
        *,
        n_rev: int = 48,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Self-Generated Latent Dynamics LAM Loss (ZERO CLIP Δv target, ZERO external teacher!).

        Components:
          1. Within-episode Time-Contrastive internal state encoder (`L_state_tcn` + VICReg)
          2. 4-segment internal latent state transition prediction (full `b_t` + `z_op` bottlenecks)
             with hard static-start & same-episode end-state InfoNCE
          3. Forward-backward temporal reversal latent dynamics (strips static background!)
          4. Future-window latent dynamics (`E_ema(I_{t+H}) - E_ema(I_t)`) with same-episode InfoNCE
          5. Compact manifold VICReg + Op/Res scale reg (matching E36)
        """
        B, L, C, D = clip_curr.shape
        valid = (
            (~pad_curr.to(dtype=torch.bool))
            if pad_curr is not None
            else torch.ones((B, L), device=clip_curr.device, dtype=torch.bool)
        )
        val4 = valid.reshape(B, 4, 4).float()
        cnt4 = val4.sum(dim=2).clamp_min(1.0)
        seg_valid = (val4.sum(dim=2) > 0).float()  # (B, 4)

        # ---- 1. Internal State Encoder TCN (strictly updates state_encoder, NOT local_encoder) ----
        s_online = self.state_encoder(clip_curr)  # (B, 16, 256)
        with torch.no_grad():
            s_ema = self.state_encoder_ema(clip_curr)  # (B, 16, 256)
            s_neg_ema = self.state_encoder_ema(clip_neg[:, 8])  # (B, 256) same-ep distant frame

        # Time-Contrastive InfoNCE: adjacent frames (tau -> tau+1) vs same-clip distant + same-ep + in-batch
        tcn_anchors = (0, 4, 8, 12)
        l_tcn_acc = b_curr.new_zeros(())
        s_neg_n = F.normalize(s_neg_ema, dim=-1, eps=1e-6)
        for tau in tcn_anchors:
            q_s = F.normalize(s_online[:, tau], dim=-1, eps=1e-6)  # (B, 256)
            k_pos = F.normalize(s_ema[:, tau + 1], dim=-1, eps=1e-6)  # (B, 256)
            far_tau = (tau + 10) % L
            k_same_clip_far = F.normalize(s_ema[:, far_tau], dim=-1, eps=1e-6)
            # In-batch logits (B, B) + 2 explicit same-episode hard negatives (B, 2)
            logits_b = (q_s @ k_pos.T) / 0.10
            logit_far = (q_s * k_same_clip_far).sum(dim=-1, keepdim=True) / 0.10
            logit_epneg = (q_s * s_neg_n).sum(dim=-1, keepdim=True) / 0.10
            logits_all = torch.cat([logits_b, logit_far, logit_epneg], dim=1)
            labels = torch.arange(B, device=clip_curr.device)
            l_tcn_acc = l_tcn_acc + F.cross_entropy(logits_all, labels)
        l_state_tcn = l_tcn_acc / float(len(tcn_anchors))
        l_state_vic, _, _ = compute_vicreg_loss(
            s_online[:, [0, 5, 10, 15]].reshape(B * 4, self.state_dim),
            std_target=0.80,
            cov_weight=0.04,
        )
        l_state = 0.50 * l_state_tcn + 0.25 * l_state_vic

        # ---- 2. 4-Segment Self-Generated Latent State Transition Targets ----
        with torch.no_grad():
            s0 = s_ema[:, 0]  # (B, 256)
            s_masked = s_ema * valid[:, :, None].float()
            s4 = s_masked.reshape(B, 4, 4, self.state_dim).sum(dim=2) / cnt4[:, :, None]  # (B, 4, 256)
            ds_raw = s4 - s0[:, None, :]  # (B, 4, 256)
            ds_rms = (
                (ds_raw.square() * seg_valid[:, :, None]).sum()
                / (seg_valid.sum().clamp_min(1.0) * float(self.state_dim))
            ).sqrt().clamp_min(0.05)
            ds_tgt = ds_raw / ds_rms  # O(1) scale-invariant internal latent target!
            s_end_n = F.normalize(s4[:, 3], dim=-1, eps=1e-6)
            s0_n = F.normalize(s0, dim=-1, eps=1e-6)

        def _dyn_pred_loss(pred_ds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            w = seg_valid[:, :, None]
            denom = seg_valid.sum().clamp_min(1.0)
            mse = ((pred_ds - ds_tgt).square() * w).sum() / (denom * float(self.state_dim))
            cos_l = ((1.0 - F.cosine_similarity(pred_ds, ds_tgt, dim=-1, eps=1e-6)) * seg_valid).sum() / denom
            # End-state hard-negative InfoNCE: predicted s_end MUST beat static s0 & same-ep s_neg!
            pred_end_n = F.normalize(s0 + ds_rms * pred_ds[:, 3], dim=-1, eps=1e-6)
            logits_b = (pred_end_n @ s_end_n.T) / 0.12
            logit_s0 = (pred_end_n * s0_n).sum(dim=-1, keepdim=True) / 0.12
            logit_neg = (pred_end_n * s_neg_n).sum(dim=-1, keepdim=True) / 0.12
            logits_end = torch.cat([logits_b, logit_s0, logit_neg], dim=1)
            l_nce = F.cross_entropy(logits_end, torch.arange(B, device=clip_curr.device))
            return mse + 0.35 * cos_l + 0.25 * l_nce, l_nce.detach()

        z_full_bot = self.lam_full_bot(b_curr.float().reshape(B, -1))
        pred_ds_full = self.lam_full_pred(s0, z_full_bot)
        l_dyn_full, nce_full = _dyn_pred_loss(pred_ds_full)

        z_op = b_curr[:, :, : self.op_dim].float()
        z_op_flat = z_op.reshape(B, self.z_op_dim)
        z_op_bot = self.lam_op_bot(z_op_flat)
        pred_ds_op = self.lam_op_pred(s0, z_op_bot)
        l_dyn_op, nce_op = _dyn_pred_loss(pred_ds_op)

        # ---- 3. Forward-Backward Temporal Reversal Latent Dynamics ----
        l_rev = b_curr.new_zeros(())
        m_rev = min(int(n_rev), B)
        if m_rev >= 8:
            # Reverse frames cleanly (only use fully valid clips or flip valid prefix)
            sub_clip = clip_curr[:m_rev].flip(dims=[1])
            sub_pad = pad_curr[:m_rev].flip(dims=[1]) if pad_curr is not None else None
            # For clips with tail padding, flip puts pads at start -> keep only full clips if enough exist
            if sub_pad is not None and sub_pad.any():
                full_idx = torch.nonzero(~pad_curr.any(dim=1), as_tuple=False).squeeze(-1)
                if len(full_idx) >= 8:
                    sel = full_idx[:m_rev]
                    sub_clip = clip_curr[sel].flip(dims=[1])
                    sub_pad = None
                else:
                    sel = None
            else:
                sel = torch.arange(m_rev, device=clip_curr.device)

            if sel is not None and len(sel) >= 8:
                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if clip_curr.is_cuda
                    else torch.autocast(device_type="cpu", enabled=False)
                )
                with amp_ctx:
                    b_rev = self.local_encoder(sub_clip, clip_pad_mask=None)
                z_rev_op = self.lam_op_bot(self.extract_z_op(b_rev).float())
                with torch.no_grad():
                    s_rev_ema = s_ema[sel].flip(dims=[1])
                    s0_r = s_rev_ema[:, 0]
                    s4_r = s_rev_ema.reshape(len(sel), 4, 4, self.state_dim).mean(dim=2)
                    ds_r_tgt = (s4_r - s0_r[:, None, :]) / ds_rms
                    s_end_rn = F.normalize(s4_r[:, 3], dim=-1, eps=1e-6)
                    s0_rn = F.normalize(s0_r, dim=-1, eps=1e-6)
                pred_ds_r = self.lam_op_pred(s0_r, z_rev_op)
                mse_r = (pred_ds_r - ds_r_tgt).square().mean()
                cos_r = (1.0 - F.cosine_similarity(pred_ds_r, ds_r_tgt, dim=-1, eps=1e-6)).mean()
                pred_end_rn = F.normalize(s0_r + ds_rms * pred_ds_r[:, 3], dim=-1, eps=1e-6)
                logits_r = torch.cat(
                    [(pred_end_rn @ s_end_rn.T) / 0.12, (pred_end_rn * s0_rn).sum(dim=-1, keepdim=True) / 0.12],
                    dim=1,
                )
                nce_r = F.cross_entropy(logits_r, torch.arange(len(sel), device=clip_curr.device))
                l_rev = mse_r + 0.35 * cos_r + 0.25 * nce_r

        # ---- 4. Future-Window Latent Dynamics (prepares smooth, predictable Δz^0 for Stage 2-3!) ----
        with torch.no_grad():
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if clip_curr.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                z_ema_curr = self.extract_z_op(self.local_encoder_ema(clip_curr, clip_pad_mask=pad_curr)).float()
                z_ema_fut = self.extract_z_op(self.local_encoder_ema(clip_fut, clip_pad_mask=pad_fut)).float()
                z_ema_neg = self.extract_z_op(self.local_encoder_ema(clip_neg, clip_pad_mask=pad_neg)).float()
            dz_ema = z_ema_fut - z_ema_curr
            dz_rms = dz_ema.square().mean().sqrt().clamp_min(0.05)
            dz_ema_tgt = dz_ema / dz_rms
            z_fut_n = F.normalize(z_ema_fut, dim=-1, eps=1e-6)
            z_cur_n = F.normalize(z_ema_curr, dim=-1, eps=1e-6)
            z_neg_n = F.normalize(z_ema_neg, dim=-1, eps=1e-6)

        pred_dz_fut = self.lam_future_pred(torch.cat([s0, z_op_bot], dim=-1))
        l_fut_mse = (pred_dz_fut - dz_ema_tgt).square().mean()
        l_fut_cos = (1.0 - F.cosine_similarity(pred_dz_fut, dz_ema_tgt, dim=-1, eps=1e-6)).mean()
        pred_z_fut_n = F.normalize(z_ema_curr + dz_rms * pred_dz_fut, dim=-1, eps=1e-6)
        logits_fut = torch.cat(
            [
                (pred_z_fut_n @ z_fut_n.T) / 0.12,
                (pred_z_fut_n * z_cur_n).sum(dim=-1, keepdim=True) / 0.12,
                (pred_z_fut_n * z_neg_n).sum(dim=-1, keepdim=True) / 0.12,
            ],
            dim=1,
        )
        l_fut_nce = F.cross_entropy(logits_fut, torch.arange(B, device=clip_curr.device))
        l_future = 0.50 * l_fut_mse + 0.25 * l_fut_cos + 0.20 * l_fut_nce

        # ---- 5. Compact Manifold Regularization (exact E36 scale) ----
        l_vic, _, _ = compute_vicreg_loss(z_op, std_target=0.50, cov_weight=0.005)
        l_res_reg = 0.015 * b_curr[:, :, self.op_dim :].float().square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()

        total = (
            l_state
            + 0.70 * l_dyn_full
            + 0.70 * l_dyn_op
            + 0.35 * l_rev
            + 0.35 * l_future
            + 0.04 * l_vic
            + l_res_reg
            + l_op_l2
        )
        stats = {
            "lam_total": total.detach(),
            "lam_state_tcn": l_state_tcn.detach(),
            "lam_dyn_full": l_dyn_full.detach(),
            "lam_dyn_op": l_dyn_op.detach(),
            "lam_end_nce": nce_op.detach(),
            "lam_rev": l_rev.detach(),
            "lam_future": l_future.detach(),
            "lam_vic": l_vic.detach(),
            "lam_ds_rms": ds_rms.detach(),
            "lam_dz_rms": dz_rms.detach(),
        }
        return total, stats

    def compute_anchor_loss(self, z_op: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
        """Lightweight projection anchor loss: ||P(z_theta) - sg(z_0)||^2 / D."""
        pred = self.anchor_proj(z_op.float())
        return (pred - z0.detach().float()).square().mean()

    def compute_anticollapse_reg(self, b_curr: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Moderate Variance / Covariance Anti-Collapse Regularization (`L_reg`)."""
        z_op = b_curr[:, :, : self.op_dim].float()
        z_res = b_curr[:, :, self.op_dim :].float()
        l_vic, l_var, l_cov = compute_vicreg_loss(z_op, std_target=0.50, cov_weight=0.01)
        l_res = 0.015 * z_res.square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()
        total = l_vic + l_res + l_op_l2
        return total, {
            "reg_vic": l_vic.detach(),
            "reg_var": l_var.detach(),
            "reg_cov": l_cov.detach(),
            "reg_res": l_res.detach(),
        }

    def compute_behavioral_metric_loss(
        self,
        z_op_global: torch.Tensor,
        ep_global: torch.Tensor,
        ds_global: torch.Tensor,
        ctx_global: torch.Tensor,
        dz_tgt_global: torch.Tensor,
        *,
        subpool_size: int = 96,
        pos_quantile: float = 0.80,
        neg_quantile: float = 0.35,
        margin: float = 0.25,
        beta: float = 6.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Section 6: Implicit Behavioral Metric Learning from Bidirectional Reuse Utility.

        1. Selects a deterministic stratified sub-pool of `M = min(subpool_size, B_global)`
           samples covering all datasets present in the batch.
        2. Evaluates `U(i, j) = L(i | ∅) - L(i | j)` across all valid cross-episode pairs
           (distributed across DDP ranks under `no_grad` in bf16 -> < 2 ms!).
        3. Builds bidirectional compatibility masks:
             - High-confidence positive: `ep_i != ep_j`, `U(i, j) > 0`, `U(j, i) > 0`,
               `rank(i, j) >= pos_quantile`, `rank(j, i) >= pos_quantile`.
             - High-confidence negative: `ep_i != ep_j`,
               `rank(i, j) <= neg_quantile`, `rank(j, i) <= neg_quantile`.
             - Asymmetric or uncertain pairs: STRICTLY MASKED (neither pulled nor pushed!).
        4. Optimizes raw shared latent cosine `s(i, j) = cos(z_i, z_j)` directly on 1536D `z_op`:
             `softplus(beta * (m - s(i, j^+) + s(i, j^-))) / beta`.
        """
        B_g = z_op_global.shape[0]
        dev = z_op_global.device
        M = min(int(subpool_size), B_g)

        # Stratified deterministic selection across datasets in global batch so DROID, LIBERO, RLBench
        # are all represented in the M x M utility matrix (exact same indices on every DDP rank!)
        with torch.no_grad():
            if M < B_g:
                sel_parts: List[torch.Tensor] = []
                # Keep all non-DROID samples up to 32 (ensuring cross-dataset pairs!) + fill rest with DROID
                non_droid = torch.nonzero(ds_global != 0, as_tuple=False).squeeze(-1)
                droid_idx = torch.nonzero(ds_global == 0, as_tuple=False).squeeze(-1)
                n_nd = min(len(non_droid), min(32, M // 2))
                if n_nd > 0:
                    step_nd = torch.linspace(0, len(non_droid) - 1, n_nd, device=dev).long()
                    sel_parts.append(non_droid[step_nd])
                n_dr = M - sum(len(p) for p in sel_parts)
                if n_dr > 0 and len(droid_idx) > 0:
                    step_dr = torch.linspace(0, len(droid_idx) - 1, min(n_dr, len(droid_idx)), device=dev).long()
                    sel_parts.append(droid_idx[step_dr])
                sel_idx = torch.cat(sel_parts, dim=0)
                M = int(sel_idx.shape[0])
            else:
                sel_idx = torch.arange(B_g, device=dev, dtype=torch.long)

        z_sub = z_op_global[sel_idx].float()  # (M, 1536) — retains gradient on local rank's entries!
        ep_sub = ep_global[sel_idx]
        ctx_sub = ctx_global[sel_idx].detach()
        dz_sub = dz_tgt_global[sel_idx].detach()

        # Distributed M x M utility matrix computation under no_grad (bf16, ~1.5 ms!)
        with torch.no_grad():
            world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
            rank = dist.get_rank() if world_size > 1 else 0
            # Pad M to multiple of world_size for clean equal shard all_gather
            M_pad = int(math.ceil(M / float(world_size)) * world_size)
            per_r = M_pad // world_size
            r_start = rank * per_r
            r_end = min(r_start + per_r, M)

            pred_mod = self.reuse_module.forward_pred
            was_training = pred_mod.training
            pred_mod.eval()  # Deterministic utility without dropout noise!
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if z_sub.is_cuda
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with amp_ctx:
                hc_all = pred_mod.encode_ctx(ctx_sub)  # (M, H)
                hd_all = pred_mod.encode_donor(z_sub.detach())  # (M, H)
                hd_zero = pred_mod.encode_donor(torch.zeros((1, self.z_op_dim), device=dev))  # (1, H)

                # Local shard rows [r_start, r_end)
                U_shard = torch.zeros((per_r, M), device=dev, dtype=torch.float32)
                if r_start < r_end:
                    n_loc = r_end - r_start
                    hc_loc = hc_all[r_start:r_end]  # (n_loc, H)
                    tgt_loc = dz_sub[r_start:r_end]  # (n_loc, 1536)

                    # Null baseline L(i | ∅)
                    pred_null = pred_mod.predict_from_encoded(hc_loc, hd_zero.expand(n_loc, -1))
                    loss_null = self.reuse_module.per_sample_pred_loss(pred_null, tgt_loc)  # (n_loc,)

                    # All pairs (n_loc, M) in chunks of 4096
                    hc_rep = hc_loc[:, None, :].expand(n_loc, M, -1).reshape(n_loc * M, -1)
                    hd_rep = hd_all[None, :, :].expand(n_loc, M, -1).reshape(n_loc * M, -1)
                    tgt_rep = tgt_loc[:, None, :].expand(n_loc, M, -1).reshape(n_loc * M, -1)
                    loss_flat = torch.empty(n_loc * M, device=dev, dtype=torch.float32)
                    chunk = 4096
                    for s in range(0, n_loc * M, chunk):
                        e = min(s + chunk, n_loc * M)
                        p_ij = pred_mod.predict_from_encoded(hc_rep[s:e], hd_rep[s:e])
                        loss_flat[s:e] = self.reuse_module.per_sample_pred_loss(p_ij, tgt_rep[s:e])
                    loss_mat = loss_flat.reshape(n_loc, M)
                    U_shard[:n_loc] = loss_null[:, None] - loss_mat
            if was_training:
                pred_mod.train()

            U_full = ddp_all_gather_no_grad(U_shard)[:M]  # (M, M): U[i, j] = L(i|∅) - L(i|j)

            # Strict cross-episode mask (automatically masks self + same DROID ep across L/R views!)
            valid = ep_sub[:, None] != ep_sub[None, :]
            # Compute per-query percentile rank r[i, j] in [0, 1] over valid candidates
            U_masked = U_full.masked_fill(~valid, -1e9)
            # Rank: number of valid candidates strictly worse than j, divided by (n_valid - 1)
            n_valid = valid.float().sum(dim=1, keepdim=True).clamp_min(2.0)
            # Vectorized argsort-based rank (exact, O(M^2 log M))
            order = torch.argsort(U_masked, dim=1, descending=False)
            ranks = torch.empty_like(U_full)
            src_ranks = torch.arange(M, device=dev, dtype=torch.float32).unsqueeze(0).expand(M, M)
            ranks.scatter_(1, order, src_ranks)
            n_invalid = (~valid).float().sum(dim=1, keepdim=True)
            q_rank = ((ranks - n_invalid) / (n_valid - 1.0)).clamp(0.0, 1.0)

            # Bidirectional high-confidence positive & negative masks; asymmetric/uncertain STRICTLY MASKED!
            hi_dir = valid & (U_full > 0.0) & (q_rank >= float(pos_quantile))
            lo_dir = valid & (q_rank <= float(neg_quantile))

            pos_mask = hi_dir & hi_dir.T  # Both i<-j AND j<-i high utility!
            neg_mask = lo_dir & lo_dir.T  # Both i<-j AND j<-i low utility!
            asym_mask = (hi_dir ^ hi_dir.T) & valid  # Directional-only pairs (kept masked!)

        # Compute raw cosine similarity directly on 1536D z_op!
        zn = F.normalize(z_sub, dim=-1, eps=1e-6)
        S = zn @ zn.T  # (M, M) symmetric cosine in [-1, 1]

        # Vectorized Pairwise Ranking Softplus Loss over valid triplets (i, j^+, j^-)
        # Triplet mask: (M, M, M) = pos_mask[:, :, None] & neg_mask[:, None, :]
        tri_mask = pos_mask[:, :, None] & neg_mask[:, None, :]
        n_tri = tri_mask.float().sum()
        if float(n_tri.item()) > 0.0:
            diff = float(margin) - S[:, :, None] + S[:, None, :]  # (M, M, M)
            losses = F.softplus(float(beta) * diff) / float(beta)
            l_metric = (losses * tri_mask.float()).sum() / n_tri
            with torch.no_grad():
                rank_acc = ((S[:, :, None] > S[:, None, :]) & tri_mask).float().sum() / n_tri
        else:
            l_metric = z_sub.sum() * 0.0
            rank_acc = z_sub.new_zeros(())

        with torch.no_grad():
            n_val_pairs = valid.float().sum().clamp_min(1.0)
            pos_frac = pos_mask.float().sum() / n_val_pairs
            neg_frac = neg_mask.float().sum() / n_val_pairs
            asym_frac = asym_mask.float().sum() / n_val_pairs
            mean_cos_pos = (
                (S * pos_mask.float()).sum() / pos_mask.float().sum().clamp_min(1.0)
                if pos_mask.any()
                else z_sub.new_zeros(())
            )
            mean_cos_neg = (
                (S * neg_mask.float()).sum() / neg_mask.float().sum().clamp_min(1.0)
                if neg_mask.any()
                else z_sub.new_zeros(())
            )
            mean_u_pos = (
                (U_full * pos_mask.float()).sum() / pos_mask.float().sum().clamp_min(1.0)
                if pos_mask.any()
                else z_sub.new_zeros(())
            )
            mean_u_neg = (
                (U_full * neg_mask.float()).sum() / neg_mask.float().sum().clamp_min(1.0)
                if neg_mask.any()
                else z_sub.new_zeros(())
            )

        stats = {
            "metric_loss": l_metric.detach(),
            "metric_rank_acc": rank_acc.detach(),
            "metric_n_triplets": n_tri.detach(),
            "metric_pos_frac": pos_frac.detach(),
            "metric_neg_frac": neg_frac.detach(),
            "metric_asym_masked_frac": asym_frac.detach(),
            "metric_cos_pos": mean_cos_pos.detach(),
            "metric_cos_neg": mean_cos_neg.detach(),
            "metric_u_pos": mean_u_pos.detach(),
            "metric_u_neg": mean_u_neg.detach(),
        }
        return l_metric, stats
