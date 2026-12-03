"""E29 Unified Behavioral Representation Model & Compatibility Loss.

Wraps the exact G2 CV-Geo URBE architecture (`URBEModel`, 42.55M `LocalBehaviorEncoder`,
`compact_manifold=True`, `op_dim=384`) and adds the lightweight `DirectedCompatibilityHead`
(`P_q`, `P_k`, bounded skew-bilinear scorer `s(A <- B)`) whose Pairwise Ranking Loss
gradients flow DIRECTLY into `LocalBehaviorEncoder` (`z_op = b_t[:, :, :384]`).

All 4 cells of the 2x2 factorial share:
  - Bit-identical `LocalBehaviorEncoder` initialization per seed
  - Identical CV-Geo geometric anchoring (`LinearCVCCAEncoder`)
  - Identical `CompactLAM` state-change backbone & regularization
  - Matched pretraining capacity (`match_params_no_reuse=True` when `use_reuse=False`)
  - Identical `(M, 4, 768)` behavior token output interface (100% compatible with E20/E21/E22/E24/E28)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.train import seed_everything
from e16.video_relations import compute_clip_state_change_targets
from e18.models import URBEModel

from . import (
    COMPAT_ADAPTER_DIM,
    COMPAT_PROJ_DIM,
    COMPAT_SKEW_RANK,
    OP_DIM,
    Z_OP_DIM,
)


class DirectedCompatibilityHead(nn.Module):
    """Lightweight directed relation projection heads P_q, P_k and bounded skew scorer.

    Computes:
      h_q(z) = normalize(W_shared(LN(z_op)) + dq(z_op)) in S^{d-1}
      h_k(z) = normalize(W_shared(LN(z_op)) + dk(z_op)) in S^{d-1}
      s(A <- B) = h_q(A) . h_k(B) + alpha_skew * (u_hat(h_q(A)) . v_hat(h_k(B))
                                                 - v_hat(h_q(A)) . u_hat(h_k(B)))
    Properties:
      - Lightweight (~0.85M params, ~2% of 42.55M LocalBehaviorEncoder).
      - Shared linear projection `W_shared` directly shapes the `z_op` manifold via clean
        backpropagation into `LocalBehaviorEncoder`.
      - Strictly zero self-bias (`s_skew(h, h) == 0`) and bounded asymmetry (`|alpha| <= max_skew_alpha`).
      - Exact factorized inner product `Q_ret(A) . K_ret(B)` for O(1)-matmul 210k retrieval.
    """

    def __init__(
        self,
        z_op_dim: int = Z_OP_DIM,
        proj_dim: int = COMPAT_PROJ_DIM,
        adapter_dim: int = COMPAT_ADAPTER_DIM,
        skew_rank: int = COMPAT_SKEW_RANK,
        dropout: float = 0.10,
        max_skew_alpha: float = 0.10,
    ):
        super().__init__()
        self.z_op_dim = int(z_op_dim)
        self.proj_dim = int(proj_dim)
        self.adapter_dim = int(adapter_dim)
        self.skew_rank = int(skew_rank)
        self.max_skew_alpha = float(max_skew_alpha)

        self.in_ln = nn.LayerNorm(self.z_op_dim)
        self.shared_proj = nn.Linear(self.z_op_dim, self.proj_dim)

        # Lightweight asymmetric role adapters (query role A vs donor role B)
        self.q_fc1 = nn.Linear(self.z_op_dim, self.adapter_dim)
        self.q_drop = nn.Dropout(dropout)
        self.q_fc2 = nn.Linear(self.adapter_dim, self.proj_dim, bias=False)
        nn.init.normal_(self.q_fc2.weight, mean=0.0, std=0.01)

        self.k_fc1 = nn.Linear(self.z_op_dim, self.adapter_dim)
        self.k_drop = nn.Dropout(dropout)
        self.k_fc2 = nn.Linear(self.adapter_dim, self.proj_dim, bias=False)
        nn.init.normal_(self.k_fc2.weight, mean=0.0, std=0.01)

        # Bounded skew-symmetric bilinear interaction
        self.skew_u = nn.Linear(self.proj_dim, self.skew_rank, bias=False)
        self.skew_v = nn.Linear(self.proj_dim, self.skew_rank, bias=False)
        nn.init.orthogonal_(self.skew_u.weight)
        nn.init.orthogonal_(self.skew_v.weight)
        self.raw_skew_alpha = nn.Parameter(torch.tensor(math.atanh(0.20), dtype=torch.float32))

    @property
    def skew_alpha(self) -> torch.Tensor:
        return self.max_skew_alpha * torch.tanh(self.raw_skew_alpha)

    def project(self, z_op: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project `z_op` `(..., 4, 384)` or `(..., 1536)` -> `(h_q, h_k)` on `S^{proj_dim-1}`."""
        zf = z_op.float().reshape(-1, self.z_op_dim)
        zn = self.in_ln(zf)
        base = self.shared_proj(zn)
        dq = self.q_fc2(self.q_drop(F.gelu(self.q_fc1(zn))))
        dk = self.k_fc2(self.k_drop(F.gelu(self.k_fc1(zn))))
        h_q = F.normalize(base + dq, dim=-1, eps=1e-6)
        h_k = F.normalize(base + dk, dim=-1, eps=1e-6)
        return h_q, h_k

    def score_matrix(self, h_q: torch.Tensor, h_k: torch.Tensor) -> torch.Tensor:
        """Compute exact directed compatibility matrix `S[i, j] = s(i <- j)`."""
        sim = h_q @ h_k.T
        alpha = self.skew_alpha
        uq = F.normalize(self.skew_u(h_q), dim=-1, eps=1e-6)
        vq = F.normalize(self.skew_v(h_q), dim=-1, eps=1e-6)
        uk = F.normalize(self.skew_u(h_k), dim=-1, eps=1e-6)
        vk = F.normalize(self.skew_v(h_k), dim=-1, eps=1e-6)
        skew = (uq @ vk.T) - (vq @ uk.T)
        return sim + alpha * skew

    def pack_retrieval_vectors(self, h_q: torch.Tensor, h_k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Factorize `score_matrix(h_q, h_k) == Q_ret @ K_ret.T` exactly."""
        alpha = self.skew_alpha
        uq = F.normalize(self.skew_u(h_q), dim=-1, eps=1e-6)
        vq = F.normalize(self.skew_v(h_q), dim=-1, eps=1e-6)
        uk = F.normalize(self.skew_u(h_k), dim=-1, eps=1e-6)
        vk = F.normalize(self.skew_v(h_k), dim=-1, eps=1e-6)
        q_ret = torch.cat([h_q, alpha * uq, -alpha * vq], dim=-1)
        k_ret = torch.cat([h_k, vk, uk], dim=-1)
        return q_ret, k_ret


class E29BehaviorModel(nn.Module):
    """Unified E29 2x2 Pretraining Model wrapping exact G2 CV-Geo URBE + optional CompatibilityHead."""

    def __init__(
        self,
        *,
        use_reuse: bool,
        use_compat: bool,
        init_seed: int = 42,
        top_k_donors: int = 16,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        compat_proj_dim: int = COMPAT_PROJ_DIM,
        compat_adapter_dim: int = COMPAT_ADAPTER_DIM,
        compat_skew_rank: int = COMPAT_SKEW_RANK,
        max_skew_alpha: float = 0.10,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.use_reuse = bool(use_reuse)
        self.use_compat = bool(use_compat)
        self.op_dim = OP_DIM

        # Guarantee BIT-IDENTICAL LocalBehaviorEncoder initialization across all 4 cells (A/B/C/D)!
        seed_everything(int(init_seed))
        self.urbe = URBEModel(
            compact_manifold=True,
            op_dim=OP_DIM,
            use_reuse=self.use_reuse,
            top_k_donors=top_k_donors,
            top1_reuse_weight=top1_reuse_weight,
            init_temp=init_temp,
            coverage_mode="cross_demo_unmasked",
            predict_motion=False,
            match_params_no_reuse=True,
            dropout=dropout,
        )

        # Compatibility head is constructed AFTER URBEModel so it NEVER perturbs URBEModel's RNG init!
        self.compat_head: Optional[DirectedCompatibilityHead] = None
        if self.use_compat:
            seed_everything(int(init_seed) + 29000)
            self.compat_head = DirectedCompatibilityHead(
                z_op_dim=Z_OP_DIM,
                proj_dim=compat_proj_dim,
                adapter_dim=compat_adapter_dim,
                skew_rank=compat_skew_rank,
                dropout=dropout,
                max_skew_alpha=max_skew_alpha,
            )

    @property
    def local_encoder(self) -> nn.Module:
        return self.urbe.local_encoder

    @property
    def reuse_module(self) -> Optional[nn.Module]:
        return self.urbe.reuse_module

    def encode_local_behavior(
        self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.urbe.encode_local_behavior(clip_rgb, clip_pad_mask)

    def predict_state_change_from_b(
        self, v0: torch.Tensor, b_t: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.urbe.predict_state_change_from_b(v0, b_t)

    @torch.no_grad()
    def compute_online_transfer_excess_matrix(
        self,
        z_op: torch.Tensor,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute `B x B` online directed forward transfer excess error `Exc(i <- j)`
        using THIS model's own detached `lam_dyn_proj + lam_dyn_pred` (ZERO external G2!).

        `Exc(i <- j) = MSE(F(v0_i, z_op_j), dv_i) - MSE(F(v0_i, z_op_i), dv_i)`.
        Identical in both Cell C (Reuse=OFF) and Cell D (Reuse=ON).
        """
        B = z_op.shape[0]
        tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
        v0 = tgts["v0"].float()  # (B, 2, 768)
        dv = tgts["delta_v_seg"].float()  # (B, 4, 2, 768)
        sv = tgts["seg_valid"].float()  # (B, 4)

        u_dyn = self.urbe.lam_dyn_proj(z_op.detach().float().reshape(B, -1))  # (B, 256)
        # Evaluate all B*B pairs in chunks of 4096 to keep peak memory tiny
        v0_rep = v0[:, None, :, :].expand(B, B, 2, 768).reshape(B * B, 2, 768)
        u_rep = u_dyn[None, :, :].expand(B, B, -1).reshape(B * B, -1)
        dv_rep = dv[:, None, :, :, :].expand(B, B, 4, 2, 768).reshape(B * B, 4, 2, 768)
        sv_rep = sv[:, None, :].expand(B, B, 4).reshape(B * B, 4)

        mse_flat = torch.empty(B * B, device=z_op.device, dtype=torch.float32)
        chunk = 4096
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if z_op.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            for s in range(0, B * B, chunk):
                e = min(s + chunk, B * B)
                pdv, _ = self.urbe.lam_dyn_pred(v0_rep[s:e], u_rep[s:e])
                sq = (pdv.float() - dv_rep[s:e]).square().mean(dim=(2, 3))  # (c, 4)
                mse_flat[s:e] = (sq * sv_rep[s:e]).sum(dim=1) / sv_rep[s:e].sum(dim=1).clamp_min(1.0)
        mse_mat = mse_flat.reshape(B, B)
        self_mse = torch.diag(mse_mat)[:, None]
        return mse_mat - self_mse

    def compute_compat_loss(
        self,
        b_s5: torch.Tensor,
        s5_batch: Dict[str, torch.Tensor],
        *,
        use_online_dir: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute multi-factor directed Pairwise Ranking Loss on S5 batch `(B_c, 4, 768)`.

        Gradients flow DIRECTLY through `z_op = b_s5[:, :, :384]` into `LocalBehaviorEncoder`!
        Never touches `z_res = b_s5[:, :, 384:]`.
        """
        assert self.compat_head is not None
        z_op = b_s5[:, :, : self.op_dim].float()
        B = z_op.shape[0]
        h_q, h_k = self.compat_head.project(z_op)
        S = self.compat_head.score_matrix(h_q, h_k)  # (B, B): S[i, j] = s(i <- j)

        with torch.no_grad():
            ep = s5_batch["ep_ids"]
            phi = s5_batch["phi"]
            gp = s5_batch["grip_phase"]
            ct = s5_batch["contact_state"]
            mag = s5_batch["move_mag"]
            mdir = s5_batch["move_dir"]
            ez = s5_batch["ee_z"]
            ori = s5_batch["ee_ori"]
            gw = s5_batch["gw_mid"]
            vag = s5_batch["v0_agent"]
            vwr = s5_batch["v0_wrist"]
            vbo = s5_batch["v0_both"]

            diff_ep = ep[:, None] != ep[None, :]
            d_act = torch.cdist(phi, phi, p=2)
            dir_c = mdir @ mdir.T
            both_mov = (mag[:, None] > 0.08) & (mag[None, :] > 0.08)
            dir_pen = torch.where(both_mov, F.relu(0.30 - dir_c), torch.zeros_like(dir_c))

            dz = (ez[:, None] - ez[None, :]).abs()
            ori_c = ori @ ori.T
            dgw = (gw[:, None] - gw[None, :]).abs()
            ag_c = vag @ vag.T
            wr_c = vwr @ vwr.T
            v0_c = vbo @ vbo.T

            x_scene = diff_ep & (ag_c <= 0.82)
            same_gp = gp[:, None] == gp[None, :]
            same_ct = ct[:, None] == ct[None, :]

            geo_cost = (
                (dz / 0.12).clamp_max(2.0)
                + (1.0 - ori_c).clamp(0.0, 2.0) * 2.5
                + (dgw / 0.03).clamp_max(2.0) * 0.7
                + (1.0 - wr_c).clamp(0.0, 2.0) * 0.6
            )
            phase_pen = (~same_gp).float() * 1.0 + (same_gp & (~same_ct)).float() * 0.45

            # Online directional visual transfer excess error (strictly from this model's own detached head!)
            if use_online_dir:
                exc_ab = self.compute_online_transfer_excess_matrix(
                    z_op, s5_batch["clip_rgb"], s5_batch["clip_pad_mask"]
                )
                exc_ba = exc_ab.T
                exc_term = exc_ab.clamp(0.0, 0.15) * 2.5
            else:
                exc_ab = torch.zeros((B, B), device=z_op.device, dtype=torch.float32)
                exc_ba = exc_ab
                exc_term = exc_ab

            # Multi-factor compatibility cost (lower = more compatible; preserves context & direction!)
            cost = d_act + 0.50 * phase_pen + 0.25 * geo_cost + 0.30 * dir_pen + exc_term

            # 1. Cross-scene compatible positives
            pos_mask = (
                x_scene
                & (d_act <= 0.48)
                & same_gp
                & same_ct
                & (dz <= 0.12)
                & (ori_c >= 0.80)
                & (dgw <= 0.025)
                & ((~both_mov) | (dir_c >= 0.25))
            )
            # 2. HN1: Visually similar, different behavior
            hn1_mask = (
                diff_ep
                & ((ag_c >= 0.80) | (v0_c >= 0.72))
                & ((d_act >= 0.60) | (~same_gp) | (both_mov & (dir_c <= 0.0)))
            )
            # 3. HN2: Action similar, conflicting phase/contact or interaction geometry
            hn2_mask = (
                diff_ep
                & (d_act <= 0.55)
                & ((~same_gp) | (~same_ct) | (dz > 0.10) | (ori_c < 0.80) | (dgw > 0.025))
            )

        # Pairwise Ranking Loss: max(0, margin - s(i <- pos) + s(i <- neg))
        s_pos = S[:, :, None]  # (B, B, 1)
        s_neg = S[:, None, :]  # (B, 1, B)

        v_p1 = pos_mask[:, :, None] & hn1_mask[:, None, :]
        l_hn1 = (F.relu(0.25 - s_pos + s_neg) * v_p1.float()).sum() / v_p1.float().sum().clamp_min(1.0)

        v_p2 = pos_mask[:, :, None] & hn2_mask[:, None, :]
        l_hn2 = (F.relu(0.16 - s_pos + s_neg) * v_p2.float()).sum() / v_p2.float().sum().clamp_min(1.0)

        # Fine-grained multi-factor ordered pairwise ranking across all cross-episode candidates
        valid_c = diff_ep
        pair_valid = valid_c[:, :, None] & valid_c[:, None, :]
        delta_c = cost[:, None, :] - cost[:, :, None]  # >0 when col p is strictly better than col q
        valid_ord = pair_valid & (delta_c > 0.05)
        margin_ord = (0.30 * delta_c).clamp(0.02, 0.25)

        # Emphasize top-8 lowest-cost candidates per anchor (2x weight)
        cost_masked = cost.masked_fill(~valid_c, 1e6)
        k_top = min(8, max(B - 1, 1))
        c_thresh = torch.topk(cost_masked, k=k_top, dim=1, largest=False).values[:, -1:]
        top_p = (cost_masked <= c_thresh).float()[:, :, None]
        pair_w = (1.0 + top_p) * valid_ord.float()
        l_fine = (F.relu(margin_ord - s_pos + s_neg) * pair_w).sum() / pair_w.sum().clamp_min(1.0)

        # Contextual directionality pairwise ranking (A<-B vs B<-A)
        l_dir = S.new_zeros(())
        if use_online_dir:
            delta_s = S - S.T  # positive => model prefers i <- j
            delta_e = exc_ba - exc_ab  # positive => i <- j actually has lower excess transfer error
            plausible = diff_ep & (d_act <= 0.55) & same_gp & (delta_e.abs() > 0.002)
            if plausible.any():
                y_sign = torch.sign(delta_e)
                m_dir = (2.0 * delta_e.abs()).clamp(0.01, 0.10)
                l_dir = (F.relu(m_dir - y_sign * delta_s) * plausible.float()).sum() / plausible.float().sum().clamp_min(1.0)

        l_total = 0.45 * l_hn1 + 0.35 * l_hn2 + 1.00 * l_fine + 0.35 * l_dir
        stats = {
            "compat_total": l_total.detach(),
            "compat_hn1": l_hn1.detach(),
            "compat_hn2": l_hn2.detach(),
            "compat_fine": l_fine.detach(),
            "compat_dir": l_dir.detach(),
            "compat_skew_alpha": self.compat_head.skew_alpha.detach(),
            "compat_n_p1": v_p1.float().sum().detach(),
            "compat_n_p2": v_p2.float().sum().detach(),
        }
        return l_total, stats

    def compute_unlabeled_compat_reg_loss(
        self,
        b_u: torch.Tensor,
        ep_u: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Anti-rank-collapse, zero-mean, anti-hubness, and Q/K calibration regularization
        computed strictly on the UNLABELED V100 batch (`B=256`, zero actions!).

        Protects latent rank, prevents hub collapse, and keeps Q/K geometry well-calibrated
        across all 13,995 videos (not just the 700 S5 episodes).
        """
        assert self.compat_head is not None
        z_op = b_u[:, :, : self.op_dim].float()
        B = z_op.shape[0]
        h_q, h_k = self.compat_head.project(z_op)
        S = self.compat_head.score_matrix(h_q, h_k)

        eye = torch.eye(B, device=z_op.device, dtype=torch.bool)
        off = ~eye
        valid = (ep_u[:, None] != ep_u[None, :]) & off

        # 1. Spectral effective rank preservation on both h_q and h_k (reference: normalized z_op Gram)
        with torch.no_grad():
            zn = F.normalize(z_op.reshape(B, -1), dim=-1, eps=1e-6)
            gram_ref = (zn @ zn.T)[off].square().mean()
        gram_q = (h_q @ h_q.T)[off].square().mean()
        gram_k = (h_k @ h_k.T)[off].square().mean()
        l_erank = (
            F.relu(gram_q - 1.05 * gram_ref)
            + F.relu(gram_k - 1.05 * gram_ref)
            + 0.15 * (gram_q + gram_k)
        )

        # 2. Zero-mean centering (prevents global cone collapse)
        l_mean = h_q.mean(dim=0).square().sum() + h_k.mean(dim=0).square().sum()

        # 3. Anti-hubness column load balancing + marginal attractiveness variance suppression
        logits_h = (S / 0.10).masked_fill(~valid, -1e4)
        W_h = torch.softmax(logits_h, dim=1)
        col_p = W_h.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_p * torch.log(col_p * float(B))).sum()

        vf = valid.float()
        b_q = (S * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
        b_k = (S * vf).sum(dim=0) / vf.sum(dim=0).clamp_min(1.0)
        l_marg = b_k.var(unbiased=False) + (b_q - b_k).var(unbiased=False)

        # 4. Q/K subspace alignment (keeps asymmetry bounded & well-calibrated)
        l_qk = (1.0 - (h_q * h_k).sum(dim=-1)).mean()

        l_reg = 2.0 * l_erank + 0.50 * l_mean + 0.15 * l_bal + 2.5 * l_marg + 0.50 * l_qk
        stats = {
            "reg_total": l_reg.detach(),
            "reg_erank": l_erank.detach(),
            "reg_mean": l_mean.detach(),
            "reg_bal": l_bal.detach(),
            "reg_marg": l_marg.detach(),
            "reg_qk": l_qk.detach(),
        }
        return l_reg, stats
