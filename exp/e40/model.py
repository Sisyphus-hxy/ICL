"""E40 Cross-View Behavior Reuse Model.

Subclasses E37BehaviorMetricModel cleanly WITHOUT modifying exp/e37:
  - Preserves exact 42.55M LocalBehaviorEncoder (1536D z_op) and 100% compatibility with
    E37 Stage-1 4K initialization (`stage1_4000.pt`) and downstream policies / E39 eval.
  - Strict zero-shared-camera single-view encoding `encode_single_view(v_ext, pad)`:
      camera-1 (wrist) tokens are zeroed AND masked out in Transformer `src_key_padding_mask`
      so wrist pixels have mathematically 0.0 effect and 0.0 gradient.
  - Cross-View Consistency (`compute_cvc_loss`):
      Directly acts on final 1536D `z_op` (NO discarded projection head) with:
        1. Symmetric Cross-View InfoNCE across 2*B_cv clips [t1; t2] (includes same-episode
           time-mismatched clip t2 as an automatic hard negative)
        2. Explicit Within-Episode Temporal Motion Contrast (cos(z_L1, z_R1) > cos(z_L1, z_R2))
        3. Direct Cosine Alignment (1 - cos(z_L, z_R))
        4. Cross-View Temporal Delta Alignment (1 - cos(Δz_L, Δz_R))
  - Cross-View Reuse (`CrossViewReusePredictor` + `compute_cvr_loss`):
      P(c_R, z_L, tau) -> target_R(tau) and P(c_L, z_R, tau) -> target_L(tau)
      for tau in {4, 8, 15}, where c_R = V_R[:, 0] (initial frame ONLY, zero leakage of
      frames 1..15) and target_R(tau) uses frozen CLIP visual features with stop-gradient
      (parameterized as residual V_hat(tau) = c_R + sigma_tau * Δ_hat(tau)).
  - Old Future Reuse & Metric Loss strictly OFF. Base LAM + VICReg anti-collapse retained
    identically across all 4 ablation variants (Baseline, E40-A, E40-B, E40-C).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e16.video_relations import compute_vicreg_loss
from e37.model import E37BehaviorMetricModel

from . import CVR_TAUS, EMBED_DIM, OP_DIM, Z_OP_DIM


class CrossViewReusePredictor(nn.Module):
    """Predicts target-view frozen visual feature evolution at tau in {4, 8, 15}
    from target-view initial frame context `c_tgt` (768D, frame 0 ONLY) and
    opposite-view behavior latent `z_donor` (1536D).

    Strictly NEVER receives frames 1..15 of the target view.
    Outputs normalized visual residual Δ_hat(tau) of shape `(B, 3, 768)` such that
    `V_hat(tau) = c_tgt + delta_v_rms[k] * Δ_hat[:, k]`.
    """

    def __init__(
        self,
        ctx_dim: int = EMBED_DIM,
        donor_dim: int = Z_OP_DIM,
        out_dim: int = EMBED_DIM,
        num_taus: int = len(CVR_TAUS),
        hidden_dim: int = 1024,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.ctx_dim = int(ctx_dim)
        self.donor_dim = int(donor_dim)
        self.out_dim = int(out_dim)
        self.num_taus = int(num_taus)
        self.hidden_dim = int(hidden_dim)

        self.c_proj = nn.Sequential(
            nn.LayerNorm(self.ctx_dim),
            nn.Linear(self.ctx_dim, hidden_dim),
            nn.GELU(),
        )
        self.z_proj = nn.Sequential(
            nn.LayerNorm(self.donor_dim),
            nn.Linear(self.donor_dim, hidden_dim),
            nn.GELU(),
        )
        self.tau_emb = nn.Parameter(torch.zeros(1, self.num_taus, hidden_dim))
        nn.init.normal_(self.tau_emb, mean=0.0, std=0.02)

        self.film = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def forward(self, c_tgt: torch.Tensor, z_donor: torch.Tensor) -> torch.Tensor:
        """Args:
            c_tgt:   (B, 768) target view initial frame V_tgt[:, 0] ONLY
            z_donor: (B, 1536) opposite view behavior latent z_op
        Returns:
            delta_hat: (B, num_taus, 768) normalized visual change predictions for tau in {4, 8, 15}.
        """
        if c_tgt.ndim != 2 or c_tgt.shape[-1] != self.ctx_dim:
            raise ValueError(f"c_tgt must be (B, {self.ctx_dim}), got {tuple(c_tgt.shape)}")
        if z_donor.ndim != 2 or z_donor.shape[-1] != self.donor_dim:
            raise ValueError(f"z_donor must be (B, {self.donor_dim}), got {tuple(z_donor.shape)}")

        hc = self.c_proj(c_tgt.float()).unsqueeze(1)  # (B, 1, H)
        hz = self.z_proj(z_donor.float()).unsqueeze(1) + self.tau_emb  # (B, K, H)
        gamma, beta = self.film(hz).chunk(2, dim=-1)
        h = hc * (1.0 + 0.5 * torch.tanh(gamma)) + beta + 0.5 * hz
        return self.head(h)  # (B, K, 768)


class E40CrossViewModel(E37BehaviorMetricModel):
    """E40 Cross-View Behavior Reuse model with exact E37 Stage-1 4K compatibility."""

    def __init__(
        self,
        *,
        use_cvc: bool = True,
        use_cvr: bool = True,
        init_seed: int = 42,
        state_dim: int = 256,
        dropout: float = 0.10,
        cvr_hidden_dim: int = 1024,
    ):
        super().__init__(
            init_seed=init_seed,
            state_dim=state_dim,
            top_k_donors=16,
            top1_reuse_weight=0.40,
            init_temp=0.07,
            dropout=dropout,
        )
        self.use_cvc = bool(use_cvc)
        self.use_cvr = bool(use_cvr)
        self.cvr_taus = tuple(int(t) for t in CVR_TAUS)

        # Freeze unused legacy E37 reuse_module cleanly (old Future Reuse strictly OFF)
        for p in self.reuse_module.parameters():
            p.requires_grad_(False)
        self.reuse_module.eval()
        # Keep lightweight linear projection `anchor_proj` (initialized to Identity) for
        # optional mild dual-camera E0 anchor preservation (NEVER applied to single-view z_L/z_R).

        # New E40 Cross-View Reuse Predictor
        self.cvr_predictor = CrossViewReusePredictor(
            ctx_dim=EMBED_DIM,
            donor_dim=self.z_op_dim,
            out_dim=EMBED_DIM,
            num_taus=len(self.cvr_taus),
            hidden_dim=cvr_hidden_dim,
            dropout=dropout,
        )
        if not self.use_cvr:
            for p in self.cvr_predictor.parameters():
                p.requires_grad_(False)

        # Fixed per-horizon RMS scale for frozen CLIP residuals ΔV(tau) = V(tau) - V(0)
        # Calibrated once on DROID train bank (tau=4, 8, 15).
        self.register_buffer(
            "cvr_delta_v_rms",
            torch.tensor([0.225, 0.251, 0.284], dtype=torch.float32),
        )

    def load_e37_stage1_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """Load E37 stage1_4000.pt weights cleanly (leaving new cvr_predictor freshly initialized)."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        bad_missing = [
            k for k in missing if not (k.startswith("cvr_predictor.") or k == "cvr_delta_v_rms")
        ]
        assert not bad_missing, f"Unexpected missing keys loading E37 Stage-1: {bad_missing}"
        assert not unexpected, f"Unexpected extra keys loading E37 Stage-1: {unexpected}"
        for p in self.anchor_encoder.parameters():
            p.requires_grad_(False)
        self.anchor_encoder.eval()
        for p in self.reuse_module.parameters():
            p.requires_grad_(False)
        self.reuse_module.eval()
        # Reset anchor_proj cleanly to identity at Stage-1 handoff
        nn.init.eye_(self.anchor_proj.weight)
        nn.init.zeros_(self.anchor_proj.bias)

    @staticmethod
    def _forward_encoder_with_wrist_mask(
        enc: nn.Module,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
        mask_wrist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward through any `LocalBehaviorEncoder` instance with exact per-sample camera-1
        (wrist) attention masking.

        When `mask_wrist[i] == True`, ALL camera-1 tokens for sample `i` are zeroed AND
        masked in Transformer `src_key_padding_mask`, guaranteeing exact 0.0 wrist influence.
        """
        if mask_wrist is None or not bool(mask_wrist.any().item()):
            return enc(clip_rgb, clip_pad_mask=clip_pad_mask)

        B, L, C, D = clip_rgb.shape
        device = clip_rgb.device
        mw = mask_wrist.to(device=device, dtype=torch.bool)
        if mw.shape != (B,):
            raise ValueError(f"mask_wrist must have shape ({B},), got {tuple(mw.shape)}")

        pad_b = (
            clip_pad_mask.to(device=device, dtype=torch.bool)
            if clip_pad_mask is not None
            else torch.zeros((B, L), device=device, dtype=torch.bool)
        )
        cam_mask = torch.zeros((B, L, C), device=device, dtype=torch.bool)
        cam_mask[:, :, 1] = mw[:, None].expand(B, L)
        full_video_mask = pad_b.unsqueeze(-1) | cam_mask  # (B, L, C)

        # Zero masked tokens BEFORE in_norm as well as AFTER so zero gradient flows to cam-1 inputs
        clip_clean = clip_rgb.masked_fill(full_video_mask.unsqueeze(-1), 0.0)
        x = enc.in_norm(clip_clean)
        x = x + enc.temporal_pos_emb[:, :L, :, :] + enc.camera_emb
        x = x.masked_fill(full_video_mask.unsqueeze(-1), 0.0)

        video_tokens = x.reshape(B, L * C, D)
        lat_tokens = enc.behavior_tokens.expand(B, enc.num_behavior_tokens, D).to(
            dtype=video_tokens.dtype
        )
        lat_pad = torch.zeros((B, enc.num_behavior_tokens), device=device, dtype=torch.bool)
        src_pad = torch.cat([lat_pad, full_video_mask.reshape(B, L * C)], dim=1)
        encoded = enc.transformer(torch.cat([lat_tokens, video_tokens], dim=1), src_key_padding_mask=src_pad)
        return enc.out_norm(encoded[:, : enc.num_behavior_tokens, :])

    def encode_local_with_wrist_mask(
        self,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor] = None,
        mask_wrist: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._forward_encoder_with_wrist_mask(
            self.local_encoder, clip_rgb, clip_pad_mask=clip_pad_mask, mask_wrist=mask_wrist
        )

    def encode_single_view(
        self,
        v_ext: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode single external-camera clip `(B, L, 768)` with camera-1 strictly masked out.
        Returns `b_t` of shape `(B, 4, 768)`. Exact match to E37/E39 `masked_wrist` protocol!"""
        if v_ext.ndim != 3 or v_ext.shape[-1] != EMBED_DIM:
            raise ValueError(f"Expected v_ext (B, L, {EMBED_DIM}), got {tuple(v_ext.shape)}")
        B, L, D = v_ext.shape
        zeros_cam1 = torch.zeros_like(v_ext)
        clip_2cam = torch.stack([v_ext, zeros_cam1], dim=2)  # (B, L, 2, 768)
        all_mask_wrist = torch.ones((B,), device=v_ext.device, dtype=torch.bool)
        return self.encode_local_with_wrist_mask(clip_2cam, clip_pad_mask=pad_mask, mask_wrist=all_mask_wrist)

    def compute_lam_loss_with_wrist_mask(
        self,
        b_curr: torch.Tensor,
        clip_curr: torch.Tensor,
        pad_curr: Optional[torch.Tensor],
        clip_fut: torch.Tensor,
        pad_fut: Optional[torch.Tensor],
        clip_neg: torch.Tensor,
        pad_neg: Optional[torch.Tensor],
        mask_wrist: Optional[torch.Tensor] = None,
        *,
        n_rev: int = 48,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run exact E37 base LAM loss while ensuring `local_encoder` and `local_encoder_ema`
        respect `mask_wrist` identically (and zeroing cam-1 for `state_encoder` on masked clips)."""
        if mask_wrist is None or not bool(mask_wrist.any().item()):
            return self.compute_lam_loss(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg, n_rev=n_rev
            )
        mw = mask_wrist.to(device=clip_curr.device, dtype=torch.bool)
        c_curr = clip_curr.clone()
        c_fut = clip_fut.clone()
        c_neg = clip_neg.clone()
        c_curr[mw, :, 1, :] = 0.0
        c_fut[mw, :, 1, :] = 0.0
        c_neg[mw, :, 1, :] = 0.0

        B, L, C, D = c_curr.shape
        valid = (
            (~pad_curr.to(dtype=torch.bool))
            if pad_curr is not None
            else torch.ones((B, L), device=c_curr.device, dtype=torch.bool)
        )
        val4 = valid.reshape(B, 4, 4).float()
        cnt4 = val4.sum(dim=2).clamp_min(1.0)
        seg_valid = (val4.sum(dim=2) > 0).float()

        # 1. Internal State Encoder TCN
        s_online = self.state_encoder(c_curr)
        with torch.no_grad():
            s_ema = self.state_encoder_ema(c_curr)
            s_neg_ema = self.state_encoder_ema(c_neg[:, 8])

        tcn_anchors = (0, 4, 8, 12)
        l_tcn_acc = b_curr.new_zeros(())
        s_neg_n = F.normalize(s_neg_ema, dim=-1, eps=1e-6)
        for tau in tcn_anchors:
            q_s = F.normalize(s_online[:, tau], dim=-1, eps=1e-6)
            k_pos = F.normalize(s_ema[:, tau + 1], dim=-1, eps=1e-6)
            far_tau = (tau + 10) % L
            k_same_clip_far = F.normalize(s_ema[:, far_tau], dim=-1, eps=1e-6)
            logits_b = (q_s @ k_pos.T) / 0.10
            logit_far = (q_s * k_same_clip_far).sum(dim=-1, keepdim=True) / 0.10
            logit_epneg = (q_s * s_neg_n).sum(dim=-1, keepdim=True) / 0.10
            logits_all = torch.cat([logits_b, logit_far, logit_epneg], dim=1)
            l_tcn_acc = l_tcn_acc + F.cross_entropy(logits_all, torch.arange(B, device=c_curr.device))
        l_state_tcn = l_tcn_acc / float(len(tcn_anchors))
        l_state_vic, _, _ = compute_vicreg_loss(
            s_online[:, [0, 5, 10, 15]].reshape(B * 4, self.state_dim),
            std_target=0.80,
            cov_weight=0.04,
        )
        l_state = 0.50 * l_state_tcn + 0.25 * l_state_vic

        # 2. 4-Segment Self-Generated Latent State Transition Targets
        with torch.no_grad():
            s0 = s_ema[:, 0]
            s_masked = s_ema * valid[:, :, None].float()
            s4 = s_masked.reshape(B, 4, 4, self.state_dim).sum(dim=2) / cnt4[:, :, None]
            ds_raw = s4 - s0[:, None, :]
            ds_rms = (
                (ds_raw.square() * seg_valid[:, :, None]).sum()
                / (seg_valid.sum().clamp_min(1.0) * float(self.state_dim))
            ).sqrt().clamp_min(0.05)
            ds_tgt = ds_raw / ds_rms
            s_end_n = F.normalize(s4[:, 3], dim=-1, eps=1e-6)
            s0_n = F.normalize(s0, dim=-1, eps=1e-6)

        def _dyn_pred_loss(pred_ds: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            w = seg_valid[:, :, None]
            denom = seg_valid.sum().clamp_min(1.0)
            mse = ((pred_ds - ds_tgt).square() * w).sum() / (denom * float(self.state_dim))
            cos_l = ((1.0 - F.cosine_similarity(pred_ds, ds_tgt, dim=-1, eps=1e-6)) * seg_valid).sum() / denom
            pred_end_n = F.normalize(s0 + ds_rms * pred_ds[:, 3], dim=-1, eps=1e-6)
            logits_b = (pred_end_n @ s_end_n.T) / 0.12
            logit_s0 = (pred_end_n * s0_n).sum(dim=-1, keepdim=True) / 0.12
            logit_neg = (pred_end_n * s_neg_n).sum(dim=-1, keepdim=True) / 0.12
            logits_end = torch.cat([logits_b, logit_s0, logit_neg], dim=1)
            l_nce = F.cross_entropy(logits_end, torch.arange(B, device=c_curr.device))
            return mse + 0.35 * cos_l + 0.25 * l_nce, l_nce.detach()

        z_full_bot = self.lam_full_bot(b_curr.float().reshape(B, -1))
        pred_ds_full = self.lam_full_pred(s0, z_full_bot)
        l_dyn_full, _ = _dyn_pred_loss(pred_ds_full)

        z_op = b_curr[:, :, : self.op_dim].float()
        z_op_flat = z_op.reshape(B, self.z_op_dim)
        z_op_bot = self.lam_op_bot(z_op_flat)
        pred_ds_op = self.lam_op_pred(s0, z_op_bot)
        l_dyn_op, nce_op = _dyn_pred_loss(pred_ds_op)

        # 3. Forward-Backward Temporal Reversal (respects mask_wrist!)
        l_rev = b_curr.new_zeros(())
        m_rev = min(int(n_rev), B)
        if m_rev >= 8:
            full_idx = (
                torch.nonzero(~pad_curr.any(dim=1), as_tuple=False).squeeze(-1)
                if (pad_curr is not None and pad_curr.any())
                else torch.arange(B, device=c_curr.device)
            )
            if len(full_idx) >= 8:
                sel = full_idx[:m_rev]
                sub_clip = c_curr[sel].flip(dims=[1])
                sub_mw = mw[sel]
                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if c_curr.is_cuda
                    else torch.autocast(device_type="cpu", enabled=False)
                )
                with amp_ctx:
                    b_rev = self.encode_local_with_wrist_mask(sub_clip, clip_pad_mask=None, mask_wrist=sub_mw)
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
                nce_r = F.cross_entropy(logits_r, torch.arange(len(sel), device=c_curr.device))
                l_rev = mse_r + 0.35 * cos_r + 0.25 * nce_r

        # 4. Future-Window Latent Dynamics strictly OFF in E40 (no future-window prediction!)
        l_future = b_curr.new_zeros(())
        dz_rms = b_curr.new_ones(())

        # 5. Compact Manifold Regularization (exact E37 scale)
        l_vic, _, _ = compute_vicreg_loss(z_op, std_target=0.50, cov_weight=0.005)
        l_res_reg = 0.015 * b_curr[:, :, self.op_dim :].float().square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()

        total = (
            l_state
            + 0.70 * l_dyn_full
            + 0.70 * l_dyn_op
            + 0.35 * l_rev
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

    @staticmethod
    def _hypersphere_uniformity(u: torch.Tensor, t: float = 2.0) -> torch.Tensor:
        """Wang-Isola hypersphere uniformity loss `log E_{i!=j}[exp(-t ||u_i - u_j||^2)]`
        on L2-normalized vectors `u`. Prevents dimensional collapse & anisotropy without
        violent cross-scene repulsion."""
        sq_pdist = torch.pdist(u.float(), p=2).pow(2)
        if sq_pdist.numel() == 0:
            return u.new_zeros((), dtype=torch.float32)
        # Shift by log(N_pairs) via logsumexp - log(N) for exact numerical stability
        n_pairs = float(sq_pdist.numel())
        return torch.logsumexp(-float(t) * sq_pdist, dim=0) - math.log(n_pairs)

    def compute_cvc_loss(
        self,
        z_l1: torch.Tensor,
        z_r1: torch.Tensor,
        z_l2: torch.Tensor,
        z_r2: torch.Tensor,
        *,
        tau_temp: float = 0.15,
        tau_soft_nce: float = 0.20,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Balanced Scene-Invariant Cross-View Consistency directly on final 1536D `z_op`:
          1. Within-Episode 3-Way View-vs-Time Contrast (`l_view_vs_time`, tau=0.15):
             Matches opposite-view same-time `(L1, R1)` against BOTH opposite-view diff-time
             `(L1, R2)` and same-view diff-time `(L1, L2)` — kills static background & viewpoint!
          2. Direct Cross-View Cosine Alignment (`l_align`): `1 - cos(z_L, z_R)` on `z_op`.
          3. Cross-View Temporal Delta Alignment (`l_delta`): `1 - cos(Δz_L, Δz_R)` on `z_op`.
          4. Hypersphere Uniformity (`l_unif`, t=2.0): guarantees high effective rank & low
             anisotropy on the unit sphere without violent cross-scene repulsion!
          5. Gentle Soft Cross-View Contrast (`l_nce_soft`, tau=0.20, small weight 0.15):
             sharpens cross-view L↔R retrieval without collapsing rank or pushing scenes apart.
        """
        B = z_l1.shape[0]
        dev = z_l1.device

        zl1 = z_l1.float()
        zr1 = z_r1.float()
        zl2 = z_l2.float()
        zr2 = z_r2.float()

        Z_L = torch.cat([zl1, zl2], dim=0)  # (2B, 1536)
        Z_R = torch.cat([zr1, zr2], dim=0)  # (2B, 1536)
        u_L = F.normalize(Z_L, dim=-1, eps=1e-6)
        u_R = F.normalize(Z_R, dim=-1, eps=1e-6)
        u_l1, u_l2 = u_L[:B], u_L[B:]
        u_r1, u_r2 = u_R[:B], u_R[B:]

        # 1. Within-Episode 3-Way View-vs-Time Contrast
        sim_l1_r1 = (u_l1 * u_r1).sum(dim=-1)
        sim_l2_r2 = (u_l2 * u_r2).sum(dim=-1)
        sim_l1_r2 = (u_l1 * u_r2).sum(dim=-1)
        sim_l2_r1 = (u_l2 * u_r1).sum(dim=-1)
        sim_l1_l2 = (u_l1 * u_l2).sum(dim=-1)
        sim_r1_r2 = (u_r1 * u_r2).sum(dim=-1)

        t = float(tau_temp)
        zeros_lbl = torch.zeros((B,), device=dev, dtype=torch.long)
        l_a1 = F.cross_entropy(torch.stack([sim_l1_r1, sim_l1_r2, sim_l1_l2], dim=1) / t, zeros_lbl)
        l_a2 = F.cross_entropy(torch.stack([sim_l1_r1, sim_l2_r1, sim_r1_r2], dim=1) / t, zeros_lbl)
        l_a3 = F.cross_entropy(torch.stack([sim_l2_r2, sim_l2_r1, sim_l1_l2], dim=1) / t, zeros_lbl)
        l_a4 = F.cross_entropy(torch.stack([sim_l2_r2, sim_l1_r2, sim_r1_r2], dim=1) / t, zeros_lbl)
        l_view_vs_time = 0.25 * (l_a1 + l_a2 + l_a3 + l_a4)

        # 2. Direct Cross-View Cosine Alignment on z_op
        l_align = (1.0 - (u_L * u_R).sum(dim=-1)).mean()

        # 3. Cross-View Temporal Delta Consistency: Δz_L = z_L2 - z_L1 ≈ Δz_R = z_R2 - z_R1
        dl = zl2 - zl1
        dr = zr2 - zr1
        valid_d = (dl.norm(dim=-1) > 1e-4) & (dr.norm(dim=-1) > 1e-4)
        cos_d = F.cosine_similarity(dl, dr, dim=-1, eps=1e-6)
        if valid_d.any():
            l_delta = (1.0 - cos_d[valid_d]).mean()
            delta_cos_mean = cos_d[valid_d].detach().mean()
        else:
            l_delta = zl1.new_zeros(())
            delta_cos_mean = zl1.new_zeros(())

        # 4. Gentle Hypersphere Uniformity (prevents dimensional collapse cleanly!)
        l_unif = 0.5 * (self._hypersphere_uniformity(u_L, t=2.0) + self._hypersphere_uniformity(u_R, t=2.0))

        # 5. Gentle Soft Cross-View Contrast (tau=0.20, mild weight)
        logits_soft = (u_L @ u_R.T) / float(tau_soft_nce)
        labels_2b = torch.arange(2 * B, device=dev)
        l_nce_soft = 0.5 * (F.cross_entropy(logits_soft, labels_2b) + F.cross_entropy(logits_soft.T, labels_2b))

        total = 0.50 * l_view_vs_time + 0.35 * l_align + 0.35 * l_delta + 0.25 * l_unif + 0.15 * l_nce_soft

        with torch.no_grad():
            same_cos = 0.5 * (sim_l1_r1.mean() + sim_l2_r2.mean())
            mism_cos = 0.5 * (sim_l1_r2.mean() + sim_l2_r1.mean())
            same_view_diff_t = 0.5 * (sim_l1_l2.mean() + sim_r1_r2.mean())
            temp_acc = 0.25 * (
                (sim_l1_r1 > sim_l1_r2).float().mean()
                + (sim_l2_r2 > sim_l2_r1).float().mean()
                + (sim_l1_r1 > sim_l2_r1).float().mean()
                + (sim_l2_r2 > sim_l1_r2).float().mean()
            )
            lr_r1 = (logits_soft.argmax(dim=1) == labels_2b).float().mean()

        stats = {
            "cvc_total": total.detach(),
            "cvc_view_vs_time": l_view_vs_time.detach(),
            "cvc_align": l_align.detach(),
            "cvc_delta": l_delta.detach(),
            "cvc_unif": l_unif.detach(),
            "cvc_nce_soft": l_nce_soft.detach(),
            "cvc_same_cos": same_cos.detach(),
            "cvc_mism_cos": mism_cos.detach(),
            "cvc_sameview_difft": same_view_diff_t.detach(),
            "cvc_temp_margin": (same_cos - mism_cos).detach(),
            "cvc_temp_acc": temp_acc.detach(),
            "cvc_lr_r1": lr_r1.detach(),
            "cvc_delta_cos": delta_cos_mean.detach(),
        }
        return total, stats

    def compute_cvr_loss(
        self,
        v_l1: torch.Tensor,
        v_r1: torch.Tensor,
        v_l2: torch.Tensor,
        v_r2: torch.Tensor,
        z_l1: torch.Tensor,
        z_r1: torch.Tensor,
        z_l2: torch.Tensor,
        z_r2: torch.Tensor,
        *,
        tau_feat_nce: float = 0.12,
        null_weight: float = 0.25,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Bidirectional Cross-View Reuse Loss:
          - P(c_R, z_L, tau) -> target_R(tau)
          - P(c_L, z_R, tau) -> target_L(tau)
        for tau in {4, 8, 15}. Targets are frozen CLIP visual features (strict stop-grad).
        Predictor receives ONLY initial frame c_tgt = V_tgt[:, 0], NEVER frames 1..15!
        """
        V_L = torch.cat([v_l1, v_l2], dim=0).detach().float()  # (2B, 16, 768) stop-grad
        V_R = torch.cat([v_r1, v_r2], dim=0).detach().float()  # (2B, 16, 768) stop-grad
        Z_L = torch.cat([z_l1, z_l2], dim=0).float()  # (2B, 1536) with grad!
        Z_R = torch.cat([z_r1, z_r2], dim=0).float()  # (2B, 1536) with grad!
        N = V_L.shape[0]
        dev = V_L.device
        tau_idx = list(self.cvr_taus)
        rms = self.cvr_delta_v_rms.to(device=dev, dtype=torch.float32).clamp_min(1e-3)[None, :, None]

        # Strictly frame 0 ONLY as context; frozen target residuals with stop-gradient!
        c_L = V_L[:, 0, :].detach()  # (2B, 768)
        c_R = V_R[:, 0, :].detach()  # (2B, 768)
        tgt_L = ((V_L[:, tau_idx, :] - c_L[:, None, :]) / rms).detach()  # (2B, 3, 768)
        tgt_R = ((V_R[:, tau_idx, :] - c_R[:, None, :]) / rms).detach()  # (2B, 3, 768)
        assert not tgt_L.requires_grad and not tgt_R.requires_grad

        labels = torch.arange(N, device=dev)

        def _dir_loss(
            c_tgt: torch.Tensor, z_donor: torch.Tensor, tgt: torch.Tensor
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            pred = self.cvr_predictor(c_tgt, z_donor)  # (N, 3, 768)
            l_mse = (pred - tgt).square().mean()
            cos_sim = F.cosine_similarity(pred, tgt, dim=-1, eps=1e-6)  # (N, 3)
            l_cos = (1.0 - cos_sim).mean()

            # Per-horizon InfoNCE across 2*B_cv (includes same-episode other-time clip!)
            l_nce_acc = pred.new_zeros(())
            for k in range(len(tau_idx)):
                pn = F.normalize(pred[:, k, :], dim=-1, eps=1e-6)
                tn = F.normalize(tgt[:, k, :], dim=-1, eps=1e-6)
                l_nce_acc = l_nce_acc + F.cross_entropy((pn @ tn.T) / float(tau_feat_nce), labels)
            l_nce_feat = l_nce_acc / float(len(tau_idx))

            # Calibrated Null-Donor loss (updates predictor ONLY, ZERO grad into encoder!)
            zeros_d = torch.zeros_like(z_donor)
            pred_null = self.cvr_predictor(c_tgt.detach(), zeros_d)
            l_null_mse = (pred_null - tgt).square().mean()
            cos_null = F.cosine_similarity(pred_null, tgt, dim=-1, eps=1e-6)
            l_null = l_null_mse + 0.25 * (1.0 - cos_null).mean()

            tot = l_mse + 0.35 * l_cos + 0.15 * l_nce_feat + float(null_weight) * l_null

            with torch.no_grad():
                tgt_var = (tgt - tgt.mean(dim=0, keepdim=True)).square().mean(dim=(0, 2)).clamp_min(1e-8)
                mse_k = (pred - tgt).square().mean(dim=(0, 2))
                null_mse_k = (pred_null - tgt).square().mean(dim=(0, 2))
                r2_k = 1.0 - mse_k / tgt_var
                null_r2_k = 1.0 - null_mse_k / tgt_var
            return tot, {
                "mse": l_mse.detach(),
                "null_mse": l_null_mse.detach(),
                "cos": cos_sim.detach().mean(),
                "null_cos": cos_null.detach().mean(),
                "nce": l_nce_feat.detach(),
                "r2": r2_k.mean().detach(),
                "null_r2": null_r2_k.mean().detach(),
                "r2_t4": r2_k[0].detach(),
                "r2_t8": r2_k[1].detach(),
                "r2_t15": r2_k[2].detach(),
            }

        loss_l2r, st_l2r = _dir_loss(c_R, Z_L, tgt_R)
        loss_r2l, st_r2l = _dir_loss(c_L, Z_R, tgt_L)
        total = 0.5 * (loss_l2r + loss_r2l)

        stats = {
            "cvr_total": total.detach(),
            "cvr_mse": 0.5 * (st_l2r["mse"] + st_r2l["mse"]),
            "cvr_null_mse": 0.5 * (st_l2r["null_mse"] + st_r2l["null_mse"]),
            "cvr_mse_gain": 0.5 * ((st_l2r["null_mse"] - st_l2r["mse"]) + (st_r2l["null_mse"] - st_r2l["mse"])),
            "cvr_cos": 0.5 * (st_l2r["cos"] + st_r2l["cos"]),
            "cvr_null_cos": 0.5 * (st_l2r["null_cos"] + st_r2l["null_cos"]),
            "cvr_nce": 0.5 * (st_l2r["nce"] + st_r2l["nce"]),
            "cvr_r2": 0.5 * (st_l2r["r2"] + st_r2l["r2"]),
            "cvr_null_r2": 0.5 * (st_l2r["null_r2"] + st_r2l["null_r2"]),
            "cvr_r2_gain": 0.5 * ((st_l2r["r2"] - st_l2r["null_r2"]) + (st_r2l["r2"] - st_r2l["null_r2"])),
            "cvr_r2_t4": 0.5 * (st_l2r["r2_t4"] + st_r2l["r2_t4"]),
            "cvr_r2_t8": 0.5 * (st_l2r["r2_t8"] + st_r2l["r2_t8"]),
            "cvr_r2_t15": 0.5 * (st_l2r["r2_t15"] + st_r2l["r2_t15"]),
        }
        return total, stats

    def compute_anticollapse_reg_e40(
        self,
        b_lam: torch.Tensor,
        b_cv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Isotropic Full-Rank Anti-Collapse (VICReg variance + covariance + zero-mean centering)
        directly on `z_op` without pushing different scenes apart."""

        def _iso_reg(b_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z_op = b_t[:, :, : self.op_dim].float()
            z_res = b_t[:, :, self.op_dim :].float()
            l_vic, l_var, l_cov = compute_vicreg_loss(z_op, std_target=0.50, cov_weight=0.04)
            z_flat = z_op.reshape(b_t.shape[0], self.z_op_dim)
            l_mean = 0.05 * z_flat.mean(dim=0).square().mean()
            l_res = 0.015 * z_res.square().mean()
            l_op_l2 = 0.003 * z_op.square().mean()
            return l_vic + l_mean + l_res + l_op_l2, l_var.detach(), l_cov.detach()

        reg_lam, v_lam, c_lam = _iso_reg(b_lam)
        if b_cv is not None:
            reg_cv, v_cv, c_cv = _iso_reg(b_cv)
            total = 0.5 * (reg_lam + reg_cv)
            stats = {
                "reg_total": total.detach(),
                "reg_lam": reg_lam.detach(),
                "reg_cv": reg_cv.detach(),
                "reg_var": 0.5 * (v_lam + v_cv),
                "reg_cov": 0.5 * (c_lam + c_cv),
            }
            return total, stats
        return reg_lam, {
            "reg_total": reg_lam.detach(),
            "reg_lam": reg_lam.detach(),
            "reg_cv": reg_lam.new_zeros(()),
            "reg_var": v_lam,
            "reg_cov": c_lam,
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
        lam_mask_wrist: Optional[torch.Tensor],
        cv_v_l1: Optional[torch.Tensor],
        cv_v_r1: Optional[torch.Tensor],
        cv_pad1: Optional[torch.Tensor],
        cv_v_l2: Optional[torch.Tensor],
        cv_v_r2: Optional[torch.Tensor],
        cv_pad2: Optional[torch.Tensor],
        w_lam: float,
        w_cvc: float,
        w_cvr: float,
        w_reg: float,
        w_anchor: float = 0.0,
    ) -> Dict[str, Any]:
        """Unified E40 forward pass across all 4 ablation variants (old Future Reuse & Metric OFF)."""
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if clip_curr.is_cuda
            else torch.autocast(device_type="cpu", enabled=False)
        )

        # 1. Multi-source base LAM forward (identical across all 4 variants!)
        with amp_ctx:
            b_curr = self.encode_local_with_wrist_mask(clip_curr, pad_curr, mask_wrist=lam_mask_wrist)
        self._last_b_curr = b_curr
        zero = b_curr.new_zeros((), dtype=torch.float32)

        if w_lam > 0.0:
            raw_lam, lam_stats = self.compute_lam_loss_with_wrist_mask(
                b_curr, clip_curr, pad_curr, clip_fut, pad_fut, clip_neg, pad_neg,
                mask_wrist=lam_mask_wrist, n_rev=48,
            )
            weighted_lam = float(w_lam) * raw_lam
        else:
            raw_lam = zero
            weighted_lam = zero
            lam_stats = {"lam_state_tcn": zero, "lam_end_nce": zero, "lam_future": zero}

        # 2. Cross-View DROID Zero-Wrist Forward (shared Encoder on V_L and V_R at t1 & t2)
        run_cv = (self.use_cvc and w_cvc > 0.0) or (self.use_cvr and w_cvr > 0.0)
        b_cv_all: Optional[torch.Tensor] = None
        raw_cvc = zero
        weighted_cvc = zero
        raw_cvr = zero
        weighted_cvr = zero
        cvc_stats: Dict[str, torch.Tensor] = {
            "cvc_same_cos": zero,
            "cvc_mism_cos": zero,
            "cvc_temp_margin": zero,
            "cvc_temp_acc": zero,
            "cvc_lr_r1": zero,
            "cvc_delta_cos": zero,
        }
        cvr_stats: Dict[str, torch.Tensor] = {
            "cvr_mse": zero,
            "cvr_null_mse": zero,
            "cvr_mse_gain": zero,
            "cvr_r2": zero,
            "cvr_null_r2": zero,
            "cvr_r2_gain": zero,
            "cvr_cos": zero,
            "cvr_null_cos": zero,
        }

        if run_cv:
            assert cv_v_l1 is not None and cv_v_r1 is not None
            assert cv_v_l2 is not None and cv_v_r2 is not None
            B_cv = cv_v_l1.shape[0]
            # Batch all 4 single-view tensors into ONE efficient Transformer forward pass!
            v_all = torch.cat([cv_v_l1, cv_v_r1, cv_v_l2, cv_v_r2], dim=0).float()
            pad_all = (
                torch.cat([cv_pad1, cv_pad1, cv_pad2, cv_pad2], dim=0)
                if (cv_pad1 is not None and cv_pad2 is not None)
                else None
            )
            with amp_ctx:
                b_cv_all = self.encode_single_view(v_all, pad_mask=pad_all)
            z_cv_all = self.extract_z_op(b_cv_all).float()
            z_l1, z_r1, z_l2, z_r2 = z_cv_all.split(B_cv, dim=0)

            if self.use_cvc and w_cvc > 0.0:
                raw_cvc, cvc_stats = self.compute_cvc_loss(z_l1, z_r1, z_l2, z_r2)
                weighted_cvc = float(w_cvc) * raw_cvc

            if self.use_cvr and w_cvr > 0.0:
                raw_cvr, cvr_stats = self.compute_cvr_loss(
                    cv_v_l1, cv_v_r1, cv_v_l2, cv_v_r2, z_l1, z_r1, z_l2, z_r2
                )
                weighted_cvr = float(w_cvr) * raw_cvr

        # 3. Anti-Collapse Regularization (active in ALL 4 variants!)
        if w_reg > 0.0:
            raw_reg, reg_stats = self.compute_anticollapse_reg_e40(b_curr, b_cv_all)
            weighted_reg = float(w_reg) * raw_reg
        else:
            raw_reg = zero
            weighted_reg = zero
            reg_stats = {"reg_total": zero}

        # 4. Mild Dual-Camera Linear-Projection Anchor Preservation (applied ONLY to dual-camera
        #    LAM clips `~lam_mask_wrist`, NEVER to single-view z_L/z_R; identical across all 4 variants!)
        raw_anc = zero
        weighted_anc = zero
        if w_anchor > 0.0:
            dual_sel = (
                (~lam_mask_wrist.to(device=clip_curr.device, dtype=torch.bool))
                if lam_mask_wrist is not None
                else torch.ones((clip_curr.shape[0],), device=clip_curr.device, dtype=torch.bool)
            )
            if dual_sel.any():
                with torch.no_grad():
                    self.anchor_encoder.eval()
                    pad_d = pad_curr[dual_sel] if pad_curr is not None else None
                    with amp_ctx:
                        z0_dual = self.extract_z_op(
                            self.anchor_encoder(clip_curr[dual_sel], clip_pad_mask=pad_d)
                        ).float()
                z_op_dual = self.extract_z_op(b_curr[dual_sel]).float()
                raw_anc = self.compute_anchor_loss(z_op_dual, z0_dual)
                weighted_anc = float(w_anchor) * raw_anc

        total_loss = weighted_lam + weighted_cvc + weighted_cvr + weighted_reg + weighted_anc
        return {
            "total_loss": total_loss,
            "b_curr": b_curr,
            "b_cv_all": b_cv_all,
            "raw_lam": raw_lam,
            "weighted_lam": weighted_lam,
            "raw_cvc": raw_cvc,
            "weighted_cvc": weighted_cvc,
            "raw_cvr": raw_cvr,
            "weighted_cvr": weighted_cvr,
            "raw_reg": raw_reg,
            "weighted_reg": weighted_reg,
            "raw_anc": raw_anc,
            "weighted_anc": weighted_anc,
            "lam_stats": lam_stats,
            "cvc_stats": cvc_stats,
            "cvr_stats": cvr_stats,
            "reg_stats": reg_stats,
        }
