"""E19 Controlled Models for Reuse Mechanism, Relation Scaling, Large-Scale Queues & External Baselines.

All pure-video pretraining models share the EXACT same 42.55M `LocalBehaviorEncoder` initialized
from scratch and strictly forbid GT action supervision (`actions_10d is None`).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e9 import EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e9.stage1_local_model import LocalBehaviorEncoder
from e12.action_attributes import pairwise_cosine_sim
from e16 import MOTION_FEAT_DIM
from e16.video_relations import (
    ConditionalStateChangePredictor,
    compute_clip_state_change_targets,
    compute_vicreg_loss,
    compute_video_derived_displacement_loss,
)


def _off_diag_mask(n: int, device: torch.device) -> torch.Tensor:
    return ~torch.eye(n, device=device, dtype=torch.bool)


class ControlledReuseModule(nn.Module):
    """Unified Cross-Demo Reuse Module extended with E19 Pillar 2/3/4 scientific controls:

      - Pillar 2 (Reuse Mechanism & Minimal Fixes):
          * Explicit `use_cycle` / `use_equiv` switches
          * `cycle_stop_grad_encoder`: backprops `L_cycle` ONLY into `forward_pred` (ZERO grad to encoder!)
          * `cycle_mode`: `"cosine"` (E18) vs `"infonce"` (contrastive cycle preventing rank collapse)
          * `pred_v0_dropout`: randomly drops/masks `v0` inside `forward_pred` to prevent v0 shortcuts
      - Pillar 3 (Relation Scaling & Matchability Decoupling):
          * `pool_selection_mode`: `"random"`, `"video_high_match"`, `"video_low_match_pruned"`,
            `"anti_scene"`, `"pro_scene"`, `"compute_padded"`
      - Pillar 4 (Large-Scale Relation Learning beyond batch size):
          * `queue_mode`: `"none"`, `"fifo"`, `"online_rt"` (real-time fresh online encoding),
            `"moco"` (momentum encoder queue up to M=4096)
          * `confidence_filter_mode`: `"none"` vs `"soft_median"` (filters low-confidence matches)
    """

    def __init__(
        self,
        z_route_dim: int,
        *,
        z_pred_dim: Optional[int] = None,
        proj_dim: int = 256,
        hidden_dim: int = 1024,
        predict_motion: bool = False,
        coverage_mode: str = "cross_demo_unmasked",
        top_k_donors: Optional[int] = 16,
        init_temp: float = 0.07,
        top1_reuse_weight: float = 0.40,
        vic_std_target: float = 0.50,
        vic_cov_weight: float = 0.005,
        donor_pool_size: Optional[int] = None,
        pool_selection_mode: str = "random",
        prune_top_k: int = 32,
        compute_pad_size: int = 256,
        queue_mode: str = "none",
        memory_queue_size: int = 0,
        confidence_filter_mode: str = "none",
        pred_v0_dropout: float = 0.0,
        cycle_mode: str = "cosine",
        cycle_stop_grad_encoder: bool = False,
        cycle_weight: float = 0.15,
        equiv_weight: float = 0.35,
    ):
        super().__init__()
        self.z_route_dim = int(z_route_dim)
        self.z_pred_dim = int(z_pred_dim) if z_pred_dim is not None else int(z_route_dim)
        self.proj_dim = int(proj_dim)
        self.coverage_mode = str(coverage_mode)
        self.top_k_donors = int(top_k_donors) if top_k_donors is not None else None
        self.top1_reuse_weight = float(top1_reuse_weight)
        self.vic_std_target = float(vic_std_target)
        self.vic_cov_weight = float(vic_cov_weight)
        self.donor_pool_size = int(donor_pool_size) if donor_pool_size is not None else None
        self.pool_selection_mode = str(pool_selection_mode)
        self.prune_top_k = int(prune_top_k)
        self.compute_pad_size = int(compute_pad_size)
        self.queue_mode = str(queue_mode)
        self.memory_queue_size = int(memory_queue_size)
        self.confidence_filter_mode = str(confidence_filter_mode)
        self.pred_v0_dropout = float(pred_v0_dropout)
        self.cycle_mode = str(cycle_mode)
        self.cycle_stop_grad_encoder = bool(cycle_stop_grad_encoder)
        self.cycle_weight = float(cycle_weight)
        self.equiv_weight = float(equiv_weight)

        self.q_proj = nn.Sequential(nn.LayerNorm(self.z_route_dim), nn.Linear(self.z_route_dim, proj_dim))
        self.k_proj = nn.Sequential(nn.LayerNorm(self.z_route_dim), nn.Linear(self.z_route_dim, proj_dim))
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))
        self.forward_pred = ConditionalStateChangePredictor(
            z_dim=self.z_pred_dim,
            scene_dim=2 * 768,
            hidden_dim=hidden_dim,
            predict_motion=predict_motion,
        )

        # FIFO or MoCo donor queue buffers
        if self.queue_mode in ("fifo", "moco") and self.memory_queue_size > 0:
            self.register_buffer("queue_k", torch.zeros(self.memory_queue_size, proj_dim))
            self.register_buffer("queue_z", torch.zeros(self.memory_queue_size, self.z_pred_dim))
            self.register_buffer("queue_ep", torch.full((self.memory_queue_size,), -1, dtype=torch.long))
            self.register_buffer("queue_task", torch.full((self.memory_queue_size,), -1, dtype=torch.long))
            self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
            self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.long))
            # For measuring real-time key/value staleness drift on recent enqueued raw clips
            self.register_buffer("queue_step", torch.full((self.memory_queue_size,), -1, dtype=torch.long))

    @torch.no_grad()
    def _enqueue(
        self,
        k_norm: torch.Tensor,
        z_pred: torch.Tensor,
        ep_ids: torch.Tensor,
        task_ids: Optional[torch.Tensor],
        step: int = 0,
    ) -> None:
        if self.queue_mode not in ("fifo", "moco") or self.memory_queue_size <= 0:
            return
        Q = self.memory_queue_size
        B = k_norm.shape[0]
        ptr = int(self.queue_ptr.item())
        take = min(B, Q)
        k_in = k_norm[:take].detach().float()
        z_in = z_pred[:take].detach().float()
        ep_in = ep_ids[:take].detach()
        t_in = task_ids[:take].detach() if task_ids is not None else torch.full_like(ep_in, -1)
        st_in = torch.full((take,), int(step), device=k_norm.device, dtype=torch.long)

        end = ptr + take
        if end <= Q:
            self.queue_k[ptr:end] = k_in
            self.queue_z[ptr:end] = z_in
            self.queue_ep[ptr:end] = ep_in
            self.queue_task[ptr:end] = t_in
            self.queue_step[ptr:end] = st_in
        else:
            first = Q - ptr
            self.queue_k[ptr:] = k_in[:first]
            self.queue_z[ptr:] = z_in[:first]
            self.queue_ep[ptr:] = ep_in[:first]
            self.queue_task[ptr:] = t_in[:first]
            self.queue_step[ptr:] = st_in[:first]
            rem = take - first
            self.queue_k[:rem] = k_in[first:]
            self.queue_z[:rem] = z_in[first:]
            self.queue_ep[:rem] = ep_in[first:]
            self.queue_task[:rem] = t_in[first:]
            self.queue_step[:rem] = st_in[first:]

        self.queue_ptr[0] = (ptr + take) % Q
        self.queue_filled[0] = min(Q, int(self.queue_filled.item()) + take)

    def _apply_v0_dropout(self, v0: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.pred_v0_dropout <= 0.0:
            return v0
        B = v0.shape[0]
        keep = (torch.rand((B, 1, 1), device=v0.device) >= self.pred_v0_dropout).to(dtype=v0.dtype)
        # Replace dropped scenes with batch-mean scene so input norm stays well-calibrated
        v0_mean = v0.mean(dim=0, keepdim=True)
        return keep * v0 + (1.0 - keep) * v0_mean

    @torch.no_grad()
    def _build_candidate_mask(
        self,
        v0: torch.Tensor,
        ep_ids: torch.Tensor,
        donor_ep_ids: torch.Tensor,
        *,
        task_ids: Optional[torch.Tensor] = None,
        donor_task_ids: Optional[torch.Tensor] = None,
        video_match_desc: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = v0.shape[0]
        N = donor_ep_ids.shape[0]
        dev = v0.device
        s_scene_batch = pairwise_cosine_sim(v0.float().reshape(B, -1))
        diff_ep = (ep_ids[:, None] != donor_ep_ids[None, :]) & (donor_ep_ids[None, :] >= 0)

        if self.coverage_mode == "same_task_only" and task_ids is not None and donor_task_ids is not None:
            valid = diff_ep & (task_ids[:, None] == donor_task_ids[None, :])
        elif self.coverage_mode == "strict_cross_task" and task_ids is not None and donor_task_ids is not None:
            valid = diff_ep & (task_ids[:, None] != donor_task_ids[None, :])
        elif self.coverage_mode == "cross_demo_unmasked":
            valid = diff_ep
        else:
            raise ValueError(f"Unknown coverage_mode: {self.coverage_mode}")

        mode = self.pool_selection_mode
        if mode == "video_high_match":
            assert video_match_desc is not None, "video_high_match requires pure-video CCA descriptor!"
            s_vid = pairwise_cosine_sim(video_match_desc.float())
            k_cap = min(self.donor_pool_size or 32, B - 1)
            scores = s_vid.masked_fill(~valid[:, :B], -2.0)
            idx = torch.topk(scores, k=k_cap, dim=-1).indices
            sel = torch.zeros_like(valid)
            sel[:, :B].scatter_(1, idx, True)
            valid = sel & valid
        elif mode == "video_low_match_pruned":
            assert video_match_desc is not None, "video_low_match_pruned requires pure-video CCA descriptor!"
            s_vid = pairwise_cosine_sim(video_match_desc.float())
            k_pr = min(self.prune_top_k, B - 8)
            scores = s_vid.masked_fill(~valid[:, :B], -2.0)
            top_idx = torch.topk(scores, k=k_pr, dim=-1).indices
            pruned = torch.zeros((B, B), device=dev, dtype=torch.bool).scatter_(1, top_idx, True)
            valid = valid.clone()
            valid[:, :B] = valid[:, :B] & (~pruned)
            if self.donor_pool_size is not None and self.donor_pool_size > 0:
                k_cap = min(self.donor_pool_size, N)
                r = torch.rand((B, N), device=dev).masked_fill(~valid, -1.0)
                idx = torch.topk(r, k=k_cap, dim=-1).indices
                valid = torch.zeros_like(valid).scatter_(1, idx, True) & valid
        elif mode in ("anti_scene", "pro_scene"):
            # Per-row median guarantees every query has ~B/2 valid anti-scene or pro-scene donors!
            diff_b = valid[:, :B]
            row_med = torch.median(s_scene_batch, dim=-1, keepdim=True).values
            cond = (s_scene_batch <= row_med) if mode == "anti_scene" else (s_scene_batch >= row_med)
            valid = valid.clone()
            valid[:, :B] = diff_b & cond
            if self.donor_pool_size is not None and self.donor_pool_size > 0:
                k_cap = min(self.donor_pool_size, N)
                r = torch.rand((B, N), device=dev).masked_fill(~valid, -1.0)
                idx = torch.topk(r, k=k_cap, dim=-1).indices
                valid = torch.zeros_like(valid).scatter_(1, idx, True) & valid
        elif mode in ("random", "compute_padded"):
            if self.donor_pool_size is not None and self.donor_pool_size > 0:
                k_cap = min(self.donor_pool_size, N)
                r = torch.rand((B, N), device=dev).masked_fill(~valid, -1.0)
                idx = torch.topk(r, k=k_cap, dim=-1).indices
                valid = torch.zeros_like(valid).scatter_(1, idx, True) & valid
        else:
            raise ValueError(f"Unknown pool_selection_mode: {mode}")

        empty = ~valid.any(dim=1)
        if empty.any():
            fallback = diff_ep if diff_ep.any() else torch.ones((B, N), device=dev, dtype=torch.bool)
            if N >= B and not diff_ep.any():
                fallback[:, :B] = _off_diag_mask(B, dev)
            valid = torch.where(empty[:, None], fallback, valid)
        return valid, s_scene_batch

    def _masked_pred_loss(
        self,
        pred_dv: torch.Tensor,
        tgt_dv: torch.Tensor,
        seg_valid: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w = seg_valid[:, :, None, None]
        if sample_weights is not None:
            w = w * sample_weights[:, None, None, None]
        denom = w.sum().clamp_min(1.0)
        return ((pred_dv - tgt_dv).square() * w).sum() / (denom * 2.0 * 768.0)

    def compute_relation_weights(
        self, z_route: torch.Tensor, valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compatible with E17 Exp 1 authenticity audit."""
        B = z_route.shape[0]
        zf = z_route.float().reshape(B, -1)
        qn = F.normalize(self.q_proj(zf), dim=-1)
        kn = F.normalize(self.k_proj(zf), dim=-1)
        temp = self.log_temp.exp().clamp(0.05, 0.5)
        logits = (qn @ kn.T) / temp
        logits = logits.masked_fill(~valid_mask, -1e4)
        if self.top_k_donors is not None and self.top_k_donors < B - 1:
            k_eff = min(int(self.top_k_donors), int(valid_mask.sum(dim=-1).min().clamp_min(1).item()))
            if k_eff < B - 1:
                topk_val, _ = torch.topk(logits, k=k_eff, dim=-1)
                logits = logits.masked_fill(logits < topk_val[:, -1:].detach(), -1e4)
        W = torch.softmax(logits, dim=-1)
        col_mean = W.mean(dim=0).clamp_min(1e-7)
        bal = (col_mean * torch.log(col_mean * float(B))).sum()
        z_tilde = (W @ zf).reshape_as(z_route)
        return W, z_tilde, bal

    def forward_loss(
        self,
        z_route: torch.Tensor,
        z_pred: torch.Tensor,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor],
        ep_ids: torch.Tensor,
        *,
        task_ids: Optional[torch.Tensor] = None,
        video_match_desc: Optional[torch.Tensor] = None,
        extra_donors: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
        moco_enqueue_data: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        encoder_module: Optional[nn.Module] = None,
        extract_pred_fn: Optional[Any] = None,
        use_cycle: bool = False,
        use_equiv: bool = False,
        bal_weight: float = 0.05,
        vic_weight: float = 0.03,
        step: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = z_route.shape[0]
        zr = z_route.float().reshape(B, -1)
        zp = z_pred.float().reshape(B, -1)

        tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
        v0 = tgts["v0"]
        dv_tgt = tgts["delta_v_seg"]
        seg_valid = tgts["seg_valid"]
        v0_pred = self._apply_v0_dropout(v0)

        qn = F.normalize(self.q_proj(zr), dim=-1)
        kn_batch = F.normalize(self.k_proj(zr), dim=-1)

        # Build donor bank according to queue_mode
        if self.queue_mode == "online_rt" and extra_donors is not None:
            ex_k, ex_z, ex_ep, ex_t = extra_donors
            kn_all = torch.cat([kn_batch, ex_k.detach().float()], dim=0)
            zp_all = torch.cat([zp, ex_z.detach().float()], dim=0)
            ep_all = torch.cat([ep_ids, ex_ep], dim=0)
            t_all = torch.cat([task_ids, ex_t], dim=0) if (task_ids is not None and ex_t is not None) else None
        elif self.queue_mode in ("fifo", "moco") and self.memory_queue_size > 0 and int(self.queue_filled.item()) > 0:
            nf = int(self.queue_filled.item())
            kn_all = torch.cat([kn_batch, self.queue_k[:nf].detach()], dim=0)
            zp_all = torch.cat([zp, self.queue_z[:nf].detach()], dim=0)
            ep_all = torch.cat([ep_ids, self.queue_ep[:nf]], dim=0)
            t_all = torch.cat([task_ids, self.queue_task[:nf]], dim=0) if task_ids is not None else None
        else:
            kn_all = kn_batch
            zp_all = zp
            ep_all = ep_ids
            t_all = task_ids

        N_don = kn_all.shape[0]
        valid_mask, s_scene_batch = self._build_candidate_mask(
            v0, ep_ids, ep_all, task_ids=task_ids, donor_task_ids=t_all, video_match_desc=video_match_desc
        )

        temp = self.log_temp.exp().clamp(0.05, 0.5)

        if self.pool_selection_mode == "compute_padded":
            # Axis 3D compute control: replicate the selected M_unique donors to match B x compute_pad_size matmul!
            m_u = self.donor_pool_size or 32
            rep_f = max(1, self.compute_pad_size // m_u)
            # Gather exact m_u valid indices per row -> (B, m_u)
            r_sel = valid_mask.float()
            sel_idx = torch.topk(r_sel, k=min(m_u, N_don), dim=-1).indices  # (B, m_u)
            # Tile indices rep_f times -> (B, m_u * rep_f)
            tiled_idx = sel_idx.repeat(1, rep_f)  # (B, M_comp)
            # Perform full (B, M_comp, D) retrieval dot product matching M_comp compute
            k_gather = kn_all[tiled_idx]  # (B, M_comp, proj_dim)
            raw_cos_pad = torch.einsum("bd,bmd->bm", qn, k_gather)
            logits_pad = raw_cos_pad / temp
            # Deduplicate top-k over the unique slots while preserving exact M_comp softmax compute
            k_eff = min(int(self.top_k_donors or 8) * rep_f, tiled_idx.shape[1])
            topk_val, _ = torch.topk(logits_pad, k=k_eff, dim=-1)
            logits_pad = logits_pad.masked_fill(logits_pad < topk_val[:, -1:].detach(), -1e4)
            W_pad = torch.softmax(logits_pad, dim=-1)  # (B, M_comp)
            # Scatter back to (B, N_don) for identical downstream reuse ops
            W = torch.zeros((B, N_don), device=zr.device, dtype=W_pad.dtype)
            W.scatter_add_(1, tiled_idx, W_pad)
            raw_cos = (qn @ kn_all.T).masked_fill(~valid_mask, -1.0)
        else:
            raw_cos = qn @ kn_all.T
            logits = raw_cos / temp
            logits = logits.masked_fill(~valid_mask, -1e4)
            if self.top_k_donors is not None:
                min_valid = int(valid_mask.sum(dim=-1).min().clamp_min(1).item())
                k_eff = min(int(self.top_k_donors), min_valid)
                if k_eff < N_don - 1:
                    topk_val, _ = torch.topk(logits, k=k_eff, dim=-1)
                    logits = logits.masked_fill(logits < topk_val[:, -1:].detach(), -1e4)
            W = torch.softmax(logits, dim=-1)

        # Optional match-confidence filtering (Pillar 4)
        conf_w: Optional[torch.Tensor] = None
        with torch.no_grad():
            s_max = raw_cos.masked_fill(~valid_mask, -1.0).max(dim=-1).values
        if self.confidence_filter_mode == "soft_median":
            with torch.no_grad():
                med = s_max.median()
                # Smooth confidence weight in [0.1, 1.9], mean ~ 1.0, downweighting low-confidence matches
                cw = torch.sigmoid((s_max - med) / 0.08)
                conf_w = cw / cw.mean().clamp_min(1e-4)
        elif self.confidence_filter_mode == "hard_top50":
            with torch.no_grad():
                med = s_max.median()
                cw = (s_max >= med).float()
                conf_w = cw / cw.mean().clamp_min(1e-4)

        # Load-balancing entropy over active donors (prevents hub collapse)
        col_mean = W.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_mean * torch.log(col_mean * float(N_don))).sum()

        z_tilde_soft = W @ zp_all

        # 1. Self state-change prediction
        pred_dv_self, _ = self.forward_pred(v0_pred, zp)
        l_self = self._masked_pred_loss(pred_dv_self, dv_tgt, seg_valid)

        # 2a. Soft reuse loss
        pred_dv_soft, _ = self.forward_pred(v0_pred, z_tilde_soft)
        l_reuse_soft = self._masked_pred_loss(pred_dv_soft, dv_tgt, seg_valid, sample_weights=conf_w)

        # 2b. Hard Top-1 straight-through single-donor reuse loss
        l_reuse_top1 = zp.new_zeros(())
        if self.top1_reuse_weight > 0.0:
            top1_idx = torch.argmax(W, dim=-1)
            one_hot = F.one_hot(top1_idx, num_classes=N_don).to(dtype=W.dtype)
            W_st = one_hot + (W - W.detach())
            z_tilde_top1 = W_st @ zp_all
            pred_dv_t1, _ = self.forward_pred(v0_pred, z_tilde_top1)
            l_reuse_top1 = self._masked_pred_loss(pred_dv_t1, dv_tgt, seg_valid, sample_weights=conf_w)

        # 3. Counterfactual cross-scene cycle consistency (with optional Stop-Grad Encoder OR InfoNCE!)
        l_cycle = zp.new_zeros(())
        if use_cycle and encoder_module is not None and extract_pred_fn is not None:
            n_cyc = min(B, 64)
            with torch.no_grad():
                v_sub = valid_mask[:n_cyc, :B]
                empty_c = ~v_sub.any(dim=1)
                if empty_c.any():
                    v_sub = torch.where(empty_c[:, None], _off_diag_mask(B, v0.device)[:n_cyc], v_sub)
                probs = v_sub.float() / v_sub.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                donor_j = torch.multinomial(probs, num_samples=1).squeeze(-1)
            v0_sub = v0[:n_cyc]
            z_donor = zp[donor_j].detach()
            dv_cf, _ = self.forward_pred(v0_sub, z_donor)
            v_cf = v0_sub[:, None, :, :] + dv_cf.repeat_interleave(4, dim=1)

            # If cycle_stop_grad_encoder=True, pass gradients THROUGH v_cf to forward_pred WITHOUT updating encoder weights!
            saved_req = []
            if self.cycle_stop_grad_encoder:
                for p in encoder_module.parameters():
                    saved_req.append(p.requires_grad)
                    p.requires_grad_(False)
            try:
                if v0.is_cuda:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        b_cf = encoder_module(v_cf.to(dtype=clip_rgb.dtype), clip_pad_mask=None)
                else:
                    b_cf = encoder_module(v_cf.to(dtype=clip_rgb.dtype), clip_pad_mask=None)
            finally:
                if self.cycle_stop_grad_encoder:
                    for p, rq in zip(encoder_module.parameters(), saved_req):
                        p.requires_grad_(rq)

            z_cf = extract_pred_fn(b_cf).float().reshape(n_cyc, -1)
            if self.cycle_mode == "infonce":
                # Contrastive behavior cycle: prevents low-rank collapse by contrasting against other donors!
                z_cf_n = F.normalize(z_cf, dim=-1)
                z_don_n = F.normalize(z_donor, dim=-1)
                logits_c = (z_cf_n @ z_don_n.T) / 0.10
                l_cycle = F.cross_entropy(logits_c, torch.arange(n_cyc, device=z_cf.device))
            else:
                l_cycle = (1.0 - F.cosine_similarity(z_cf, z_donor, dim=-1)).mean()

        # 4. Self-supervised displacement equivariance
        l_equiv = zp.new_zeros(())
        if use_equiv and B >= 8:
            with torch.no_grad():
                ref_idx = torch.linspace(0, B - 1, 4, device=zp.device).long()
                v_refs = v0[ref_idx][:, None, :, :].expand(4, B, 2, 768).reshape(4 * B, 2, 768)
                z_rep = zp.detach()[None, :, :].expand(4, B, -1).reshape(4 * B, -1)
                e_dv, _ = self.forward_pred(v_refs, z_rep)
                e_canon = e_dv.reshape(4, B, -1).mean(dim=0)
            l_equiv, _ = compute_video_derived_displacement_loss(z_pred, e_canon, norm_weight=0.25)

        # 5. Anti-collapse variance floor
        l_vic, _, _ = compute_vicreg_loss(
            z_pred, std_target=self.vic_std_target, cov_weight=self.vic_cov_weight
        )

        # Update queue AFTER loss computation
        if self.training and self.queue_mode in ("fifo", "moco") and self.memory_queue_size > 0:
            if self.queue_mode == "moco" and moco_enqueue_data is not None:
                k_enq, z_enq = moco_enqueue_data
                self._enqueue(k_enq, z_enq, ep_ids, task_ids, step=step)
            else:
                self._enqueue(kn_batch, zp, ep_ids, task_ids, step=step)

        total = (
            0.5 * l_self
            + 0.8 * l_reuse_soft
            + self.top1_reuse_weight * l_reuse_top1
            + (self.cycle_weight * l_cycle if use_cycle else 0.0)
            + (self.equiv_weight * l_equiv if use_equiv else 0.0)
            + bal_weight * l_bal
            + vic_weight * l_vic
        )

        with torch.no_grad():
            w_ent = -(W * W.clamp_min(1e-8).log()).sum(dim=-1).mean()
            w_max_mean = W.max(dim=-1).values.mean()
            w_batch = W[:, :B]
            w_scene = (w_batch * s_scene_batch).sum(dim=-1).mean() / w_batch.sum(dim=-1).clamp_min(1e-5).mean()
            valid_mean = valid_mask.float().sum(dim=-1).mean()
            q_mass = W[:, B:].sum(dim=-1).mean() if N_don > B else zp.new_zeros(())

        return total, {
            "rel_loss": total.detach(),
            "reuse_soft": l_reuse_soft.detach(),
            "reuse_top1": l_reuse_top1.detach(),
            "fwd_self": l_self.detach(),
            "cycle_loss": l_cycle.detach(),
            "equiv_loss": l_equiv.detach(),
            "bal_loss": l_bal.detach(),
            "w_entropy": w_ent.detach(),
            "w_scene_cos": w_scene.detach(),
            "w_max": w_max_mean.detach(),
            "s_max_mean": s_max.mean().detach(),
            "queue_weight_mass": q_mass.detach(),
            "n_valid_donors": valid_mean.detach(),
            "temp": self.log_temp.exp().detach(),
        }


class E19URBEModel(nn.Module):
    """E19 Controlled URBE Model supporting all Pillar 1–5 configurations + optional MoCo Momentum Encoder."""

    def __init__(
        self,
        *,
        compact_manifold: bool = True,
        preserve_res_rank: bool = False,
        op_dim: int = 384,
        use_reuse: bool = True,
        top_k_donors: Optional[int] = 16,
        top1_reuse_weight: float = 0.40,
        init_temp: float = 0.07,
        coverage_mode: str = "cross_demo_unmasked",
        donor_pool_size: Optional[int] = None,
        pool_selection_mode: str = "random",
        prune_top_k: int = 32,
        compute_pad_size: int = 256,
        queue_mode: str = "none",
        memory_queue_size: int = 0,
        moco_momentum: float = 0.995,
        confidence_filter_mode: str = "none",
        pred_v0_dropout: float = 0.0,
        cycle_mode: str = "cosine",
        cycle_stop_grad_encoder: bool = False,
        cycle_weight: float = 0.15,
        equiv_weight: float = 0.35,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.compact_manifold = bool(compact_manifold)
        self.preserve_res_rank = bool(preserve_res_rank)
        self.op_dim = int(op_dim)
        self.reuse_dim = self.op_dim
        self.use_reuse = bool(use_reuse)
        self.queue_mode = str(queue_mode)
        self.moco_momentum = float(moco_momentum)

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

        # If preserve_res_rank=True, keep z_op compact via lam_dyn_pred + VICReg, but DO NOT crush
        # z_full through a 256D bottleneck or apply L2 penalty on z_res (tests Pillar 5 OOD hypothesis!)
        if self.compact_manifold and (not self.preserve_res_rank):
            self.lam_bottleneck: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(NUM_BEHAVIOR_TOKENS * EMBED_DIM),
                nn.Linear(NUM_BEHAVIOR_TOKENS * EMBED_DIM, 256),
                nn.GELU(),
                nn.LayerNorm(256),
            )
            self.lam_predictor = ConditionalStateChangePredictor(
                z_dim=256, scene_dim=2 * EMBED_DIM, hidden_dim=1024, predict_motion=False
            )
        else:
            self.lam_bottleneck = None
            self.lam_predictor = ConditionalStateChangePredictor(
                z_dim=NUM_BEHAVIOR_TOKENS * EMBED_DIM, scene_dim=2 * EMBED_DIM, hidden_dim=1024, predict_motion=False
            )

        self.lam_dyn_proj = nn.Sequential(
            nn.LayerNorm(NUM_BEHAVIOR_TOKENS * (self.op_dim if self.compact_manifold else EMBED_DIM)),
            nn.Linear(NUM_BEHAVIOR_TOKENS * (self.op_dim if self.compact_manifold else EMBED_DIM), 256),
        )
        self.lam_dyn_pred = ConditionalStateChangePredictor(
            z_dim=256, scene_dim=2 * EMBED_DIM, hidden_dim=768, predict_motion=False
        )

        self.reuse_module: Optional[ControlledReuseModule] = None
        if self.use_reuse:
            z_reuse_total = NUM_BEHAVIOR_TOKENS * self.reuse_dim
            self.reuse_module = ControlledReuseModule(
                z_route_dim=z_reuse_total,
                z_pred_dim=z_reuse_total,
                proj_dim=256,
                hidden_dim=1024,
                predict_motion=False,
                coverage_mode=coverage_mode,
                top_k_donors=top_k_donors,
                init_temp=init_temp,
                top1_reuse_weight=top1_reuse_weight,
                vic_std_target=0.50 if self.compact_manifold else 0.70,
                vic_cov_weight=0.005 if self.compact_manifold else 0.02,
                donor_pool_size=donor_pool_size,
                pool_selection_mode=pool_selection_mode,
                prune_top_k=prune_top_k,
                compute_pad_size=compute_pad_size,
                queue_mode=queue_mode,
                memory_queue_size=memory_queue_size,
                confidence_filter_mode=confidence_filter_mode,
                pred_v0_dropout=pred_v0_dropout,
                cycle_mode=cycle_mode,
                cycle_stop_grad_encoder=cycle_stop_grad_encoder,
                cycle_weight=cycle_weight,
                equiv_weight=equiv_weight,
            )

        # Optional MoCo Momentum Encoder (strictly no_grad, updated via EMA)
        self.moco_encoder: Optional[LocalBehaviorEncoder] = None
        self.moco_k_proj: Optional[nn.Module] = None
        if self.queue_mode == "moco" and self.reuse_module is not None:
            self.moco_encoder = copy.deepcopy(self.local_encoder)
            self.moco_k_proj = copy.deepcopy(self.reuse_module.k_proj)
            for p in self.moco_encoder.parameters():
                p.requires_grad_(False)
            for p in self.moco_k_proj.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update_moco(self) -> None:
        if self.moco_encoder is None or self.moco_k_proj is None or self.reuse_module is None:
            return
        m = self.moco_momentum
        for pm, po in zip(self.moco_encoder.parameters(), self.local_encoder.parameters()):
            pm.data.mul_(m).add_(po.data, alpha=1.0 - m)
        for pm, po in zip(self.moco_k_proj.parameters(), self.reuse_module.k_proj.parameters()):
            pm.data.mul_(m).add_(po.data, alpha=1.0 - m)

    @torch.no_grad()
    def encode_moco_keys_and_z(
        self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.moco_encoder is not None and self.moco_k_proj is not None
        self.moco_encoder.eval()
        self.moco_k_proj.eval()
        if clip_rgb.is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b_m = self.moco_encoder(clip_rgb, clip_pad_mask=clip_pad_mask)
        else:
            b_m = self.moco_encoder(clip_rgb, clip_pad_mask=clip_pad_mask)
        z_m = b_m[:, :, : self.reuse_dim].float().reshape(clip_rgb.shape[0], -1)
        k_m = F.normalize(self.moco_k_proj(z_m), dim=-1)
        return k_m, z_m

    def encode_local_behavior(
        self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clip_rgb, clip_pad_mask=clip_pad_mask)

    def predict_state_change_from_b(
        self, v0: torch.Tensor, b_t: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = b_t.shape[0]
        z_flat = b_t.float().reshape(B, -1)
        z_in = self.lam_bottleneck(z_flat) if self.lam_bottleneck is not None else z_flat
        return self.lam_predictor(v0, z_in)

    def compute_lam_loss(
        self,
        b_t: torch.Tensor,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = b_t.shape[0]
        tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
        v0 = tgts["v0"]
        dv_tgt = tgts["delta_v_seg"]
        seg_valid = tgts["seg_valid"]
        w = seg_valid[:, :, None, None]
        denom = w.sum().clamp_min(1.0)

        pred_dv, _ = self.predict_state_change_from_b(v0, b_t)
        l_dv = ((pred_dv - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)

        if self.compact_manifold:
            z_op = b_t[:, :, : self.op_dim].float()
            u_dyn = self.lam_dyn_proj(z_op.reshape(B, -1))
            pred_dv_bot, _ = self.lam_dyn_pred(v0, u_dyn)
            l_bot = ((pred_dv_bot - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)
            l_vic, _, _ = compute_vicreg_loss(z_op, std_target=0.50, cov_weight=0.005)
            if self.preserve_res_rank:
                # Preserve high-rank z_res with gentle VICReg variance floor (NO shrinkage on z_res!)
                l_res_reg, _, _ = compute_vicreg_loss(b_t[:, :, self.op_dim :].float(), std_target=0.70, cov_weight=0.02)
                l_res_reg = 0.03 * l_res_reg
            else:
                l_res_reg = (
                    0.015 * b_t[:, :, self.op_dim :].float().square().mean()
                    if self.op_dim < EMBED_DIM
                    else b_t.new_zeros(())
                )
            l_op_l2 = 0.003 * z_op.square().mean()
            total = l_dv + 0.65 * l_bot + 0.03 * l_vic + l_res_reg + l_op_l2
            return total, {
                "lam_dv": l_dv.detach(),
                "lam_bot": l_bot.detach(),
                "lam_vic": l_vic.detach(),
                "res_reg": l_res_reg.detach(),
            }
        else:
            u_dyn = self.lam_dyn_proj(b_t.float().reshape(B, -1))
            pred_dv_bot, _ = self.lam_dyn_pred(v0, u_dyn)
            l_bot = ((pred_dv_bot - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)
            l_vic, _, _ = compute_vicreg_loss(b_t)
            total = l_dv + 0.5 * l_bot + 0.05 * l_vic
            return total, {"lam_dv": l_dv.detach(), "lam_bot": l_bot.detach(), "lam_vic": l_vic.detach()}


# ---------------------------------------------------------------------------
# Pillar 1 Paper-Fidelity External Baseline 1: LAPA-NSVQ (Ye et al., ICLR 2025)
# ---------------------------------------------------------------------------

class NSVQQuantizer(nn.Module):
    """Noise Substitution Vector Quantization (Vali & Backstrom 2022; used in LAPA Ye et al. ICLR 2025).

    Replaces straight-through estimation with magnitude-matched Gaussian noise substitution:
      z_q_nsvq = z_e + (||z_e - c_k|| / ||eps||) * eps,  eps ~ N(0, I)
    yielding exact smooth gradients for both encoder AND codebook without separate commitment loss,
    with periodic unused-code replacement!
    """

    def __init__(self, num_tokens: int = 4, codebook_size: int = 16, code_dim: int = 128, eps: float = 1e-6):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.codebook_size = int(codebook_size)
        self.code_dim = int(code_dim)
        self.eps = float(eps)
        init = torch.randn(self.num_tokens, self.codebook_size, self.code_dim) * (0.25 / math.sqrt(self.code_dim))
        self.codebook = nn.Parameter(init)
        self.register_buffer("usage_ema", torch.ones(self.num_tokens, self.codebook_size))

    def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, D = z_e.shape
        assert T == self.num_tokens and D == self.code_dim
        zt = z_e.float().permute(1, 0, 2)  # (T, B, D)
        cb = self.codebook.float()  # (T, K, D)
        dist = (
            zt.square().sum(dim=-1, keepdim=True)
            - 2.0 * torch.bmm(zt, cb.transpose(1, 2))
            + cb.square().sum(dim=-1).unsqueeze(1)
        )
        codes = torch.argmin(dist, dim=-1)  # (T, B)
        zq_t = torch.gather(cb, 1, codes.unsqueeze(-1).expand(-1, -1, D))  # (T, B, D)

        if self.training:
            # Noise Substitution VQ: exact quantization error magnitude with differentiable codebook norm!
            err_norm = torch.linalg.norm(zt - zq_t, dim=-1, keepdim=True)
            noise = torch.randn_like(zt)
            noise_norm = torch.linalg.norm(noise, dim=-1, keepdim=True).clamp_min(self.eps)
            zq_out_t = zt + (err_norm / noise_norm) * noise

            with torch.no_grad():
                oh = F.one_hot(codes, num_classes=self.codebook_size).float()
                counts = oh.sum(dim=1)
                self.usage_ema.mul_(0.99).add_(counts, alpha=0.01)
                # Revive dead codes periodically
                dead = self.usage_ema < 0.05
                if dead.any():
                    for t_i in range(T):
                        d_idx = torch.nonzero(dead[t_i], as_tuple=False).squeeze(-1)
                        if d_idx.numel() > 0:
                            r_idx = torch.randint(0, B, (d_idx.numel(),), device=zt.device)
                            self.codebook.data[t_i, d_idx] = zt[t_i, r_idx].detach() + 0.01 * torch.randn_like(zt[t_i, r_idx])
                            self.usage_ema[t_i, d_idx] = 1.0
        else:
            zq_out_t = zq_t

        z_out = zq_out_t.permute(1, 0, 2)  # (B, T, D)
        with torch.no_grad():
            oh_eval = F.one_hot(codes, num_classes=self.codebook_size).float()
            avg_p = oh_eval.mean(dim=1)
            perp = torch.exp(-(avg_p * avg_p.clamp_min(1e-8).log()).sum(dim=-1)).mean()
            used_frac = (oh_eval.sum(dim=1) > 0).float().mean()
            q_err = (zt - zq_t).square().mean()
        return z_out, {
            "vq_perplexity": perp.detach(),
            "vq_used_frac": used_frac.detach(),
            "vq_err": q_err.detach(),
        }


class LAPANSVQModel(nn.Module):
    """Paper-Faithful LAPA (Ye et al., ICLR 2025) with NSVQ + small codebook (K=16 x 4 tokens = 65,536 codes)."""

    def __init__(self, *, codebook_size: int = 16, code_dim: int = 128, fdm_hidden: int = 1920, dropout: float = 0.1):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.code_dim = int(code_dim)
        self.op_dim = 384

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
        self.pre_vq = nn.Sequential(nn.LayerNorm(EMBED_DIM), nn.Linear(EMBED_DIM, self.code_dim))
        self.vq = NSVQQuantizer(num_tokens=NUM_BEHAVIOR_TOKENS, codebook_size=self.codebook_size, code_dim=self.code_dim)
        self.post_vq = nn.Sequential(nn.Linear(self.code_dim, EMBED_DIM), nn.LayerNorm(EMBED_DIM))
        self.fdm = ConditionalStateChangePredictor(
            z_dim=NUM_BEHAVIOR_TOKENS * EMBED_DIM,
            scene_dim=2 * EMBED_DIM,
            hidden_dim=fdm_hidden,
            predict_motion=False,
        )

    def encode_local_behavior(
        self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clip_rgb, clip_pad_mask=clip_pad_mask)

    def quantize_b(self, b_t: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_e = self.pre_vq(b_t.float())
        z_q, stats = self.vq(z_e)
        return self.post_vq(z_q), stats

    def predict_state_change_from_b(
        self, v0: torch.Tensor, b_t: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b_q, _ = self.quantize_b(b_t)
        return self.fdm(v0, b_q.reshape(b_t.shape[0], -1))

    def compute_loss(
        self, b_t: torch.Tensor, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = b_t.shape[0]
        tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
        v0, dv_tgt, seg_valid = tgts["v0"], tgts["delta_v_seg"], tgts["seg_valid"]
        w = seg_valid[:, :, None, None]
        denom = w.sum().clamp_min(1.0)
        b_q, vq_stats = self.quantize_b(b_t)
        pred_dv, _ = self.fdm(v0, b_q.reshape(B, -1))
        l_dv = ((pred_dv - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)
        l_reg = 0.002 * b_t.float().square().mean()
        total = l_dv + l_reg
        stats = {"lam_dv": l_dv.detach(), "l_reg": l_reg.detach()}
        stats.update(vq_stats)
        return total, stats


# ---------------------------------------------------------------------------
# Pillar 1 Paper-Fidelity External Baseline 2: Healthy Anti-Collapse CycleMimic-InfoNCE
# ---------------------------------------------------------------------------

class CycleMimicInfoNCEModel(nn.Module):
    """Fixed Anti-Collapse CycleMimic baseline addressing E18's rank collapse (erank=6.7):

      1. Replaces bare cosine behavior cycle (which collapsed to a low-rank constant) with
         symmetric InfoNCE contrastive behavior cycle across the batch (prevents collapse!).
      2. Removes destructive global CKA(z_op, v0) penalty (which punished valid state-feasible actions).
      3. Preserves bidirectional visual round-trip cycle F(v0_j, z_hat_j) ≈ dv_j + VICReg floor,
         still with ZERO learned cross-demo reuse graph W_ij!
    """

    def __init__(self, *, op_dim: int = 384, fdm_hidden: int = 1408, dropout: float = 0.1):
        super().__init__()
        self.op_dim = int(op_dim)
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
        self.bottleneck = nn.Sequential(
            nn.LayerNorm(NUM_BEHAVIOR_TOKENS * EMBED_DIM),
            nn.Linear(NUM_BEHAVIOR_TOKENS * EMBED_DIM, 256),
            nn.GELU(),
            nn.LayerNorm(256),
        )
        self.fdm = ConditionalStateChangePredictor(
            z_dim=256, scene_dim=2 * EMBED_DIM, hidden_dim=fdm_hidden, predict_motion=False
        )
        self.op_pred = ConditionalStateChangePredictor(
            z_dim=NUM_BEHAVIOR_TOKENS * self.op_dim, scene_dim=2 * EMBED_DIM, hidden_dim=1024, predict_motion=False
        )

    def encode_local_behavior(
        self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.local_encoder(clip_rgb, clip_pad_mask=clip_pad_mask)

    def predict_state_change_from_b(
        self, v0: torch.Tensor, b_t: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        zin = self.bottleneck(b_t.float().reshape(b_t.shape[0], -1))
        return self.fdm(v0, zin)

    def compute_loss(
        self,
        b_t: torch.Tensor,
        clip_rgb: torch.Tensor,
        clip_pad_mask: Optional[torch.Tensor],
        ep_ids: torch.Tensor,
        *,
        do_cycle: bool = True,
        cycle_nce_weight: float = 0.05,
        cycle_vis_weight: float = 0.30,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B = b_t.shape[0]
        tgts = compute_clip_state_change_targets(clip_rgb, clip_pad_mask, None)
        v0, dv_tgt, seg_valid = tgts["v0"], tgts["delta_v_seg"], tgts["seg_valid"]
        w = seg_valid[:, :, None, None]
        denom = w.sum().clamp_min(1.0)

        pred_dv, _ = self.predict_state_change_from_b(v0, b_t)
        l_dv = ((pred_dv - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)

        z_op = b_t[:, :, : self.op_dim].float().reshape(B, -1)
        pred_dv_op, _ = self.op_pred(v0, z_op)
        l_dv_op = ((pred_dv_op - dv_tgt).square() * w).sum() / (denom * 2.0 * 768.0)

        l_cyc_nce = b_t.new_zeros(())
        l_cyc_vis = b_t.new_zeros(())
        if do_cycle:
            n_cyc = min(B, 64)
            with torch.no_grad():
                diff_ep = ep_ids[:n_cyc, None] != ep_ids[None, :]
                empty = ~diff_ep.any(dim=1)
                if empty.any():
                    diff_ep = torch.where(empty[:, None], _off_diag_mask(B, v0.device)[:n_cyc], diff_ep)
                probs = diff_ep.float() / diff_ep.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                donor_j = torch.multinomial(probs, num_samples=1).squeeze(-1)

            v0_i, v0_j = v0[:n_cyc], v0[donor_j]
            dv_j = dv_tgt[donor_j]
            w_j = seg_valid[donor_j][:, :, None, None]
            denom_j = w_j.sum().clamp_min(1.0)
            z_j_det = z_op[donor_j].detach()

            dv_ij, _ = self.op_pred(v0_i, z_j_det)
            v_ij = v0_i[:, None, :, :] + dv_ij.repeat_interleave(4, dim=1)
            if v0.is_cuda:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    b_ij = self.encode_local_behavior(v_ij.to(dtype=clip_rgb.dtype), None)
            else:
                b_ij = self.encode_local_behavior(v_ij.to(dtype=clip_rgb.dtype), None)
            z_hat_j = b_ij[:, :, : self.op_dim].float().reshape(n_cyc, -1)

            # Symmetric InfoNCE contrastive behavior cycle (prevents low-rank collapse!)
            zh_n = F.normalize(z_hat_j, dim=-1)
            zj_n = F.normalize(z_j_det, dim=-1)
            logits = (zh_n @ zj_n.T) / 0.10
            labels = torch.arange(n_cyc, device=z_hat_j.device)
            l_cyc_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            # Visual round-trip cycle
            dv_j_back, _ = self.op_pred(v0_j, z_hat_j)
            l_cyc_vis = ((dv_j_back - dv_j).square() * w_j).sum() / (denom_j * 2.0 * 768.0)

        l_vic, _, _ = compute_vicreg_loss(b_t[:, :, : self.op_dim], std_target=0.55, cov_weight=0.008)
        l_res = 0.015 * b_t[:, :, self.op_dim :].float().square().mean()
        l_op_l2 = 0.003 * z_op.square().mean()

        total = l_dv + 0.65 * l_dv_op + cycle_nce_weight * l_cyc_nce + cycle_vis_weight * l_cyc_vis + 0.05 * l_vic + l_res + l_op_l2
        return total, {
            "lam_dv": l_dv.detach(),
            "dv_op": l_dv_op.detach(),
            "cyc_nce": l_cyc_nce.detach(),
            "cyc_vis": l_cyc_vis.detach(),
            "lam_vic": l_vic.detach(),
        }
