"""E27 Phase B — Lightweight Cross-Pair Behavioral Reranker & Full Ablation Suite.

Freezes ALL encoders (G2 Full, E26, E19 forward_pred, and S5 Action Proxy) and trains a
lightweight (~0.85M param) Cross-Pair Reranker inside Top-128 coarse neighborhoods:

    s(A, B) = g_phi(z_A, z_B, |z_A - z_B|, z_A * z_B, delta_a_hat, delta_v_hat, v0_ctx)

Trained with multi-factor Listwise Ranking (Top-1 sharp + Top-8 medium ListNet) +
fine-grained (D_act < 0.10) & hard-negative weighted pairwise loss.

Strict Zero-Leakage Protocol:
  - True action/contact/geometry supervision is STRICTLY restricted to `S5_cal_train` (560 eps).
  - Model selection / early stopping uses STRICTLY `S5_cal_val -> S5_cal_train` (ZERO U95 GT
    actions, ZERO Val episodes).
  - Optional U95 unlabeled supervision uses ONLY V100 videos (Frozen E19 video-only Reuse
    excess error + 5-fold confidence-filtered proxy pseudo-labels against S5_cal_train query GT;
    ZERO U95 GT actions ever read).
  - Independent Val (1,555 episodes / 23,390 segments) is touched ONLY for final offline eval.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e20 import DENSE_CACHE_DIR
from e23 import E23_CACHE_DIR
from e23.action_reusability import (
    extract_weighted_action_phi,
    fit_action_reusability_stats,
    load_allowed_segment_actions,
)
from e23.audit_and_cache import CAL_SPLIT_PATH
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25.audit import load_e19_reuse_heads_and_predictor
from e25.phase_a_retrieval import (
    _pack_ep_maps,
    _verify_table_invariants,
    load_action_stats_and_all_actions,
    load_shared_segment_context,
)
from e25.phase_b_eval import (
    _eval_forward_pred_mse_per_pair,
    _evaluate_split_table_metrics,
    _gather_clip_targets_for_segments,
    _paired_bootstrap_diff,
    _rowwise_spearman,
)
from e26.data import (
    _eval_fp_mse_pairs,
    classify_physical_contact_state,
    gather_clip_state_change_targets,
    load_allowed_segment_proprio,
)
from e26.eval_offline import _compute_contact_and_geometry_metrics, _load_all_proprio_geometry_for_eval

from . import (
    DEFAULT_SEED,
    E26_CACHE_DIR,
    E27_PHASE_A_DIR,
    E27_PHASE_B_DIR,
    E27_TABLES_DIR,
    G2_FULL_CKPT,
    LOCAL_TOP_K,
    OP_DIM,
    PROJ_DIM,
)
from .action_proxy import _load_allowed_a10
from .features import (
    DELTA_A_SCALAR_DIM,
    DELTA_V_SCALAR_DIM,
    LATENT_SCALAR_DIM,
    V0_CTX_DIM,
    SegmentFeatureBank,
)
from .phase_a_recall import merge_candidate_lists_exact_budget


@dataclass(frozen=True)
class RerankerSpec:
    run_key: str
    display_name: str
    use_latent: bool = True
    use_action_proxy: bool = True
    use_reuse_dv: bool = True
    use_v0_ctx: bool = True
    action_only_loss: bool = False
    no_reuse_loss: bool = False
    use_u95_supervision: bool = True
    u95_weight: float = 0.35
    steps: int = 2400
    eval_every: int = 200
    batch_size: int = 64
    lr: float = 8e-4
    weight_decay: float = 1.5e-2
    dropout: float = 0.15
    seed: int = DEFAULT_SEED


RERANKER_SPECS: Dict[str, RerankerSpec] = {
    "e27_full": RerankerSpec(
        run_key="e27_full",
        display_name="E27 Full Reranker (S5 + U95)",
        use_latent=True,
        use_action_proxy=True,
        use_reuse_dv=True,
        use_v0_ctx=True,
        action_only_loss=False,
        no_reuse_loss=False,
        use_u95_supervision=True,
        u95_weight=0.35,
    ),
    "e27_s5_only": RerankerSpec(
        run_key="e27_s5_only",
        display_name="E27 Reranker (S5-Only, No U95)",
        use_latent=True,
        use_action_proxy=True,
        use_reuse_dv=True,
        use_v0_ctx=True,
        action_only_loss=False,
        no_reuse_loss=False,
        use_u95_supervision=False,
        u95_weight=0.0,
    ),
    "e27_no_reuse": RerankerSpec(
        run_key="e27_no_reuse",
        display_name="E27 Ablation: No Reuse (No dv_hat & No L_reuse)",
        use_latent=True,
        use_action_proxy=True,
        use_reuse_dv=False,
        use_v0_ctx=True,
        action_only_loss=False,
        no_reuse_loss=True,
        use_u95_supervision=True,
        u95_weight=0.25,
    ),
    "e27_action_only": RerankerSpec(
        run_key="e27_action_only",
        display_name="E27 Ablation: Pure Action Reranking",
        use_latent=True,
        use_action_proxy=True,
        use_reuse_dv=False,
        use_v0_ctx=False,
        action_only_loss=True,
        no_reuse_loss=True,
        use_u95_supervision=False,
        u95_weight=0.0,
    ),
    "e27_no_action_proxy": RerankerSpec(
        run_key="e27_no_action_proxy",
        display_name="E27 Ablation: No Action Proxy (z + dv_hat)",
        use_latent=True,
        use_action_proxy=False,
        use_reuse_dv=True,
        use_v0_ctx=True,
        action_only_loss=False,
        no_reuse_loss=False,
        use_u95_supervision=True,
        u95_weight=0.35,
    ),
    "e27_latent_only": RerankerSpec(
        run_key="e27_latent_only",
        display_name="E27 Ablation: Latent Pair Only (z_A,z_B,|z_A-z_B|,z_A*z_B)",
        use_latent=True,
        use_action_proxy=False,
        use_reuse_dv=False,
        use_v0_ctx=False,
        action_only_loss=False,
        no_reuse_loss=False,
        use_u95_supervision=False,
        u95_weight=0.0,
    ),
}


class CrossPairReranker(nn.Module):
    """Lightweight (~0.85M param) Cross-Pair Behavioral Reranker over Top-M coarse candidates."""

    def __init__(
        self,
        *,
        proj_dim: int = PROJ_DIM,
        use_latent: bool = True,
        use_action_proxy: bool = True,
        use_reuse_dv: bool = True,
        use_v0_ctx: bool = True,
        hidden_dim: int = 384,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.proj_dim = int(proj_dim)
        self.use_latent = bool(use_latent)
        self.use_action_proxy = bool(use_action_proxy)
        self.use_reuse_dv = bool(use_reuse_dv)
        self.use_v0_ctx = bool(use_v0_ctx)
        self.hidden_dim = int(hidden_dim)

        # Standardization buffers (fit strictly on S5_cal_train pairs)
        self.register_buffer("lat_mu", torch.zeros(LATENT_SCALAR_DIM))
        self.register_buffer("lat_sd", torch.ones(LATENT_SCALAR_DIM))
        self.register_buffer("da_mu", torch.zeros(DELTA_A_SCALAR_DIM))
        self.register_buffer("da_sd", torch.ones(DELTA_A_SCALAR_DIM))
        self.register_buffer("dv_mu", torch.zeros(DELTA_V_SCALAR_DIM))
        self.register_buffer("dv_sd", torch.ones(DELTA_V_SCALAR_DIM))
        self.register_buffer("v0_mu", torch.zeros(V0_CTX_DIM))
        self.register_buffer("v0_sd", torch.ones(V0_CTX_DIM))

        in_parts = 0

        if self.use_latent:
            # Shared 512 -> 96 projection for [u_A, u_B, |u_A - u_B|, u_A * u_B] (384D)
            self.z_ln = nn.LayerNorm(proj_dim)
            self.z_proj = nn.Linear(proj_dim, 96)
            # Direct full-512 elementwise diff & product projections (64D + 64D)
            self.z_diff_proj = nn.Linear(proj_dim, 64)
            self.z_prod_proj = nn.Linear(proj_dim, 64)
            # Raw standardized + within-pool z-scored latent scalars (2 * 14 = 28D)
            self.lat_s_proj = nn.Sequential(
                nn.Linear(2 * LATENT_SCALAR_DIM, 64),
                nn.GELU(),
            )
            in_parts += 384 + 64 + 64 + 64

        if self.use_action_proxy:
            # Fine-grained 112D |phi_A - phi_B| projection + standardized & pool-z-scored scalars
            self.phi_diff_proj = nn.Sequential(
                nn.Linear(112, 48),
                nn.GELU(),
            )
            self.da_s_proj = nn.Sequential(
                nn.Linear(2 * DELTA_A_SCALAR_DIM, 96),
                nn.GELU(),
            )
            in_parts += 48 + 96

        if self.use_reuse_dv:
            self.dv_s_proj = nn.Sequential(
                nn.Linear(2 * DELTA_V_SCALAR_DIM, 64),
                nn.GELU(),
            )
            in_parts += 64

        if self.use_v0_ctx:
            self.v0_s_proj = nn.Sequential(
                nn.Linear(2 * V0_CTX_DIM, 16),
                nn.GELU(),
            )
            in_parts += 16

        self.in_fuse = nn.Sequential(
            nn.LayerNorm(in_parts),
            nn.Linear(in_parts, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Residual block 1 (per-pair)
        self.res1 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Lightweight O(M) Listwise Context Fusion: concat [h_i, h_i - mean(h), h_i - max(h)]
        self.list_ctx = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Residual block 2 (list-aware)
        self.res2 = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.score_head = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.score_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.score_head.bias)

        # Calibrated linear skip from coarse cosine scores (keeps clean initialization)
        self.base_g2_w = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.base_e26_w = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

    def set_norm_stats(
        self,
        lat_mu: torch.Tensor, lat_sd: torch.Tensor,
        da_mu: torch.Tensor, da_sd: torch.Tensor,
        dv_mu: torch.Tensor, dv_sd: torch.Tensor,
        v0_mu: torch.Tensor, v0_sd: torch.Tensor,
    ) -> None:
        self.lat_mu.copy_(lat_mu)
        self.lat_sd.copy_(lat_sd.clamp_min(1e-4))
        self.da_mu.copy_(da_mu)
        self.da_sd.copy_(da_sd.clamp_min(1e-4))
        self.dv_mu.copy_(dv_mu)
        self.dv_sd.copy_(dv_sd.clamp_min(1e-4))
        self.v0_mu.copy_(v0_mu)
        self.v0_sd.copy_(v0_sd.clamp_min(1e-4))

    @staticmethod
    def _pool_zscore(x: torch.Tensor) -> torch.Tensor:
        # x: (B, M, D)
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
        return ((x - mu) / sd).clamp(-6.0, 6.0)

    def forward(
        self,
        *,
        x_a: torch.Tensor,           # (B, 512)
        x_b: torch.Tensor,           # (B, M, 512)
        phi_a: torch.Tensor,         # (B, 112)
        phi_b: torch.Tensor,         # (B, M, 112)
        latent_s: torch.Tensor,      # (B, M, 14)
        delta_a_s: torch.Tensor,     # (B, M, 32)
        delta_v_s: torch.Tensor,     # (B, M, 18)
        v0_ctx_s: torch.Tensor,      # (B, M, 3)
    ) -> torch.Tensor:
        B, M, _ = x_b.shape
        parts: List[torch.Tensor] = []

        if self.use_latent:
            xa = x_a.float()
            xb = x_b.float()
            ua = self.z_proj(self.z_ln(xa))[:, None, :].expand(B, M, -1)
            ub = self.z_proj(self.z_ln(xb))
            xa_e = xa[:, None, :].expand(B, M, -1)
            zd = self.z_diff_proj((xa_e - xb).abs())
            zp = self.z_prod_proj(xa_e * xb)
            ls_norm = ((latent_s.float() - self.lat_mu) / self.lat_sd).clamp(-6.0, 6.0)
            ls_pz = self._pool_zscore(latent_s.float())
            ls_h = self.lat_s_proj(torch.cat([ls_norm, ls_pz], dim=-1))
            parts.extend([ua, ub, (ua - ub).abs(), ua * ub, zd, zp, ls_h])

        if self.use_action_proxy:
            pd = (phi_a.float()[:, None, :] - phi_b.float()).abs().clamp_max(2.0)
            pd_h = self.phi_diff_proj(pd)
            da_norm = ((delta_a_s.float() - self.da_mu) / self.da_sd).clamp(-6.0, 6.0)
            da_pz = self._pool_zscore(delta_a_s.float())
            da_h = self.da_s_proj(torch.cat([da_norm, da_pz], dim=-1))
            parts.extend([pd_h, da_h])

        if self.use_reuse_dv:
            dv_norm = ((delta_v_s.float() - self.dv_mu) / self.dv_sd).clamp(-6.0, 6.0)
            dv_pz = self._pool_zscore(delta_v_s.float())
            dv_h = self.dv_s_proj(torch.cat([dv_norm, dv_pz], dim=-1))
            parts.append(dv_h)

        if self.use_v0_ctx:
            v0_norm = ((v0_ctx_s.float() - self.v0_mu) / self.v0_sd).clamp(-6.0, 6.0)
            v0_pz = self._pool_zscore(v0_ctx_s.float())
            v0_h = self.v0_s_proj(torch.cat([v0_norm, v0_pz], dim=-1))
            parts.append(v0_h)

        h = self.in_fuse(torch.cat(parts, dim=-1))
        h = h + self.res1(h)
        h_mean = h.mean(dim=1, keepdim=True).expand_as(h)
        h_max = h.max(dim=1, keepdim=True).values.expand_as(h)
        h = h + self.list_ctx(torch.cat([h, h - h_mean, h - h_max], dim=-1))
        h = h + self.res2(h)
        delta_s = self.score_head(self.out_norm(h)).squeeze(-1)  # (B, M)

        base = self.base_g2_w * latent_s[..., 0].float() + self.base_e26_w * latent_s[..., 3].float()
        return base + delta_s

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _compute_listwise_and_fine_loss(
    scores: torch.Tensor,          # (B, M)
    cost: torch.Tensor,            # (B, M) lower = better
    d_act: torch.Tensor,           # (B, M)
    is_compat: torch.Tensor,       # (B, M) bool
    is_hn: torch.Tensor,           # (B, M) bool
    valid_mask: Optional[torch.Tensor] = None,  # (B, M) bool (for confidence-filtered U95)
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-temperature ListNet (Top-1 sharp + Top-8 medium) + Fine-grained (D_act<0.1) Pairwise Loss."""
    B, M = scores.shape
    if valid_mask is not None:
        s_masked = scores.masked_fill(~valid_mask, -1e4)
        c_masked = cost.masked_fill(~valid_mask, 1e4)
    else:
        s_masked = scores
        c_masked = cost

    # 1. Dual-temperature ListNet KL: sharp tau1=0.025 (Top-1/2), medium tau8=0.08 (Top-8)
    # Shift cost by per-query min for numerical stability
    c_rel = c_masked - c_masked.min(dim=1, keepdim=True).values
    p_top1 = F.softmax(-c_rel / 0.025, dim=1)
    p_top8 = F.softmax(-c_rel / 0.080, dim=1)
    log_q1 = F.log_softmax(s_masked * 4.0, dim=1)
    log_q8 = F.log_softmax(s_masked * 2.5, dim=1)
    l_list1 = -(p_top1 * log_q1).sum(dim=1).mean()
    l_list8 = -(p_top8 * log_q8).sum(dim=1).mean()
    l_list = 0.60 * l_list1 + 0.40 * l_list8

    # 2. Fine-Grained (D_act < 0.10) & Top-K Weighted Pairwise Logistic Ranking Loss
    dc = cost[:, None, :] - cost[:, :, None]  # (B, M, M) > 0 when p is better than q
    valid_p = dc > 0.012
    if valid_mask is not None:
        valid_p = valid_p & valid_mask[:, :, None] & valid_mask[:, None, :]

    # Focal weights:
    #   - Ultra-fine D_act < 0.10 competition (4x weight!)
    #   - Top-4 lowest-cost candidates vs everything worse (2.5x weight!)
    #   - Compatible positive vs Hard Negative (3x weight!)
    k4 = min(4, M)
    c4_thr = torch.topk(c_masked, k=k4, dim=1, largest=False).values[:, -1:]
    in_top4 = cost <= c4_thr
    fine_comp = (d_act[:, :, None] < 0.10) & (d_act[:, None, :] < 0.25)
    pos_vs_hn = is_compat[:, :, None] & is_hn[:, None, :]

    w_pq = (
        1.0
        + 3.0 * fine_comp.float()
        + 1.5 * in_top4[:, :, None].float()
        + 2.0 * pos_vs_hn.float()
    ) * valid_p.float()

    # Softplus logistic pairwise loss with cost-proportional margin
    margin = (0.30 * dc).clamp(0.01, 0.25)
    s_diff = scores[:, :, None] - scores[:, None, :]
    pair_loss = F.softplus(4.0 * (margin - s_diff)) * w_pq
    l_pair = pair_loss.sum() / w_pq.sum().clamp_min(1.0)

    total = l_list + 0.85 * l_pair
    return total, {
        "loss": float(total.item()),
        "l_list": float(l_list.item()),
        "l_pair": float(l_pair.item()),
    }


@torch.inference_mode()
def build_phase_b_training_pools(
    fb: SegmentFeatureBank,
    *,
    device: torch.device,
    m_cand: int = 128,
    force: bool = False,
) -> Dict[str, Any]:
    """Build strictly zero-leakage S5 supervised pools + U95 video-only Reuse/pseudo pool.

    Pools:
      1. `s5_train`: `S5_cal_train` (8,495) -> `S5_cal_train` coarse Top-128 (`union_g2_e26full`).
         100% exact ground-truth S5 action/contact/geo + exact Frozen E19 ExcessPredMSE.
      2. `s5_val`  : `S5_cal_val` (2,004) -> `S5_cal_train` coarse Top-128 (`union_g2_e26full`).
         100% exact ground-truth S5 labels (ZERO U95 GT actions, ZERO Val!). Used for early stopping.
      3. `u95_v100`: `S5_cal_train` (8,495) -> REAL 210,701 V100 Top-128 (`union_g2_e26full` from Phase A).
         ZERO U95 GT actions! Uses ONLY query A's S5_cal_train GT + video-only Frozen E19 ExcessPredMSE
         + confidence-filtered 5-fold proxy pseudo-labels for U95 donors B!
    """
    cache_path = E27_PHASE_B_DIR / "phase_b_train_pools_m128.pt"
    if (not force) and cache_path.is_file():
        print(f"[E27 Phase B] Loaded cached training pools from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    ctx = fb.ctx
    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = cal_split["s5_episode_indices"]
    cal_train_eps = sorted(int(e) for e in cal_split["cal_train_episode_indices"])
    cal_val_eps = sorted(int(e) for e in cal_split["cal_val_episode_indices"])
    assert len(set(cal_train_eps) & set(cal_val_eps)) == 0

    # Strict S5-only action & proprio loading
    tr_act = load_allowed_segment_actions(cal_train_eps, allowed_episode_ids=cal_train_eps)
    va_act = load_allowed_segment_actions(cal_val_eps, allowed_episode_ids=s5_eps)
    stats = fit_action_reusability_stats(tr_act)

    def _pack_gt(act_d: Dict[str, Any], allow_eps: List[int]) -> Dict[str, Any]:
        sg = act_d["seg_global_idx"].astype(np.int64)
        se = act_d["seg_ep_ids"].astype(np.int64)
        a7 = act_d["actions_7d"].float()
        phi = extract_weighted_action_phi(a7, stats).float()
        a10 = torch.from_numpy(_load_allowed_a10(sg, se, allowed_episode_ids=allow_eps, ctx=ctx)).float()
        gp = torch.from_numpy(classify_gripper_phase(a7[:, :, 6].numpy())).long()
        prop = load_allowed_segment_proprio(sg, se, allowed_episode_ids=allow_eps, ctx=ctx)
        ct = torch.from_numpy(
            classify_physical_contact_state(gp.numpy(), prop["gw_start"], prop["gw_mid"], prop["gw_end"])
        ).long()
        net_dp = a7[:, :, :3].sum(dim=1)
        mag = net_dp.norm(dim=-1)
        mdir = F.normalize(net_dp, dim=-1, eps=1e-6)
        v0_t, dv_t, sv_t = gather_clip_state_change_targets(sg, ctx=ctx, device=device)
        return {
            "seg_g": sg,
            "seg_ep": se,
            "phi": phi,
            "a10": a10,
            "gp": gp,
            "ct": ct,
            "ez": torch.from_numpy(prop["ee_z_start"]).float(),
            "ori": F.normalize(torch.from_numpy(prop["ee_ori_start"]).float(), dim=-1, eps=1e-6),
            "gw": torch.from_numpy(prop["gw_mid"]).float(),
            "mag": mag,
            "mdir": mdir,
            "v0_t": v0_t,
            "dv_t": dv_t,
            "sv_t": sv_t,
        }

    tr_gt = _pack_gt(tr_act, cal_train_eps)
    va_gt = _pack_gt(va_act, s5_eps)
    tr_g = tr_gt["seg_g"]
    va_g = va_gt["seg_g"]
    n_tr = len(tr_g)
    n_va = len(va_g)

    g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]

    # Helper to compute Top-M coarse candidates strictly inside S5_cal_train bank (union_g2_e26full)
    def _retrieve_s5_coarse(q_g: np.ndarray, q_ep: np.ndarray) -> np.ndarray:
        bank_ep = torch.from_numpy(tr_gt["seg_ep"]).to(device)
        # G2 z_op cosine inside S5_cal_train
        bk_g2 = fb.g2_zop_u[tr_g].to(device, dtype=torch.float32)
        q_g2 = fb.g2_zop_u[q_g].to(device, dtype=torch.float32)
        s_g2 = q_g2 @ bk_g2.T
        same_ep = torch.from_numpy(q_ep).to(device)[:, None] == bank_ep[None, :]
        s_g2.masked_fill_(same_ep, -1e9)
        idx_g2 = torch.topk(s_g2, k=m_cand, dim=1).indices.cpu().numpy()

        # E26 Compat inside S5_cal_train
        qr_all, kr_all = fb.e26_vecs["e26_compat"]
        bk_e26 = kr_all[tr_g].to(device, dtype=torch.float32)
        q_e26 = qr_all[q_g].to(device, dtype=torch.float32)
        s_e26 = q_e26 @ bk_e26.T
        s_e26.masked_fill_(same_ep, -1e9)
        idx_e26 = torch.topk(s_e26, k=m_cand, dim=1).indices.cpu().numpy()

        merged_local = merge_candidate_lists_exact_budget([idx_g2, idx_e26], m_cand)
        return merged_local  # indices into tr_g [0..n_tr-1]

    tr_cand_local = _retrieve_s5_coarse(tr_g, tr_gt["seg_ep"])
    va_cand_local = _retrieve_s5_coarse(va_g, va_gt["seg_ep"])
    tr_cand_g = tr_g[tr_cand_local].astype(np.int32)
    va_cand_g = tr_g[va_cand_local].astype(np.int32)

    # Helper to compute EXACT multi-factor GT targets for (q_gt, cand_local into tr_gt)
    def _compute_s5_targets(q_gt: Dict[str, Any], cand_local: np.ndarray, cand_g: np.ndarray) -> Dict[str, torch.Tensor]:
        nq, M = cand_local.shape
        q_phi = q_gt["phi"].to(device)
        b_phi = tr_gt["phi"].to(device)
        q_a10 = q_gt["a10"].reshape(nq, -1).to(device, dtype=torch.float16)
        b_a10 = tr_gt["a10"].reshape(n_tr, -1).to(device, dtype=torch.float16)
        q_gp = q_gt["gp"].to(device)
        b_gp = tr_gt["gp"].to(device)
        q_ct = q_gt["ct"].to(device)
        b_ct = tr_gt["ct"].to(device)
        q_ez = q_gt["ez"].to(device)
        b_ez = tr_gt["ez"].to(device)
        q_ori = q_gt["ori"].to(device)
        b_ori = tr_gt["ori"].to(device)
        q_gw = q_gt["gw"].to(device)
        b_gw = tr_gt["gw"].to(device)
        q_mag = q_gt["mag"].to(device)
        b_mag = tr_gt["mag"].to(device)
        q_dir = q_gt["mdir"].to(device)
        b_dir = tr_gt["mdir"].to(device)

        d_act_o = torch.empty((nq, M), dtype=torch.float32)
        mae10_o = torch.empty((nq, M), dtype=torch.float32)
        phase_o = torch.empty((nq, M), dtype=torch.float32)
        geo_o = torch.empty((nq, M), dtype=torch.float32)
        dir_o = torch.empty((nq, M), dtype=torch.float32)
        exc_o = torch.empty((nq, M), dtype=torch.float32)
        compat_o = torch.empty((nq, M), dtype=torch.bool)
        hn_o = torch.empty((nq, M), dtype=torch.bool)

        # Self Frozen E19 PredMSE for queries
        q_zop = g2_mem_b[q_gt["seg_g"], :, :OP_DIM].to(device, dtype=torch.float32).reshape(nq, -1)
        q_v0 = q_gt["v0_t"].to(device, dtype=torch.float32)
        q_dv = q_gt["dv_t"].to(device, dtype=torch.float32)
        q_sv = q_gt["sv_t"].to(device, dtype=torch.float32)
        q_self_mse = _eval_fp_mse_pairs(fb.fp, q_v0, q_dv, q_sv, q_zop, device=device)

        # Pre-extract bank z_op on GPU (8495 * 1536 * 2 bytes = 26 MB)
        b_zop_fp16 = g2_mem_b[tr_g, :, :OP_DIM].to(device, dtype=torch.float16).reshape(n_tr, -1)

        for s in range(0, nq, 64):
            e = min(s + 64, nq)
            B = e - s
            cl = torch.from_numpy(cand_local[s:e]).to(device, dtype=torch.long)  # (B, M)
            cg = cand_g[s:e]

            da = torch.linalg.norm(q_phi[s:e, None, :] - b_phi[cl], dim=-1)
            m10 = (q_a10[s:e, None, :].float() - b_a10[cl].float()).abs().mean(dim=-1)
            sgp = q_gp[s:e, None] == b_gp[cl]
            sct = q_ct[s:e, None] == b_ct[cl]
            dz = (q_ez[s:e, None] - b_ez[cl]).abs()
            oric = (q_ori[s:e, None, :] * b_ori[cl]).sum(dim=-1)
            dgw = (q_gw[s:e, None] - b_gw[cl]).abs()
            v0c = (
                fb.v0_both_u[q_gt["seg_g"][s:e]].to(device, dtype=torch.float32)[:, None, :]
                * fb.v0_both_u[cg].to(device, dtype=torch.float32)
            ).sum(dim=-1)
            wrc = (
                fb.v0_wrist_u[q_gt["seg_g"][s:e]].to(device, dtype=torch.float32)[:, None, :]
                * fb.v0_wrist_u[cg].to(device, dtype=torch.float32)
            ).sum(dim=-1)

            dirc = (q_dir[s:e, None, :] * b_dir[cl]).sum(dim=-1)
            bmov = (q_mag[s:e, None] > 0.08) & (b_mag[cl] > 0.08)
            dpen = torch.where(bmov, F.relu(0.3 - dirc), torch.zeros_like(dirc))

            geo = (
                (dz / 0.12).clamp_max(2.0)
                + (1.0 - oric).clamp(0.0, 2.0) * 2.5
                + (dgw / 0.03).clamp_max(2.0) * 0.7
                + (1.0 - wrc).clamp(0.0, 2.0) * 0.6
            )
            ppen = (~sgp).float() * 1.0 + (sgp & (~sct)).float() * 0.45
            geo_ok = (dz <= 0.12) & (oric >= 0.80)

            comp = (da <= 0.45) & sgp & sct & geo_ok
            hn1 = (v0c >= 0.85) & ((da >= 0.65) | (~sgp))
            hn2 = (v0c >= 0.70) & bmov & (dirc <= -0.10)
            hn3 = (da <= 0.50) & ((~sgp) | (~sct) | (~geo_ok))
            hn = hn1 | hn2 | hn3 | (~sct)

            # Exact Frozen E19 Forward Predictor excess error (A <- B)
            v0_rep = q_v0[s:e, None].expand(B, M, 2, 768).reshape(B * M, 2, 768)
            dv_rep = q_dv[s:e, None].expand(B, M, 4, 2, 768).reshape(B * M, 4, 2, 768)
            sv_rep = q_sv[s:e, None].expand(B, M, 4).reshape(B * M, 4)
            zb_flat = b_zop_fp16[cl].reshape(B * M, -1).float()
            mse_ab = _eval_fp_mse_pairs(fb.fp, v0_rep, dv_rep, sv_rep, zb_flat, device=device, batch_size=4096).reshape(B, M)
            exc_ab = mse_ab - q_self_mse[s:e, None]

            d_act_o[s:e] = da.cpu()
            mae10_o[s:e] = m10.cpu()
            phase_o[s:e] = ppen.cpu()
            geo_o[s:e] = geo.cpu()
            dir_o[s:e] = dpen.cpu()
            exc_o[s:e] = exc_ab.cpu()
            compat_o[s:e] = comp.cpu()
            hn_o[s:e] = hn.cpu()

        return {
            "d_act": d_act_o.half(),
            "mae10": mae10_o.half(),
            "phase_pen": phase_o.half(),
            "geo_cost": geo_o.half(),
            "dir_pen": dir_o.half(),
            "exc_ab": exc_o.half(),
            "is_compat": compat_o,
            "is_hn": hn_o,
        }

    print("[E27 Phase B] Computing exact S5_cal_train & S5_cal_val targets + pair features...", flush=True)
    tr_tgts = _compute_s5_targets(tr_gt, tr_cand_local, tr_cand_g)
    va_tgts = _compute_s5_targets(va_gt, va_cand_local, va_cand_g)
    tr_feats = fb.compute_pair_scalars(tr_g, tr_cand_g)
    va_feats = fb.compute_pair_scalars(va_g, va_cand_g)

    # --- Build U95 V100 Unlabeled Video Pool (S5_cal_train -> REAL 210k V100 Top-128, ZERO U95 GT Actions!) ---
    print("[E27 Phase B] Building U95 V100 video-only Reuse + confidence-filtered pseudo pool (ZERO U95 GT actions)...", flush=True)
    pa_cache = torch.load(E27_PHASE_A_DIR / "coarse_candidates_top128.pt", map_location="cpu", weights_only=False)
    cal_train_rows = pa_cache["cal_train_rows"]
    u95_q_g = pa_cache["target_global_seg_idx"][cal_train_rows].astype(np.int64)
    assert np.array_equal(u95_q_g, tr_g), "Alignment check between Phase A cal_train_rows and S5_cal_train failed!"
    u95_cand_g = pa_cache["pools_M128"]["union_g2_e26full"][cal_train_rows].astype(np.int32)  # (8495, 128)

    u95_feats = fb.compute_pair_scalars(u95_q_g, u95_cand_g)

    # Video-only Frozen E19 ExcessPredMSE(A <- B) + Confidence-filtered proxy pseudo-targets
    # (Compares query A's legal S5_cal_train GT against donor B's 5-fold proxy prediction; NEVER touches U95 GT!)
    q_phi = tr_gt["phi"].to(device)
    q_a10 = tr_gt["a10"].reshape(n_tr, -1).to(device, dtype=torch.float16)
    q_gp = tr_gt["gp"].to(device)
    q_ct = tr_gt["ct"].to(device)
    q_ez = tr_gt["ez"].to(device)
    q_ori = tr_gt["ori"].to(device)
    q_gw = tr_gt["gw"].to(device)
    q_mag = tr_gt["mag"].to(device)
    q_dir = tr_gt["mdir"].to(device)

    q_zop = g2_mem_b[tr_g, :, :OP_DIM].to(device, dtype=torch.float32).reshape(n_tr, -1)
    q_v0 = tr_gt["v0_t"].to(device, dtype=torch.float32)
    q_dv = tr_gt["dv_t"].to(device, dtype=torch.float32)
    q_sv = tr_gt["sv_t"].to(device, dtype=torch.float32)
    q_self_mse = _eval_fp_mse_pairs(fb.fp, q_v0, q_dv, q_sv, q_zop, device=device)

    # Confidence threshold: median epistemic std across V100 bank (zero labels)
    v100_std_med = float(torch.median(fb.phi_std[ctx["train_global_seg_idx"]]).item())
    v100_std_q70 = float(torch.quantile(fb.phi_std[ctx["train_global_seg_idx"]], 0.70).item())

    u_dact = torch.empty((n_tr, m_cand), dtype=torch.float32)
    u_mae10 = torch.empty((n_tr, m_cand), dtype=torch.float32)
    u_ppen = torch.empty((n_tr, m_cand), dtype=torch.float32)
    u_geo = torch.empty((n_tr, m_cand), dtype=torch.float32)
    u_dir = torch.empty((n_tr, m_cand), dtype=torch.float32)
    u_exc = torch.empty((n_tr, m_cand), dtype=torch.float32)
    u_conf = torch.empty((n_tr, m_cand), dtype=torch.bool)
    u_comp = torch.empty((n_tr, m_cand), dtype=torch.bool)
    u_hn = torch.empty((n_tr, m_cand), dtype=torch.bool)

    for s in range(0, n_tr, 64):
        e = min(s + 64, n_tr)
        B = e - s
        cg = u95_cand_g[s:e]  # (B, M)
        uniq_c, inv_c = np.unique(cg.reshape(-1), return_inverse=True)
        inv_t = torch.from_numpy(inv_c.reshape(B, m_cand)).to(device, dtype=torch.long)

        # Donor B predictions from 5-fold S5 proxy (ZERO U95 GT actions!)
        bp = fb.phi_hat[uniq_c].to(device, dtype=torch.float32)[inv_t]
        ba10 = fb.a10_hat[uniq_c].reshape(len(uniq_c), -1).to(device, dtype=torch.float16)[inv_t]
        bgp_p = fb.gp_prob[uniq_c].to(device, dtype=torch.float32)[inv_t]
        bct_p = fb.ct_prob[uniq_c].to(device, dtype=torch.float32)[inv_t]
        bgeo = fb.geo_hat[uniq_c].to(device, dtype=torch.float32)[inv_t]
        bdir = fb.dp_dir[uniq_c].to(device, dtype=torch.float32)[inv_t]
        bmag = fb.dp_mag[uniq_c].to(device, dtype=torch.float32)[inv_t]
        bstd = fb.phi_std[uniq_c].to(device, dtype=torch.float32)[inv_t]

        da = torch.linalg.norm(q_phi[s:e, None, :] - bp, dim=-1)
        m10 = (q_a10[s:e, None, :].float() - ba10.float()).abs().mean(dim=-1)
        # Expected phase/contact mismatch probability from donor proxy softmax vs query S5 GT!
        p_same_gp = bgp_p.gather(-1, q_gp[s:e, None, None].expand(B, m_cand, 1)).squeeze(-1)
        p_same_ct = bct_p.gather(-1, q_ct[s:e, None, None].expand(B, m_cand, 1)).squeeze(-1)
        ppen = (1.0 - p_same_gp) * 1.0 + (p_same_gp - p_same_ct).clamp_min(0.0) * 0.45

        dz = (q_ez[s:e, None] - bgeo[..., 0]).abs()
        oric = (q_ori[s:e, None, :] * bgeo[..., 1:7]).sum(dim=-1)
        dgw = (q_gw[s:e, None] - bgeo[..., 7]).abs()
        wrc = (
            fb.v0_wrist_u[tr_g[s:e]].to(device, dtype=torch.float32)[:, None, :]
            * fb.v0_wrist_u[uniq_c].to(device, dtype=torch.float32)[inv_t]
        ).sum(dim=-1)
        geo = (
            (dz / 0.12).clamp_max(2.0)
            + (1.0 - oric).clamp(0.0, 2.0) * 2.5
            + (dgw / 0.03).clamp_max(2.0) * 0.7
            + (1.0 - wrc).clamp(0.0, 2.0) * 0.6
        )

        dirc = (q_dir[s:e, None, :] * bdir).sum(dim=-1)
        bmov = (q_mag[s:e, None] > 0.08) & (bmag > 0.08)
        dpen = torch.where(bmov, F.relu(0.3 - dirc), torch.zeros_like(dirc))

        # Exact video-only Frozen E19 ExcessPredMSE (A <- B)
        v0_rep = q_v0[s:e, None].expand(B, m_cand, 2, 768).reshape(B * m_cand, 2, 768)
        dv_rep = q_dv[s:e, None].expand(B, m_cand, 4, 2, 768).reshape(B * m_cand, 4, 2, 768)
        sv_rep = q_sv[s:e, None].expand(B, m_cand, 4).reshape(B * m_cand, 4)
        zb_u = g2_mem_b[uniq_c, :, :OP_DIM].to(device, dtype=torch.float16).reshape(len(uniq_c), -1)
        zb_flat = zb_u[inv_t].reshape(B * m_cand, -1).float()
        mse_ab = _eval_fp_mse_pairs(fb.fp, v0_rep, dv_rep, sv_rep, zb_flat, device=device, batch_size=4096).reshape(B, m_cand)
        exc_ab = mse_ab - q_self_mse[s:e, None]

        # Confidence filter: donor proxy epistemic std <= q70 AND high contact confidence (>= 0.80)
        # Ensure at least top-32 most confident per query are always kept so ListNet never degenerates
        ct_max_p = bct_p.max(dim=-1).values
        conf_raw = (bstd <= v100_std_q70) & (ct_max_p >= 0.80)
        # Fallback: if < 32 confident candidates, keep 32 lowest-std candidates
        need_fb = conf_raw.sum(dim=1) < 32
        if need_fb.any():
            std_thr = torch.topk(bstd, k=32, dim=1, largest=False).values[:, -1:]
            conf_raw = torch.where(need_fb[:, None], bstd <= std_thr, conf_raw)

        geo_ok = (dz <= 0.12) & (oric >= 0.80)
        comp = (da <= 0.45) & (p_same_ct >= 0.70) & geo_ok
        hn = (p_same_ct < 0.30) | ((da <= 0.50) & (~geo_ok))

        u_dact[s:e] = da.cpu()
        u_mae10[s:e] = m10.cpu()
        u_ppen[s:e] = ppen.cpu()
        u_geo[s:e] = geo.cpu()
        u_dir[s:e] = dpen.cpu()
        u_exc[s:e] = exc_ab.cpu()
        u_conf[s:e] = conf_raw.cpu()
        u_comp[s:e] = comp.cpu()
        u_hn[s:e] = hn.cpu()

    conf_keep_pct = 100.0 * float(u_conf.float().mean().item())
    print(
        f"[E27 Phase B] Built all training pools in {time.monotonic()-t0:.1f}s | "
        f"S5_tr D_act<0.10 frac={100.0*(tr_tgts['d_act'].float()<0.10).float().mean().item():.2f}% | "
        f"U95 conf-filtered keep={conf_keep_pct:.1f}% (std_med={v100_std_med:.4f})",
        flush=True,
    )

    payload = {
        "experiment": "e27_phase_b_pools",
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "m_cand": int(m_cand),
        "s5_train": {
            "q_global": tr_g.astype(np.int32),
            "cand_global": tr_cand_g,
            "feats": tr_feats,
            "tgts": tr_tgts,
        },
        "s5_val": {
            "q_global": va_g.astype(np.int32),
            "cand_global": va_cand_g,
            "feats": va_feats,
            "tgts": va_tgts,
        },
        "u95_v100": {
            "q_global": u95_q_g.astype(np.int32),
            "cand_global": u95_cand_g,
            "feats": u95_feats,
            "tgts": {
                "d_act": u_dact.half(),
                "mae10": u_mae10.half(),
                "phase_pen": u_ppen.half(),
                "geo_cost": u_geo.half(),
                "dir_pen": u_dir.half(),
                "exc_ab": u_exc.half(),
                "conf_mask": u_conf,
                "is_compat": u_comp,
                "is_hn": u_hn,
            },
            "conf_keep_pct": round(conf_keep_pct, 2),
        },
    }
    atomic_torch_save(payload, cache_path)
    return payload


def _build_target_cost(
    tgts: Dict[str, torch.Tensor],
    *,
    action_only: bool,
    no_reuse: bool,
) -> torch.Tensor:
    da = tgts["d_act"].float()
    m10 = tgts["mae10"].float()
    if action_only:
        return da + 10.0 * m10
    cost = da + 10.0 * m10 + 0.35 * tgts["phase_pen"].float() + 0.12 * tgts["geo_cost"].float() + 0.25 * tgts["dir_pen"].float()
    if not no_reuse:
        cost = cost + 2.0 * tgts["exc_ab"].float().clamp(0.0, 0.15)
    return cost


def train_single_reranker(
    spec: RerankerSpec,
    *,
    fb: SegmentFeatureBank,
    pools: Dict[str, Any],
    device: torch.device,
    force: bool = False,
) -> Tuple[CrossPairReranker, Dict[str, Any]]:
    run_dir = E27_PHASE_B_DIR / "models" / spec.run_key
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    sum_path = run_dir / "train_summary.json"

    if (not force) and ckpt_path.is_file() and sum_path.is_file():
        pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mod = CrossPairReranker(
            proj_dim=PROJ_DIM,
            use_latent=spec.use_latent,
            use_action_proxy=spec.use_action_proxy,
            use_reuse_dv=spec.use_reuse_dv,
            use_v0_ctx=spec.use_v0_ctx,
            dropout=0.0,
        )
        mod.load_state_dict(pl["state_dict"], strict=True)
        mod.eval().to(device)
        return mod, json.loads(sum_path.read_text())

    t0 = time.monotonic()
    seed_everything(spec.seed)

    model = CrossPairReranker(
        proj_dim=PROJ_DIM,
        use_latent=spec.use_latent,
        use_action_proxy=spec.use_action_proxy,
        use_reuse_dv=spec.use_reuse_dv,
        use_v0_ctx=spec.use_v0_ctx,
        dropout=spec.dropout,
    ).to(device)

    # Fit feature standardization strictly on S5_cal_train pairs
    tr_f = pools["s5_train"]["feats"]
    model.set_norm_stats(
        tr_f["latent_s"].float().mean(dim=(0, 1)).to(device),
        tr_f["latent_s"].float().std(dim=(0, 1)).to(device),
        tr_f["delta_a_s"].float().mean(dim=(0, 1)).to(device),
        tr_f["delta_a_s"].float().std(dim=(0, 1)).to(device),
        tr_f["delta_v_s"].float().mean(dim=(0, 1)).to(device),
        tr_f["delta_v_s"].float().std(dim=(0, 1)).to(device),
        tr_f["v0_ctx_s"].float().mean(dim=(0, 1)).to(device),
        tr_f["v0_ctx_s"].float().std(dim=(0, 1)).to(device),
    )

    # Move compact S5 embeddings & pool features to GPU (total < 1.2 GB on 49GB A6000!)
    x512_gpu = fb.x512.to(device)          # (234k, 512) fp16 = 240 MB
    phi_gpu = fb.phi_hat.to(device)        # (234k, 112) fp16 = 52 MB

    tr_qg = torch.from_numpy(pools["s5_train"]["q_global"]).to(device, dtype=torch.long)
    tr_cg = torch.from_numpy(pools["s5_train"]["cand_global"]).to(device, dtype=torch.long)
    tr_lat = tr_f["latent_s"].to(device)
    tr_da = tr_f["delta_a_s"].to(device)
    tr_dv = tr_f["delta_v_s"].to(device)
    tr_v0 = tr_f["v0_ctx_s"].to(device)
    tr_t = pools["s5_train"]["tgts"]
    tr_cost = _build_target_cost(tr_t, action_only=spec.action_only_loss, no_reuse=spec.no_reuse_loss).to(device)
    tr_dact = tr_t["d_act"].float().to(device)
    tr_comp = tr_t["is_compat"].to(device)
    tr_hn = tr_t["is_hn"].to(device)

    va_f = pools["s5_val"]["feats"]
    va_qg = torch.from_numpy(pools["s5_val"]["q_global"]).to(device, dtype=torch.long)
    va_cg = torch.from_numpy(pools["s5_val"]["cand_global"]).to(device, dtype=torch.long)
    va_lat = va_f["latent_s"].to(device)
    va_da = va_f["delta_a_s"].to(device)
    va_dv = va_f["delta_v_s"].to(device)
    va_v0 = va_f["v0_ctx_s"].to(device)
    va_t = pools["s5_val"]["tgts"]
    va_cost = _build_target_cost(va_t, action_only=spec.action_only_loss, no_reuse=spec.no_reuse_loss).to(device)
    va_mae10 = va_t["mae10"].float().to(device)
    va_dact = va_t["d_act"].float().to(device)
    va_ppen = va_t["phase_pen"].float().to(device)
    va_exc = va_t["exc_ab"].float().to(device)

    if spec.use_u95_supervision:
        u_f = pools["u95_v100"]["feats"]
        u_qg = torch.from_numpy(pools["u95_v100"]["q_global"]).to(device, dtype=torch.long)
        u_cg = torch.from_numpy(pools["u95_v100"]["cand_global"]).to(device, dtype=torch.long)
        u_lat = u_f["latent_s"].to(device)
        u_da = u_f["delta_a_s"].to(device)
        u_dv = u_f["delta_v_s"].to(device)
        u_v0 = u_f["v0_ctx_s"].to(device)
        u_t = pools["u95_v100"]["tgts"]
        u_cost = _build_target_cost(u_t, action_only=spec.action_only_loss, no_reuse=spec.no_reuse_loss).to(device)
        u_dact = u_t["d_act"].float().to(device)
        u_comp = u_t["is_compat"].to(device)
        u_hn = u_t["is_hn"].to(device)
        u_conf = u_t["conf_mask"].to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec.steps, eta_min=spec.lr * 0.05)

    n_tr = len(tr_qg)
    n_va = len(va_qg)
    best_sel = float("inf")
    best_step = 0
    best_state: Dict[str, torch.Tensor] = {}
    best_cv: Dict[str, float] = {}

    @torch.inference_mode()
    def _eval_cal_val() -> Dict[str, float]:
        model.eval()
        scores_all = torch.empty((n_va, va_cg.shape[1]), device=device, dtype=torch.float32)
        for s in range(0, n_va, 128):
            e = min(s + 128, n_va)
            qg_b = va_qg[s:e]
            cg_b = va_cg[s:e]
            scores_all[s:e] = model(
                x_a=x512_gpu[qg_b],
                x_b=x512_gpu[cg_b],
                phi_a=phi_gpu[qg_b],
                phi_b=phi_gpu[cg_b],
                latent_s=va_lat[s:e],
                delta_a_s=va_da[s:e],
                delta_v_s=va_dv[s:e],
                v0_ctx_s=va_v0[s:e],
            )
        top8_idx = torch.topk(scores_all, k=8, dim=1).indices
        t1 = top8_idx[:, 0:1]
        mae1 = va_mae10.gather(1, t1).mean().item()
        mae8 = va_mae10.gather(1, top8_idx).mean().item()
        dact1 = va_dact.gather(1, t1).mean().item()
        cost1 = va_cost.gather(1, t1).mean().item()
        cost8 = va_cost.gather(1, top8_idx).mean().item()
        ct_ok1 = (va_ppen.gather(1, t1) < 0.01).float().mean().item()
        exc1 = va_exc.gather(1, t1).mean().item()
        # Selection score: primarily Top-1 & Top-8 target cost on S5_cal_val (zero Val leakage!)
        sel = 0.65 * cost1 + 0.35 * cost8
        return {
            "sel_score": round(sel, 5),
            "mae10_top1": round(mae1, 6),
            "mae10_top8": round(mae8, 6),
            "d_act_top1": round(dact1, 5),
            "same_ct_top1_pct": round(100.0 * ct_ok1, 2),
            "exc_pred_top1": round(exc1, 6),
        }

    # Step 0 baseline check
    cv0 = _eval_cal_val()
    best_sel = cv0["sel_score"]
    best_cv = cv0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for step in range(1, spec.steps + 1):
        model.train()
        idx = torch.randint(0, n_tr, (spec.batch_size,), device=device)
        qg_b = tr_qg[idx]
        cg_b = tr_cg[idx]
        sc = model(
            x_a=x512_gpu[qg_b],
            x_b=x512_gpu[cg_b],
            phi_a=phi_gpu[qg_b],
            phi_b=phi_gpu[cg_b],
            latent_s=tr_lat[idx],
            delta_a_s=tr_da[idx],
            delta_v_s=tr_dv[idx],
            v0_ctx_s=tr_v0[idx],
        )
        loss_s5, _ = _compute_listwise_and_fine_loss(sc, tr_cost[idx], tr_dact[idx], tr_comp[idx], tr_hn[idx])
        loss = loss_s5

        if spec.use_u95_supervision and spec.u95_weight > 0.0:
            uidx = torch.randint(0, n_tr, (spec.batch_size // 2,), device=device)
            u_sc = model(
                x_a=x512_gpu[u_qg[uidx]],
                x_b=x512_gpu[u_cg[uidx]],
                phi_a=phi_gpu[u_qg[uidx]],
                phi_b=phi_gpu[u_cg[uidx]],
                latent_s=u_lat[uidx],
                delta_a_s=u_da[uidx],
                delta_v_s=u_dv[uidx],
                v0_ctx_s=u_v0[uidx],
            )
            loss_u, _ = _compute_listwise_and_fine_loss(
                u_sc, u_cost[uidx], u_dact[uidx], u_comp[uidx], u_hn[uidx], valid_mask=u_conf[uidx]
            )
            loss = loss + spec.u95_weight * loss_u

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % spec.eval_every == 0 or step == spec.steps:
            cv = _eval_cal_val()
            if cv["sel_score"] < best_sel:
                best_sel = cv["sel_score"]
                best_step = step
                best_cv = cv
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state, strict=True)
    model.eval()
    elapsed = round(time.monotonic() - t0, 2)
    print(
        f"[E27 Train] {spec.run_key:<20s} ({model.count_trainable_params()/1e6:.2f}M) | best_step={best_step:4d} "
        f"| S5_cal_val MAE10={best_cv['mae10_top1']:.5f} (T8={best_cv['mae10_top8']:.5f}) "
        f"CT={best_cv['same_ct_top1_pct']:.1f}% Exc={best_cv['exc_pred_top1']:.5f} | {elapsed}s",
        flush=True,
    )

    ckpt_payload = {
        "experiment": "e27_reranker",
        "spec": asdict(spec),
        "trainable_params": model.count_trainable_params(),
        "best_step": int(best_step),
        "s5_cal_val_best": best_cv,
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "uses_future_frames": False,
        "state_dict": best_state,
    }
    atomic_torch_save(ckpt_payload, ckpt_path)

    summary = {
        "run_key": spec.run_key,
        "display_name": spec.display_name,
        "spec": asdict(spec),
        "trainable_params": model.count_trainable_params(),
        "best_step": int(best_step),
        "s5_cal_val_step0": cv0,
        "s5_cal_val_best": best_cv,
        "elapsed_sec": elapsed,
    }
    atomic_write_json(summary, sum_path)
    return model, summary


@torch.inference_mode()
def score_pool_with_reranker(
    model: CrossPairReranker,
    *,
    fb: SegmentFeatureBank,
    q_global: np.ndarray,
    cand_global: np.ndarray,
    feats: Dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Score `(N_q, M)` candidates on GPU; returns float32 `(N_q, M)` scores."""
    model.eval()
    n_q, M = cand_global.shape
    scores_out = np.empty((n_q, M), dtype=np.float32)
    x512_gpu = fb.x512.to(device)
    phi_gpu = fb.phi_hat.to(device)

    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        qg = torch.from_numpy(q_global[s:e]).to(device, dtype=torch.long)
        cg = torch.from_numpy(cand_global[s:e]).to(device, dtype=torch.long)
        sc = model(
            x_a=x512_gpu[qg],
            x_b=x512_gpu[cg],
            phi_a=phi_gpu[qg],
            phi_b=phi_gpu[cg],
            latent_s=feats["latent_s"][s:e].to(device),
            delta_a_s=feats["delta_a_s"][s:e].to(device),
            delta_v_s=feats["delta_v_s"][s:e].to(device),
            v0_ctx_s=feats["v0_ctx_s"][s:e].to(device),
        )
        scores_out[s:e] = sc.cpu().numpy()
    return scores_out


def _rerank_top_k(cand_global: np.ndarray, scores: np.ndarray, k: int = LOCAL_TOP_K) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, axis=1)[:, :k]
    rows = np.arange(len(cand_global))[:, None]
    return cand_global[rows, order].astype(np.int32), scores[rows, order].astype(np.float32)


def run_phase_b_train_and_eval(
    device: torch.device = torch.device("cuda"),
    force_pools: bool = False,
    force_train: bool = False,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    E27_PHASE_B_DIR.mkdir(parents=True, exist_ok=True)
    E27_TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print("[E27 Phase B] Initializing SegmentFeatureBank (frozen G2, E26, E19 FP, S5 Action Proxy)...", flush=True)
    fb = SegmentFeatureBank(device=device)
    ctx = fb.ctx
    pools = build_phase_b_training_pools(fb, device=device, m_cand=128, force=force_pools)

    # Train all Phase B reranker models + ablations
    trained_models: Dict[str, CrossPairReranker] = {}
    train_summaries: Dict[str, Any] = {}
    for rk, spec in RERANKER_SPECS.items():
        mod, tsum = train_single_reranker(spec, fb=fb, pools=pools, device=device, force=force_train)
        trained_models[rk] = mod
        train_summaries[rk] = tsum

    # -----------------------------------------------------------------------
    # Comprehensive Independent Val (23,390 queries -> 210,701 V100) Evaluation
    # -----------------------------------------------------------------------
    pa_cache = torch.load(E27_PHASE_A_DIR / "coarse_candidates_top128.pt", map_location="cpu", weights_only=False)
    target_idx = pa_cache["target_global_seg_idx"].astype(np.int64)
    val_rows = pa_cache["val_rows"]
    val_segs = ctx["val_global_seg_idx"]
    val_eps = ctx["val_eps"]
    target_eps = ctx["target_eps"]
    mem_lengths = ctx["mem_lengths"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_folds = ctx["ep_folds"]

    # Primary coarse pool (selected strictly on S5_cal_val in Phase A): union_g2_e26full M=128
    primary_pool_name = pa_cache["best_by_budget_s5_cal_val"]["M128"]
    print(f"\n[E27 Phase B] Computing zero-future-frame pair features for all 33,889 queries on primary pool '{primary_pool_name}' (M=128)...", flush=True)
    cand_primary_all = pa_cache["pools_M128"][primary_pool_name]  # (33889, 128)
    feats_primary_all = fb.compute_pair_scalars(target_idx, cand_primary_all)

    # Also compute features on alternative coarse pools for Recall-vs-Rerank decomposition (Val only)
    alt_pools_val = {
        "g2_m128": pa_cache["pools_M128"]["g2_zop_cos"][val_rows],
        "e26sym_m128": pa_cache["pools_M128"]["e26_sym"][val_rows],
        "g2_m64": pa_cache["pools_M64"]["g2_zop_cos"][val_rows],
        "union_m64": pa_cache["pools_M64"][pa_cache["best_by_budget_s5_cal_val"]["M64"]][val_rows],
    }

    # Load offline Val ground truth (strictly for evaluation!)
    stats, a10_seg, a7_seg, phi_seg = load_action_stats_and_all_actions(ctx)
    grip_phase = classify_gripper_phase(a7_seg[:, :, 6])
    prop_eval = _load_all_proprio_geometry_for_eval(ctx, grip_phase)
    g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    seg_v0_unit = F.normalize(seg_v0.float().reshape(len(seg_v0), -1), dim=-1)

    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ep_lens = ctx["ep_lengths"]
    val_v0, val_dv, val_sv = _gather_clip_targets_for_segments(
        val_segs,
        frame_feats=frame_feats,
        frame_offs=frame_offs,
        ep_lens=ep_lens,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    val_zop_self = g2_mem_b[val_segs, :, :OP_DIM]
    val_self_mse = _eval_forward_pred_mse_per_pair(fb.fp, val_v0, val_dv, val_sv, val_zop_self, device=device)
    val_dv_ms_mean = float(
        ((val_dv.float().square().mean(dim=(2, 3)) * val_sv).sum(dim=1) / val_sv.sum(dim=1).clamp_min(1.0)).mean().item()
    )

    # Precompute Val ground-truth D_act & MAE10 inside primary_pool (for within-Top128 Spearman & Oracle diagnostics)
    cand_primary_val = cand_primary_all[val_rows]
    n_val = len(val_segs)
    M = cand_primary_val.shape[1]
    val_pool_dact = np.empty((n_val, M), dtype=np.float32)
    val_pool_mae10 = np.empty((n_val, M), dtype=np.float32)
    val_pool_ct_ok = np.empty((n_val, M), dtype=np.bool_)
    val_pool_geo_ok = np.empty((n_val, M), dtype=np.bool_)
    phi_gpu_gt = torch.from_numpy(phi_seg).to(device)
    a10_gpu_gt = torch.from_numpy(a10_seg.reshape(len(a10_seg), -1)).to(device, dtype=torch.float16)
    ct_all = prop_eval["contact_state"]
    ez_all = prop_eval["ee_z"]
    ori_all = prop_eval["ee_ori"]
    for s in range(0, n_val, 512):
        e = min(s + 512, n_val)
        qg = torch.from_numpy(val_segs[s:e]).to(device, dtype=torch.long)
        cg = torch.from_numpy(cand_primary_val[s:e]).to(device, dtype=torch.long)
        val_pool_dact[s:e] = torch.linalg.norm(phi_gpu_gt[qg, None, :] - phi_gpu_gt[cg], dim=-1).cpu().numpy()
        val_pool_mae10[s:e] = (a10_gpu_gt[qg, None, :].float() - a10_gpu_gt[cg].float()).abs().mean(dim=-1).cpu().numpy()
        val_pool_ct_ok[s:e] = ct_all[val_segs[s:e]][:, None] == ct_all[cand_primary_val[s:e]]
        dz = np.abs(ez_all[val_segs[s:e]][:, None] - ez_all[cand_primary_val[s:e]])
        oric = (ori_all[val_segs[s:e]][:, None, :] * ori_all[cand_primary_val[s:e]]).sum(axis=-1)
        val_pool_geo_ok[s:e] = (dz <= 0.12) & (oric >= 0.80)
    del phi_gpu_gt, a10_gpu_gt
    torch.cuda.empty_cache()

    import e25.phase_b_eval as _e25_pb

    all_eval_display: Dict[str, str] = {
        "g2_zop_cos": "G2 z_op Cosine (Baseline)",
        "e26_sym": "E26 Sym (Coarse Baseline)",
        "e26_dir_cal": "E26 Dir-Cal (Coarse Baseline)",
        "e26_compat": "E26 Full (Coarse Baseline)",
        "e27_action_proxy_direct": "S5 Action Proxy Direct (-||phi_hat||)",
        "e27_dv_only_direct": "Frozen E19 dv_hat Direct (-MSE_AB)",
        **{rk: sp.display_name for rk, sp in RERANKER_SPECS.items()},
        "e27_full_on_g2_m128": "E27 Full on G2 Top-128 Pool",
        "e27_full_on_e26sym_m128": "E27 Full on E26 Sym Top-128 Pool",
        "e27_full_on_g2_m64": "E27 Full on G2 Top-64 Pool",
        "e27_full_on_union_m64": "E27 Full on Merged Top-64 Pool",
        "oracle_top128_action": "Oracle Action inside Top-128 (Upper Bound)",
        "oracle_top128_compat": "Oracle Compat inside Top-128 (Upper Bound)",
        "hard_neg_top128": "Hard Negative inside Top-128 (Adversarial)",
    }
    _e25_pb.METHOD_DISPLAY_NAMES.update(all_eval_display)

    def _save_and_eval_method(
        mkey: str,
        top8_all_or_val: np.ndarray,
        score8_all_or_val: np.ndarray,
        *,
        is_all_targets: bool,
        within_pool_scores_val: Optional[np.ndarray] = None,
        save_table: bool = False,
        is_oracle: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        if is_all_targets:
            _verify_table_invariants(
                method_key=mkey,
                top_global=top8_all_or_val,
                target_global_seg_idx=target_idx,
                seg_ep_ids=seg_ep_ids,
                anchor_steps=anchor_steps,
                ep_folds=ep_folds,
            )
            ep_seg_map, ep_score_map = _pack_ep_maps(top8_all_or_val, score8_all_or_val, target_eps, mem_lengths)
            if save_table:
                out_p = E27_TABLES_DIR / f"{mkey}_top8.pt"
                torch.save(
                    {
                        "experiment": "e27",
                        "method_key": mkey,
                        "display_name": all_eval_display[mkey],
                        "uses_task_id": False,
                        "uses_layout_id": False,
                        "uses_query_future_frames": False,
                        "uses_gt_actions_oracle": is_oracle,
                        "local_top_k": LOCAL_TOP_K,
                        "ep_seg_map": ep_seg_map,
                        "ep_score_map": ep_score_map,
                    },
                    out_p,
                )
            ret8_val = top8_all_or_val[val_rows].astype(np.int64)
        else:
            # Val-only table (for pool ablations & diagnostic upper/lower bounds)
            _verify_table_invariants(
                method_key=mkey,
                top_global=top8_all_or_val,
                target_global_seg_idx=val_segs,
                seg_ep_ids=seg_ep_ids,
                anchor_steps=anchor_steps,
                ep_folds=ep_folds,
            )
            ep_seg_map, ep_score_map = _pack_ep_maps(top8_all_or_val, score8_all_or_val, val_eps, mem_lengths)
            if save_table:
                out_p = E27_TABLES_DIR / f"{mkey}_val_top8.pt"
                torch.save(
                    {
                        "experiment": "e27",
                        "method_key": mkey,
                        "display_name": all_eval_display[mkey],
                        "uses_task_id": False,
                        "uses_layout_id": False,
                        "uses_query_future_frames": False,
                        "uses_gt_actions_oracle": is_oracle,
                        "local_top_k": LOCAL_TOP_K,
                        "ep_seg_map": ep_seg_map,
                        "ep_score_map": ep_score_map,
                    },
                    out_p,
                )
            ret8_val = top8_all_or_val.astype(np.int64)

        v_sum, v_ps = _evaluate_split_table_metrics(
            method_key=mkey,
            ep_seg_map=ep_seg_map,
            ep_score_map=ep_score_map,
            eval_eps=val_eps,
            ctx=ctx,
            a10_seg=a10_seg,
            a7_seg=a7_seg,
            phi_seg=phi_seg,
            grip_phase=grip_phase,
            seg_v0_unit=seg_v0_unit,
            stats=stats,
            fp=fb.fp,
            val_v0=val_v0,
            val_dv=val_dv,
            val_sv=val_sv,
            val_self_mse=val_self_mse,
            val_dv_ms_mean=val_dv_ms_mean,
            g2_mem_b=g2_mem_b,
            device=device,
        )
        cg_sum, cg_ps = _compute_contact_and_geometry_metrics(val_segs, ret8_val, prop_eval, a7_seg)
        v_sum["display_name"] = all_eval_display[mkey]
        v_sum["contact_and_geometry"] = cg_sum
        v_ps.update(cg_ps)

        # Fine-grained D_act < 0.10 Top-1 hit rate (specifically targets E27 core metric!)
        fine010_t1 = (v_ps["d_act_top1"] < 0.10).astype(np.float32)
        v_sum["fine_dact_lt_010_top1_pct"] = round(100.0 * float(fine010_t1.mean()), 2)
        v_ps["fine_dact_lt_010_top1"] = fine010_t1

        if within_pool_scores_val is not None:
            rho_d = float(_rowwise_spearman(within_pool_scores_val, -val_pool_dact).mean())
            rho_m = float(_rowwise_spearman(within_pool_scores_val, -val_pool_mae10).mean())
            v_sum["within_top128_rho_neg_dact"] = round(rho_d, 4)
            v_sum["within_top128_rho_neg_mae10"] = round(rho_m, 4)

        print(
            f"[E27 Val] {mkey:<24s} | MAE10={v_sum['mae10_top1']:.5f} (T8={v_sum['mae10_top8_mean']:.5f}) "
            f"| D_act={v_sum['d_act_top1']:.4f} (<0.1:{v_sum['fine_dact_lt_010_top1_pct']:.1f}%) "
            f"| GP={v_sum['same_grip_phase_top1_pct']:.1f}% CT={cg_sum['same_contact_top1_pct']:.1f}% "
            f"GeoOK={cg_sum['geo_contact_compat_top1_pct']:.1f}% "
            f"| PredMSE={v_sum['e19_predictor']['pred_mse_top1']:.5f} | Gini={v_sum['hubness']['gini_top1']:.4f}",
            flush=True,
        )
        return v_sum, v_ps

    val_summaries: Dict[str, Any] = {}
    val_per_seg: Dict[str, Dict[str, np.ndarray]] = {}

    # 1. Coarse Baselines (G2 z_op, E26 Sym, E26 Dir-Cal, E26 Full)
    for bkey, col_idx in (("g2_zop_cos", 0), ("e26_sym", 3), ("e26_dir_cal", 4), ("e26_compat", 5)):
        t8_g = pa_cache["top128_base_idx"][bkey][:, :LOCAL_TOP_K]
        t8_s = pa_cache["top128_base_score"][bkey][:, :LOCAL_TOP_K]
        wp_sc = feats_primary_all["latent_s"][val_rows, :, col_idx].float().numpy()
        val_summaries[bkey], val_per_seg[bkey] = _save_and_eval_method(
            bkey, t8_g, t8_s, is_all_targets=True, within_pool_scores_val=wp_sc, save_table=(bkey in ("g2_zop_cos", "e26_sym"))
        )

    # 2. Zero-Reranker Direct Baselines inside Top-128 (Action Proxy Direct & E19 dv_hat Direct)
    ap_sc_all = -feats_primary_all["delta_a_s"][:, :, 0].float().numpy()  # -d_phi_total
    t8_g, t8_s = _rerank_top_k(cand_primary_all, ap_sc_all, LOCAL_TOP_K)
    val_summaries["e27_action_proxy_direct"], val_per_seg["e27_action_proxy_direct"] = _save_and_eval_method(
        "e27_action_proxy_direct", t8_g, t8_s, is_all_targets=True, within_pool_scores_val=ap_sc_all[val_rows], save_table=True
    )

    dv_sc_all = -feats_primary_all["delta_v_s"][:, :, 0].float().numpy()  # -mse_ab
    t8_g, t8_s = _rerank_top_k(cand_primary_all, dv_sc_all, LOCAL_TOP_K)
    val_summaries["e27_dv_only_direct"], val_per_seg["e27_dv_only_direct"] = _save_and_eval_method(
        "e27_dv_only_direct", t8_g, t8_s, is_all_targets=True, within_pool_scores_val=dv_sc_all[val_rows], save_table=False
    )

    # 3. All Trained E27 Cross-Pair Rerankers on primary Top-128 pool
    for rk, mod in trained_models.items():
        sc_all = score_pool_with_reranker(
            mod, fb=fb, q_global=target_idx, cand_global=cand_primary_all, feats=feats_primary_all, device=device
        )
        t8_g, t8_s = _rerank_top_k(cand_primary_all, sc_all, LOCAL_TOP_K)
        val_summaries[rk], val_per_seg[rk] = _save_and_eval_method(
            rk,
            t8_g,
            t8_s,
            is_all_targets=True,
            within_pool_scores_val=sc_all[val_rows],
            save_table=(rk in ("e27_full", "e27_s5_only", "e27_no_reuse", "e27_action_only")),
        )

    # 4. Coarse Pool Isolation: E27 Full applied to G2 M128, E26 Sym M128, G2 M64, Merged M64 (Val)
    full_mod = trained_models["e27_full"]
    for pname, alt_cand_val in alt_pools_val.items():
        mkey = f"e27_full_on_{pname}"
        alt_feats = fb.compute_pair_scalars(val_segs, alt_cand_val)
        sc_alt = score_pool_with_reranker(
            full_mod, fb=fb, q_global=val_segs, cand_global=alt_cand_val, feats=alt_feats, device=device
        )
        t8_g, t8_s = _rerank_top_k(alt_cand_val, sc_alt, LOCAL_TOP_K)
        val_summaries[mkey], val_per_seg[mkey] = _save_and_eval_method(
            mkey, t8_g, t8_s, is_all_targets=False, save_table=False
        )

    # 5. Offline Upper Bounds & Adversarial Hard Negative inside Top-128 (for Phase B & Phase C!)
    # Oracle Action inside Top-128 (by -d_act)
    ora_act_sc = -val_pool_dact
    t8_g, t8_s = _rerank_top_k(cand_primary_val, ora_act_sc, LOCAL_TOP_K)
    val_summaries["oracle_top128_action"], val_per_seg["oracle_top128_action"] = _save_and_eval_method(
        "oracle_top128_action", t8_g, t8_s, is_all_targets=False, within_pool_scores_val=ora_act_sc, save_table=True, is_oracle=True
    )

    # Oracle Compat inside Top-128 (same contact & geo_ok preferred, then lowest d_act)
    ora_comp_sc = -(val_pool_dact + (~val_pool_ct_ok).astype(np.float32) * 1.0 + (~val_pool_geo_ok).astype(np.float32) * 0.5)
    t8_g, t8_s = _rerank_top_k(cand_primary_val, ora_comp_sc, LOCAL_TOP_K)
    val_summaries["oracle_top128_compat"], val_per_seg["oracle_top128_compat"] = _save_and_eval_method(
        "oracle_top128_compat", t8_g, t8_s, is_all_targets=False, within_pool_scores_val=ora_comp_sc, save_table=True, is_oracle=True
    )

    # Hard Negative inside Top-128 (highest D_act + contact/geo conflict inside the coarse Top-128 pool!)
    hn_sc = val_pool_dact + (~val_pool_ct_ok).astype(np.float32) * 0.5 + (~val_pool_geo_ok).astype(np.float32) * 0.3
    t8_g, t8_s = _rerank_top_k(cand_primary_val, hn_sc, LOCAL_TOP_K)
    val_summaries["hard_neg_top128"], val_per_seg["hard_neg_top128"] = _save_and_eval_method(
        "hard_neg_top128", t8_g, t8_s, is_all_targets=False, within_pool_scores_val=hn_sc, save_table=True, is_oracle=True
    )

    # Paired Bootstrap 95% CIs on all 23,390 independent Val queries
    contrasts = [
        ("e27_full_vs_g2", "g2_zop_cos", "e27_full"),
        ("e27_full_vs_e26_sym", "e26_sym", "e27_full"),
        ("e27_full_vs_e26_dircal", "e26_dir_cal", "e27_full"),
        ("e27_full_vs_s5_only", "e27_s5_only", "e27_full"),
        ("e27_full_vs_no_reuse", "e27_no_reuse", "e27_full"),
        ("e27_full_vs_action_only", "e27_action_only", "e27_full"),
        ("e27_full_vs_no_action_proxy", "e27_no_action_proxy", "e27_full"),
        ("e27_full_vs_latent_only", "e27_latent_only", "e27_full"),
        ("e27_full_vs_ap_direct", "e27_action_proxy_direct", "e27_full"),
        ("e27_s5_only_vs_g2", "g2_zop_cos", "e27_s5_only"),
        ("e27_full_union_vs_g2pool", "e27_full_on_g2_m128", "e27_full"),
        ("e27_full_on_g2_vs_g2", "g2_zop_cos", "e27_full_on_g2_m128"),
    ]
    paired_boot: Dict[str, Any] = {}
    for cname, ak, bk in contrasts:
        paired_boot[cname] = {
            m: _paired_bootstrap_diff(val_per_seg[ak][m], val_per_seg[bk][m], n_boot=2000, seed=27042)
            for m in (
                "mae10_top1",
                "mae10_top8_mean",
                "norm_mae7_top1",
                "d_act_top1",
                "fine_dact_lt_010_top1",
                "same_gp_top1",
                "same_ct_top1",
                "geo_contact_ok_top1",
                "compat_top1",
                "pred_mse_top1",
            )
        }

    # Print key paired bootstrap contrasts
    print("\n=== [E27 Phase B] Key Paired Bootstrap Contrasts (Val n=23,390) ===", flush=True)
    for cname in (
        "e27_full_vs_g2",
        "e27_full_vs_e26_sym",
        "e27_full_vs_s5_only",
        "e27_full_vs_no_reuse",
        "e27_full_vs_action_only",
        "e27_full_vs_no_action_proxy",
        "e27_full_vs_latent_only",
        "e27_full_union_vs_g2pool",
    ):
        b = paired_boot[cname]
        print(
            f"  {cname:<28s} | dMAE10={b['mae10_top1']['delta']:+.6f} ({'*' if b['mae10_top1']['significant_95'] else ' '}) "
            f"| dT8={b['mae10_top8_mean']['delta']:+.6f} ({'*' if b['mae10_top8_mean']['significant_95'] else ' '}) "
            f"| dCT={100*b['same_ct_top1']['delta']:+.2f}pp ({'*' if b['same_ct_top1']['significant_95'] else ' '}) "
            f"| dGeoOK={100*b['geo_contact_ok_top1']['delta']:+.2f}pp "
            f"| dPredMSE={b['pred_mse_top1']['delta']:+.6f} ({'*' if b['pred_mse_top1']['significant_95'] else ' '})",
            flush=True,
        )

    results = {
        "experiment": "e27_phase_b_reranker",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "primary_coarse_pool": primary_pool_name,
        "train_summaries": train_summaries,
        "val_metrics": val_summaries,
        "val_paired_bootstrap": paired_boot,
    }
    out_json = E27_PHASE_B_DIR / "phase_b_reranker_results.json"
    atomic_write_json(results, out_json)

    # Save CSV summary
    csv_path = E27_PHASE_B_DIR / "phase_b_val_summary.csv"
    cols = [
        "method_key",
        "display_name",
        "mae10_top1",
        "mae10_top8_mean",
        "norm_mae7_top1",
        "d_act_top1",
        "fine_dact_lt_010_top1_pct",
        "same_grip_phase_top1_pct",
        "same_contact_top1_pct",
        "geo_contact_compat_top1_pct",
        "grasp_f1_pct",
        "release_f1_pct",
        "compat_hit_at_1_pct",
        "xlt_mae10_top1",
        "pred_mse_top1",
        "excess_pred_mse_top1",
        "gini_top1",
        "within_top128_rho_neg_dact",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for mk, r in val_summaries.items():
            xs = r["scene_regimes"].get("cross_layout_cross_task", {})
            w.writerow(
                {
                    "method_key": mk,
                    "display_name": r["display_name"],
                    "mae10_top1": r["mae10_top1"],
                    "mae10_top8_mean": r["mae10_top8_mean"],
                    "norm_mae7_top1": r["norm_mae7_top1"],
                    "d_act_top1": r["d_act_top1"],
                    "fine_dact_lt_010_top1_pct": r["fine_dact_lt_010_top1_pct"],
                    "same_grip_phase_top1_pct": r["same_grip_phase_top1_pct"],
                    "same_contact_top1_pct": r["contact_and_geometry"]["same_contact_top1_pct"],
                    "geo_contact_compat_top1_pct": r["contact_and_geometry"]["geo_contact_compat_top1_pct"],
                    "grasp_f1_pct": r["grasp_phase"]["top1_f1_pct"],
                    "release_f1_pct": r["release_phase"]["top1_f1_pct"],
                    "compat_hit_at_1_pct": r["compat_hit_at_1_pct"],
                    "xlt_mae10_top1": xs.get("mae10_top1", ""),
                    "pred_mse_top1": r["e19_predictor"]["pred_mse_top1"],
                    "excess_pred_mse_top1": r["e19_predictor"]["excess_pred_mse_top1"],
                    "gini_top1": r["hubness"]["gini_top1"],
                    "within_top128_rho_neg_dact": r.get("within_top128_rho_neg_dact", ""),
                }
            )

    print(f"\n[E27 Phase B] Finished in {results['elapsed_sec']}s -> {out_json}", flush=True)
    return results


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_phase_b_train_and_eval(device=dev, force_pools=False, force_train=True)
