"""E26 Training Script — Reuse-Aligned Behavioral Compatibility Learning.

Trains the lightweight (~0.86M param) directed projection heads (P_q, P_k) and
compatibility scorer R_theta(h_A, h_B) on top of STRICTLY FROZEN G2 Full `z_op`:

    L = L_compat + lambda_reuse * L_reuse + lambda_reg * L_reg

Where:
  - L_compat (strictly on 5% labeled S5_cal_train, 560 episodes / 8,495 segments):
      1. Explicit cross-layout, cross-task positive vs 3 Hard Negative categories
         (HN1: same-scene diff-op; HN2: visually-similar opposite motion direction;
          HN3: action-similar phase/contact/interaction-geometry conflict) using
         Pairwise Ranking Loss max(0, m - s(A<-B+) + s(A<-B-)).
      2. Fine-grained multi-factor pairwise ranking across the M=96 candidate pool
         combining normalized motion, grasp/contact/release phase, interaction geometry,
         and directed visual state-change transfer excess error.
      3. Directional pairwise ranking on high-compatibility pairs where Excess(A<-B)
         and Excess(B<-A) differ meaningfully.
  - L_reuse (on 65,536 unlabeled V100 train segments via FROZEN E19 forward_pred):
      Auxiliary cross-demo state-change prediction loss (soft + top-1 straight-through)
      keeping retrieval aligned with cross-demo state-change transfer without dominating.
  - L_reg (on unlabeled V100 train batches):
      Anti-rank-collapse spectral Gram uniformity on BOTH h_A and h_B (preventing E19's
      K-side collapse), zero-mean centering, anti-hubness column load balancing + marginal
      bias variance suppression, and gentle pretrained-manifold trust region.

STRICT ZERO-LEAKAGE:
  - G2 Full encoder and E19 forward_pred are strictly frozen (`requires_grad=False`).
  - Only S5_cal_train (560 eps) actions/proprio enter L_compat; checkpoint selection uses
    ONLY S5_cal_val (140 eps). Held-out Val (1,555 eps) is NEVER touched here.
"""

from __future__ import annotations

import argparse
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
from e25.audit import load_e19_reuse_heads_and_predictor
from e25.phase_b_eval import _compute_effective_rank, _gini

from . import (
    DEFAULT_SEED,
    E26_CACHE_DIR,
    E26_MODELS_DIR,
    G2_FULL_CKPT,
    PROJ_DIM,
    SKEW_RANK,
    Z_OP_DIM,
)
from .model import ReuseAlignedCompatibilityScorer


@dataclass(frozen=True)
class E26TrainSpec:
    run_key: str
    lambda_reuse: float = 0.25
    lambda_reg: float = 0.30
    action_only: bool = False
    symmetric: bool = False
    use_dir_loss: bool = True
    max_skew_alpha: float = 0.25
    qk_align_weight: float = 0.0
    steps: int = 2400
    eval_every: int = 200
    batch_labeled: int = 256
    batch_unlabeled: int = 256
    lr: float = 6e-4
    weight_decay: float = 1e-3
    seed: int = DEFAULT_SEED


DEFAULT_RUN_SPECS: Dict[str, E26TrainSpec] = {
    "e26_compat": E26TrainSpec(
        run_key="e26_compat",
        lambda_reuse=0.25,
        lambda_reg=0.30,
        action_only=False,
        symmetric=False,
        use_dir_loss=True,
    ),
    "e26_dir_cal": E26TrainSpec(
        run_key="e26_dir_cal",
        lambda_reuse=0.25,
        lambda_reg=0.30,
        action_only=False,
        symmetric=False,
        use_dir_loss=True,
        max_skew_alpha=0.03,
        qk_align_weight=2.0,
    ),
    "e26_no_reuse": E26TrainSpec(
        run_key="e26_no_reuse",
        lambda_reuse=0.0,
        lambda_reg=0.30,
        action_only=False,
        symmetric=False,
        use_dir_loss=True,
    ),
    "e26_action_only": E26TrainSpec(
        run_key="e26_action_only",
        lambda_reuse=0.0,
        lambda_reg=0.30,
        action_only=True,
        symmetric=False,
        use_dir_loss=False,
    ),
    "e26_no_reg": E26TrainSpec(
        run_key="e26_no_reg",
        lambda_reuse=0.25,
        lambda_reg=0.0,
        action_only=False,
        symmetric=False,
        use_dir_loss=True,
    ),
    "e26_sym": E26TrainSpec(
        run_key="e26_sym",
        lambda_reuse=0.25,
        lambda_reg=0.30,
        action_only=False,
        symmetric=True,
        use_dir_loss=False,
    ),
    "e26_high_reuse": E26TrainSpec(
        run_key="e26_high_reuse",
        lambda_reuse=1.0,
        lambda_reg=0.30,
        action_only=False,
        symmetric=False,
        use_dir_loss=True,
    ),
}


def _masked_pairwise_hinge(
    s_pos: torch.Tensor,
    s_neg: torch.Tensor,
    valid_pair: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Compute exact Pairwise Ranking Loss max(0, m - s(A, B+) + s(A, B-)) over valid pairs."""
    # s_pos: (B, M, 1), s_neg: (B, 1, M), valid_pair: (B, M, M) bool
    diff = margin - s_pos + s_neg
    hinge = F.relu(diff) * valid_pair.float()
    denom = valid_pair.float().sum().clamp_min(1.0)
    return hinge.sum() / denom


def compute_compat_loss(
    model: ReuseAlignedCompatibilityScorer,
    *,
    x_tr: torch.Tensor,
    anc_idx: torch.Tensor,
    cand_idx_b: torch.Tensor,
    roles_b: torch.Tensor,
    d_act_b: torch.Tensor,
    geo_b: torch.Tensor,
    phase_b: torch.Tensor,
    dir_b: torch.Tensor,
    exc_ab_b: torch.Tensor,
    exc_ba_b: torch.Tensor,
    action_only: bool,
    use_dir_loss: bool,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-factor (or action-only ablation) directed Pairwise Ranking Loss on S5_cal_train."""
    B, M = cand_idx_b.shape
    x_a = x_tr[anc_idx]  # (B, 512)
    hq_a, hk_a = model.project_from_x(x_a)  # (B, 512)

    # Deduplicate candidate indices in this minibatch so we only project unique segments once!
    uniq_c, inv_c = torch.unique(cand_idx_b, return_inverse=True)
    hq_u, hk_u = model.project_from_x(x_tr[uniq_c])
    hk_b = hk_u[inv_c]  # (B, M, 512)
    hq_b = hq_u[inv_c]  # (B, M, 512)

    # Directed scores s(A <- B) and reversed s(B <- A)
    s_ab = model.score_pairs(hq_a[:, None, :].expand(B, M, -1), hk_b)  # (B, M)

    # 1. Explicit Cross-Layout/Cross-Task Positive vs 3 Hard Negative Categories
    if action_only:
        is_pos = (roles_b & 32) > 0  # strict action-only positive
        is_hn1 = (roles_b & 2) > 0
        is_hn2 = (roles_b & 4) > 0
        v_p1 = is_pos[:, :, None] & is_hn1[:, None, :]
        v_p2 = is_pos[:, :, None] & is_hn2[:, None, :]
        l_hn1 = _masked_pairwise_hinge(s_ab[:, :, None], s_ab[:, None, :], v_p1, margin=0.25)
        l_hn2 = _masked_pairwise_hinge(s_ab[:, :, None], s_ab[:, None, :], v_p2, margin=0.20)
        l_hn3 = s_ab.new_zeros(())
        l_hn = 0.6 * l_hn1 + 0.4 * l_hn2
    else:
        is_pos = (roles_b & 1) > 0  # cross-layout, cross-task, motion+phase+contact+geo compatible
        is_hn1 = (roles_b & 2) > 0  # same-scene, different operation
        is_hn2 = (roles_b & 4) > 0  # visually similar, opposite motion direction
        is_hn3 = (roles_b & 8) > 0  # action-similar, phase/contact/interaction-geo conflict

        v_p1 = is_pos[:, :, None] & is_hn1[:, None, :]
        v_p2 = is_pos[:, :, None] & is_hn2[:, None, :]
        v_p3 = is_pos[:, :, None] & is_hn3[:, None, :]

        l_hn1 = _masked_pairwise_hinge(s_ab[:, :, None], s_ab[:, None, :], v_p1, margin=0.25)
        l_hn2 = _masked_pairwise_hinge(s_ab[:, :, None], s_ab[:, None, :], v_p2, margin=0.22)
        l_hn3 = _masked_pairwise_hinge(s_ab[:, :, None], s_ab[:, None, :], v_p3, margin=0.14)
        l_hn = 0.40 * l_hn1 + 0.25 * l_hn2 + 0.35 * l_hn3

    # 2. Fine-Grained Multi-Factor Ordered Pairwise Ranking over all M=96 candidates
    if action_only:
        cost = d_act_b
    else:
        exc_term = exc_ab_b.clamp(0.0, 0.15) * 3.0
        cost = d_act_b + 0.50 * phase_b + 0.20 * geo_b + 0.30 * dir_b + exc_term

    # Valid ordered pairs (p better than q by >= 0.03 in compatibility cost)
    delta_c = cost[:, None, :] - cost[:, :, None]  # (B, M, M): > 0 when p is strictly better than q
    valid_ord = delta_c > 0.03
    margin_ord = (0.35 * delta_c).clamp(0.015, 0.30)

    # Emphasize top-12 lowest-cost candidates per anchor (2x weight) for crisp Top-1 / Top-8 retrieval
    c_thresh = torch.topk(cost, k=12, dim=1, largest=False).values[:, -1:]
    top_p = (cost <= c_thresh).float()[:, :, None]  # (B, M, 1)
    pair_w = (1.0 + top_p) * valid_ord.float()

    hinge_ord = F.relu(margin_ord - s_ab[:, :, None] + s_ab[:, None, :]) * pair_w
    l_fine = hinge_ord.sum() / pair_w.sum().clamp_min(1.0)

    # 3. Directional Pairwise Ranking Loss on high-compat pairs where Excess(A<-B) != Excess(B<-A)
    l_dir = s_ab.new_zeros(())
    if use_dir_loss and (not model.symmetric):
        s_ba = model.score_pairs(hq_b, hk_a[:, None, :].expand(B, M, -1))  # (B, M)
        delta_s = s_ab - s_ba  # positive => model prefers A <- B
        delta_e = exc_ba_b - exc_ab_b  # positive => A <- B actually has lower excess transfer error
        # Focus on plausible / high-compat pairs (where directionality truly matters for retrieval!)
        plausible = (d_act_b <= 0.55) & (phase_b < 0.8) & (delta_e.abs() > 0.002)
        if plausible.any():
            y_sign = torch.sign(delta_e)
            m_dir = (2.5 * delta_e.abs()).clamp(0.01, 0.12)
            hinge_dir = F.relu(m_dir - y_sign * delta_s) * plausible.float()
            l_dir = hinge_dir.sum() / plausible.float().sum().clamp_min(1.0)

    l_total = 0.50 * l_hn + 1.00 * l_fine + 0.45 * l_dir
    logs = {
        "l_compat": float(l_total.item()),
        "l_hn": float(l_hn.item()),
        "l_hn1": float(l_hn1.item()),
        "l_hn2": float(l_hn2.item()),
        "l_hn3": float(l_hn3.item()),
        "l_fine": float(l_fine.item()),
        "l_dir": float(l_dir.item()),
    }
    return l_total, logs


def compute_unlabeled_reuse_and_reg_loss(
    model: ReuseAlignedCompatibilityScorer,
    *,
    fp: nn.Module,
    x_u: torch.Tensor,
    zop_u: torch.Tensor,
    v0_u: torch.Tensor,
    dv_u: torch.Tensor,
    sv_u: torch.Tensor,
    ep_u: torch.Tensor,
    compute_reuse: bool,
    compute_reg: bool,
    qk_align_weight: float = 0.0,
    tau_reuse: float = 0.07,
    top_k_reuse: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute auxiliary L_reuse (via frozen E19 forward_pred) and anti-collapse/anti-hubness L_reg."""
    B = x_u.shape[0]
    hq, hk = model.project_from_x(x_u)
    S = model.score_matrix(hq, hk)  # (B, B)

    diff_ep = ep_u[:, None] != ep_u[None, :]
    eye = torch.eye(B, device=x_u.device, dtype=torch.bool)
    valid = diff_ep & (~eye)

    # --- Auxiliary L_reuse on unlabeled V100 clips ---
    l_reuse = x_u.new_zeros(())
    if compute_reuse:
        logits = (S / tau_reuse).masked_fill(~valid, -1e4)
        k_eff = min(top_k_reuse, max(int(valid.sum(dim=1).min().item()), 1))
        if k_eff < B - 1:
            tk_val = torch.topk(logits, k=k_eff, dim=1).values[:, -1:]
            logits = logits.masked_fill(logits < tk_val.detach(), -1e4)
        W = torch.softmax(logits, dim=1)  # (B, B)

        z_soft = W @ zop_u
        top1_i = torch.argmax(W, dim=1)
        one_hot = F.one_hot(top1_i, num_classes=B).to(dtype=W.dtype)
        W_st = one_hot + (W - W.detach())
        z_top1 = W_st @ zop_u

        w_sv = sv_u[:, :, None, None]
        denom = w_sv.sum().clamp_min(1.0) * 2.0 * 768.0
        pdv_soft, _ = fp(v0_u, z_soft)
        mse_soft = ((pdv_soft - dv_u).square() * w_sv).sum() / denom
        pdv_top1, _ = fp(v0_u, z_top1)
        mse_top1 = ((pdv_top1 - dv_u).square() * w_sv).sum() / denom
        l_reuse = mse_soft + 0.40 * mse_top1

    # --- Anti-Rank-Collapse + Anti-Hubness + Zero-Marginal-Bias L_reg ---
    l_reg = x_u.new_zeros(())
    logs: Dict[str, float] = {"l_reuse": float(l_reuse.item())}
    if compute_reg:
        off_mask = ~eye
        # 1. Spectral effective rank preservation on BOTH h_q and h_k (prevents E19 K-side collapse!)
        with torch.no_grad():
            gram_x = (x_u @ x_u.T)[off_mask].square().mean()
        gram_q = (hq @ hq.T)[off_mask].square().mean()
        gram_k = (hk @ hk.T)[off_mask].square().mean()
        l_erank = (
            F.relu(gram_q - 1.05 * gram_x)
            + F.relu(gram_k - 1.05 * gram_x)
            + 0.15 * (gram_q + gram_k)
        )

        # 2. Zero-mean centering (prevents global cone collapse & marginal bias)
        l_mean = hq.mean(dim=0).square().sum() + hk.mean(dim=0).square().sum()

        # 3. Anti-hubness column load balancing + marginal node-bias variance suppression
        logits_h = (S / 0.10).masked_fill(~valid, -1e4)
        W_h = torch.softmax(logits_h, dim=1)
        col_p = W_h.mean(dim=0).clamp_min(1e-7)
        l_bal = (col_p * torch.log(col_p * float(B))).sum()

        # Per-node marginal attractiveness (ignoring same-episode)
        vf = valid.float()
        vsum = vf.sum(dim=1).clamp_min(1.0)
        b_q = (S * vf).sum(dim=1) / vsum
        b_k = (S * vf).sum(dim=0) / vf.sum(dim=0).clamp_min(1.0)
        l_marg = b_k.var(unbiased=False) + (b_q - b_k).var(unbiased=False)

        # 4. Gentle pretrained-manifold trust region (prevents drift on unseen Val scenes)
        l_trust = (1.0 - (hq * x_u).sum(dim=-1)).mean() + (1.0 - (hk * x_u).sum(dim=-1)).mean()
        # 5. Optional Q/K subspace alignment penalty (keeps asymmetry calibrated as a tie-breaker)
        l_qk_align = (1.0 - (hq * hk).sum(dim=-1)).mean() if qk_align_weight > 0.0 else x_u.new_zeros(())

        l_reg = (
            2.0 * l_erank
            + 0.50 * l_mean
            + 0.15 * l_bal
            + 2.5 * l_marg
            + 0.08 * l_trust
            + qk_align_weight * l_qk_align
        )
        logs.update(
            {
                "l_reg": float(l_reg.item()),
                "l_erank": float(l_erank.item()),
                "l_mean": float(l_mean.item()),
                "l_bal": float(l_bal.item()),
                "l_marg": float(l_marg.item()),
                "l_trust": float(l_trust.item()),
            }
        )
    else:
        logs["l_reg"] = 0.0
    return l_reuse, l_reg, logs


@torch.inference_mode()
def evaluate_on_s5_cal_val(
    model: ReuseAlignedCompatibilityScorer,
    *,
    s5_cache: Dict[str, Any],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate strictly on S5_cal_val (2,004 queries -> S5_cal_train 8,495 bank). Zero Val leakage!"""
    model.eval()
    tr = s5_cache["cal_train"]
    va = s5_cache["cal_val"]
    stats_d = s5_cache["action_stats"]
    good_d_act = float(stats_d["seg_good_d_act"])

    x_tr = tr["x512"].to(device=device, dtype=torch.float32)
    x_va = va["x512"].to(device=device, dtype=torch.float32)

    hq_va, hk_va = model.project_from_x(x_va)
    hq_tr, hk_tr = model.project_from_x(x_tr)
    q_va, _ = model.pack_retrieval_vectors(hq_va, hk_va)
    _, k_tr = model.pack_retrieval_vectors(hq_tr, hk_tr)

    sims = q_va @ k_tr.T  # (2004, 8495)
    top8_idx = torch.topk(sims, k=8, dim=1).indices  # (2004, 8)
    top1_idx = top8_idx[:, 0]

    phi_va = va["phi"].to(device=device, dtype=torch.float32)
    phi_tr = tr["phi"].to(device=device, dtype=torch.float32)
    d1 = torch.linalg.norm(phi_va - phi_tr[top1_idx], dim=-1)
    d8 = torch.linalg.norm(phi_va[:, None, :] - phi_tr[top8_idx], dim=-1).mean(dim=1)

    gp_va = va["grip_phase"].to(device=device)
    gp_tr = tr["grip_phase"].to(device=device)
    ct_va = va["contact_state"].to(device=device)
    ct_tr = tr["contact_state"].to(device=device)
    same_gp1 = (gp_va == gp_tr[top1_idx]).float()
    same_ct1 = (ct_va == ct_tr[top1_idx]).float()
    compat1 = ((d1 <= good_d_act) & (gp_va == gp_tr[top1_idx])).float()

    # Visual state-change transfer check on precomputed top-64 cal_val neighborhoods
    t64_idx = s5_cache["cal_val_top64_idx"].to(device=device, dtype=torch.long)  # (N_va, 64)
    t64_exc = s5_cache["cal_val_top64_exc"].to(device=device, dtype=torch.float32)
    s64 = torch.gather(sims, 1, t64_idx)  # (N_va, 64)
    best64 = torch.argmax(s64, dim=1)
    pred_exc1 = t64_exc[torch.arange(len(x_va), device=device), best64].mean().item()

    # Effective ranks & Hub Gini on S5_cal_val
    erank_q = _compute_effective_rank(hq_va.cpu())
    erank_k = _compute_effective_rank(hk_tr.cpu())
    cnt = np.bincount(top1_idx.cpu().numpy(), minlength=len(x_tr))
    gini1 = _gini(cnt)

    # Composite selection criterion (strictly on S5_cal_val):
    # Lower is better: balances D_act, contact/phase accuracy, visual transfer excess MSE, and penalizes rank collapse
    rank_pen = max(0.0, (80.0 - min(erank_q, erank_k)) / 80.0) * 0.05
    sel_loss = (
        float(d1.mean().item())
        + 0.35 * float(d8.mean().item())
        + 0.15 * (1.0 - float(same_ct1.mean().item()))
        + 2.0 * float(pred_exc1)
        + rank_pen
    )

    return {
        "cal_val_d_act_top1": round(float(d1.mean().item()), 5),
        "cal_val_d_act_top8": round(float(d8.mean().item()), 5),
        "cal_val_same_gp_pct": round(100.0 * float(same_gp1.mean().item()), 2),
        "cal_val_same_ct_pct": round(100.0 * float(same_ct1.mean().item()), 2),
        "cal_val_compat_hit1_pct": round(100.0 * float(compat1.mean().item()), 2),
        "cal_val_top64_pred_exc": round(float(pred_exc1), 6),
        "cal_val_erank_q": round(float(erank_q), 2),
        "cal_val_erank_k": round(float(erank_k), 2),
        "cal_val_gini_top1": round(float(gini1), 4),
        "cal_val_skew_alpha": round(float(model.skew_alpha.item()), 5),
        "cal_val_sel_loss": round(float(sel_loss), 6),
    }


def train_one_e26_run(
    spec: E26TrainSpec,
    *,
    pca_cache: Dict[str, Any],
    s5_cache: Dict[str, Any],
    v100_pool: Dict[str, Any],
    fp: nn.Module,
    device: torch.device,
    force: bool = False,
) -> Path:
    """Train a single E26 scorer run and save best checkpoint + training curve strictly on S5_cal_val."""
    out_dir = E26_MODELS_DIR / spec.run_key
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"
    if (not force) and ckpt_path.is_file() and (out_dir / "train_summary.json").is_file():
        print(f"[E26 Train] {spec.run_key} already trained at {ckpt_path}; skipping.", flush=True)
        return ckpt_path

    t0 = time.monotonic()
    seed_everything(spec.seed)

    model = ReuseAlignedCompatibilityScorer(
        z_op_dim=Z_OP_DIM,
        proj_dim=PROJ_DIM,
        adapter_dim=128,
        skew_rank=SKEW_RANK,
        dropout=0.10,
        symmetric=spec.symmetric,
        max_skew_alpha=spec.max_skew_alpha,
    ).to(device)
    model.load_pca_buffers(pca_cache["z_mean"], pca_cache["pca_basis"])

    # Move S5_cal_train tensors to GPU (~50 MB total — blazing fast!)
    tr = s5_cache["cal_train"]
    pools = s5_cache["train_pools"]
    x_tr = tr["x512"].to(device=device, dtype=torch.float32)
    cand_idx_all = pools["cand_idx"].to(device=device, dtype=torch.long)
    cand_roles_all = pools["cand_roles"].to(device=device)
    cand_d_act_all = pools["cand_d_act"].to(device=device, dtype=torch.float32)
    cand_geo_all = pools["cand_geo_cost"].to(device=device, dtype=torch.float32)
    cand_ph_all = pools["cand_phase_pen"].to(device=device, dtype=torch.float32)
    cand_dir_all = pools["cand_dir_pen"].to(device=device, dtype=torch.float32)
    cand_exc_ab_all = pools["cand_exc_ab"].to(device=device, dtype=torch.float32)
    cand_exc_ba_all = pools["cand_exc_ba"].to(device=device, dtype=torch.float32)
    n_tr = int(x_tr.shape[0])

    # Unlabeled V100 reuse pool stays in CPU fp16 (fast index gather -> GPU per step)
    u_x512 = v100_pool["x512_fp16"]
    u_zop = v100_pool["zop_fp16"]
    u_v0 = v100_pool["v0_fp16"]
    u_dv = v100_pool["dv_fp16"]
    u_sv = v100_pool["sv_fp32"]
    u_ep = v100_pool["seg_ep_ids"]
    n_u = int(u_x512.shape[0])

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=spec.steps, eta_min=spec.lr * 0.05)

    # Evaluate step 0 baseline (pure G2 z_op PCA-512 cosine)
    step0_val = evaluate_on_s5_cal_val(model, s5_cache=s5_cache, device=device)
    print(
        f"[E26 Train] {spec.run_key:<16s} | params={model.count_trainable_params():,} | "
        f"step=0 cal_val: d1={step0_val['cal_val_d_act_top1']:.5f}, ct={step0_val['cal_val_same_ct_pct']:.1f}%, "
        f"exc={step0_val['cal_val_top64_pred_exc']:.5f}, erank_qk={step0_val['cal_val_erank_q']:.1f}/{step0_val['cal_val_erank_k']:.1f}",
        flush=True,
    )

    best_sel = float("inf")
    best_step = 0
    best_metrics = dict(step0_val)
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: List[Dict[str, Any]] = [{"step": 0, **step0_val}]

    rng = np.random.default_rng(spec.seed + 1000)
    use_reuse = spec.lambda_reuse > 0.0
    use_reg = spec.lambda_reg > 0.0

    running: Dict[str, List[float]] = {}

    for step in range(1, spec.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # Sample labeled S5_cal_train anchors
        anc = torch.from_numpy(rng.integers(0, n_tr, size=spec.batch_labeled)).to(device=device, dtype=torch.long)
        l_compat, logs_c = compute_compat_loss(
            model,
            x_tr=x_tr,
            anc_idx=anc,
            cand_idx_b=cand_idx_all[anc],
            roles_b=cand_roles_all[anc],
            d_act_b=cand_d_act_all[anc],
            geo_b=cand_geo_all[anc],
            phase_b=cand_ph_all[anc],
            dir_b=cand_dir_all[anc],
            exc_ab_b=cand_exc_ab_all[anc],
            exc_ba_b=cand_exc_ba_all[anc],
            action_only=spec.action_only,
            use_dir_loss=spec.use_dir_loss,
        )

        # Sample unlabeled V100 batch for auxiliary L_reuse & L_reg
        l_reuse = l_compat.new_zeros(())
        l_reg = l_compat.new_zeros(())
        logs_u: Dict[str, float] = {"l_reuse": 0.0, "l_reg": 0.0}
        if use_reuse or use_reg:
            ui = torch.from_numpy(rng.choice(n_u, size=spec.batch_unlabeled, replace=False)).long()
            x_ub = u_x512[ui].to(device=device, dtype=torch.float32)
            zop_ub = u_zop[ui].to(device=device, dtype=torch.float32) if use_reuse else x_ub
            v0_ub = u_v0[ui].to(device=device, dtype=torch.float32) if use_reuse else x_ub
            dv_ub = u_dv[ui].to(device=device, dtype=torch.float32) if use_reuse else x_ub
            sv_ub = u_sv[ui].to(device=device, dtype=torch.float32) if use_reuse else x_ub
            ep_ub = u_ep[ui].to(device=device)

            l_reuse, l_reg, logs_u = compute_unlabeled_reuse_and_reg_loss(
                model,
                fp=fp,
                x_u=x_ub,
                zop_u=zop_ub,
                v0_u=v0_ub,
                dv_u=dv_ub,
                sv_u=sv_ub,
                ep_u=ep_ub,
                compute_reuse=use_reuse,
                compute_reg=use_reg,
                qk_align_weight=spec.qk_align_weight,
            )

        loss = l_compat + spec.lambda_reuse * l_reuse + spec.lambda_reg * l_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        sched.step()

        for k, v in {**logs_c, **logs_u, "loss_total": float(loss.item())}.items():
            running.setdefault(k, []).append(v)

        if step % spec.eval_every == 0 or step == spec.steps:
            val_m = evaluate_on_s5_cal_val(model, s5_cache=s5_cache, device=device)
            avg_tr = {k: round(float(np.mean(v)), 5) for k, v in running.items()}
            running.clear()
            row = {"step": step, **avg_tr, **val_m}
            history.append(row)

            # For action_only ablation, select strictly on cal_val_d_act_top1 (its own objective)
            sel_val = val_m["cal_val_d_act_top1"] if spec.action_only else val_m["cal_val_sel_loss"]
            if sel_val < best_sel:
                best_sel = sel_val
                best_step = step
                best_metrics = dict(val_m)
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if step % (spec.eval_every * 2) == 0 or step == spec.steps:
                print(
                    f"[E26 Train] {spec.run_key:<16s} step={step:4d} | loss={avg_tr['loss_total']:.4f} "
                    f"(c={avg_tr['l_compat']:.4f}, r={avg_tr['l_reuse']:.4f}, reg={avg_tr['l_reg']:.4f}) | "
                    f"cal_val: d1={val_m['cal_val_d_act_top1']:.5f}, ct={val_m['cal_val_same_ct_pct']:.1f}%, "
                    f"exc={val_m['cal_val_top64_pred_exc']:.5f}, erank={val_m['cal_val_erank_q']:.1f}/{val_m['cal_val_erank_k']:.1f}, "
                    f"gini={val_m['cal_val_gini_top1']:.4f}",
                    flush=True,
                )

    elapsed = round(time.monotonic() - t0, 2)
    payload = {
        "experiment": "e26_reuse_aligned_compatibility",
        "run_key": spec.run_key,
        "train_spec": asdict(spec),
        "model_config": model.get_config(),
        "best_step": int(best_step),
        "step0_cal_val": step0_val,
        "best_cal_val": best_metrics,
        "uses_g2_frozen": True,
        "uses_u95_actions": False,
        "uses_val_actions": False,
        "elapsed_sec": elapsed,
        "state_dict": best_sd,
    }
    atomic_torch_save(payload, ckpt_path)
    atomic_write_json(
        {
            "run_key": spec.run_key,
            "train_spec": asdict(spec),
            "model_config": model.get_config(),
            "best_step": int(best_step),
            "step0_cal_val": step0_val,
            "best_cal_val": best_metrics,
            "elapsed_sec": elapsed,
            "history": history,
        },
        out_dir / "train_summary.json",
    )
    print(
        f"[E26 Train] DONE {spec.run_key} in {elapsed:.1f}s | best_step={best_step} | "
        f"d1: {step0_val['cal_val_d_act_top1']:.5f} -> {best_metrics['cal_val_d_act_top1']:.5f} | "
        f"ct: {step0_val['cal_val_same_ct_pct']:.1f}% -> {best_metrics['cal_val_same_ct_pct']:.1f}% | "
        f"exc: {step0_val['cal_val_top64_pred_exc']:.5f} -> {best_metrics['cal_val_top64_pred_exc']:.5f} | "
        f"erank_qk: {best_metrics['cal_val_erank_q']:.1f}/{best_metrics['cal_val_erank_k']:.1f}",
        flush=True,
    )
    return ckpt_path


def train_all_e26_runs(
    run_keys: Optional[List[str]] = None,
    *,
    device: torch.device = torch.device("cuda"),
    force: bool = False,
) -> Dict[str, Any]:
    E26_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pca_cache = torch.load(E26_CACHE_DIR / "v100_zop_pca512.pt", map_location="cpu", weights_only=False)
    s5_cache = torch.load(E26_CACHE_DIR / "s5_compat_cache.pt", map_location="cpu", weights_only=False)
    v100_pool = torch.load(E26_CACHE_DIR / "v100_reuse_pool.pt", map_location="cpu", weights_only=False)
    reuse_bundle = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
    fp = reuse_bundle["forward_pred"]

    keys = run_keys if run_keys is not None else list(DEFAULT_RUN_SPECS.keys())
    summaries: Dict[str, Any] = {}
    for rk in keys:
        spec = DEFAULT_RUN_SPECS[rk]
        train_one_e26_run(
            spec,
            pca_cache=pca_cache,
            s5_cache=s5_cache,
            v100_pool=v100_pool,
            fp=fp,
            device=device,
            force=force,
        )
        summaries[rk] = json.loads((E26_MODELS_DIR / rk / "train_summary.json").read_text())

    atomic_write_json(summaries, E26_MODELS_DIR / "all_runs_cal_val_summary.json")
    return summaries


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", default=None, help="Run keys to train (default: all 6).")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_all_e26_runs(run_keys=args.runs, device=dev, force=args.force)


if __name__ == "__main__":
    main()
