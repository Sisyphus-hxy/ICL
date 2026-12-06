"""Step 2: Unsupervised kNN Graph Diagnostics on Frozen E36 `z_op` (1536D).

Evaluates three representation normalizations strictly offline:
  1. Raw `z_op`
  2. Global Mean-Centered `z_op` (subtract balanced 3-dataset global mean)
  3. Per-Domain Mean-Centered `z_op` (diagnostic control: subtract per-dataset mean)

Across three behavioral relations:
  - Motion (3D direction, speed, vertical displacement dz)
  - Interaction (Contact state / active object interaction, 3D object motion, gripper phase)
  - Phase (Manipulation stage: 8-class physical on Chain/Unseen, 6-class unified cross-dataset)

Computes:
  - Full-gallery kNN@1/5/10, R@1, R@5, mAP (Overall & Cross-Scene Same-Behavior)
  - Same-Scene Different-Behavior Hard Negative analysis (intrusion@1/5/10, rank gap, AUROC)
  - Cross-Dataset retrieval across all 6 directed pairs + Pooled 3-dataset gallery
  - Neighbor Jaccard Overlap & Adjacency Matrix Correlation between relation graphs
  - Stage evolution (Stage 1 4K -> Stage 2 6K -> Stage 3 32K)
  - Sorted demo-clip adjacency snapshots for visualization
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from e5.train import atomic_write_json

from . import (
    ALL_DATASETS,
    CACHE_DIR,
    DATASETS,
    METRICS_DIR,
    REPR_MODES,
    ensure_dirs,
)


def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=1e-6)


def _load_pack(name: str) -> Dict[str, np.ndarray]:
    d = np.load(CACHE_DIR / f"{name}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def _compute_global_3ds_mean(packs: Dict[str, Dict[str, np.ndarray]]) -> np.ndarray:
    """Balanced 3-dataset global mean across Chain, Combination, RLBench (equal weight per dataset)."""
    means = [packs[d]["z_op"].mean(axis=0, dtype=np.float64) for d in DATASETS]
    return np.mean(means, axis=0).astype(np.float32)


def _prepare_reprs(
    z_op: np.ndarray,
    mu_global: np.ndarray,
    mu_domain: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    zt = torch.from_numpy(z_op.astype(np.float32)).to(device)
    mg = torch.from_numpy(mu_global.astype(np.float32)).to(device)[None, :]
    md = torch.from_numpy(mu_domain.astype(np.float32)).to(device)[None, :]
    return {
        "raw": _l2_norm(zt),
        "global_centered": _l2_norm(zt - mg),
        "domain_centered": _l2_norm(zt - md),
    }


def _compute_geom_summary(Z: torch.Tensor, seed: int = 42) -> Dict[str, float]:
    """Compute effective rank, top-1 variance ratio, anisotropy, and uniformity."""
    N, D = Z.shape
    z64 = Z.double()
    zc = z64 - z64.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N - 1), 1.0)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
    tot = ev.sum().clamp_min(1e-12)
    p = (ev / tot).clamp_min(1e-12)
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    top1_vr = float((ev[0] / tot).item())
    top5_vr = float((ev[:5].sum() / tot).item())

    zn = _l2_norm(Z)
    aniso = float((zn.mean(dim=0).square().sum().item() * N - 1.0) / max(N - 1, 1))
    return {
        "effective_rank": round(erank, 2),
        "top1_var_ratio": round(top1_vr, 4),
        "top5_var_ratio": round(top5_vr, 4),
        "anisotropy": round(aniso, 5),
    }


def _fast_auroc_torch(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> float:
    """Exact AUROC via Mann-Whitney rank statistic on GPU/CPU."""
    np_ = int(pos_scores.numel())
    nn_ = int(neg_scores.numel())
    if np_ == 0 or nn_ == 0:
        return float("nan")
    scores = torch.cat([pos_scores.float(), neg_scores.float()], dim=0)
    labels = torch.cat(
        [
            torch.ones(np_, device=scores.device, dtype=torch.float64),
            torch.zeros(nn_, device=scores.device, dtype=torch.float64),
        ],
        dim=0,
    )
    order = torch.argsort(scores)
    sorted_labels = labels[order]
    ranks = torch.arange(1, np_ + nn_ + 1, device=scores.device, dtype=torch.float64)
    pos_rank_sum = (ranks * sorted_labels).sum().item()
    auc = (pos_rank_sum - np_ * (np_ + 1) / 2.0) / (np_ * nn_)
    return float(auc)


@torch.inference_mode()
def _eval_factor_retrieval_and_hard_neg(
    zn_all: torch.Tensor,
    q_idx: np.ndarray,
    ep_gpu: torch.Tensor,
    scene_gpu: torch.Tensor,
    v0_ag_gpu: torch.Tensor,
    vis_low: float,
    vis_high: float,
    pos_fn,
    device: torch.device,
    use_vis_for_scene: bool = True,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Exact GPU full-gallery evaluation for one (representation, factor) pair.

    Computes:
      - Overall cross-episode: kNN@1 (=R@1), kNN@5, kNN@10, R@5, R@10, mAP, random baseline
      - Cross-scene same-behavior: kNN@1, kNN@5, kNN@10, R@1, mAP, random baseline
      - Same-scene different-behavior Hard Negative analysis:
          * intrusion@1, intrusion@5, intrusion@10
          * hn_beats_first_xscene_pos_rate
          * median rank of closest HN vs closest xscene positive
          * AUROC(xscene_pos vs same_scene_diff_beh_HN)
          * mean cosine of xscene_pos vs same_scene_diff_beh_HN vs random_neg
    """
    Q = len(q_idx)
    N = zn_all.shape[0]

    ov_acc = {k: [] for k in ("p1", "p5", "p10", "r1", "r5", "r10", "ap", "rand")}
    xs_acc = {k: [] for k in ("p1", "p5", "p10", "r1", "r5", "r10", "ap", "rand")}
    hn_acc = {
        "intr1": [],
        "intr5": [],
        "intr10": [],
        "hn_beats_xs_pos": [],
        "first_hn_rank": [],
        "first_xs_pos_rank": [],
        "mean_hn_rank_pct": [],
        "mean_xs_pos_rank_pct": [],
    }
    xs_pos_sims_sample: List[torch.Tensor] = []
    hn_sims_sample: List[torch.Tensor] = []
    rand_neg_sims_sample: List[torch.Tensor] = []
    rng_s = np.random.default_rng(42)

    for s in range(0, Q, batch_size):
        e = min(s + batch_size, Q)
        qb = torch.from_numpy(q_idx[s:e]).to(device)
        B = e - s

        sims = (zn_all[qb] @ zn_all.T).float()  # (B, N)
        diff_ep = ep_gpu[qb, None] != ep_gpu[None, :]
        vag = (v0_ag_gpu[qb] @ v0_ag_gpu.T).float()

        pos = pos_fn(qb) & diff_ep  # (B, N) bool

        if use_vis_for_scene:
            m_xscene = diff_ep & (scene_gpu[qb, None] != scene_gpu[None, :]) & (vag <= vis_low)
            m_samescene = diff_ep & ((scene_gpu[qb, None] == scene_gpu[None, :]) | (vag >= vis_high))
        else:
            m_xscene = diff_ep & (scene_gpu[qb, None] != scene_gpu[None, :])
            m_samescene = diff_ep & (scene_gpu[qb, None] == scene_gpu[None, :])

        hn_mask = m_samescene & (~pos)
        xs_pos_mask = m_xscene & pos

        # --- Overall cross-episode ranking ---
        sims_ov = sims.masked_fill(~diff_ep, -1e9)
        order_ov = torch.argsort(sims_ov, dim=1, descending=True)  # (B, N)
        pos_ord = torch.gather(pos, 1, order_ov)
        hn_ord = torch.gather(hn_mask, 1, order_ov)
        xs_pos_ord = torch.gather(xs_pos_mask, 1, order_ov)
        n_valid_ov = diff_ep.sum(dim=1).float().clamp_min(1.0)
        n_pos_ov = pos.sum(dim=1)

        # Compute exact AP & kNN@k per query in batch
        ranks = torch.arange(1, N + 1, device=device, dtype=torch.float32)[None, :]
        cum_pos = pos_ord.float().cumsum(dim=1)
        prec_at_r = cum_pos / ranks
        ap_ov = (prec_at_r * pos_ord.float()).sum(dim=1) / n_pos_ov.float().clamp_min(1.0)

        valid_ov = n_pos_ov > 0
        if valid_ov.any():
            p1 = pos_ord[valid_ov, :1].float().mean(dim=1)
            p5 = pos_ord[valid_ov, :5].float().mean(dim=1)
            p10 = pos_ord[valid_ov, :10].float().mean(dim=1)
            r5 = pos_ord[valid_ov, :5].any(dim=1).float()
            r10 = pos_ord[valid_ov, :10].any(dim=1).float()
            ov_acc["p1"].append(p1.cpu().numpy())
            ov_acc["p5"].append(p5.cpu().numpy())
            ov_acc["p10"].append(p10.cpu().numpy())
            ov_acc["r1"].append(p1.cpu().numpy())
            ov_acc["r5"].append(r5.cpu().numpy())
            ov_acc["r10"].append(r10.cpu().numpy())
            ov_acc["ap"].append(ap_ov[valid_ov].cpu().numpy())
            ov_acc["rand"].append((n_pos_ov[valid_ov].float() / n_valid_ov[valid_ov]).cpu().numpy())

        # --- Hard Negative intrusion in overall top-k & rank comparison ---
        has_hn = hn_mask.sum(dim=1) > 0
        has_xs_pos = xs_pos_mask.sum(dim=1) > 0
        both_hn_xs = has_hn & has_xs_pos
        if has_hn.any():
            hn_acc["intr1"].append(hn_ord[has_hn, :1].float().mean(dim=1).cpu().numpy())
            hn_acc["intr5"].append(hn_ord[has_hn, :5].float().mean(dim=1).cpu().numpy())
            hn_acc["intr10"].append(hn_ord[has_hn, :10].float().mean(dim=1).cpu().numpy())
        if both_hn_xs.any():
            # Rank of first (highest-sim) HN vs first Cross-Scene Positive in overall ranking
            first_hn = torch.argmax(hn_ord[both_hn_xs].int(), dim=1) + 1  # 1-indexed
            first_xs = torch.argmax(xs_pos_ord[both_hn_xs].int(), dim=1) + 1
            hn_acc["first_hn_rank"].append(first_hn.float().cpu().numpy())
            hn_acc["first_xs_pos_rank"].append(first_xs.float().cpu().numpy())
            hn_acc["hn_beats_xs_pos"].append((first_hn < first_xs).float().cpu().numpy())

            # Mean normalized rank percentile of all HNs vs all xscene positives
            r_mat = ranks.expand(int(both_hn_xs.sum().item()), N)
            nv = n_valid_ov[both_hn_xs, None]
            hm_b = hn_ord[both_hn_xs].float()
            xm_b = xs_pos_ord[both_hn_xs].float()
            mean_hn_pct = (r_mat * hm_b).sum(dim=1) / hm_b.sum(dim=1).clamp_min(1.0) / nv[:, 0]
            mean_xs_pct = (r_mat * xm_b).sum(dim=1) / xm_b.sum(dim=1).clamp_min(1.0) / nv[:, 0]
            hn_acc["mean_hn_rank_pct"].append(mean_hn_pct.cpu().numpy())
            hn_acc["mean_xs_pos_rank_pct"].append(mean_xs_pct.cpu().numpy())

            # Subsample scores for global AUROC & cosine distributions (up to 40 per query)
            for bi in torch.nonzero(both_hn_xs, as_tuple=False).squeeze(-1).tolist():
                xs_s = sims[bi][xs_pos_mask[bi]]
                hn_s = sims[bi][hn_mask[bi]]
                rn_s = sims[bi][diff_ep[bi] & (~pos[bi])]
                if len(xs_s) > 40:
                    idx_s = rng_s.choice(len(xs_s), size=40, replace=False)
                    xs_s = xs_s[idx_s]
                if len(hn_s) > 40:
                    idx_h = rng_s.choice(len(hn_s), size=40, replace=False)
                    hn_s = hn_s[idx_h]
                if len(rn_s) > 40:
                    idx_r = rng_s.choice(len(rn_s), size=40, replace=False)
                    rn_s = rn_s[idx_r]
                xs_pos_sims_sample.append(xs_s.cpu())
                hn_sims_sample.append(hn_s.cpu())
                rand_neg_sims_sample.append(rn_s.cpu())

        # --- Cross-Scene restricted gallery ranking ---
        sims_xs = sims.masked_fill(~m_xscene, -1e9)
        order_xs = torch.argsort(sims_xs, dim=1, descending=True)
        pos_xs_ord = torch.gather(xs_pos_mask, 1, order_xs)
        n_valid_xs = m_xscene.sum(dim=1).float().clamp_min(1.0)
        n_pos_xs = xs_pos_mask.sum(dim=1)
        cum_xs = pos_xs_ord.float().cumsum(dim=1)
        ap_xs = ((cum_xs / ranks) * pos_xs_ord.float()).sum(dim=1) / n_pos_xs.float().clamp_min(1.0)

        valid_xs = (n_pos_xs > 0) & (n_valid_xs >= 10)
        if valid_xs.any():
            p1x = pos_xs_ord[valid_xs, :1].float().mean(dim=1)
            p5x = pos_xs_ord[valid_xs, :5].float().mean(dim=1)
            p10x = pos_xs_ord[valid_xs, :10].float().mean(dim=1)
            r5x = pos_xs_ord[valid_xs, :5].any(dim=1).float()
            r10x = pos_xs_ord[valid_xs, :10].any(dim=1).float()
            xs_acc["p1"].append(p1x.cpu().numpy())
            xs_acc["p5"].append(p5x.cpu().numpy())
            xs_acc["p10"].append(p10x.cpu().numpy())
            xs_acc["r1"].append(p1x.cpu().numpy())
            xs_acc["r5"].append(r5x.cpu().numpy())
            xs_acc["r10"].append(r10x.cpu().numpy())
            xs_acc["ap"].append(ap_xs[valid_xs].cpu().numpy())
            xs_acc["rand"].append((n_pos_xs[valid_xs].float() / n_valid_xs[valid_xs]).cpu().numpy())

    def _agg(d: Dict[str, List[np.ndarray]]) -> Dict[str, float]:
        if not d["p1"]:
            return {"n_queries": 0}
        cat = {k: np.concatenate(v) for k, v in d.items()}
        return {
            "n_queries": int(len(cat["p1"])),
            "knn_at_1_pct": round(100.0 * float(cat["p1"].mean()), 2),
            "knn_at_5_pct": round(100.0 * float(cat["p5"].mean()), 2),
            "knn_at_10_pct": round(100.0 * float(cat["p10"].mean()), 2),
            "r_at_1_pct": round(100.0 * float(cat["r1"].mean()), 2),
            "r_at_5_pct": round(100.0 * float(cat["r5"].mean()), 2),
            "r_at_10_pct": round(100.0 * float(cat["r10"].mean()), 2),
            "map_pct": round(100.0 * float(cat["ap"].mean()), 2),
            "random_baseline_pct": round(100.0 * float(cat["rand"].mean()), 2),
        }

    hn_summary: Dict[str, Any] = {}
    if hn_acc["intr1"]:
        hn_summary["intrusion_at_1_pct"] = round(100.0 * float(np.concatenate(hn_acc["intr1"]).mean()), 2)
        hn_summary["intrusion_at_5_pct"] = round(100.0 * float(np.concatenate(hn_acc["intr5"]).mean()), 2)
        hn_summary["intrusion_at_10_pct"] = round(100.0 * float(np.concatenate(hn_acc["intr10"]).mean()), 2)
    if hn_acc["hn_beats_xs_pos"]:
        fh = np.concatenate(hn_acc["first_hn_rank"])
        fx = np.concatenate(hn_acc["first_xs_pos_rank"])
        hn_summary["n_queries_both"] = int(len(fh))
        hn_summary["hn_beats_first_xscene_pos_pct"] = round(100.0 * float(np.concatenate(hn_acc["hn_beats_xs_pos"]).mean()), 2)
        hn_summary["first_hn_rank_median"] = round(float(np.median(fh)), 1)
        hn_summary["first_xscene_pos_rank_median"] = round(float(np.median(fx)), 1)
        hn_summary["first_hn_rank_mean"] = round(float(np.mean(fh)), 1)
        hn_summary["first_xscene_pos_rank_mean"] = round(float(np.mean(fx)), 1)
        hn_summary["mean_hn_rank_pct"] = round(100.0 * float(np.concatenate(hn_acc["mean_hn_rank_pct"]).mean()), 2)
        hn_summary["mean_xscene_pos_rank_pct"] = round(100.0 * float(np.concatenate(hn_acc["mean_xs_pos_rank_pct"]).mean()), 2)

        xs_all = torch.cat(xs_pos_sims_sample, dim=0)
        hn_all = torch.cat(hn_sims_sample, dim=0)
        rn_all = torch.cat(rand_neg_sims_sample, dim=0)
        hn_summary["auroc_xscene_pos_vs_samescene_hn"] = round(_fast_auroc_torch(xs_all, hn_all), 4)
        hn_summary["auroc_xscene_pos_vs_rand_neg"] = round(_fast_auroc_torch(xs_all, rn_all), 4)
        hn_summary["mean_cos_xscene_pos"] = round(float(xs_all.mean().item()), 5)
        hn_summary["mean_cos_samescene_hn"] = round(float(hn_all.mean().item()), 5)
        hn_summary["mean_cos_rand_neg"] = round(float(rn_all.mean().item()), 5)
        hn_summary["cos_margin_xspos_minus_hn"] = round(float((xs_all.mean() - hn_all.mean()).item()), 5)

    return {
        "overall": _agg(ov_acc),
        "cross_scene": _agg(xs_acc),
        "hard_negative": hn_summary,
    }


def _build_factor_pos_fns(pack: Dict[str, np.ndarray], dataset: str, device: torch.device):
    """Return dict of factor -> pos_fn(qb) returning (B, N) bool on GPU."""
    u_gpu = torch.from_numpy(pack["dpos_unit"].astype(np.float32)).to(device)
    spd_gpu = torch.from_numpy(pack["speed_norm"].astype(np.float32)).to(device)
    dz_s_gpu = torch.from_numpy(pack["dz_sign"].astype(np.int64)).to(device)
    dz_a_gpu = torch.from_numpy(pack["dz_active"].astype(bool)).to(device)
    dir7_gpu = torch.from_numpy(pack["motion_dir7"].astype(np.int64)).to(device)

    om_gpu = torch.from_numpy(pack["obj_motion_12d"].astype(np.float32)).to(device)
    om_norm = om_gpu.norm(dim=-1)
    om_u = om_gpu / om_norm.clamp_min(1e-6)[:, None]
    ca_gpu = torch.from_numpy(pack["contact_active"].astype(np.int64)).to(device)
    gb_gpu = torch.from_numpy(pack["grip_bin"].astype(np.int64)).to(device)
    gp_gpu = torch.from_numpy(pack["grip_phase_u"].astype(np.int64)).to(device)
    ms_u_gpu = torch.from_numpy(pack["manip_stage_u"].astype(np.int64)).to(device)

    has_rich = "contact_state" in pack and "manip_stage_8" in pack
    cs_gpu = torch.from_numpy(pack["contact_state"].astype(np.int64)).to(device) if has_rich else None
    ms8_gpu = torch.from_numpy(pack["manip_stage_8"].astype(np.int64)).to(device) if has_rich else None

    def pos_motion(qb: torch.Tensor) -> torch.Tensor:
        # Direction cosine >= 0.70 + same dz sign (when active) + speed ratio within [0.5, 2.0] (or both static)
        q_mov = spd_gpu[qb, None] > 0.25
        g_mov = spd_gpu[None, :] > 0.25
        both_static = (~q_mov) & (~g_mov)
        both_mov = q_mov & g_mov
        dir_cos = u_gpu[qb] @ u_gpu.T
        ratio = spd_gpu[qb, None].clamp_min(1e-4) / spd_gpu[None, :].clamp_min(1e-4)
        spd_ok = (ratio >= 0.5) & (ratio <= 2.0)
        dz_ok = (~dz_a_gpu[qb, None]) | (dz_s_gpu[qb, None] == dz_s_gpu[None, :])
        return both_static | (both_mov & (dir_cos >= 0.70) & spd_ok & dz_ok)

    def pos_motion_dz(qb: torch.Tensor) -> torch.Tensor:
        return dz_a_gpu[qb, None] & (dz_s_gpu[qb, None] == dz_s_gpu[None, :])

    def pos_motion_dir7(qb: torch.Tensor) -> torch.Tensor:
        return dir7_gpu[qb, None] == dir7_gpu[None, :]

    def pos_interaction(qb: torch.Tensor) -> torch.Tensor:
        if has_rich:
            same_cs = cs_gpu[qb, None] == cs_gpu[None, :]
            both_no_obj = (ca_gpu[qb, None] == 0) & (ca_gpu[None, :] == 0)
            both_obj = (ca_gpu[qb, None] == 1) & (ca_gpu[None, :] == 1)
            om_cos = om_u[qb] @ om_u.T
            return same_cs & (both_no_obj | (both_obj & (om_cos >= 0.50)))
        else:
            same_ca = ca_gpu[qb, None] == ca_gpu[None, :]
            same_gp = gp_gpu[qb, None] == gp_gpu[None, :]
            both_no_obj = (ca_gpu[qb, None] == 0) & (ca_gpu[None, :] == 0)
            both_obj = (ca_gpu[qb, None] == 1) & (ca_gpu[None, :] == 1)
            om_cos = om_u[qb] @ om_u.T
            # On RLBench/Combo, active object motion cosine >= 0.35 + same contact & grip_phase
            return same_ca & same_gp & (both_no_obj | (both_obj & (om_cos >= 0.35)))

    def pos_interaction_contact(qb: torch.Tensor) -> torch.Tensor:
        if has_rich:
            return cs_gpu[qb, None] == cs_gpu[None, :]
        return (ca_gpu[qb, None] == ca_gpu[None, :]) & (gb_gpu[qb, None] == gb_gpu[None, :])

    def pos_phase(qb: torch.Tensor) -> torch.Tensor:
        if has_rich:
            return ms8_gpu[qb, None] == ms8_gpu[None, :]
        return ms_u_gpu[qb, None] == ms_u_gpu[None, :]

    def pos_phase_unified(qb: torch.Tensor) -> torch.Tensor:
        return ms_u_gpu[qb, None] == ms_u_gpu[None, :]

    return {
        "motion": pos_motion,
        "motion_dz": pos_motion_dz,
        "motion_dir7": pos_motion_dir7,
        "interaction": pos_interaction,
        "interaction_contact": pos_interaction_contact,
        "phase": pos_phase,
        "phase_unified": pos_phase_unified,
    }


@torch.inference_mode()
def _build_gt_sim_matrices(
    pack: Dict[str, np.ndarray],
    sub_idx: np.ndarray,
    device: torch.device,
    rich_chain: bool = False,
) -> Dict[str, torch.Tensor]:
    """Construct continuous GT similarity matrices & binary positive matrices on a fixed demo subset (M, M)."""
    M = len(sub_idx)
    # 1. Motion GT continuous similarity (cosine of standardized 11D motion_vec)
    mv = torch.from_numpy(pack["motion_vec"][sub_idx].astype(np.float32)).to(device)
    mv_std = (mv - mv.mean(dim=0, keepdim=True)) / mv.std(dim=0, keepdim=True).clamp_min(1e-4)
    S_motion = _l2_norm(mv_std) @ _l2_norm(mv_std).T

    # 2. Interaction GT continuous similarity
    ca = torch.from_numpy(pack["contact_active"][sub_idx].astype(np.float32)).to(device)[:, None]
    om = torch.from_numpy(pack["obj_motion_12d"][sub_idx].astype(np.float32)).to(device)
    om_n = om.norm(dim=-1, keepdim=True)
    om_u = (om / om_n.clamp_min(1e-6)) * ca
    om_mag = torch.log1p(om_n / om_n.mean().clamp_min(1e-4))
    gp = F.one_hot(torch.from_numpy(pack["grip_phase_u"][sub_idx].astype(np.int64)).to(device), num_classes=5).float()
    feats_i = [ca * 1.5, om_u * 1.5, om_mag, gp * 1.0]
    if rich_chain and "contact_state" in pack:
        cs = F.one_hot(torch.from_numpy(pack["contact_state"][sub_idx].astype(np.int64)).to(device), num_classes=7).float()
        feats_i.append(cs * 1.5)
    iv = torch.cat(feats_i, dim=1)
    iv_std = (iv - iv.mean(dim=0, keepdim=True)) / iv.std(dim=0, keepdim=True).clamp_min(1e-4)
    S_inter = _l2_norm(iv_std) @ _l2_norm(iv_std).T

    # 3. Phase GT similarity (stage one-hot + soft adjacent-stage coupling + grip_phase)
    if rich_chain and "manip_stage_8" in pack:
        st = torch.from_numpy(pack["manip_stage_8"][sub_idx].astype(np.int64)).to(device)
        n_st = 8
    else:
        st = torch.from_numpy(pack["manip_stage_u"][sub_idx].astype(np.int64)).to(device)
        n_st = 6
    same_st = (st[:, None] == st[None, :]).float()
    adj_st = ((st[:, None] - st[None, :]).abs() == 1).float()
    same_gp = (
        torch.from_numpy(pack["grip_phase_u"][sub_idx].astype(np.int64)).to(device)[:, None]
        == torch.from_numpy(pack["grip_phase_u"][sub_idx].astype(np.int64)).to(device)[None, :]
    ).float()
    S_phase = 0.75 * same_st + 0.15 * adj_st + 0.10 * same_gp

    # 4. Visual CLIP similarity
    v0 = _l2_norm(torch.from_numpy(pack["v0_agent"][sub_idx].astype(np.float32)).to(device))
    S_vis = v0 @ v0.T

    # Binary positive matrices (for tie-free GT overlap!)
    u = torch.from_numpy(pack["dpos_unit"][sub_idx].astype(np.float32)).to(device)
    spd = torch.from_numpy(pack["speed_norm"][sub_idx].astype(np.float32)).to(device)
    dza = torch.from_numpy(pack["dz_active"][sub_idx].astype(bool)).to(device)
    dzs = torch.from_numpy(pack["dz_sign"][sub_idx].astype(np.int64)).to(device)
    ratio = spd[:, None].clamp_min(1e-4) / spd[None, :].clamp_min(1e-4)
    A_motion = ((spd[:, None] <= 0.25) & (spd[None, :] <= 0.25)) | (
        (spd[:, None] > 0.25)
        & (spd[None, :] > 0.25)
        & ((u @ u.T) >= 0.70)
        & (ratio >= 0.5)
        & (ratio <= 2.0)
        & ((~dza[:, None]) | (dzs[:, None] == dzs[None, :]))
    )
    if rich_chain and "contact_state" in pack:
        cs_i = torch.from_numpy(pack["contact_state"][sub_idx].astype(np.int64)).to(device)
        ca_i = torch.from_numpy(pack["contact_active"][sub_idx].astype(np.int64)).to(device)
        A_inter = (cs_i[:, None] == cs_i[None, :]) & (
            ((ca_i[:, None] == 0) & (ca_i[None, :] == 0))
            | ((ca_i[:, None] == 1) & (ca_i[None, :] == 1) & ((om_u @ om_u.T) >= 0.50))
        )
    else:
        ca_i = torch.from_numpy(pack["contact_active"][sub_idx].astype(np.int64)).to(device)
        gp_i = torch.from_numpy(pack["grip_phase_u"][sub_idx].astype(np.int64)).to(device)
        A_inter = (ca_i[:, None] == ca_i[None, :]) & (gp_i[:, None] == gp_i[None, :]) & (
            ((ca_i[:, None] == 0) & (ca_i[None, :] == 0))
            | ((ca_i[:, None] == 1) & (ca_i[None, :] == 1) & ((om_u @ om_u.T) >= 0.35))
        )
    A_phase = st[:, None] == st[None, :]

    return {
        "S_gt_motion": S_motion,
        "S_gt_interaction": S_inter,
        "S_gt_phase": S_phase,
        "S_visual": S_vis,
        "A_gt_motion": A_motion,
        "A_gt_interaction": A_inter,
        "A_gt_phase": A_phase,
    }


def _knn_jaccard_and_corr(
    sim_mats: Dict[str, torch.Tensor],
    valid_mask: torch.Tensor,
    k: int = 10,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise Top-k Neighbor Jaccard Overlap, Pearson corr, and Spearman corr across graphs."""
    names = list(sim_mats.keys())
    G = len(names)
    M = valid_mask.shape[0]

    # Top-k binary adjacency matrices (M, M) bool
    knn_bin: Dict[str, torch.Tensor] = {}
    for n in names:
        S = sim_mats[n].float().masked_fill(~valid_mask, -1e9)
        top_idx = torch.topk(S, k=min(k, M - 1), dim=1).indices
        A = torch.zeros((M, M), device=S.device, dtype=torch.bool)
        A.scatter_(1, top_idx, True)
        knn_bin[n] = A

    jacc = np.ones((G, G), dtype=np.float64)
    pearson = np.ones((G, G), dtype=np.float64)
    spearman = np.ones((G, G), dtype=np.float64)

    # Subsample 80k valid off-diagonal pairs for exact Pearson & Spearman correlation
    vi, vj = torch.nonzero(torch.triu(valid_mask, diagonal=1), as_tuple=True)
    rng = np.random.default_rng(42)
    n_pairs = int(vi.numel())
    if n_pairs > 80000:
        sel = torch.from_numpy(rng.choice(n_pairs, size=80000, replace=False)).to(vi.device)
        vi, vj = vi[sel], vj[sel]

    vecs = {n: sim_mats[n][vi, vj].float().cpu().numpy() for n in names}

    for i in range(G):
        for j in range(i + 1, G):
            ni, nj = names[i], names[j]
            Ai, Aj = knn_bin[ni], knn_bin[nj]
            inter = (Ai & Aj).sum(dim=1).float()
            union = (Ai | Aj).sum(dim=1).float().clamp_min(1.0)
            jc = float((inter / union).mean().item())
            jacc[i, j] = jacc[j, i] = jc

            xi, xj = vecs[ni], vecs[nj]
            if np.std(xi) > 1e-8 and np.std(xj) > 1e-8:
                pr = float(np.corrcoef(xi, xj)[0, 1])
                sr = float(spearmanr(xi, xj).statistic)
            else:
                pr, sr = 0.0, 0.0
            pearson[i, j] = pearson[j, i] = pr
            spearman[i, j] = spearman[j, i] = sr

    return names, jacc, pearson, spearman


@torch.inference_mode()
def _eval_cross_dataset_and_pooled(
    packs: Dict[str, Dict[str, np.ndarray]],
    mu_global: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate all 6 directed cross-dataset retrieval pairs + pooled 3-dataset kNN graph (Raw / GlobalCent / DomainCent)."""
    rng_c = np.random.default_rng(35042)
    sub_idx = {
        d: rng_c.choice(len(packs[d]["z_op"]), size=min(2000, len(packs[d]["z_op"])), replace=False)
        for d in DATASETS
    }

    z_by_ds: Dict[str, Dict[str, torch.Tensor]] = {}
    mu_by_ds: Dict[str, np.ndarray] = {}
    for d in DATASETS:
        mu_d = packs[d]["z_op"].mean(axis=0, dtype=np.float64).astype(np.float32)
        mu_by_ds[d] = mu_d
        z_by_ds[d] = _prepare_reprs(packs[d]["z_op"][sub_idx[d]], mu_global, mu_d, device)

    # Pooled arrays (6,000 clips)
    pooled_reprs = {
        m: torch.cat([z_by_ds[d][m] for d in DATASETS], dim=0) for m in REPR_MODES
    }
    ds_id_pool = np.concatenate([np.full(len(sub_idx[d]), di, dtype=np.int64) for di, d in enumerate(DATASETS)])
    ep_pool = np.concatenate([packs[d]["ep_id"][sub_idx[d]] + di * 100000 for di, d in enumerate(DATASETS)])

    # Unified behavioral labels for pooled 6,000 clips
    pooled_labels: Dict[str, np.ndarray] = {}
    for key in (
        "dpos_unit",
        "speed_norm",
        "dz",
        "dz_sign",
        "dz_active",
        "motion_dir7",
        "motion_vec",
        "obj_motion_12d",
        "contact_active",
        "grip_bin",
        "grip_phase_u",
        "manip_stage_u",
        "v0_agent",
    ):
        pooled_labels[key] = np.concatenate([packs[d][key][sub_idx[d]] for d in DATASETS], axis=0)

    # 1. Pooled geometry & centroid cosines under Raw / GlobalCent / DomainCent
    pooled_geom = {}
    centroid_cos = {}
    for m in REPR_MODES:
        pooled_geom[m] = _compute_geom_summary(pooled_reprs[m])
        mus = {d: z_by_ds[d][m].mean(dim=0) for d in DATASETS}
        centroid_cos[m] = {}
        for i in range(3):
            for j in range(i + 1, 3):
                di, dj = DATASETS[i], DATASETS[j]
                c = float(F.cosine_similarity(mus[di][None], mus[dj][None]).item())
                centroid_cos[m][f"{di}_vs_{dj}"] = round(c, 4)

    # 2. All 6 directed Cross-Dataset Retrieval pairs (Raw / GlobalCent / DomainCent)
    directed_results: Dict[str, Dict[str, Any]] = {}
    for src in DATASETS:
        si = sub_idx[src]
        s_u = torch.from_numpy(packs[src]["dpos_unit"][si].astype(np.float32)).to(device)
        s_dza = torch.from_numpy(packs[src]["dz_active"][si].astype(bool)).to(device)
        s_dzs = torch.from_numpy(packs[src]["dz_sign"][si].astype(np.int64)).to(device)
        s_spd = torch.from_numpy(packs[src]["speed_norm"][si].astype(np.float32)).to(device)
        s_ca = torch.from_numpy(packs[src]["contact_active"][si].astype(np.int64)).to(device)
        s_gb = torch.from_numpy(packs[src]["grip_bin"][si].astype(np.int64)).to(device)
        s_gp = torch.from_numpy(packs[src]["grip_phase_u"][si].astype(np.int64)).to(device)
        s_ms = torch.from_numpy(packs[src]["manip_stage_u"][si].astype(np.int64)).to(device)
        s_cg4 = s_ca * 2 + s_gb

        for dst in DATASETS:
            if src == dst:
                continue
            di = sub_idx[dst]
            d_u = torch.from_numpy(packs[dst]["dpos_unit"][di].astype(np.float32)).to(device)
            d_dzs = torch.from_numpy(packs[dst]["dz_sign"][di].astype(np.int64)).to(device)
            d_spd = torch.from_numpy(packs[dst]["speed_norm"][di].astype(np.float32)).to(device)
            d_ca = torch.from_numpy(packs[dst]["contact_active"][di].astype(np.int64)).to(device)
            d_gb = torch.from_numpy(packs[dst]["grip_bin"][di].astype(np.int64)).to(device)
            d_gp = torch.from_numpy(packs[dst]["grip_phase_u"][di].astype(np.int64)).to(device)
            d_ms = torch.from_numpy(packs[dst]["manip_stage_u"][di].astype(np.int64)).to(device)
            d_cg4 = d_ca * 2 + d_gb

            pair_key = f"{src}_to_{dst}"
            directed_results[pair_key] = {}

            # Define exact positive matrices (Ns, Nd) for Motion, Interaction, Phase
            pos_dz = s_dzs[:, None] == d_dzs[None, :]  # evaluated on s_dza queries
            dir_cos_mat = s_u @ d_u.T
            spd_ratio = s_spd[:, None].clamp_min(1e-4) / d_spd[None, :].clamp_min(1e-4)
            pos_mot_dir = ((s_spd[:, None] <= 0.25) & (d_spd[None, :] <= 0.25)) | (
                (s_spd[:, None] > 0.25)
                & (d_spd[None, :] > 0.25)
                & (dir_cos_mat >= 0.70)
                & (spd_ratio >= 0.5)
                & (spd_ratio <= 2.0)
                & ((~s_dza[:, None]) | pos_dz)
            )
            pos_contact = s_ca[:, None] == d_ca[None, :]
            pos_grip = s_gb[:, None] == d_gb[None, :]
            pos_inter4 = s_cg4[:, None] == d_cg4[None, :]
            pos_gphase = s_gp[:, None] == d_gp[None, :]
            pos_phase = s_ms[:, None] == d_ms[None, :]

            factor_defs = [
                ("motion_dz", pos_dz, s_dza),
                ("motion_dir", pos_mot_dir, torch.ones(len(si), dtype=torch.bool, device=device)),
                ("interaction_contact", pos_contact, torch.ones(len(si), dtype=torch.bool, device=device)),
                ("interaction_grip", pos_grip, torch.ones(len(si), dtype=torch.bool, device=device)),
                ("interaction_4cls", pos_inter4, torch.ones(len(si), dtype=torch.bool, device=device)),
                ("interaction_gphase", pos_gphase, torch.ones(len(si), dtype=torch.bool, device=device)),
                ("phase_stage6", pos_phase, torch.ones(len(si), dtype=torch.bool, device=device)),
            ]

            ranks_d = torch.arange(1, len(di) + 1, device=device, dtype=torch.float32)[None, :]
            for m in REPR_MODES:
                sim = (z_by_ds[src][m] @ z_by_ds[dst][m].T).float()
                order = torch.argsort(sim, dim=1, descending=True)
                top1_dir_cos = float(dir_cos_mat[torch.arange(len(si), device=device), order[:, 0]].mean().item())
                res_m: Dict[str, Any] = {
                    "top1_mean_cos": round(float(sim.max(dim=1).values.mean().item()), 4),
                    "top1_motion_dir_cos": round(top1_dir_cos, 4),
                }
                for fname, pmat, qmask in factor_defs:
                    p_ord = torch.gather(pmat, 1, order)[qmask]
                    n_pos = pmat[qmask].sum(dim=1)
                    valid = n_pos > 0
                    if not valid.any():
                        continue
                    pv = p_ord[valid]
                    nv = n_pos[valid].float()
                    ap = ((pv.float().cumsum(dim=1) / ranks_d) * pv.float()).sum(dim=1) / nv
                    res_m[fname] = {
                        "knn_at_1_pct": round(100.0 * float(pv[:, :1].float().mean().item()), 2),
                        "knn_at_5_pct": round(100.0 * float(pv[:, :5].float().mean().item()), 2),
                        "knn_at_10_pct": round(100.0 * float(pv[:, :10].float().mean().item()), 2),
                        "r_at_1_pct": round(100.0 * float(pv[:, :1].any(dim=1).float().mean().item()), 2),
                        "r_at_5_pct": round(100.0 * float(pv[:, :5].any(dim=1).float().mean().item()), 2),
                        "map_pct": round(100.0 * float(ap.mean().item()), 2),
                        "random_pct": round(100.0 * float((nv / len(di)).mean().item()), 2),
                    }
                directed_results[pair_key][m] = res_m

    # 3. Pooled 3-Dataset Gallery Analysis (6,000 clips)
    ep_t = torch.from_numpy(ep_pool).to(device)
    ds_t = torch.from_numpy(ds_id_pool).to(device)
    diff_ep_p = ep_t[:, None] != ep_t[None, :]
    diff_ds_p = ds_t[:, None] != ds_t[None, :]

    p_u = torch.from_numpy(pooled_labels["dpos_unit"].astype(np.float32)).to(device)
    p_spd = torch.from_numpy(pooled_labels["speed_norm"].astype(np.float32)).to(device)
    p_dza = torch.from_numpy(pooled_labels["dz_active"].astype(bool)).to(device)
    p_dzs = torch.from_numpy(pooled_labels["dz_sign"].astype(np.int64)).to(device)
    p_ca = torch.from_numpy(pooled_labels["contact_active"].astype(np.int64)).to(device)
    p_gb = torch.from_numpy(pooled_labels["grip_bin"].astype(np.int64)).to(device)
    p_ms = torch.from_numpy(pooled_labels["manip_stage_u"].astype(np.int64)).to(device)
    p_cg4 = p_ca * 2 + p_gb

    spd_r = p_spd[:, None].clamp_min(1e-4) / p_spd[None, :].clamp_min(1e-4)
    pool_pos = {
        "motion_dz": p_dza[:, None] & (p_dzs[:, None] == p_dzs[None, :]) & diff_ep_p,
        "motion_dir": (
            ((p_spd[:, None] <= 0.25) & (p_spd[None, :] <= 0.25))
            | (
                (p_spd[:, None] > 0.25)
                & (p_spd[None, :] > 0.25)
                & ((p_u @ p_u.T) >= 0.70)
                & (spd_r >= 0.5)
                & (spd_r <= 2.0)
                & ((~p_dza[:, None]) | (p_dzs[:, None] == p_dzs[None, :]))
            )
        )
        & diff_ep_p,
        "interaction_4cls": (p_cg4[:, None] == p_cg4[None, :]) & diff_ep_p,
        "interaction_contact": (p_ca[:, None] == p_ca[None, :]) & diff_ep_p,
        "phase_stage6": (p_ms[:, None] == p_ms[None, :]) & diff_ep_p,
    }

    pooled_eval: Dict[str, Any] = {}
    ranks_p = torch.arange(1, len(ep_pool) + 1, device=device, dtype=torch.float32)[None, :]
    for m in REPR_MODES:
        sim = (pooled_reprs[m] @ pooled_reprs[m].T).float().masked_fill(~diff_ep_p, -1e9)
        order = torch.argsort(sim, dim=1, descending=True)
        xds_ord = torch.gather(diff_ds_p, 1, order)
        res_m = {
            "xds_neighbor_at_1_pct": round(100.0 * float(xds_ord[:, :1].float().mean().item()), 2),
            "xds_neighbor_at_5_pct": round(100.0 * float(xds_ord[:, :5].float().mean().item()), 2),
            "xds_neighbor_at_10_pct": round(100.0 * float(xds_ord[:, :10].float().mean().item()), 2),
        }
        for fname, pmat in pool_pos.items():
            # Overall pooled
            p_ord = torch.gather(pmat, 1, order)
            n_pos = pmat.sum(dim=1)
            valid = n_pos > 0
            pv = p_ord[valid]
            ap = ((pv.float().cumsum(dim=1) / ranks_p) * pv.float()).sum(dim=1) / n_pos[valid].float()
            # Cross-dataset positive fraction in top-10 of UNRESTRICTED pooled kNN!
            xds_p_ord = torch.gather(pmat & diff_ds_p, 1, order)[valid]
            res_m[fname] = {
                "knn_at_1_pct": round(100.0 * float(pv[:, :1].float().mean().item()), 2),
                "knn_at_5_pct": round(100.0 * float(pv[:, :5].float().mean().item()), 2),
                "knn_at_10_pct": round(100.0 * float(pv[:, :10].float().mean().item()), 2),
                "map_pct": round(100.0 * float(ap.mean().item()), 2),
                "xds_pos_in_top10_pct": round(100.0 * float(xds_p_ord[:, :10].float().mean().item()), 2),
            }
        pooled_eval[m] = res_m

    # 4. Pooled Graph Overlap & Adjacency Correlation (1,500 stratified clips: 500 per dataset)
    rng_g = np.random.default_rng(36099)
    sub_p_idx = np.concatenate([rng_g.choice(2000, size=500, replace=False) + di * 2000 for di in range(3)])
    gt_p = _build_gt_sim_matrices(pooled_labels, sub_p_idx, device, rich_chain=False)
    ds_sub = torch.from_numpy(ds_id_pool[sub_p_idx]).to(device)
    ep_sub = torch.from_numpy(ep_pool[sub_p_idx]).to(device)
    valid_sub = ep_sub[:, None] != ep_sub[None, :]
    sim_mats_p = {
        "Raw z_op": (pooled_reprs["raw"][sub_p_idx] @ pooled_reprs["raw"][sub_p_idx].T),
        "GlobalCent z_op": (pooled_reprs["global_centered"][sub_p_idx] @ pooled_reprs["global_centered"][sub_p_idx].T),
        "DomainCent z_op": (pooled_reprs["domain_centered"][sub_p_idx] @ pooled_reprs["domain_centered"][sub_p_idx].T),
        "GT Motion": gt_p["S_gt_motion"],
        "GT Interaction": gt_p["S_gt_interaction"],
        "GT Phase": gt_p["S_gt_phase"],
        "Visual CLIP": gt_p["S_visual"],
        "Same Domain": (ds_sub[:, None] == ds_sub[None, :]).float(),
    }
    p_names, p_jacc, p_pear, p_spear = _knn_jaccard_and_corr(sim_mats_p, valid_sub, k=10)

    # Exact binary positive set Jaccard among GT relations on pooled 1500
    gt_bin_jacc_p = {}
    gt_b_list = [("motion", gt_p["A_gt_motion"] & valid_sub), ("interaction", gt_p["A_gt_interaction"] & valid_sub), ("phase", gt_p["A_gt_phase"] & valid_sub)]
    for i in range(3):
        for j in range(i + 1, 3):
            ni, Ai = gt_b_list[i]
            nj, Aj = gt_b_list[j]
            inter = (Ai & Aj).sum().float().item()
            union = max((Ai | Aj).sum().float().item(), 1.0)
            gt_bin_jacc_p[f"{ni}_vs_{nj}"] = round(inter / union, 4)

    # Save sorted 240-clip pooled adjacency visualization snapshot (80 per dataset, sorted by domain then stage)
    vis_sub = []
    for di in range(3):
        base = di * 2000
        # Pick 80 clips balanced across unified stages
        st_d = pooled_labels["manip_stage_u"][base : base + 2000]
        picked = []
        for s_id in range(6):
            cand = np.flatnonzero(st_d == s_id)
            take = min(14 if s_id in (0, 1, 2, 4) else 12, len(cand))
            if take > 0:
                picked.append(base + rng_g.choice(cand, size=take, replace=False))
        arr = np.concatenate(picked)[:80]
        # Sort by manip_stage_u then dz
        order_d = np.lexsort((pooled_labels["dz"][arr], pooled_labels["manip_stage_u"][arr]))
        vis_sub.append(arr[order_d])
    vis_idx = np.concatenate(vis_sub)  # 240 clips
    pooled_vis_npz = {
        "vis_ds_id": ds_id_pool[vis_idx],
        "vis_stage": pooled_labels["manip_stage_u"][vis_idx],
        "vis_dz": pooled_labels["dz"][vis_idx],
        "vis_contact": pooled_labels["contact_active"][vis_idx],
        "S_raw": (pooled_reprs["raw"][vis_idx] @ pooled_reprs["raw"][vis_idx].T).cpu().numpy().astype(np.float32),
        "S_global": (pooled_reprs["global_centered"][vis_idx] @ pooled_reprs["global_centered"][vis_idx].T).cpu().numpy().astype(np.float32),
        "S_domain": (pooled_reprs["domain_centered"][vis_idx] @ pooled_reprs["domain_centered"][vis_idx].T).cpu().numpy().astype(np.float32),
    }

    return {
        "pooled_geometry": pooled_geom,
        "centroid_cosines": centroid_cos,
        "directed_6pairs": directed_results,
        "pooled_6000": pooled_eval,
        "pooled_graph_overlap": {
            "names": p_names,
            "knn10_jaccard": np.round(p_jacc, 4).tolist(),
            "adj_pearson": np.round(p_pear, 4).tolist(),
            "adj_spearman": np.round(p_spear, 4).tolist(),
            "gt_binary_pos_jaccard": gt_bin_jacc_p,
        },
    }, pooled_vis_npz


@torch.inference_mode()
def _eval_stage_evolution(packs: Dict[str, Dict[str, np.ndarray]], device: torch.device) -> Dict[str, Any]:
    """Compare Stage 1 (4K), Stage 2 (6K), and Stage 3 (32K) on pooled 6,000 clips (Raw vs DomainCent)."""
    st = np.load(CACHE_DIR / "stage_evolution_sub2000.npz", allow_pickle=False)
    sub_idx = {d: st[f"{d}_sub_idx"] for d in DATASETS}
    ds_id_pool = np.concatenate([np.full(len(sub_idx[d]), di, dtype=np.int64) for di, d in enumerate(DATASETS)])
    ep_pool = np.concatenate([packs[d]["ep_id"][sub_idx[d]] + di * 100000 for di, d in enumerate(DATASETS)])
    ds_t = torch.from_numpy(ds_id_pool).to(device)
    ep_t = torch.from_numpy(ep_pool).to(device)
    diff_ep = ep_t[:, None] != ep_t[None, :]
    diff_ds = ds_t[:, None] != ds_t[None, :]

    dzs = torch.from_numpy(np.concatenate([packs[d]["dz_sign"][sub_idx[d]] for d in DATASETS])).to(device)
    dza = torch.from_numpy(np.concatenate([packs[d]["dz_active"][sub_idx[d]] for d in DATASETS])).to(device)
    ca = torch.from_numpy(np.concatenate([packs[d]["contact_active"][sub_idx[d]] for d in DATASETS])).to(device)
    gb = torch.from_numpy(np.concatenate([packs[d]["grip_bin"][sub_idx[d]] for d in DATASETS])).to(device)
    cg4 = ca * 2 + gb
    ms = torch.from_numpy(np.concatenate([packs[d]["manip_stage_u"][sub_idx[d]] for d in DATASETS])).to(device)

    out = {}
    for stage_key in ("stage1_4k", "stage2_6k", "stage3_32k"):
        if f"{stage_key}_chain" not in st.files:
            continue
        zs = {d: torch.from_numpy(st[f"{stage_key}_{d}"].astype(np.float32)).to(device) for d in DATASETS}
        Z_raw = _l2_norm(torch.cat([zs[d] for d in DATASETS], dim=0))
        Z_dom = torch.cat([_l2_norm(zs[d] - zs[d].mean(dim=0, keepdim=True)) for d in DATASETS], dim=0)
        mu_ch = _l2_norm(zs["chain"]).mean(dim=0)
        mu_co = _l2_norm(zs["combination"]).mean(dim=0)
        mu_rl = _l2_norm(zs["rlbench"]).mean(dim=0)

        stage_res: Dict[str, Any] = {
            "pooled_geom_raw": _compute_geom_summary(torch.cat([zs[d] for d in DATASETS], dim=0)),
            "chain_aniso_raw": _compute_geom_summary(zs["chain"])["anisotropy"],
            "rlb_aniso_raw": _compute_geom_summary(zs["rlbench"])["anisotropy"],
            "centroid_cos_ch_co": round(float(F.cosine_similarity(mu_ch[None], mu_co[None]).item()), 4),
            "centroid_cos_ch_rl": round(float(F.cosine_similarity(mu_ch[None], mu_rl[None]).item()), 4),
        }
        for mode_name, Z_m in (("raw", Z_raw), ("domain_centered", Z_dom)):
            sim = (Z_m @ Z_m.T).float().masked_fill(~diff_ep, -1e9)
            top5 = torch.topk(sim, k=5, dim=1).indices
            xds_at5 = float(diff_ds.gather(1, top5).float().mean().item())
            # Cross-dataset-only top-5 retrieval
            sim_x = (Z_m @ Z_m.T).float().masked_fill(~diff_ds, -1e9)
            top5_x = torch.topk(sim_x, k=5, dim=1).indices
            dz_k5 = float((dzs[top5_x[dza]] == dzs[dza, None]).float().mean().item())
            inter_k5 = float((cg4[top5_x] == cg4[:, None]).float().mean().item())
            stage_k5 = float((ms[top5_x] == ms[:, None]).float().mean().item())
            stage_res[mode_name] = {
                "pooled_xds_neighbor_at_5_pct": round(100.0 * xds_at5, 2),
                "xds_motion_dz_knn5_pct": round(100.0 * dz_k5, 2),
                "xds_interaction_4cls_knn5_pct": round(100.0 * inter_k5, 2),
                "xds_phase_stage6_knn5_pct": round(100.0 * stage_k5, 2),
            }
        out[stage_key] = stage_res
    return out


def run_all(device: torch.device) -> None:
    ensure_dirs()
    t0 = time.monotonic()
    print(f"[kNN-Diag] Loading cached features on {device}...", flush=True)
    packs = {d: _load_pack(d) for d in ALL_DATASETS}
    mu_global = _compute_global_3ds_mean(packs)

    within_results: Dict[str, Any] = {}
    chain_vis_npz: Dict[str, np.ndarray] = {}

    for ds in ALL_DATASETS:
        print(f"[kNN-Diag] === Evaluating within-dataset kNN graphs: {ds} ===", flush=True)
        pk = packs[ds]
        N = len(pk["z_op"])
        mu_dom = pk["z_op"].mean(axis=0, dtype=np.float64).astype(np.float32)
        reprs = _prepare_reprs(pk["z_op"], mu_global, mu_dom, device)

        # Query selection (deterministic: use official E32 retrieval_query_idx on Chain/Unseen, 2000 on Combo/RLB)
        if "retrieval_query_idx" in pk:
            q_idx = pk["retrieval_query_idx"][:2000].astype(np.int64)
        else:
            rng_q = np.random.default_rng(36000 + ALL_DATASETS.index(ds))
            q_idx = rng_q.choice(N, size=min(2000, N), replace=False).astype(np.int64)

        ep_gpu = torch.from_numpy(pk["ep_id"].astype(np.int64)).to(device)
        sc_gpu = torch.from_numpy(pk["scene_id"].astype(np.int64)).to(device)
        v0_gpu = _l2_norm(torch.from_numpy(pk["v0_agent"].astype(np.float32)).to(device))
        use_vis = "vis_ag_low" in pk
        vis_low = float(pk["vis_ag_low"][0]) if use_vis else 0.0
        vis_high = float(pk["vis_ag_high"][0]) if use_vis else 1.0

        pos_fns = _build_factor_pos_fns(pk, ds, device)
        ds_res: Dict[str, Any] = {
            "n_clips": int(N),
            "n_queries": int(len(q_idx)),
            "geometry": {m: _compute_geom_summary(reprs[m]) for m in REPR_MODES},
            "mean_shift_stats": {
                "norm_mu_domain": round(float(np.linalg.norm(mu_dom)), 4),
                "norm_mu_global": round(float(np.linalg.norm(mu_global)), 4),
                "norm_mu_dom_minus_global": round(float(np.linalg.norm(mu_dom - mu_global)), 4),
                "cos_mu_dom_global": round(
                    float(np.dot(mu_dom, mu_global) / max(np.linalg.norm(mu_dom) * np.linalg.norm(mu_global), 1e-8)),
                    5,
                ),
            },
            "retrieval_by_repr": {},
        }

        for m in REPR_MODES:
            ds_res["retrieval_by_repr"][m] = {}
            for fname in ("motion", "motion_dz", "motion_dir7", "interaction", "interaction_contact", "phase", "phase_unified"):
                ds_res["retrieval_by_repr"][m][fname] = _eval_factor_retrieval_and_hard_neg(
                    reprs[m],
                    q_idx,
                    ep_gpu,
                    sc_gpu,
                    v0_gpu,
                    vis_low,
                    vis_high,
                    pos_fns[fname],
                    device,
                    use_vis_for_scene=use_vis,
                )

        # Within-dataset Graph Overlap & Adjacency Correlation on 1,500 random clips
        rng_o = np.random.default_rng(36100 + ALL_DATASETS.index(ds))
        sub_o = rng_o.choice(N, size=min(1500, N), replace=False)
        gt_o = _build_gt_sim_matrices(pk, sub_o, device, rich_chain=("contact_state" in pk))
        ep_o = ep_gpu[sub_o]
        sc_o = sc_gpu[sub_o]
        valid_o = ep_o[:, None] != ep_o[None, :]
        sim_mats_o = {
            "Raw z_op": reprs["raw"][sub_o] @ reprs["raw"][sub_o].T,
            "GlobalCent z_op": reprs["global_centered"][sub_o] @ reprs["global_centered"][sub_o].T,
            "DomainCent z_op": reprs["domain_centered"][sub_o] @ reprs["domain_centered"][sub_o].T,
            "GT Motion": gt_o["S_gt_motion"],
            "GT Interaction": gt_o["S_gt_interaction"],
            "GT Phase": gt_o["S_gt_phase"],
            "Visual CLIP": gt_o["S_visual"],
            "Same Scene": (sc_o[:, None] == sc_o[None, :]).float(),
        }
        g_names, g_jacc, g_pear, g_spear = _knn_jaccard_and_corr(sim_mats_o, valid_o, k=10)

        # Tie-free exact binary positive set Jaccard between GT relations
        gt_bin_jacc = {}
        gt_b = [
            ("motion", gt_o["A_gt_motion"] & valid_o),
            ("interaction", gt_o["A_gt_interaction"] & valid_o),
            ("phase", gt_o["A_gt_phase"] & valid_o),
        ]
        for i in range(3):
            for j in range(i + 1, 3):
                ni, Ai = gt_b[i]
                nj, Aj = gt_b[j]
                inter = (Ai & Aj).sum().float().item()
                union = max((Ai | Aj).sum().float().item(), 1.0)
                gt_bin_jacc[f"{ni}_vs_{nj}"] = round(inter / union, 4)

        ds_res["graph_overlap"] = {
            "names": g_names,
            "knn10_jaccard": np.round(g_jacc, 4).tolist(),
            "adj_pearson": np.round(g_pear, 4).tolist(),
            "adj_spearman": np.round(g_spear, 4).tolist(),
            "gt_binary_pos_jaccard": gt_bin_jacc,
        }
        within_results[ds] = ds_res

        # Save Chain 240-clip sorted visualization snapshot (for Fig 1 adjacency matrices!)
        if ds == "chain":
            rng_v = np.random.default_rng(36240)
            # Pick 240 clips balanced across 8 manip_stage_8 classes (30 per stage)
            picked = []
            for sid in range(8):
                cand = np.flatnonzero(pk["manip_stage_8"] == sid)
                picked.append(rng_v.choice(cand, size=min(30, len(cand)), replace=False))
            v_idx = np.concatenate(picked)
            gt_v = _build_gt_sim_matrices(pk, v_idx, device, rich_chain=True)
            chain_vis_npz = {
                "v_idx": v_idx,
                "ep_id": pk["ep_id"][v_idx],
                "scene_id": pk["scene_id"][v_idx],
                "motion_dir7": pk["motion_dir7"][v_idx],
                "dz": pk["dz"][v_idx],
                "contact_state": pk["contact_state"][v_idx],
                "contact_active": pk["contact_active"][v_idx],
                "manip_stage_8": pk["manip_stage_8"][v_idx],
                "S_raw": (reprs["raw"][v_idx] @ reprs["raw"][v_idx].T).cpu().numpy().astype(np.float32),
                "S_global": (reprs["global_centered"][v_idx] @ reprs["global_centered"][v_idx].T).cpu().numpy().astype(np.float32),
                "S_domain": (reprs["domain_centered"][v_idx] @ reprs["domain_centered"][v_idx].T).cpu().numpy().astype(np.float32),
                "S_gt_motion": gt_v["S_gt_motion"].cpu().numpy().astype(np.float32),
                "S_gt_interaction": gt_v["S_gt_interaction"].cpu().numpy().astype(np.float32),
                "S_gt_phase": gt_v["S_gt_phase"].cpu().numpy().astype(np.float32),
                "S_visual": gt_v["S_visual"].cpu().numpy().astype(np.float32),
            }

        print(
            f"  [{ds}] Motion mAP (Raw/Glob/Dom)="
            f"{ds_res['retrieval_by_repr']['raw']['motion']['overall']['map_pct']:.1f}/"
            f"{ds_res['retrieval_by_repr']['global_centered']['motion']['overall']['map_pct']:.1f}/"
            f"{ds_res['retrieval_by_repr']['domain_centered']['motion']['overall']['map_pct']:.1f} | "
            f"Inter mAP="
            f"{ds_res['retrieval_by_repr']['raw']['interaction']['overall']['map_pct']:.1f}/"
            f"{ds_res['retrieval_by_repr']['global_centered']['interaction']['overall']['map_pct']:.1f}/"
            f"{ds_res['retrieval_by_repr']['domain_centered']['interaction']['overall']['map_pct']:.1f} | "
            f"Phase mAP="
            f"{ds_res['retrieval_by_repr']['raw']['phase']['overall']['map_pct']:.1f}/"
            f"{ds_res['retrieval_by_repr']['global_centered']['phase']['overall']['map_pct']:.1f}/"
            f"{ds_res['retrieval_by_repr']['domain_centered']['phase']['overall']['map_pct']:.1f}",
            flush=True,
        )

    print("[kNN-Diag] === Evaluating Cross-Dataset (6 Pairs) & Pooled 3-Dataset Space ===", flush=True)
    cross_res, pooled_vis_npz = _eval_cross_dataset_and_pooled(packs, mu_global, device)

    print("[kNN-Diag] === Evaluating Stage Evolution (4K -> 6K -> 32K) ===", flush=True)
    stage_evo = _eval_stage_evolution(packs, device)

    full_out = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "within_dataset": within_results,
        "cross_dataset": cross_res,
        "stage_evolution": stage_evo,
    }
    atomic_write_json(full_out, METRICS_DIR / "knn_graph_diagnostics.json")
    np.savez(METRICS_DIR / "chain_vis_adj240.npz", **chain_vis_npz)
    np.savez(METRICS_DIR / "pooled_vis_adj240.npz", **pooled_vis_npz)
    print(f"[kNN-Diag ALL DONE] Elapsed {full_out['elapsed_sec']}s -> {METRICS_DIR / 'knn_graph_diagnostics.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
