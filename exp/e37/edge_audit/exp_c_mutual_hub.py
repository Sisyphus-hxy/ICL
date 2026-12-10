#!/usr/bin/env python3
"""Experiment C: Mutual Edge Purity, High In-Degree Hub Audit, Reuse vs Raw Cosine Graph,
Metric Degradation Diagnosis, and Qualitative Case Studies.

Strictly offline physical GT audit on frozen E37 models (`0x`, `M10`, `M20`, `M50`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37.edge_audit import (
    AUDIT_BANK_NPZ,
    AUDIT_META_JSON,
    DATA_DIR,
    DATASET_NAMES,
    MODEL_ORDER,
    MODEL_SPECS,
    MODELS_DATA_DIR,
    RESULTS_DIR,
    STAGE_NAMES,
    ensure_audit_dirs,
)
from e37.edge_audit.pairwise_features import build_pairwise_feature_dict


def _gini(x: np.ndarray) -> float:
    v = np.sort(np.asarray(x, dtype=np.float64))
    n = len(v)
    if n == 0 or v.sum() <= 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v) / (n * np.sum(v))) - (n + 1.0) / n)


def _row_percentile_rank(M: np.ndarray) -> np.ndarray:
    """Per-query percentile rank in [0, 1] over off-diagonal donors (1.0 = best donor)."""
    N = M.shape[0]
    Mc = M.copy()
    np.fill_diagonal(Mc, -1e9)
    order = np.argsort(Mc, axis=1)  # ascending; diag is at col 0
    ranks = np.empty((N, N), dtype=np.float32)
    rows = np.arange(N)[:, None]
    ranks[rows, order] = np.arange(N, dtype=np.float32)[None, :]
    # Diag has rank 0; valid donors have rank 1..N-1 -> map to [0, 1]
    pct = np.clip((ranks - 1.0) / float(N - 2), 0.0, 1.0)
    np.fill_diagonal(pct, -1.0)
    return pct


def _topk_mask(M: np.ndarray, k: int) -> np.ndarray:
    N = M.shape[0]
    Mc = M.copy()
    np.fill_diagonal(Mc, -1e9)
    idx = np.argpartition(-Mc, k, axis=1)[:, :k]
    mask = np.zeros((N, N), dtype=bool)
    mask[np.arange(N)[:, None], idx] = True
    return mask


def _global_topm_mask(M: np.ndarray, m_edges: int) -> np.ndarray:
    """Select exact top `m_edges` off-diagonal directed edges globally (matched density baseline)."""
    N = M.shape[0]
    Mc = M.copy()
    np.fill_diagonal(Mc, -1e9)
    flat = Mc.ravel()
    m_eff = min(max(int(m_edges), 1), N * (N - 1))
    thresh = np.partition(flat, len(flat) - m_eff)[len(flat) - m_eff]
    mask = (Mc >= thresh)
    np.fill_diagonal(mask, False)
    return mask


def _edge_purity_stats(
    mask: np.ndarray,
    feats: Dict[str, np.ndarray],
    bank: Dict[str, np.ndarray],
    U: np.ndarray,
    S: np.ndarray,
    C: np.ndarray,
    sub_mask: np.ndarray | None = None,
) -> Dict[str, float]:
    m = mask if sub_mask is None else (mask & sub_mask)
    n_e = int(m.sum())
    if n_e == 0:
        return {"n_edges": 0}

    qi, dj = np.nonzero(m)
    cur_traj = feats["cur_traj_cos"][qi, dj]
    cur_dir = feats["cur_dir_cos"][qi, dj]
    fut_traj = feats["fut_traj_cos"][qi, dj]
    fut_dir = feats["fut_dir_cos"][qi, dj]
    same_st = feats["same_stage"][qi, dj] > 0.5
    same_fst = feats["same_fut_stage"][qi, dj] > 0.5
    same_gb = feats["same_grip_bin"][qi, dj] > 0.5
    same_gp = feats["same_grip_phase"][qi, dj] > 0.5
    same_om = feats["same_obj_moved"][qi, dj] > 0.5
    dz_same = (np.sign(bank["cur_dpos_net"][qi, 2]) == np.sign(bank["cur_dpos_net"][dj, 2]))

    cur_match = same_st & same_gb & (cur_traj > 0.35)
    cur_strict = same_st & same_gb & (cur_traj > 0.50)
    fut_match = same_fst & (fut_traj > 0.35)
    both_match = cur_match & fut_match

    return {
        "n_edges": n_e,
        "edge_density_pct": round(100.0 * n_e / float(mask.shape[0] * (mask.shape[0] - 1)), 3),
        "mean_U_ij": round(float(U[qi, dj].mean()), 5),
        "mean_U_ji": round(float(U[dj, qi].mean()), 5),
        "mean_S_ij": round(float(S[qi, dj].mean()), 4),
        "mean_C_ij": round(float(C[qi, dj].mean()), 4),
        # Independent Physical Behavior Match Rates (strictly offline GT)
        "phys_cur_match_pct": round(100.0 * float(cur_match.mean()), 2),
        "phys_cur_strict_pct": round(100.0 * float(cur_strict.mean()), 2),
        "phys_fut_match_pct": round(100.0 * float(fut_match.mean()), 2),
        "phys_both_match_pct": round(100.0 * float(both_match.mean()), 2),
        "cur_traj_cos": round(float(cur_traj.mean()), 4),
        "cur_dir_cos": round(float(cur_dir.mean()), 4),
        "cur_dir_gt05_pct": round(100.0 * float((cur_dir > 0.5).mean()), 2),
        "same_dz_sign_pct": round(100.0 * float(dz_same.mean()), 2),
        "same_stage_pct": round(100.0 * float(same_st.mean()), 2),
        "same_grip_bin_pct": round(100.0 * float(same_gb.mean()), 2),
        "same_grip_phase_pct": round(100.0 * float(same_gp.mean()), 2),
        "same_obj_moved_pct": round(100.0 * float(same_om.mean()), 2),
        "fut_traj_cos": round(float(fut_traj.mean()), 4),
        "fut_dir_cos": round(float(fut_dir.mean()), 4),
        "same_fut_stage_pct": round(100.0 * float(same_fst.mean()), 2),
        "same_stage_trans_pct": round(100.0 * float((same_st & same_fst).mean()), 2),
        "anchor_dz_cos": round(float(feats["anchor_dz_cos"][qi, dj].mean()), 4),
        # Visual / Domain composition
        "same_dataset_pct": round(100.0 * float((feats["same_dataset"][qi, dj] > 0.5).mean()), 2),
        "same_cam_setup_pct": round(100.0 * float((feats["same_cam_setup"][qi, dj] > 0.5).mean()), 2),
        "same_scene_pct": round(100.0 * float((feats["same_scene"][qi, dj] > 0.5).mean()), 2),
        "same_task_pct": round(100.0 * float((feats["same_task"][qi, dj] > 0.5).mean()), 2),
        "vis_ext_cos": round(float(feats["vis_ext_cos"][qi, dj].mean()), 4),
        "vis_wrist_cos": round(float(feats["vis_wrist_cos"][qi, dj].mean()), 4),
        "vis_both_cos": round(float(feats["vis_both_cos"][qi, dj].mean()), 4),
        "donor_static_pct": round(100.0 * float(bank["cur_is_static"][dj].mean()), 2),
    }


def _query_clustered_purity_diff(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    phys_match_mat: np.ndarray,
    n_boot: int = 1000,
    seed: int = 37830,
) -> Dict[str, float]:
    """Query-clustered paired bootstrap CI for physical match rate difference (A minus B)
    on queries that have >= 1 edge in both A and B."""
    cnt_a = mask_a.sum(axis=1)
    cnt_b = mask_b.sum(axis=1)
    ok = (cnt_a > 0) & (cnt_b > 0)
    if int(ok.sum()) < 10:
        return {"n_queries": int(ok.sum()), "delta_pct": float("nan")}
    rate_a = (mask_a[ok] & phys_match_mat[ok]).sum(axis=1) / cnt_a[ok]
    rate_b = (mask_b[ok] & phys_match_mat[ok]).sum(axis=1) / cnt_b[ok]
    diff = (rate_a - rate_b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    return {
        "n_queries": int(ok.sum()),
        "mean_a_pct": round(float(rate_a.mean() * 100.0), 2),
        "mean_b_pct": round(float(rate_b.mean() * 100.0), 2),
        "delta_pct": round(float(diff.mean()), 2),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 2),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 2),
    }


def _hub_audit_for_graph(
    adj: np.ndarray,
    U: np.ndarray,
    Z_op: np.ndarray,
    L_null: np.ndarray,
    dz0_mag: np.ndarray,
    bank: Dict[str, np.ndarray],
    graph_name: str,
) -> Dict[str, Any]:
    """Full in-degree concentration and physical profiling of Top-5% Hubs vs Middle vs Bottom donors."""
    N = adj.shape[0]
    in_deg = adj.sum(axis=0).astype(np.float64)  # (N,)
    tot_edges = float(in_deg.sum())
    order_desc = np.argsort(-in_deg)
    sorted_deg = in_deg[order_desc]

    # Normalized entropy of in-degree distribution
    p = in_deg / max(tot_edges, 1.0)
    p_nz = p[p > 0]
    ent_norm = float(-np.sum(p_nz * np.log(p_nz)) / math.log(N)) if len(p_nz) > 0 else 0.0

    # Cosine similarity of each donor's Z_op to global mean Z_op (centroid proximity!)
    zn = Z_op / np.maximum(np.linalg.norm(Z_op, axis=-1, keepdims=True), 1e-6)
    z_mean = zn.mean(axis=0)
    z_mean_u = z_mean / max(float(np.linalg.norm(z_mean)), 1e-6)
    cos_to_centroid = (zn @ z_mean_u).astype(np.float32)
    z_norm = np.linalg.norm(Z_op, axis=-1).astype(np.float32)

    # Cross-domain incoming edge fraction per donor
    ds_id = bank["ds_id"]
    same_ds_mat = (ds_id[:, None] == ds_id[None, :])
    cross_ds_in = (adj & (~same_ds_mat)).sum(axis=0).astype(np.float64)
    cross_ds_frac = np.where(in_deg > 0, cross_ds_in / np.maximum(in_deg, 1.0), np.nan)

    # Mean U achieved by donor j on cross-dataset vs same-dataset queries
    off = ~np.eye(N, dtype=bool)
    u_same_ds = np.array([float(U[(ds_id == ds_id[j]) & off[:, j], j].mean()) for j in range(N)])
    u_cross_ds = np.array([float(U[(ds_id != ds_id[j]) & off[:, j], j].mean()) for j in range(N)])

    n_top5 = max(1, int(round(0.05 * N)))
    n_top1 = max(1, int(round(0.01 * N)))
    n_top10 = max(1, int(round(0.10 * N)))

    top5_idx = order_desc[:n_top5]
    mid_idx = order_desc[int(0.25 * N) : int(0.75 * N)]
    bot25_idx = order_desc[int(0.75 * N) :]

    def _profile(idxs: np.ndarray) -> Dict[str, Any]:
        c_frac = cross_ds_frac[idxs]
        c_frac = c_frac[np.isfinite(c_frac)]
        st_dist = {
            STAGE_NAMES[s]: round(100.0 * float(np.mean(bank["cur_stage"][idxs] == s)), 1)
            for s in range(len(STAGE_NAMES))
        }
        ds_dist = {
            DATASET_NAMES[d]: round(100.0 * float(np.mean(ds_id[idxs] == d)), 1)
            for d in range(3)
        }
        return {
            "n_donors": int(len(idxs)),
            "mean_in_degree": round(float(in_deg[idxs].mean()), 2),
            "cur_speed_mean": round(float(bank["cur_speed"][idxs].mean()), 4),
            "cur_speed_median": round(float(np.median(bank["cur_speed"][idxs])), 4),
            "fut_speed_mean": round(float(bank["fut_speed"][idxs].mean()), 4),
            "static_ratio_pct": round(100.0 * float(bank["cur_is_static"][idxs].mean()), 2),
            "fut_static_ratio_pct": round(100.0 * float(bank["fut_is_static"][idxs].mean()), 2),
            "stage_changed_pct": round(100.0 * float(np.mean(bank["cur_stage"][idxs] != bank["fut_stage"][idxs])), 2),
            "obj_moved_pct": round(100.0 * float(bank["cur_obj_moved"][idxs].mean()), 2),
            "grip_open_pct": round(100.0 * float(bank["cur_grip_bin"][idxs].mean()), 2),
            "dz0_mag_mean": round(float(dz0_mag[idxs].mean()), 4),
            "L_null_mean": round(float(L_null[idxs].mean()), 4),
            "z_norm_mean": round(float(z_norm[idxs].mean()), 4),
            "cos_to_centroid_mean": round(float(cos_to_centroid[idxs].mean()), 4),
            "cross_ds_incoming_edge_pct": round(100.0 * float(c_frac.mean()), 2) if len(c_frac) > 0 else float("nan"),
            "mean_U_on_same_ds_queries": round(float(u_same_ds[idxs].mean()), 5),
            "mean_U_on_cross_ds_queries": round(float(u_cross_ds[idxs].mean()), 5),
            "stage_distribution_pct": st_dist,
            "dataset_distribution_pct": ds_dist,
        }

    # Lorenz curve points (10 deciles + top 1%, 5%)
    cum_share = np.cumsum(sorted_deg) / max(tot_edges, 1.0)
    lorenz = {
        "top_1pct_share": round(100.0 * float(cum_share[n_top1 - 1]), 2),
        "top_5pct_share": round(100.0 * float(cum_share[n_top5 - 1]), 2),
        "top_10pct_share": round(100.0 * float(cum_share[n_top10 - 1]), 2),
        "top_20pct_share": round(100.0 * float(cum_share[int(0.20 * N) - 1]), 2),
        "top_50pct_share": round(100.0 * float(cum_share[int(0.50 * N) - 1]), 2),
    }

    return {
        "graph": graph_name,
        "total_edges": int(tot_edges),
        "gini": round(_gini(in_deg), 4),
        "norm_entropy": round(ent_norm, 4),
        "max_in_degree": int(sorted_deg[0]),
        "p95_in_degree": round(float(np.percentile(in_deg, 95)), 1),
        "median_in_degree": round(float(np.median(in_deg)), 1),
        "zero_in_degree_pct": round(100.0 * float(np.mean(in_deg == 0)), 2),
        "concentration": lorenz,
        "in_degree_sorted_top20": [int(x) for x in sorted_deg[:20]],
        "top5_hub_indices": [int(x) for x in top5_idx[:15]],
        "profiles": {
            "top5_hubs": _profile(top5_idx),
            "mid_25_75": _profile(mid_idx),
            "bot25_donors": _profile(bot25_idx),
        },
    }


def _extract_case_studies(
    mk: str,
    U: np.ndarray,
    S: np.ndarray,
    W16: np.ndarray,
    C: np.ndarray,
    L_null: np.ndarray,
    q_rank: np.ndarray,
    E_hi: np.ndarray,
    feats: Dict[str, np.ndarray],
    bank: Dict[str, np.ndarray],
    meta_samples: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract concrete, interpretable exemplar cases:
      1. Correct High-Utility Cross-Scene / Cross-Dataset Edges
      2. Spurious / Error High-Utility Edges (high U & Router despite different current behavior!)
      3. Strictly One-Way High-Utility Edges (U(i<-j) >> 0 while U(j<-i) << 0)
    """
    N = U.shape[0]
    off = ~np.eye(N, dtype=bool)
    in_deg_u = E_hi.sum(axis=0)

    def _describe(i: int, j: int, note: str) -> Dict[str, Any]:
        si = meta_samples[i]
        sj = meta_samples[j]
        return {
            "note": note,
            "query": {
                "idx": int(i),
                "dataset": si["dataset"],
                "task": si["task_name"],
                "scene": si["scene_name"],
                "ep": si["ep_str"],
                "frames": f"[{si['start_frame']}, {si['start_frame']+16}) -> [{si['start_frame']+16}, {si['start_frame']+32})",
                "cur_stage": STAGE_NAMES[int(bank["cur_stage"][i])],
                "fut_stage": STAGE_NAMES[int(bank["fut_stage"][i])],
                "grip_open": int(bank["cur_grip_bin"][i]),
                "cur_speed": round(float(bank["cur_speed"][i]), 3),
                "cur_dpos": [round(float(x), 3) for x in bank["cur_dpos_net"][i]],
                "fut_dpos": [round(float(x), 3) for x in bank["fut_dpos_net"][i]],
                "L_null": round(float(L_null[i]), 4),
            },
            "donor": {
                "idx": int(j),
                "dataset": sj["dataset"],
                "task": sj["task_name"],
                "scene": sj["scene_name"],
                "ep": sj["ep_str"],
                "frames": f"[{sj['start_frame']}, {sj['start_frame']+16}) -> [{sj['start_frame']+16}, {sj['start_frame']+32})",
                "cur_stage": STAGE_NAMES[int(bank["cur_stage"][j])],
                "fut_stage": STAGE_NAMES[int(bank["fut_stage"][j])],
                "grip_open": int(bank["cur_grip_bin"][j]),
                "cur_speed": round(float(bank["cur_speed"][j]), 3),
                "cur_dpos": [round(float(x), 3) for x in bank["cur_dpos_net"][j]],
                "fut_dpos": [round(float(x), 3) for x in bank["fut_dpos_net"][j]],
                "L_null": round(float(L_null[j]), 4),
                "donor_in_deg_Ehi": int(in_deg_u[j]),
            },
            "edge_scores": {
                "U_i_from_j": round(float(U[i, j]), 5),
                "U_j_from_i": round(float(U[j, i]), 5),
                "q_rank_ij": round(float(q_rank[i, j]), 4),
                "q_rank_ji": round(float(q_rank[j, i]), 4),
                "S_ij": round(float(S[i, j]), 3),
                "W_topk16_ij": round(float(W16[i, j]), 4),
                "C_raw_ij": round(float(C[i, j]), 4),
            },
            "physical_and_visual": {
                "cur_traj_cos": round(float(feats["cur_traj_cos"][i, j]), 4),
                "cur_dir_cos": round(float(feats["cur_dir_cos"][i, j]), 4),
                "fut_traj_cos": round(float(feats["fut_traj_cos"][i, j]), 4),
                "fut_dir_cos": round(float(feats["fut_dir_cos"][i, j]), 4),
                "anchor_dz_cos": round(float(feats["anchor_dz_cos"][i, j]), 4),
                "vis_ext_cos": round(float(feats["vis_ext_cos"][i, j]), 4),
                "vis_wrist_cos": round(float(feats["vis_wrist_cos"][i, j]), 4),
                "vis_both_cos": round(float(feats["vis_both_cos"][i, j]), 4),
                "same_dataset": bool(feats["same_dataset"][i, j] > 0.5),
                "same_scene": bool(feats["same_scene"][i, j] > 0.5),
            },
        }

    # 1. Correct High-Utility Cross-Scene / Cross-Dataset Edges
    cand_correct = (
        E_hi
        & (W16 > 0.02)
        & (feats["same_scene"] < 0.5)
        & (feats["same_stage"] > 0.5)
        & (feats["same_grip_bin"] > 0.5)
        & (feats["cur_traj_cos"] > 0.65)
        & (feats["fut_traj_cos"] > 0.40)
        & (bank["cur_is_static"][:, None] == 0)
        & (bank["cur_is_static"][None, :] == 0)
    )
    ci, cj = np.nonzero(cand_correct)
    # Pick diverse queries (prefer both within-ds cross-scene and cross-dataset!)
    correct_cases: List[Dict[str, Any]] = []
    used_q = set()
    if len(ci) > 0:
        # Sort by U[i, j] + 0.1 * (1 - same_dataset)
        scores = U[ci, cj] + 0.08 * (1.0 - feats["same_dataset"][ci, cj])
        for idx_k in np.argsort(-scores):
            i, j = int(ci[idx_k]), int(cj[idx_k])
            if i in used_q:
                continue
            tag = "cross_dataset_correct" if feats["same_dataset"][i, j] < 0.5 else "cross_scene_correct"
            correct_cases.append(_describe(i, j, tag))
            used_q.add(i)
            if len(correct_cases) >= 6:
                break

    # 2. Spurious / Error High-Utility Edges (high U & routed by W16, yet WRONG current behavior!)
    cand_err = (
        E_hi
        & (W16 > 0.02)
        & (feats["same_stage"] < 0.5)
        & (feats["cur_traj_cos"] < 0.05)
        & (bank["cur_is_static"][:, None] == 0)
    )
    ei, ej = np.nonzero(cand_err)
    error_cases: List[Dict[str, Any]] = []
    used_q = set()
    if len(ei) > 0:
        # Categorize error mechanism: same-scene visual shortcut vs hub/anchor-only vs future-only
        scores = U[ei, ej]
        for idx_k in np.argsort(-scores):
            i, j = int(ei[idx_k]), int(ej[idx_k])
            if i in used_q:
                continue
            if feats["same_scene"][i, j] > 0.5 or feats["vis_both_cos"][i, j] > 0.85:
                tag = "spurious_visual_scene_shortcut"
            elif feats["fut_traj_cos"][i, j] > 0.40 or feats["same_fut_stage"][i, j] > 0.5:
                tag = "spurious_future_compatible_cur_mismatch"
            elif in_deg_u[j] >= np.percentile(in_deg_u, 95):
                tag = "spurious_high_indegree_hub"
            else:
                tag = "spurious_anchor_only_cur_mismatch"
            error_cases.append(_describe(i, j, tag))
            used_q.add(i)
            if len(error_cases) >= 6:
                break

    # 3. Strictly One-Way High-Utility Edges (U(i<-j) high & top-5%, while U(j<-i) <= -0.02 & bottom 30%)
    cand_1way = (
        E_hi
        & (q_rank >= 0.95)
        & (U >= 0.08)
        & (U.T <= -0.02)
        & (q_rank.T <= 0.30)
        & (W16 > 0.02)
    )
    oi, oj = np.nonzero(cand_1way)
    oneway_cases: List[Dict[str, Any]] = []
    used_q = set()
    if len(oi) > 0:
        asym_gap = U[oi, oj] - U[oj, oi]
        for idx_k in np.argsort(-asym_gap):
            i, j = int(oi[idx_k]), int(oj[idx_k])
            if i in used_q:
                continue
            tag = "strict_oneway_hub_donor" if in_deg_u[j] >= np.percentile(in_deg_u, 90) else "strict_oneway_asymmetric_context"
            oneway_cases.append(_describe(i, j, tag))
            used_q.add(i)
            if len(oneway_cases) >= 6:
                break

    return {
        "model_key": mk,
        "correct_high_utility": correct_cases,
        "spurious_high_utility": error_cases,
        "strictly_oneway_utility": oneway_cases,
    }


def _effective_rank_and_aniso(Z: np.ndarray) -> Tuple[float, float]:
    zc = Z.astype(np.float64) - Z.astype(np.float64).mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(float(len(Z) - 1), 1.0)
    ev = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    tot = max(float(ev.sum()), 1e-12)
    p = np.maximum(ev / tot, 1e-12)
    erank = float(np.exp(-np.sum(p * np.log(p))))
    zn = Z / np.maximum(np.linalg.norm(Z, axis=-1, keepdims=True), 1e-6)
    N = len(Z)
    aniso = float((np.sum(zn.mean(axis=0) ** 2) * N - 1.0) / max(N - 1, 1))
    return erank, aniso


def run_exp_c() -> None:
    ensure_audit_dirs()
    t0 = time.monotonic()
    print("[Exp C] Loading audit bank, anchor targets, and pairwise features...", flush=True)
    bank = dict(np.load(AUDIT_BANK_NPZ, allow_pickle=False))
    anc = np.load(DATA_DIR / "anchor_dz0_1536.npz", allow_pickle=False)
    dz0_mag = anc["dz0_mag"]
    meta = json.loads(AUDIT_META_JSON.read_text())
    meta_samples = meta["samples"]
    feats, _ = build_pairwise_feature_dict()

    N = len(bank["ds_id"])
    off = ~np.eye(N, dtype=bool)
    xscene = off & (feats["same_scene"] < 0.5)
    xds = off & (feats["same_dataset"] < 0.5)
    within_ds = off & (feats["same_dataset"] > 0.5)

    # Composite physical current behavior match boolean matrix for bootstrap tests
    phys_cur_mat = (
        (feats["same_stage"] > 0.5)
        & (feats["same_grip_bin"] > 0.5)
        & (feats["cur_traj_cos"] > 0.35)
    )
    phys_fut_mat = (feats["same_fut_stage"] > 0.5) & (feats["fut_traj_cos"] > 0.35)

    results: Dict[str, Any] = {"n_samples": N, "models": {}}
    all_case_studies: Dict[str, Any] = {}

    for mk in MODEL_ORDER:
        tm = time.monotonic()
        print(f"\n[Exp C] === Auditing {mk} ({MODEL_SPECS[mk]['label']}) ===", flush=True)
        d = np.load(MODELS_DATA_DIR / mk / "matrices_1536.npz", allow_pickle=False)
        Z_op = d["Z_op"]
        U = d["U_mat"]
        S = d["S_scaled"]
        W16 = d["W_topk16"]
        C = d["C_raw"]
        L_null = d["L_null"]

        erank, aniso = _effective_rank_and_aniso(Z_op)
        q_rank = _row_percentile_rank(U)

        # Strict high-confidence edge: Query top-15% (q >= 0.85) AND margin >= max(0.02, 0.03 * L_null)
        margin_i = np.maximum(0.02, 0.03 * L_null)[:, None]
        E_hi = off & (q_rank >= 0.85) & (U >= margin_i)
        E_mut = E_hi & E_hi.T
        E_oneway = E_hi & (~E_hi.T)
        E_strict_oneway = E_hi & (U.T <= 0.0)
        E_low = off & (q_rank <= 0.35) & (q_rank.T <= 0.35)
        E_unc = off & (~E_mut) & (~E_oneway) & (~E_low)

        # Exact E37 training Metric positive mask: q >= 0.80 & U > 0 bidirectional
        E_train_hi = off & (q_rank >= 0.80) & (U > 0.0)
        E_train_mut = E_train_hi & E_train_hi.T

        # Matched-density baselines & Top-16 graphs
        n_mut = int(E_mut.sum())
        E_vis_matched = _global_topm_mask(feats["vis_both_cos"], n_mut)
        E_vis_ext_matched = _global_topm_mask(feats["vis_ext_cos"], n_mut)
        E_cos_matched = _global_topm_mask(C, n_mut)
        E_router16 = (W16 > 1e-6) & off
        E_cos16 = _topk_mask(C, 16)
        E_u16 = _topk_mask(U, 16)

        # 1. Edge-category purity across All, Cross-Scene, Cross-Dataset, and Within-Dataset scopes
        edge_sets = {
            "Mutual_HighU": E_mut,
            "OneWay_HighU": E_oneway,
            "Strict_OneWay_Uji_le0": E_strict_oneway,
            "Low_U": E_low,
            "Uncertain": E_unc,
            "E37_Train_MutualPos_q80": E_train_mut,
            "Router_Top16": E_router16,
            "RawCos_Top16": E_cos16,
            "Utility_Top16": E_u16,
            "VisualBoth_Matched": E_vis_matched,
            "VisualExt_Matched": E_vis_ext_matched,
            "RawCos_Matched": E_cos_matched,
            "Random_CrossEp": off,
        }
        purity_by_scope: Dict[str, Dict[str, Any]] = {}
        for sname, smask in [("all", None), ("cross_scene", xscene), ("cross_dataset", xds), ("within_dataset", within_ds)]:
            purity_by_scope[sname] = {
                ek: _edge_purity_stats(em, feats, bank, U, S, C, sub_mask=smask)
                for ek, em in edge_sets.items()
            }

        # Paired query-clustered bootstrap tests: Mutual vs OneWay / Visual / Random / RawCos
        boot_tests = {
            "Mutual_vs_OneWay_cur_match": _query_clustered_purity_diff(E_mut, E_oneway, phys_cur_mat),
            "Mutual_vs_OneWay_fut_match": _query_clustered_purity_diff(E_mut, E_oneway, phys_fut_mat),
            "Mutual_vs_VisualBoth_cur_match": _query_clustered_purity_diff(E_mut, E_vis_matched, phys_cur_mat),
            "Mutual_vs_Random_cur_match": _query_clustered_purity_diff(E_mut, off, phys_cur_mat),
            "Mutual_vs_OneWay_xscene_cur": _query_clustered_purity_diff(E_mut & xscene, E_oneway & xscene, phys_cur_mat),
            "Mutual_vs_OneWay_xds_cur": _query_clustered_purity_diff(E_mut & xds, E_oneway & xds, phys_cur_mat),
            "Mutual_vs_RawCos_matched_cur": _query_clustered_purity_diff(E_mut, E_cos_matched, phys_cur_mat),
        }

        # 2. Margin & Quantile Sensitivity Sweep for Mutual Edges
        margin_sweep: Dict[str, Any] = {}
        for tag, q_th, abs_m, rel_m in [
            ("q80_u_gt_0", 0.80, 0.00, 0.00),
            ("q85_m02_r03", 0.85, 0.02, 0.03),
            ("q90_m04_r05", 0.90, 0.04, 0.05),
            ("q95_m06_r08", 0.95, 0.06, 0.08),
        ]:
            m_th = np.maximum(abs_m, rel_m * L_null)[:, None]
            eh = off & (q_rank >= q_th) & (U > m_th if abs_m == 0.0 else U >= m_th)
            em = eh & eh.T
            in_d = em.sum(axis=0)
            st = _edge_purity_stats(em, feats, bank, U, S, C)
            st["hub_gini"] = round(_gini(in_d), 4)
            st["recip_rate_pct"] = round(100.0 * float(em.sum()) / max(float(eh.sum()), 1.0), 2)
            margin_sweep[tag] = st

        # 3. High In-Degree Hub Audit across 4 graphs
        hub_audits = {
            "Utility_Ehi": _hub_audit_for_graph(E_hi, U, Z_op, L_null, dz0_mag, bank, "Utility_Ehi"),
            "Mutual_HighU": _hub_audit_for_graph(E_mut, U, Z_op, L_null, dz0_mag, bank, "Mutual_HighU"),
            "Router_Top16": _hub_audit_for_graph(E_router16, U, Z_op, L_null, dz0_mag, bank, "Router_Top16"),
            "RawCos_Top16": _hub_audit_for_graph(E_cos16, U, Z_op, L_null, dz0_mag, bank, "RawCos_Top16"),
        }

        # 4. Reuse Graph vs Raw Cosine Graph Structural & Behavioral Comparison
        def _jaccard_and_overlap(A: np.ndarray, B: np.ndarray) -> Dict[str, float]:
            inter = (A & B).sum(axis=1).astype(np.float64)
            union = (A | B).sum(axis=1).astype(np.float64)
            jacc = inter / np.maximum(union, 1.0)
            ov = inter / np.maximum(A.sum(axis=1).astype(np.float64), 1.0)
            return {
                "jaccard_mean": round(float(jacc.mean()), 4),
                "overlap_recall_pct": round(100.0 * float(ov.mean()), 2),
            }

        def _asym_index(M: np.ndarray) -> float:
            Mo = M.copy(); np.fill_diagonal(Mo, 0.0)
            return round(float(np.linalg.norm(Mo - Mo.T) / max(np.linalg.norm(Mo), 1e-8)), 4)

        both_r_c = E_router16 & E_cos16
        only_r = E_router16 & (~E_cos16)
        only_c = E_cos16 & (~E_router16)

        reuse_vs_cosine = {
            "effective_rank": round(erank, 2),
            "anisotropy_raw": round(aniso, 5),
            "top16_overlap_Router_vs_RawCos": _jaccard_and_overlap(E_router16, E_cos16),
            "top16_overlap_Utility_vs_RawCos": _jaccard_and_overlap(E_u16, E_cos16),
            "top16_overlap_Router_vs_Utility": _jaccard_and_overlap(E_router16, E_u16),
            "reciprocity_Ehi_pct": round(100.0 * float(E_mut.sum()) / max(float(E_hi.sum()), 1.0), 2),
            "reciprocity_Router16_pct": round(100.0 * float((E_router16 & E_router16.T).sum()) / max(float(E_router16.sum()), 1.0), 2),
            "reciprocity_RawCos16_pct": round(100.0 * float((E_cos16 & E_cos16.T).sum()) / max(float(E_cos16.sum()), 1.0), 2),
            "asymmetry_fro_U": _asym_index(U),
            "asymmetry_fro_S": _asym_index(S),
            "asymmetry_fro_W16": _asym_index(W16),
            "asymmetry_fro_C": _asym_index(C),
            "edge_partition_Router_vs_RawCos": {
                "both_Router_and_RawCos": _edge_purity_stats(both_r_c, feats, bank, U, S, C),
                "only_Router_not_RawCos": _edge_purity_stats(only_r, feats, bank, U, S, C),
                "only_RawCos_not_Router": _edge_purity_stats(only_c, feats, bank, U, S, C),
            },
        }

        # 5. Extract Case Studies
        all_case_studies[mk] = _extract_case_studies(
            mk, U, S, W16, C, L_null, q_rank, E_hi, feats, bank, meta_samples
        )

        results["models"][mk] = {
            "label": MODEL_SPECS[mk]["label"],
            "effective_rank": round(erank, 2),
            "anisotropy_raw": round(aniso, 5),
            "purity_by_scope": purity_by_scope,
            "bootstrap_comparisons": boot_tests,
            "margin_sensitivity_sweep": margin_sweep,
            "hub_audits": hub_audits,
            "reuse_vs_cosine_graph": reuse_vs_cosine,
        }

        # Print concise headline
        pa = purity_by_scope["all"]
        px = purity_by_scope["cross_scene"]
        hu = hub_audits["Utility_Ehi"]
        hr = hub_audits["Router_Top16"]
        hc = hub_audits["RawCos_Top16"]
        print(
            f"  [{mk}] {time.monotonic()-tm:.1f}s | eRank={erank:.1f} Aniso={aniso:.4f} | "
            f"Recip(Ehi)={reuse_vs_cosine['reciprocity_Ehi_pct']:.1f}% | "
            f"Jacc16(R,C)={reuse_vs_cosine['top16_overlap_Router_vs_RawCos']['jaccard_mean']:.3f}",
            flush=True,
        )
        print(
            f"    CurMatch(all): Mut={pa['Mutual_HighU']['phys_cur_match_pct']:.1f}% "
            f"1Way={pa['OneWay_HighU']['phys_cur_match_pct']:.1f}% "
            f"R16={pa['Router_Top16']['phys_cur_match_pct']:.1f}% "
            f"C16={pa['RawCos_Top16']['phys_cur_match_pct']:.1f}% "
            f"Vis={pa['VisualBoth_Matched']['phys_cur_match_pct']:.1f}% "
            f"Rand={pa['Random_CrossEp']['phys_cur_match_pct']:.1f}%",
            flush=True,
        )
        print(
            f"    CurMatch(xSc): Mut={px['Mutual_HighU']['phys_cur_match_pct']:.1f}% "
            f"1Way={px['OneWay_HighU']['phys_cur_match_pct']:.1f}% "
            f"C16={px['RawCos_Top16']['phys_cur_match_pct']:.1f}% "
            f"SameDS(Mut={pa['Mutual_HighU']['same_dataset_pct']:.1f}%, C16={pa['RawCos_Top16']['same_dataset_pct']:.1f}%)",
            flush=True,
        )
        print(
            f"    Hubs Gini: U={hu['gini']:.3f}(top5%={hu['concentration']['top_5pct_share']:.1f}%, static={hu['profiles']['top5_hubs']['static_ratio_pct']:.1f}%) "
            f"R16={hr['gini']:.3f}(top5%={hr['concentration']['top_5pct_share']:.1f}%) "
            f"C16={hc['gini']:.3f}(top5%={hc['concentration']['top_5pct_share']:.1f}%)",
            flush=True,
        )

    out_c = RESULTS_DIR / "exp_c_mutual_hub.json"
    out_cases = RESULTS_DIR / "exp_c_case_studies.json"
    atomic_write_json(results, out_c)
    atomic_write_json(all_case_studies, out_cases)
    print(f"\n[Exp C ALL DONE] {time.monotonic()-t0:.1f}s -> {out_c} & {out_cases}", flush=True)


if __name__ == "__main__":
    run_exp_c()
