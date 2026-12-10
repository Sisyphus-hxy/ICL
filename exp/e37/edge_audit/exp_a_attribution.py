#!/usr/bin/env python3
"""Experiment A: Edge Semantic Attribution for E37 Reuse Graph Audit.

Computes for all 4 frozen models (`0x`, `M10`, `M20`, `M50`) and edge matrices
(`C_raw` [Encoder], `S_scaled` [Router], `U_mat` [Utility], `W_dense` / `W_topk16`):
  1. Query-wise Spearman rank correlation (+ 95% bootstrap CI) across all 6 factor groups,
     3 macro groups, and key individual physical/visual/anchor features — broken down by
     All Pairs, Within-Dataset Pairs, and Cross-Dataset Pairs.
  2. Query-wise Partial Spearman correlations (exact rank-residualized within each query):
     each of the 6 factors controlling for the other 5 (both WITH and WITHOUT F5 Anchor),
     and 3-way Current / Future / Visual partial correlations.
  3. 5-Fold Query-Grouped Cross-Validated Variance Decomposition (strictly separating
     Unique vs Shared variance via Ridge CV R² — never summing correlated R²!):
       - 6-Factor Unique & Shared Decomposition (with F5 Anchor)
       - 5-Factor Observable Unique & Shared Decomposition (without F5 Anchor)
       - Exact 7-piece 3-Way Venn Partitioning for Current / Future / Visual
         (All Pairs, Within-Dataset, Cross-Dataset, and Current / Future+Anchor / Visual)
  4. Top-16 `W_topk16` Weighted Factor Enrichment & Encoder-Router-Utility Alignment.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37.edge_audit import (
    AUDIT_BANK_NPZ,
    MODEL_ORDER,
    MODEL_SPECS,
    MODELS_DATA_DIR,
    RESULTS_DIR,
    ensure_audit_dirs,
)
from e37.edge_audit.pairwise_features import (
    FACTOR_GROUPS,
    FACTOR_ORDER,
    MACRO_GROUPS_PHYS,
    MACRO_GROUPS_WITH_ANCHOR,
    build_pairwise_feature_dict,
)


def _row_ranks_torch(x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Compute standardized within-row average-tie-free (perturbed tie-breaking or exact) ranks
    over `valid_mask` (N, N). For binary/discrete ties, uses average-rank tie handling via
    forward+reverse argsort midpoint (exact average rank for 2-level ties and near-exact for multi-ties!)."""
    # Exact average rank using sort + reverse sort trick:
    # Let x_masked have -inf on invalid; actually sorting both ascending and reverse-index ascending
    # gives exact average rank for ANY number of ties!
    N, M = x.shape
    dev = x.device
    # Fill invalid with +inf so they go to end in ascending sort
    x_asc = torch.where(valid_mask, x, torch.full_like(x, float("inf")))
    order_fwd = torch.argsort(x_asc, dim=1, descending=False, stable=True)
    # Reverse column order to break ties in opposite direction -> exact midpoint = average rank!
    x_rev = torch.flip(x_asc, dims=[1])
    order_rev_flipped = torch.argsort(x_rev, dim=1, descending=False, stable=True)
    order_rev = (M - 1) - order_rev_flipped

    ar = torch.arange(M, device=dev, dtype=torch.float32).unsqueeze(0).expand(N, M)
    r_fwd = torch.empty((N, M), device=dev, dtype=torch.float32)
    r_rev = torch.empty((N, M), device=dev, dtype=torch.float32)
    r_fwd.scatter_(1, order_fwd, ar)
    r_rev.scatter_(1, order_rev, ar)
    ranks = 0.5 * (r_fwd + r_rev)

    # Standardize to zero mean, unit std over valid entries per row
    vm_f = valid_mask.float()
    cnt = vm_f.sum(dim=1, keepdim=True).clamp_min(2.0)
    mu = (ranks * vm_f).sum(dim=1, keepdim=True) / cnt
    diff = (ranks - mu) * vm_f
    sd = torch.sqrt((diff * diff).sum(dim=1, keepdim=True) / cnt).clamp_min(1e-6)
    return diff / sd


def _bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = v[idx].mean(axis=1)
    return {
        "mean": round(float(v.mean()), 5),
        "std": round(float(v.std()), 5),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
        "n": int(len(v)),
    }


def _querywise_spearman_batch(
    Y_rank: torch.Tensor,
    X_ranks: Dict[str, torch.Tensor],
    valid_mask: torch.Tensor,
) -> Dict[str, Dict[str, float]]:
    """Compute query-wise Spearman correlation (dot product of standardized ranks / count)."""
    vm_f = valid_mask.float()
    cnt = vm_f.sum(dim=1).clamp_min(2.0)  # (N,)
    out: Dict[str, Dict[str, float]] = {}
    for k, Xr in X_ranks.items():
        # Check non-constant rows in Xr
        x_var = (Xr * Xr * vm_f).sum(dim=1)
        rho = ((Y_rank * Xr * vm_f).sum(dim=1) / cnt).cpu().numpy()
        rho[x_var.cpu().numpy() < 1e-3] = np.nan
        out[k] = _bootstrap_mean_ci(rho, n_boot=1000, seed=42)
    return out


def _querywise_partial_spearman(
    Y_rank: torch.Tensor,
    X_target_rank: torch.Tensor,
    Z_ctrl_ranks: List[torch.Tensor],
    valid_mask: torch.Tensor,
    ridge_alpha: float = 1e-2,
) -> Dict[str, float]:
    """Exact within-query rank-residualized partial Spearman r(Y, X | Z_1..Z_p).

    For each query i, projects out the linear span of ranked control features Z from both
    rank(Y_i) and rank(X_i) via batched ridge-stabilized OLS on GPU, then computes the
    Pearson correlation of the residuals.
    """
    N, M = Y_rank.shape
    p = len(Z_ctrl_ranks)
    vm_f = valid_mask.float()  # (N, M)
    if p == 0:
        cnt = vm_f.sum(dim=1).clamp_min(2.0)
        rho = ((Y_rank * X_target_rank * vm_f).sum(dim=1) / cnt).cpu().numpy()
        return _bootstrap_mean_ci(rho)

    # Stack Z: (N, M, p), masked to 0 outside valid_mask
    Z = torch.stack(Z_ctrl_ranks, dim=-1) * vm_f.unsqueeze(-1)  # (N, M, p)
    y = (Y_rank * vm_f).unsqueeze(-1)  # (N, M, 1)
    x = (X_target_rank * vm_f).unsqueeze(-1)  # (N, M, 1)
    rhs = torch.cat([y, x], dim=-1)  # (N, M, 2)

    # Batched normal equations: (Z^T Z + alpha I) B = Z^T [y, x]
    ZTZ = torch.bmm(Z.transpose(1, 2), Z)  # (N, p, p)
    eye_p = torch.eye(p, device=Y_rank.device, dtype=torch.float32).unsqueeze(0)
    # Scale ridge proportional to valid count for scale invariance
    cnt = vm_f.sum(dim=1).clamp_min(2.0)
    reg = (ridge_alpha * cnt).view(N, 1, 1) * eye_p
    ZTrhs = torch.bmm(Z.transpose(1, 2), rhs)  # (N, p, 2)
    B = torch.linalg.solve(ZTZ + reg, ZTrhs)  # (N, p, 2)

    pred = torch.bmm(Z, B)  # (N, M, 2)
    res_y = (y[:, :, 0] - pred[:, :, 0]) * vm_f
    res_x = (x[:, :, 0] - pred[:, :, 1]) * vm_f

    # Correlation of residuals per query
    num = (res_y * res_x).sum(dim=1)
    den_y = (res_y * res_y).sum(dim=1).sqrt()
    den_x = (res_x * res_x).sum(dim=1).sqrt()
    den = (den_y * den_x)
    r = torch.where(den > 1e-4, num / den.clamp_min(1e-6), torch.full_like(num, float("nan")))
    return _bootstrap_mean_ci(r.cpu().numpy(), n_boot=1000, seed=42)


def _standardize_within_query(Y: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Zero-mean, unit-std standardization per query row over `valid_mask`."""
    vm_f = valid_mask.float()
    cnt = vm_f.sum(dim=1, keepdim=True).clamp_min(2.0)
    mu = (Y * vm_f).sum(dim=1, keepdim=True) / cnt
    diff = (Y - mu) * vm_f
    sd = torch.sqrt((diff * diff).sum(dim=1, keepdim=True) / cnt).clamp_min(1e-6)
    return diff / sd


def _cv_ridge_r2(
    X_all: torch.Tensor,
    y_all: torch.Tensor,
    fold_ids_edge: torch.Tensor,
    col_indices: Sequence[int],
    n_folds: int = 5,
    alpha: float = 10.0,
) -> float:
    """Exact 5-fold Query-Grouped Cross-Validated R² using GPU Ridge normal equations."""
    if len(col_indices) == 0:
        return 0.0
    cols = torch.tensor(list(col_indices), device=X_all.device, dtype=torch.long)
    X = X_all[:, cols]  # (E, p)
    p = X.shape[1]
    eye_p = torch.eye(p, device=X.device, dtype=torch.float64)

    # Precompute per-fold sufficient statistics (X_f^T X_f, X_f^T y_f) -> 5x faster!
    xtx_folds = []
    xty_folds = []
    for f in range(n_folds):
        m = fold_ids_edge == f
        Xf = X[m].double()
        yf = y_all[m].double()
        xtx_folds.append(Xf.T @ Xf)
        xty_folds.append(Xf.T @ yf)

    xtx_tot = sum(xtx_folds)
    xty_tot = sum(xty_folds)

    ss_res = 0.0
    ss_tot = 0.0
    for f in range(n_folds):
        m = fold_ids_edge == f
        xtx_tr = xtx_tot - xtx_folds[f] + alpha * eye_p
        xty_tr = xty_tot - xty_folds[f]
        w = torch.linalg.solve(xtx_tr, xty_tr)  # (p,)
        pred = X[m].double() @ w
        yt = y_all[m].double()
        ss_res += float(((yt - pred) ** 2).sum().item())
        ss_tot += float(((yt - yt.mean()) ** 2).sum().item())

    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _variance_decomposition_groups(
    X_all: torch.Tensor,
    y_all: torch.Tensor,
    fold_ids_edge: torch.Tensor,
    feat_to_col: Dict[str, int],
    groups: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Compute exact CV R² Unique & Shared Decomposition across arbitrary feature groups.
    Strictly separates `unique_r2 = R2_full - R2_{-g}` and `shared_r2 = R2_marg(g) - unique_r2`."""
    all_cols = sorted({feat_to_col[f] for cols in groups.values() for f in cols})
    r2_full = _cv_ridge_r2(X_all, y_all, fold_ids_edge, all_cols)

    per_group: Dict[str, Dict[str, float]] = {}
    sum_uniq = 0.0
    for gname, flist in groups.items():
        g_cols = [feat_to_col[f] for f in flist]
        other_cols = sorted({feat_to_col[f] for k, cl in groups.items() if k != gname for f in cl})
        r2_marg = _cv_ridge_r2(X_all, y_all, fold_ids_edge, g_cols)
        r2_without = _cv_ridge_r2(X_all, y_all, fold_ids_edge, other_cols)
        uniq = r2_full - r2_without
        shared = r2_marg - uniq
        sum_uniq += uniq
        per_group[gname] = {
            "marginal_r2": round(r2_marg, 5),
            "unique_r2": round(uniq, 5),
            "shared_r2": round(shared, 5),
            "unique_share_of_full_pct": round(100.0 * uniq / max(r2_full, 1e-8), 2),
        }

    total_shared = r2_full - sum_uniq
    return {
        "r2_full": round(r2_full, 5),
        "total_unique_r2": round(sum_uniq, 5),
        "total_shared_r2": round(total_shared, 5),
        "unique_pct_of_full": round(100.0 * sum_uniq / max(r2_full, 1e-8), 2),
        "shared_pct_of_full": round(100.0 * total_shared / max(r2_full, 1e-8), 2),
        "per_group": per_group,
    }


def _venn_3way_decomposition(
    X_all: torch.Tensor,
    y_all: torch.Tensor,
    fold_ids_edge: torch.Tensor,
    feat_to_col: Dict[str, int],
    gA: Tuple[str, List[str]],
    gB: Tuple[str, List[str]],
    gC: Tuple[str, List[str]],
) -> Dict[str, Any]:
    """Exact 7-piece inclusion-exclusion 3-way CV variance partitioning (Commonality Analysis).
    Guarantees: U(A) + U(B) + U(C) + S(AB) + S(AC) + S(BC) + S(ABC) == R²(A ∪ B ∪ C) exactly!"""
    nA, cA = gA[0], [feat_to_col[f] for f in gA[1]]
    nB, cB = gB[0], [feat_to_col[f] for f in gB[1]]
    nC, cC = gC[0], [feat_to_col[f] for f in gC[1]]

    rA = _cv_ridge_r2(X_all, y_all, fold_ids_edge, cA)
    rB = _cv_ridge_r2(X_all, y_all, fold_ids_edge, cB)
    rC = _cv_ridge_r2(X_all, y_all, fold_ids_edge, cC)
    rAB = _cv_ridge_r2(X_all, y_all, fold_ids_edge, sorted(set(cA + cB)))
    rAC = _cv_ridge_r2(X_all, y_all, fold_ids_edge, sorted(set(cA + cC)))
    rBC = _cv_ridge_r2(X_all, y_all, fold_ids_edge, sorted(set(cB + cC)))
    rABC = _cv_ridge_r2(X_all, y_all, fold_ids_edge, sorted(set(cA + cB + cC)))

    uA = rABC - rBC
    uB = rABC - rAC
    uC = rABC - rAB
    sAB = rAC + rBC - rC - rABC
    sAC = rAB + rBC - rB - rABC
    sBC = rAB + rAC - rA - rABC
    sABC = rA + rB + rC - rAB - rAC - rBC + rABC

    # Exact identity check
    assert abs((uA + uB + uC + sAB + sAC + sBC + sABC) - rABC) < 1e-6

    return {
        "labels": [nA, nB, nC],
        "subsets": {
            nA: round(rA, 5),
            nB: round(rB, 5),
            nC: round(rC, 5),
            f"{nA}+{nB}": round(rAB, 5),
            f"{nA}+{nC}": round(rAC, 5),
            f"{nB}+{nC}": round(rBC, 5),
            "Full": round(rABC, 5),
        },
        "partitions": {
            f"unique_{nA}": round(uA, 5),
            f"unique_{nB}": round(uB, 5),
            f"unique_{nC}": round(uC, 5),
            f"shared_{nA}_{nB}_only": round(sAB, 5),
            f"shared_{nA}_{nC}_only": round(sAC, 5),
            f"shared_{nB}_{nC}_only": round(sBC, 5),
            f"shared_{nA}_{nB}_{nC}": round(sABC, 5),
            "total_unique": round(uA + uB + uC, 5),
            "total_shared": round(sAB + sAC + sBC + sABC, 5),
            "r2_full": round(rABC, 5),
        },
    }


def _topk_weight_enrichment(
    W_topk: np.ndarray,
    feats: Dict[str, np.ndarray],
    composites: Dict[str, np.ndarray],
    off_mask: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate exact Top-16 Softmax `W_ij`-weighted mean vs random cross-episode baseline."""
    key_feats = [
        "cur_traj_cos", "cur_dir_cos", "cur_speed_sim",
        "same_grip_bin", "same_grip_phase", "same_obj_moved", "obj_motion_cos",
        "same_stage", "rel_time_sim",
        "fut_traj_cos", "fut_dir_cos", "same_fut_stage", "delta_v_phys_cos",
        "anchor_dz_cos", "anchor_z0_cos",
        "vis_ext_cos", "vis_wrist_cos", "vis_both_cos",
        "same_dataset", "same_cam_setup", "same_scene", "same_task",
    ]
    out: Dict[str, Dict[str, float]] = {}
    for k in key_feats:
        M = feats[k]
        w_vals = (W_topk * M).sum(axis=1)  # (N,) per-query W-weighted mean
        rand_mu = float(M[off_mask].mean())
        rand_sd = max(float(M[off_mask].std()), 1e-6)
        out[k] = {
            "w16_mean": round(float(w_vals.mean()), 5),
            "rand_mean": round(rand_mu, 5),
            "delta": round(float(w_vals.mean() - rand_mu), 5),
            "z_enrichment": round(float((w_vals.mean() - rand_mu) / rand_sd), 4),
        }
    for gname in list(FACTOR_ORDER) + ["Current_all", "Future_all", "Visual_all"]:
        M = composites[gname]
        w_vals = (W_topk * M).sum(axis=1)
        rand_mu = float(M[off_mask].mean())
        rand_sd = max(float(M[off_mask].std()), 1e-6)
        out[f"comp_{gname}"] = {
            "w16_mean": round(float(w_vals.mean()), 5),
            "rand_mean": round(rand_mu, 5),
            "z_enrichment": round(float((w_vals.mean() - rand_mu) / rand_sd), 4),
        }
    return out


def run_exp_a(device: torch.device) -> None:
    ensure_audit_dirs()
    t0 = time.monotonic()
    print(f"[Exp A] Loading audit bank and building pairwise feature matrices on {device}...", flush=True)
    bank = np.load(AUDIT_BANK_NPZ, allow_pickle=False)
    ds_id = bank["ds_id"]
    N = len(ds_id)
    feats, composites = build_pairwise_feature_dict()

    # Masks: All cross-episode, Within-Dataset, Cross-Dataset
    off_np = ~np.eye(N, dtype=bool)
    within_ds_np = off_np & (ds_id[:, None] == ds_id[None, :])
    cross_ds_np = off_np & (ds_id[:, None] != ds_id[None, :])

    masks_t = {
        "all": torch.from_numpy(off_np).to(device),
        "within_ds": torch.from_numpy(within_ds_np).to(device),
        "cross_ds": torch.from_numpy(cross_ds_np).to(device),
    }

    # Stratified 5-fold query IDs (same folds across all models!)
    rng_f = np.random.default_rng(37810)
    query_fold = np.zeros(N, dtype=np.int64)
    for d in range(3):
        idx_d = np.flatnonzero(ds_id == d)
        perm_d = rng_f.permutation(idx_d)
        for rank_i, qi in enumerate(perm_d):
            query_fold[qi] = rank_i % 5

    # Pre-rank all individual features and composites for each scope (`all`, `within_ds`, `cross_ds`)
    spearman_keys = [
        "cur_traj_cos", "cur_dir_cos", "cur_speed_sim", "cur_dz_sim", "cur_rot_cos",
        "same_grip_bin", "same_grip_phase", "grip_cont_sim", "grip_delta_sim",
        "same_obj_moved", "obj_motion_cos", "obj_speed_sim",
        "same_stage", "rel_time_sim",
        "fut_traj_cos", "fut_dir_cos", "fut_speed_sim", "same_fut_stage",
        "same_stage_changed", "fut_grip_cont_sim", "same_fut_grip_bin", "fut_obj_cos", "delta_v_phys_cos",
        "anchor_dz_cos", "anchor_dz_mag_sim", "anchor_z0_cos",
        "vis_ext_cos", "vis_wrist_cos", "vis_both_cos",
        "same_dataset", "same_cam_setup", "same_scene", "same_task",
    ]
    comp_keys = list(FACTOR_ORDER) + ["Current_all", "Future_all", "Visual_all"]

    # Build flat GPU design matrix X_scope for CV variance decomposition
    all_model_feats = sorted({f for fl in FACTOR_GROUPS.values() for f in fl})
    feat_to_col = {f: i for i, f in enumerate(all_model_feats)}

    print("[Exp A] Precomputing ranked matrices and CV design matrices on GPU...", flush=True)
    ranked_feats_by_scope: Dict[str, Dict[str, torch.Tensor]] = {}
    ranked_comps_by_scope: Dict[str, Dict[str, torch.Tensor]] = {}
    cv_data_by_scope: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    for scope, vm in masks_t.items():
        r_f: Dict[str, torch.Tensor] = {}
        for k in spearman_keys:
            r_f[k] = _row_ranks_torch(torch.from_numpy(feats[k]).to(device), vm)
        r_c: Dict[str, torch.Tensor] = {}
        for k in comp_keys:
            r_c[k] = _row_ranks_torch(torch.from_numpy(composites[k]).to(device), vm)
        ranked_feats_by_scope[scope] = r_f
        ranked_comps_by_scope[scope] = r_c

        # Edge indices for CV variance decomposition
        qi_idx, dj_idx = torch.nonzero(vm, as_tuple=True)
        fold_edge = torch.from_numpy(query_fold).to(device)[qi_idx]
        cols_list = []
        for f in all_model_feats:
            # Query-standardize predictors? Standardize globally across valid scope edges!
            v = torch.from_numpy(feats[f]).to(device)[qi_idx, dj_idx]
            mu = v.mean()
            sd = v.std().clamp_min(1e-6)
            cols_list.append((v - mu) / sd)
        X_edge = torch.stack(cols_list, dim=-1)  # (E, P)
        cv_data_by_scope[scope] = (X_edge, fold_edge, (qi_idx, dj_idx))

    # For within-dataset and cross-dataset CV, exclude constant indicators (e.g. same_dataset)
    # Note: Ridge handles constant 0 columns automatically without issue!

    results: Dict[str, Any] = {
        "n_samples": N,
        "factor_groups": FACTOR_GROUPS,
        "macro_groups_phys": MACRO_GROUPS_PHYS,
        "macro_groups_with_anchor": MACRO_GROUPS_WITH_ANCHOR,
        "models": {},
    }

    for mk in MODEL_ORDER:
        tm = time.monotonic()
        print(f"\n[Exp A] === Analyzing {mk} ({MODEL_SPECS[mk]['label']}) ===", flush=True)
        mp = MODELS_DATA_DIR / mk / "matrices_1536.npz"
        d = np.load(mp, allow_pickle=False)
        targets_np = {
            "C_raw": d["C_raw"],
            "S_scaled": d["S_scaled"],
            "U_mat": d["U_mat"],
            "W_dense": d["W_dense"],
        }
        W_topk16 = d["W_topk16"]

        # Cross-target query-wise Spearman alignment (C vs S, S vs U, C vs U, U vs U^T)
        vm_all = masks_t["all"]
        r_C = _row_ranks_torch(torch.from_numpy(d["C_raw"]).to(device), vm_all)
        r_S = _row_ranks_torch(torch.from_numpy(d["S_scaled"]).to(device), vm_all)
        r_U = _row_ranks_torch(torch.from_numpy(d["U_mat"]).to(device), vm_all)
        r_UT = _row_ranks_torch(torch.from_numpy(d["U_mat"].T.copy()).to(device), vm_all)
        r_ST = _row_ranks_torch(torch.from_numpy(d["S_scaled"].T.copy()).to(device), vm_all)
        r_Usym = _row_ranks_torch(torch.from_numpy(0.5 * (d["U_mat"] + d["U_mat"].T)).to(device), vm_all)

        cnt_all = vm_all.float().sum(dim=1)
        def _pair_rho(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
            v = ((a * b * vm_all.float()).sum(dim=1) / cnt_all).cpu().numpy()
            return _bootstrap_mean_ci(v, n_boot=1000, seed=42)

        cross_target = {
            "C_vs_S": _pair_rho(r_C, r_S),
            "S_vs_U": _pair_rho(r_S, r_U),
            "C_vs_U": _pair_rho(r_C, r_U),
            "C_vs_Usym": _pair_rho(r_C, r_Usym),
            "S_vs_Usym": _pair_rho(r_S, r_Usym),
            "U_vs_UT_symmetry": _pair_rho(r_U, r_UT),
            "S_vs_ST_symmetry": _pair_rho(r_S, r_ST),
        }

        m_res: Dict[str, Any] = {
            "label": MODEL_SPECS[mk]["label"],
            "cross_target_spearman": cross_target,
            "w_topk16_enrichment": _topk_weight_enrichment(W_topk16, feats, composites, off_np),
            "targets": {},
        }

        for tname in ("C_raw", "S_scaled", "U_mat", "W_dense"):
            Y_t = torch.from_numpy(targets_np[tname]).to(device)
            t_res: Dict[str, Any] = {"scopes": {}}

            # Run full attribution on `all`, `within_ds`, `cross_ds`
            # (Note: for W_dense, Spearman ranks == S_scaled, so run CV variance decomposition on W_dense
            # and skip duplicate rank correlations!)
            scopes_to_run = ("all", "within_ds", "cross_ds") if tname != "W_dense" else ("all",)
            for scope in scopes_to_run:
                vm = masks_t[scope]
                s_res: Dict[str, Any] = {}

                if tname != "W_dense":
                    Yr = _row_ranks_torch(Y_t, vm)
                    rf = ranked_feats_by_scope[scope]
                    rc = ranked_comps_by_scope[scope]

                    # 1. Query-wise Spearman
                    sp_feats = _querywise_spearman_batch(Yr, rf, vm)
                    sp_comps = _querywise_spearman_batch(Yr, rc, vm)
                    s_res["spearman_features"] = sp_feats
                    s_res["spearman_composites"] = sp_comps

                    # 2. Query-wise Partial Spearman (6-factor with Anchor, 5-factor without Anchor, 3-macro)
                    part_6: Dict[str, Any] = {}
                    for gname in FACTOR_ORDER:
                        ctrl_cols = [f for k, fl in FACTOR_GROUPS.items() if k != gname for f in fl]
                        part_6[gname] = _querywise_partial_spearman(
                            Yr, rc[gname], [rf[c] for c in ctrl_cols], vm
                        )

                    part_5_no_anc: Dict[str, Any] = {}
                    for gname in FACTOR_ORDER:
                        if gname == "F5_anchor_dyn":
                            continue
                        ctrl_cols = [
                            f for k, fl in FACTOR_GROUPS.items()
                            if k not in (gname, "F5_anchor_dyn")
                            for f in fl
                        ]
                        part_5_no_anc[gname] = _querywise_partial_spearman(
                            Yr, rc[gname], [rf[c] for c in ctrl_cols], vm
                        )

                    part_3_macro = {
                        "Current_given_Future_Visual": _querywise_partial_spearman(
                            Yr, rc["Current_all"],
                            [rf[c] for c in MACRO_GROUPS_PHYS["Future"] + MACRO_GROUPS_PHYS["Visual"]], vm
                        ),
                        "Future_given_Current_Visual": _querywise_partial_spearman(
                            Yr, rc["Future_all"],
                            [rf[c] for c in MACRO_GROUPS_PHYS["Current"] + MACRO_GROUPS_PHYS["Visual"]], vm
                        ),
                        "Visual_given_Current_Future": _querywise_partial_spearman(
                            Yr, rc["Visual_all"],
                            [rf[c] for c in MACRO_GROUPS_PHYS["Current"] + MACRO_GROUPS_PHYS["Future"]], vm
                        ),
                        "cur_traj_given_fut_vis": _querywise_partial_spearman(
                            Yr, rf["cur_traj_cos"],
                            [rf[c] for c in MACRO_GROUPS_PHYS["Future"] + MACRO_GROUPS_PHYS["Visual"]], vm
                        ),
                        "fut_traj_given_cur_vis": _querywise_partial_spearman(
                            Yr, rf["fut_traj_cos"],
                            [rf[c] for c in MACRO_GROUPS_PHYS["Current"] + MACRO_GROUPS_PHYS["Visual"]], vm
                        ),
                        "anchor_dz_given_phys_vis": _querywise_partial_spearman(
                            Yr, rf["anchor_dz_cos"],
                            [rf[c] for c in MACRO_GROUPS_PHYS["Current"] + MACRO_GROUPS_PHYS["Future"] + MACRO_GROUPS_PHYS["Visual"]], vm
                        ),
                        "vis_both_given_cur_fut": _querywise_partial_spearman(
                            Yr, rf["vis_both_cos"],
                            [rf[c] for c in MACRO_GROUPS_PHYS["Current"] + MACRO_GROUPS_PHYS["Future"]], vm
                        ),
                    }
                    s_res["partial_spearman_6factor"] = part_6
                    s_res["partial_spearman_5factor_no_anchor"] = part_5_no_anc
                    s_res["partial_spearman_3macro"] = part_3_macro

                # 3. 5-Fold Query-Grouped CV Variance Decomposition (on query-standardized Y)
                Y_qstd = _standardize_within_query(Y_t, vm)
                X_edge, fold_edge, (qi_idx, dj_idx) = cv_data_by_scope[scope]
                y_edge = Y_qstd[qi_idx, dj_idx]

                # 6-factor decomposition (all 6 groups)
                vd_6 = _variance_decomposition_groups(X_edge, y_edge, fold_edge, feat_to_col, FACTOR_GROUPS)
                # 5-factor decomposition (observable physical + visual, without Anchor Δz^0)
                groups_5 = {k: v for k, v in FACTOR_GROUPS.items() if k != "F5_anchor_dyn"}
                vd_5 = _variance_decomposition_groups(X_edge, y_edge, fold_edge, feat_to_col, groups_5)
                # Exact 3-way Venn: Current / Future / Visual (pure physical future)
                venn_phys = _venn_3way_decomposition(
                    X_edge, y_edge, fold_edge, feat_to_col,
                    ("Current", MACRO_GROUPS_PHYS["Current"]),
                    ("Future", MACRO_GROUPS_PHYS["Future"]),
                    ("Visual", MACRO_GROUPS_PHYS["Visual"]),
                )
                # Exact 3-way Venn: Current / Future+Anchor / Visual
                venn_anc = _venn_3way_decomposition(
                    X_edge, y_edge, fold_edge, feat_to_col,
                    ("Current", MACRO_GROUPS_WITH_ANCHOR["Current"]),
                    ("Future+Anchor", MACRO_GROUPS_WITH_ANCHOR["Future+Anchor"]),
                    ("Visual", MACRO_GROUPS_WITH_ANCHOR["Visual"]),
                )

                s_res["cv_var_decomp_6factor"] = vd_6
                s_res["cv_var_decomp_5factor_no_anchor"] = vd_5
                s_res["cv_venn_Current_Future_Visual"] = venn_phys
                s_res["cv_venn_Current_FutureAnchor_Visual"] = venn_anc

                t_res["scopes"][scope] = s_res
            m_res["targets"][tname] = t_res

        results["models"][mk] = m_res
        # Print concise headline for this model
        u_v = m_res["targets"]["U_mat"]["scopes"]["all"]["cv_venn_Current_Future_Visual"]["partitions"]
        s_v = m_res["targets"]["S_scaled"]["scopes"]["all"]["cv_venn_Current_Future_Visual"]["partitions"]
        c_v = m_res["targets"]["C_raw"]["scopes"]["all"]["cv_venn_Current_Future_Visual"]["partitions"]
        u_6 = m_res["targets"]["U_mat"]["scopes"]["all"]["cv_var_decomp_6factor"]
        print(
            f"  [{mk}] {time.monotonic()-tm:.1f}s | Align(C-S={cross_target['C_vs_S']['mean']:.3f}, "
            f"S-U={cross_target['S_vs_U']['mean']:.3f}, C-U={cross_target['C_vs_U']['mean']:.3f}, "
            f"U-UT={cross_target['U_vs_UT_symmetry']['mean']:.3f})",
            flush=True,
        )
        print(
            f"    U 3-way Venn (C/F/V uniq, shared, full): "
            f"U_C={u_v['unique_Current']:.4f} U_F={u_v['unique_Future']:.4f} U_V={u_v['unique_Visual']:.4f} "
            f"Sh={u_v['total_shared']:.4f} Full={u_v['r2_full']:.4f} | 6f_Full={u_6['r2_full']:.4f} "
            f"(uniq_Anc={u_6['per_group']['F5_anchor_dyn']['unique_r2']:.4f})",
            flush=True,
        )
        print(
            f"    S 3-way Venn: U_C={s_v['unique_Current']:.4f} U_F={s_v['unique_Future']:.4f} "
            f"U_V={s_v['unique_Visual']:.4f} Sh={s_v['total_shared']:.4f} Full={s_v['r2_full']:.4f}",
            flush=True,
        )
        print(
            f"    C 3-way Venn: U_C={c_v['unique_Current']:.4f} U_F={c_v['unique_Future']:.4f} "
            f"U_V={c_v['unique_Visual']:.4f} Sh={c_v['total_shared']:.4f} Full={c_v['r2_full']:.4f}",
            flush=True,
        )

    out_path = RESULTS_DIR / "exp_a_attribution.json"
    atomic_write_json(results, out_path)
    print(f"\n[Exp A ALL DONE] {time.monotonic()-t0:.1f}s -> {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_exp_a(device)


if __name__ == "__main__":
    main()
