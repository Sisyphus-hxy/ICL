#!/usr/bin/env python3
"""Phase 0D: Low-Rank Analogy Transfer & Direct Factor Reuse (Strictly Val-Only).

Strictly reuses D10's 4 mutually-disjoint quadruple families (`seed=10303`, `max_quads=2000`,
`gallery_seed=10404`):
  - `combo_xloc_container`   (primary view `cam1_center`, plus `fg_pool`)
  - `combo_xloc_stage`       (`fg_pool`)
  - `chain_xscene_stage`     (`fg_pool`)
  - `chain_xobj_xscene_stage`(`fg_pool`)

Evaluates all candidate projections from Phase 0B (`W_coarse`, `W_mid`, `W_fine_ssm`, `W_fine_vis`,
`W_fine`, `W_joint`, `pca_top`, `pca_eqvar`, `diff_low_sv`, `sup_local_cca`, `sup_resid_cca`,
and 20-seed `rand_orth`) at primary ranks `r in {16, 32}` and sensitivity `r in {8, 64, 128}`.

Compares M0..M6 in FULL 384D space (strictly separating projected-space cosine from full-space gains):
  - M0: Direct donor A                    `z_hat = z_A`
  - M1: Direct donor D                    `z_hat = z_D`
  - M2: Full-space 1st-order analogy      `z_hat = z_A + (z_D - z_C)`
  - M3: Low-rank 1st-order analogy        `z_hat = z_A + P(z_D - z_C)`
  - M4: Direct factor replacement         `z_hat = (I - P)z_A + P z_D`
  - M5: Held-out mean relation shift      `z_hat = z_A + P * mean_train(z_D - z_C)` (leave-context-out!)
  - M6: Random relation, reversed relation, equal-norm isotropic, & 20-seed random orth projections

Includes:
  - Exact MSE decomposition: `G = ||x||^2 - ||x - P y||^2 = 2<Px, Py> - ||Py||^2` (and optimal `alpha*`).
  - Leave-one-location / leave-one-object / leave-one-stage grouped evaluations & cluster-bootstrap 95% CIs.
  - Frozen `forward_pred` evaluation on future dynamic targets `E_0(V_{t+16})` with strictly aligned
    view carriers (evaluated on BOTH D10-A and D10-B `forward_pred`, never comparing across carriers).
"""

from __future__ import annotations

import collections
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d2 import CTX_DIM, DEFAULT_SEED, NUM_PATCHES_4X4, OP_DIM
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency
from exp_d.d10.eval_diagnostics import load_d10_full_model_ema
from exp_d.d10.multiscale_signals import pool_zop_views
from exp_d.d10.phase0_diag import (
    build_quadruple_families,
    encode_dataset_4views,
    load_chain_val_dataset,
    load_combo_val_dataset,
    load_frozen_local_encoder,
)
from exp_d.d10.multiscale_signals import compute_curr_fg_weights
from exp_d.d10_1 import (
    ALL_RANKS,
    D101_P0B_DIR,
    D101_P0D_DIR,
    MODELS,
    N_RAND_ORTH_SEEDS,
    PRIMARY_RANKS,
    ensure_dirs,
)


def _cluster_boot_ci(
    vals: np.ndarray,
    clusters: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 1042,
) -> Tuple[float, float, float]:
    """Return `(mean, ci_lo, ci_hi)` using cluster-level bootstrap resampling."""
    uniq = np.unique(clusters)
    mean_v = float(np.mean(vals))
    if len(uniq) < 3:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
        bm = vals[idx].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return mean_v, float(lo), float(hi)
    groups = [np.where(clusters == c)[0] for c in uniq]
    g_sums = np.array([vals[g].sum() for g in groups], dtype=np.float64)
    g_ns = np.array([len(g) for g in groups], dtype=np.float64)
    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    bmeans = g_sums[c_idx].sum(axis=1) / np.maximum(g_ns[c_idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def _build_gallery_and_controls(
    fam: Dict[str, Any],
    ep_gid: np.ndarray,
    device: torch.device,
    *,
    gallery_size: int = 256,
    seed: int = 10404,
) -> Dict[str, Any]:
    """Build exact D10 Phase-0 gallery & random relation indices (identical across ALL methods!)."""
    A_np, B_np, C_np, D_np = fam["A"], fam["B"], fam["C"], fam["D"]
    Q = len(A_np)
    pool_np = fam["gallery_pool"]
    pool_t = torch.from_numpy(pool_np).to(device)
    ep_t = torch.from_numpy(ep_gid).to(device)
    A = torch.from_numpy(A_np).to(device)
    B = torch.from_numpy(B_np).to(device)
    C = torch.from_numpy(C_np).to(device)
    D = torch.from_numpy(D_np).to(device)

    gen = torch.Generator(device=device).manual_seed(seed)
    rk_idx = pool_t[torch.randint(0, len(pool_t), (Q,), generator=gen, device=device)]
    rl_idx = pool_t[torch.randint(0, len(pool_t), (Q,), generator=gen, device=device)]
    bad_r = (ep_t[rk_idx] == ep_t[rl_idx]) | (ep_t[rk_idx] == ep_t[A]) | (ep_t[rl_idx] == ep_t[B])
    if bad_r.any():
        rl_idx[bad_r] = pool_t[torch.randint(0, len(pool_t), (int(bad_r.sum()),), generator=gen, device=device)]
    u_iso = F.normalize(torch.randn((Q, OP_DIM), generator=gen, device=device), dim=-1, eps=1e-6)

    use_full_pool = len(pool_t) <= 800
    if use_full_pool:
        ep_gal = ep_t[pool_t]
        invalid = (
            (ep_gal[None, :] == ep_t[A][:, None])
            | (ep_gal[None, :] == ep_t[C][:, None])
            | (ep_gal[None, :] == ep_t[D][:, None])
            | ((ep_gal[None, :] == ep_t[B][:, None]) & (pool_t[None, :] != B[:, None]))
        )
        true_col = (pool_t[None, :] == B[:, None]).float().argmax(dim=-1)
        gal_t = None
    else:
        G = gallery_size
        rng_np = np.random.default_rng(seed + 17)
        gal_idx = np.empty((Q, G), dtype=np.int64)
        gal_idx[:, 0] = B_np
        ep_a_np, ep_b_np, ep_c_np, ep_d_np = ep_gid[A_np], ep_gid[B_np], ep_gid[C_np], ep_gid[D_np]
        raw_d = pool_np[rng_np.integers(0, len(pool_np), size=(Q, G + 16))]
        ep_raw = ep_gid[raw_d]
        bad = (
            (ep_raw == ep_a_np[:, None])
            | (ep_raw == ep_b_np[:, None])
            | (ep_raw == ep_c_np[:, None])
            | (ep_raw == ep_d_np[:, None])
        )
        for qi in range(Q):
            good = raw_d[qi][~bad[qi]]
            gal_idx[qi, 1:] = good[: G - 1]
        gal_t = torch.from_numpy(gal_idx).to(device)
        invalid = None
        true_col = torch.zeros(Q, dtype=torch.long, device=device)

    return {
        "A": A, "B": B, "C": C, "D": D,
        "rk_idx": rk_idx, "rl_idx": rl_idx, "u_iso": u_iso,
        "pool_t": pool_t, "use_full_pool": use_full_pool,
        "invalid": invalid, "gal_t": gal_t, "true_col": true_col,
        "gallery_size": int(len(pool_t) if use_full_pool else gallery_size),
    }


def _compute_leave_context_out_mean_shift(
    d_CD: torch.Tensor,         # (Q, 384)
    fam_name: str,
    fam: Dict[str, Any],
    ds: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly held-out train-split mean relation shift `mean(z_D - z_C)` for M5.

    Leaves out ALL quadruples sharing the query's target context (`L1` location or `l1` layout)
    AND sharing any episode with `(A_q, B_q)`!
    Returns `(m5_trans_shift (Q, 384), m5_global_shift (Q, 384))`:
      - `m5_trans_shift` : mean over same transition `(stage_A, stage_B)` strictly outside query's context
      - `m5_global_shift`: mean over entire family strictly outside query's context
    """
    Q = len(fam["A"])
    ctx_id = fam["context_id"]
    # Also determine the C/D context id so we exclude quadruples where C/D is from query's context
    if fam["dataset"] == "combination":
        cd_ctx = ds["gloc_id"][fam["C"]]
        tr_key = ds["stage_idx"][fam["A"]] * 10 + ds["stage_idx"][fam["B"]]
    else:
        cd_ctx = ds["layout_id"][fam["C"]]
        tr_key = ds["stage_idx"][fam["A"]] * 10 + ds["stage_idx"][fam["B"]]

    d_np = d_CD.detach().cpu().numpy().astype(np.float64)
    m_trans = np.zeros_like(d_np)
    m_glob = np.zeros_like(d_np)

    # Pre-group by (ctx_id, tr_key) for instant O(Q) exact leave-context-out averages
    for c_val in np.unique(ctx_id):
        q_mask = ctx_id == c_val
        # Train pool strictly excludes target context `c_val` from BOTH (A,B) and (C,D)!
        tr_base = (ctx_id != c_val) & (cd_ctx != c_val)
        if not tr_base.any():
            tr_base = ctx_id != c_val
        g_mu = d_np[tr_base].mean(axis=0)
        m_glob[q_mask] = g_mu
        for tk in np.unique(tr_key[q_mask]):
            qm_t = q_mask & (tr_key == tk)
            tr_t = tr_base & (tr_key == tk)
            if tr_t.sum() >= 5:
                m_trans[qm_t] = d_np[tr_t].mean(axis=0)
            else:
                m_trans[qm_t] = g_mu

    return (
        torch.from_numpy(m_trans.astype(np.float32)).to(d_CD.device),
        torch.from_numpy(m_glob.astype(np.float32)).to(d_CD.device),
    )


@torch.inference_mode()
def _eval_retrieval_batch(
    qvec: torch.Tensor,         # (Q, 384)
    zB: torch.Tensor,           # (Q, 384)
    Z: torch.Tensor,            # (N, 384)
    gpack: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Return per-quadruple L2 rank, R@1, R@5, MRR, L2 err, and squared L2 err in FULL 384D space."""
    if gpack["use_full_pool"]:
        Z_gal = Z[gpack["pool_t"]]
        d_l2 = torch.cdist(qvec, Z_gal).masked_fill(gpack["invalid"], 1e9)
    else:
        Z_gal_q = Z[gpack["gal_t"]]
        d_l2 = (Z_gal_q - qvec.unsqueeze(1)).norm(dim=-1)
    true_d = d_l2.gather(1, gpack["true_col"][:, None])
    rank = (d_l2 < true_d).sum(dim=-1) + 1
    diff = qvec - zB
    sq_err = diff.square().sum(dim=-1)
    l2_err = sq_err.sqrt()
    return {
        "r1": (rank <= 1).float().cpu().numpy() * 100.0,
        "r5": (rank <= 5).float().cpu().numpy() * 100.0,
        "mrr": (1.0 / rank.float()).cpu().numpy(),
        "l2_err": l2_err.cpu().numpy(),
        "sq_err": sq_err.cpu().numpy(),
    }


def _summarize_method_arrays(
    arrs: Dict[str, np.ndarray],
    clusters: np.ndarray,
    ref_arrs: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
) -> Dict[str, Any]:
    r1_m, r1_lo, r1_hi = _cluster_boot_ci(arrs["r1"], clusters)
    r5_m, r5_lo, r5_hi = _cluster_boot_ci(arrs["r5"], clusters)
    mrr_m, mrr_lo, mrr_hi = _cluster_boot_ci(arrs["mrr"], clusters)
    l2_m, l2_lo, l2_hi = _cluster_boot_ci(arrs["l2_err"], clusters)
    sq_m = float(arrs["sq_err"].mean())
    out: Dict[str, Any] = {
        "l2_R1": round(r1_m, 2),
        "l2_R1_ci95": [round(r1_lo, 2), round(r1_hi, 2)],
        "l2_R5": round(r5_m, 2),
        "l2_R5_ci95": [round(r5_lo, 2), round(r5_hi, 2)],
        "l2_MRR": round(mrr_m, 4),
        "l2_MRR_ci95": [round(mrr_lo, 4), round(mrr_hi, 4)],
        "l2_err_B": round(l2_m, 4),
        "l2_err_B_ci95": [round(l2_lo, 4), round(l2_hi, 4)],
        "sq_err_B": round(sq_m, 4),
    }
    if ref_arrs is not None:
        gains = {}
        for rname, ra in ref_arrs.items():
            # Positive gain = better than ref (higher R5/MRR, lower L2/sq_err)
            dr5, lo5, hi5 = _cluster_boot_ci(arrs["r5"] - ra["r5"], clusters)
            dmrr, lom, him = _cluster_boot_ci(arrs["mrr"] - ra["mrr"], clusters)
            dl2, lol, hil = _cluster_boot_ci(ra["l2_err"] - arrs["l2_err"], clusters)
            dsq, los, his = _cluster_boot_ci(ra["sq_err"] - arrs["sq_err"], clusters)
            gains[f"vs_{rname}"] = {
                "dR5_pp": round(dr5, 2),
                "dR5_ci95": [round(lo5, 2), round(hi5, 2)],
                "dMRR": round(dmrr, 4),
                "dMRR_ci95": [round(lom, 4), round(him, 4)],
                "l2_reduction": round(dl2, 4),
                "l2_reduction_ci95": [round(lol, 4), round(hil, 4)],
                "sq_mse_gain": round(dsq, 4),
                "sq_mse_gain_ci95": [round(los, 4), round(his, 4)],
            }
        out["paired_gains"] = gains
    return out


@torch.inference_mode()
def evaluate_family_with_subspaces(
    fam_name: str,
    fam: Dict[str, Any],
    ds: Dict[str, Any],
    Z_np: np.ndarray,
    bases: Dict[int, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run complete M0..M6 + exact MSE decomposition for one quadruple family."""
    Z = torch.from_numpy(Z_np).to(device=device, dtype=torch.float32)
    ep_gid = ds["ep_gid"]
    gpack = _build_gallery_and_controls(fam, ep_gid, device=device, gallery_size=256, seed=10404)
    A, B, C, D = gpack["A"], gpack["B"], gpack["C"], gpack["D"]
    zA, zB, zC, zD = Z[A], Z[B], Z[C], Z[D]
    x = zB - zA                                  # true delta to predict (Q, 384)
    y = zD - zC                                  # donor analogy relation (Q, 384)
    y_m4 = zD - zA                               # direct factor swap diff (Q, 384)
    y_rand = Z[gpack["rl_idx"]] - Z[gpack["rk_idx"]]
    m5_trans, m5_glob = _compute_leave_context_out_mean_shift(y, fam_name, fam, ds)
    clusters = fam["context_id"]

    # Base full-space baselines: M0 (donor A), M1 (donor D), M2 (full analogy)
    arr_M0 = _eval_retrieval_batch(zA, zB, Z, gpack)
    arr_M1 = _eval_retrieval_batch(zD, zB, Z, gpack)
    arr_M2 = _eval_retrieval_batch(zA + y, zB, Z, gpack)
    arr_M2_m5 = _eval_retrieval_batch(zA + m5_trans, zB, Z, gpack)
    arr_M2_rand = _eval_retrieval_batch(zA + y_rand, zB, Z, gpack)
    arr_M2_rev = _eval_retrieval_batch(zA - y, zB, Z, gpack)
    arr_M2_eqn = _eval_retrieval_batch(zA + gpack["u_iso"] * y.norm(dim=-1, keepdim=True), zB, Z, gpack)

    # Full-space geometry & exact MSE decomposition
    cos_full = F.cosine_similarity(x, y, dim=-1, eps=1e-6).cpu().numpy()
    cos_m, cos_lo, cos_hi = _cluster_boot_ci(cos_full, clusters)
    x_sq = x.square().sum(dim=-1)
    y_sq = y.square().sum(dim=-1)
    dot_xy = (x * y).sum(dim=-1)
    G_full = 2.0 * dot_xy - y_sq
    alpha_star_full = float(dot_xy.sum().item() / max(float(y_sq.sum().item()), 1e-8))

    out: Dict[str, Any] = {
        "n_quads": int(len(A)),
        "gallery_size": gpack["gallery_size"],
        "n_context_clusters": int(len(np.unique(clusters))),
        "full_space": {
            "rel_cos": round(cos_m, 4),
            "rel_cos_ci95": [round(cos_lo, 4), round(cos_hi, 4)],
            "rel_cos_pos_frac": round(float((cos_full > 0).mean()), 4),
            "norm_x": round(float(x.norm(dim=-1).mean().item()), 4),
            "norm_y": round(float(y.norm(dim=-1).mean().item()), 4),
            "para_resid": round(float(((x - y).norm(dim=-1) / (x.norm(dim=-1) + y.norm(dim=-1)).clamp_min(1e-6)).mean().item()), 4),
            "mse_decomp_M2": {
                "x_sq_mean": round(float(x_sq.mean().item()), 4),
                "dir_gain_2xy": round(float((2.0 * dot_xy).mean().item()), 4),
                "norm_cost_y_sq": round(float(y_sq.mean().item()), 4),
                "net_G": round(float(G_full.mean().item()), 4),
                "alpha_star": round(alpha_star_full, 4),
            },
            "M0_donor_A": _summarize_method_arrays(arr_M0, clusters),
            "M1_donor_D": _summarize_method_arrays(arr_M1, clusters, {"M0": arr_M0}),
            "M2_full_analogy": _summarize_method_arrays(arr_M2, clusters, {"M0": arr_M0, "M1": arr_M1}),
            "M5_full_mean_trans": _summarize_method_arrays(arr_M2_m5, clusters, {"M0": arr_M0, "M1": arr_M1}),
            "M6_full_rand_rel": _summarize_method_arrays(arr_M2_rand, clusters, {"M0": arr_M0}),
            "M6_full_rev_rel": _summarize_method_arrays(arr_M2_rev, clusters, {"M0": arr_M0}),
            "M6_full_eqnorm": _summarize_method_arrays(arr_M2_eqn, clusters, {"M0": arr_M0}),
        },
        "by_rank": {},
    }

    def _eval_one_V(V_np: np.ndarray, *, full_detail: bool = True) -> Dict[str, Any]:
        V = torch.from_numpy(V_np).to(device=device, dtype=torch.float32)  # (384, r)
        # Project x, y, y_m4, m5, rand cleanly via (z @ V) @ V.T
        x_v = x @ V
        y_v = y @ V
        ym4_v = y_m4 @ V
        Px = x_v @ V.T
        Py = y_v @ V.T
        Pym4 = ym4_v @ V.T

        # Projected-space geometry
        nx_p = x_v.norm(dim=-1).clamp_min(1e-6)
        ny_p = y_v.norm(dim=-1).clamp_min(1e-6)
        cos_p = F.cosine_similarity(x_v, y_v, dim=-1, eps=1e-6).cpu().numpy()
        cp_m, cp_lo, cp_hi = _cluster_boot_ci(cos_p, clusters)
        en_frac = float((x_v.square().sum(dim=-1) / x_sq.clamp_min(1e-6)).mean().item())
        para_p = float(((x_v - y_v).norm(dim=-1) / (nx_p + ny_p)).mean().item())

        # Exact MSE decomposition for M3: G_M3 = 2<Px, Py> - ||Py||^2
        dot_p = (x_v * y_v).sum(dim=-1)
        py_sq = y_v.square().sum(dim=-1)
        G_m3 = (2.0 * dot_p - py_sq).cpu().numpy()
        g3_m, g3_lo, g3_hi = _cluster_boot_ci(G_m3, clusters)
        a_star_m3 = float(dot_p.sum().item() / max(float(py_sq.sum().item()), 1e-8))

        # Exact MSE decomposition for M4: G_M4 = 2<Px, P(z_D - z_A)> - ||P(z_D - z_A)||^2
        dot_m4 = (x_v * ym4_v).sum(dim=-1)
        pm4_sq = ym4_v.square().sum(dim=-1)
        G_m4 = (2.0 * dot_m4 - pm4_sq).cpu().numpy()
        g4_m, g4_lo, g4_hi = _cluster_boot_ci(G_m4, clusters)
        g3_vs_g4_m, g34_lo, g34_hi = _cluster_boot_ci(G_m3 - G_m4, clusters)

        # Full 384D retrieval for M3, M4, M5, M6
        arr_M3 = _eval_retrieval_batch(zA + Py, zB, Z, gpack)
        arr_M4 = _eval_retrieval_batch(zA + Pym4, zB, Z, gpack)
        if not full_detail:
            return {
                "proj_cos": round(cp_m, 4),
                "en_frac": round(en_frac, 4),
                "para_p": round(para_p, 4),
                "G_m3": round(g3_m, 4),
                "G_m4": round(g4_m, 4),
                "M3_R5": round(float(arr_M3["r5"].mean()), 2),
                "M3_MRR": round(float(arr_M3["mrr"].mean()), 4),
                "M3_l2": round(float(arr_M3["l2_err"].mean()), 4),
                "M4_R5": round(float(arr_M4["r5"].mean()), 2),
                "M4_MRR": round(float(arr_M4["mrr"].mean()), 4),
                "M4_l2": round(float(arr_M4["l2_err"].mean()), 4),
            }

        Pm5_tr = (m5_trans @ V) @ V.T
        Pm5_gl = (m5_glob @ V) @ V.T
        Prand = (y_rand @ V) @ V.T
        u_p = F.normalize((gpack["u_iso"] @ V), dim=-1, eps=1e-6) * ny_p.unsqueeze(-1)
        Peqn = u_p @ V.T

        arr_M5_tr = _eval_retrieval_batch(zA + Pm5_tr, zB, Z, gpack)
        arr_M5_gl = _eval_retrieval_batch(zA + Pm5_gl, zB, Z, gpack)
        arr_M6_rnd = _eval_retrieval_batch(zA + Prand, zB, Z, gpack)
        arr_M6_rev = _eval_retrieval_batch(zA - Py, zB, Z, gpack)
        arr_M6_eqn = _eval_retrieval_batch(zA + Peqn, zB, Z, gpack)

        # Also check optimal shrinkage M3_opt = zA + alpha* P(zD - zC) purely as diagnostic!
        arr_M3_opt = _eval_retrieval_batch(zA + max(a_star_m3, 0.0) * Py, zB, Z, gpack)

        # Leave-one-context (location / layout) & per-stage holdout summary for M3 vs M0 vs M4
        per_ctx = {}
        for cv in np.unique(clusters):
            cm = clusters == cv
            if cm.sum() >= 5:
                per_ctx[str(int(cv))] = {
                    "n": int(cm.sum()),
                    "proj_cos": round(float(cos_p[cm].mean()), 4),
                    "G_m3": round(float(G_m3[cm].mean()), 4),
                    "G_m4": round(float(G_m4[cm].mean()), 4),
                    "M0_R5": round(float(arr_M0["r5"][cm].mean()), 2),
                    "M3_R5": round(float(arr_M3["r5"][cm].mean()), 2),
                    "M4_R5": round(float(arr_M4["r5"][cm].mean()), 2),
                }

        return {
            "eff_rank": int(V.shape[1]),
            "proj_space": {
                "rel_cos": round(cp_m, 4),
                "rel_cos_ci95": [round(cp_lo, 4), round(cp_hi, 4)],
                "rel_cos_pos_frac": round(float((cos_p > 0).mean()), 4),
                "norm_Px": round(float(nx_p.mean().item()), 4),
                "norm_Py": round(float(ny_p.mean().item()), 4),
                "diff_energy_frac": round(en_frac, 4),
                "para_resid_proj": round(para_p, 4),
            },
            "mse_decomp": {
                "M3_dir_gain_2PxPy": round(float((2.0 * dot_p).mean().item()), 4),
                "M3_norm_cost_Py_sq": round(float(py_sq.mean().item()), 4),
                "M3_net_G": round(g3_m, 4),
                "M3_net_G_ci95": [round(g3_lo, 4), round(g3_hi, 4)],
                "M3_alpha_star": round(a_star_m3, 4),
                "M4_dir_gain": round(float((2.0 * dot_m4).mean().item()), 4),
                "M4_norm_cost": round(float(pm4_sq.mean().item()), 4),
                "M4_net_G": round(g4_m, 4),
                "M4_net_G_ci95": [round(g4_lo, 4), round(g4_hi, 4)],
                "M3_minus_M4_G": round(g3_vs_g4_m, 4),
                "M3_minus_M4_G_ci95": [round(g34_lo, 4), round(g34_hi, 4)],
            },
            "M3_lowrank_analogy": _summarize_method_arrays(
                arr_M3, clusters, {"M0": arr_M0, "M1": arr_M1, "M2": arr_M2, "M4": arr_M4, "M5_trans": arr_M5_tr}
            ),
            "M4_direct_factor_swap": _summarize_method_arrays(
                arr_M4, clusters, {"M0": arr_M0, "M1": arr_M1, "M2": arr_M2}
            ),
            "M5_mean_trans": _summarize_method_arrays(arr_M5_tr, clusters, {"M0": arr_M0, "M1": arr_M1}),
            "M5_mean_global": _summarize_method_arrays(arr_M5_gl, clusters, {"M0": arr_M0}),
            "M3_opt_shrink_diag": _summarize_method_arrays(arr_M3_opt, clusters, {"M0": arr_M0, "M4": arr_M4}),
            "M6_rand_rel": _summarize_method_arrays(arr_M6_rnd, clusters, {"M0": arr_M0}),
            "M6_rev_rel": _summarize_method_arrays(arr_M6_rev, clusters, {"M0": arr_M0}),
            "M6_eqnorm": _summarize_method_arrays(arr_M6_eqn, clusters, {"M0": arr_M0}),
            "per_context_summary": per_ctx,
        }

    for r in ALL_RANKS:
        br = bases[r]
        is_primary = r in PRIMARY_RANKS
        cand_names = (
            ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint",
             "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca", "sup_resid_cca"]
            if is_primary
            else ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv"]
        )
        r_out: Dict[str, Any] = {}
        for nm in cand_names:
            if nm not in br:
                continue
            r_out[nm] = _eval_one_V(br[nm], full_detail=True)

        # 20-seed random orthogonal projections
        rand_recs = [_eval_one_V(br["rand_orth"][si], full_detail=False) for si in range(N_RAND_ORTH_SEEDS)]
        r_out["M6_rand_orth_20"] = {
            k: {
                "mean": round(float(np.mean([d[k] for d in rand_recs])), 4),
                "std": round(float(np.std([d[k] for d in rand_recs])), 4),
            }
            for k in rand_recs[0].keys()
        }
        out["by_rank"][str(r)] = r_out

    return out


@torch.inference_mode()
def evaluate_forward_pred_future_gain(
    model_key: str,
    families: Dict[str, Dict[str, Any]],
    combo: Dict[str, Any],
    chain: Dict[str, Any],
    bases: Dict[int, Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate M0..M6 on real future dynamic target `E_0(V_{t+16})` via frozen `forward_pred`.

    Strictly aligns donor, spatial carrier (view-aligned `z_c0` / `z_c1` scaled by `sg[gate_e0]`),
    and candidate conditions; compares ONLY within the exact same model and carrier!
    """
    model = load_d10_full_model_ema(MODELS[model_key]["full_ckpt"], device=device)
    rm = model.reuse_module
    fp = rm.forward_pred

    # Encode view-aligned carriers `z_c0, z_c1` for combo & chain Val once
    carriers: Dict[str, Dict[str, torch.Tensor]] = {}
    for dname, ds in (("combination", combo), ("chain", chain)):
        N = ds["N"]
        zc0 = torch.empty((N, OP_DIM), dtype=torch.float32)
        zc1 = torch.empty((N, OP_DIM), dtype=torch.float32)
        for s in range(0, N, 256):
            e = min(s + 256, N)
            cc = ds["clip_curr"][s:e].to(device=device, dtype=torch.float32)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                b = model.encode_local_behavior(cc, None)
            views = pool_zop_views(b[:, :, CTX_DIM:].float(), cc)
            zc0[s:e] = views["cam0"].cpu()
            zc1[s:e] = views["cam1"].cpu()
        carriers[dname] = {"cam0": zc0.to(device), "cam1": zc1.to(device)}

    results: Dict[str, Any] = {}
    for fname, fam in families.items():
        ds = combo if fam["dataset"] == "combination" else chain
        c0_all = carriers[fam["dataset"]]["cam0"]
        c1_all = carriers[fam["dataset"]]["cam1"]
        Q = len(fam["A"])
        A_np, B_np, C_np, D_np = fam["A"], fam["B"], fam["C"], fam["D"]
        clusters = fam["context_id"]

        # Extract E_0(V_{t+16}) targets & active cells strictly for target B (in batches of 256)
        ctx_list, tgt_list, cid_list, gc_list = [], [], [], []
        for s in range(0, Q, 256):
            e = min(s + 256, Q)
            b_idx = B_np[s:e]
            cc = ds["clip_curr"][b_idx].to(device=device, dtype=torch.float32)
            cf = ds["clip_fut"][b_idx].to(device=device, dtype=torch.float32)
            anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
            ctx_e0, tgt_e0 = anc["ctx_reuse"], anc["tgt_reuse"]
            gate_e0, top_idx, _, _ = compute_self_supervised_saliency(
                tgt_e0, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
            )
            bs = e - s
            K = top_idx.shape[1]
            ctx_list.append(ctx_e0.gather(1, top_idx[..., None].expand(bs, K, OP_DIM)).reshape(bs * K, OP_DIM))
            tgt_list.append(tgt_e0.gather(1, top_idx[..., None].expand(bs, K, OP_DIM)).reshape(bs * K, OP_DIM))
            cid_list.append(top_idx.reshape(bs * K))
            gc_list.append(gate_e0.gather(1, top_idx).reshape(bs * K, 1))

        ctx_c = torch.cat(ctx_list, 0)   # (Q*8, 384)
        tgt_c = torch.cat(tgt_list, 0)   # (Q*8, 384)
        cell_id = torch.cat(cid_list, 0) # (Q*8,)
        g_c = torch.cat(gc_list, 0)      # (Q*8, 1)
        cam_c = cell_id // NUM_PATCHES_4X4
        K = TOP_K_ACTIVE_CELLS
        q_exp = torch.arange(Q, device=device)[:, None].expand(Q, K).reshape(-1)
        var_t = (tgt_c - tgt_c.mean(0, keepdim=True)).square().mean().clamp_min(1e-8)

        A_t = torch.from_numpy(A_np).to(device)[q_exp]
        B_t = torch.from_numpy(B_np).to(device)[q_exp]
        C_t = torch.from_numpy(C_np).to(device)[q_exp]
        D_t = torch.from_numpy(D_np).to(device)[q_exp]

        def _vv(ci: torch.Tensor) -> torch.Tensor:
            return torch.where((cam_c == 0).unsqueeze(-1), c0_all[ci], c1_all[ci]) * g_c

        zA_v, zB_v, zC_v, zD_v = _vv(A_t), _vv(B_t), _vv(C_t), _vv(D_t)
        dCD_v = zD_v - zC_v
        dDA_v = zD_v - zA_v
        # Leave-context-out M5 per view
        m5_c0, _ = _compute_leave_context_out_mean_shift(c0_all[D_np] - c0_all[C_np], fname, fam, ds)
        m5_c1, _ = _compute_leave_context_out_mean_shift(c1_all[D_np] - c1_all[C_np], fname, fam, ds)
        m5_v = torch.where((cam_c == 0).unsqueeze(-1), m5_c0[q_exp], m5_c1[q_exp]) * g_c

        def _score_carrier(z_in: torch.Tensor) -> Tuple[np.ndarray, float]:
            # Batched forward_pred to stay lean on VRAM
            losses = []
            sq_sum = 0.0
            for s in range(0, len(z_in), 4096):
                e = min(s + 4096, len(z_in))
                pr = fp(ctx_c[s:e], z_in[s:e], cell_id[s:e], None)
                losses.append(rm.per_cell_pred_loss(pr, tgt_c[s:e]))
                sq_sum += float((pr - tgt_c[s:e]).square().sum().item())
            l_q = torch.cat(losses, 0).reshape(Q, K).mean(dim=-1).cpu().numpy()
            r2 = 1.0 - (sq_sum / tgt_c.numel()) / float(var_t.item())
            return l_q, r2

        l_self, r2_self = _score_carrier(zB_v)
        l_null, r2_null = _score_carrier(torch.zeros_like(zA_v))
        l_M0, r2_M0 = _score_carrier(zA_v)
        l_M1, r2_M1 = _score_carrier(zD_v)
        l_M2, r2_M2 = _score_carrier(zA_v + dCD_v)
        l_M2_rev, r2_M2_rev = _score_carrier(zA_v - dCD_v)

        fam_res: Dict[str, Any] = {
            "base": {
                "self": {"loss": round(float(l_self.mean()), 5), "r2": round(r2_self, 4)},
                "null": {"loss": round(float(l_null.mean()), 5), "r2": round(r2_null, 4)},
                "M0_A": {"loss": round(float(l_M0.mean()), 5), "r2": round(r2_M0, 4)},
                "M1_D": {"loss": round(float(l_M1.mean()), 5), "r2": round(r2_M1, 4)},
                "M2_full": {
                    "loss": round(float(l_M2.mean()), 5),
                    "r2": round(r2_M2, 4),
                    "gain_vs_M0": round(float((l_M0 - l_M2).mean()), 5),
                    "gain_vs_M1": round(float((l_M1 - l_M2).mean()), 5),
                },
                "M2_rev": {"loss": round(float(l_M2_rev.mean()), 5), "r2": round(r2_M2_rev, 4)},
            },
            "by_rank": {},
        }

        for r in PRIMARY_RANKS:
            br = bases[r]
            r_dict = {}
            for nm in ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv"):
                V = torch.from_numpy(br[nm]).to(device=device, dtype=torch.float32)
                P_dCD = (dCD_v @ V) @ V.T
                P_dDA = (dDA_v @ V) @ V.T
                P_m5 = (m5_v @ V) @ V.T
                l3, r2_3 = _score_carrier(zA_v + P_dCD)
                l4, r2_4 = _score_carrier(zA_v + P_dDA)
                l5, r2_5 = _score_carrier(zA_v + P_m5)
                lrev, r2_rev = _score_carrier(zA_v - P_dCD)
                g30, lo30, hi30 = _cluster_boot_ci(l_M0 - l3, clusters)
                g31, lo31, hi31 = _cluster_boot_ci(l_M1 - l3, clusters)
                g34, lo34, hi34 = _cluster_boot_ci(l4 - l3, clusters)
                g35, lo35, hi35 = _cluster_boot_ci(l5 - l3, clusters)
                g40, lo40, hi40 = _cluster_boot_ci(l_M0 - l4, clusters)
                r_dict[nm] = {
                    "M3": {
                        "loss": round(float(l3.mean()), 5), "r2": round(r2_3, 4),
                        "gain_vs_M0": round(g30, 5), "gain_vs_M0_ci95": [round(lo30, 5), round(hi30, 5)],
                        "gain_vs_M1": round(g31, 5), "gain_vs_M1_ci95": [round(lo31, 5), round(hi31, 5)],
                        "gain_vs_M4": round(g34, 5), "gain_vs_M4_ci95": [round(lo34, 5), round(hi34, 5)],
                        "gain_vs_M5": round(g35, 5), "gain_vs_M5_ci95": [round(lo35, 5), round(hi35, 5)],
                        "gain_vs_rev": round(float((lrev - l3).mean()), 5),
                    },
                    "M4": {
                        "loss": round(float(l4.mean()), 5), "r2": round(r2_4, 4),
                        "gain_vs_M0": round(g40, 5), "gain_vs_M0_ci95": [round(lo40, 5), round(hi40, 5)],
                        "gain_vs_M1": round(float((l_M1 - l4).mean()), 5),
                    },
                    "M5": {"loss": round(float(l5.mean()), 5), "r2": round(r2_5, 4)},
                    "M6_rev": {"loss": round(float(lrev.mean()), 5), "r2": round(r2_rev, 4)},
                }
            # 5 random orth seeds for forward_pred control (averaged)
            r3_g, r4_g = [], []
            for si in range(5):
                Vr = torch.from_numpy(br["rand_orth"][si]).to(device=device, dtype=torch.float32)
                lr3, _ = _score_carrier(zA_v + (dCD_v @ Vr) @ Vr.T)
                lr4, _ = _score_carrier(zA_v + (dDA_v @ Vr) @ Vr.T)
                r3_g.append(float((l_M0 - lr3).mean()))
                r4_g.append(float((l_M0 - lr4).mean()))
            r_dict["M6_rand_orth_5"] = {
                "M3_gain_vs_M0_mean": round(float(np.mean(r3_g)), 5),
                "M4_gain_vs_M0_mean": round(float(np.mean(r4_g)), 5),
            }
            fam_res["by_rank"][str(r)] = r_dict
        results[fname] = fam_res

    del model, carriers
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    bundle = torch.load(D101_P0B_DIR / "subspaces.pt", map_location="cpu", weights_only=False)
    bases = bundle["bases"]

    combo = load_combo_val_dataset()
    chain = load_chain_val_dataset(max_eps=600)
    families = build_quadruple_families(combo, chain, seed=10303, max_quads=2000)

    # Precompute current-block fg weights
    def _w(ds):
        N = ds["N"]
        wa, w0, w1 = torch.empty((N, 32)), torch.empty((N, 16)), torch.empty((N, 16))
        for s in range(0, N, 256):
            e = min(s + 256, N)
            a, b, c = compute_curr_fg_weights(ds["clip_curr"][s:e].to(device=device, dtype=torch.float32))
            wa[s:e], w0[s:e], w1[s:e] = a.cpu(), b.cpu(), c.cpu()
        return wa, w0, w1

    co_wa, co_w0, co_w1 = _w(combo)
    ch_wa, ch_w0, ch_w1 = _w(chain)

    # Encode D10-A (primary) and D3 (reference)
    enc_a = load_frozen_local_encoder(MODELS["d10_diff"]["encoder_ckpt"], device=device)
    co_va = encode_dataset_4views(enc_a, combo["clip_curr"], co_wa, co_w0, co_w1, device=device)
    ch_va = encode_dataset_4views(enc_a, chain["clip_curr"], ch_wa, ch_w0, ch_w1, device=device)
    del enc_a
    torch.cuda.empty_cache()

    enc_3 = load_frozen_local_encoder(MODELS["d3_cell_reuse"]["encoder_ckpt"], device=device)
    co_v3 = encode_dataset_4views(enc_3, combo["clip_curr"], co_wa, co_w0, co_w1, device=device)
    ch_v3 = encode_dataset_4views(enc_3, chain["clip_curr"], ch_wa, ch_w0, ch_w1, device=device)
    del enc_3
    torch.cuda.empty_cache()

    eval_specs = [
        ("combo_xloc_container", "cam1_center"),
        ("combo_xloc_container", "fg_pool"),
        ("combo_xloc_stage", "fg_pool"),
        ("chain_xscene_stage", "fg_pool"),
        ("chain_xobj_xscene_stage", "fg_pool"),
    ]

    d10a_res: Dict[str, Any] = {}
    d3_ref_res: Dict[str, Any] = {}
    for fname, view in eval_specs:
        fam = families[fname]
        ds = combo if fam["dataset"] == "combination" else chain
        Za = co_va[view] if fam["dataset"] == "combination" else ch_va[view]
        Z3 = co_v3[view] if fam["dataset"] == "combination" else ch_v3[view]
        key = f"{fname}__{view}"
        print(f"[Phase 0D] Evaluating D10-A on {key} (Q={len(fam['A'])})...", flush=True)
        d10a_res[key] = evaluate_family_with_subspaces(fname, fam, ds, Za, bases, device=device)
        # Also evaluate D3 full-space + W_joint/PCA reference for direct baseline comparison
        d3_bases_sub = {r: {"W_joint": bases[r]["W_joint"], "pca_top": bases[r]["pca_top"], "rand_orth": bases[r]["rand_orth"]} for r in PRIMARY_RANKS}
        # Only run primary ranks on D3
        Z3_t = torch.from_numpy(Z3).to(device=device, dtype=torch.float32)
        gpack = _build_gallery_and_controls(fam, ds["ep_gid"], device=device)
        zA, zB, zC, zD = Z3_t[gpack["A"]], Z3_t[gpack["B"]], Z3_t[gpack["C"]], Z3_t[gpack["D"]]
        x3, y3 = zB - zA, zD - zC
        d3_ref_res[key] = {
            "full_rel_cos": round(float(F.cosine_similarity(x3, y3, dim=-1).mean().item()), 4),
            "M0_A": _summarize_method_arrays(_eval_retrieval_batch(zA, zB, Z3_t, gpack), fam["context_id"]),
            "M1_D": _summarize_method_arrays(_eval_retrieval_batch(zD, zB, Z3_t, gpack), fam["context_id"]),
            "M2_full": _summarize_method_arrays(_eval_retrieval_batch(zA + y3, zB, Z3_t, gpack), fam["context_id"]),
        }

    # Frozen forward_pred evaluation on D10-A AND D10-B (strictly aligned view carriers)
    print("[Phase 0D] Running frozen forward_pred future target evaluation (D10-A & D10-B)...", flush=True)
    fp_d10a = evaluate_forward_pred_future_gain("d10_diff", families, combo, chain, bases, device=device)
    fp_d10b = evaluate_forward_pred_future_gain("d10_relational", families, combo, chain, bases, device=device)

    out = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "d10a_quadruples": d10a_res,
        "d3_reference": d3_ref_res,
        "forward_pred_future_gain": {
            "d10_diff": fp_d10a,
            "d10_relational": fp_d10b,
        },
    }
    out_path = D101_P0D_DIR / "phase0d_analogy_reuse.json"
    atomic_write_json(out, out_path)

    # Concise console summary
    print("\n=== PHASE 0D KEY SUMMARY (D10-A, r = 32) ===")
    for key in (
        "combo_xloc_container__cam1_center",
        "combo_xloc_stage__fg_pool",
        "chain_xscene_stage__fg_pool",
        "chain_xobj_xscene_stage__fg_pool",
    ):
        d = d10a_res[key]
        fs = d["full_space"]
        print(
            f"\n[{key}] FULL: cos={fs['rel_cos']:+.4f} G_M2={fs['mse_decomp_M2']['net_G']:+.2f} "
            f"(2xy={fs['mse_decomp_M2']['dir_gain_2xy']:+.2f}, -y2={-fs['mse_decomp_M2']['norm_cost_y_sq']:+.2f}, a*={fs['mse_decomp_M2']['alpha_star']:.3f}) | "
            f"R5: M0={fs['M0_donor_A']['l2_R5']:.2f} M1={fs['M1_donor_D']['l2_R5']:.2f} M2={fs['M2_full_analogy']['l2_R5']:.2f} M5={fs['M5_full_mean_trans']['l2_R5']:.2f}"
        )
        r32 = d["by_rank"]["32"]
        for nm in ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca"):
            if nm not in r32:
                continue
            e = r32[nm]
            ps, md = e["proj_space"], e["mse_decomp"]
            print(
                f"  r32 {nm:13s} | proj_cos={ps['rel_cos']:+.4f} (en={ps['diff_energy_frac']:.3f}) | "
                f"G_M3={md['M3_net_G']:+.2f} (a*={md['M3_alpha_star']:.2f}) vs G_M4={md['M4_net_G']:+.2f} | "
                f"384D R5: M3={e['M3_lowrank_analogy']['l2_R5']:5.2f} M4={e['M4_direct_factor_swap']['l2_R5']:5.2f} M5={e['M5_mean_trans']['l2_R5']:5.2f}"
            )
        ro = r32["M6_rand_orth_20"]
        print(f"  r32 rand_orth_20  | proj_cos={ro['proj_cos']['mean']:+.4f}±{ro['proj_cos']['std']:.4f} | G_M3={ro['G_m3']['mean']:+.2f} G_M4={ro['G_m4']['mean']:+.2f} | R5: M3={ro['M3_R5']['mean']:5.2f} M4={ro['M4_R5']['mean']:5.2f}")
    print(f"\n[Phase 0D DONE] Saved -> {out_path} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
