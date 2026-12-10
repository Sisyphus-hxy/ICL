#!/usr/bin/env python3
"""Experiment C — Unsupervised Reuse Correspondence Discovery & 3-Way Failure Decomposition.

Tests whether frozen models (E37-0x, E38-B, E38-C) can discover cross-demo behavioral
correspondences WITHOUT physical GT, task labels, episode overlap, or future information,
and whether discovered correspondences support 4-point vector analogy:
    z_hat(B_2) = z(B_1) + (z(A_2) - z(A_1))

Strict Anti-Leakage Guarantees:
  1. Discovery uses ONLY current window representations at time t (`B_1`, `A_1`) from
     STRICTLY DIFFERENT EPISODES (`global_ep_id(A_1) != global_ep_id(B_1)`).
  2. ZERO future frames (`B_2`, `A_2`), ZERO Reuse Utility U (which depends on future target),
     ZERO task/scene labels, and ZERO physical GT enter discovery!
  3. Only AFTER `A_1` is selected from the donor demo memory bank is donor `A`'s stored next
     window `A_2` looked up to compute `Δz_A = z(A_2) - z(A_1)`.
  4. Evaluated under TWO realistic deployment regimes:
       - `cross_episode`: all other held-out episodes in dataset (mixed same-scene + cross-scene)
       - `leave_one_scene_out`: donor memory bank contains ONLY other scenes (`scene(A) != scene(B)`),
         simulating strict deployment in a brand-new unseen scene!
  5. Plus Wrist-Masked Discovery stress test (camera-1 strictly masked in Transformer attention)
     and 3-Way Root-Cause Failure Decomposition (Encoder Geometry vs Discovery Error vs Non-Additivity).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37_metric_calibration.audit_eval import _encode_single_cam_masked_wrist
from e38.edge_audit_e38 import load_e38_model
from e38.model import make_static_twin

from e39.analogy_audit import (
    DATASET_NAMES,
    EVAL_BANK_NPZ,
    EVAL_CLIPS_NPZ,
    EVAL_META_JSON,
    EXP_C_DIR,
    MODEL_SPECS,
    STAGE_NAMES,
    STATIC_ALPHA,
    ensure_dirs,
)
from e39.analogy_audit.exp_b_analogy import (
    _ep_clustered_bootstrap,
    _safe_unit,
    encode_eval_bank,
)

EXP_C_SEED = 39300


def _select_query_transitions(
    bank: Dict[str, np.ndarray], ds_idx: int, max_queries: int = 800, seed: int = EXP_C_SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(q_w1, q_w2, bank_w1, bank_w2)` for dataset `ds_idx` (all non-static consecutive transitions)."""
    rng = np.random.default_rng(seed + ds_idx * 37)
    ds_mask = bank["ds_id"] == ds_idx
    next_idx = bank["next_idx"]
    is_static = bank["is_static"]

    bw1 = np.flatnonzero(ds_mask & (next_idx >= 0))
    bw2 = next_idx[bw1]
    act = ~((is_static[bw1] == 1) & (is_static[bw2] == 1))
    bw1, bw2 = bw1[act], bw2[act]

    # Balanced 50/50 stage-changed vs same-stage query sample (deterministic across all models!)
    st_chg = bank["manip_stage"][bw1] != bank["manip_stage"][bw2]
    idx_yes = np.flatnonzero(st_chg)
    idx_no = np.flatnonzero(~st_chg)
    rng.shuffle(idx_yes)
    rng.shuffle(idx_no)
    n_y = min(len(idx_yes), max_queries // 2)
    n_n = min(len(idx_no), max_queries - n_y)
    if n_y + n_n < max_queries:
        n_y = min(len(idx_yes), max_queries - n_n)
    q_loc = np.concatenate([idx_yes[:n_y], idx_no[:n_n]])
    rng.shuffle(q_loc)
    return bw1[q_loc], bw2[q_loc], bw1, bw2


def _build_pools_for_exp_c(
    bank: Dict[str, np.ndarray],
    ds_idx: int,
    q_w1: np.ndarray,
    q_w2: np.ndarray,
    seed: int = EXP_C_SEED + 700,
) -> Dict[str, List[np.ndarray]]:
    """Build method-identical candidate pools for Exp C queries (`b2` at index 0; `b1` excluded)."""
    rng = np.random.default_rng(seed + ds_idx * 17)
    ds_all = np.flatnonzero(bank["ds_id"] == ds_idx)
    ep_arr = bank["global_ep_id"]
    sc_arr = bank["scene_id"]
    rt_arr = bank["rel_time"]

    ep_to_w = {int(ge): ds_all[ep_arr[ds_all] == ge] for ge in np.unique(ep_arr[ds_all])}
    sc_to_w = {int(sc): ds_all[sc_arr[ds_all] == sc] for sc in np.unique(sc_arr[ds_all])}

    pools: Dict[str, List[np.ndarray]] = {
        "same_episode": [],
        "same_scene_64": [],
        "same_scene_time_32": [],
        "global_hard_256": [],
    }
    for b1, b2 in zip(q_w1, q_w2):
        b1_i, b2_i = int(b1), int(b2)
        b_ep = int(ep_arr[b1_i])
        b_sc = int(sc_arr[b1_i])
        b2_rt = float(rt_arr[b2_i])

        ep_w = [int(w) for w in ep_to_w[b_ep] if int(w) not in (b1_i, b2_i)]
        pools["same_episode"].append(np.array([b2_i] + ep_w, dtype=np.int64))

        sc_other = np.array(
            [int(w) for w in sc_to_w[b_sc] if int(w) not in (b1_i, b2_i) and int(ep_arr[w]) != b_ep],
            dtype=np.int64,
        )
        need = max(0, 64 - 1 - len(ep_w))
        pick_sc = rng.choice(sc_other, size=min(need, len(sc_other)), replace=False).tolist() if need > 0 else []
        pools["same_scene_64"].append(np.array(([b2_i] + ep_w + pick_sc)[:64], dtype=np.int64))

        sc_t = np.array(
            [
                int(w)
                for w in sc_to_w[b_sc]
                if int(w) not in (b1_i, b2_i) and abs(float(rt_arr[w]) - b2_rt) <= 0.15
            ],
            dtype=np.int64,
        )
        pick_st = rng.choice(sc_t, size=min(31, len(sc_t)), replace=False).tolist() if len(sc_t) > 0 else []
        pools["same_scene_time_32"].append(np.array([b2_i] + pick_st, dtype=np.int64))

        glob_other = ds_all[(ep_arr[ds_all] != b_ep)]
        need_gh = max(0, 256 - 1 - len(ep_w))
        pick_gh = rng.choice(glob_other, size=min(need_gh, len(glob_other)), replace=False).tolist()
        pools["global_hard_256"].append(np.array(([b2_i] + ep_w + pick_gh)[:256], dtype=np.int64))

    return pools


def _discover_donors(
    S_router: torch.Tensor,   # (Q, M)
    C_raw: torch.Tensor,      # (Q, M)
    C_dyn: torch.Tensor,      # (Q, M)
    S_router_T: torch.Tensor, # (M, Q) reverse router score (bank -> query) for mutual check
    valid_mask: torch.Tensor, # (Q, M) bool (ep(A)!=ep(B), plus scene(A)!=scene(B) if LOSO)
    K_inter: int = 32,
    K_avg: int = 5,
) -> Dict[str, Any]:
    """Run strictly causal unsupervised correspondence discovery from current-window scores ONLY!"""
    Q, M = S_router.shape
    neg_inf = -1e9
    Sr = S_router.masked_fill(~valid_mask, neg_inf)
    Cr = C_raw.masked_fill(~valid_mask, neg_inf)
    Cd = C_dyn.masked_fill(~valid_mask, neg_inf)

    # Top-1 and Top-5 for Router, RawCos, DynCos
    r_top5 = torch.topk(Sr, k=K_avg, dim=1).indices.cpu().numpy()
    c_top5 = torch.topk(Cr, k=K_avg, dim=1).indices.cpu().numpy()
    d_top5 = torch.topk(Cd, k=K_avg, dim=1).indices.cpu().numpy()

    # Top-K masks for intersections (Router ∩ RawCos, Router ∩ DynCos, Mutual Router)
    r_topK = torch.topk(Sr, k=K_inter, dim=1).indices.cpu().numpy()
    c_topK = torch.topk(Cr, k=K_inter, dim=1).indices.cpu().numpy()
    d_topK = torch.topk(Cd, k=K_inter, dim=1).indices.cpu().numpy()

    # Reverse Top-K for Mutual Router (each bank item's Top-K queries, still strictly current windows!)
    Sr_rev = S_router_T.masked_fill(~valid_mask.T, neg_inf)
    rev_topK = torch.topk(Sr_rev, k=min(K_inter, Q), dim=1).indices.cpu().numpy()
    rev_sets = [set(row.tolist()) for row in rev_topK]

    # Build consensus selections (recording exact coverage + clean fallback to top-1 RawCos/Router)
    def _build_inter(top_a: np.ndarray, top_b: np.ndarray, fallback_top5: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        top1 = np.zeros(Q, dtype=np.int64)
        top5 = np.zeros((Q, K_avg), dtype=np.int64)
        covered = np.zeros(Q, dtype=bool)
        for q in range(Q):
            rank_a = {int(m): rk for rk, m in enumerate(top_a[q])}
            rank_b = {int(m): rk for rk, m in enumerate(top_b[q])}
            inter = sorted(set(rank_a.keys()) & set(rank_b.keys()), key=lambda m: rank_a[m] + rank_b[m])
            if inter:
                covered[q] = True
                top1[q] = inter[0]
                if len(inter) >= K_avg:
                    top5[q] = inter[:K_avg]
                else:
                    # Pad remaining slots with consensus elements (cyclic) or top_a/b? Keep pure consensus by repeating!
                    pad_l = inter + [inter[i % len(inter)] for i in range(K_avg - len(inter))]
                    top5[q] = pad_l[:K_avg]
            else:
                top1[q] = fallback_top5[q, 0]
                top5[q] = fallback_top5[q]
        return top1, top5, covered

    rc_top1, rc_top5, rc_cov = _build_inter(r_topK, c_topK, c_top5)
    rd_top1, rd_top5, rd_cov = _build_inter(r_topK, d_topK, d_top5)

    # Mutual Router
    mut_top1 = np.zeros(Q, dtype=np.int64)
    mut_top5 = np.zeros((Q, K_avg), dtype=np.int64)
    mut_cov = np.zeros(Q, dtype=bool)
    for q in range(Q):
        muts = [int(m) for m in r_topK[q] if q in rev_sets[int(m)]]
        if muts:
            mut_cov[q] = True
            mut_top1[q] = muts[0]
            pad_l = muts + [muts[i % len(muts)] for i in range(K_avg - len(muts))]
            mut_top5[q] = pad_l[:K_avg]
        else:
            mut_top1[q] = r_top5[q, 0]
            mut_top5[q] = r_top5[q]

    return {
        "router_top1": {"idx": r_top5[:, :1], "covered": np.ones(Q, dtype=bool)},
        "router_top5_avg": {"idx": r_top5, "covered": np.ones(Q, dtype=bool)},
        "rawcos_top1": {"idx": c_top5[:, :1], "covered": np.ones(Q, dtype=bool)},
        "rawcos_top5_avg": {"idx": c_top5, "covered": np.ones(Q, dtype=bool)},
        "dyncos_top1": {"idx": d_top5[:, :1], "covered": np.ones(Q, dtype=bool)},
        "dyncos_top5_avg": {"idx": d_top5, "covered": np.ones(Q, dtype=bool)},
        "router_inter_rawcos_top1": {"idx": rc_top1[:, None], "covered": rc_cov},
        "router_inter_rawcos_avg": {"idx": rc_top5, "covered": rc_cov},
        "router_inter_dyncos_top1": {"idx": rd_top1[:, None], "covered": rd_cov},
        "router_inter_dyncos_avg": {"idx": rd_top5, "covered": rd_cov},
        "mutual_router_top1": {"idx": mut_top1[:, None], "covered": mut_cov},
    }


def _eval_offline_physical_accuracy(
    bank: Dict[str, np.ndarray],
    q_w1: np.ndarray,
    q_w2: np.ndarray,
    a_w1: np.ndarray,
    a_w2: np.ndarray,
    ep_q: np.ndarray,
    mask_sub: Optional[np.ndarray] = None,
    seed: int = 39320,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Strictly OFFLINE physical audit of discovered pairs `(A_1 -> A_2)` vs `(B_1 -> B_2)`."""
    Q = len(q_w1)
    uc_b, _ = _safe_unit(bank["dpos_seq"][q_w1].reshape(Q, -1), 1e-3)
    uc_a, _ = _safe_unit(bank["dpos_seq"][a_w1].reshape(Q, -1), 1e-3)
    uf_b, _ = _safe_unit(bank["dpos_seq"][q_w2].reshape(Q, -1), 1e-3)
    uf_a, _ = _safe_unit(bank["dpos_seq"][a_w2].reshape(Q, -1), 1e-3)
    udv_b, vb = _safe_unit(bank["dpos_net"][q_w2] - bank["dpos_net"][q_w1], 1e-3)
    udv_a, va = _safe_unit(bank["dpos_net"][a_w2] - bank["dpos_net"][a_w1], 1e-3)

    cur_traj = (uc_b * uc_a).sum(axis=-1)
    fut_traj = (uf_b * uf_a).sum(axis=-1)
    dv_cos = np.where(vb & va, (udv_b * udv_a).sum(axis=-1), 0.0)

    same_st1 = bank["manip_stage"][q_w1] == bank["manip_stage"][a_w1]
    same_st2 = bank["manip_stage"][q_w2] == bank["manip_stage"][a_w2]
    same_g1 = bank["grip_bin"][q_w1] == bank["grip_bin"][a_w1]
    same_g2 = bank["grip_bin"][q_w2] == bank["grip_bin"][a_w2]
    same_sc = bank["scene_id"][q_w1] == bank["scene_id"][a_w1]
    donor_stat = bank["is_static"][a_w1] == 1

    cur_match = same_st1 & same_g1 & (cur_traj > 0.35)
    fut_match = same_st2 & same_g2 & (fut_traj > 0.35)
    both_match = cur_match & fut_match
    trans_match = same_st1 & same_st2 & (dv_cos > 0.35)

    m = np.ones(Q, dtype=bool) if mask_sub is None else mask_sub
    if int(m.sum()) == 0:
        return {"n": 0}, {}

    stats = {
        "n": int(m.sum()),
        "cur_phys_match_pct": _ep_clustered_bootstrap(cur_match[m].astype(np.float64) * 100.0, ep_q[m], seed=seed),
        "fut_phys_match_pct": _ep_clustered_bootstrap(fut_match[m].astype(np.float64) * 100.0, ep_q[m], seed=seed + 1),
        "both_cur_fut_match_pct": _ep_clustered_bootstrap(both_match[m].astype(np.float64) * 100.0, ep_q[m], seed=seed + 2),
        "same_stage_trans_pct": round(100.0 * float((same_st1 & same_st2)[m].mean()), 2),
        "trans_dv_match_pct": round(100.0 * float(trans_match[m].mean()), 2),
        "cur_traj_cos_mean": round(float(cur_traj[m].mean()), 4),
        "fut_traj_cos_mean": round(float(fut_traj[m].mean()), 4),
        "dv_phys_cos_mean": round(float(dv_cos[m].mean()), 4),
        "same_scene_pct": round(100.0 * float(same_sc[m].mean()), 2),
        "donor_static_pct": round(100.0 * float(donor_stat[m].mean()), 2),
    }
    flags = {
        "cur_match": cur_match,
        "fut_match": fut_match,
        "both_match": both_match,
        "same_scene": same_sc,
        "cur_traj": cur_traj,
        "fut_traj": fut_traj,
        "dv_cos": dv_cos,
    }
    return stats, flags


def _eval_analogy_from_donors(
    Z: torch.Tensor,
    bank: Dict[str, np.ndarray],
    q_w1: np.ndarray,
    q_w2: np.ndarray,
    donor_w1: np.ndarray,  # (Q, K_d)
    donor_w2: np.ndarray,  # (Q, K_d)
    pools: Dict[str, List[np.ndarray]],
    ep_q: np.ndarray,
    mask_sub: Optional[np.ndarray] = None,
    seed: int = 39340,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute 4-point analogy `z_hat(B_2) = z(B_1) + mean_k(z(A_2^k) - z(A_1^k))` and evaluate on all pools."""
    Q = len(q_w1)
    dev = Z.device
    Zf = Z.float()
    Zu = F.normalize(Zf, dim=-1, eps=1e-6)

    b1_t = torch.from_numpy(q_w1).to(dev)
    b2_t = torch.from_numpy(q_w2).to(dev)
    a1_t = torch.from_numpy(donor_w1).to(dev)  # (Q, K_d)
    a2_t = torch.from_numpy(donor_w2).to(dev)  # (Q, K_d)

    zb1 = Zf[b1_t]
    zb2 = Zf[b2_t]
    dz_b = zb2 - zb1
    dz_a = (Zf[a2_t] - Zf[a1_t]).mean(dim=1)  # (Q, D)

    dcos = (F.normalize(dz_a, dim=-1, eps=1e-6) * F.normalize(dz_b, dim=-1, eps=1e-6)).sum(dim=-1).cpu().numpy()
    res_ratio = ((zb1 + dz_a - zb2).norm(dim=-1) / dz_b.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

    q_u = F.normalize(zb1 + dz_a, dim=-1, eps=1e-6)
    m = np.ones(Q, dtype=bool) if mask_sub is None else mask_sub

    pool_out: Dict[str, Any] = {}
    same_ep_rk = np.zeros(Q, dtype=np.float64)
    for pname, plist in pools.items():
        ranks = np.zeros(Q, dtype=np.float64)
        for qi, p_np in enumerate(plist):
            p_t = torch.from_numpy(p_np).to(dev)
            sc = Zu[p_t] @ q_u[qi]
            ranks[qi] = float((sc > sc[0]).sum().item()) + 1.0
        r1 = (ranks <= 1.0).astype(np.float64) * 100.0
        r5 = (ranks <= 5.0).astype(np.float64) * 100.0
        mrr = 1.0 / ranks
        if pname == "same_episode":
            same_ep_rk = ranks
        pool_out[pname] = {
            "r1_pct": _ep_clustered_bootstrap(r1[m], ep_q[m], seed=seed),
            "r5_pct": _ep_clustered_bootstrap(r5[m], ep_q[m], seed=seed + 1),
            "mrr": _ep_clustered_bootstrap(mrr[m], ep_q[m], seed=seed + 2),
        }

    # Symmetric past vs future 2AFC
    prev_arr = bank["prev_idx"]
    hp = np.array([prev_arr[int(b)] >= 0 for b in q_w1], dtype=bool) & m
    beat_past = {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n": 0}
    if int(hp.sum()) >= 20:
        hp_i = np.flatnonzero(hp)
        b0_t = torch.tensor([int(prev_arr[int(q_w1[i])]) for i in hp_i], device=dev)
        win = ((q_u[hp_i] * Zu[b2_t[hp_i]]).sum(dim=-1) > (q_u[hp_i] * Zu[b0_t]).sum(dim=-1)).float().cpu().numpy() * 100.0
        beat_past = _ep_clustered_bootstrap(win, ep_q[hp_i], seed=seed + 10)

    res = {
        "n": int(m.sum()),
        "latent_delta_cos": _ep_clustered_bootstrap(dcos[m], ep_q[m], seed=seed + 15),
        "eucl_residual_ratio": _ep_clustered_bootstrap(res_ratio[m], ep_q[m], seed=seed + 16),
        "eucl_closer_than_B1_pct": round(100.0 * float((res_ratio[m] < 1.0).mean()), 2) if int(m.sum()) > 0 else float("nan"),
        "beat_past_W0_pct": beat_past,
        "pools": pool_out,
    }
    return res, {"same_ep_rk": same_ep_rk, "dcos": dcos, "res_ratio": res_ratio}


def _eval_additivity_vs_linear_and_reuse_pred(
    fm: Any,
    Z_raw: torch.Tensor,
    D_a05: torch.Tensor,
    C0: torch.Tensor,
    clips: np.ndarray,
    bank: Dict[str, np.ndarray],
    q_w1: np.ndarray,
    q_w2: np.ndarray,
    ora_w1_ss: np.ndarray,
    ora_w2_ss: np.ndarray,
    ora_w1_xs: np.ndarray,
    ora_w2_xs: np.ndarray,
    pools: Dict[str, List[np.ndarray]],
    device: torch.device,
) -> Dict[str, Any]:
    """3-Way Root-Cause Failure Decomposition (Key Question #5):

    Directly tests on Oracle physical correspondences (Discovery Error = 0):
      1. Same-Scene Oracle vs Cross-Scene Oracle Δcos & residual ratio -> isolates Scene Entanglement!
      2. Unweighted Vector Addition `z(B1) + Δz_A` vs Optimal Scalar `z(B1) + λ*Δz_A` vs
         5-Fold Episode-CV Ridge Linear Map `W1 z(B1) + W2 Δz_A + b` vs
         5-Fold CV Affine Self-Dynamics `W1 z(B1) + b` (ZERO donor!) -> isolates Non-Additivity & Norm/Drift!
      3. Frozen E38 Reuse Predictor `f_psi(ctx(B1), d(A1))` vs Null Predictor `f_psi(ctx(B1), 0)`
         on predicting the model's native future target `y(B2)` -> verifies whether nonlinear
         context-conditioned prediction succeeds where simple vector addition fails!
    """
    Q = len(q_w1)
    Zf = Z_raw.float()
    Zu = F.normalize(Zf, dim=-1, eps=1e-6)
    ep_q = bank["global_ep_id"][q_w1]
    b1_t = torch.from_numpy(q_w1).to(device)
    b2_t = torch.from_numpy(q_w2).to(device)
    zb1, zb2 = Zf[b1_t], Zf[b2_t]
    dz_b = zb2 - zb1

    out: Dict[str, Any] = {}
    for tag, aw1, aw2 in (("same_scene_oracle", ora_w1_ss, ora_w2_ss), ("cross_scene_oracle", ora_w1_xs, ora_w2_xs)):
        a1_t = torch.from_numpy(aw1).to(device)
        a2_t = torch.from_numpy(aw2).to(device)
        dz_a = Zf[a2_t] - Zf[a1_t]
        dcos = (F.normalize(dz_a, dim=-1, eps=1e-6) * F.normalize(dz_b, dim=-1, eps=1e-6)).sum(dim=-1).cpu().numpy()
        res1 = ((zb1 + dz_a - zb2).norm(dim=-1) / dz_b.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

        # Optimal global scalar λ minimizing ||zb1 + λ dz_a - zb2||^2
        lam_opt = float((dz_a * dz_b).sum().item() / max(float((dz_a * dz_a).sum().item()), 1e-6))
        res_opt = ((zb1 + lam_opt * dz_a - zb2).norm(dim=-1) / dz_b.norm(dim=-1).clamp_min(1e-6)).cpu().numpy()

        # 5-fold episode-grouped CV Ridge predictors of Δz_B:
        #   (a) self_only:    predict Δz_B from [z(B1), 1] (zero donor — measures OU mean-reversion / drift!)
        #   (b) self_plus_dA: predict Δz_B from [z(B1), Δz_A, 1] (linearly transforms Δz_A!)
        uniq_ep = np.unique(ep_q)
        rng_f = np.random.default_rng(39399)
        perm_ep = rng_f.permutation(uniq_ep)
        ep_to_fold = {int(e): i % 5 for i, e in enumerate(perm_ep)}
        folds = np.array([ep_to_fold[int(e)] for e in ep_q], dtype=np.int64)

        X_self = zb1
        X_both = torch.cat([zb1, dz_a], dim=-1)
        Y_dz = dz_b

        pred_self = torch.zeros_like(Y_dz)
        pred_both = torch.zeros_like(Y_dz)
        for fi in range(5):
            tr = torch.from_numpy(folds != fi).to(device)
            te = torch.from_numpy(folds == fi).to(device)
            for Xm, Pout, reg in ((X_self, pred_self, 100.0), (X_both, pred_both, 200.0)):
                Xtr = Xm[tr]
                Ytr = Y_dz[tr]
                mu_x = Xtr.mean(dim=0, keepdim=True)
                mu_y = Ytr.mean(dim=0, keepdim=True)
                Xc = Xtr - mu_x
                Yc = Ytr - mu_y
                # Dual ridge (N_tr x N_tr) — super fast when N_tr ~ 640 < D=3072!
                K = Xc @ Xc.T + reg * torch.eye(Xc.shape[0], device=device)
                alpha = torch.linalg.solve(K, Yc)
                Pout[te] = ((Xm[te] - mu_x) @ Xc.T) @ alpha + mu_y

        def _same_ep_r1_mrr(z_pred: torch.Tensor) -> Tuple[float, float]:
            qu = F.normalize(z_pred, dim=-1, eps=1e-6)
            r1s, mrrs = [], []
            for qi, p_np in enumerate(pools["same_episode"]):
                p_t = torch.from_numpy(p_np).to(device)
                sc = Zu[p_t] @ qu[qi]
                rk = float((sc > sc[0]).sum().item()) + 1.0
                r1s.append(100.0 if rk <= 1.0 else 0.0)
                mrrs.append(1.0 / rk)
            return round(float(np.mean(r1s)), 2), round(float(np.mean(mrrs)), 4)

        r1_knn, mrr_knn = _same_ep_r1_mrr(zb1)
        r1_add, mrr_add = _same_ep_r1_mrr(zb1 + dz_a)
        r1_opt, mrr_opt = _same_ep_r1_mrr(zb1 + lam_opt * dz_a)
        r1_self, mrr_self = _same_ep_r1_mrr(zb1 + pred_self)
        r1_both, mrr_both = _same_ep_r1_mrr(zb1 + pred_both)

        var_dz = float((dz_b - dz_b.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        r2_add = round(float(1.0 - (dz_a - dz_b).square().mean().item() / var_dz), 4)
        r2_opt = round(float(1.0 - (lam_opt * dz_a - dz_b).square().mean().item() / var_dz), 4)
        r2_self = round(float(1.0 - (pred_self - dz_b).square().mean().item() / var_dz), 4)
        r2_both = round(float(1.0 - (pred_both - dz_b).square().mean().item() / var_dz), 4)

        out[tag] = {
            "delta_cos_mean": round(float(dcos.mean()), 4),
            "eucl_res_ratio_lam1": round(float(res1.mean()), 4),
            "lam_opt_scalar": round(lam_opt, 4),
            "eucl_res_ratio_lam_opt": round(float(res_opt.mean()), 4),
            "delta_r2_add_lam1": r2_add,
            "delta_r2_add_lam_opt": r2_opt,
            "delta_r2_cv_ridge_self_only": r2_self,
            "delta_r2_cv_ridge_self_plus_dA": r2_both,
            "same_ep_r1_knn": r1_knn,
            "same_ep_r1_add_lam1": r1_add,
            "same_ep_r1_add_lam_opt": r1_opt,
            "same_ep_r1_cv_self_only": r1_self,
            "same_ep_r1_cv_self_plus_dA": r1_both,
            "same_ep_mrr_knn": mrr_knn,
            "same_ep_mrr_add_lam1": mrr_add,
            "same_ep_mrr_add_lam_opt": mrr_opt,
            "same_ep_mrr_cv_self_only": mrr_self,
            "same_ep_mrr_cv_self_plus_dA": mrr_both,
        }

    # Check frozen nonlinear Reuse Predictor gain on cross-scene Oracle donor vs Null!
    with torch.inference_mode():
        rm = fm.reuse_module
        rm.eval()
        ctx_l, tgt_l = [], []
        for s in range(0, Q, 128):
            e = min(s + 128, Q)
            cc = torch.from_numpy(clips[q_w1[s:e]]).to(device=device, dtype=torch.float32)
            cf = torch.from_numpy(clips[q_w2[s:e]]).to(device=device, dtype=torch.float32)
            anc = fm.encode_e38_anchor_signals(cc, None, cf, None)
            ctx_l.append(anc["ctx_reuse"])
            tgt_l.append(anc["tgt_reuse"])
        ctx_q = torch.cat(ctx_l, dim=0)
        tgt_q = torch.cat(tgt_l, dim=0)
        d_in = D_a05 if fm.dynamic_input else Z_raw
        d_ora_xs = d_in[torch.from_numpy(ora_w1_xs).to(device)].float()
        d_zero = torch.zeros_like(d_ora_xs)
        pred_null = rm.forward_pred(ctx_q.float(), d_zero)
        pred_ora = rm.forward_pred(ctx_q.float(), d_ora_xs)
        tvar = float((tgt_q - tgt_q.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
        out["nonlinear_reuse_pred_xscene_oracle"] = {
            "r2_null": round(float(1.0 - (pred_null - tgt_q).square().mean().item() / tvar), 4),
            "r2_with_xscene_oracle_donor": round(float(1.0 - (pred_ora - tgt_q).square().mean().item() / tvar), 4),
            "mean_utility_gain": round(
                float((rm.per_sample_pred_loss(pred_null, tgt_q) - rm.per_sample_pred_loss(pred_ora, tgt_q)).mean().item()),
                5,
            ),
        }
    return out


def run_exp_c_for_model(model_key: str, device: torch.device) -> Dict[str, Any]:
    t0 = time.monotonic()
    ensure_dirs()
    spec = MODEL_SPECS[model_key]
    ckpt_path = Path(str(spec["ckpt"]))
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    bank = dict(np.load(EVAL_BANK_NPZ, allow_pickle=False))
    clips = np.load(EVAL_CLIPS_NPZ, allow_pickle=False)["clips"]
    meta = json.loads(EVAL_META_JSON.read_text())
    samples_meta = meta["samples"]

    fm, pl = load_e38_model(ckpt_path, str(spec["e38_variant"]), device)
    enc = encode_eval_bank(fm, clips, device)
    Z_raw = enc["Z_raw"]
    C0 = enc["C0"]
    D_a05 = enc["D_a05"]
    D_in = D_a05 if fm.dynamic_input else Z_raw

    rm = fm.reuse_module
    rm.eval()
    temp = rm.log_temp.exp().clamp(0.05, 0.5)

    # Also compute wrist-masked representations for E38-B strict no-wrist discovery check!
    Z_raw_mw, D_a05_mw = None, None
    if model_key == "e38_b":
        pad_false = np.zeros((len(clips), clips.shape[1]), dtype=bool)
        Z_raw_mw = _encode_single_cam_masked_wrist(fm.local_encoder, clips, pad_false, device)
        st_all = np.broadcast_to(clips[:, :1, :, :], clips.shape).copy()
        C0_mw = _encode_single_cam_masked_wrist(fm.anchor_encoder, st_all, pad_false, device)
        D_a05_mw = Z_raw_mw - STATIC_ALPHA * C0_mw

    out: Dict[str, Any] = {
        "model_key": model_key,
        "label": str(spec["label"]),
        "ckpt": str(ckpt_path),
        "step": int(pl.get("step", -1)),
        "dynamic_input": bool(fm.dynamic_input),
        "dynamic_target": bool(fm.dynamic_target),
        "datasets": {},
    }

    for ds_idx, ds_name in enumerate(DATASET_NAMES):
        q_w1, q_w2, b_w1, b_w2 = _select_query_transitions(bank, ds_idx, max_queries=800)
        pools = _build_pools_for_exp_c(bank, ds_idx, q_w1, q_w2)
        Q, M = len(q_w1), len(b_w1)
        ep_q = bank["global_ep_id"][q_w1]
        ep_b = bank["global_ep_id"][b_w1]
        sc_q = bank["scene_id"][q_w1]
        sc_b = bank["scene_id"][b_w1]

        # Precompute strictly causal (current-window ONLY!) pairwise scores (Q, M)
        q_t = torch.from_numpy(q_w1).to(device)
        b_t = torch.from_numpy(b_w1).to(device)
        with torch.inference_mode():
            qn = F.normalize(rm.q_proj(D_in[q_t].float()), dim=-1, eps=1e-6)
            kn = F.normalize(rm.k_proj(D_in[b_t].float()), dim=-1, eps=1e-6)
            S_router = (qn @ kn.T) / temp
            # Reverse router scores (bank -> query) for mutual check (still strictly current windows!)
            qn_b = F.normalize(rm.q_proj(D_in[b_t].float()), dim=-1, eps=1e-6)
            kn_q = F.normalize(rm.k_proj(D_in[q_t].float()), dim=-1, eps=1e-6)
            S_router_T = (qn_b @ kn_q.T) / temp

            C_raw = F.normalize(Z_raw[q_t].float(), dim=-1, eps=1e-6) @ F.normalize(Z_raw[b_t].float(), dim=-1, eps=1e-6).T
            C_dyn = F.normalize(D_a05[q_t].float(), dim=-1, eps=1e-6) @ F.normalize(D_a05[b_t].float(), dim=-1, eps=1e-6).T

        # Precompute offline physical GT similarity matrix (Q, M) EXCLUSIVELY for Oracle upper bound!
        uc_q, _ = _safe_unit(bank["dpos_seq"][q_w1].reshape(Q, -1), 1e-3)
        uc_b, _ = _safe_unit(bank["dpos_seq"][b_w1].reshape(M, -1), 1e-3)
        uf_q, _ = _safe_unit(bank["dpos_seq"][q_w2].reshape(Q, -1), 1e-3)
        uf_b, _ = _safe_unit(bank["dpos_seq"][b_w2].reshape(M, -1), 1e-3)
        udv_q, vq = _safe_unit(bank["dpos_net"][q_w2] - bank["dpos_net"][q_w1], 1e-3)
        udv_b, vb = _safe_unit(bank["dpos_net"][b_w2] - bank["dpos_net"][b_w1], 1e-3)
        S_dv_phys = udv_q @ udv_b.T
        S_dv_phys[~vq, :] = 0.0
        S_dv_phys[:, ~vb] = 0.0
        same_st_both = (
            (bank["manip_stage"][q_w1][:, None] == bank["manip_stage"][b_w1][None, :])
            & (bank["manip_stage"][q_w2][:, None] == bank["manip_stage"][b_w2][None, :])
            & (bank["grip_bin"][q_w1][:, None] == bank["grip_bin"][b_w1][None, :])
        ).astype(np.float32)
        S_phys = 0.30 * (uc_q @ uc_b.T) + 0.30 * (uf_q @ uf_b.T) + 0.25 * S_dv_phys + 0.50 * same_st_both

        # Valid masks for the two realistic banks
        mask_xep_np = ep_q[:, None] != ep_b[None, :]
        mask_loso_np = mask_xep_np & (sc_q[:, None] != sc_b[None, :])
        mask_samesc_np = mask_xep_np & (sc_q[:, None] == sc_b[None, :])

        # Precompute Oracle best donor for same-scene and leave-one-scene-out (for decomposition!)
        ora_xs_loc = np.argmax(np.where(mask_loso_np, S_phys, -1e9), axis=1)
        ora_ss_loc = np.argmax(np.where(mask_samesc_np, S_phys, -1e9), axis=1)
        ora_xep_loc = np.argmax(np.where(mask_xep_np, S_phys, -1e9), axis=1)

        ds_out: Dict[str, Any] = {"n_queries": Q, "n_bank_transitions": M, "regimes": {}}

        for reg_name, vmask_np, ora_loc in (
            ("cross_episode", mask_xep_np, ora_xep_loc),
            ("leave_one_scene_out", mask_loso_np, ora_xs_loc),
        ):
            vmask_t = torch.from_numpy(vmask_np).to(device)
            disc = _discover_donors(S_router, C_raw, C_dyn, S_router_T, vmask_t, K_inter=32, K_avg=5)

            # Random donor baseline (5 seeds)
            rng_sh = np.random.default_rng(EXP_C_SEED + ds_idx * 99 + (0 if reg_name == "cross_episode" else 500))
            shuf_locs = np.zeros((5, Q), dtype=np.int64)
            for si in range(5):
                for qi in range(Q):
                    opts = np.flatnonzero(vmask_np[qi])
                    shuf_locs[si, qi] = int(rng_sh.choice(opts))

            reg_out: Dict[str, Any] = {"methods": {}, "baselines": {}}

            # Baselines: cos_knn_B1 (zero delta), shuffled_delta, oracle_phys_best
            for rname, Zt in (("raw", Z_raw), ("dyn", D_a05)):
                # cos_knn_B1: donor = b1 -> delta = 0
                knn_res, knn_pq = _eval_analogy_from_donors(
                    Zt, bank, q_w1, q_w2, q_w1[:, None], q_w1[:, None], pools, ep_q
                )
                ora_res, _ = _eval_analogy_from_donors(
                    Zt, bank, q_w1, q_w2, b_w1[ora_loc][:, None], b_w2[ora_loc][:, None], pools, ep_q
                )
                # Shuffled delta averaged over 5 seeds
                sh_r1s = defaultdict(list)
                sh_mrrs = defaultdict(list)
                sh_dcos = []
                for si in range(5):
                    sr, spq = _eval_analogy_from_donors(
                        Zt, bank, q_w1, q_w2, b_w1[shuf_locs[si]][:, None], b_w2[shuf_locs[si]][:, None], pools, ep_q
                    )
                    sh_dcos.append(spq["dcos"])
                    for pn in pools:
                        sh_r1s[pn].append(sr["pools"][pn]["r1_pct"]["mean"])
                        sh_mrrs[pn].append(sr["pools"][pn]["mrr"]["mean"])
                sh_summary = {
                    "latent_delta_cos_mean": round(float(np.mean(sh_dcos)), 4),
                    "pools": {
                        pn: {"r1_pct_mean": round(float(np.mean(sh_r1s[pn])), 2), "mrr_mean": round(float(np.mean(sh_mrrs[pn])), 4)}
                        for pn in pools
                    },
                }
                reg_out["baselines"][rname] = {
                    "cos_knn_B1": knn_res,
                    "shuffled_delta": sh_summary,
                    "oracle_phys_best": ora_res,
                }
            ora_phys, _ = _eval_offline_physical_accuracy(bank, q_w1, q_w2, b_w1[ora_loc], b_w2[ora_loc], ep_q)
            reg_out["baselines"]["oracle_phys_audit"] = ora_phys

            # Evaluate every unsupervised discovery method
            case_store: Dict[str, Any] = {}
            for mname, dpack in disc.items():
                d_idx = dpack["idx"]  # (Q, K_d)
                cov = dpack["covered"]
                aw1 = b_w1[d_idx]
                aw2 = b_w2[d_idx]

                # Offline physical audit on top-1 donor (and covered subset if consensus!)
                phys_all, pflags = _eval_offline_physical_accuracy(bank, q_w1, q_w2, aw1[:, 0], aw2[:, 0], ep_q)
                phys_cov = (
                    _eval_offline_physical_accuracy(bank, q_w1, q_w2, aw1[:, 0], aw2[:, 0], ep_q, mask_sub=cov)[0]
                    if not np.all(cov)
                    else phys_all
                )

                m_out: Dict[str, Any] = {
                    "coverage_pct": round(100.0 * float(cov.mean()), 2),
                    "phys_all": phys_all,
                    "phys_covered_only": phys_cov,
                    "analogy": {},
                }
                for rname, Zt in (("raw", Z_raw), ("dyn", D_a05)):
                    an_all, pq = _eval_analogy_from_donors(Zt, bank, q_w1, q_w2, aw1, aw2, pools, ep_q)
                    an_cov = (
                        _eval_analogy_from_donors(Zt, bank, q_w1, q_w2, aw1, aw2, pools, ep_q, mask_sub=cov)[0]
                        if (not np.all(cov)) and int(cov.sum()) >= 20
                        else None
                    )
                    # Discovery-quality stratification: physically CORRECT vs physically WRONG subset!
                    bm = pflags["both_match"]
                    ss_f = pflags["same_scene"]
                    strat: Dict[str, Any] = {}
                    for sname, sm in (
                        ("phys_correct", bm),
                        ("phys_wrong", ~bm),
                        ("discovered_same_scene", ss_f),
                        ("discovered_cross_scene", ~ss_f),
                    ):
                        if int(sm.sum()) >= 15:
                            rk = pq["same_ep_rk"][sm]
                            strat[sname] = {
                                "n": int(sm.sum()),
                                "same_ep_r1_pct": round(100.0 * float((rk <= 1.0).mean()), 2),
                                "same_ep_mrr": round(float((1.0 / rk).mean()), 4),
                                "latent_delta_cos": round(float(pq["dcos"][sm].mean()), 4),
                                "eucl_res_ratio": round(float(pq["res_ratio"][sm].mean()), 4),
                            }
                    m_out["analogy"][rname] = {
                        "all_queries": an_all,
                        "covered_only": an_cov,
                        "stratified": strat,
                    }
                    # Save qualitative case studies for key methods on E38-B leave_one_scene_out
                    if (
                        model_key == "e38_b"
                        and reg_name == "leave_one_scene_out"
                        and rname == "raw"
                        and mname in ("router_top1", "rawcos_top1", "router_inter_rawcos_top1")
                    ):
                        # Compare against kNN rank
                        knn_rk = _eval_analogy_from_donors(
                            Zt, bank, q_w1, q_w2, q_w1[:, None], q_w1[:, None], pools, ep_q
                        )[1]["same_ep_rk"]
                        gain = knn_rk - pq["same_ep_rk"]
                        succ = [int(i) for i in np.argsort(-gain) if pflags["both_match"][i] and pq["same_ep_rk"][i] <= 1.0][:3]
                        if len(succ) < 3:
                            succ = [int(i) for i in np.argsort(-gain)[:3]]
                        fail = [int(i) for i in np.argsort(gain)[:3]]
                        def _fmt_c(qi: int) -> Dict[str, Any]:
                            mb1, mb2 = samples_meta[int(q_w1[qi])], samples_meta[int(q_w2[qi])]
                            ma1, ma2 = samples_meta[int(aw1[qi, 0])], samples_meta[int(aw2[qi, 0])]
                            return {
                                "B_scene": mb1["scene"],
                                "B_trans": f"{STAGE_NAMES[int(bank['manip_stage'][q_w1[qi]])]}->{STAGE_NAMES[int(bank['manip_stage'][q_w2[qi]])]}",
                                "A_scene": ma1["scene"],
                                "A_trans": f"{STAGE_NAMES[int(bank['manip_stage'][aw1[qi, 0]])]}->{STAGE_NAMES[int(bank['manip_stage'][aw2[qi, 0]])]}",
                                "phys_cur_match": bool(pflags["cur_match"][qi]),
                                "phys_both_match": bool(pflags["both_match"][qi]),
                                "dv_phys_cos": round(float(pflags["dv_cos"][qi]), 3),
                                "latent_delta_cos": round(float(pq["dcos"][qi]), 4),
                                "rank_knn": round(float(knn_rk[qi]), 1),
                                "rank_analogy": round(float(pq["same_ep_rk"][qi]), 1),
                            }
                        case_store[mname] = {"success": [_fmt_c(i) for i in succ], "failure": [_fmt_c(i) for i in fail]}

                reg_out["methods"][mname] = m_out
            if case_store:
                reg_out["case_studies"] = case_store
            ds_out["regimes"][reg_name] = reg_out

        # 3-Way Root-Cause Failure Decomposition (Geometry vs Discovery vs Non-Additivity)
        ds_out["failure_decomposition"] = _eval_additivity_vs_linear_and_reuse_pred(
            fm,
            Z_raw,
            D_a05,
            C0,
            clips,
            bank,
            q_w1,
            q_w2,
            b_w1[ora_ss_loc],
            b_w2[ora_ss_loc],
            b_w1[ora_xs_loc],
            b_w2[ora_xs_loc],
            pools,
            device,
        )

        # Wrist-Masked Discovery stress test (for E38-B, zero wrist camera during discovery!)
        if model_key == "e38_b" and Z_raw_mw is not None and D_a05_mw is not None:
            with torch.inference_mode():
                D_in_mw = D_a05_mw if fm.dynamic_input else Z_raw_mw
                qn_m = F.normalize(rm.q_proj(D_in_mw[q_t].float()), dim=-1, eps=1e-6)
                kn_m = F.normalize(rm.k_proj(D_in_mw[b_t].float()), dim=-1, eps=1e-6)
                S_r_mw = (qn_m @ kn_m.T) / temp
                qn_bm = F.normalize(rm.q_proj(D_in_mw[b_t].float()), dim=-1, eps=1e-6)
                kn_qm = F.normalize(rm.k_proj(D_in_mw[q_t].float()), dim=-1, eps=1e-6)
                S_r_mw_T = (qn_bm @ kn_qm.T) / temp
                C_r_mw = F.normalize(Z_raw_mw[q_t].float(), dim=-1, eps=1e-6) @ F.normalize(Z_raw_mw[b_t].float(), dim=-1, eps=1e-6).T
                C_d_mw = F.normalize(D_a05_mw[q_t].float(), dim=-1, eps=1e-6) @ F.normalize(D_a05_mw[b_t].float(), dim=-1, eps=1e-6).T
            disc_mw = _discover_donors(S_r_mw, C_r_mw, C_d_mw, S_r_mw_T, torch.from_numpy(mask_loso_np).to(device))
            mw_out: Dict[str, Any] = {}
            for mn in ("router_top1", "rawcos_top1", "router_inter_rawcos_top1"):
                d_i = disc_mw[mn]["idx"]
                p_mw, _ = _eval_offline_physical_accuracy(bank, q_w1, q_w2, b_w1[d_i[:, 0]], b_w2[d_i[:, 0]], ep_q)
                an_mw, _ = _eval_analogy_from_donors(Z_raw_mw, bank, q_w1, q_w2, b_w1[d_i], b_w2[d_i], pools, ep_q)
                mw_out[mn] = {
                    "coverage_pct": round(100.0 * float(disc_mw[mn]["covered"].mean()), 2),
                    "cur_phys_match_pct": p_mw["cur_phys_match_pct"]["mean"],
                    "both_cur_fut_match_pct": p_mw["both_cur_fut_match_pct"]["mean"],
                    "latent_delta_cos": an_mw["latent_delta_cos"]["mean"],
                    "same_ep_r1_pct": an_mw["pools"]["same_episode"]["r1_pct"]["mean"],
                }
            ds_out["wrist_masked_loso_stress_test"] = mw_out

        out["datasets"][ds_name] = ds_out

    out["elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_p = EXP_C_DIR / f"exp_c_{model_key}.json"
    atomic_write_json(out, out_p)

    lines = [f"[ExpC:{model_key}] ({out['elapsed_sec']}s) Unsupervised Discovery & Failure Decomposition:"]
    for ds_name in DATASET_NAMES:
        for reg in ("cross_episode", "leave_one_scene_out"):
            rg = out["datasets"][ds_name]["regimes"][reg]
            knn_r1 = rg["baselines"]["raw"]["cos_knn_B1"]["pools"]["same_episode"]["r1_pct"]["mean"]
            sh_r1 = rg["baselines"]["raw"]["shuffled_delta"]["pools"]["same_episode"]["r1_pct_mean"]
            ora_r1 = rg["baselines"]["raw"]["oracle_phys_best"]["pools"]["same_episode"]["r1_pct"]["mean"]
            rtr = rg["methods"]["router_top1"]
            rc = rg["methods"]["rawcos_top1"]
            ri = rg["methods"]["router_inter_rawcos_top1"]
            lines.append(
                f"  {ds_name:7s} {reg:19s} | PhysCur/Both Rtr={rtr['phys_all']['cur_phys_match_pct']['mean']:.1f}/{rtr['phys_all']['both_cur_fut_match_pct']['mean']:.1f}% "
                f"RawC={rc['phys_all']['cur_phys_match_pct']['mean']:.1f}/{rc['phys_all']['both_cur_fut_match_pct']['mean']:.1f}% "
                f"R∩C={ri['phys_covered_only']['cur_phys_match_pct']['mean']:.1f}/{ri['phys_covered_only']['both_cur_fut_match_pct']['mean']:.1f}% (cov={ri['coverage_pct']:.0f}%) | "
                f"SameEp R@1 (Raw) kNN/Sh/Rtr/RawC/R∩C/Ora={knn_r1:.1f}/{sh_r1:.1f}/"
                f"{rtr['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}/"
                f"{rc['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}/"
                f"{ri['analogy']['raw']['all_queries']['pools']['same_episode']['r1_pct']['mean']:.1f}/{ora_r1:.1f}%"
            )
        fd = out["datasets"][ds_name]["failure_decomposition"]
        xs = fd["cross_scene_oracle"]
        ss = fd["same_scene_oracle"]
        nl = fd["nonlinear_reuse_pred_xscene_oracle"]
        lines.append(
            f"    -> Decomp({ds_name}): SameSc-Ora Δcos={ss['delta_cos_mean']:+.3f} vs XSc-Ora Δcos={xs['delta_cos_mean']:+.3f} | "
            f"XSc-Ora ΔR2(add/opt/CVself/CVself+dA)={xs['delta_r2_add_lam1']:+.3f}/{xs['delta_r2_add_lam_opt']:+.3f}/"
            f"{xs['delta_r2_cv_ridge_self_only']:+.3f}/{xs['delta_r2_cv_ridge_self_plus_dA']:+.3f} | "
            f"ReusePred R2(null->ora)={nl['r2_null']:.3f}->{nl['r2_with_xscene_oracle_donor']:.3f}"
        )
    print("\n".join(lines), flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_SPECS.keys()))
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_exp_c_for_model(args.model, dev)


if __name__ == "__main__":
    main()
