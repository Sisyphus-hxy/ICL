#!/usr/bin/env python3
"""E41 Unified Evaluation Suite: Reuse Pair Quality (Global + Within-Task) & Encoder Representation.

Evaluates any E41 checkpoint (`--variant`, `--step-tag`, `--ckpt`) on:
  1. Global (Task-Free) Reuse Pair Quality on the 1,536 held-out Audit Bank
     (Chain 512 + Combination Unseen-10 500 + RLBench-18 524; exact E38 protocol + Coverage & Top-8):
       - Prediction R^2 (null / soft8 / soft16 / top1), Utility U, Mutual High-U purity
       - Router Top-8/16, RawCos Top-8/16, DynCos Top-8/16, Both_R_and_C:
           CurM, FutM, xScCur, SameTask%, Top-K Utility Precision, Cur/Fut Traj Cos
       - Donor Coverage (% unique donors ever selected), Effective Donor Pool, Hub Gini,
         Top-5% Hub Edge Share, Hub Static %
       - 6-Factor Independent Partial Spearman & 3-Way Physical Venn R^2, Wrist-Masked Top-1 U
  2. Within-Task Reuse Pair Quality strictly inside D_i = {j | task_j = task_i, ep_j != ep_i}
     on all 1,024 held-out queries with >= 8 same-task cross-ep donors
     (500 Combination Unseen-10 [49 donors/query] + 524 RLBench-18 [28-29 donors/query]):
       - Head-to-head comparison of Within-Task Router Top-8 vs Cosine Top-8 vs Random-8
         on Utility, R^2, CurM/FutM, Traj Cos, Stage/Grip match, Donor Coverage, and Hub Gini!
  3. Encoder Representation (exact E38 `eval_repr_e38` benchmarks):
       - LIBERO Goal Chain `val_v100` (cross-scene/cross-layout retrieval + Act/Obj/Stage Probes)
       - Zero-Shot `libero_unseen` (scene-controlled xScB AUROC + Probes)
       - LIBERO Combination Unseen-10 (geometry + Probes)
       - RLBench-18 (geometry + Probes)
       - Pooled 3-Dataset Geometry (`eRank`, `Aniso`, `xDS-kNN@1`)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e18 import GEN_CACHE_DIR
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import encode_all_segments, encode_clips_from_arrays
from e32 import E32_CACHE_DIR, E32_PAIRS_DIR
from e32.run_diagnostics import extract_repr_array
from e34 import E30_COMBO_CACHE_DIR, E30_RLBENCH_CACHE_DIR
from e34.eval_repr_multidata import (
    _build_rlbench_eval_kinematics,
    _compute_geom_metrics,
    _extract_combo_test_3d_kinematics,
)
from e37 import Z_OP_DIM
from e37.edge_audit import AUDIT_BANK_NPZ, AUDIT_CLIPS_NPZ
from e37.edge_audit.exp_a_anchor_mechanism import _cos_xy
from e37.edge_audit.exp_a_attribution import (
    _querywise_partial_spearman,
    _row_ranks_torch,
    _standardize_within_query,
    _variance_decomposition_groups,
    _venn_3way_decomposition,
)
from e37.edge_audit.exp_c_mutual_hub import (
    _edge_purity_stats,
    _gini,
    _query_clustered_purity_diff,
    _row_percentile_rank,
    _topk_mask,
)
from e37.edge_audit.pairwise_features import (
    FACTOR_GROUPS,
    MACRO_GROUPS_PHYS,
    build_pairwise_feature_dict,
)
from e37.pretrain import _compute_geom_torch
from e37_metric_calibration.audit_eval import (
    _encode_single_cam_masked_wrist,
    build_libero_unseen_scene_controlled_pairs,
)
from e37_metric_calibration.diag_visual_decouple import encode_static_twins
from e38.edge_audit_e38 import compute_router_and_utility, encode_e38_bank_1536
from e38.eval_repr_e38 import _eval_geom_and_ret, _eval_probes_triple, _pooled_3ds_geom

from e41 import (
    E41_EVAL_DIR,
    STATIC_ALPHA,
    TOP_K_DONORS,
    VARIANT_SPECS,
    encoder_ckpt,
    ensure_dirs,
)
from e41.model import E41BehaviorModel


def load_e41_model(
    ckpt_path: Path, variant: str, device: torch.device
) -> Tuple[E41BehaviorModel, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reuse_mode = str(VARIANT_SPECS[variant]["reuse_mode"])
    fm = E41BehaviorModel(
        reuse_mode=reuse_mode,
        init_seed=int(pl.get("config", {}).get("seed", 42)),
        top_k_donors=int(pl.get("config", {}).get("top_k_donors", TOP_K_DONORS)),
        dropout=0.0,
    )
    fm.load_state_dict(pl["model"], strict=True)
    fm.eval().to(device)
    for p in fm.parameters():
        p.requires_grad_(False)
    return fm, pl


def _hub_and_coverage_stats(adj: np.ndarray, bank: Dict[str, np.ndarray], W_np: np.ndarray | None = None) -> Dict[str, float]:
    """Compute Donor Coverage, Effective Donor Pool, Hub Gini, Top-5% Edge Share, and Static Hub %."""
    N = adj.shape[1]
    in_deg = adj.sum(axis=0).astype(np.float64)
    top5_k = max(1, int(0.05 * N))
    order = np.argsort(-in_deg)
    top_idx = order[:top5_k]
    coverage = 100.0 * float((in_deg > 0).mean())

    if W_np is not None:
        col_p = W_np.mean(axis=0).astype(np.float64)
    else:
        col_p = in_deg / max(in_deg.sum(), 1.0)
    nz = col_p[col_p > 1e-12]
    eff_pool = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) > 0 else 0.0

    return {
        "donor_coverage_pct": round(coverage, 2),
        "eff_donor_pool": round(eff_pool, 1),
        "gini": round(_gini(in_deg), 4),
        "top5_edge_share_pct": round(100.0 * float(in_deg[top_idx].sum() / max(in_deg.sum(), 1.0)), 2),
        "max_in_deg": int(in_deg.max()),
        "hub_static_pct": round(100.0 * float(bank["cur_is_static"][top_idx].mean()), 2),
    }


def _eval_within_task_reuse(
    fm: E41BehaviorModel,
    Z_raw: torch.Tensor,
    CTX: torch.Tensor,
    TGT: torch.Tensor,
    U_np: np.ndarray,
    S_np: np.ndarray,
    C_raw_np: np.ndarray,
    bank: Dict[str, np.ndarray],
    feats: Dict[str, np.ndarray],
    device: torch.device,
    k_sel: int = TOP_K_DONORS,
) -> Dict[str, Any]:
    """Evaluate Within-Task Reuse strictly inside D_i = {j | task_j = task_i, ep_j != ep_i}
    on all held-out queries in `audit_bank_1536` with >= k_sel same-task cross-ep donors
    (500 Combination Unseen-10 + 524 RLBench-18 = 1,024 queries)."""
    task_id = bank["task_id"]
    ep_id = bank["global_ep_id"]
    ds_id = bank["ds_id"]
    N = len(task_id)

    valid_grp = (task_id[:, None] == task_id[None, :]) & (ep_id[:, None] != ep_id[None, :])
    cnt_grp = valid_grp.sum(axis=1)
    q_eligible = cnt_grp >= k_sel
    q_idx = np.flatnonzero(q_eligible)

    phys_cur = (feats["same_stage"] > 0.5) & (feats["same_grip_bin"] > 0.5) & (feats["cur_traj_cos"] > 0.35)
    phys_fut = (feats["same_fut_stage"] > 0.5) & (feats["fut_traj_cos"] > 0.35)
    same_stage = feats["same_stage"] > 0.5
    same_grip = feats["same_grip_bin"] > 0.5
    cur_traj = feats["cur_traj_cos"]
    fut_traj = feats["fut_traj_cos"]

    rm = fm.reuse_module
    pred_mod = rm.forward_pred
    temp = float(rm.log_temp.exp().clamp(0.05, 0.5).item())

    # Null baseline on eligible queries
    with torch.inference_mode():
        ctx_q = CTX[q_idx].float()
        tgt_q = TGT[q_idx].float()
        pred_null = pred_mod(ctx_q, torch.zeros_like(Z_raw[q_idx]))
        l_null = rm.per_sample_pred_loss(pred_null, tgt_q)
        tgt_var = (tgt_q - tgt_q.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()
        r2_null = float(1.0 - (pred_null - tgt_q).square().mean().item() / tgt_var)

    def _score_selector(sel_name: str, W_sub: np.ndarray, topk_mask_sub: np.ndarray, top1_sub: np.ndarray) -> Dict[str, Any]:
        """W_sub: (M_q, N), topk_mask_sub: (M_q, N) bool, top1_sub: (M_q,) int."""
        # Hard check: zero cross-task or same-episode edges!
        assert not (topk_mask_sub & (~valid_grp[q_idx])).any(), f"Invalid edge in {sel_name}!"
        assert bool(valid_grp[q_idx, top1_sub].all()), f"Invalid top1 in {sel_name}!"

        with torch.inference_mode():
            W_t = torch.from_numpy(W_sub).to(device=device, dtype=torch.float32)
            p_soft = pred_mod(ctx_q, W_t @ Z_raw.float())
            p_top1 = pred_mod(ctx_q, Z_raw[top1_sub].float())
            l_soft = rm.per_sample_pred_loss(p_soft, tgt_q)
            l_top1 = rm.per_sample_pred_loss(p_top1, tgt_q)
            r2_soft = float(1.0 - (p_soft - tgt_q).square().mean().item() / tgt_var)
            r2_top1 = float(1.0 - (p_top1 - tgt_q).square().mean().item() / tgt_var)
            gain_soft = float((l_null - l_soft).mean().item())
            gain_top1 = float((l_null - l_top1).mean().item())

        u_sub = U_np[q_idx]
        pc_sub = phys_cur[q_idx]
        pf_sub = phys_fut[q_idx]
        st_sub = same_stage[q_idx]
        gr_sub = same_grip[q_idx]
        ct_sub = cur_traj[q_idx]
        ft_sub = fut_traj[q_idx]

        ar = np.arange(len(q_idx))
        # Restrict coverage/hub stats to the eligible donor pool (same 1,024 samples)
        adj_elig = topk_mask_sub[:, q_idx]
        W_elig = W_sub[:, q_idx]
        in_deg = adj_elig.sum(axis=0).astype(np.float64)
        top5_k = max(1, int(0.05 * len(q_idx)))
        top_ord = np.argsort(-in_deg)[:top5_k]
        col_p = W_elig.mean(axis=0).astype(np.float64)
        nz = col_p[col_p > 1e-12]
        eff_pool = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) > 0 else 0.0

        def _slice_metrics(sub_mask: np.ndarray) -> Dict[str, float]:
            m_k = topk_mask_sub[sub_mask]
            t1 = top1_sub[sub_mask]
            q_s = q_idx[sub_mask]
            return {
                "n_queries": int(sub_mask.sum()),
                "topK_mean_U": round(float(U_np[q_s][m_k].mean()), 5),
                "topK_U_pos_prec_pct": round(100.0 * float((U_np[q_s][m_k] > 0.0).mean()), 2),
                "topK_cur_match_pct": round(100.0 * float(phys_cur[q_s][m_k].mean()), 2),
                "topK_fut_match_pct": round(100.0 * float(phys_fut[q_s][m_k].mean()), 2),
                "topK_same_stage_pct": round(100.0 * float(same_stage[q_s][m_k].mean()), 2),
                "topK_same_grip_pct": round(100.0 * float(same_grip[q_s][m_k].mean()), 2),
                "topK_cur_traj_cos": round(float(cur_traj[q_s][m_k].mean()), 4),
                "topK_fut_traj_cos": round(float(fut_traj[q_s][m_k].mean()), 4),
                "top1_mean_U": round(float(U_np[q_s, t1].mean()), 5),
                "top1_cur_match_pct": round(100.0 * float(phys_cur[q_s, t1].mean()), 2),
                "top1_fut_match_pct": round(100.0 * float(phys_fut[q_s, t1].mean()), 2),
            }

        ds_q = ds_id[q_idx]
        return {
            "r2_null": round(r2_null, 4),
            "r2_softK": round(r2_soft, 4),
            "r2_top1": round(r2_top1, 4),
            "gain_softK_over_null": round(gain_soft, 5),
            "gain_top1_over_null": round(gain_top1, 5),
            "overall": _slice_metrics(np.ones(len(q_idx), dtype=bool)),
            "combination_unseen10": _slice_metrics(ds_q == 1),
            "rlbench18": _slice_metrics(ds_q == 2),
            "coverage_and_hubs": {
                "donor_coverage_pct": round(100.0 * float((in_deg > 0).mean()), 2),
                "eff_donor_pool": round(eff_pool, 1),
                "hub_gini": round(_gini(in_deg), 4),
                "top5_edge_share_pct": round(100.0 * float(in_deg[top_ord].sum() / max(in_deg.sum(), 1.0)), 2),
                "hub_static_pct": round(100.0 * float(bank["cur_is_static"][q_idx[top_ord]].mean()), 2),
            },
        }

    def _build_topk_from_scores(score_mat: np.ndarray, scale: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        M_q = len(q_idx)
        W_sub = np.zeros((M_q, N), dtype=np.float32)
        mask_sub = np.zeros((M_q, N), dtype=bool)
        top1_sub = np.empty(M_q, dtype=np.int64)
        for ri, qi in enumerate(q_idx.tolist()):
            cands = np.flatnonzero(valid_grp[qi])
            sc = score_mat[qi, cands] * scale
            ord_c = np.argsort(-sc)[:k_sel]
            chosen = cands[ord_c]
            mask_sub[ri, chosen] = True
            top1_sub[ri] = chosen[0]
            s_top = sc[ord_c]
            s_top = s_top - s_top.max()
            w_top = np.exp(s_top)
            w_top = w_top / max(w_top.sum(), 1e-8)
            W_sub[ri, chosen] = w_top.astype(np.float32)
        return W_sub, mask_sub, top1_sub

    # 1. Within-task Router Top-K (S_np is already scaled by 1/temp!)
    W_rtr, M_rtr, T1_rtr = _build_topk_from_scores(S_np, scale=1.0)
    # 2. Within-task Raw Cosine Top-K (scaled by 1/temp for apples-to-apples softmax sharpness)
    W_cos, M_cos, T1_cos = _build_topk_from_scores(C_raw_np, scale=1.0 / temp)
    # 3. Within-task Uniform Random-K
    rng_r = np.random.default_rng(41999)
    M_q = len(q_idx)
    W_rnd = np.zeros((M_q, N), dtype=np.float32)
    M_rnd = np.zeros((M_q, N), dtype=bool)
    T1_rnd = np.empty(M_q, dtype=np.int64)
    for ri, qi in enumerate(q_idx.tolist()):
        cands = np.flatnonzero(valid_grp[qi])
        chosen = rng_r.choice(cands, size=k_sel, replace=False)
        M_rnd[ri, chosen] = True
        W_rnd[ri, chosen] = 1.0 / float(k_sel)
        T1_rnd[ri] = chosen[0]

    return {
        "k_sel": int(k_sel),
        "n_eligible_queries": int(len(q_idx)),
        "n_excluded_queries_lt_k": int(N - len(q_idx)),
        "excluded_note": "Chain audit_bank_1536 has 512 clips across 267 tasks (<8 donors/task); Combination Unseen-10 (500) & RLBench-18 (524) are 100% included.",
        "within_task_router": _score_selector("within_task_router", W_rtr, M_rtr, T1_rtr),
        "within_task_cos": _score_selector("within_task_cos", W_cos, M_cos, T1_cos),
        "within_task_random": _score_selector("within_task_random", W_rnd, M_rnd, T1_rnd),
    }


def run_reuse_audit(
    fm: E41BehaviorModel, pl: Dict[str, Any], variant: str, step_tag: str, ckpt_path: Path, device: torch.device
) -> Dict[str, Any]:
    t0 = time.monotonic()
    clips = np.load(AUDIT_CLIPS_NPZ, allow_pickle=False)
    clip_curr = clips["clip_curr"]
    clip_fut = clips["clip_fut"]
    bank_npz = np.load(AUDIT_BANK_NPZ, allow_pickle=False)
    bank = {k: bank_npz[k] for k in bank_npz.files}
    ep_ids = torch.from_numpy(bank["global_ep_id"]).to(device=device, dtype=torch.long)
    ds_id = bank["ds_id"]
    N = len(ds_id)
    feats, composites = build_pairwise_feature_dict()

    enc_d = encode_e38_bank_1536(fm, clip_curr, clip_fut, device)
    Z_raw = enc_d["Z_raw"]
    D_a05 = enc_d["D_a05"]
    CTX = enc_d["CTX"]
    TGT = enc_d["TGT"]

    # Compute Router (Top-K=8 & Top-16) and full Utility Matrix U_mat
    ru = compute_router_and_utility(fm, Z_raw, Z_raw, CTX, TGT, ep_ids, ep_ids, row_chunk=32)
    C_raw_t = F.normalize(Z_raw, dim=-1, eps=1e-6) @ F.normalize(Z_raw, dim=-1, eps=1e-6).T
    C_dyn_t = F.normalize(D_a05, dim=-1, eps=1e-6) @ F.normalize(D_a05, dim=-1, eps=1e-6).T
    S_t = ru["S_scaled"]
    U_t = ru["U_mat"]
    W_k_t = ru["W_topk16"]  # Uses fm.reuse_module.top_k_donors = 8!
    L_null_np = ru["L_null"].cpu().numpy()

    # Target cosine for F5 attribution
    tgt_u = F.normalize(TGT, dim=-1, eps=1e-6)
    tgt_cos_np = (tgt_u @ tgt_u.T).cpu().numpy().astype(np.float32)
    tgt_mag = torch.norm(TGT, dim=-1).cpu().numpy().astype(np.float32)
    tgt_mag_sim = (-np.minimum(np.abs(np.log(tgt_mag + 1e-3)[:, None] - np.log(tgt_mag + 1e-3)[None, :]), 4.0)).astype(np.float32)

    feats_m = dict(feats)
    feats_m["model_tgt_cos"] = tgt_cos_np
    feats_m["model_tgt_mag_sim"] = tgt_mag_sim
    off_np = ~np.eye(N, dtype=bool)
    z_tc = (tgt_cos_np - tgt_cos_np[off_np].mean()) / max(float(tgt_cos_np[off_np].std()), 1e-6)
    z_tm = (tgt_mag_sim - tgt_mag_sim[off_np].mean()) / max(float(tgt_mag_sim[off_np].std()), 1e-6)
    composites_m = dict(composites)
    composites_m["F5_model_tgt"] = (0.5 * (z_tc + z_tm)).astype(np.float32)

    factor_groups_m = dict(FACTOR_GROUPS)
    factor_groups_m["F5_model_tgt"] = ["model_tgt_cos", "model_tgt_mag_sim"]
    factor_order_m = ("F1_cur_motion", "F2_interaction", "F3_phase", "F4_fut_dynamics", "F5_model_tgt", "F6_visual_domain")

    geom_raw = _compute_geom_torch(Z_raw)
    geom_dyn = _compute_geom_torch(D_a05)

    # 6-factor Independent Partial Spearman & 3-way Physical Venn R^2
    within_np = off_np & (ds_id[:, None] == ds_id[None, :])
    masks = {
        "all": torch.from_numpy(off_np).to(device),
        "within_ds": torch.from_numpy(within_np).to(device),
    }
    rng_f = np.random.default_rng(37810)
    query_fold = np.zeros(N, dtype=np.int64)
    for d in range(3):
        idx_d = np.flatnonzero(ds_id == d)
        perm_d = rng_f.permutation(idx_d)
        for rank_i, qi in enumerate(perm_d):
            query_fold[qi] = rank_i % 5

    dv_wri = bank["v_wrist_fut_mean"] - bank["v_wrist_mean"]
    dv_wri_cos = _cos_xy(dv_wri, dv_wri)
    r_comps = {
        sc: {
            **{g: _row_ranks_torch(torch.from_numpy(composites_m[g]).to(device), vm) for g in factor_order_m},
            "Current_all": _row_ranks_torch(torch.from_numpy(composites["Current_all"]).to(device), vm),
            "Future_all": _row_ranks_torch(torch.from_numpy(composites["Future_all"]).to(device), vm),
            "Visual_all": _row_ranks_torch(torch.from_numpy(composites["Visual_all"]).to(device), vm),
            "dv_vis_wrist": _row_ranks_torch(torch.from_numpy(dv_wri_cos).to(device), vm),
        }
        for sc, vm in masks.items()
    }
    all_6f_cols = sorted({f for g in factor_order_m for f in factor_groups_m[g]})
    f2c = {f: i for i, f in enumerate(all_6f_cols)}
    cv_pack: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for sc, mask_np in (("all", off_np), ("within_ds", within_np)):
        qi_e, dj_e = np.nonzero(mask_np)
        cols = []
        for fn in all_6f_cols:
            v = feats_m[fn][qi_e, dj_e].astype(np.float32)
            v = (v - v.mean()) / max(float(v.std()), 1e-6)
            cols.append(v)
        cv_pack[sc] = (
            torch.from_numpy(np.stack(cols, axis=1)).to(device),
            torch.from_numpy(query_fold[qi_e]).to(device),
        )

    attribution: Dict[str, Any] = {}
    for mat_name, Mt in (("U_mat", U_t), ("S_scaled", S_t), ("C_raw", C_raw_t), ("C_dyn", C_dyn_t)):
        attribution[mat_name] = {}
        for sc, mask_np in (("all", off_np), ("within_ds", within_np)):
            vm = masks[sc]
            vm_f = vm.float()
            cnt = vm_f.sum(dim=1).clamp_min(2.0)
            Yr = _row_ranks_torch(Mt, vm)
            sp = {k: round(float(np.nanmean(((Yr * Xr * vm_f).sum(dim=1) / cnt).cpu().numpy())), 4) for k, Xr in r_comps[sc].items()}
            part6 = {
                g: _querywise_partial_spearman(Yr, r_comps[sc][g], [r_comps[sc][o] for o in factor_order_m if o != g], vm)["mean"]
                for g in factor_order_m
            }
            Y_std = _standardize_within_query(Mt, vm)
            qi_e, dj_e = np.nonzero(mask_np)
            y_e = Y_std[torch.from_numpy(qi_e).to(device), torch.from_numpy(dj_e).to(device)]
            X_t, f_t = cv_pack[sc]
            v6 = _variance_decomposition_groups(X_t, y_e, f_t, f2c, {g: factor_groups_m[g] for g in factor_order_m})
            venn3 = _venn_3way_decomposition(
                X_t, y_e, f_t, f2c,
                ("Current", MACRO_GROUPS_PHYS["Current"]),
                ("Future", MACRO_GROUPS_PHYS["Future"]),
                ("Visual", MACRO_GROUPS_PHYS["Visual"]),
            )["partitions"]
            attribution[mat_name][sc] = {
                "spearman": sp,
                "partial_spearman_6f": part6,
                "cv_r2_6f": v6,
                "venn_3way_phys_vis": venn3,
            }

    # Global Edge Purity, Top-K Precision, Coverage & Hubs
    U_np = U_t.cpu().numpy()
    S_np = S_t.cpu().numpy()
    C_raw_np = C_raw_t.cpu().numpy()
    C_dyn_np = C_dyn_t.cpu().numpy()
    W_k_np = W_k_t.cpu().numpy()

    pct_U = _row_percentile_rank(U_np)
    margin_thr = np.maximum(0.02, 0.03 * L_null_np)[:, None]
    E_hi = off_np & (pct_U >= 0.85) & (U_np >= margin_thr)
    E_mut = E_hi & E_hi.T
    E_oneway = E_hi & (~E_hi.T)

    R_top8 = _topk_mask(S_np, 8)
    R_top16 = _topk_mask(S_np, 16)
    C_raw_top8 = _topk_mask(C_raw_np, 8)
    C_raw_top16 = _topk_mask(C_raw_np, 16)
    C_dyn_top8 = _topk_mask(C_dyn_np, 8)
    C_dyn_top16 = _topk_mask(C_dyn_np, 16)
    Both_RC8 = R_top8 & C_raw_top8
    xscene_mask = off_np & (feats["same_scene"] < 0.5)

    edge_sets = {
        "Mutual_HighU": E_mut,
        "OneWay_HighU": E_oneway,
        "Router_Top8": R_top8,
        "Router_Top16": R_top16,
        "RawCos_Top8": C_raw_top8,
        "RawCos_Top16": C_raw_top16,
        "DynCos_Top8": C_dyn_top8,
        "DynCos_Top16": C_dyn_top16,
        "Both_R_and_C8": Both_RC8,
        "Random_CrossEp": off_np,
    }
    purity_all: Dict[str, Any] = {}
    purity_xscene: Dict[str, Any] = {}
    for ename, emask in edge_sets.items():
        st_all = _edge_purity_stats(emask, feats, bank, U_np, S_np, C_raw_np)
        st_all["u_pos_prec_pct"] = round(100.0 * float((U_np[emask] > 0.0).mean()), 2) if emask.any() else 0.0
        purity_all[ename] = st_all
        purity_xscene[ename] = _edge_purity_stats(emask, feats, bank, U_np, S_np, C_raw_np, sub_mask=xscene_mask)

    hubs_coverage = {
        "Mutual_HighU": _hub_and_coverage_stats(E_mut, bank),
        "Utility_Ehi": _hub_and_coverage_stats(E_hi, bank),
        "Router_Top8": _hub_and_coverage_stats(R_top8, bank, W_np=W_k_np),
        "Router_Top16": _hub_and_coverage_stats(R_top16, bank),
        "RawCos_Top8": _hub_and_coverage_stats(C_raw_top8, bank),
        "RawCos_Top16": _hub_and_coverage_stats(C_raw_top16, bank),
        "DynCos_Top8": _hub_and_coverage_stats(C_dyn_top8, bank),
    }

    # Wrist-masked donor counterfactual on 1,536 pool
    pad_false = np.zeros((N, clip_curr.shape[1]), dtype=bool)
    Z_msk_w = _encode_single_cam_masked_wrist(fm.local_encoder, clip_curr, pad_false, device)
    top1_std = torch.argmax(W_k_t, dim=-1)
    ar_n = torch.arange(N, device=device)
    u_top1_std = float(U_t[ar_n, top1_std].mean().item())
    U_donor_msk = compute_router_and_utility(fm, Z_raw, Z_msk_w, CTX, TGT, ep_ids, ep_ids, row_chunk=32)["U_mat"]
    u_top1_donor_msk = float(U_donor_msk[ar_n, top1_std].mean().item())

    # Within-Task Reuse Pair Quality (Combination Unseen-10 + RLBench-18)
    within_task_res = _eval_within_task_reuse(
        fm, Z_raw, CTX, TGT, U_np, S_np, C_raw_np, bank, feats, device, k_sel=TOP_K_DONORS
    )

    out = {
        "variant": variant,
        "label": str(VARIANT_SPECS[variant]["label"]),
        "reuse_mode": str(fm.reuse_mode),
        "step_tag": step_tag,
        "step": int(pl.get("step", -1)),
        "ckpt": str(ckpt_path),
        "top_k_donors": int(fm.reuse_module.top_k_donors),
        "router_temp": round(ru["temp"], 4),
        "reuse_1536_global": {
            "r2_null": round(ru["r2_null"], 4),
            "r2_softK": round(ru["r2_soft16"], 4),
            "r2_top1": round(ru["r2_top1"], 4),
            "mean_L_null": round(float(ru["L_null"].mean().item()), 5),
            "mean_L_softK": round(float(ru["L_soft16"].mean().item()), 5),
            "mean_L_top1": round(float(ru["L_top1"].mean().item()), 5),
            "gain_softK_over_null": round(float((ru["L_null"] - ru["L_soft16"]).mean().item()), 5),
            "u_pos_frac_pct": round(100.0 * float((U_np[off_np] > 0.0).mean()), 2),
            "recip_ehi_pct": round(100.0 * float(E_mut.sum() / max(E_hi.sum(), 1)), 2),
        },
        "geometry_1536": {"raw_z_op": geom_raw, "dyn_a05": geom_dyn},
        "attribution": attribution,
        "purity_all": purity_all,
        "purity_xscene": purity_xscene,
        "hubs_and_coverage": hubs_coverage,
        "wrist_1536": {
            "top1_U_standard": round(u_top1_std, 5),
            "top1_U_donor_masked_wrist": round(u_top1_donor_msk, 5),
            "r2_softK_standard": round(ru["r2_soft16"], 4),
            "r2_null": round(ru["r2_null"], 4),
        },
        "within_task_reuse": within_task_res,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return out


def run_repr_eval(
    fm: E41BehaviorModel, pl: Dict[str, Any], variant: str, step_tag: str, ckpt_path: Path, device: torch.device
) -> Dict[str, Any]:
    """Exact E38 representation & probe evaluation across Chain, libero_unseen, Combo Unseen-10, RLBench-18."""
    t0 = time.monotonic()
    enc = fm.local_encoder
    e0 = fm.anchor_encoder

    # 1. LIBERO Goal Chain val_v100
    ctx_ch = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)

    b_ch = encode_all_segments(
        enc, v100_ff, v100_fo, ctx_ch["ep_lengths"], ctx_ch["seg_ep_ids"], ctx_ch["anchor_steps"],
        ctx_ch["val_global_seg_idx"], device, batch_size=2048,
    )
    Z_ch = extract_repr_array(b_ch, "z_op")
    ch_ep = ctx_ch["seg_ep_ids"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    ch_st = ctx_ch["anchor_steps"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    C_ch = encode_static_twins(e0, v100_ff, v100_fo, ctx_ch["ep_lengths"], ch_ep, ch_st, device, mode="first_frame")
    D_ch = Z_ch - STATIC_ALPHA * C_ch

    ch_geom = {
        "raw": _eval_geom_and_ret(Z_ch, v100_kin, v100_pairs, device),
        "dyn_only": _eval_geom_and_ret(D_ch, v100_kin, v100_pairs, device),
    }
    ch_probes = _eval_probes_triple(
        Z_ch, D_ch, C_ch,
        v100_kin["probe_is_train"],
        v100_kin["a10"].reshape(len(Z_ch), -1).astype(np.float32),
        v100_kin["obj_motion_12d"].astype(np.float32),
        v100_kin["manip_stage"],
        8,
        device,
    )

    # 2. Zero-Shot libero_unseen
    lu_dir = GEN_CACHE_DIR / "libero_unseen"
    lu_ff = np.load(lu_dir / "frame_features.npy", mmap_mode="r")
    lu_fo = np.load(lu_dir / "frame_offsets.npy", allow_pickle=False)
    lu_el = np.load(lu_dir / "ep_lengths.npy", allow_pickle=False)
    lu_kin = torch.load(E32_CACHE_DIR / "libero_unseen_kinematics.pt", map_location="cpu", weights_only=False)
    lu_pairs = torch.load(E32_PAIRS_DIR / "libero_unseen_pairs.pt", map_location="cpu", weights_only=False)
    ctrl_pairs = build_libero_unseen_scene_controlled_pairs(lu_kin, lu_pairs, seed=37321)

    lu_ep = np.asarray(lu_kin["ep_ids"], dtype=np.int64)
    lu_st = np.asarray(lu_kin["seg_starts"], dtype=np.int64)
    z_lu_f32, _ = encode_clips_from_arrays(enc, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, batch_size=1024)
    Z_lu = extract_repr_array(torch.from_numpy(z_lu_f32).half(), "z_op")
    C_lu = encode_static_twins(e0, lu_ff, lu_fo, lu_el, lu_ep, lu_st, device, mode="first_frame")
    D_lu = Z_lu - STATIC_ALPHA * C_lu

    lu_geom = {
        "raw": _eval_geom_and_ret(Z_lu, lu_kin, lu_pairs, device, ctrl_pairs=ctrl_pairs),
        "dyn_only": _eval_geom_and_ret(D_lu, lu_kin, lu_pairs, device, ctrl_pairs=ctrl_pairs),
    }
    lu_probes = _eval_probes_triple(
        Z_lu, D_lu, C_lu,
        lu_kin["probe_is_train"],
        lu_kin["a10"].reshape(len(Z_lu), -1).astype(np.float32),
        lu_kin["obj_motion_12d"].astype(np.float32),
        lu_kin["manip_stage"],
        8,
        device,
    )

    # 3. LIBERO Spatial Combination Unseen-10 test
    co_kin = _extract_combo_test_3d_kinematics()
    co_ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    co_fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    co_el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    co_ep = np.asarray(co_kin["ep_arr"], dtype=np.int64)
    co_st = np.asarray(co_kin["fr_arr"], dtype=np.int64)
    z_co_f32, _ = encode_clips_from_arrays(enc, co_ff, co_fo, co_el, co_ep, co_st, device, batch_size=1024)
    Z_co = extract_repr_array(torch.from_numpy(z_co_f32).half(), "z_op")
    C_co = encode_static_twins(e0, co_ff, co_fo, co_el, co_ep, co_st, device, mode="first_frame")
    D_co = Z_co - STATIC_ALPHA * C_co

    co_tr = (co_ep % 2) == 0
    co_probes = _eval_probes_triple(
        Z_co, D_co, C_co,
        co_tr,
        co_kin["a7_seq"].reshape(len(Z_co), -1).astype(np.float32),
        co_kin["obj_motion_12d"].astype(np.float32),
        co_kin["manip_stage"].astype(np.int64),
        6,
        device,
    )
    co_geom_raw = _compute_geom_metrics(Z_co, device, seed=42)
    co_geom_dyn = _compute_geom_metrics(D_co, device, seed=42)

    # 4. RLBench-18 val+test
    rl_kin = _build_rlbench_eval_kinematics()
    rl_ff = np.load(E30_RLBENCH_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    rl_fo = np.load(E30_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    rl_el = np.load(E30_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    rl_ep = np.asarray(rl_kin["ep_arr"], dtype=np.int64)
    rl_st = np.asarray(rl_kin["fr_arr"], dtype=np.int64)
    z_rl_f32, _ = encode_clips_from_arrays(enc, rl_ff, rl_fo, rl_el, rl_ep, rl_st, device, batch_size=1024)
    Z_rl = extract_repr_array(torch.from_numpy(z_rl_f32).half(), "z_op")
    C_rl = encode_static_twins(e0, rl_ff, rl_fo, rl_el, rl_ep, rl_st, device, mode="first_frame")
    D_rl = Z_rl - STATIC_ALPHA * C_rl

    rl_tr = (rl_ep % 2) == 0
    rl_probes = _eval_probes_triple(
        Z_rl, D_rl, C_rl,
        rl_tr,
        rl_kin["a7_seq"].reshape(len(Z_rl), -1).astype(np.float32),
        rl_kin["obj_motion_3d"].astype(np.float32),
        rl_kin["manip_stage"].astype(np.int64),
        6,
        device,
    )
    rl_geom_raw = _compute_geom_metrics(Z_rl, device, seed=42)
    rl_geom_dyn = _compute_geom_metrics(D_rl, device, seed=42)

    pooled = {
        "raw": _pooled_3ds_geom(Z_ch, Z_co, Z_rl, device),
        "dyn_only": _pooled_3ds_geom(D_ch, D_co, D_rl, device),
    }

    return {
        "variant": variant,
        "label": str(VARIANT_SPECS[variant]["label"]),
        "step_tag": step_tag,
        "step": int(pl.get("step", -1)),
        "ckpt": str(ckpt_path),
        "chain_val_v100": {"geom_ret": ch_geom, "probes": ch_probes},
        "libero_unseen": {"geom_ret": lu_geom, "probes": lu_probes},
        "combination_test": {
            "geom_raw": {k: round(float(v), 4) for k, v in co_geom_raw.items()},
            "geom_dyn": {k: round(float(v), 4) for k, v in co_geom_dyn.items()},
            "probes": co_probes,
        },
        "rlbench_eval": {
            "geom_raw": {k: round(float(v), 4) for k, v in rl_geom_raw.items()},
            "geom_dyn": {k: round(float(v), 4) for k, v in rl_geom_dyn.items()},
            "probes": rl_probes,
        },
        "pooled_3ds": pooled,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--step-tag", type=str, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()

    ckpt = args.ckpt if args.ckpt is not None else encoder_ckpt(args.variant, args.step_tag, seed=args.seed)
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"

    reuse_out_p = E41_EVAL_DIR / f"reuse_audit_{args.variant}_{args.step_tag}.json"
    repr_out_p = E41_EVAL_DIR / f"repr_eval_{args.variant}_{args.step_tag}.json"
    if args.skip_if_done and reuse_out_p.is_file() and repr_out_p.is_file():
        print(f"[E41 Eval] Skipping completed {args.variant}@{args.step_tag}", flush=True)
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fm, pl = load_e41_model(ckpt, args.variant, dev)

    reuse_res = run_reuse_audit(fm, pl, args.variant, args.step_tag, ckpt, dev)
    atomic_write_json(reuse_res, reuse_out_p)

    wt_r = reuse_res["within_task_reuse"]["within_task_router"]
    wt_c = reuse_res["within_task_reuse"]["within_task_cos"]
    wt_x = reuse_res["within_task_reuse"]["within_task_random"]
    g_r8 = reuse_res["purity_all"]["Router_Top8"]
    g_c8 = reuse_res["purity_all"]["RawCos_Top8"]
    g_m = reuse_res["purity_all"]["Mutual_HighU"]
    g_hub = reuse_res["hubs_and_coverage"]["Router_Top8"]
    print(
        f"[E41 ReuseAudit:{args.variant}@{args.step_tag}] ({reuse_res['elapsed_sec']}s) | "
        f"Global R2(null/soft8)={reuse_res['reuse_1536_global']['r2_null']:.3f}/{reuse_res['reuse_1536_global']['r2_softK']:.3f} "
        f"MutU Cur/Fut={g_m.get('phys_cur_match_pct',0):.1f}%/{g_m.get('phys_fut_match_pct',0):.1f}% "
        f"Rtr8 Cur={g_r8['phys_cur_match_pct']:.1f}%(sT={g_r8['same_task_pct']:.1f}%,Cov={g_hub['donor_coverage_pct']:.1f}%,Gini={g_hub['gini']:.3f}) "
        f"Cos8 Cur={g_c8['phys_cur_match_pct']:.1f}% | "
        f"WithinTask CurM(Rtr/Cos/Rnd)={wt_r['overall']['topK_cur_match_pct']:.1f}%/{wt_c['overall']['topK_cur_match_pct']:.1f}%/{wt_x['overall']['topK_cur_match_pct']:.1f}% "
        f"R2(Rtr/Cos/Rnd)={wt_r['r2_softK']:.3f}/{wt_c['r2_softK']:.3f}/{wt_x['r2_softK']:.3f}",
        flush=True,
    )

    repr_res = run_repr_eval(fm, pl, args.variant, args.step_tag, ckpt, dev)
    atomic_write_json(repr_res, repr_out_p)
    ch = repr_res["chain_val_v100"]
    lu = repr_res["libero_unseen"]
    co = repr_res["combination_test"]
    rl = repr_res["rlbench_eval"]
    po = repr_res["pooled_3ds"]
    print(
        f"[E41 ReprEval:{args.variant}@{args.step_tag}] ({repr_res['elapsed_sec']}s) | "
        f"Chain xSc(r/d)={ch['geom_ret']['raw']['xsc_mAP']:.2f}%/{ch['geom_ret']['dyn_only']['xsc_mAP']:.2f}% "
        f"HN={ch['geom_ret']['raw']['hn_auroc']:.4f}/{ch['geom_ret']['dyn_only']['hn_auroc']:.4f} "
        f"Act/Obj/Stg(r)={ch['probes']['raw']['act_r2']:.4f}/{ch['probes']['raw']['obj_r2']:.4f}/{ch['probes']['raw']['stage_f1_pct']:.1f}% | "
        f"LU xScB(r/d)={lu['geom_ret']['raw']['lu_xSc_beh']:.4f}/{lu['geom_ret']['dyn_only']['lu_xSc_beh']:.4f} | "
        f"Combo Act/Obj(r)={co['probes']['raw']['act_r2']:.4f}/{co['probes']['raw']['obj_r2']:.4f} | "
        f"RLB Vel/Stg(r)={rl['probes']['raw']['act_r2']:.4f}/{rl['probes']['raw']['stage_f1_pct']:.1f}% | "
        f"Pool eRank/Aniso={po['raw']['pooled_erank']:.1f}/{po['raw']['pooled_aniso']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
