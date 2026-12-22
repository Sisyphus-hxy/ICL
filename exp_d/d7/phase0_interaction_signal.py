#!/usr/bin/env python3
"""D7 Phase 0.2: Feasibility & Incremental Discriminative Power of Local Interaction Signals (VAL ONLY).

Strictly operates ONLY on the Combination Validation Split (`ep_split == 0`: 670 episodes, 134 tasks,
7,031 chunks with `has_next`, 537 release chunks, 69 BiB release chunks). ZERO test-set episodes
(`ep_split == 1`) are ever loaded or used for signal design or selection!

Reuses D6.3's exact physical diagnostic protocol (`_compute_pair_controls`,
`_within_query_ols_cluster_se` clustered by query episode, within-query Spearman ρ,
motion-matched pairs, Same-GoalLoc BiB vs Non-BiB contrast) + a Val-only 2-fold
predictability & Donor Necessity probe on frozen D3 `(ctx_0, z_op)`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, DINOV2_P4X4_CACHE_DIR, OP_DIM
from exp_d.d6_3 import D63_CACHE_DIR
from exp_d.d6_3.part3_reuse_effectiveness import (
    _within_query_ols_cluster_se,
    compute_pair_physical_and_visual_features,
)
from exp_d.d7 import D7_PHASE0_DIR, ensure_dirs
from exp_d.d7.interaction_signals import extract_descriptor_vector


def _auc_and_cohens_d(pos: np.ndarray, neg: np.ndarray) -> Dict[str, float]:
    p = pos[np.isfinite(pos)]
    n = neg[np.isfinite(neg)]
    if len(p) < 5 or len(n) < 5:
        return {"auc": float("nan"), "d": float("nan"), "gap": float("nan"), "n_pos": len(p), "n_neg": len(n)}
    # Fast Mann-Whitney U -> ROC-AUC
    order = np.argsort(np.concatenate([p, n]))
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.float64)
    r_pos = ranks[: len(p)].sum()
    u = r_pos - len(p) * (len(p) + 1) / 2.0
    auc = u / (len(p) * len(n))
    sp = float(np.sqrt(0.5 * (p.var() + n.var()) + 1e-12))
    d = float((p.mean() - n.mean()) / sp)
    return {
        "auc": round(float(auc), 4),
        "d": round(d, 3),
        "gap": round(float(p.mean() - n.mean()), 4),
        "mean_pos": round(float(p.mean()), 4),
        "mean_neg": round(float(n.mean()), 4),
        "n_pos": int(len(p)),
        "n_neg": int(len(n)),
    }


def _within_query_spearman(
    q_ids: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    min_pairs: int = 6,
) -> Dict[str, Any]:
    """Mean within-query Spearman ρ between x (e.g. similarity) and y (e.g. physical error)."""
    uniq_q, inv_q = np.unique(q_ids, return_inverse=True)
    rhos = []
    for qi in range(len(uniq_q)):
        m = inv_q == qi
        if m.sum() < min_pairs:
            continue
        xv, yv = x[m], y[m]
        ok = np.isfinite(xv) & np.isfinite(yv)
        if ok.sum() < min_pairs or np.std(xv[ok]) < 1e-9 or np.std(yv[ok]) < 1e-9:
            continue
        r, _ = spearmanr(xv[ok], yv[ok])
        if np.isfinite(r):
            rhos.append(float(r))
    if not rhos:
        return {"n_q": 0, "rho": float("nan"), "p": float("nan")}
    arr = np.array(rhos, dtype=np.float64)
    try:
        _, pv = wilcoxon(arr)
    except Exception:
        pv = 1.0
    return {
        "n_q": int(len(arr)),
        "rho": round(float(arr.mean()), 4),
        "p": float(f"{pv:.2e}") if pv < 1e-3 else round(float(pv), 5),
    }


def _load_val_clips_only(meta: Dict[str, Any]) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """Load `clip_curr` and `clip_fut` ONLY for Val chunks (`ch['split'] == 0` & `has_next`)."""
    ch = meta["ch"]
    ep = meta["ep"]
    val_ch_idx = np.where((ch["split"] == 0) & ch["has_next"])[0]
    val_ep_indices = sorted(set(int(x) for x in ch["ep_idx"][val_ch_idx].tolist()))
    # Strictly assert ZERO test episodes!
    assert all(int(ep["split"][ei]) == 0 for ei in val_ep_indices), "Test leakage detected!"

    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    N_val = len(val_ch_idx)
    clip_curr = torch.empty((N_val, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    clip_fut = torch.empty((N_val, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)

    # Map global chunk idx -> local val index
    g2l = {int(g): i for i, g in enumerate(val_ch_idx.tolist())}
    mm_cache: Dict[str, np.ndarray] = {}
    for ei in val_ep_indices:
        gid = int(ep["gid"][ei])
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        ep_arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
        cs, ce = int(ep["chunk_start"][ei]), int(ep["chunk_end"][ei])
        M = int(ep["M"][ei])
        for g_ch in range(cs, ce):
            if g_ch not in g2l:
                continue
            loc_i = g2l[g_ch]
            m = int(ch["m"][g_ch])
            idx_c = np.minimum(4 * m + np.arange(CHUNK_FRAMES_S4), ln - 1)
            idx_f = np.minimum(4 * min(m + 1, M - 1) + np.arange(CHUNK_FRAMES_S4), ln - 1)
            clip_curr[loc_i] = torch.from_numpy(ep_arr[idx_c])
            clip_fut[loc_i] = torch.from_numpy(ep_arr[idx_f])
    mm_cache.clear()
    return val_ch_idx, clip_curr, clip_fut


def _build_val_pair_sets(meta: Dict[str, Any], val_ch_idx: np.ndarray, seed: int = 7001) -> Dict[str, Any]:
    """Build deterministic cross-task, same-stage Val pair pools (Release & Grasp) for D6.3 diagnostics."""
    rng = np.random.default_rng(seed)
    ch = meta["ch"]

    # Coarse container class for Val chunks (matches train audit: black_bowl vs table_region vs small_obj vs fixture)
    # Use prec_group_id / goal_container_id from shared_meta
    gc_vocab = meta["vocab"]["goal_container_names"]
    def _coarse_container(gc_id: int) -> str:
        nm = gc_vocab[int(gc_id)]
        if nm == "black_bowl":
            return "black_bowl"
        if nm.startswith("main_table_"):
            return "table_region"
        return nm

    val_ccls = np.array([_coarse_container(c) for c in ch["goal_container_id"][val_ch_idx]])

    def _sample_stage_pairs(stage_id: int, max_per_bucket: int = 10) -> Dict[str, np.ndarray]:
        loc_st = np.where(ch["macro_stage"][val_ch_idx] == stage_id)[0]
        g_st = val_ch_idx[loc_st]
        tid = ch["task_id"][g_st]
        src = ch["src_loc_id"][g_st]
        gex = ch["goal_exact_id"][g_st]
        gloc = ch["goal_loc_id"][g_st]
        bib = ch["is_bib"][g_st]
        ccls = val_ccls[loc_st]

        q_loc_l, d_loc_l = [], []
        for ii in range(len(loc_st)):
            valid = tid != tid[ii]  # strictly cross-task & cross-episode!
            m_ss = src == src[ii]
            m_gex = gex == gex[ii]
            m_gloc = gloc == gloc[ii]
            m_ccls = ccls == ccls[ii]
            m_obib = bib != bib[ii]

            buckets = [
                valid & (~m_ss) & m_gex,                  # DS_SG (exact same goal container+loc)
                valid & m_gloc & m_obib,                  # SameGoalLoc_OppBib (same loc, diff container!)
                valid & (~m_gloc) & m_ccls,               # CrossLoc_SameContainer
                valid & m_ss & (~m_gex),                  # SS_DG
                valid & (~m_ss) & (~m_gloc) & (~m_ccls),  # DS_DG (diff loc, diff container)
            ]
            chosen = set()
            for bm in buckets:
                cand = np.where(bm)[0]
                if len(cand) > 0:
                    take = cand if len(cand) <= max_per_bucket else rng.choice(cand, size=max_per_bucket, replace=False)
                    for jj in take.tolist():
                        chosen.add(jj)
            for jj in sorted(chosen):
                q_loc_l.append(int(loc_st[ii]))
                d_loc_l.append(int(loc_st[jj]))

        ql = np.array(q_loc_l, dtype=np.int64)
        dl = np.array(d_loc_l, dtype=np.int64)
        qg = val_ch_idx[ql]
        dg = val_ch_idx[dl]
        return {
            "q_loc": ql,
            "d_loc": dl,
            "q_glob": qg,
            "d_glob": dg,
            "same_src": (ch["src_loc_id"][qg] == ch["src_loc_id"][dg]),
            "same_gex": (ch["goal_exact_id"][qg] == ch["goal_exact_id"][dg]),
            "same_gloc": (ch["goal_loc_id"][qg] == ch["goal_loc_id"][dg]),
            "same_bib": (ch["is_bib"][qg] == ch["is_bib"][dg]),
            "same_ccls": (val_ccls[ql] == val_ccls[dl]),
            "q_bib": ch["is_bib"][qg],
            "d_bib": ch["is_bib"][dg],
        }

    return {
        "release": _sample_stage_pairs(3, max_per_bucket=10),
        "grasp": _sample_stage_pairs(1, max_per_bucket=6),
    }


def _compute_cosine_sim_for_pairs(
    vecs: torch.Tensor,
    q_loc: np.ndarray,
    d_loc: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(cos_sim, neg_l2_dist)` for pairs `(q_loc, d_loc)` using RMS-normalized vectors."""
    v = vecs.to(device=device, dtype=torch.float32)
    # Standardize per-sample norm for cosine, global RMS for L2
    rms = v.square().mean().sqrt().clamp_min(1e-6)
    v_rms = v / rms
    v_n = F.normalize(v, dim=-1, eps=1e-6)
    qt = torch.from_numpy(q_loc).to(device)
    dt = torch.from_numpy(d_loc).to(device)
    cos = (v_n[qt] * v_n[dt]).sum(dim=-1).cpu().numpy().astype(np.float64)
    neg_l2 = -(v_rms[qt] - v_rms[dt]).square().mean(dim=-1).sqrt().cpu().numpy().astype(np.float64)
    return cos, neg_l2


def _eval_signal_on_val(
    name: str,
    vecs: torch.Tensor,
    base_tgt_cos_rel: np.ndarray,
    base_tgt_cos_grp: np.ndarray,
    pair_sets: Dict[str, Any],
    ctrl_rel: Dict[str, np.ndarray],
    ctrl_grp: Dict[str, np.ndarray],
    meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Run full D6.3 Val physical diagnostic protocol on one candidate signal."""
    ch = meta["ch"]
    pr = pair_sets["release"]
    pg = pair_sets["grasp"]

    cos_r, nl2_r = _compute_cosine_sim_for_pairs(vecs, pr["q_loc"], pr["d_loc"], device)
    cos_g, nl2_g = _compute_cosine_sim_for_pairs(vecs, pg["q_loc"], pg["d_loc"], device)

    # ---- 1. Motion-matched & Same-GoalLoc Container Discrimination ----
    q_bib = pr["q_bib"]
    same_gex = pr["same_gex"]
    same_gloc = pr["same_gloc"]
    same_ccls = pr["same_ccls"]
    same_src = pr["same_src"]
    same_bib = pr["same_bib"]

    m_bib_exact = q_bib & (~same_src) & same_gex
    m_bib_opp = q_bib & same_gloc & (~same_bib)
    m_bib_xloc_samec = q_bib & (~same_gloc) & same_ccls
    m_nb_exact = (~q_bib) & (~same_src) & same_gex
    m_nb_opp = (~q_bib) & same_gloc & (~same_bib)

    # Motion-matched release pairs (similar 3D EE direction & speed!)
    m_mot = (ctrl_rel["cos_ee_3d"] > 0.70) & (ctrl_rel["abs_d_speed_cms"] < 8.0)
    m_mot_same_c = m_mot & same_gex
    m_mot_diff_c_samegl = m_mot & same_gloc & (~same_ccls)
    m_mot_diff_c_any = m_mot & (~same_ccls)

    disc = {
        "bib_exact_vs_sameGL_oppBib": _auc_and_cohens_d(cos_r[m_bib_exact], cos_r[m_bib_opp]),
        "bib_xLocSameCont_vs_sameGL_oppBib": _auc_and_cohens_d(cos_r[m_bib_xloc_samec], cos_r[m_bib_opp]),
        "bib_exact_vs_sameGL_oppBib_nl2": _auc_and_cohens_d(nl2_r[m_bib_exact], nl2_r[m_bib_opp]),
        "nonbib_exact_vs_sameGL_oppBib": _auc_and_cohens_d(cos_r[m_nb_exact], cos_r[m_nb_opp]),
        "motion_matched_exact_vs_sameGL_diffC": _auc_and_cohens_d(cos_r[m_mot_same_c], cos_r[m_mot_diff_c_samegl]),
        "motion_matched_exact_vs_any_diffC": _auc_and_cohens_d(cos_r[m_mot_same_c], cos_r[m_mot_diff_c_any]),
        "grasp_SSDG_vs_DSDG": _auc_and_cohens_d(
            cos_g[pg["same_src"] & (~pg["same_gex"])], cos_g[(~pg["same_src"]) & (~pg["same_gex"])]
        ),
    }

    # ---- 2. D6.3 Physical Sensitivity (Within-Query Spearman ρ, more negative = better!) ----
    q_r_ids = pr["q_glob"]
    q_g_ids = pg["q_glob"]
    phys_keys = [
        "traj_prerel_rmse_cm",
        "abs_d_ep_rel_dz_cm",
        "abs_d_ep_pre_vz_cms",
        "abs_d_ep_decel_cms",
        "abs_d_contact_before_rel_s",
    ]
    spearman_res: Dict[str, Any] = {"release_all": {}, "release_same_gloc": {}, "release_within_ds_sg": {}}
    m_sgl = same_gloc
    m_dssg = (~same_src) & same_gex
    for pk in phys_keys:
        spearman_res["release_all"][pk] = _within_query_spearman(q_r_ids, cos_r, ctrl_rel[pk])
        spearman_res["release_same_gloc"][pk] = _within_query_spearman(q_r_ids[m_sgl], cos_r[m_sgl], ctrl_rel[pk][m_sgl])
        spearman_res["release_within_ds_sg"][pk] = _within_query_spearman(
            q_r_ids[m_dssg], cos_r[m_dssg], ctrl_rel[pk][m_dssg]
        )
    spearman_res["grasp_app_rmse"] = _within_query_spearman(q_g_ids, cos_g, ctrl_grp["traj_app_ee_src_rmse_cm"])

    # ---- 3. D6.3 Controlled Partial-Effect Regressions (Cluster-Robust SE by Query Episode) ----
    # Standardize cos_r and base_tgt_cos_rel so beta is directly comparable per 1-SD change
    s_sig = (cos_r - cos_r.mean()) / max(cos_r.std(), 1e-8)
    s_tgt = (base_tgt_cos_rel - base_tgt_cos_rel.mean()) / max(base_tgt_cos_rel.std(), 1e-8)
    q_ep_r = ch["ep_idx"][q_r_ids]

    X_m3 = np.column_stack(
        [
            ctrl_rel["raw_dino_cos"],
            ctrl_rel["dino_v0_cos"],
            ctrl_rel["cos_ee_3d"],
            ctrl_rel["cos_ee_xy"],
            ctrl_rel["abs_d_speed_cms"],
            ctrl_rel["abs_d_vz_cms"],
            ctrl_rel["abs_d_decel_cms"],
            ctrl_rel["abs_d_grip_mms"],
            ctrl_rel["d_p_src_xy_cm"],
            ctrl_rel["d_p_goal_xy_cm"],
            ctrl_rel["abs_d_obj_goal_dz_cm"],
            ctrl_rel["abs_d_obj_goal_dxy_cm"],
        ]
    ).astype(np.float64)
    m3_names = [
        "raw_dino_cos", "dino_v0_cos", "cos_ee_3d", "cos_ee_xy",
        "abs_d_speed", "abs_d_vz", "abs_d_decel", "abs_d_grip",
        "d_p_src_xy", "d_p_goal_xy", "abs_d_og_dz", "abs_d_og_dxy",
    ]

    # Test 3A: Incremental prediction of physical compatibility OVER `tgt_reuse + M3`
    inc_reg: Dict[str, Any] = {}
    if name != "tgt_reuse":
        X_base = np.column_stack([s_tgt, X_m3])
        X_aug = np.column_stack([s_sig, s_tgt, X_m3])
        for y_name, y_vec in (
            ("neg_prerel_rmse", -ctrl_rel["traj_prerel_rmse_cm"].astype(np.float64)),
            ("neg_abs_d_rel_dz", -ctrl_rel["abs_d_ep_rel_dz_cm"].astype(np.float64)),
            ("neg_abs_d_pre_vz", -ctrl_rel["abs_d_ep_pre_vz_cms"].astype(np.float64)),
            ("I_same_goal_exact", same_gex.astype(np.float64)),
            ("I_same_container", same_ccls.astype(np.float64)),
        ):
            r_b = _within_query_ols_cluster_se(y_vec, X_base, q_r_ids, q_ep_r, ["s_tgt"] + m3_names)
            r_a = _within_query_ols_cluster_se(y_vec, X_aug, q_r_ids, q_ep_r, ["s_sig", "s_tgt"] + m3_names)
            inc_reg[y_name] = {
                "beta_sig": r_a["coefs"]["s_sig"]["beta"],
                "t_sig": r_a["coefs"]["s_sig"]["t"],
                "p_sig": r_a["coefs"]["s_sig"]["p"],
                "beta_tgt": r_a["coefs"]["s_tgt"]["beta"],
                "r2_base": r_b["r2_within"],
                "r2_aug": r_a["r2_within"],
                "delta_r2": round(r_a["r2_within"] - r_b["r2_within"], 5),
            }
        # Also specifically within SameGoalLoc (isolating container discrimination at identical location!)
        X_b_gl = X_base[m_sgl]
        X_a_gl = X_aug[m_sgl]
        for y_name, y_vec in (
            ("sameGL_neg_prerel_rmse", -ctrl_rel["traj_prerel_rmse_cm"][m_sgl].astype(np.float64)),
            ("sameGL_neg_abs_d_rel_dz", -ctrl_rel["abs_d_ep_rel_dz_cm"][m_sgl].astype(np.float64)),
            ("sameGL_I_same_container", same_ccls[m_sgl].astype(np.float64)),
        ):
            r_b = _within_query_ols_cluster_se(y_vec, X_b_gl, q_r_ids[m_sgl], q_ep_r[m_sgl], ["s_tgt"] + m3_names)
            r_a = _within_query_ols_cluster_se(y_vec, X_a_gl, q_r_ids[m_sgl], q_ep_r[m_sgl], ["s_sig", "s_tgt"] + m3_names)
            inc_reg[y_name] = {
                "beta_sig": r_a["coefs"]["s_sig"]["beta"],
                "t_sig": r_a["coefs"]["s_sig"]["t"],
                "p_sig": r_a["coefs"]["s_sig"]["p"],
                "beta_tgt": r_a["coefs"]["s_tgt"]["beta"],
                "r2_base": r_b["r2_within"],
                "r2_aug": r_a["r2_within"],
                "delta_r2": round(r_a["r2_within"] - r_b["r2_within"], 5),
            }

    # Test 3B (D6.3 Table 3.2 dual): Decompose `s_sig` onto I_same_goal_loc, I_same_goal_exact, I_same_ccls after M3!
    X_role = np.column_stack(
        [same_gloc.astype(np.float64), same_gex.astype(np.float64), same_ccls.astype(np.float64), X_m3]
    )
    r_role = _within_query_ols_cluster_se(
        s_sig, X_role, q_r_ids, q_ep_r, ["I_same_gloc", "I_same_gex", "I_same_ccls"] + m3_names
    )
    role_decomp = {
        k: r_role["coefs"][k] for k in ("I_same_gloc", "I_same_gex", "I_same_ccls")
    }

    return {
        "dim": int(vecs.shape[-1]),
        "disc": disc,
        "spearman": spearman_res,
        "incremental_over_tgt_reuse": inc_reg,
        "role_decomp_std_sim": role_decomp,
    }


def _probe_predictability_and_donor_necessity(
    name: str,
    vecs: torch.Tensor,
    ctx_val: torch.Tensor,
    zop_val: torch.Tensor,
    val_ch_idx: np.ndarray,
    meta: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Val-only 2-fold cross-episode MLP probe testing predictability & Donor Necessity from `(ctx_0, z_op)`.

    Trains a tiny FiLM-like probe on Val Fold 0 (`ep_idx % 2 == 0`) with self-prediction
    `(ctx_0, z_op_self) -> y_int` + Null `(ctx_0, 0) -> y_int`, then evaluates on held-out Val Fold 1
    under: Null, Self, Donor Shuffle, DS_SG (same exact goal), CrossLoc_SameContainer, and
    SameGL_OppBib (same location, different container)!
    """
    ch = meta["ch"]
    seed_everything(7042)
    N = len(val_ch_idx)
    # Normalize target globally on Fold 0 only (zero leakage!)
    ep_val = ch["ep_idx"][val_ch_idx]
    tr_m = (ep_val % 2) == 0
    ev_m = ~tr_m

    # Compress high-dim vecs only if needed? No, all interaction descriptors are <= 2400D (fast on GPU!)
    Y_raw = vecs.to(device=device, dtype=torch.float32)
    y_rms = Y_raw[tr_m].square().mean().sqrt().clamp_min(1e-5)
    Y = Y_raw / y_rms
    D_out = Y.shape[-1]

    # Pool ctx_0 and z_op across 32 cells -> compact per-camera mean+max or spatial-projected (fast!)
    # Better: use SpatialTokenProjector-like 2-layer MLP from (B, 32, 384) -> 256D matching D7's lightweight predictor!
    C = ctx_val.to(device=device, dtype=torch.float32)  # (N, 32, 384)
    Z = zop_val.to(device=device, dtype=torch.float32)  # (N, 32, 384)

    class TinyIntProbe(nn.Module):
        def __init__(self, d_out: int):
            super().__init__()
            self.c_tok = nn.Sequential(nn.LayerNorm(OP_DIM), nn.Linear(OP_DIM, 32), nn.GELU())
            self.z_tok = nn.Sequential(nn.LayerNorm(OP_DIM), nn.Linear(OP_DIM, 32), nn.GELU())
            self.c_proj = nn.Sequential(nn.LayerNorm(32 * 32), nn.Linear(32 * 32, 256), nn.GELU())
            self.z_proj = nn.Sequential(nn.LayerNorm(32 * 32), nn.Linear(32 * 32, 256), nn.GELU())
            self.film = nn.Linear(256, 512)
            self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, d_out))

        def forward(self, c: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            hc = self.c_proj(self.c_tok(c).flatten(1))
            hz = self.z_proj(self.z_tok(z).flatten(1))
            g, b = self.film(hz).chunk(2, dim=-1)
            h = hc * (1.0 + 0.5 * torch.tanh(g)) + b + 0.5 * hz
            return self.head(h)

    probe = TinyIntProbe(D_out).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    tr_idx = torch.from_numpy(np.where(tr_m)[0]).to(device)

    probe.train()
    for step in range(400):
        bi = tr_idx[torch.randint(0, len(tr_idx), (256,), device=device)]
        cb, zb, yb = C[bi], Z[bi], Y[bi]
        p_self = probe(cb, zb)
        p_null = probe(cb, torch.zeros_like(zb))
        l_self = F.smooth_l1_loss(p_self, yb, beta=1.0)
        l_null = F.smooth_l1_loss(p_null, yb, beta=1.0)
        loss = l_self + 0.5 * l_null
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    probe.eval()
    ev_loc = np.where(ev_m)[0]
    ev_glob = val_ch_idx[ev_loc]
    rng = np.random.default_rng(7099)

    with torch.inference_mode():
        ce = C[ev_loc]
        ze = Z[ev_loc]
        ye = Y[ev_loc]
        var_y = (ye - ye.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-6).item()

        p_null = probe(ce, torch.zeros_like(ze))
        p_self = probe(ce, ze)
        perm = torch.from_numpy(rng.permutation(len(ev_loc))).to(device)
        p_shuf = probe(ce, ze[perm])

        def _err(pred: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
            return F.smooth_l1_loss(pred, tgt, beta=1.0, reduction="none").mean(dim=-1).cpu().numpy()

        l_null_all = _err(p_null, ye)
        l_self_all = _err(p_self, ye)
        l_shuf_all = _err(p_shuf, ye)
        r2_null = 1.0 - float((p_null - ye).square().mean().item()) / var_y
        r2_self = 1.0 - float((p_self - ye).square().mean().item()) / var_y
        r2_shuf = 1.0 - float((p_shuf - ye).square().mean().item()) / var_y

        # Evaluate cross-task release donors on Fold 1 (using all Val Fold 1 same-stage donors!)
        rel_sub = np.where(ch["macro_stage"][ev_glob] == 3)[0]
        g_rel = ev_glob[rel_sub]
        tid = ch["task_id"][g_rel]
        src = ch["src_loc_id"][g_rel]
        gex = ch["goal_exact_id"][g_rel]
        gloc = ch["goal_loc_id"][g_rel]
        bib = ch["is_bib"][g_rel]

        def _eval_donor_cat(cond_fn) -> Dict[str, float]:
            gains_null, gains_shuf = [], []
            for ii in range(len(rel_sub)):
                cand = np.where(cond_fn(ii))[0]
                if len(cand) == 0:
                    continue
                pick = cand if len(cand) <= 5 else rng.choice(cand, size=5, replace=False)
                qi = rel_sub[ii]
                ci = ce[qi : qi + 1].expand(len(pick), -1, -1)
                zi = ze[rel_sub[pick]]
                yi = ye[qi : qi + 1].expand(len(pick), -1)
                pi = probe(ci, zi)
                li = _err(pi, yi).mean()
                gains_null.append(float(l_null_all[qi] - li))
                gains_shuf.append(float(l_shuf_all[qi] - li))
            if not gains_null:
                return {"n": 0}
            return {
                "n": len(gains_null),
                "gain_vs_null": round(float(np.mean(gains_null)), 5),
                "gain_vs_shuf": round(float(np.mean(gains_shuf)), 5),
            }

        rel_eval = {
            "all_DS_SG": _eval_donor_cat(lambda i: (tid != tid[i]) & (src != src[i]) & (gex == gex[i])),
            "all_SameGL_OppBib": _eval_donor_cat(lambda i: (tid != tid[i]) & (gloc == gloc[i]) & (bib != bib[i])),
            "all_DS_DG": _eval_donor_cat(lambda i: (tid != tid[i]) & (src != src[i]) & (gloc != gloc[i]) & (bib != bib[i])),
            "bib_DS_SG": _eval_donor_cat(lambda i: bib[i] and (tid != tid[i]) & (src != src[i]) & (gex == gex[i])),
            "bib_SameGL_OppBib": _eval_donor_cat(lambda i: bib[i] and (tid != tid[i]) & (gloc == gloc[i]) & (~bib)),
            "bib_xLoc_SameBib": _eval_donor_cat(lambda i: bib[i] and (tid != tid[i]) & (gloc != gloc[i]) & bib),
        }

    return {
        "r2_null": round(r2_null, 4),
        "r2_self": round(r2_self, 4),
        "r2_shuf": round(r2_shuf, 4),
        "self_gain_over_null_r2": round(r2_self - r2_null, 4),
        "donor_shuf_drop_r2": round(r2_self - r2_shuf, 4),
        "loss_null": round(float(l_null_all.mean()), 5),
        "loss_self": round(float(l_self_all.mean()), 5),
        "loss_shuf": round(float(l_shuf_all.mean()), 5),
        "release_cross_task_probe": rel_eval,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7 Phase 0.2 Interaction Signal Feasibility (VAL ONLY)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    meta = torch.load(D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    m_d3 = torch.load(D63_CACHE_DIR / "model_d3_cell_reuse.pt", map_location="cpu", weights_only=False)

    val_ch_idx, clip_curr, clip_fut = _load_val_clips_only(meta)
    frame0 = clip_curr[:, 0]  # STRICTLY frame t0 only! NEVER clip_curr[:, 1:]!
    N_val = len(val_ch_idx)
    print(f"[Phase0.2] Loaded VAL ONLY: {N_val} chunks in {time.monotonic()-t0:.1f}s (ZERO test chunks!)", flush=True)

    pair_sets = _build_val_pair_sets(meta, val_ch_idx, seed=7001)
    print(
        f"[Phase0.2] Val pairs: release={len(pair_sets['release']['q_loc'])}, grasp={len(pair_sets['grasp']['q_loc'])}",
        flush=True,
    )
    ctrl_rel = compute_pair_physical_and_visual_features(
        pair_sets["release"]["q_glob"], pair_sets["release"]["d_glob"], meta, device
    )
    ctrl_grp = compute_pair_physical_and_visual_features(
        pair_sets["grasp"]["q_glob"], pair_sets["grasp"]["d_glob"], meta, device
    )

    # Baseline 0: D3 original `tgt_reuse` and saliency-gated `tgt_reuse_act`
    tgt_val = meta["tgt_reuse"][val_ch_idx].float()
    gate_val = meta["saliency_gate"][val_ch_idx].float()
    ctx_val = meta["ctx_reuse"][val_ch_idx].float()
    zop_val = m_d3["z_op"][val_ch_idx].float()

    base_vecs = {
        "tgt_reuse": tgt_val.reshape(N_val, -1),
        "tgt_reuse_act": (tgt_val * gate_val.unsqueeze(-1)).reshape(N_val, -1),
    }
    base_tgt_cos_rel, _ = _compute_cosine_sim_for_pairs(
        base_vecs["tgt_reuse"], pair_sets["release"]["q_loc"], pair_sets["release"]["d_loc"], device
    )
    base_tgt_cos_grp, _ = _compute_cosine_sim_for_pairs(
        base_vecs["tgt_reuse"], pair_sets["grasp"]["q_loc"], pair_sets["grasp"]["d_loc"], device
    )

    candidate_names = [
        # Priority #1: Simple SSM diff
        "ssm_diff_fut",
        "ssm_diff_fut_step",
        "ssm_diff_fut_uncentered",
        "ssm_diff_fut_local",
        # Anchor-referenced SSM diff (t0 -> fut)
        "ssm_diff_ref_only",
        "ssm_diff_ref",
        "ssm_diff_ref_local",
        # Cross-time antisymmetric spatial flow
        "cross_flow_fut",
        "cross_flow_ref",
        # Motion coupling & relative motion
        "motion_coupling_fut",
        # Combined local interaction descriptors
        "int_fut_full",
        "ssm_flow_ref",
        "int_ref_full",
        # Non-pairwise raw DINO feature diff controls
        "raw_dino_fut_vel",
        "raw_dino_ref_diff",
    ]

    # Compute all candidate descriptors in batches on GPU
    all_results: Dict[str, Any] = {
        "split": "val_only_zero_test",
        "n_val_chunks": int(N_val),
        "n_val_release_pairs": int(len(pair_sets["release"]["q_loc"])),
        "n_val_grasp_pairs": int(len(pair_sets["grasp"]["q_loc"])),
        "signals": {},
        "camera_ablations": {},
        "predictability_probes": {},
    }

    for bname, bvec in base_vecs.items():
        all_results["signals"][bname] = _eval_signal_on_val(
            bname, bvec, base_tgt_cos_rel, base_tgt_cos_grp, pair_sets, ctrl_rel, ctrl_grp, meta, device
        )

    def _extract_batched(cname: str, cam_slice: Optional[int] = None) -> torch.Tensor:
        outs = []
        bs = 256
        with torch.inference_mode():
            for s in range(0, N_val, bs):
                e = min(s + bs, N_val)
                cf_b = clip_fut[s:e].to(device=device, dtype=torch.float32)
                f0_b = frame0[s:e].to(device=device, dtype=torch.float32)
                outs.append(extract_descriptor_vector(cf_b, f0_b, cname, cam_slice=cam_slice).cpu())
        return torch.cat(outs, dim=0)

    cached_vecs: Dict[str, torch.Tensor] = {}
    for cname in candidate_names:
        vec = _extract_batched(cname)
        res = _eval_signal_on_val(
            cname, vec, base_tgt_cos_rel, base_tgt_cos_grp, pair_sets, ctrl_rel, ctrl_grp, meta, device
        )
        all_results["signals"][cname] = res
        if cname in ("ssm_diff_fut", "ssm_diff_ref", "cross_flow_fut", "motion_coupling_fut", "int_fut_full", "ssm_flow_ref", "int_ref_full"):
            cached_vecs[cname] = vec
        d_bib = res["disc"]["bib_exact_vs_sameGL_oppBib"]
        d_xloc = res["disc"]["bib_xLocSameCont_vs_sameGL_oppBib"]
        rho_rmse = res["spearman"]["release_all"]["traj_prerel_rmse_cm"]["rho"]
        rho_sgl = res["spearman"]["release_same_gloc"]["traj_prerel_rmse_cm"]["rho"]
        inc = res["incremental_over_tgt_reuse"].get("sameGL_I_same_container", {})
        print(
            f"  {cname:25s} (D={res['dim']:5d}) | BiB Ex/Opp AUC={d_bib['auc']:.3f}(d={d_bib['d']:+.2f}) "
            f"xLoc/Opp AUC={d_xloc['auc']:.3f} | ρ(RMSE all/sGL)={rho_rmse:+.3f}/{rho_sgl:+.3f} | "
            f"inc_sGL_cont β={inc.get('beta_sig', 0):+.4f}(t={inc.get('t_sig', 0):+.2f}, ΔR²={inc.get('delta_r2', 0):.4f})",
            flush=True,
        )

    # Camera ablations (cam0=agentview vs cam1=eye_in_hand) on key interaction descriptors
    print("\n[Phase0.2] Camera ablations (cam0=agentview, cam1=eye_in_hand)...", flush=True)
    for cname in ("ssm_diff_fut", "ssm_diff_ref", "int_fut_full", "int_ref_full"):
        for ci, ctag in ((0, "cam0_agentview"), (1, "cam1_wrist")):
            vec_c = _extract_batched(cname, cam_slice=ci)
            key = f"{cname}__{ctag}"
            res_c = _eval_signal_on_val(
                key, vec_c, base_tgt_cos_rel, base_tgt_cos_grp, pair_sets, ctrl_rel, ctrl_grp, meta, device
            )
            all_results["camera_ablations"][key] = res_c
            d_bib = res_c["disc"]["bib_exact_vs_sameGL_oppBib"]
            d_xloc = res_c["disc"]["bib_xLocSameCont_vs_sameGL_oppBib"]
            rho_sgl = res_c["spearman"]["release_same_gloc"]["traj_prerel_rmse_cm"]["rho"]
            print(
                f"  {key:38s} | BiB Ex/Opp AUC={d_bib['auc']:.3f}(d={d_bib['d']:+.2f}) "
                f"xLoc/Opp AUC={d_xloc['auc']:.3f} | ρ(sGL RMSE)={rho_sgl:+.3f}",
                flush=True,
            )

    # Val 2-fold Predictability & Donor Necessity probes on frozen D3 (ctx_0, z_op)
    print("\n[Phase0.2] Val 2-fold predictability & Donor Necessity probes...", flush=True)
    probe_targets = {
        "tgt_reuse": base_vecs["tgt_reuse"],
        **{k: cached_vecs[k] for k in ("ssm_diff_fut", "ssm_diff_ref", "cross_flow_fut", "motion_coupling_fut", "int_fut_full", "ssm_flow_ref", "int_ref_full")},
    }
    for pname, pvec in probe_targets.items():
        pr_res = _probe_predictability_and_donor_necessity(pname, pvec, ctx_val, zop_val, val_ch_idx, meta, device)
        all_results["predictability_probes"][pname] = pr_res
        rc = pr_res["release_cross_task_probe"]
        print(
            f"  Probe {pname:22s}: R2(null/self/shuf)={pr_res['r2_null']:.3f}/{pr_res['r2_self']:.3f}/{pr_res['r2_shuf']:.3f} "
            f"(shufDrop={pr_res['donor_shuf_drop_r2']:+.3f}) | "
            f"BiB gain(DS_SG vs OppBib)={rc['bib_DS_SG'].get('gain_vs_null', 0):+.5f} vs {rc['bib_SameGL_OppBib'].get('gain_vs_null', 0):+.5f}",
            flush=True,
        )

    out_path = D7_PHASE0_DIR / "phase0_interaction_signal.json"
    atomic_write_json(all_results, out_path)
    print(f"\n[Phase0.2] Saved -> {out_path} ({time.monotonic()-t0:.1f}s)", flush=True)

    # Print baseline comparison summary
    print("\n=== Baseline tgt_reuse Reference ===")
    for bname in ("tgt_reuse", "tgt_reuse_act"):
        r = all_results["signals"][bname]
        d_bib = r["disc"]["bib_exact_vs_sameGL_oppBib"]
        d_xloc = r["disc"]["bib_xLocSameCont_vs_sameGL_oppBib"]
        rho_rmse = r["spearman"]["release_all"]["traj_prerel_rmse_cm"]["rho"]
        rho_sgl = r["spearman"]["release_same_gloc"]["traj_prerel_rmse_cm"]["rho"]
        print(
            f"  {bname:25s} (D={r['dim']:5d}) | BiB Ex/Opp AUC={d_bib['auc']:.3f}(d={d_bib['d']:+.2f}) "
            f"xLoc/Opp AUC={d_xloc['auc']:.3f} | ρ(RMSE all/sGL)={rho_rmse:+.3f}/{rho_sgl:+.3f}"
        )


if __name__ == "__main__":
    main()
