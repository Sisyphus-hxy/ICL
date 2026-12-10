#!/usr/bin/env python3
"""Experiment B: Confounder-Controlled Counterfactual Donor Tests for E37 Reuse Graph Audit.

For the SAME Query `i` (controlling query difficulty L_null, stage, horizon H=16, motion amplitude)
and strictly caliper-matched counterfactual Donors `(j_A, j_B)` (controlling donor speed, visual
similarity, scene status, or physical behavior depending on the contrast):
  - B1 (Behavior vs Visual):
      * B1a: Cross-Scene Same-Behavior vs Same-Scene Diff-Behavior (matched speed & progress)
      * B1b: Pure Visual Bonus — Same-Scene Same-Beh vs Cross-Scene Same-Beh (matched behavior & speed)
      * B1c: Pure Behavior Gain — Cross-Scene Same-Beh vs Cross-Scene Diff-Beh (matched visual & speed)
  - B2 (Current vs Future):
      * B2a: Same-Current/Diff-Future vs Diff-Current/Same-Future (cross-scene, matched visual & speed)
      * B2b: High-Current/Low-Anchor-Δz⁰ vs Low-Current/High-Anchor-Δz⁰ (cross-scene, matched visual & speed)
  - B3 (Domain / Camera):
      * B3a_1: Same-Dataset vs Cross-Dataset Same-Robot (Chain <-> Combo, matched behavior & speed)
      * B3a_2: Same-Domain vs Cross-Embodiment/Camera (LIBERO <-> RLBench, matched behavior & speed)
      * B3a_3: Cross-Embodiment Same-Behavior vs Same-Domain Diff-Behavior (matched speed)
      * B3b:   Wrist-Camera Removal Interventions on 1536 Pool (Standard vs Masked/Zero/Shuffled Wrist)
      * B3c:   DROID Held-Out Val Non-Shared-Wrist Reuse/Router/Utility Control (400 episodes)

Reports matching coverage, post-match confounder balance, frozen-Predictor Utility ΔU,
Prediction Loss ΔL, Router Score & Percentile Rank, Raw Cosine & Rank, Win-Rate,
and 2,000-resample paired Bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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
    STAGE_NAMES,
    ensure_audit_dirs,
)
from e37.edge_audit.pairwise_features import build_pairwise_feature_dict


def _paired_bootstrap_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 37820,
) -> Dict[str, float]:
    diff = (vals_a - vals_b).astype(np.float64)
    n = len(diff)
    if n == 0:
        return {
            "n": 0, "mean_a": float("nan"), "mean_b": float("nan"),
            "delta_mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"),
            "win_rate_pct": float("nan"), "p_two_sided": float("nan"),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    # Two-sided bootstrap p-value against null delta == 0
    p_lo = float(np.mean(boots <= 0.0))
    p_hi = float(np.mean(boots >= 0.0))
    p_val = min(1.0, 2.0 * min(p_lo, p_hi))
    return {
        "n": int(n),
        "mean_a": round(float(np.mean(vals_a)), 5),
        "mean_b": round(float(np.mean(vals_b)), 5),
        "delta_mean": round(float(diff.mean()), 5),
        "delta_median": round(float(np.median(diff)), 5),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
        "win_rate_pct": round(100.0 * float(np.mean(vals_a > vals_b)), 2),
        "p_boot": round(p_val, 5),
    }


def _compute_row_ranks_and_pct(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 1-indexed descending rank (1=best donor, N-1=worst) and percentile in [0, 1]
    strictly over off-diagonal donors."""
    N = M.shape[0]
    Mc = M.copy()
    np.fill_diagonal(Mc, -1e9)
    order = np.argsort(-Mc, axis=1)
    ranks = np.empty((N, N), dtype=np.int32)
    rows = np.arange(N)[:, None]
    ranks[rows, order] = np.arange(1, N + 1, dtype=np.int32)[None, :]
    # Diagonal got rank N; valid off-diagonal donors have ranks in [1, N-1]
    pct = 1.0 - (ranks.astype(np.float32) - 1.0) / float(N - 2)
    return ranks, pct


def _match_best_pair_for_query(
    cands_a: np.ndarray,
    cands_b: np.ndarray,
    cost_fn,
    max_cost: float,
) -> Optional[Tuple[int, int, float]]:
    """Given candidate donor arrays `cands_a` and `cands_b` for a single query, find the
    pair (a, b) minimizing confounder distance `cost_fn(a, b)` below `max_cost`."""
    if len(cands_a) == 0 or len(cands_b) == 0:
        return None
    # Limit to top 60 candidates per side if huge (already sorted or subsampled cleanly)
    ca = cands_a[:80] if len(cands_a) > 80 else cands_a
    cb = cands_b[:80] if len(cands_b) > 80 else cands_b
    C = cost_fn(ca, cb)  # (len(ca), len(cb))
    flat_idx = int(np.argmin(C))
    best_cost = float(C.flat[flat_idx])
    if best_cost > max_cost:
        return None
    ia, ib = divmod(flat_idx, len(cb))
    return int(ca[ia]), int(cb[ib]), best_cost


def build_counterfactual_pairs(
    bank: Dict[str, np.ndarray],
    feats: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Build strictly deterministic, model-independent counterfactual donor pairs `(q, a, b)`
    for EVERY contrast using ONLY offline physical GT & raw CLIP visual features."""
    ds_id = bank["ds_id"]
    cam_id = bank["cam_setup_id"]
    scene_id = bank["scene_id"]
    cur_stage = bank["cur_stage"]
    fut_stage = bank["fut_stage"]
    cur_grip = bank["cur_grip_bin"]
    fut_grip = bank["fut_grip_bin"]
    log_spd = np.log(bank["cur_speed"] + 0.15).astype(np.float32)
    rel_t = bank["rel_time"].astype(np.float32)
    N = len(ds_id)

    cur_traj = feats["cur_traj_cos"]
    fut_traj = feats["fut_traj_cos"]
    vis_ext = feats["vis_ext_cos"]
    vis_both = feats["vis_both_cos"]
    anc_dz = feats["anchor_dz_cos"]

    # Per-dataset visual quantiles (strictly off-diagonal within dataset)
    ds_vis_med = {}
    ds_vis_p65 = {}
    for d in range(3):
        m = (ds_id[:, None] == d) & (ds_id[None, :] == d) & (~np.eye(N, dtype=bool))
        vals = vis_ext[m]
        ds_vis_med[d] = float(np.median(vals))
        ds_vis_p65[d] = float(np.percentile(vals, 65))

    def _pack(name: str, label_a: str, label_b: str, elig_mask: np.ndarray,
              q_list: List[int], a_list: List[int], b_list: List[int]) -> Dict[str, Any]:
        q_arr = np.array(q_list, dtype=np.int64)
        a_arr = np.array(a_list, dtype=np.int64)
        b_arr = np.array(b_list, dtype=np.int64)
        n_elig = int(elig_mask.sum())
        n_mat = len(q_arr)
        # Confounder balance diagnostics
        balance = {}
        if n_mat > 0:
            balance = {
                "mean_abs_d_log_speed": round(float(np.mean(np.abs(log_spd[a_arr] - log_spd[b_arr]))), 4),
                "mean_abs_d_rel_time": round(float(np.mean(np.abs(rel_t[a_arr] - rel_t[b_arr]))), 4),
                "mean_vis_both_a": round(float(np.mean(vis_both[q_arr, a_arr])), 4),
                "mean_vis_both_b": round(float(np.mean(vis_both[q_arr, b_arr])), 4),
                "mean_vis_ext_a": round(float(np.mean(vis_ext[q_arr, a_arr])), 4),
                "mean_vis_ext_b": round(float(np.mean(vis_ext[q_arr, b_arr])), 4),
                "mean_cur_traj_a": round(float(np.mean(cur_traj[q_arr, a_arr])), 4),
                "mean_cur_traj_b": round(float(np.mean(cur_traj[q_arr, b_arr])), 4),
                "mean_fut_traj_a": round(float(np.mean(fut_traj[q_arr, a_arr])), 4),
                "mean_fut_traj_b": round(float(np.mean(fut_traj[q_arr, b_arr])), 4),
                "mean_anc_dz_a": round(float(np.mean(anc_dz[q_arr, a_arr])), 4),
                "mean_anc_dz_b": round(float(np.mean(anc_dz[q_arr, b_arr])), 4),
                "same_stage_cur_a_pct": round(100.0 * float(np.mean(cur_stage[q_arr] == cur_stage[a_arr])), 1),
                "same_stage_cur_b_pct": round(100.0 * float(np.mean(cur_stage[q_arr] == cur_stage[b_arr])), 1),
                "same_stage_fut_a_pct": round(100.0 * float(np.mean(fut_stage[q_arr] == fut_stage[a_arr])), 1),
                "same_stage_fut_b_pct": round(100.0 * float(np.mean(fut_stage[q_arr] == fut_stage[b_arr])), 1),
                "same_scene_a_pct": round(100.0 * float(np.mean(scene_id[q_arr] == scene_id[a_arr])), 1),
                "same_scene_b_pct": round(100.0 * float(np.mean(scene_id[q_arr] == scene_id[b_arr])), 1),
                "same_ds_a_pct": round(100.0 * float(np.mean(ds_id[q_arr] == ds_id[a_arr])), 1),
                "same_ds_b_pct": round(100.0 * float(np.mean(ds_id[q_arr] == ds_id[b_arr])), 1),
            }
        return {
            "name": name,
            "label_a": label_a,
            "label_b": label_b,
            "n_eligible": n_elig,
            "n_matched": n_mat,
            "coverage_pct": round(100.0 * n_mat / max(n_elig, 1), 2),
            "q_idx": q_arr,
            "a_idx": a_arr,
            "b_idx": b_arr,
            "confounder_balance": balance,
        }

    contrasts: Dict[str, Dict[str, Any]] = {}
    all_elig = np.ones(N, dtype=bool)

    # -------------------------------------------------------------------------
    # B1a: Cross-Scene Same-Behavior vs Same-Scene Diff-Behavior (within dataset)
    # -------------------------------------------------------------------------
    ql, al, bl = [], [], []
    for i in range(N):
        d = int(ds_id[i])
        same_d = (ds_id == d)
        same_d[i] = False
        # A: Cross-Scene Same-Behavior (low exterior visual sim, high physical match)
        m_a = (
            same_d
            & (scene_id != scene_id[i])
            & (vis_ext[i] <= ds_vis_med[d])
            & (cur_stage == cur_stage[i])
            & (cur_grip == cur_grip[i])
            & (cur_traj[i] >= 0.45)
        )
        # B: Same-Scene Diff-Behavior (high exterior visual sim, different stage & motion)
        m_b = (
            same_d
            & (scene_id == scene_id[i])
            & (vis_ext[i] >= ds_vis_p65[d])
            & (cur_stage != cur_stage[i])
            & (cur_traj[i] <= 0.15)
        )
        ca = np.flatnonzero(m_a)
        cb = np.flatnonzero(m_b)
        if len(ca) > 0 and len(cb) > 0:
            # Sort A by best physical match, B by highest visual sim
            ca = ca[np.argsort(-(cur_traj[i, ca] + 0.5 * fut_traj[i, ca]))]
            cb = cb[np.argsort(-vis_ext[i, cb])]
            def _cost_b1a(aa, bb):
                d_spd = np.abs(log_spd[aa, None] - log_spd[None, bb])
                d_rt = np.abs(rel_t[aa, None] - rel_t[None, bb])
                # Strict speed caliper 0.45, soft progress matching
                return np.where(d_spd <= 0.45, d_spd + 0.5 * d_rt, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b1a, max_cost=0.80)
            if res is not None:
                ql.append(i); al.append(res[0]); bl.append(res[1])
    contrasts["B1a_beh_vs_vis"] = _pack(
        "B1a_beh_vs_vis", "Cross-Scene Same-Behavior", "Same-Scene Diff-Behavior", all_elig, ql, al, bl
    )

    # -------------------------------------------------------------------------
    # B1b: Pure Visual Bonus (Same-Scene Same-Beh vs Cross-Scene Same-Beh, matched behavior!)
    # -------------------------------------------------------------------------
    ql, al, bl = [], [], []
    for i in range(N):
        d = int(ds_id[i])
        same_d = (ds_id == d)
        same_d[i] = False
        beh_ok = (cur_stage == cur_stage[i]) & (cur_grip == cur_grip[i]) & (cur_traj[i] >= 0.40)
        ca = np.flatnonzero(same_d & (scene_id == scene_id[i]) & beh_ok)
        cb = np.flatnonzero(same_d & (scene_id != scene_id[i]) & (vis_ext[i] <= ds_vis_med[d]) & beh_ok)
        if len(ca) > 0 and len(cb) > 0:
            def _cost_b1b(aa, bb):
                d_cur = np.abs(cur_traj[i, aa][:, None] - cur_traj[i, bb][None, :])
                d_fut = np.abs(fut_traj[i, aa][:, None] - fut_traj[i, bb][None, :])
                d_spd = np.abs(log_spd[aa][:, None] - log_spd[bb][None, :])
                ok = (d_cur <= 0.15) & (d_fut <= 0.25) & (d_spd <= 0.45)
                return np.where(ok, d_cur + 0.7 * d_fut + 0.5 * d_spd, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b1b, max_cost=1.0)
            if res is not None:
                ql.append(i); al.append(res[0]); bl.append(res[1])
    contrasts["B1b_pure_visual_fixed_beh"] = _pack(
        "B1b_pure_visual_fixed_beh", "Same-Scene Same-Behavior", "Cross-Scene Same-Behavior", all_elig, ql, al, bl
    )

    # -------------------------------------------------------------------------
    # B1c: Pure Behavior Gain (Cross-Scene Same-Beh vs Cross-Scene Diff-Beh, matched visual!)
    # -------------------------------------------------------------------------
    ql, al, bl = [], [], []
    for i in range(N):
        d = int(ds_id[i])
        same_d = (ds_id == d) & (scene_id != scene_id[i])
        same_d[i] = False
        ca = np.flatnonzero(same_d & (cur_stage == cur_stage[i]) & (cur_grip == cur_grip[i]) & (cur_traj[i] >= 0.45))
        cb = np.flatnonzero(same_d & (cur_stage != cur_stage[i]) & (cur_traj[i] <= 0.10))
        if len(ca) > 0 and len(cb) > 0:
            ca = ca[np.argsort(-cur_traj[i, ca])]
            cb = cb[np.argsort(cur_traj[i, cb])]
            def _cost_b1c(aa, bb):
                d_vis = np.abs(vis_both[i, aa][:, None] - vis_both[i, bb][None, :])
                d_spd = np.abs(log_spd[aa][:, None] - log_spd[bb][None, :])
                ok = (d_vis <= 0.06) & (d_spd <= 0.40)
                return np.where(ok, 4.0 * d_vis + d_spd, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b1c, max_cost=1.0)
            if res is not None:
                ql.append(i); al.append(res[0]); bl.append(res[1])
    contrasts["B1c_pure_beh_fixed_vis"] = _pack(
        "B1c_pure_beh_fixed_vis", "Cross-Scene Same-Behavior", "Cross-Scene Diff-Behavior", all_elig, ql, al, bl
    )

    # -------------------------------------------------------------------------
    # B2a: Current vs Future (Cross-Scene, Same-DS, Matched Visual & Speed!)
    #   A = Same-Current / Diff-Future  vs  B = Diff-Current / Same-Future
    # -------------------------------------------------------------------------
    ql, al, bl = [], [], []
    for i in range(N):
        d = int(ds_id[i])
        same_d = (ds_id == d) & (scene_id != scene_id[i])
        same_d[i] = False
        ca = np.flatnonzero(
            same_d
            & (cur_stage == cur_stage[i]) & (cur_grip == cur_grip[i]) & (cur_traj[i] >= 0.45)
            & (fut_stage != fut_stage[i]) & (fut_traj[i] <= 0.15)
        )
        cb = np.flatnonzero(
            same_d
            & (cur_stage != cur_stage[i]) & (cur_traj[i] <= 0.15)
            & (fut_stage == fut_stage[i]) & (fut_grip == fut_grip[i]) & (fut_traj[i] >= 0.45)
        )
        if len(ca) > 0 and len(cb) > 0:
            ca = ca[np.argsort(-(cur_traj[i, ca] - fut_traj[i, ca]))]
            cb = cb[np.argsort(-(fut_traj[i, cb] - cur_traj[i, cb]))]
            def _cost_b2a(aa, bb):
                d_vis = np.abs(vis_both[i, aa][:, None] - vis_both[i, bb][None, :])
                d_spd = np.abs(log_spd[aa][:, None] - log_spd[bb][None, :])
                ok = (d_vis <= 0.10) & (d_spd <= 0.45)
                return np.where(ok, 3.0 * d_vis + d_spd, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b2a, max_cost=1.2)
            if res is not None:
                ql.append(i); al.append(res[0]); bl.append(res[1])
    contrasts["B2a_cur_vs_fut"] = _pack(
        "B2a_cur_vs_fut", "Same-Current / Diff-Future", "Diff-Current / Same-Future", all_elig, ql, al, bl
    )

    # -------------------------------------------------------------------------
    # B2b: Current Physical vs Anchor Latent Dynamics Δz^0 (Cross-Scene, Matched Visual & Speed!)
    #   A = High-Current / Low-Anchor-Δz⁰  vs  B = Low-Current / High-Anchor-Δz⁰
    # -------------------------------------------------------------------------
    ql, al, bl = [], [], []
    for i in range(N):
        d = int(ds_id[i])
        same_d = (ds_id == d) & (scene_id != scene_id[i])
        same_d[i] = False
        ca = np.flatnonzero(
            same_d
            & (cur_stage == cur_stage[i]) & (cur_traj[i] >= 0.45)
            & (anc_dz[i] <= 0.08)
        )
        cb = np.flatnonzero(
            same_d
            & (cur_stage != cur_stage[i]) & (cur_traj[i] <= 0.10)
            & (anc_dz[i] >= 0.30)
        )
        if len(ca) > 0 and len(cb) > 0:
            ca = ca[np.argsort(-(cur_traj[i, ca] - anc_dz[i, ca]))]
            cb = cb[np.argsort(-(anc_dz[i, cb] - cur_traj[i, cb]))]
            def _cost_b2b(aa, bb):
                d_vis = np.abs(vis_both[i, aa][:, None] - vis_both[i, bb][None, :])
                d_spd = np.abs(log_spd[aa][:, None] - log_spd[bb][None, :])
                ok = (d_vis <= 0.10) & (d_spd <= 0.45)
                return np.where(ok, 3.0 * d_vis + d_spd, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b2b, max_cost=1.2)
            if res is not None:
                ql.append(i); al.append(res[0]); bl.append(res[1])
    contrasts["B2b_cur_vs_anchor_dz0"] = _pack(
        "B2b_cur_vs_anchor_dz0", "High-Current / Low-Anchor-Δz⁰", "Low-Current / High-Anchor-Δz⁰",
        all_elig, ql, al, bl
    )

    # -------------------------------------------------------------------------
    # B3a_1: Same-Dataset vs Cross-Dataset Same-Robot (Chain <-> Combo, matched behavior!)
    # -------------------------------------------------------------------------
    libero_elig = (cam_id == 0)
    ql, al, bl = [], [], []
    for i in np.flatnonzero(libero_elig):
        d = int(ds_id[i])
        other_d = 1 - d
        beh_ok = (cur_stage == cur_stage[i]) & (cur_grip == cur_grip[i]) & (cur_traj[i] >= 0.45)
        ca = np.flatnonzero((ds_id == d) & (scene_id != scene_id[i]) & beh_ok)
        cb = np.flatnonzero((ds_id == other_d) & beh_ok)
        if len(ca) > 0 and len(cb) > 0:
            def _cost_b3(aa, bb):
                d_cur = np.abs(cur_traj[i, aa][:, None] - cur_traj[i, bb][None, :])
                d_fut = np.abs(fut_traj[i, aa][:, None] - fut_traj[i, bb][None, :])
                d_spd = np.abs(log_spd[aa][:, None] - log_spd[bb][None, :])
                ok = (d_cur <= 0.12) & (d_fut <= 0.22) & (d_spd <= 0.40)
                return np.where(ok, d_cur + 0.7 * d_fut + 0.5 * d_spd, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b3, max_cost=1.0)
            if res is not None:
                ql.append(int(i)); al.append(res[0]); bl.append(res[1])
    contrasts["B3a1_same_ds_vs_xds_same_robot"] = _pack(
        "B3a1_same_ds_vs_xds_same_robot", "Same-Dataset Same-Beh (xScene)", "Cross-Dataset Same-Robot Same-Beh",
        libero_elig, ql, al, bl
    )

    # -------------------------------------------------------------------------
    # B3a_2: Same-Domain vs Cross-Embodiment/Camera (LIBERO <-> RLBench, matched behavior!)
    # -------------------------------------------------------------------------
    ql, al, bl = [], [], []
    for i in range(N):
        d = int(ds_id[i])
        beh_ok = (cur_stage == cur_stage[i]) & (cur_grip == cur_grip[i]) & (cur_traj[i] >= 0.40)
        ca = np.flatnonzero((ds_id == d) & (scene_id != scene_id[i]) & beh_ok)
        cb = np.flatnonzero((cam_id != cam_id[i]) & beh_ok)
        if len(ca) > 0 and len(cb) > 0:
            def _cost_b32(aa, bb):
                d_cur = np.abs(cur_traj[i, aa][:, None] - cur_traj[i, bb][None, :])
                d_fut = np.abs(fut_traj[i, aa][:, None] - fut_traj[i, bb][None, :])
                d_spd = np.abs(log_spd[aa][:, None] - log_spd[bb][None, :])
                ok = (d_cur <= 0.15) & (d_fut <= 0.25) & (d_spd <= 0.45)
                return np.where(ok, d_cur + 0.7 * d_fut + 0.5 * d_spd, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b32, max_cost=1.0)
            if res is not None:
                ql.append(i); al.append(res[0]); bl.append(res[1])
    contrasts["B3a2_same_dom_vs_xemb_same_beh"] = _pack(
        "B3a2_same_dom_vs_xemb_same_beh", "Same-Domain Same-Beh (xScene)", "Cross-Camera/Domain Same-Beh",
        all_elig, ql, al, bl
    )

    # -------------------------------------------------------------------------
    # B3a_3: Cross-Camera/Domain Same-Behavior vs Same-Domain Diff-Behavior (can behavior beat domain?)
    # -------------------------------------------------------------------------
    ql, al, bl = [], [], []
    for i in range(N):
        d = int(ds_id[i])
        ca = np.flatnonzero((cam_id != cam_id[i]) & (cur_stage == cur_stage[i]) & (cur_grip == cur_grip[i]) & (cur_traj[i] >= 0.45))
        cb = np.flatnonzero((ds_id == d) & (scene_id != scene_id[i]) & (cur_stage != cur_stage[i]) & (cur_traj[i] <= 0.10))
        if len(ca) > 0 and len(cb) > 0:
            ca = ca[np.argsort(-cur_traj[i, ca])]
            cb = cb[np.argsort(cur_traj[i, cb])]
            def _cost_b33(aa, bb):
                d_spd = np.abs(log_spd[aa, None] - log_spd[None, bb])
                d_rt = np.abs(rel_t[aa, None] - rel_t[None, bb])
                return np.where(d_spd <= 0.45, d_spd + 0.5 * d_rt, 99.0)
            res = _match_best_pair_for_query(ca, cb, _cost_b33, max_cost=0.85)
            if res is not None:
                ql.append(i); al.append(res[0]); bl.append(res[1])
    contrasts["B3a3_xdom_same_beh_vs_samedom_diff_beh"] = _pack(
        "B3a3_xdom_same_beh_vs_samedom_diff_beh", "Cross-Camera/Domain Same-Beh", "Same-Domain Diff-Beh",
        all_elig, ql, al, bl
    )

    return contrasts


def evaluate_contrast_on_model(
    c_pack: Dict[str, Any],
    U: np.ndarray,
    L_null: np.ndarray,
    S: np.ndarray,
    S_rank: np.ndarray,
    S_pct: np.ndarray,
    C: np.ndarray,
    C_rank: np.ndarray,
    C_pct: np.ndarray,
    bank: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    q = c_pack["q_idx"]
    a = c_pack["a_idx"]
    b = c_pack["b_idx"]

    u_a, u_b = U[q, a], U[q, b]
    l_a, l_b = L_null[q] - u_a, L_null[q] - u_b
    s_a, s_b = S[q, a], S[q, b]
    sr_a, sr_b = S_rank[q, a].astype(np.float32), S_rank[q, b].astype(np.float32)
    sp_a, sp_b = S_pct[q, a], S_pct[q, b]
    c_a, c_b = C[q, a], C[q, b]
    cp_a, cp_b = C_pct[q, a], C_pct[q, b]

    # Subgroup stratification (by query difficulty L_null tertiles & static vs moving)
    subgroups: Dict[str, Any] = {}
    if len(q) >= 30:
        ln_q = L_null[q]
        t1, t2 = np.percentile(ln_q, [33.3, 66.7])
        for sname, m in [
            ("diff_low", ln_q <= t1),
            ("diff_mid", (ln_q > t1) & (ln_q <= t2)),
            ("diff_high", ln_q > t2),
            ("query_moving", bank["cur_is_static"][q] == 0),
            ("query_static", bank["cur_is_static"][q] == 1),
        ]:
            if int(m.sum()) >= 10:
                subgroups[sname] = {
                    "n": int(m.sum()),
                    "utility": _paired_bootstrap_stats(u_a[m], u_b[m], n_boot=1000),
                    "router_pct": _paired_bootstrap_stats(sp_a[m], sp_b[m], n_boot=1000),
                }
        # By stage
        stage_sub: Dict[str, Any] = {}
        for st_i, st_name in enumerate(STAGE_NAMES):
            m = bank["cur_stage"][q] == st_i
            if int(m.sum()) >= 10:
                stage_sub[st_name] = {
                    "n": int(m.sum()),
                    "delta_u": round(float(np.mean(u_a[m] - u_b[m])), 5),
                    "win_u_pct": round(100.0 * float(np.mean(u_a[m] > u_b[m])), 1),
                    "delta_s_pct": round(float(np.mean(sp_a[m] - sp_b[m])), 4),
                }
        subgroups["by_stage"] = stage_sub

    return {
        "n_matched": c_pack["n_matched"],
        "n_eligible": c_pack["n_eligible"],
        "coverage_pct": c_pack["coverage_pct"],
        "utility_a_vs_b": _paired_bootstrap_stats(u_a, u_b),
        "utility_a_vs_null": _paired_bootstrap_stats(u_a, np.zeros_like(u_a)),
        "utility_b_vs_null": _paired_bootstrap_stats(u_b, np.zeros_like(u_b)),
        "pred_loss_a_vs_b": _paired_bootstrap_stats(l_a, l_b),
        "router_score_a_vs_b": _paired_bootstrap_stats(s_a, s_b),
        "router_pct_rank_a_vs_b": _paired_bootstrap_stats(sp_a, sp_b),
        "router_median_rank_a": round(float(np.median(sr_a)), 1) if len(q) > 0 else float("nan"),
        "router_median_rank_b": round(float(np.median(sr_b)), 1) if len(q) > 0 else float("nan"),
        "raw_cos_a_vs_b": _paired_bootstrap_stats(c_a, c_b),
        "raw_cos_pct_rank_a_vs_b": _paired_bootstrap_stats(cp_a, cp_b),
        "subgroups": subgroups,
    }


def run_exp_b() -> None:
    ensure_audit_dirs()
    t0 = time.monotonic()
    print("[Exp B] Building confounder-matched counterfactual donor pairs...", flush=True)
    bank = dict(np.load(AUDIT_BANK_NPZ, allow_pickle=False))
    feats, _ = build_pairwise_feature_dict()
    contrasts = build_counterfactual_pairs(bank, feats)

    for cname, cp in contrasts.items():
        print(
            f"  Contrast {cname:38s}: matched={cp['n_matched']:4d}/{cp['n_eligible']:4d} "
            f"({cp['coverage_pct']:5.1f}%) | |ΔlogSpd|={cp['confounder_balance'].get('mean_abs_d_log_speed', 0):.3f} "
            f"vis=({cp['confounder_balance'].get('mean_vis_both_a', 0):.3f} vs {cp['confounder_balance'].get('mean_vis_both_b', 0):.3f}) "
            f"cur=({cp['confounder_balance'].get('mean_cur_traj_a', 0):.3f} vs {cp['confounder_balance'].get('mean_cur_traj_b', 0):.3f}) "
            f"fut=({cp['confounder_balance'].get('mean_fut_traj_a', 0):.3f} vs {cp['confounder_balance'].get('mean_fut_traj_b', 0):.3f})",
            flush=True,
        )

    results: Dict[str, Any] = {
        "contrast_specs": {
            k: {
                "label_a": v["label_a"],
                "label_b": v["label_b"],
                "n_eligible": v["n_eligible"],
                "n_matched": v["n_matched"],
                "coverage_pct": v["coverage_pct"],
                "confounder_balance": v["confounder_balance"],
            }
            for k, v in contrasts.items()
        },
        "models": {},
    }

    N = len(bank["ds_id"])
    off_mask = ~np.eye(N, dtype=bool)

    for mk in MODEL_ORDER:
        print(f"\n[Exp B] === Evaluating {mk} ({MODEL_SPECS[mk]['label']}) ===", flush=True)
        d = np.load(MODELS_DATA_DIR / mk / "matrices_1536.npz", allow_pickle=False)
        w = np.load(MODELS_DATA_DIR / mk / "wrist_ablation_1536.npz", allow_pickle=False)
        esum = json.loads((MODELS_DATA_DIR / mk / "extract_summary.json").read_text())

        U = d["U_mat"]
        L_null = d["L_null"]
        S = d["S_scaled"]
        C = d["C_raw"]
        S_rank, S_pct = _compute_row_ranks_and_pct(S)
        C_rank, C_pct = _compute_row_ranks_and_pct(C)

        c_res: Dict[str, Any] = {}
        for cname, cp in contrasts.items():
            c_res[cname] = evaluate_contrast_on_model(cp, U, L_null, S, S_rank, S_pct, C, C_rank, C_pct, bank)

        # B3b: Wrist-camera intervention on the EXACT SAME 1536 pool!
        # 1) Direct donor-level ablation on Top-1 Router donor, Top-1 Oracle Utility donor, and B1a Same-Beh donor
        S_off = S.copy(); np.fill_diagonal(S_off, -1e9)
        U_off = U.copy(); np.fill_diagonal(U_off, -1e9)
        top1_router_j = np.argmax(S_off, axis=1)
        top1_oracle_j = np.argmax(U_off, axis=1)
        ar = np.arange(N)

        U_mw = w["U_donor_masked_wrist"]
        U_zw = w["U_donor_zero_wrist"]
        U_sw = w["U_donor_shuf_wrist"]
        S_mw_both = w["S_both_masked_wrist"]
        C_mw_both = w["C_both_masked_wrist"]
        S_mw_rank, S_mw_pct = _compute_row_ranks_and_pct(S_mw_both)
        C_mw_rank, C_mw_pct = _compute_row_ranks_and_pct(C_mw_both)

        b1a = contrasts["B1a_beh_vs_vis"]
        b2a = contrasts["B2a_cur_vs_fut"]
        wrist_1536 = {
            "top1_router_donor_utility_std_vs_masked_wrist": _paired_bootstrap_stats(U[ar, top1_router_j], U_mw[ar, top1_router_j]),
            "top1_router_donor_utility_std_vs_zero_wrist": _paired_bootstrap_stats(U[ar, top1_router_j], U_zw[ar, top1_router_j]),
            "top1_router_donor_utility_std_vs_shuf_wrist": _paired_bootstrap_stats(U[ar, top1_router_j], U_sw[ar, top1_router_j]),
            "top1_oracle_donor_utility_std_vs_masked_wrist": _paired_bootstrap_stats(U[ar, top1_oracle_j], U_mw[ar, top1_oracle_j]),
            "top1_oracle_donor_utility_std_vs_shuf_wrist": _paired_bootstrap_stats(U[ar, top1_oracle_j], U_sw[ar, top1_oracle_j]),
            "soft16_r2_std": esum["r2_soft16"],
            "soft16_r2_null": esum["r2_null"],
            "soft16_r2_masked_wrist_both": esum["r2_soft16_masked_wrist_both"],
            "soft16_r2_shuf_wrist_donor": esum["r2_soft16_shuf_wrist_donor"],
            "B1a_under_masked_wrist": evaluate_contrast_on_model(
                b1a, U_mw, L_null, S_mw_both, S_mw_rank, S_mw_pct, C_mw_both, C_mw_rank, C_mw_pct, bank
            ),
            "B2a_under_masked_wrist": evaluate_contrast_on_model(
                b2a, U_mw, L_null, S_mw_both, S_mw_rank, S_mw_pct, C_mw_both, C_mw_rank, C_mw_pct, bank
            ),
        }

        results["models"][mk] = {
            "label": MODEL_SPECS[mk]["label"],
            "contrasts": c_res,
            "wrist_camera_interventions_1536": wrist_1536,
            "droid_non_shared_wrist_audit": esum["droid_camera_reuse_audit"],
        }

        # Print concise headline
        for ck in ("B1a_beh_vs_vis", "B1b_pure_visual_fixed_beh", "B2a_cur_vs_fut", "B2b_cur_vs_anchor_dz0",
                   "B3a1_same_ds_vs_xds_same_robot", "B3a2_same_dom_vs_xemb_same_beh", "B3a3_xdom_same_beh_vs_samedom_diff_beh"):
            r = c_res[ck]
            du = r["utility_a_vs_b"]
            ds_p = r["router_pct_rank_a_vs_b"]
            dc_p = r["raw_cos_pct_rank_a_vs_b"]
            print(
                f"  [{mk}] {ck:38s} | ΔU={du['delta_mean']:+.4f} [{du['ci95_lo']:+.4f},{du['ci95_hi']:+.4f}] (win={du['win_rate_pct']:4.1f}%) "
                f"| ΔS_pct={ds_p['delta_mean']:+.3f} (rank {r['router_median_rank_a']:.0f} vs {r['router_median_rank_b']:.0f}) "
                f"| ΔC_pct={dc_p['delta_mean']:+.3f}",
                flush=True,
            )

    out_path = RESULTS_DIR / "exp_b_counterfactual.json"
    atomic_write_json(results, out_path)
    print(f"\n[Exp B ALL DONE] {time.monotonic()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_exp_b()
