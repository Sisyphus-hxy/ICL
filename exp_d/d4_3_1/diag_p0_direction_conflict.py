#!/usr/bin/env python3
"""D4.3.1 P0 Core Diagnosis: Cross-Demo Behavior Direction Conflict.

Evaluates on BOTH benchmarks (`combination` and `chain`) and 3 priority models
(`D4.1-Full`, `D4.3-DINO`, `D4.3-Unified`) using existing offline caches and `oracle.py`:
  1. Extracts exact MuJoCo+BDDL physical ground truth for carrying-phase clips:
         r_i = p_goal_i - p_held_object_i
     (filtering to genuine Pick-and-Place carrying clips where EE holds the source object
      and ||r_i|| >= 0.06m).
  2. Controlled within-query matched-triplet comparison across 3 direction groups:
         - Aligned        : cos(r_i, r_j) >  0.5
         - Near-Orthogonal: -0.5 <= cos(r_i, r_j) <= 0.5
         - Opposite       : cos(r_i, r_j) < -0.5
     strictly controlling:
         - exact manipulation stage (`manip_stage_i == manip_stage_j`),
         - cross-episode & cross-position spatial displacement (`||p_src_i - p_src_j||`),
         - `pNull` and effective transport weight (`eff_w = sum_{s'} A[s, s']`) via
           `oracle_weight_matched` (eff_w=1.0, pNull=0.0), `oracle_pnull_matched`
           (matching DINO's exact per-cell pNull), `dino_role_renorm` (eff_w=1.0),
           and `oracle_norm_matched` (token RMS matched to z_op), plus anchor-cell-only MSE
           and a freshly fitted Ridge probe on disjoint episodes.
  3. Quantifies natural high-weight neighbor direction conflict rates in both Hybrid (D4.1/D4.3)
     and Pure D2 Routers (Top-1, Top-3, w_cond >= 0.05, and full Top-K probability-weighted).
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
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

from e5.train import atomic_write_json
from e34.eval_repr_multidata import _extract_combo_test_3d_kinematics
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_repr import extract_chain_val_kinematics
from exp_d.d4.model import build_cross_episode_mask
from exp_d.d4_1.model import compute_hybrid_edge_distribution
from exp_d.d4_3 import (
    CHUNK_FRAMES_S4,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    HYBRID_GAMMA_DYN,
    HYBRID_NULL_PRIOR_RATIO,
    HYBRID_TOP_K,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d4_3.correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    extract_frozen_dino_cell_descriptors,
    remap_donor_payloads_topk,
)
from exp_d.d4_3.eval_oracle_diag import _build_anchor_cell_mask, _load_episode_h5_lookup
from exp_d.d4_3.model import D43BehaviorModel, load_d41_full_into_d43
from exp_d.d4_3.oracle import LiberoEpisodeOracle, build_oracle_correspondence_matrix

from exp_d.d4_3_1 import (
    D431_ORACLE_CACHE_DIR,
    D431_P0_DIR_DIR,
    MODEL_REGISTRY,
    ensure_dirs,
)


def _extract_episode_oracles_worker(
    job: Tuple[int, str, str, List[Tuple[int, int]]]
) -> List[Tuple[int, Dict[str, Any]]]:
    """Worker: extract start + future Oracle 3D poses for selected frames of one episode."""
    _ep_i, h5_path, demo_key, frame_jobs = job
    ora = LiberoEpisodeOracle(h5_path, demo_key)
    results: List[Tuple[int, Dict[str, Any]]] = []
    for clip_idx, fr in frame_jobs:
        info = ora.get_frame_oracle(int(fr))
        # Also record future held-object 3D position (+16 frames = 1 chunk ahead) for true motion v_i
        fr_fut = min(int(fr) + 16, ora.T - 1)
        ora.set_obs_frame(fr_fut)
        sp = ora.active_anchor_spec(int(fr))
        p_src_fut = ora.resolve_entity_3d(sp.src_name)
        p_ee_fut = ora.data.site_xpos[ora.grip_site_id].copy()
        info["p_src_fut"] = p_src_fut
        info["p_ee_fut"] = p_ee_fut
        info["v_src_3d"] = p_src_fut - info["p_src"]
        info["v_ee_3d"] = p_ee_fut - info["p_ee"]
        info["r_3d"] = info["p_goal"] - info["p_src"]
        info["ee_src_dist"] = float(np.linalg.norm(info["p_ee"] - info["p_src"]))
        info["ee_src_fut_dist"] = float(np.linalg.norm(p_ee_fut - p_src_fut))
        info["v_src_norm"] = float(np.linalg.norm(info["v_src_3d"]))
        info["r_norm"] = float(np.linalg.norm(info["r_3d"]))
        info["r_xy_norm"] = float(np.linalg.norm(info["r_3d"][:2]))
        results.append((clip_idx, info))
    return results


def load_or_extract_carrying_oracle(
    benchmark: str,
    kin: Dict[str, np.ndarray],
    max_clips: int = 1500,
    workers: int = 16,
    seed: int = 4311,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Sample TRUE closed-gripper carrying clips (`a7_grip > 0.5` in LIBERO) and extract Oracle poses.

    Note: In LIBERO, `a[6] = +1.0` is CLOSED gripper (`obj_moved ~92-95%`), whereas `a[6] = -1.0`
    is OPEN gripper. We sample from `g_mid > 0.5` and then strictly filter using exact MuJoCo
    3D physics (`ee_src_dist <= 0.11m`, `ee_src_fut_dist <= 0.12m`, `v_src_norm >= 0.02m`, `r_norm >= 0.06m`).
    """
    cache_path = D431_ORACLE_CACHE_DIR / f"true_carrying_oracle_{benchmark}_n{max_clips}_s{seed}.pkl"
    g_start = kin["a7_seq"][:, :4, 6].mean(axis=1)
    g_mid = kin["a7_seq"][:, 6:10, 6].mean(axis=1)
    g_end = kin["a7_seq"][:, -4:, 6].mean(axis=1)
    # Strictly closed gripper throughout the clip (excluding open/closing/opening transitions)
    cand_idx = np.where((g_start > 0.5) & (g_mid > 0.5) & (g_end > 0.5))[0]
    rng = np.random.default_rng(seed)
    if len(cand_idx) > max_clips:
        sel = np.sort(rng.choice(cand_idx, size=max_clips, replace=False))
    else:
        sel = np.sort(cand_idx)

    ep_arr = kin["ep_arr"][sel]
    fr_arr = kin["fr_arr"][sel]

    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        if np.array_equal(cached["sel"], sel):
            print(f"[DirOracle:{benchmark}] Loaded {len(cached['annos'])} cached clips from {cache_path}", flush=True)
            return sel, cached["annos"]

    t0 = time.monotonic()
    ep_lookup = _load_episode_h5_lookup(benchmark)
    by_ep: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for ci, (ep_i, fr_i) in enumerate(zip(ep_arr.tolist(), fr_arr.tolist())):
        by_ep[int(ep_i)].append((ci, int(fr_i)))

    jobs = [(ep_i, ep_lookup[ep_i][0], ep_lookup[ep_i][1], fjobs) for ep_i, fjobs in sorted(by_ep.items())]
    annos: List[Optional[Dict[str, Any]]] = [None] * len(sel)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for batch_res in ex.map(_extract_episode_oracles_worker, jobs):
            for ci, info in batch_res:
                annos[ci] = info
    assert all(a is not None for a in annos)

    D431_ORACLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"sel": sel, "ep_arr": ep_arr, "fr_arr": fr_arr, "annos": annos}, f)
    print(
        f"[DirOracle:{benchmark}] Extracted {len(annos)} carrying clips across {len(by_ep)} eps "
        f"in {time.monotonic() - t0:.1f}s -> {cache_path}",
        flush=True,
    )
    return sel, annos  # type: ignore[return-value]


def build_weight_controlled_oracle_matrix(
    q_cam: Dict[str, Any],
    d_cam: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact 16x16 Oracle correspondence with ZERO null attenuation (`eff_w = 1.0`, `p_null = 0.0`).

    - For every query cell matched to an Oracle role/object (`role_weight > 0`), normalizes the
      Oracle correspondence row to sum to `1.0` (pure full-strength cross-position transport).
    - For unmatched background cells (`role_weight == 0`), uses fixed-grid identity `A[s, s] = 1.0`.
    Thus every single row has exact `sum_{s'} A[s, s'] == 1.000` and `p_null == 0.000`,
    eliminating feature-magnitude attenuation relative to `fixed`.
    """
    A_raw, p_null_raw = build_oracle_correspondence_matrix(q_cam, d_cam, bg_mode="null")
    A = np.zeros_like(A_raw)
    for s in range(NUM_PATCHES_4X4):
        rs = float(A_raw[s].sum())
        if rs > 1e-5:
            A[s] = A_raw[s] / rs
        else:
            A[s, s] = 1.0
    p_null = np.zeros((NUM_PATCHES_4X4,), dtype=np.float32)
    return A, p_null


def _bootstrap_ci_mean(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if len(arr) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def _paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 5 or np.allclose(diff, 0.0):
        return None
    try:
        from scipy.stats import wilcoxon

        _, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return float(pval)
    except Exception:
        # Normal approximation fallback via paired t-test
        se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
        if se < 1e-12:
            return 0.0
        z = abs(float(diff.mean()) / se)
        return float(math.erfc(z / math.sqrt(2.0)))


def _select_matched_triplets(
    ep_arr: np.ndarray,
    stage_arr: np.ndarray,
    r_3d: np.ndarray,
    p_src: np.ndarray,
    p_goal: np.ndarray,
    src_cell_ag: np.ndarray,
    goal_cell_ag: np.ndarray,
    *,
    cos_matrix: np.ndarray,
    stage_filter: Optional[int] = None,
    require_cross_pos: bool = True,
    max_dpos_gap: float = 0.08,
) -> Dict[str, Any]:
    """Select within-query matched donor triplets `(i, j_aligned, j_ortho, j_opp)`.

    Controls:
      - `ep_j != ep_i` (strictly cross-episode)
      - `stage_j == stage_i` (exact manipulation stage match; optionally restricted to `stage_filter`)
      - Optional `require_cross_pos`: `src_cell_ag_i != src_cell_ag_j` OR `goal_cell_ag_i != goal_cell_ag_j`
      - Spatial displacement matching: chooses `(j_al, j_or, j_op)` so `||p_src_i - p_src_j||`
        matches within `max_dpos_gap` (meters) across all 3 direction groups!
    """
    N = len(ep_arr)
    dpos_src = np.linalg.norm(p_src[:, None, :] - p_src[None, :, :], axis=-1)    # (N, N)
    dpos_goal = np.linalg.norm(p_goal[:, None, :] - p_goal[None, :, :], axis=-1) # (N, N)
    cross_ep = ep_arr[:, None] != ep_arr[None, :]
    same_stage = stage_arr[:, None] == stage_arr[None, :]
    if require_cross_pos:
        xpos = (src_cell_ag[:, None] != src_cell_ag[None, :]) | (goal_cell_ag[:, None] != goal_cell_ag[None, :])
    else:
        xpos = np.ones((N, N), dtype=bool)
    base_ok = cross_ep & same_stage & xpos

    q_list, j_al_list, j_or_list, j_op_list = [], [], [], []
    for i in range(N):
        if stage_filter is not None and int(stage_arr[i]) != int(stage_filter):
            continue
        ok = base_ok[i]
        c_row = cos_matrix[i]
        cand_al = np.where(ok & (c_row > 0.5))[0]
        cand_or = np.where(ok & (c_row >= -0.5) & (c_row <= 0.5))[0]
        cand_op = np.where(ok & (c_row < -0.5))[0]
        if len(cand_al) == 0 or len(cand_or) == 0 or len(cand_op) == 0:
            continue

        # Match spatial displacement `dpos_src` across the 3 direction groups!
        # Opposite pairs are rarest -> anchor target displacement to candidate opposite donors
        best_cost = 1e9
        best_trip = None
        dp_al = dpos_src[i, cand_al]
        dp_or = dpos_src[i, cand_or]
        dp_op = dpos_src[i, cand_op]
        dg_al = dpos_goal[i, cand_al]
        dg_or = dpos_goal[i, cand_or]
        dg_op = dpos_goal[i, cand_op]

        # Vectorized search over up to 64 evenly spaced opposite candidates
        op_order = np.argsort(dp_op)
        if len(op_order) > 64:
            op_order = op_order[np.linspace(0, len(op_order) - 1, 64, dtype=int)]
        for oi in op_order:
            t_dp = dp_op[oi]
            t_dg = dg_op[oi]
            # Joint displacement mismatch (weighted toward held-object src displacement)
            cost_al = np.abs(dp_al - t_dp) + 0.35 * np.abs(dg_al - t_dg)
            cost_or = np.abs(dp_or - t_dp) + 0.35 * np.abs(dg_or - t_dg)
            ia = int(np.argmin(cost_al))
            io = int(np.argmin(cost_or))
            gap_src = max(abs(dp_al[ia] - t_dp), abs(dp_or[io] - t_dp), abs(dp_al[ia] - dp_or[io]))
            tot_cost = float(cost_al[ia] + cost_or[io])
            if gap_src <= max_dpos_gap and tot_cost < best_cost:
                best_cost = tot_cost
                best_trip = (int(cand_al[ia]), int(cand_or[io]), int(cand_op[oi]))

        if best_trip is not None:
            q_list.append(i)
            j_al_list.append(best_trip[0])
            j_or_list.append(best_trip[1])
            j_op_list.append(best_trip[2])

    return {
        "q_idx": np.asarray(q_list, dtype=np.int64),
        "donors": {
            "aligned": np.asarray(j_al_list, dtype=np.int64),
            "orthogonal": np.asarray(j_or_list, dtype=np.int64),
            "opposite": np.asarray(j_op_list, dtype=np.int64),
        },
    }


def _eval_ridge_probe_direction_conflict(
    CTX: np.ndarray,
    TGT: np.ndarray,
    Z_tilde_by_grp: Dict[str, np.ndarray],
    ep_q: np.ndarray,
    anchor_mask: np.ndarray,
    alpha: float = 100.0,
) -> Dict[str, Any]:
    """Fit a fresh Ridge predictor `(CTX, Z_tilde) -> TGT` on pooled train episodes, test per direction group.

    Eliminates any bias from the pretrained `D2SpatialFuturePredictor` weights by training a single
    shared Ridge probe on 70% of episodes (pooled across all 3 direction groups) and evaluating MSE
    separately on `aligned`, `orthogonal`, `opposite` for the held-out 30% of episodes.
    """
    uniq_eps = np.unique(ep_q)
    if len(uniq_eps) < 6:
        return {}
    rng = np.random.default_rng(4310)
    perm = rng.permutation(uniq_eps)
    n_tr = max(1, int(0.7 * len(perm)))
    tr_eps = set(perm[:n_tr].tolist())
    tr_mask = np.array([int(e) in tr_eps for e in ep_q], dtype=bool)
    te_mask = ~tr_mask
    if tr_mask.sum() < 10 or te_mask.sum() < 10:
        return {}

    # Pool active anchor tokens across all 3 direction groups in train split
    X_tr_l, Y_tr_l = [], []
    X_null_tr = CTX[tr_mask][anchor_mask[tr_mask]]
    Y_null_tr = TGT[tr_mask][anchor_mask[tr_mask]]
    for grp in ("aligned", "orthogonal", "opposite"):
        zt = Z_tilde_by_grp[grp][tr_mask][anchor_mask[tr_mask]]
        X_tr_l.append(np.concatenate([X_null_tr, zt], axis=-1))
        Y_tr_l.append(Y_null_tr)
    X_tr = np.concatenate(X_tr_l, axis=0).astype(np.float64)
    Y_tr = np.concatenate(Y_tr_l, axis=0).astype(np.float64)

    # Fit null ridge (CTX -> TGT)
    Xn = X_null_tr.astype(np.float64)
    D_c = Xn.shape[1]
    W_null = np.linalg.solve(Xn.T @ Xn + alpha * np.eye(D_c), Xn.T @ Y_null_tr.astype(np.float64))

    # Fit full ridge ([CTX, Z_tilde] -> TGT)
    D_f = X_tr.shape[1]
    W_full = np.linalg.solve(X_tr.T @ X_tr + alpha * np.eye(D_f), X_tr.T @ Y_tr)

    # Evaluate per held-out query
    te_indices = np.where(te_mask)[0]
    null_mses = []
    grp_mses: Dict[str, List[float]] = {g: [] for g in ("aligned", "orthogonal", "opposite")}
    for idx_q in te_indices:
        am = anchor_mask[idx_q]
        if am.sum() == 0:
            continue
        c_q = CTX[idx_q][am].astype(np.float64)
        y_q = TGT[idx_q][am].astype(np.float64)
        p_null = c_q @ W_null
        null_mses.append(float(np.mean((p_null - y_q) ** 2)))
        for grp in ("aligned", "orthogonal", "opposite"):
            zt_q = Z_tilde_by_grp[grp][idx_q][am].astype(np.float64)
            p_g = np.concatenate([c_q, zt_q], axis=-1) @ W_full
            grp_mses[grp].append(float(np.mean((p_g - y_q) ** 2)))

    null_arr = np.asarray(null_mses)
    out: Dict[str, Any] = {"n_test_queries": int(len(null_arr)), "null_mse": round(float(null_arr.mean()), 5)}
    for grp in ("aligned", "orthogonal", "opposite"):
        ga = np.asarray(grp_mses[grp])
        gain = null_arr - ga
        m, lo, hi = _bootstrap_ci_mean(ga)
        gm, glo, ghi = _bootstrap_ci_mean(gain)
        out[grp] = {
            "anchor_mse": round(m, 5),
            "anchor_mse_ci95": [round(lo, 5), round(hi, 5)],
            "reuse_gain": round(gm, 5),
            "reuse_gain_ci95": [round(glo, 5), round(ghi, 5)],
        }
    al_a = np.asarray(grp_mses["aligned"])
    op_a = np.asarray(grp_mses["opposite"])
    dm, dlo, dhi = _bootstrap_ci_mean(op_a - al_a)
    out["opp_minus_aligned_mse"] = round(dm, 5)
    out["opp_minus_aligned_ci95"] = [round(dlo, 5), round(dhi, 5)]
    out["opp_vs_aligned_wilcoxon_p"] = _paired_wilcoxon_p(op_a, al_a)
    return out


@torch.inference_mode()
def run_direction_conflict_for_benchmark(
    benchmark: str,
    kin: Dict[str, np.ndarray],
    arm_names: List[str],
    device: torch.device,
    max_clips: int = 1200,
    workers: int = 16,
) -> Dict[str, Any]:
    """Run full P0 Direction Conflict diagnosis on one benchmark across all requested models."""
    sel_raw, annos_raw = load_or_extract_carrying_oracle(
        benchmark, kin, max_clips=max_clips, workers=workers
    )

    # Filter strictly to genuine Pick-and-Place carrying clips using exact MuJoCo 3D physics:
    #   - predicate in ("On", "In")
    #   - EE holding object at BOTH chunk start (`<= 0.11m`) and chunk end (`<= 0.12m`)
    #   - Held object actually moving (`||v_src_3d|| >= 0.02m`)
    #   - Non-trivial remaining displacement to goal (`||r_3d|| >= 0.06m`)
    keep_mask = np.array(
        [
            (a["predicate"] in ("On", "In"))
            and (a["ee_src_dist"] <= 0.11)
            and (a["ee_src_fut_dist"] <= 0.12)
            and (a["v_src_norm"] >= 0.02)
            and (a["r_norm"] >= 0.06)
            for a in annos_raw
        ],
        dtype=bool,
    )
    keep_idx = np.where(keep_mask)[0]
    sel = sel_raw[keep_idx]
    annos = [annos_raw[i] for i in keep_idx.tolist()]

    ep_arr = kin["ep_arr"][sel].astype(np.int64)
    fr_arr = kin["fr_arr"][sel].astype(np.int64)
    a7_seq = kin["a7_seq"][sel].astype(np.float32)
    a_disp = a7_seq[:, :, :3].sum(axis=1)  # (N, 3)

    N = len(sel)
    p_src = np.stack([a["p_src"] for a in annos], axis=0)      # (N, 3)
    p_goal = np.stack([a["p_goal"] for a in annos], axis=0)    # (N, 3)
    r_3d = np.stack([a["r_3d"] for a in annos], axis=0)        # (N, 3)
    v_src = np.stack([a["v_src_3d"] for a in annos], axis=0)   # (N, 3)
    # Physical carrying sub-stage from true 3D object velocity v_src:
    #   2 = carry_lift (dz > 0.35 * dxy), 3 = carry_transport (|dz| <= 0.35 * dxy), 4 = carry_place_down (dz < -0.35 * dxy)
    v_dxy = np.linalg.norm(v_src[:, :2], axis=-1)
    v_dz = v_src[:, 2]
    stage_arr = np.full((N,), 3, dtype=np.int64)
    stage_arr[v_dz > 0.35 * np.maximum(v_dxy, 0.015)] = 2
    stage_arr[v_dz < -0.35 * np.maximum(v_dxy, 0.015)] = 4
    r_xy = r_3d[:, :2]
    src_cell_ag = np.array([a["cams"][0]["src"]["cell"] for a in annos], dtype=np.int64)
    goal_cell_ag = np.array([a["cams"][0]["goal"]["cell"] for a in annos], dtype=np.int64)

    r_3d_u = r_3d / np.maximum(np.linalg.norm(r_3d, axis=-1, keepdims=True), 1e-8)
    r_xy_u = r_xy / np.maximum(np.linalg.norm(r_xy, axis=-1, keepdims=True), 1e-8)
    v_src_u = v_src / np.maximum(np.linalg.norm(v_src, axis=-1, keepdims=True), 1e-8)
    a_disp_u = a_disp / np.maximum(np.linalg.norm(a_disp, axis=-1, keepdims=True), 1e-8)

    cos_r3d = r_3d_u @ r_3d_u.T
    cos_rxy = r_xy_u @ r_xy_u.T
    cos_v3d = v_src_u @ v_src_u.T
    cos_adisp = a_disp_u @ a_disp_u.T

    # Sanity check: correlation between r_i = p_goal - p_src and actual next-chunk object motion v_i
    valid_v = np.linalg.norm(v_src, axis=-1) > 0.01
    r_v_align = float(np.mean(np.sum(r_3d_u[valid_v] * v_src_u[valid_v], axis=-1))) if valid_v.any() else float("nan")
    r_a_align = float(np.mean(np.sum(r_3d_u * a_disp_u, axis=-1)))

    print(
        f"[P0-Dir:{benchmark}] Filtered carrying pool N={N} (from {len(sel_raw)} stage 2/3/4 clips; "
        f"stages: s2={(stage_arr==2).sum()}, s3={(stage_arr==3).sum()}, s4={(stage_arr==4).sum()}; "
        f"mean cos(r_i, v_src_i)={r_v_align:.3f}, cos(r_i, a_disp_i)={r_a_align:.3f})",
        flush=True,
    )

    # Build matched triplets:
    #   1) primary: cross-position, exact stage match, all carrying stages {2,3,4}, Δpos matched
    #   2) transport_only: cross-position, strictly manip_stage == 3 (pure horizontal transport)
    #   3) xy_grouped: grouped by 2D horizontal cos(r_xy_i, r_xy_j), cross-position, exact stage match
    triplets_main = _select_matched_triplets(
        ep_arr, stage_arr, r_3d, p_src, p_goal, src_cell_ag, goal_cell_ag,
        cos_matrix=cos_r3d, stage_filter=None, require_cross_pos=True, max_dpos_gap=0.08,
    )
    triplets_s3 = _select_matched_triplets(
        ep_arr, stage_arr, r_3d, p_src, p_goal, src_cell_ag, goal_cell_ag,
        cos_matrix=cos_r3d, stage_filter=3, require_cross_pos=True, max_dpos_gap=0.08,
    )
    triplets_xy = _select_matched_triplets(
        ep_arr, stage_arr, r_3d, p_src, p_goal, src_cell_ag, goal_cell_ag,
        cos_matrix=cos_rxy, stage_filter=None, require_cross_pos=True, max_dpos_gap=0.08,
    )
    print(
        f"[P0-Dir:{benchmark}] Matched triplets: main(s234,xpos)={len(triplets_main['q_idx'])}, "
        f"pure_transport(s3,xpos)={len(triplets_s3['q_idx'])}, xy_grouped={len(triplets_xy['q_idx'])}",
        flush=True,
    )

    # Load frozen 4x4 DINOv2 s4 clips for all N carrying clips ONCE onto GPU
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_base = int(bm_meta["ep_id_base"])
    idx = P4x4ShardIndex(DINOV2_P4X4_CACHE_DIR, DINOV2_S4_CACHE_DIR, benchmark)
    need_gids = sorted({ep_base + int(e) for e in np.unique(ep_arr).tolist()})
    s4_feats, loc_gid = idx.load_episodes_to_gpu(need_gids, device=device)

    ep_t = torch.from_numpy(ep_arr).to(device)
    fr_t = torch.from_numpy(fr_arr).to(device)
    offs_map = torch.empty((max(int(ep_arr.max()) + 1, 1),), dtype=torch.long, device=device)
    lens_map = torch.empty_like(offs_map)
    for e in np.unique(ep_arr).tolist():
        o, ln = loc_gid[ep_base + int(e)]
        offs_map[int(e)] = o
        lens_map[int(e)] = ln

    step_c = torch.arange(CHUNK_FRAMES_S4, device=device, dtype=torch.long)[None, :]
    cc_l, cf_l = [], []
    for s in range(0, N, 128):
        e = min(s + 128, N)
        eb = ep_t[s:e]
        k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
        kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
        kf = torch.minimum(k0[:, None] + CHUNK_FRAMES_S4 + step_c, (lens_map[eb] - 1)[:, None])
        cc_l.append(s4_feats[offs_map[eb][:, None] + kc].float())
        cf_l.append(s4_feats[offs_map[eb][:, None] + kf].float())
    CC = torch.cat(cc_l, dim=0)  # (N, 4, 2, 16, 768)
    CF = torch.cat(cf_l, dim=0)
    del s4_feats
    torch.cuda.empty_cache()

    anchor_mask = _build_anchor_cell_mask(annos, device)  # (N, 32)
    anchor_mask_np = anchor_mask.cpu().numpy()

    # Precompute DINO descriptors for dense (`d43_dino`) and sharp (`d43_unified`) correspondence configs
    cfg_dense = CorrespondenceConfig(
        mode="dino_role", temp=0.10, null_sim=0.30, detrend_cell_alpha=0.70, spatial_prior=0.0, top_m=16
    )
    cfg_sharp = CorrespondenceConfig(
        mode="dino_role", temp=0.04, null_sim=0.25, detrend_cell_alpha=0.35, spatial_prior=0.12, top_m=3
    )
    desc_dense = extract_frozen_dino_cell_descriptors(CC, center_view=True, detrend_cell_alpha=0.70)
    desc_sharp = extract_frozen_dino_cell_descriptors(CC, center_view=True, detrend_cell_alpha=0.35)

    # Precompute Oracle correspondence tensors for each triplet set
    def _build_oracle_for_triplets(trip: Dict[str, Any]) -> Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
        q_idx = trip["q_idx"]
        M = len(q_idx)
        out_o: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
        for mode in ("oracle_null", "oracle_blend", "oracle_weight_matched"):
            out_o[mode] = {}
            for grp in ("aligned", "orthogonal", "opposite"):
                d_idx = trip["donors"][grp]
                A_np = np.zeros((M, 1, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_PATCHES_4X4), dtype=np.float32)
                pn_np = np.zeros((M, 1, NUM_CAMERAS, NUM_PATCHES_4X4), dtype=np.float32)
                for ii in range(M):
                    qi, di = int(q_idx[ii]), int(d_idx[ii])
                    for c in range(NUM_CAMERAS):
                        if mode == "oracle_null":
                            am, pm = build_oracle_correspondence_matrix(annos[qi]["cams"][c], annos[di]["cams"][c], bg_mode="null")
                        elif mode == "oracle_blend":
                            am, pm = build_oracle_correspondence_matrix(annos[qi]["cams"][c], annos[di]["cams"][c], bg_mode="identity_blend")
                        else:
                            am, pm = build_weight_controlled_oracle_matrix(annos[qi]["cams"][c], annos[di]["cams"][c])
                        A_np[ii, 0, c] = am
                        pn_np[ii, 0, c] = pm
                out_o[mode][grp] = (torch.from_numpy(A_np).to(device), torch.from_numpy(pn_np).to(device))
        return out_o

    oracle_mats_main = _build_oracle_for_triplets(triplets_main)
    oracle_mats_s3 = _build_oracle_for_triplets(triplets_s3)
    oracle_mats_xy = _build_oracle_for_triplets(triplets_xy)

    # Control balance stats for each triplet set
    def _triplet_balance_stats(trip: Dict[str, Any]) -> Dict[str, Any]:
        q_idx = trip["q_idx"]
        stats: Dict[str, Any] = {"n_queries": int(len(q_idx))}
        if len(q_idx) == 0:
            return stats
        for grp in ("aligned", "orthogonal", "opposite"):
            d_idx = trip["donors"][grp]
            c3 = cos_r3d[q_idx, d_idx]
            cxy = cos_rxy[q_idx, d_idx]
            cv = cos_v3d[q_idx, d_idx]
            ca = cos_adisp[q_idx, d_idx]
            dps = np.linalg.norm(p_src[q_idx] - p_src[d_idx], axis=-1)
            dpg = np.linalg.norm(p_goal[q_idx] - p_goal[d_idx], axis=-1)
            xp_src = (src_cell_ag[q_idx] != src_cell_ag[d_idx]).mean()
            xp_goal = (goal_cell_ag[q_idx] != goal_cell_ag[d_idx]).mean()
            stats[grp] = {
                "mean_cos_r3d": round(float(c3.mean()), 4),
                "mean_cos_rxy": round(float(cxy.mean()), 4),
                "mean_cos_v3d": round(float(cv.mean()), 4),
                "mean_cos_a_disp": round(float(ca.mean()), 4),
                "mean_dpos_src_m": round(float(dps.mean()), 4),
                "mean_dpos_goal_m": round(float(dpg.mean()), 4),
                "xpos_src_frac": round(float(xp_src), 4),
                "xpos_goal_frac": round(float(xp_goal), 4),
            }
        return stats

    bm_out: Dict[str, Any] = {
        "benchmark": benchmark,
        "pool_n_raw_stage234": int(len(sel_raw)),
        "pool_n_carrying": int(N),
        "stage_counts": {f"stage_{s}": int((stage_arr == s).sum()) for s in (2, 3, 4)},
        "sanity_cos_r_vs_v_src": round(r_v_align, 4),
        "sanity_cos_r_vs_a_disp": round(r_a_align, 4),
        "triplet_balance": {
            "main_xpos_s234": _triplet_balance_stats(triplets_main),
            "pure_transport_s3": _triplet_balance_stats(triplets_s3),
            "xy_grouped_s234": _triplet_balance_stats(triplets_xy),
        },
        "arms": {},
    }

    # Evaluate each model arm
    for arm in arm_names:
        spec = MODEL_REGISTRY[arm]
        ckpt_path = spec["encoder_ckpt"]
        model = D43BehaviorModel(init_seed=DEFAULT_SEED, rel_distill_enabled=True)
        load_d41_full_into_d43(model, ckpt_path)
        model = model.to(device).eval()

        # Encode all N carrying clips
        zop_l, ctx_l, tgt_l = [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = model.encode_local_behavior(CC[s:e])
            zop_l.append(model.extract_z_op(b_t).float())
            anc = model.encode_e38b_anchor_signals(CC[s:e], None, CF[s:e], None)
            ctx_l.append(anc["ctx_reuse"])
            tgt_l.append(anc["tgt_reuse"])
        Z_op = torch.cat(zop_l, dim=0)  # (N, 32, 384)
        CTX = torch.cat(ctx_l, dim=0)   # (N, 32, 384)
        TGT = torch.cat(tgt_l, dim=0)   # (N, 32, 384)
        pred_null = model.reuse_module.forward_pred(CTX, torch.zeros_like(Z_op))

        # Per-clip null MSE (global and anchor-only)
        null_sq = (pred_null - TGT).square().mean(dim=-1)  # (N, 32)
        null_mse_g_all = null_sq.mean(dim=-1).cpu().numpy()  # (N,)
        null_mse_a_all = np.array(
            [float(null_sq[i][anchor_mask[i]].mean().item()) for i in range(N)], dtype=np.float64
        )
        zop_rms = Z_op.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)  # (N, 32, 1)

        # ---- Part 1: Natural High-Weight Neighbor Direction Conflict Rate ----
        pw = model.bilinear_pred.compute_pairwise_matrix(CTX, TGT, Z_op, z_op_self_detached=Z_op)
        hyb = compute_hybrid_edge_distribution(
            model.reuse_module, Z_op, Z_op, pw["u_ij"], ep_t, ep_t,
            gamma_dyn=HYBRID_GAMMA_DYN, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
        )
        # Also pure D2 router (no bilinear dynamics judge)
        pure_router = compute_hybrid_edge_distribution(
            model.reuse_module, Z_op, Z_op, torch.zeros_like(pw["u_ij"]), ep_t, ep_t,
            gamma_dyn=0.0, null_prior_ratio=HYBRID_NULL_PRIOR_RATIO, top_k=HYBRID_TOP_K,
        )

        def _summarize_router_conflict(res_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
            tk_idx = res_dict["topk_idx"].cpu().numpy()  # (N, K)
            w_k = res_dict["W_cond"].gather(1, res_dict["topk_idx"]).cpu().numpy()  # (N, K)
            w_k = w_k / np.maximum(w_k.sum(axis=-1, keepdims=True), 1e-8)

            # Top-1 stats
            t1_j = tk_idx[:, 0]
            c_t1 = cos_r3d[np.arange(N), t1_j]
            cxy_t1 = cos_rxy[np.arange(N), t1_j]
            same_st_t1 = (stage_arr == stage_arr[t1_j]).mean()
            xp_t1 = (src_cell_ag != src_cell_ag[t1_j]) | (goal_cell_ag != goal_cell_ag[t1_j])

            # Weighted Top-K stats
            c_tk = cos_r3d[np.arange(N)[:, None], tk_idx]
            cxy_tk = cos_rxy[np.arange(N)[:, None], tk_idx]
            xp_tk = (src_cell_ag[:, None] != src_cell_ag[tk_idx]) | (goal_cell_ag[:, None] != goal_cell_ag[tk_idx])

            # High-weight neighbors (w_k >= 0.05)
            hw_mask = w_k >= 0.05
            hw_w = np.where(hw_mask, w_k, 0.0)
            hw_w_sum = hw_w.sum()

            # Cross-position high-weight neighbors
            xhw_w = np.where(hw_mask & xp_tk, w_k, 0.0)
            xhw_sum = xhw_w.sum()

            def _bin_fracs(cos_v: np.ndarray, weights: Optional[np.ndarray] = None) -> Dict[str, float]:
                if weights is None:
                    w = np.ones_like(cos_v, dtype=np.float64)
                else:
                    w = weights.astype(np.float64)
                ws = max(float(w.sum()), 1e-12)
                al = float(w[cos_v > 0.5].sum() / ws)
                or_ = float(w[(cos_v >= -0.5) & (cos_v <= 0.5)].sum() / ws)
                op = float(w[cos_v < -0.5].sum() / ws)
                neg = float(w[cos_v < 0.0].sum() / ws)
                return {
                    "aligned_gt05_pct": round(100.0 * al, 2),
                    "ortho_mid_pct": round(100.0 * or_, 2),
                    "opposite_ltm05_pct": round(100.0 * op, 2),
                    "conflict_le05_pct": round(100.0 * (or_ + op), 2),
                    "severe_conflict_lt0_pct": round(100.0 * neg, 2),
                    "mean_cos": round(float((w * cos_v).sum() / ws), 4),
                }

            return {
                "n_queries": int(N),
                "top1_same_stage_pct": round(100.0 * float(same_st_t1), 2),
                "top1_xpos_pct": round(100.0 * float(xp_t1.mean()), 2),
                "top1_r3d": _bin_fracs(c_t1),
                "top1_rxy": _bin_fracs(cxy_t1),
                "top1_xpos_only_r3d": _bin_fracs(c_t1[xp_t1]) if xp_t1.any() else {},
                "topk_weighted_r3d": _bin_fracs(c_tk, w_k),
                "high_weight_ge005_r3d": _bin_fracs(c_tk, hw_w) if hw_w_sum > 0 else {},
                "high_weight_xpos_r3d": _bin_fracs(c_tk, xhw_w) if xhw_sum > 0 else {},
                "high_weight_xpos_mass_pct": round(100.0 * float(xhw_sum / max(hw_w_sum, 1e-12)), 2),
            }

        router_conflict = {
            "hybrid_router": _summarize_router_conflict(hyb),
            "pure_d2_router": _summarize_router_conflict(pure_router),
        }

        # ---- Part 2: Controlled Matched-Triplet Direction Conflict Evaluation ----
        def _eval_triplet_suite(
            trip: Dict[str, Any],
            o_mats: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
            run_ridge: bool = False,
        ) -> Dict[str, Any]:
            q_idx = trip["q_idx"]
            M = len(q_idx)
            if M < 5:
                return {"n_queries": int(M)}

            q_t = torch.from_numpy(q_idx).to(device)
            ctx_q = CTX[q_t]           # (M, 32, 384)
            tgt_q = TGT[q_t]           # (M, 32, 384)
            am_q = anchor_mask[q_t]    # (M, 32)
            null_g = null_mse_g_all[q_idx]
            null_a = null_mse_a_all[q_idx]
            ones_w = torch.ones((M, 1), device=device, dtype=torch.float32)

            # Use arm's native DINO config (for d41_full, compare both dense & sharp)
            native_dino_cfg = cfg_sharp if arm == "d43_unified" else cfg_dense
            native_desc = desc_sharp if arm == "d43_unified" else desc_dense

            # Precompute per-group correspondence matrices for all methods
            methods_to_run = [
                "fixed",
                "dino_role_native",
                "dino_role_renorm",
                "oracle_null",
                "oracle_blend",
                "oracle_weight_matched",
                "oracle_pnull_matched_dino",
                "oracle_norm_matched",
            ]
            if arm == "d41_full":
                methods_to_run.insert(2, "dino_role_sharp")

            # Store per-method per-group per-query MSE arrays + control metrics
            per_method_g: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in methods_to_run}
            per_method_a: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in methods_to_run}
            per_method_ctrl: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in methods_to_run}
            ztilde_for_ridge: Dict[str, Dict[str, np.ndarray]] = {
                m: {} for m in ("fixed", "dino_role_native", "oracle_weight_matched")
            }

            for grp in ("aligned", "orthogonal", "opposite"):
                d_idx = trip["donors"][grp]
                d_t = torch.from_numpy(d_idx).to(device)[:, None]  # (M, 1)

                # Compute DINO native & sharp correspondence
                c_native = compute_dino_correspondence_topk(
                    CC[q_t], CC, d_t, native_dino_cfg,
                    desc_query={k: v[q_t] for k, v in native_desc.items()},
                    desc_donor=native_desc,
                )
                A_dn, pn_dn = c_native["A"], c_native["p_null"]
                # Row-normalized DINO (p_null=0, eff_w=1.0)
                rs_dn = A_dn.sum(dim=-1, keepdim=True)
                A_dn_rn = torch.where(
                    rs_dn > 1e-5,
                    A_dn / rs_dn.clamp_min(1e-5),
                    torch.eye(NUM_PATCHES_4X4, device=device).view(1, 1, 1, 16, 16).expand_as(A_dn),
                )
                pn_zero = torch.zeros_like(pn_dn)

                eye_A = torch.eye(NUM_PATCHES_4X4, device=device).view(1, 1, 1, 16, 16).expand(M, 1, 2, 16, 16).contiguous()
                A_on, pn_on = o_mats["oracle_null"][grp]
                A_ob, pn_ob = o_mats["oracle_blend"][grp]
                A_ow, pn_ow = o_mats["oracle_weight_matched"][grp]

                # Oracle with exact per-cell pNull matched to DINO native
                A_opm = A_ow * (1.0 - pn_dn).unsqueeze(-1)
                pn_opm = pn_dn

                corr_map: Dict[str, Tuple[torch.Tensor, torch.Tensor, bool]] = {
                    "fixed": (eye_A, pn_zero, False),
                    "dino_role_native": (A_dn, pn_dn, False),
                    "dino_role_renorm": (A_dn_rn, pn_zero, False),
                    "oracle_null": (A_on, pn_on, False),
                    "oracle_blend": (A_ob, pn_ob, False),
                    "oracle_weight_matched": (A_ow, pn_ow, False),
                    "oracle_pnull_matched_dino": (A_opm, pn_opm, False),
                    "oracle_norm_matched": (A_ow, pn_ow, True),
                }
                if arm == "d41_full":
                    c_sh = compute_dino_correspondence_topk(
                        CC[q_t], CC, d_t, cfg_sharp,
                        desc_query={k: v[q_t] for k, v in desc_sharp.items()},
                        desc_donor=desc_sharp,
                    )
                    corr_map["dino_role_sharp"] = (c_sh["A"], c_sh["p_null"], False)

                for m_name in methods_to_run:
                    A_m, pn_m, do_rms_match = corr_map[m_name]
                    z_tilde, _ = remap_donor_payloads_topk(Z_op, d_t, A_m, ones_w)
                    if do_rms_match:
                        zt_rms = z_tilde.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                        z_tilde = z_tilde * (zop_rms[d_t[:, 0]].mean(dim=1, keepdim=True) / zt_rms)

                    pred = model.reuse_module.forward_pred(ctx_q, z_tilde)
                    sq = (pred - tgt_q).square().mean(dim=-1)  # (M, 32)
                    mse_g = sq.mean(dim=-1).cpu().numpy()
                    mse_a = np.array([float(sq[ii][am_q[ii]].mean().item()) for ii in range(M)], dtype=np.float64)

                    per_method_g[m_name][grp] = mse_g
                    per_method_a[m_name][grp] = mse_a
                    eff_w = float(A_m.sum(dim=-1).mean().item())
                    # Also measure effective weight strictly on active anchor cells
                    am_cam = am_q.view(M, 1, 2, 16)
                    eff_w_anc = float(A_m.sum(dim=-1)[am_cam].mean().item())
                    norm_ratio = float(
                        (z_tilde.norm(dim=-1) / Z_op[d_t[:, 0]].norm(dim=-1).clamp_min(1e-6)).mean().item()
                    )
                    per_method_ctrl[m_name][grp] = {
                        "mean_p_null": round(float(pn_m.mean().item()), 4),
                        "mean_eff_w": round(eff_w, 4),
                        "mean_eff_w_anchor": round(eff_w_anc, 4),
                        "mean_z_norm_ratio": round(norm_ratio, 4),
                    }
                    if run_ridge and m_name in ztilde_for_ridge:
                        ztilde_for_ridge[m_name][grp] = z_tilde.cpu().numpy()

            # Summarize each method across the 3 direction groups
            suite_res: Dict[str, Any] = {
                "n_queries": int(M),
                "null_mse_global": round(float(null_g.mean()), 5),
                "null_mse_anchor": round(float(null_a.mean()), 5),
                "methods": {},
            }
            for m_name in methods_to_run:
                m_dict: Dict[str, Any] = {}
                for grp in ("aligned", "orthogonal", "opposite"):
                    mg = per_method_g[m_name][grp]
                    ma = per_method_a[m_name][grp]
                    fg = per_method_g["fixed"][grp]
                    fa = per_method_a["fixed"][grp]

                    gg_mean, gg_lo, gg_hi = _bootstrap_ci_mean(null_g - mg)
                    ga_mean, ga_lo, ga_hi = _bootstrap_ci_mean(null_a - ma)
                    dg_mean, dg_lo, dg_hi = _bootstrap_ci_mean(mg - fg)
                    da_mean, da_lo, da_hi = _bootstrap_ci_mean(ma - fa)
                    mg_mean, mg_lo, mg_hi = _bootstrap_ci_mean(mg)
                    ma_mean, ma_lo, ma_hi = _bootstrap_ci_mean(ma)

                    m_dict[grp] = {
                        "mse_global": round(mg_mean, 5),
                        "mse_global_ci95": [round(mg_lo, 5), round(mg_hi, 5)],
                        "reuse_gain_global": round(gg_mean, 5),
                        "reuse_gain_global_ci95": [round(gg_lo, 5), round(gg_hi, 5)],
                        "delta_mse_vs_fixed_global": round(dg_mean, 5),
                        "delta_mse_vs_fixed_global_ci95": [round(dg_lo, 5), round(dg_hi, 5)],
                        "delta_vs_fixed_global_p": _paired_wilcoxon_p(mg, fg),
                        "mse_anchor": round(ma_mean, 5),
                        "mse_anchor_ci95": [round(ma_lo, 5), round(ma_hi, 5)],
                        "reuse_gain_anchor": round(ga_mean, 5),
                        "reuse_gain_anchor_ci95": [round(ga_lo, 5), round(ga_hi, 5)],
                        "delta_mse_vs_fixed_anchor": round(da_mean, 5),
                        "delta_mse_vs_fixed_anchor_ci95": [round(da_lo, 5), round(da_hi, 5)],
                        "delta_vs_fixed_anchor_p": _paired_wilcoxon_p(ma, fa),
                        "controls": per_method_ctrl[m_name][grp],
                    }

                # Direct Direction Conflict Contrast: Opposite - Aligned (paired within query!)
                opp_al_g = per_method_g[m_name]["opposite"] - per_method_g[m_name]["aligned"]
                opp_al_a = per_method_a[m_name]["opposite"] - per_method_a[m_name]["aligned"]
                oag_m, oag_lo, oag_hi = _bootstrap_ci_mean(opp_al_g)
                oaa_m, oaa_lo, oaa_hi = _bootstrap_ci_mean(opp_al_a)
                # Also Interaction Contrast: (Delta_vs_Fixed_Opposite) - (Delta_vs_Fixed_Aligned)
                # Negative = correspondence beats Fixed MORE when aligned than when opposite (i.e. correspondence amplifies direction conflict!)
                inter_a = (per_method_a[m_name]["opposite"] - per_method_a["fixed"]["opposite"]) - (
                    per_method_a[m_name]["aligned"] - per_method_a["fixed"]["aligned"]
                )
                ia_m, ia_lo, ia_hi = _bootstrap_ci_mean(inter_a)
                m_dict["conflict_contrast_opp_minus_aligned"] = {
                    "global_mse_diff": round(oag_m, 5),
                    "global_mse_diff_ci95": [round(oag_lo, 5), round(oag_hi, 5)],
                    "global_wilcoxon_p": _paired_wilcoxon_p(per_method_g[m_name]["opposite"], per_method_g[m_name]["aligned"]),
                    "anchor_mse_diff": round(oaa_m, 5),
                    "anchor_mse_diff_ci95": [round(oaa_lo, 5), round(oaa_hi, 5)],
                    "anchor_wilcoxon_p": _paired_wilcoxon_p(per_method_a[m_name]["opposite"], per_method_a[m_name]["aligned"]),
                    "interaction_vs_fixed_anchor": round(ia_m, 5),
                    "interaction_vs_fixed_anchor_ci95": [round(ia_lo, 5), round(ia_hi, 5)],
                    "interaction_vs_fixed_anchor_p": _paired_wilcoxon_p(
                        per_method_a[m_name]["opposite"] - per_method_a["fixed"]["opposite"],
                        per_method_a[m_name]["aligned"] - per_method_a["fixed"]["aligned"],
                    ),
                }
                suite_res["methods"][m_name] = m_dict

            if run_ridge:
                ctx_np = ctx_q.cpu().numpy()
                tgt_np = tgt_q.cpu().numpy()
                am_np = anchor_mask_np[q_idx]
                ep_q = ep_arr[q_idx]
                suite_res["calibrated_ridge_probe"] = {
                    m_name: _eval_ridge_probe_direction_conflict(ctx_np, tgt_np, ztilde_for_ridge[m_name], ep_q, am_np)
                    for m_name in ("fixed", "dino_role_native", "oracle_weight_matched")
                }
            return suite_res

        main_res = _eval_triplet_suite(triplets_main, oracle_mats_main, run_ridge=True)
        s3_res = _eval_triplet_suite(triplets_s3, oracle_mats_s3, run_ridge=False)
        xy_res = _eval_triplet_suite(triplets_xy, oracle_mats_xy, run_ridge=False)

        bm_out["arms"][arm] = {
            "label": spec["label"],
            "ckpt": str(ckpt_path),
            "router_neighbor_conflict": router_conflict,
            "triplets_main_xpos_s234": main_res,
            "triplets_pure_transport_s3": s3_res,
            "triplets_xy_grouped_s234": xy_res,
        }

        # Print concise summary line
        for m_show in ("fixed", "dino_role_native", "oracle_weight_matched"):
            md = main_res["methods"][m_show]
            al = md["aligned"]
            or_ = md["orthogonal"]
            op = md["opposite"]
            cc = md["conflict_contrast_opp_minus_aligned"]
            print(
                f"  [{benchmark:11s}|{arm:11s}|{m_show:21s}] "
                f"AncMSE Al={al['mse_anchor']:.4f} Or={or_['mse_anchor']:.4f} Op={op['mse_anchor']:.4f} "
                f"(Op-Al={cc['anchor_mse_diff']:+.4f}, p={cc['anchor_wilcoxon_p']:.2e}) | "
                f"dFixed Al={al['delta_mse_vs_fixed_anchor']:+.4f} Or={or_['delta_mse_vs_fixed_anchor']:+.4f} Op={op['delta_mse_vs_fixed_anchor']:+.4f}",
                flush=True,
            )
        hc = router_conflict["hybrid_router"]["high_weight_ge005_r3d"]
        hx = router_conflict["hybrid_router"]["high_weight_xpos_r3d"]
        print(
            f"  [{benchmark:11s}|{arm:11s}|HybridRouter HighW] "
            f"All: Aligned={hc.get('aligned_gt05_pct')}% Ortho={hc.get('ortho_mid_pct')}% Opp={hc.get('opposite_ltm05_pct')}% "
            f"(Conflict={hc.get('conflict_le05_pct')}%) | "
            f"xPos: Aligned={hx.get('aligned_gt05_pct')}% Conflict={hx.get('conflict_le05_pct')}% Opp={hx.get('opposite_ltm05_pct')}%",
            flush=True,
        )

    return bm_out


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.3.1 P0 Core: Cross-Demo Behavior Direction Conflict Diagnosis")
    p.add_argument("--arms", nargs="+", default=["d41_full", "d43_dino", "d43_unified"])
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"])
    p.add_argument("--max-clips", type=int, default=1500)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", type=Path, default=D431_P0_DIR_DIR / "direction_conflict_summary.json")
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[P0-Dir] Starting on device={device} arms={args.arms} benchmarks={args.benchmarks}", flush=True)

    full_out: Dict[str, Any] = {"arms": args.arms, "benchmarks": {}}
    if "combination" in args.benchmarks:
        combo_raw = _extract_combo_test_3d_kinematics()
        keep = (combo_raw["fr_arr"] % 16) == 0
        combo_kin = {k: v[keep] for k, v in combo_raw.items()}
        full_out["benchmarks"]["combination"] = run_direction_conflict_for_benchmark(
            "combination", combo_kin, args.arms, device, max_clips=args.max_clips, workers=args.workers
        )
    if "chain" in args.benchmarks:
        chain_kin = extract_chain_val_kinematics(max_eps=500, seed=42)
        full_out["benchmarks"]["chain"] = run_direction_conflict_for_benchmark(
            "chain", chain_kin, args.arms, device, max_clips=args.max_clips, workers=args.workers
        )

    full_out["wall_sec"] = round(time.monotonic() - t0, 2)
    atomic_write_json(full_out, args.out)
    print(f"[P0-Dir] DONE in {full_out['wall_sec']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
