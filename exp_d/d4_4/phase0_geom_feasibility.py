#!/usr/bin/env python3
"""D4.4 Phase 0 — Feasibility Validation of Self-Supervised Frozen-DINO Relative Geometry.

Validates 5 candidate pure-video frozen-DINO estimators on `clip_curr` (ZERO `clip_fut`, ZERO Oracle
in estimation, ZERO goal-container identification) against exact MuJoCo+BDDL Oracle ground truth
across BOTH Combination and Goal Chain, stratified by:
  - Mid-Transport       (carrying, ||r_xy|| >= 0.12 m)
  - Near-Goal Placement (carrying, ||r_xy|| <  0.12 m)
  - Release / Terminal  (corrected LIBERO stage 5: gripper +1 -> -1 opening)
  - Lift / Approach     (corrected LIBERO stages 0, 1, 2)

Checks:
  1. 2D flow reliability & coverage at Oracle moving cell (`src_cell` / `ee_cell`) vs exact `fr -> fr+12` Oracle 2D motion.
  2. Relative distance change `Δd(src, goal)` sign accuracy & correlation vs Oracle 2D/3D `Δd_goal`.
  3. Goal-agnostic visual anchor coverage (how often true `goal_cell` or 1-ring neighbor is in Top-K `w_anc`).
  4. E(2) Direction-Invariance on matched Opposite vs Aligned pairs (`g_rel_inv` stays positive-cos while raw `du` flips!).
  5. Linear separability of Mid-Transport vs Near-Goal Placement vs Release and Oracle `Δd_goal / ||r_xy||` R^2
     strictly from the 20D self-supervised `g_rel_inv` targets.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from exp_d.d4_3 import (
    CHUNK_FRAMES_S4,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d4_3.eval_oracle_diag import _load_episode_h5_lookup
from exp_d.d4_3.oracle import LiberoEpisodeOracle

from exp_d.d4_4 import D44_PHASE0_DIR, ensure_dirs
from exp_d.d4_4.rel_geom import (
    extract_local_relative_geom_targets,
    extract_static_frame0_geometry,
)
from exp_d.d4_4.stage_audit import fix_libero_kinematics


def _extract_allstage_oracle_worker(
    job: Tuple[int, str, str, List[Tuple[int, int]]]
) -> List[Tuple[int, Dict[str, Any]]]:
    """Extract exact MuJoCo Oracle at `fr` (t=0 of clip_curr), `fr+12` (t=3 end of clip_curr), and `fr+16`."""
    _ep_i, h5_path, demo_key, frame_jobs = job
    ora = LiberoEpisodeOracle(h5_path, demo_key)
    results: List[Tuple[int, Dict[str, Any]]] = []
    for clip_idx, fr in frame_jobs:
        fr0 = int(fr)
        fr3 = min(fr0 + 12, ora.T - 1)  # exact end frame of clip_curr (stride-4 x 3 steps)
        fr_fut = min(fr0 + 16, ora.T - 1)
        info0 = ora.get_frame_oracle(fr0)
        info3 = ora.get_frame_oracle(fr3)
        sp = ora.active_anchor_spec(fr0)

        ora.set_obs_frame(fr_fut)
        p_src_fut = ora.resolve_entity_3d(sp.src_name)
        p_ee_fut = ora.data.site_xpos[ora.grip_site_id].copy()

        # Recompute exact 2D projected displacement inside clip_curr (fr0 -> fr3)
        cam_disp = []
        for c in range(NUM_CAMERAS):
            s0 = info0["cams"][c]["src"]
            s3 = info3["cams"][c]["src"]
            g0 = info0["cams"][c]["goal"]
            e0 = info0["cams"][c]["ee"]
            e3 = info3["cams"][c]["ee"]
            # Normalized [-1, 1] pixel coords matching rel_geom.py: x=u in [-1, 1], y=v in [-1, 1]
            u_s0 = np.array([2.0 * (s0["u"] / 128.0) - 1.0, 2.0 * (s0["v"] / 128.0) - 1.0], dtype=np.float32)
            u_s3 = np.array([2.0 * (s3["u"] / 128.0) - 1.0, 2.0 * (s3["v"] / 128.0) - 1.0], dtype=np.float32)
            u_g0 = np.array([2.0 * (g0["u"] / 128.0) - 1.0, 2.0 * (g0["v"] / 128.0) - 1.0], dtype=np.float32)
            u_e0 = np.array([2.0 * (e0["u"] / 128.0) - 1.0, 2.0 * (e0["v"] / 128.0) - 1.0], dtype=np.float32)
            u_e3 = np.array([2.0 * (e3["u"] / 128.0) - 1.0, 2.0 * (e3["v"] / 128.0) - 1.0], dtype=np.float32)
            d2_0 = float(np.linalg.norm(u_g0 - u_s0))
            d2_3 = float(np.linalg.norm(u_g0 - u_s3))
            cam_disp.append(
                {
                    "src_cell": int(s0["cell"]),
                    "goal_cell": int(g0["cell"]),
                    "ee_cell": int(e0["cell"]),
                    "src_vis": bool(s0["visible"] and s3["visible"]),
                    "goal_vis": bool(g0["visible"]),
                    "u_s0": u_s0,
                    "u_s3": u_s3,
                    "du_src": u_s3 - u_s0,
                    "du_ee": u_e3 - u_e0,
                    "u_g0": u_g0,
                    "dd_2d_src_goal": d2_3 - d2_0,
                    "d0_2d_src_goal": d2_0,
                }
            )

        p_src0 = info0["p_src"]
        p_src3 = info3["p_src"]
        p_goal0 = info0["p_goal"]
        p_ee0 = info0["p_ee"]
        p_ee3 = info3["p_ee"]
        r0 = p_goal0 - p_src0
        r3 = p_goal0 - p_src3

        out = {
            "predicate": info0["predicate"],
            "p_src0": p_src0,
            "p_src3": p_src3,
            "p_src_fut": p_src_fut,
            "p_goal": p_goal0,
            "p_ee0": p_ee0,
            "p_ee3": p_ee3,
            "p_ee_fut": p_ee_fut,
            "r0_3d": r0,
            "r3_3d": r3,
            "v_src_curr": p_src3 - p_src0,
            "v_src_fut": p_src_fut - p_src0,
            "v_ee_curr": p_ee3 - p_ee0,
            "dd_3d_src_goal": float(np.linalg.norm(r3) - np.linalg.norm(r0)),
            "dd_xy_src_goal": float(np.linalg.norm(r3[:2]) - np.linalg.norm(r0[:2])),
            "r0_norm": float(np.linalg.norm(r0)),
            "r0_xy_norm": float(np.linalg.norm(r0[:2])),
            "ee_src_dist0": float(np.linalg.norm(p_ee0 - p_src0)),
            "ee_src_dist3": float(np.linalg.norm(p_ee3 - p_src3)),
            "cams_curr": cam_disp,
            "cams": info0["cams"],
        }
        results.append((clip_idx, out))
    return results


def load_or_extract_allstage_oracle(
    benchmark: str,
    kin_fixed: Dict[str, np.ndarray],
    *,
    per_stage_max: int = 260,
    workers: int = 16,
    seed: int = 4401,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Stratified all-stage Oracle pool (approach, grasp, lift, transport, place_down, release, retreat)."""
    cache_path = D44_PHASE0_DIR / f"allstage_oracle_{benchmark}_ps{per_stage_max}_s{seed}.pkl"
    if cache_path.is_file():
        with open(cache_path, "rb") as f:
            d = pickle.load(f)
        return d["sel"], d["annos"]

    rng = np.random.default_rng(seed)
    s7 = kin_fixed["manip_stage_7"]
    sel_parts = []
    for k in range(7):
        cand = np.where(s7 == k)[0]
        if len(cand) == 0:
            continue
        take = min(len(cand), per_stage_max if k in (2, 3, 4, 5) else min(per_stage_max, 180))
        chosen = np.sort(rng.choice(cand, size=take, replace=False))
        sel_parts.append(chosen)
    sel = np.sort(np.unique(np.concatenate(sel_parts)))

    lookup = _load_episode_h5_lookup(benchmark)
    ep_arr = kin_fixed["ep_arr"][sel]
    fr_arr = kin_fixed["fr_arr"][sel]

    by_ep: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for local_i, (e, f) in enumerate(zip(ep_arr.tolist(), fr_arr.tolist())):
        by_ep[int(e)].append((local_i, int(f)))

    jobs = []
    for e, fj in by_ep.items():
        h5_path, demo_key = lookup[e]
        jobs.append((e, h5_path, demo_key, fj))

    annos: List[Any] = [None] * len(sel)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res_list in ex.map(_extract_allstage_oracle_worker, jobs):
            for local_i, info in res_list:
                annos[local_i] = info
    assert all(a is not None for a in annos)
    with open(cache_path, "wb") as f:
        pickle.dump({"sel": sel, "annos": annos}, f)
    print(f"[Phase0] Extracted {len(sel)} all-stage Oracle clips for {benchmark} in {time.monotonic()-t0:.1f}s", flush=True)
    return sel, annos


def _cell_ring1_set(cell: int) -> set[int]:
    r, c = divmod(int(cell), 4)
    out = set()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = r + dr, c + dc
            if 0 <= rr < 4 and 0 <= cc < 4:
                out.add(rr * 4 + cc)
    return out


def _ridge_r2(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, lam: float = 10.0) -> float:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xn_tr = (X_tr - mu) / sd
    Xn_te = (X_te - mu) / sd
    ym = y_tr.mean(axis=0, keepdims=True)
    A = Xn_tr.T @ Xn_tr + lam * np.eye(Xn_tr.shape[1])
    W = np.linalg.solve(A, Xn_tr.T @ (y_tr - ym))
    pred = Xn_te @ W + ym
    ss_res = np.mean((pred - y_te) ** 2)
    ss_tot = max(float(np.mean((y_te - y_te.mean(axis=0, keepdims=True)) ** 2)), 1e-8)
    return float(1.0 - ss_res / ss_tot)


def _linear_cls_acc(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, n_cls: int) -> Tuple[float, float]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xn_tr = (X_tr - mu) / sd
    Xn_te = (X_te - mu) / sd
    Y_oh = np.eye(n_cls, dtype=np.float64)[y_tr]
    A = Xn_tr.T @ Xn_tr + 10.0 * np.eye(Xn_tr.shape[1])
    W = np.linalg.solve(A, Xn_tr.T @ Y_oh)
    pred = (Xn_te @ W).argmax(axis=-1)
    acc = float((pred == y_te).mean())
    f1s = []
    for c in range(n_cls):
        tp = int(((pred == c) & (y_te == c)).sum())
        fp = int(((pred == c) & (y_te != c)).sum())
        fn = int(((pred != c) & (y_te == c)).sum())
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
    return acc, float(np.mean(f1s)) if f1s else 0.0


@torch.inference_mode()
def evaluate_benchmark(
    benchmark: str,
    kin_fixed: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    sel, annos = load_or_extract_allstage_oracle(benchmark, kin_fixed, per_stage_max=260, workers=16)
    N = len(sel)
    ep_arr = kin_fixed["ep_arr"][sel].astype(np.int64)
    fr_arr = kin_fixed["fr_arr"][sel].astype(np.int64)
    s7_arr = kin_fixed["manip_stage_7"][sel].astype(np.int64)

    # Load frozen 4x4 DINO clip_curr onto GPU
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
    cc_l = []
    for s in range(0, N, 256):
        e = min(s + 256, N)
        eb = ep_t[s:e]
        k0 = fr_t[s:e] // TEMPORAL_STRIDE_S4
        kc = torch.minimum(k0[:, None] + step_c, (lens_map[eb] - 1)[:, None])
        cc_l.append(s4_feats[offs_map[eb][:, None] + kc].float())
    CC = torch.cat(cc_l, dim=0)  # (N, 4, 2, 16, 768)
    del s4_feats
    torch.cuda.empty_cache()

    # Verify static frame-0 zero-leakage property!
    g_st_real = extract_static_frame0_geometry(CC[:32])
    cc_corrupt = CC[:32].clone()
    cc_corrupt[:, 1:] = torch.randn_like(cc_corrupt[:, 1:]) * 10.0
    g_st_corrupt = extract_static_frame0_geometry(cc_corrupt)
    static_leak_diff = float((g_st_real - g_st_corrupt).abs().max().item())
    assert static_leak_diff == 0.0, f"Static frame-0 geometry leaked future frames: diff={static_leak_diff}"

    # Build phase masks using exact MuJoCo Oracle + fixed stage 7
    pred_pnp = np.array([a["predicate"] in ("On", "In") for a in annos], dtype=bool)
    r0_xy = np.array([a["r0_xy_norm"] for a in annos], dtype=np.float64)
    r0_3d = np.stack([a["r0_3d"] for a in annos], axis=0)
    dd_3d = np.array([a["dd_3d_src_goal"] for a in annos], dtype=np.float64)
    dd_xy = np.array([a["dd_xy_src_goal"] for a in annos], dtype=np.float64)
    ee_src0 = np.array([a["ee_src_dist0"] for a in annos], dtype=np.float64)
    holding = pred_pnp & (ee_src0 <= 0.12) & np.isin(s7_arr, [2, 3, 4])

    phase_masks = {
        "mid_transport": holding & (r0_xy >= 0.12),
        "near_goal_place": holding & (r0_xy < 0.12),
        "release": pred_pnp & (s7_arr == 5),
        "lift": holding & (s7_arr == 2),
        "approach": pred_pnp & (s7_arr == 0),
    }

    # Episode-disjoint 70/30 split for linear probes
    uniq_eps = np.unique(ep_arr)
    rng_sp = np.random.default_rng(42)
    rng_sp.shuffle(uniq_eps)
    n_tr_ep = int(0.70 * len(uniq_eps))
    tr_ep_set = set(uniq_eps[:n_tr_ep].tolist())
    tr_m = np.array([int(e) in tr_ep_set for e in ep_arr], dtype=bool)
    te_m = ~tr_m

    methods = [
        ("centroid_activity", {"method": "centroid_activity", "temp": 0.08, "radius_penalty": 0.0}),
        ("temp_soft_corr", {"method": "temp_soft_corr", "temp": 0.08, "radius_penalty": 0.25}),
        ("temp_chain_corr", {"method": "temp_chain_corr", "temp": 0.08, "radius_penalty": 0.25}),
        ("diff_soft_corr", {"method": "diff_soft_corr", "temp": 0.08, "radius_penalty": 0.25}),
        ("hybrid_soft_corr", {"method": "hybrid_soft_corr", "temp": 0.08, "radius_penalty": 0.25}),
    ]

    method_results: Dict[str, Any] = {}
    for m_name, m_kw in methods:
        out = extract_local_relative_geom_targets(CC, **m_kw)
        du = out["flow"]["du"].cpu().numpy()            # (N, 2, 16, 2)
        act = out["flow"]["act"].cpu().numpy()          # (N, 2, 16)
        w_anc = out["flow"]["w_anc"].cpu().numpy()      # (N, 2, 16)
        rel_conf = out["flow"]["reliability"].cpu().numpy()
        dd_mat = out["dd_matrix"].cpu().numpy()         # (N, 2, 16, 16)
        targets = out["targets"].cpu().numpy()          # (N, 2, 16, 20)

        # 1. Per-phase 2D flow accuracy & pairwise dd(src, goal) reliability on agentview (c=0)
        phase_stats: Dict[str, Any] = {}
        for ph_name, pm in phase_masks.items():
            idxs = np.where(pm)[0]
            if len(idxs) < 10:
                continue
            cos_list, pos_list, dd2_sign_list, dd2_est, dd2_gt, dd3_gt = [], [], [], [], [], []
            cov_moving = 0
            goal_top4, goal_top6, goal_ring_top4 = [], [], []
            for i in idxs.tolist():
                c0 = annos[i]["cams_curr"][0]
                sc = c0["src_cell"]
                gc = c0["goal_cell"]
                ec = c0["ee_cell"]
                use_cell = sc if ph_name != "approach" else ec
                if use_cell < 0 or sc < 0 or gc < 0:
                    continue
                gt_du = c0["du_src"] if ph_name != "approach" else c0["du_ee"]
                gt_norm = float(np.linalg.norm(gt_du))

                # Anchor coverage check (goal-agnostic!)
                anc_rank = np.argsort(-w_anc[i, 0])
                top4 = set(anc_rank[:4].tolist())
                top6 = set(anc_rank[:6].tolist())
                ring1 = _cell_ring1_set(gc)
                goal_top4.append(float(gc in top4))
                goal_top6.append(float(gc in top6))
                goal_ring_top4.append(float(len(ring1 & top4) > 0))

                est_du = du[i, 0, use_cell]
                # Also allow 1-ring active-weighted local average around use_cell for cell-boundary motion
                est_norm = float(np.linalg.norm(est_du))
                if est_norm > 0.02:
                    cov_moving += 1
                if gt_norm >= 0.04 and est_norm >= 1e-4:
                    cs = float(np.dot(est_du, gt_du) / (est_norm * gt_norm))
                    cos_list.append(cs)
                    pos_list.append(float(cs > 0.0))

                # Pairwise relative distance change to Oracle goal cell
                gt_dd2 = float(c0["dd_2d_src_goal"])
                est_dd2 = float(dd_mat[i, 0, sc, gc])
                if abs(gt_dd2) >= 0.02 and sc != gc:
                    dd2_est.append(est_dd2)
                    dd2_gt.append(gt_dd2)
                    dd3_gt.append(float(dd_3d[i]))
                    dd2_sign_list.append(float(np.sign(est_dd2) == np.sign(gt_dd2)))

            corr_dd2 = float(np.corrcoef(dd2_est, dd2_gt)[0, 1]) if len(dd2_est) >= 10 and np.std(dd2_est) > 1e-8 else 0.0
            corr_dd3 = float(np.corrcoef(dd2_est, dd3_gt)[0, 1]) if len(dd2_est) >= 10 and np.std(dd2_est) > 1e-8 else 0.0
            phase_stats[ph_name] = {
                "n": int(len(idxs)),
                "n_moved_gt": int(len(cos_list)),
                "flow_cov_pct": round(100.0 * cov_moving / len(idxs), 1),
                "flow_cos": round(float(np.mean(cos_list)), 4) if cos_list else 0.0,
                "flow_pos_pct": round(100.0 * float(np.mean(pos_list)), 1) if pos_list else 0.0,
                "dd_n": int(len(dd2_est)),
                "dd_sign_acc_pct": round(100.0 * float(np.mean(dd2_sign_list)), 1) if dd2_sign_list else 0.0,
                "dd2_pearson": round(corr_dd2, 4),
                "dd3_pearson": round(corr_dd3, 4),
                "goal_in_anc_top4_pct": round(100.0 * float(np.mean(goal_top4)), 1),
                "goal_in_anc_top6_pct": round(100.0 * float(np.mean(goal_top6)), 1),
                "goal_ring1_top4_pct": round(100.0 * float(np.mean(goal_ring_top4)), 1),
            }

        # 2. Direction-Invariance Test on matched Opposite vs Aligned mid-transport pairs
        mt_idx = np.where(phase_masks["mid_transport"])[0]
        r_mt = r0_3d[mt_idx]
        r_mt_u = r_mt / np.maximum(np.linalg.norm(r_mt, axis=-1, keepdims=True), 1e-8)
        cos_r_mat = r_mt_u @ r_mt_u.T
        ep_mt = ep_arr[mt_idx]
        src_cells_mt = np.array([annos[i]["cams_curr"][0]["src_cell"] for i in mt_idx], dtype=np.int64)
        # Extract cell-level g_rel_inv and raw du at src_cell for each mid-transport clip
        g_src_mt = np.stack([targets[i, 0, sc] for i, sc in zip(mt_idx, src_cells_mt)], axis=0)
        g_src_mt_n = g_src_mt / np.maximum(np.linalg.norm(g_src_mt, axis=-1, keepdims=True), 1e-6)
        du_src_mt = np.stack([du[i, 0, sc] for i, sc in zip(mt_idx, src_cells_mt)], axis=0)
        du_src_mt_n = du_src_mt / np.maximum(np.linalg.norm(du_src_mt, axis=-1, keepdims=True), 1e-6)

        ce_mt = ep_mt[:, None] != ep_mt[None, :]
        al_m = ce_mt & (cos_r_mat > 0.5)
        op_m = ce_mt & (cos_r_mat < -0.5)
        g_sim_mat = g_src_mt_n @ g_src_mt_n.T
        du_sim_mat = du_src_mt_n @ du_src_mt_n.T
        dir_invariance = {
            "n_aligned_pairs": int(al_m.sum()),
            "n_opposite_pairs": int(op_m.sum()),
            "raw_du_cos_aligned": round(float(du_sim_mat[al_m].mean()), 4) if al_m.any() else 0.0,
            "raw_du_cos_opposite": round(float(du_sim_mat[op_m].mean()), 4) if op_m.any() else 0.0,
            "rel_inv_cos_aligned": round(float(g_sim_mat[al_m].mean()), 4) if al_m.any() else 0.0,
            "rel_inv_cos_opposite": round(float(g_sim_mat[op_m].mean()), 4) if op_m.any() else 0.0,
        }

        # 3. Stage separability (3-way: mid_transport=0 vs near_goal_place=1 vs release=2)
        #    and Oracle physical regression (dd_3d_src_goal, r0_xy_norm) strictly from 20D self-sup targets!
        #    Aggregate active-weighted mean + max per camera (2 cams x 2 stats x 20D = 80D, zero cell index!)
        w_act = act / np.maximum(act.sum(axis=-1, keepdims=True), 1e-6)  # (N, 2, 16)
        t_wmean = np.einsum("bcs,bcsd->bcd", w_act, targets)  # (N, 2, 20)
        t_max = targets.max(axis=2)                           # (N, 2, 20)
        X_inv = np.concatenate([t_wmean, t_max], axis=-1).reshape(N, -1)  # (N, 80)

        y3 = np.full(N, -1, dtype=np.int64)
        y3[phase_masks["mid_transport"]] = 0
        y3[phase_masks["near_goal_place"]] = 1
        y3[phase_masks["release"]] = 2
        m3 = y3 >= 0
        acc3, f1_3 = _linear_cls_acc(X_inv[m3 & tr_m], y3[m3 & tr_m], X_inv[m3 & te_m], y3[m3 & te_m], 3)

        # Binary mid-transport vs near-goal placement
        m2 = (y3 == 0) | (y3 == 1)
        acc2, f1_2 = _linear_cls_acc(X_inv[m2 & tr_m], y3[m2 & tr_m], X_inv[m2 & te_m], y3[m2 & te_m], 2)

        # Continuous Oracle physical targets from 20D direction-invariant DINO features alone
        mh = holding
        r2_dd3 = _ridge_r2(X_inv[mh & tr_m], dd_3d[mh & tr_m, None], X_inv[mh & te_m], dd_3d[mh & te_m, None])
        r2_rxy = _ridge_r2(X_inv[mh & tr_m], r0_xy[mh & tr_m, None], X_inv[mh & te_m], r0_xy[mh & te_m, None])

        method_results[m_name] = {
            "phases": phase_stats,
            "dir_invariance": dir_invariance,
            "probes_from_rel_inv": {
                "stage3_acc_pct": round(100.0 * acc3, 1),
                "stage3_f1_pct": round(100.0 * f1_3, 1),
                "transport_vs_neargoal_acc_pct": round(100.0 * acc2, 1),
                "transport_vs_neargoal_f1_pct": round(100.0 * f1_2, 1),
                "oracle_dd3d_r2": round(r2_dd3, 4),
                "oracle_rxy_r2": round(r2_rxy, 4),
            },
        }

    return {
        "benchmark": benchmark,
        "n_clips": int(N),
        "static_frame0_zero_leak_diff": static_leak_diff,
        "phase_counts": {k: int(v.sum()) for k, v in phase_masks.items()},
        "methods": method_results,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D4.4 Phase 0 self-supervised relative geometry feasibility study")
    p.add_argument("--benchmarks", nargs="+", default=["combination", "chain"])
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    chain_fix = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))
    combo_raw_all = _extract_combo_test_3d_kinematics()
    co_keep = (combo_raw_all["fr_arr"] % 16) == 0
    combo_fix = fix_libero_kinematics({k: v[co_keep] for k, v in combo_raw_all.items()})
    kins = {"chain": chain_fix, "combination": combo_fix}

    summary: Dict[str, Any] = {"benchmarks": {}}
    for bm in args.benchmarks:
        res = evaluate_benchmark(bm, kins[bm], device)
        summary["benchmarks"][bm] = res
        print(f"\n==================== PHASE 0: {bm.upper()} (N={res['n_clips']}) ====================")
        print(f"  Phase counts: {res['phase_counts']} | static_f0_leak={res['static_frame0_zero_leak_diff']}")
        print(f"  {'Method':18s} | {'MT cos/pos%':13s} | {'MT ddSign/r2D':14s} | {'NG ddSign/r2D':14s} | {'Rel cos/pos%':13s} | {'du Al/Op':13s} | {'gInv Al/Op':13s} | {'3-Stg F1':8s} {'MT/NG F1':8s} {'rxy R2':7s}")
        print("  " + "-" * 136)
        for m_name, mr in res["methods"].items():
            mt = mr["phases"].get("mid_transport", {})
            ng = mr["phases"].get("near_goal_place", {})
            rl = mr["phases"].get("release", {})
            di = mr["dir_invariance"]
            pr = mr["probes_from_rel_inv"]
            print(
                f"  {m_name:18s} | "
                f"{mt.get('flow_cos',0):+.3f}/{mt.get('flow_pos_pct',0):5.1f}% | "
                f"{mt.get('dd_sign_acc_pct',0):5.1f}%/{mt.get('dd2_pearson',0):+.3f} | "
                f"{ng.get('dd_sign_acc_pct',0):5.1f}%/{ng.get('dd2_pearson',0):+.3f} | "
                f"{rl.get('flow_cos',0):+.3f}/{rl.get('flow_pos_pct',0):5.1f}% | "
                f"{di['raw_du_cos_aligned']:+.2f}/{di['raw_du_cos_opposite']:+.2f}   | "
                f"{di['rel_inv_cos_aligned']:+.2f}/{di['rel_inv_cos_opposite']:+.2f}   | "
                f"{pr['stage3_f1_pct']:6.1f}%  {pr['transport_vs_neargoal_f1_pct']:6.1f}%  {pr['oracle_rxy_r2']:+.3f}"
            )
        # Also print goal anchor coverage for diff_soft_corr
        mt0 = res["methods"]["diff_soft_corr"]["phases"].get("mid_transport", {})
        ng0 = res["methods"]["diff_soft_corr"]["phases"].get("near_goal_place", {})
        print(
            f"  [Goal Anchor Coverage (goal-agnostic w_anc)] MT: top4={mt0.get('goal_in_anc_top4_pct')}% top6={mt0.get('goal_in_anc_top6_pct')}% ring1@top4={mt0.get('goal_ring1_top4_pct')}% | "
            f"NG: top4={ng0.get('goal_in_anc_top4_pct')}% top6={ng0.get('goal_in_anc_top6_pct')}% ring1@top4={ng0.get('goal_ring1_top4_pct')}%"
        )

    summary["elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_path = D44_PHASE0_DIR / "phase0_geom_feasibility.json"
    atomic_write_json(summary, out_path)
    print(f"\n[Phase0] Saved {out_path} ({summary['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
