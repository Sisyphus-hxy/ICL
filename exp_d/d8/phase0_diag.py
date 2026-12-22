#!/usr/bin/env python3
"""D8 Phase 0: Training-Free Segmentation Diagnostics (Strictly Val-Only, Zero Test Tuning).

Compares four purely-visual segmentation families on Combination Val (670 eps) and Goal Chain Val (1,555 eps;
plus 2-step `selected_inverse_view` 720-ep breakdown):
  1. Fixed windows: 16 / 24 / 32 / 48 raw frames (= 4 / 6 / 8 / 12 s4 frames @ 5Hz).
  2. D4.2 unsupervised boundary detector: reuses `stage_boundaries.py` & cached `stage_pseudo_labels.npz`
     plus controlled granularity & max-length variants.
  3. UVD (https://github.com/zcczhang/UVD): official backward Nadaraya-Watson RBF monotonicity-break
     decomposition on existing frozen DINOv2 CLS and 4x4 patch caches.
  4. Matched Random controls: exact per-episode count & matched length distribution (5-seed average).

Metrics reported per benchmark:
  - Boundary Precision / Recall / F1 at ±4 / ±8 / ±16 raw frames (against both `kin_bnds` & `macro_bnds`).
  - Boundary localization error (median & mean raw frames), Grasp & Release event recall (±4/8/16 raw frames).
  - Segment length distribution (raw & s4), segments per demo N, estimated token budget (N × 32).
  - Cross-stage segment ratio (strict & >=20% minor-stage), within-segment stage purity,
    over-segmentation rate, intact local operation capture rate.
  - Frozen D3-CellReuse preliminary cross-demo compatible candidate coverage (in-batch + held-out retrieval)
    and local reuse quality (`Soft R²`, `Null R²`, `Shuf R²`, `Gain > Null` with both `ctx_start` & `ctx_end`).
  - Trajectory visualizations comparing boundaries against 20Hz physical events & kinematics.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATIC_ALPHA,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import D3BehaviorModel, compute_self_supervised_saliency, detrend_2d_spatial_position

from exp_d.d8 import (
    D3_CELL_REUSE_PRETRAIN_DIR,
    D8_PHASE0_DIR,
    ensure_dirs,
)
from exp_d.d8.phase0_gt_audit import extract_val_gt_both_benchmarks
from exp_d.d8.segmenters import (
    D42CachedBoundaryLookup,
    S4ClsShardIndex,
    build_matched_random_segments,
    compute_d42_visual_score,
    compute_uvd_boundaries,
    prepare_uvd_embeddings,
    segment_d42,
    segment_fixed,
    spans_to_boundaries,
)


# ---------------------------------------------------------------------------
# 1. Exact Boundary, Event, Purity, Mixing & Over-Segmentation Metrics
# ---------------------------------------------------------------------------

def _match_boundaries_1to1(pred: Sequence[int], gt: Sequence[int], tol: int) -> Tuple[int, int, int]:
    """Optimal greedy 1-to-1 boundary matching within `|p - g| <= tol` (sorted closest-pair first)."""
    if not pred and not gt:
        return 0, 0, 0
    if not pred:
        return 0, 0, len(gt)
    if not gt:
        return 0, len(pred), 0

    pairs: List[Tuple[int, int, int]] = []
    for pi, p in enumerate(pred):
        for gi, g in enumerate(gt):
            d = abs(int(p) - int(g))
            if d <= tol:
                pairs.append((d, pi, gi))
    pairs.sort()
    used_p = set()
    used_g = set()
    tp = 0
    for _, pi, gi in pairs:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            tp += 1
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn


def evaluate_segmentation_metrics(
    spans_by_gid: Dict[int, List[Tuple[int, int]]],
    gt_eps: Dict[int, Dict[str, Any]],
    gids: Sequence[int],
) -> Dict[str, Any]:
    """Compute full boundary, event recall, length/token budget, purity, mixing & over-seg metrics."""
    tols = (4, 8, 16)  # raw 20Hz frames (±0.2s, ±0.4s, ±0.8s)

    kin_counts = {t: [0, 0, 0] for t in tols}    # [tp, fp, fn]
    mac_counts = {t: [0, 0, 0] for t in tols}
    gr_hits = {t: [0, 0] for t in tols}          # [hit, total]
    rl_hits = {t: [0, 0] for t in tols}
    ev_hits = {t: [0, 0] for t in tols}

    p2g_kin_errs: List[int] = []
    g2p_kin_errs: List[int] = []
    g2p_ev_errs: List[int] = []
    g2p_gr_errs: List[int] = []
    g2p_rl_errs: List[int] = []

    seg_lens_s4: List[int] = []
    seg_lens_raw: List[int] = []
    segs_per_ep: List[int] = []

    # Purity, cross-stage, over-segmentation (both kin 6-class & macro event-anchored)
    kin_pur_unw: List[float] = []
    kin_pur_wt_num = 0.0
    kin_pur_wt_den = 0.0
    kin_xstage_strict = 0
    kin_xstage_20 = 0
    kin_same_adj_cuts = 0

    mac_pur_unw: List[float] = []
    mac_pur_wt_num = 0.0
    mac_pur_wt_den = 0.0
    mac_xstage_strict = 0
    mac_xstage_20 = 0
    mac_same_adj_cuts = 0

    total_segs = 0
    total_cuts = 0
    total_gt_kin_runs = 0
    total_gt_mac_runs = 0
    intact_kin_70 = 0
    intact_mac_70 = 0
    kin_run_max_covs: List[float] = []
    mac_run_max_covs: List[float] = []

    for g in gids:
        ep = gt_eps[g]
        T = int(ep["T"])
        spans = spans_by_gid[g]
        segs_per_ep.append(len(spans))

        pred_bnds_raw = [min(int(4 * b), T - 1) for b in spans_to_boundaries(spans)]
        kin_bnds = ep["kin_bnds"]
        mac_bnds = ep["macro_bnds"]
        gr_fs = ep["grasp_frames"]
        rl_fs = ep["release_frames"]
        ev_fs = sorted(gr_fs + rl_fs)

        for tol in tols:
            tp, fp, fn = _match_boundaries_1to1(pred_bnds_raw, kin_bnds, tol)
            kin_counts[tol][0] += tp
            kin_counts[tol][1] += fp
            kin_counts[tol][2] += fn

            tp_m, fp_m, fn_m = _match_boundaries_1to1(pred_bnds_raw, mac_bnds, tol)
            mac_counts[tol][0] += tp_m
            mac_counts[tol][1] += fp_m
            mac_counts[tol][2] += fn_m

            for gf in gr_fs:
                gr_hits[tol][1] += 1
                if pred_bnds_raw and min(abs(p - gf) for p in pred_bnds_raw) <= tol:
                    gr_hits[tol][0] += 1
            for rf in rl_fs:
                rl_hits[tol][1] += 1
                if pred_bnds_raw and min(abs(p - rf) for p in pred_bnds_raw) <= tol:
                    rl_hits[tol][0] += 1
            for ef in ev_fs:
                ev_hits[tol][1] += 1
                if pred_bnds_raw and min(abs(p - ef) for p in pred_bnds_raw) <= tol:
                    ev_hits[tol][0] += 1

        if pred_bnds_raw and kin_bnds:
            for p in pred_bnds_raw:
                p2g_kin_errs.append(min(abs(p - gb) for gb in kin_bnds))
            for gb in kin_bnds:
                g2p_kin_errs.append(min(abs(p - gb) for p in pred_bnds_raw))
        elif kin_bnds:
            for gb in kin_bnds:
                g2p_kin_errs.append(min(gb, T - gb))

        for ef in ev_fs:
            g2p_ev_errs.append(min(abs(p - ef) for p in pred_bnds_raw) if pred_bnds_raw else min(ef, T - ef))
        for gf in gr_fs:
            g2p_gr_errs.append(min(abs(p - gf) for p in pred_bnds_raw) if pred_bnds_raw else min(gf, T - gf))
        for rf in rl_fs:
            g2p_rl_errs.append(min(abs(p - rf) for p in pred_bnds_raw) if pred_bnds_raw else min(rf, T - rf))

        kin_seq = ep["kin_stage_20hz"]
        mac_seq = ep["macro_stage_20hz"]

        dom_kin: List[int] = []
        dom_mac: List[int] = []
        seg_raw_bounds: List[Tuple[int, int]] = []
        for a_s4, b_s4 in spans:
            seg_lens_s4.append(int(b_s4 - a_s4))
            a_r = min(4 * int(a_s4), T - 1)
            b_r = min(4 * int(b_s4), T)
            if b_r <= a_r:
                b_r = min(a_r + 1, T)
            seg_raw_bounds.append((a_r, b_r))
            ln_r = b_r - a_r
            seg_lens_raw.append(ln_r)
            total_segs += 1

            # Kinematic 6-class purity & mixing
            ks = kin_seq[a_r:b_r]
            vals, cnts = np.unique(ks, return_counts=True)
            mi = int(np.argmax(cnts))
            dom_kin.append(int(vals[mi]))
            pur = float(cnts[mi]) / float(ln_r)
            kin_pur_unw.append(pur)
            kin_pur_wt_num += float(cnts[mi])
            kin_pur_wt_den += float(ln_r)
            if len(vals) >= 2:
                kin_xstage_strict += 1
            if (1.0 - pur) >= 0.20:
                kin_xstage_20 += 1

            # Macro event-anchored purity & mixing
            ms = mac_seq[a_r:b_r]
            mvals, mcnts = np.unique(ms, return_counts=True)
            mmi = int(np.argmax(mcnts))
            dom_mac.append(int(mvals[mmi]))
            mpur = float(mcnts[mmi]) / float(ln_r)
            mac_pur_unw.append(mpur)
            mac_pur_wt_num += float(mcnts[mmi])
            mac_pur_wt_den += float(ln_r)
            if len(mvals) >= 2:
                mac_xstage_strict += 1
            if (1.0 - mpur) >= 0.20:
                mac_xstage_20 += 1

        # Over-segmentation: adjacent segments sharing identical dominant GT stage
        for i in range(len(spans) - 1):
            total_cuts += 1
            if dom_kin[i] == dom_kin[i + 1]:
                kin_same_adj_cuts += 1
            if dom_mac[i] == dom_mac[i + 1]:
                mac_same_adj_cuts += 1

        # Intact local operation capture: for each contiguous GT stage run, max fraction in ONE segment
        for seq_gt, is_kin in ((kin_seq, True), (mac_seq, False)):
            chg = np.flatnonzero(seq_gt[1:] != seq_gt[:-1]) + 1
            pts = np.concatenate([[0], chg, [T]])
            for i in range(len(pts) - 1):
                ra, rb = int(pts[i]), int(pts[i + 1])
                rlen = rb - ra
                if rlen < 4:
                    continue
                best_ov = 0
                for sa, sb in seg_raw_bounds:
                    ov = max(0, min(rb, sb) - max(ra, sa))
                    if ov > best_ov:
                        best_ov = ov
                cov = float(best_ov) / float(rlen)
                if is_kin:
                    total_gt_kin_runs += 1
                    kin_run_max_covs.append(cov)
                    if cov >= 0.70:
                        intact_kin_70 += 1
                else:
                    total_gt_mac_runs += 1
                    mac_run_max_covs.append(cov)
                    if cov >= 0.70:
                        intact_mac_70 += 1

    def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2.0 * p * r / max(p + r, 1e-8)
        return {"P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4)}

    lens_s4 = np.asarray(seg_lens_s4, dtype=np.float32)
    lens_raw = np.asarray(seg_lens_raw, dtype=np.float32)
    n_ep_arr = np.asarray(segs_per_ep, dtype=np.float32)
    tok_ep_arr = n_ep_arr * 32.0

    return {
        "n_episodes": int(len(gids)),
        "total_segments": int(total_segs),
        "kin_boundary_prf": {f"tol_{t}": _prf(*kin_counts[t]) for t in tols},
        "macro_boundary_prf": {f"tol_{t}": _prf(*mac_counts[t]) for t in tols},
        "grasp_recall": {f"tol_{t}": round(gr_hits[t][0] / max(gr_hits[t][1], 1), 4) for t in tols},
        "release_recall": {f"tol_{t}": round(rl_hits[t][0] / max(rl_hits[t][1], 1), 4) for t in tols},
        "grasp_release_recall": {f"tol_{t}": round(ev_hits[t][0] / max(ev_hits[t][1], 1), 4) for t in tols},
        "loc_err_raw_frames": {
            "pred_to_kin_med": round(float(np.median(p2g_kin_errs)) if p2g_kin_errs else -1.0, 2),
            "pred_to_kin_mean": round(float(np.mean(p2g_kin_errs)) if p2g_kin_errs else -1.0, 2),
            "kin_to_pred_med": round(float(np.median(g2p_kin_errs)) if g2p_kin_errs else -1.0, 2),
            "kin_to_pred_mean": round(float(np.mean(g2p_kin_errs)) if g2p_kin_errs else -1.0, 2),
            "event_to_pred_med": round(float(np.median(g2p_ev_errs)) if g2p_ev_errs else -1.0, 2),
            "event_to_pred_mean": round(float(np.mean(g2p_ev_errs)) if g2p_ev_errs else -1.0, 2),
            "grasp_err_med": round(float(np.median(g2p_gr_errs)) if g2p_gr_errs else -1.0, 2),
            "release_err_med": round(float(np.median(g2p_rl_errs)) if g2p_rl_errs else -1.0, 2),
        },
        "seg_len_s4": {
            "min": int(lens_s4.min()),
            "p10": round(float(np.percentile(lens_s4, 10)), 2),
            "p25": round(float(np.percentile(lens_s4, 25)), 2),
            "med": round(float(np.median(lens_s4)), 2),
            "mean": round(float(lens_s4.mean()), 2),
            "p75": round(float(np.percentile(lens_s4, 75)), 2),
            "p90": round(float(np.percentile(lens_s4, 90)), 2),
            "p95": round(float(np.percentile(lens_s4, 95)), 2),
            "max": int(lens_s4.max()),
        },
        "seg_len_raw": {
            "min": int(lens_raw.min()),
            "p10": round(float(np.percentile(lens_raw, 10)), 1),
            "med": round(float(np.median(lens_raw)), 1),
            "mean": round(float(lens_raw.mean()), 1),
            "p90": round(float(np.percentile(lens_raw, 90)), 1),
            "p95": round(float(np.percentile(lens_raw, 95)), 1),
            "max": int(lens_raw.max()),
        },
        "segs_per_demo": {
            "min": int(n_ep_arr.min()),
            "med": round(float(np.median(n_ep_arr)), 2),
            "mean": round(float(n_ep_arr.mean()), 2),
            "p95": round(float(np.percentile(n_ep_arr, 95)), 2),
            "max": int(n_ep_arr.max()),
        },
        "token_budget_per_demo": {
            "mean": round(float(tok_ep_arr.mean()), 1),
            "med": round(float(np.median(tok_ep_arr)), 1),
            "p95": round(float(np.percentile(tok_ep_arr, 95)), 1),
            "max": int(tok_ep_arr.max()),
        },
        "kin_stage_metrics": {
            "cross_stage_strict_ratio": round(kin_xstage_strict / max(total_segs, 1), 4),
            "cross_stage_ge20pct_ratio": round(kin_xstage_20 / max(total_segs, 1), 4),
            "purity_unweighted": round(float(np.mean(kin_pur_unw)), 4),
            "purity_frame_weighted": round(kin_pur_wt_num / max(kin_pur_wt_den, 1.0), 4),
            "overseg_same_adj_cut_rate": round(kin_same_adj_cuts / max(total_cuts, 1), 4),
            "seg_to_gt_stage_ratio": round(total_segs / max(total_gt_kin_runs, 1), 3),
            "intact_op_ge70_rate": round(intact_kin_70 / max(total_gt_kin_runs, 1), 4),
            "intact_op_mean_max_cov": round(float(np.mean(kin_run_max_covs)), 4),
        },
        "macro_stage_metrics": {
            "cross_stage_strict_ratio": round(mac_xstage_strict / max(total_segs, 1), 4),
            "cross_stage_ge20pct_ratio": round(mac_xstage_20 / max(total_segs, 1), 4),
            "purity_unweighted": round(float(np.mean(mac_pur_unw)), 4),
            "purity_frame_weighted": round(mac_pur_wt_num / max(mac_pur_wt_den, 1.0), 4),
            "overseg_same_adj_cut_rate": round(mac_same_adj_cuts / max(total_cuts, 1), 4),
            "seg_to_gt_stage_ratio": round(total_segs / max(total_gt_mac_runs, 1), 3),
            "intact_op_ge70_rate": round(intact_mac_70 / max(total_gt_mac_runs, 1), 4),
            "intact_op_mean_max_cov": round(float(np.mean(mac_run_max_covs)), 4),
        },
    }


def _average_metric_dicts(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively average numeric leaf entries across random seeds."""
    if len(dicts) == 1:
        return dicts[0]
    out: Dict[str, Any] = {}
    for k, v in dicts[0].items():
        if isinstance(v, dict):
            out[k] = _average_metric_dicts([d[k] for d in dicts])
        elif isinstance(v, (int, float)):
            vals = [float(d[k]) for d in dicts]
            out[k] = round(float(np.mean(vals)), 4)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# 2. Frozen D3-CellReuse Preliminary Cross-Demo Coverage & Local Reuse Quality
# ---------------------------------------------------------------------------

def _load_frozen_d3_full_ema(device: torch.device) -> D3BehaviorModel:
    """Load exact frozen D3-CellReuse EMA model (encoder + anchor E0 + active-cell reuse_module)."""
    ckpt = D3_CELL_REUSE_PRETRAIN_DIR / "latest_full.pt"
    pl = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = D3BehaviorModel(active_cell_reuse=True, struct_code=False)
    model.load_state_dict(pl["model"], strict=True)
    # Apply EMA shadow weights onto trainable params
    trainable = [p for p in model.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow)
    for p, s in zip(trainable, shadow):
        p.data.copy_(s.to(dtype=p.dtype))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def precompute_sliding_d3_cache(
    model: D3BehaviorModel,
    p4x4_by_gid: Dict[int, np.ndarray],
    gids: Sequence[int],
    device: torch.device,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Run frozen D3 encoder & E0 ONCE per s4 frame for fast evaluation across all segmenters."""
    enc = model.local_encoder
    anc = model.anchor_encoder
    y_rms = float(model.target_y_rms.item())
    static_alpha = float(model.static_alpha)

    cache: Dict[int, Dict[str, torch.Tensor]] = {}
    for g in gids:
        ep = torch.from_numpy(p4x4_by_gid[g]).to(device=device, dtype=torch.float32)  # (L, 2, 16, 768)
        L = int(ep.shape[0])
        ks = torch.arange(L, device=device, dtype=torch.long)
        win_idx = (ks[:, None] + torch.arange(CHUNK_FRAMES_S4, device=device)[None, :]).clamp_max(L - 1)
        wins = ep[win_idx]  # (L, 4, 2, 16, 768)
        single = ep[:, None]  # (L, 1, 2, 16, 768)

        z_op_l, ctx_l, tgt_l = [], [], []
        bs = 128
        for s in range(0, L, bs):
            e = min(s + bs, L)
            wb = wins[s:e]
            sb = single[s:e]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_raw = enc(wb)
                z_op_l.append(b_raw[:, :, CTX_DIM:].half().cpu())
                c_b = anc(sb)[:, :, CTX_DIM:].half().cpu()
                z0_f = anc(wb)[:, :, CTX_DIM:].float()
                st_f = make_static_twin_p4x4(wb, None)
                c0_f = anc(st_f)[:, :, CTX_DIM:].float()
                y_b = ((z0_f - static_alpha * c0_f) / max(y_rms, 1e-3)).half().cpu()
                ctx_l.append(c_b)
                tgt_l.append(y_b)

        cache[g] = {
            "z_op_win": torch.cat(z_op_l, dim=0),   # (L, 32, 384) fp16
            "ctx_1f": torch.cat(ctx_l, dim=0),      # (L, 32, 384) fp16
            "tgt_4f": torch.cat(tgt_l, dim=0),      # (L, 32, 384) fp16
        }
    return cache


@torch.inference_mode()
def evaluate_d3_cross_demo_reuse(
    bm: str,
    model: D3BehaviorModel,
    d3_cache: Dict[int, Dict[str, torch.Tensor]],
    spans_by_gid: Dict[int, List[Tuple[int, int]]],
    gt_eps: Dict[int, Dict[str, Any]],
    gids: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate preliminary cross-demo compatible candidate coverage & frozen D3 local reuse quality."""
    seg_zop: List[torch.Tensor] = []
    seg_ctx_start: List[torch.Tensor] = []
    seg_ctx_end: List[torch.Tensor] = []
    seg_tgt: List[torch.Tensor] = []
    seg_has_fut: List[bool] = []
    seg_gid: List[int] = []
    seg_task: List[str] = []
    seg_kin_dom: List[int] = []
    seg_mac_dom: List[int] = []
    seg_ee_disp: List[np.ndarray] = []
    # Benchmark-specific metadata
    seg_src_loc: List[str] = []
    seg_goal_exact: List[str] = []
    seg_is_bib: List[bool] = []
    seg_is_grasp: List[bool] = []
    seg_is_release: List[bool] = []
    seg_rel_dz: List[float] = []
    seg_layout: List[int] = []
    seg_obj_cat: List[str] = []

    ep_seg_indices: List[List[int]] = []

    for g in gids:
        ep = gt_eps[g]
        T = int(ep["T"])
        L = int(ep["s4_len"])
        dc = d3_cache[g]
        z_win = dc["z_op_win"].float()  # (L, 32, 384)
        c_1f = dc["ctx_1f"].float()
        t_4f = dc["tgt_4f"].float()
        kin_seq = ep["kin_stage_20hz"]
        mac_seq = ep["macro_stage_20hz"]
        ee_20 = ep["ee_pos_20hz"]

        cur_ep_segs: List[int] = []
        for a, b in spans_by_gid[g]:
            # Aggregate D3 4-frame sub-windows covering [a, b): exact single window when (b - a) <= 4!
            ln = b - a
            if ln <= CHUNK_FRAMES_S4:
                z_seg = z_win[a]
            else:
                # Non-overlapping stride-4 sub-windows + aligned tail window [b - 4] covering exact [a, b)
                starts = list(range(a, b - CHUNK_FRAMES_S4 + 1, CHUNK_FRAMES_S4))
                if starts[-1] != b - CHUNK_FRAMES_S4:
                    starts.append(b - CHUNK_FRAMES_S4)
                z_seg = z_win[starts].mean(dim=0)

            has_fut = (b < L)
            k_fut = min(b, L - 1)
            seg_idx = len(seg_zop)
            cur_ep_segs.append(seg_idx)

            seg_zop.append(z_seg.half())
            seg_ctx_start.append(c_1f[a].half())
            seg_ctx_end.append(c_1f[max(b - 1, a)].half())
            seg_tgt.append(t_4f[k_fut].half())
            seg_has_fut.append(has_fut)
            seg_gid.append(int(g))
            seg_task.append(str(ep["task"]))

            a_r = min(4 * a, T - 1)
            b_r = min(4 * b, T)
            if b_r <= a_r:
                b_r = min(a_r + 1, T)
            vals, cnts = np.unique(kin_seq[a_r:b_r], return_counts=True)
            seg_kin_dom.append(int(vals[int(np.argmax(cnts))]))
            mvals, mcnts = np.unique(mac_seq[a_r:b_r], return_counts=True)
            seg_mac_dom.append(int(mvals[int(np.argmax(mcnts))]))
            seg_ee_disp.append((ee_20[b_r - 1] - ee_20[a_r]).astype(np.float32))

            if bm == "combination":
                seg_src_loc.append(str(ep["src_loc"]))
                seg_goal_exact.append(str(ep["goal_exact"]))
                seg_is_bib.append(bool(ep["is_bib"]))
                tg = ep["grasp_frames"][0] if ep["grasp_frames"] else -1
                tr = ep["release_frames"][0] if ep["release_frames"] else -1
                # Segment strictly containing grasp/release frame (or nearest boundary if exact hit)
                seg_is_grasp.append(bool(tg >= 0 and (a_r <= tg < b_r)))
                seg_is_release.append(bool(tr >= 0 and (a_r <= tr < b_r)))
                seg_rel_dz.append(float(ep["ep_rel_dz_cm"]))
            else:
                seg_layout.append(int(ep["layout"]))
                cats = ep["s4_obj_cat"][a:b]
                c_u, c_cnt = np.unique(cats, return_counts=True)
                seg_obj_cat.append(str(c_u[int(np.argmax(c_cnt))]))
        ep_seg_indices.append(cur_ep_segs)

    N = len(seg_zop)
    Z_op = torch.stack(seg_zop, dim=0).to(device=device, dtype=torch.float32)       # (N, 32, 384)
    CTX_st = torch.stack(seg_ctx_start, dim=0).to(device=device, dtype=torch.float32)
    CTX_en = torch.stack(seg_ctx_end, dim=0).to(device=device, dtype=torch.float32)
    TGT = torch.stack(seg_tgt, dim=0).to(device=device, dtype=torch.float32)
    has_fut_np = np.asarray(seg_has_fut, dtype=bool)
    gid_np = np.asarray(seg_gid, dtype=np.int64)
    kin_np = np.asarray(seg_kin_dom, dtype=np.int64)
    disp_np = np.stack(seg_ee_disp, axis=0)  # (N, 3)

    # Apply D3 Active-Cell saliency gating on segment z_op (using fixed-16 future tgt after segment end)
    gate, top_idx, _, _ = compute_self_supervised_saliency(
        TGT, top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
    )
    Z_op_gated = Z_op * gate.unsqueeze(-1)
    Z_flat = F.normalize(Z_op_gated.reshape(N, -1), dim=-1, eps=1e-6)  # (N, 32*384)

    # A. Cross-demo retrieval (strictly ep_d != ep_q; on Combo also task_d != task_q)
    sim = Z_flat @ Z_flat.T  # (N, N)
    gid_t = torch.from_numpy(gid_np).to(device)
    valid = gid_t[:, None] != gid_t[None, :]

    if bm == "combination":
        task_vocab = {t: i for i, t in enumerate(sorted(set(seg_task)))}
        tid_np = np.array([task_vocab[t] for t in seg_task], dtype=np.int64)
        tid_t = torch.from_numpy(tid_np).to(device)
        valid_xtask = valid & (tid_t[:, None] != tid_t[None, :])
        sim_m = sim.masked_fill(~valid_xtask, -1e9)
        top1_idx = sim_m.argmax(dim=-1).cpu().numpy()

        # Cross-task role accuracy on Grasp (SS_DG) and Release (DS_SG)
        src_np = np.array(seg_src_loc)
        gex_np = np.array(seg_goal_exact)
        gr_mask = np.asarray(seg_is_grasp, dtype=bool)
        rl_mask = np.asarray(seg_is_release, dtype=bool)
        rdz_np = np.asarray(seg_rel_dz, dtype=np.float32)

        gr_ss_dg_t1 = float(
            np.mean((src_np[gr_mask] == src_np[top1_idx[gr_mask]]) & (gex_np[gr_mask] != gex_np[top1_idx[gr_mask]]))
        ) if gr_mask.any() else 0.0
        rl_ds_sg_t1 = float(
            np.mean((gex_np[rl_mask] == gex_np[top1_idx[rl_mask]]) & (src_np[rl_mask] != src_np[top1_idx[rl_mask]]))
        ) if rl_mask.any() else 0.0
        rl_same_goal_t1 = float(np.mean(gex_np[rl_mask] == gex_np[top1_idx[rl_mask]])) if rl_mask.any() else 0.0
        rl_dz_err = float(np.mean(np.abs(rdz_np[rl_mask] - rdz_np[top1_idx[rl_mask]]))) if rl_mask.any() else 0.0

        # Same-stage Top-1 & 3D motion direction cosine
        same_kin_t1 = float(np.mean(kin_np == kin_np[top1_idx]))
        dn = disp_np / np.maximum(np.linalg.norm(disp_np, axis=-1, keepdims=True), 1e-6)
        motion_cos_t1 = float(np.mean((dn * dn[top1_idx]).sum(axis=-1)))

        # In-batch compatible candidate coverage (200 simulated B=80 Combo pretraining slices: 1 seg/ep)
        rng = np.random.default_rng(42)
        n_eps_val = len(ep_seg_indices)
        batch_sz = min(80, n_eps_val)
        cov_same_stage, cov_ss_dg_gr, cov_ds_sg_rl = [], [], []
        cnt_same_stage = []
        for _ in range(200):
            sel_eps = rng.choice(n_eps_val, size=batch_sz, replace=False)
            b_segs = np.array([ep_seg_indices[e][int(rng.integers(0, len(ep_seg_indices[e])))] for e in sel_eps])
            b_tid = tid_np[b_segs]
            b_kin = kin_np[b_segs]
            b_src = src_np[b_segs]
            b_gex = gex_np[b_segs]
            b_gr = gr_mask[b_segs]
            b_rl = rl_mask[b_segs]
            diff_ep = ~np.eye(batch_sz, dtype=bool)
            diff_t = b_tid[:, None] != b_tid[None, :]
            same_st = (b_kin[:, None] == b_kin[None, :]) & diff_ep
            cov_same_stage.append(float((same_st.sum(axis=1) > 0).mean()))
            cnt_same_stage.append(float(same_st.sum(axis=1).mean()))
            if b_gr.any():
                m_ss = (b_src[b_gr, None] == b_src[None, :]) & (b_gex[b_gr, None] != b_gex[None, :]) & diff_t[b_gr] & b_gr[None, :]
                cov_ss_dg_gr.append(float((m_ss.sum(axis=1) > 0).mean()))
            if b_rl.any():
                m_ds = (b_gex[b_rl, None] == b_gex[None, :]) & (b_src[b_rl, None] != b_src[None, :]) & diff_t[b_rl] & b_rl[None, :]
                cov_ds_sg_rl.append(float((m_ds.sum(axis=1) > 0).mean()))

        retrieval_stats = {
            "xtask_same_kin_stage_top1": round(same_kin_t1, 4),
            "xtask_motion_cos_top1": round(motion_cos_t1, 4),
            "grasp_ss_dg_top1": round(gr_ss_dg_t1, 4),
            "release_ds_sg_top1": round(rl_ds_sg_t1, 4),
            "release_same_goal_top1": round(rl_same_goal_t1, 4),
            "release_top1_abs_drelz_cm": round(rl_dz_err, 3),
            "batch80_same_stage_cov": round(float(np.mean(cov_same_stage)), 4),
            "batch80_same_stage_mean_cands": round(float(np.mean(cnt_same_stage)), 2),
            "batch80_grasp_ss_dg_cov": round(float(np.mean(cov_ss_dg_gr)) if cov_ss_dg_gr else 0.0, 4),
            "batch80_release_ds_sg_cov": round(float(np.mean(cov_ds_sg_rl)) if cov_ds_sg_rl else 0.0, 4),
        }
    else:
        lay_np = np.asarray(seg_layout, dtype=np.int64)
        cat_vocab = {c: i for i, c in enumerate(sorted(set(seg_obj_cat)))}
        cat_np = np.array([cat_vocab[c] for c in seg_obj_cat], dtype=np.int64)
        lay_t = torch.from_numpy(lay_np).to(device)
        cat_t = torch.from_numpy(cat_np).to(device)

        valid_xsc = valid & (lay_t[:, None] != lay_t[None, :])
        valid_xobj = valid & (cat_t[:, None] != cat_t[None, :])
        t1_xsc = sim.masked_fill(~valid_xsc, -1e9).argmax(dim=-1).cpu().numpy()
        t1_xobj = sim.masked_fill(~valid_xobj, -1e9).argmax(dim=-1).cpu().numpy()

        dn = disp_np / np.maximum(np.linalg.norm(disp_np, axis=-1, keepdims=True), 1e-6)
        cos_xsc = (dn * dn[t1_xsc]).sum(axis=-1)
        cos_xobj = (dn * dn[t1_xobj]).sum(axis=-1)
        xsc_stage_t1 = float(np.mean(kin_np == kin_np[t1_xsc]))
        xobj_stage_t1 = float(np.mean(kin_np == kin_np[t1_xobj]))
        xsc_beh_t1 = float(np.mean((kin_np == kin_np[t1_xsc]) & (cos_xsc >= 0.50)))
        xobj_beh_t1 = float(np.mean((kin_np == kin_np[t1_xobj]) & (cos_xobj >= 0.50)))

        # In-batch compatible candidate coverage (200 simulated B=176 Chain pretraining slices)
        rng = np.random.default_rng(42)
        n_eps_val = len(ep_seg_indices)
        batch_sz = min(176, n_eps_val)
        cov_xsc, cnt_xsc, cov_xobj = [], [], []
        for _ in range(200):
            sel_eps = rng.choice(n_eps_val, size=batch_sz, replace=False)
            b_segs = np.array([ep_seg_indices[e][int(rng.integers(0, len(ep_seg_indices[e])))] for e in sel_eps])
            b_kin = kin_np[b_segs]
            b_lay = lay_np[b_segs]
            b_cat = cat_np[b_segs]
            b_dn = dn[b_segs]
            cos_m = b_dn @ b_dn.T
            compat = (b_kin[:, None] == b_kin[None, :]) & (cos_m >= 0.50)
            m_xsc = compat & (b_lay[:, None] != b_lay[None, :])
            m_xobj = compat & (b_cat[:, None] != b_cat[None, :])
            cov_xsc.append(float((m_xsc.sum(axis=1) > 0).mean()))
            cnt_xsc.append(float(m_xsc.sum(axis=1).mean()))
            cov_xobj.append(float((m_xobj.sum(axis=1) > 0).mean()))

        retrieval_stats = {
            "xsc_same_kin_stage_top1": round(xsc_stage_t1, 4),
            "xsc_beh_compat_top1": round(xsc_beh_t1, 4),
            "xsc_motion_cos_top1": round(float(cos_xsc.mean()), 4),
            "xobj_same_kin_stage_top1": round(xobj_stage_t1, 4),
            "xobj_beh_compat_top1": round(xobj_beh_t1, 4),
            "batch176_xsc_compat_cov": round(float(np.mean(cov_xsc)), 4),
            "batch176_xsc_compat_mean_cands": round(float(np.mean(cnt_xsc)), 2),
            "batch176_xobj_compat_cov": round(float(np.mean(cov_xobj)), 4),
        }

    # B. Frozen D3 Active-Cell forward_pred local reuse quality (on segments with real future b < L)
    fut_idx = np.flatnonzero(has_fut_np)
    # Cap to <= 2048 segments for fast O(N_cell^2) active-cell router eval
    if len(fut_idx) > 2048:
        rng_f = np.random.default_rng(1234)
        fut_idx = np.sort(rng_f.choice(fut_idx, size=2048, replace=False))
    fi_t = torch.from_numpy(fut_idx).to(device)
    M = len(fut_idx)
    K_act = TOP_K_ACTIVE_CELLS

    tidx_m = top_idx[fi_t]  # (M, 8)
    b_ar = torch.arange(M, device=device)[:, None].expand(M, K_act)
    z_act = Z_op_gated[fi_t][b_ar, tidx_m].reshape(M * K_act, OP_DIM)
    tgt_act = TGT[fi_t][b_ar, tidx_m].reshape(M * K_act, OP_DIM)
    cell_id = tidx_m.reshape(M * K_act)
    ep_c = gid_t[fi_t][:, None].expand(M, K_act).reshape(M * K_act)

    # Compute frozen D3 active-cell Router weights in chunks to keep VRAM < 4 GiB
    rm = model.reuse_module
    sp = cell_id % NUM_PATCHES_4X4
    cam = cell_id // NUM_PATCHES_4X4
    z_det = detrend_2d_spatial_position(z_act, sp)
    qn = F.normalize(rm.q_proj(z_det) + rm.cam_emb(cam), dim=-1, eps=1e-6)
    kn = F.normalize(rm.k_proj(z_det) + rm.cam_emb(cam), dim=-1, eps=1e-6)
    inv_temp = 1.0 / float(rm.log_temp.exp().clamp(0.05, 0.50).item())

    NC = M * K_act
    z_soft_all = torch.empty((NC, OP_DIM), device=device, dtype=torch.float32)
    z_shuf_all = z_act[torch.randperm(NC, device=device)]
    bs_r = 1024
    for s in range(0, NC, bs_r):
        e = min(s + bs_r, NC)
        sc = (qn[s:e] @ kn.T) * inv_temp
        vm = ep_c[s:e, None] != ep_c[None, :]
        sc = sc.masked_fill(~vm, -1e9)
        top_v, top_i = torch.topk(sc, k=min(16, NC - 1), dim=-1)
        w = torch.softmax(top_v, dim=-1)
        z_soft_all[s:e] = torch.einsum("bk,bkd->bd", w, z_act[top_i])

    reuse_out: Dict[str, Any] = {}
    var_t = float((tgt_act - tgt_act.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
    for ctx_name, CTX_src in (("ctx_start", CTX_st), ("ctx_end", CTX_en)):
        ctx_act = CTX_src[fi_t][b_ar, tidx_m].reshape(NC, OP_DIM)
        l_soft_s = l_null_s = l_shuf_s = 0.0
        mse_soft = mse_null = mse_shuf = 0.0
        for s in range(0, NC, 2048):
            e = min(s + 2048, NC)
            cb = ctx_act[s:e]
            tb = tgt_act[s:e]
            cid = cell_id[s:e]
            ps = rm.forward_pred(cb, z_soft_all[s:e], cid)
            pn = rm.forward_pred(cb, torch.zeros_like(z_soft_all[s:e]), cid)
            pf = rm.forward_pred(cb, z_shuf_all[s:e], cid)
            n_b = e - s
            l_soft_s += float(rm.per_cell_pred_loss(ps, tb).sum().item())
            l_null_s += float(rm.per_cell_pred_loss(pn, tb).sum().item())
            l_shuf_s += float(rm.per_cell_pred_loss(pf, tb).sum().item())
            mse_soft += float((ps - tb).square().mean(dim=-1).sum().item())
            mse_null += float((pn - tb).square().mean(dim=-1).sum().item())
            mse_shuf += float((pf - tb).square().mean(dim=-1).sum().item())
        ls = l_soft_s / NC
        ln_ = l_null_s / NC
        lf = l_shuf_s / NC
        reuse_out[ctx_name] = {
            "soft_r2": round(1.0 - (mse_soft / NC) / var_t, 4),
            "null_r2": round(1.0 - (mse_null / NC) / var_t, 4),
            "shuf_r2": round(1.0 - (mse_shuf / NC) / var_t, 4),
            "gain_over_null": round(ln_ - ls, 5),
            "gain_over_shuf": round(lf - ls, 5),
        }

    del Z_op, CTX_st, CTX_en, TGT, Z_op_gated, Z_flat, sim, z_soft_all, z_shuf_all
    torch.cuda.empty_cache()

    return {
        "n_segments_eval": int(N),
        "retrieval": retrieval_stats,
        "frozen_d3_reuse": reuse_out,
    }


# ---------------------------------------------------------------------------
# 3. Trajectory & Trade-off Visualizations
# ---------------------------------------------------------------------------

def plot_trajectories(
    bm: str,
    gt_eps: Dict[int, Dict[str, Any]],
    sample_gids: List[int],
    method_spans: Dict[str, Dict[int, List[Tuple[int, int]]]],
    method_order: List[Tuple[str, str, str]],  # (key, label, color)
    out_path: Path,
) -> None:
    """Plot 20Hz physical kinematics + GT grasp/release/stages vs predicted boundaries for sample trajectories."""
    n_eps = len(sample_gids)
    fig, axes = plt.subplots(n_eps, 1, figsize=(14, 4.3 * n_eps), sharex=False)
    if n_eps == 1:
        axes = [axes]

    stage_colors = ["#dce8f7", "#f7c6c7", "#d5f0d5", "#f9e7b7", "#e3d4f3", "#ffd8b8"]
    stage_names = ["approach", "grasp", "lift", "transport", "place", "release/ret"]

    for ax, g in zip(axes, sample_gids):
        ep = gt_eps[g]
        T = int(ep["T"])
        t_arr = np.arange(T)
        ee_z = ep["ee_pos_20hz"][:, 2]
        ee_z_n = (ee_z - ee_z.min()) / max(ee_z.max() - ee_z.min(), 1e-5)
        gw = ep["grip_width_20hz"]
        gw_n = (gw - gw.min()) / max(gw.max() - gw.min(), 1e-5)
        kin = ep["kin_stage_20hz"]

        # Background shading by GT 6-class manipulation stage
        chg = np.flatnonzero(kin[1:] != kin[:-1]) + 1
        pts = np.concatenate([[0], chg, [T]])
        for i in range(len(pts) - 1):
            a, b = int(pts[i]), int(pts[i + 1])
            st = int(kin[a])
            ax.axvspan(a, b, ymin=0.45, ymax=1.0, color=stage_colors[st % len(stage_colors)], alpha=0.55)

        ax.plot(t_arr, 0.50 + 0.45 * ee_z_n, color="#1f4e79", lw=1.6, label="EE height z (norm)")
        ax.plot(t_arr, 0.50 + 0.45 * gw_n, color="#c0392b", lw=1.3, ls="--", label="Gripper width (norm)")

        # GT Grasp & Release vertical markers
        for gf in ep["grasp_frames"]:
            ax.axvline(gf, ymin=0.45, ymax=1.0, color="#006400", lw=1.8, ls="-")
            ax.text(gf + 1, 0.96, "G", color="#006400", fontsize=8, fontweight="bold", va="top")
        for rf in ep["release_frames"]:
            ax.axvline(rf, ymin=0.45, ymax=1.0, color="#8b0000", lw=1.8, ls="-")
            ax.text(rf + 1, 0.96, "R", color="#8b0000", fontsize=8, fontweight="bold", va="top")

        # Horizontal boundary tracks for each segmenter in lower half [0.02 .. 0.43]
        n_m = len(method_order)
        y_top = 0.42
        y_bot = 0.03
        dy = (y_top - y_bot) / max(n_m, 1)
        for mi, (mk, mlabel, mcol) in enumerate(method_order):
            yc = y_top - (mi + 0.5) * dy
            ax.hlines(yc, 0, T - 1, colors="#cccccc", lw=1.0)
            spans = method_spans[mk][g]
            bnds = [min(4 * b, T - 1) for b in spans_to_boundaries(spans)]
            if bnds:
                ax.vlines(bnds, yc - 0.36 * dy, yc + 0.36 * dy, colors=mcol, lw=2.0)
            ax.text(-2.0, yc, f"{mlabel} (N={len(spans)})", ha="right", va="center", fontsize=8, color=mcol, fontweight="bold")

        ax.set_xlim(-max(28, int(0.18 * T)), T + 2)
        ax.set_ylim(0.0, 1.02)
        ax.set_yticks([])
        task_short = ep["task"].split("/")[-1][:72]
        bib_tag = " [BiB]" if ep.get("is_bib") else (f" [{ep.get('split_group', '').replace('libero_goal_chain_', '')}]" if bm == "chain" else "")
        ax.set_title(f"{bm.upper()} Val gid={g} | T={T} ({T/20:.1f}s){bib_tag} | {task_short}", fontsize=9.5, loc="left")
        ax.set_xlabel("Raw 20Hz Frame Index", fontsize=8.5)
        if ax is axes[0]:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    # Legend strip for GT stage colors
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, alpha=0.6, label=n) for c, n in zip(stage_colors, stage_names)]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_tradeoff_summary(results: Dict[str, Any], out_path: Path) -> None:
    """Plot Token Budget vs Cross-Stage Mixing, Boundary F1 (±8), and Grasp/Release Recall."""
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    fam_styles = {
        "fixed": ("o", "#555555", "Fixed Window"),
        "d42": ("s", "#1f77b4", "D4.2 Visual"),
        "uvd": ("^", "#2ca02c", "UVD (DINO)"),
        "random": ("x", "#d62728", "Matched Random"),
    }

    for row, bm in enumerate(("combination", "chain")):
        bdata = results["benchmarks"][bm]["segmenters"]
        for col, (metric_fn, ylabel, title_s) in enumerate(
            [
                (lambda m: 100.0 * m["kin_stage_metrics"]["cross_stage_ge20pct_ratio"], "Cross-Stage Segments (>=20%, % ↓)", "Cross-Stage Mixing vs Tokens"),
                (lambda m: 100.0 * m["kin_boundary_prf"]["tol_8"]["F1"], "Kin Boundary F1 @ ±8 Raw Frames (% ↑)", "Boundary F1 (±8f) vs Tokens"),
                (lambda m: 100.0 * m["grasp_release_recall"]["tol_8"], "Grasp+Release Recall @ ±8 Raw Frames (% ↑)", "Event Recall (±8f) vs Tokens"),
            ]
        ):
            ax = axes[row, col]
            # Connect fixed windows with a dashed Pareto reference curve
            fx_pts = []
            for sk, sd in bdata.items():
                fam = sd["family"]
                mk, col_c, _ = fam_styles[fam]
                x = sd["metrics"]["token_budget_per_demo"]["mean"]
                y = metric_fn(sd["metrics"])
                if fam == "fixed":
                    fx_pts.append((x, y))
                ax.scatter(x, y, marker=mk, color=col_c, s=75, zorder=4)
                ax.annotate(sk, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6.8, color=col_c)
            if fx_pts:
                fx_pts.sort()
                ax.plot([p[0] for p in fx_pts], [p[1] for p in fx_pts], ls="--", color="#888888", lw=1.2, zorder=2)
            ax.set_xlabel("Mean Token Budget / Demo (N × 32)", fontsize=8.5)
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.set_title(f"{bm.upper()}: {title_s}", fontsize=9.5)
            ax.grid(alpha=0.25)

    handles = [
        plt.Line2D([0], [0], marker=mk, color="w", markerfacecolor=c, markeredgecolor=c, markersize=8, label=lb)
        for _, (mk, c, lb) in fam_styles.items()
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Main Phase 0 Runner & Report Generator
# ---------------------------------------------------------------------------

def run_phase0(device: torch.device, max_chain_d3_eps: int = 500) -> Dict[str, Any]:
    ensure_dirs()
    t0 = time.monotonic()
    gt_pack = extract_val_gt_both_benchmarks()
    d42_cache = D42CachedBoundaryLookup()
    cls_idx = S4ClsShardIndex(s4_cache_dir=DINOV2_S4_CACHE_DIR)

    # Candidate segmenter grid (strictly purely-visual, evaluated on Val ONLY)
    seg_specs: List[Tuple[str, str, Dict[str, Any]]] = [
        # 1. Fixed windows
        ("fixed_16", "fixed", {"method": "fixed", "win_s4": 4}),
        ("fixed_24", "fixed", {"method": "fixed", "win_s4": 6}),
        ("fixed_32", "fixed", {"method": "fixed", "win_s4": 8}),
        ("fixed_48", "fixed", {"method": "fixed", "win_s4": 12}),
        # 2. D4.2 unsupervised boundary detector (existing cache + controlled variants)
        ("d42_cached", "d42", {"method": "d42", "use_cache": True}),
        ("d42_cap16", "d42", {"method": "d42", "use_cache": True, "max_seg_s4": 16, "min_seg_s4": 3}),
        ("d42_cap12", "d42", {"method": "d42", "use_cache": True, "max_seg_s4": 12, "min_seg_s4": 3}),
        ("d42_mid_cap12", "d42", {"method": "d42", "use_cache": False, "z_thresh": 0.15, "min_dist": 4, "max_peaks": 16, "max_seg_s4": 12, "min_seg_s4": 3}),
        ("d42_fine_cap10", "d42", {"method": "d42", "use_cache": False, "z_thresh": 0.0, "min_dist": 3, "max_peaks": 20, "max_seg_s4": 10, "min_seg_s4": 3}),
        # 3. UVD (official backward Nadaraya-Watson RBF on frozen DINOv2 CLS & 4x4 features)
        ("uvd_cls_g008_m4", "uvd", {"method": "uvd", "feat_mode": "cls_dual", "gamma": 0.08, "min_interval": 4}),
        ("uvd_cls_g005_m4", "uvd", {"method": "uvd", "feat_mode": "cls_dual", "gamma": 0.05, "min_interval": 4}),
        ("uvd_cls_g015_m4", "uvd", {"method": "uvd", "feat_mode": "cls_dual", "gamma": 0.15, "min_interval": 4}),
        ("uvd_cls_g035_m3", "uvd", {"method": "uvd", "feat_mode": "cls_dual", "gamma": 0.35, "min_interval": 3}),
        ("uvd_cls_cam0_g008_m4", "uvd", {"method": "uvd", "feat_mode": "cls_cam0", "gamma": 0.08, "min_interval": 4}),
        ("uvd_p4x4_g008_m4", "uvd", {"method": "uvd", "feat_mode": "p4x4_dual", "gamma": 0.08, "min_interval": 4}),
        ("uvd_p4x4_g015_m4", "uvd", {"method": "uvd", "feat_mode": "p4x4_dual", "gamma": 0.15, "min_interval": 4}),
        ("uvd_p4x4_g035_m3", "uvd", {"method": "uvd", "feat_mode": "p4x4_dual", "gamma": 0.35, "min_interval": 3}),
        ("uvd_cls_g015_m4_cap12", "uvd", {"method": "uvd", "feat_mode": "cls_dual", "gamma": 0.15, "min_interval": 4, "max_seg_s4": 12}),
        ("uvd_p4x4_g015_m4_cap12", "uvd", {"method": "uvd", "feat_mode": "p4x4_dual", "gamma": 0.15, "min_interval": 4, "max_seg_s4": 12}),
    ]

    d3_model = _load_frozen_d3_full_ema(device)
    print(f"[Phase0] Loaded frozen D3-CellReuse EMA on {device}", flush=True)

    results: Dict[str, Any] = {
        "strict_val_only": True,
        "contains_test_episodes": False,
        "benchmarks": {},
    }

    for bm in ("combination", "chain"):
        t_bm = time.monotonic()
        gt_eps = gt_pack["benchmarks"][bm]["episodes"]
        val_gids = sorted(gt_eps.keys())
        print(f"\n[Phase0:{bm}] Loading DINO p4x4 & CLS features for {len(val_gids)} Val episodes...", flush=True)

        p4_idx = P4x4ShardIndex(
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR, benchmark=bm
        )
        p4_tensor, p4_loc = p4_idx.load_episodes_to_gpu(val_gids, device=torch.device("cpu"))
        p4_by_gid = {g: p4_tensor[p4_loc[g][0] : p4_loc[g][0] + p4_loc[g][1]].numpy() for g in val_gids}
        cls_by_gid = cls_idx.load_episodes(val_gids)

        # Verify bit-exact match between D4.2 cache and stage_boundaries.py on 5 sample episodes
        for g_chk in val_gids[:5]:
            b_cache, _ = d42_cache.get_boundaries_and_spans(g_chk)
            sp_live, _ = segment_d42(p4_by_gid[g_chk])
            b_live = spans_to_boundaries(sp_live)
            assert b_cache == b_live, f"D4.2 cache vs live mismatch on gid={g_chk}: {b_cache} vs {b_live}"
        print(f"[Phase0:{bm}] Verified D4.2 cache == live stage_boundaries.py bit-exact on 5 eps", flush=True)

        # Precompute D4.2 score curves once (reused across D4.2 variants)
        d42_scores = {g: compute_d42_visual_score(p4_by_gid[g]) for g in val_gids}
        uvd_embs_cache = {
            fm: {
                g: prepare_uvd_embeddings(cls_feats=cls_by_gid[g], p4x4_feats=p4_by_gid[g], feat_mode=fm)
                for g in val_gids
            }
            for fm in ("cls_dual", "cls_cam0", "p4x4_dual")
        }

        spans_all: Dict[str, Dict[int, List[Tuple[int, int]]]] = {}
        bm_seg_results: Dict[str, Any] = {}

        # Subset for 2-step chain breakdown
        chain_2step_gids = (
            [g for g in val_gids if gt_eps[g]["split_group"] == "libero_goal_chain_selected_inverse_view"]
            if bm == "chain"
            else []
        )

        for name, fam, spec in seg_specs:
            t_s = time.monotonic()
            sp_map: Dict[int, List[Tuple[int, int]]] = {}
            for g in val_gids:
                L = int(gt_eps[g]["s4_len"])
                if fam == "fixed":
                    sp_map[g] = segment_fixed(L, int(spec["win_s4"]))
                elif fam == "d42":
                    cb = d42_cache.get_boundaries_and_spans(g)[0] if spec.get("use_cache", True) else None
                    if cb is not None and spec.get("max_seg_s4") is None:
                        from exp_d.d8.segmenters import boundaries_to_spans
                        sp_map[g] = boundaries_to_spans(L, cb)
                    elif cb is not None:
                        from exp_d.d8.segmenters import _cap_long_spans_visually, boundaries_to_spans
                        sp_map[g] = _cap_long_spans_visually(
                            boundaries_to_spans(L, cb),
                            d42_scores[g],
                            max_seg_s4=int(spec["max_seg_s4"]),
                            min_seg_s4=int(spec.get("min_seg_s4", 3)),
                        )
                    else:
                        sp_map[g], _ = segment_d42(
                            p4_by_gid[g],
                            z_thresh=float(spec["z_thresh"]),
                            min_dist=int(spec["min_dist"]),
                            max_peaks=int(spec["max_peaks"]),
                            max_seg_s4=spec.get("max_seg_s4"),
                            min_seg_s4=int(spec.get("min_seg_s4", 3)),
                            cached_bnds=None,
                        )
                elif fam == "uvd":
                    sp_map[g], _ = compute_uvd_boundaries(
                        uvd_embs_cache[spec["feat_mode"]][g],
                        gamma=float(spec["gamma"]),
                        min_interval=int(spec["min_interval"]),
                        max_seg_s4=spec.get("max_seg_s4"),
                    )
            spans_all[name] = sp_map
            m_full = evaluate_segmentation_metrics(sp_map, gt_eps, val_gids)
            entry: Dict[str, Any] = {
                "family": fam,
                "spec": spec,
                "metrics": m_full,
                "sec": round(time.monotonic() - t_s, 2),
            }
            if chain_2step_gids:
                entry["metrics_2step"] = evaluate_segmentation_metrics(sp_map, gt_eps, chain_2step_gids)
            bm_seg_results[name] = entry
            print(
                f"  [{bm}:{name:22s}] N={m_full['segs_per_demo']['mean']:5.2f} "
                f"tok={m_full['token_budget_per_demo']['mean']:5.1f} "
                f"len={m_full['seg_len_raw']['mean']:5.1f}f (p95={m_full['seg_len_raw']['p95']:4.1f}) | "
                f"F1@4/8/16={m_full['kin_boundary_prf']['tol_4']['F1']*100:4.1f}/"
                f"{m_full['kin_boundary_prf']['tol_8']['F1']*100:4.1f}/"
                f"{m_full['kin_boundary_prf']['tol_16']['F1']*100:4.1f}% | "
                f"GR@8={m_full['grasp_release_recall']['tol_8']*100:4.1f}% | "
                f"xStg20={m_full['kin_stage_metrics']['cross_stage_ge20pct_ratio']*100:4.1f}% "
                f"Pur={m_full['kin_stage_metrics']['purity_frame_weighted']*100:4.1f}% "
                f"OvS={m_full['kin_stage_metrics']['overseg_same_adj_cut_rate']*100:4.1f}%",
                flush=True,
            )

        # Pick best UVD variant on this benchmark by F1@8 (for matched random control + plotting)
        uvd_names = [n for n, f, _ in seg_specs if f == "uvd"]
        best_uvd = max(uvd_names, key=lambda n: bm_seg_results[n]["metrics"]["kin_boundary_prf"]["tol_8"]["F1"])
        best_d42 = max(
            [n for n, f, _ in seg_specs if f == "d42"],
            key=lambda n: bm_seg_results[n]["metrics"]["kin_boundary_prf"]["tol_8"]["F1"],
        )

        # 4. Matched Random controls (5-seed average, matching exact count & empirical length dist)
        rand_targets = []
        for ref_name in ("d42_cached", "d42_cap12", "d42_mid_cap12", "d42_fine_cap10", best_d42, best_uvd):
            if ref_name not in rand_targets:
                rand_targets.append(ref_name)

        for ref_name in rand_targets:
            rname = f"rand_match_{ref_name}"
            ref_list = [spans_all[ref_name][g] for g in val_gids]
            m_seeds: List[Dict[str, Any]] = []
            m2_seeds: List[Dict[str, Any]] = []
            first_seed_map: Dict[int, List[Tuple[int, int]]] = {}
            for s_i in range(5):
                rng_r = np.random.default_rng(1000 + s_i)
                r_list = build_matched_random_segments(ref_list, rng_r)
                r_map = {g: sp for g, sp in zip(val_gids, r_list)}
                if s_i == 0:
                    first_seed_map = r_map
                m_seeds.append(evaluate_segmentation_metrics(r_map, gt_eps, val_gids))
                if chain_2step_gids:
                    m2_seeds.append(evaluate_segmentation_metrics(r_map, gt_eps, chain_2step_gids))
            spans_all[rname] = first_seed_map
            m_avg = _average_metric_dicts(m_seeds)
            entry_r: Dict[str, Any] = {
                "family": "random",
                "spec": {"method": "matched_random", "matched_to": ref_name, "n_seeds": 5},
                "metrics": m_avg,
            }
            if m2_seeds:
                entry_r["metrics_2step"] = _average_metric_dicts(m2_seeds)
            bm_seg_results[rname] = entry_r
            print(
                f"  [{bm}:{rname:22s}] N={m_avg['segs_per_demo']['mean']:5.2f} "
                f"tok={m_avg['token_budget_per_demo']['mean']:5.1f} "
                f"len={m_avg['seg_len_raw']['mean']:5.1f}f | "
                f"F1@4/8/16={m_avg['kin_boundary_prf']['tol_4']['F1']*100:4.1f}/"
                f"{m_avg['kin_boundary_prf']['tol_8']['F1']*100:4.1f}/"
                f"{m_avg['kin_boundary_prf']['tol_16']['F1']*100:4.1f}% | "
                f"GR@8={m_avg['grasp_release_recall']['tol_8']*100:4.1f}% | "
                f"xStg20={m_avg['kin_stage_metrics']['cross_stage_ge20pct_ratio']*100:4.1f}% "
                f"Pur={m_avg['kin_stage_metrics']['purity_frame_weighted']*100:4.1f}%",
                flush=True,
            )

        # 5. Frozen D3-CellReuse Cross-Demo Candidate Coverage & Local Reuse Audit
        if bm == "chain" and len(val_gids) > max_chain_d3_eps:
            # Stratified val subsample preserving split_group proportions (zero test!)
            rng_sub = np.random.default_rng(42)
            by_sg = defaultdict(list)
            for g in val_gids:
                by_sg[gt_eps[g]["split_group"]].append(g)
            d3_gids = []
            for sg_k, gl in sorted(by_sg.items()):
                k_take = max(1, int(round(max_chain_d3_eps * len(gl) / len(val_gids))))
                d3_gids.extend(sorted(rng_sub.choice(gl, size=min(k_take, len(gl)), replace=False).tolist()))
            d3_gids = sorted(d3_gids)[:max_chain_d3_eps]
        else:
            d3_gids = list(val_gids)

        print(f"[Phase0:{bm}] Precomputing sliding frozen D3-CellReuse features on {len(d3_gids)} Val eps...", flush=True)
        d3_cache = precompute_sliding_d3_cache(d3_model, p4_by_gid, d3_gids, device)

        d3_eval_names = [
            "fixed_16", "fixed_24", "fixed_32", "fixed_48",
            "d42_cached", "d42_cap16", "d42_cap12", "d42_mid_cap12", "d42_fine_cap10",
            "uvd_cls_g008_m4", "uvd_cls_g015_m4", "uvd_p4x4_g015_m4_cap12",
        ]
        if best_uvd not in d3_eval_names:
            d3_eval_names.append(best_uvd)
        for rn in rand_targets:
            d3_eval_names.append(f"rand_match_{rn}")

        for name in d3_eval_names:
            d3_res = evaluate_d3_cross_demo_reuse(
                bm, d3_model, d3_cache, spans_all[name], gt_eps, d3_gids, device
            )
            bm_seg_results[name]["d3_reuse_audit"] = d3_res
            ret = d3_res["retrieval"]
            rc_s = d3_res["frozen_d3_reuse"]["ctx_start"]
            rc_e = d3_res["frozen_d3_reuse"]["ctx_end"]
            if bm == "combination":
                print(
                    f"  [D3Audit:{bm}:{name:22s}] StgT1={ret['xtask_same_kin_stage_top1']*100:4.1f}% "
                    f"GrpSS={ret['grasp_ss_dg_top1']*100:4.1f}% RelDS={ret['release_ds_sg_top1']*100:4.1f}% "
                    f"MotCos={ret['xtask_motion_cos_top1']:.3f} | "
                    f"ctxStart R2={rc_s['soft_r2']:.3f}(null={rc_s['null_r2']:.3f},G={rc_s['gain_over_null']:+.4f}) "
                    f"ctxEnd R2={rc_e['soft_r2']:.3f}(null={rc_e['null_r2']:.3f},G={rc_e['gain_over_null']:+.4f})",
                    flush=True,
                )
            else:
                print(
                    f"  [D3Audit:{bm}:{name:22s}] xScStg={ret['xsc_same_kin_stage_top1']*100:4.1f}% "
                    f"xScBeh={ret['xsc_beh_compat_top1']*100:4.1f}% xObjBeh={ret['xobj_beh_compat_top1']*100:4.1f}% "
                    f"B176Cov={ret['batch176_xsc_compat_cov']*100:4.1f}% | "
                    f"ctxStart R2={rc_s['soft_r2']:.3f}(G={rc_s['gain_over_null']:+.4f}) "
                    f"ctxEnd R2={rc_e['soft_r2']:.3f}(G={rc_e['gain_over_null']:+.4f})",
                    flush=True,
                )

        # 6. Trajectory visualizations
        if bm == "combination":
            bib_gids = [g for g in val_gids if gt_eps[g]["is_bib"]]
            nb_gids = [g for g in val_gids if not gt_eps[g]["is_bib"]]
            sample_gids = [nb_gids[10], nb_gids[len(nb_gids) // 2], bib_gids[len(bib_gids) // 3]]
        else:
            c2 = chain_2step_gids
            sample_gids = [c2[15], c2[len(c2) // 3], c2[2 * len(c2) // 3]]

        plot_order = [
            ("fixed_16", "Fixed-16", "#555555"),
            ("fixed_32", "Fixed-32", "#8c564b"),
            ("d42_cached", "D4.2-Cached", "#1f77b4"),
            ("d42_mid_cap12", "D4.2-MidCap12", "#0b3d91"),
            (best_uvd, f"UVD({best_uvd.replace('uvd_', '')})", "#2ca02c"),
            (f"rand_match_{best_d42}", "MatchedRand", "#d62728"),
        ]
        plot_trajectories(
            bm,
            gt_eps,
            sample_gids,
            spans_all,
            plot_order,
            D8_PHASE0_DIR / "figures" / f"fig_{bm}_trajectories.png",
        )

        results["benchmarks"][bm] = {
            "n_val_episodes": len(val_gids),
            "n_d3_eval_episodes": len(d3_gids),
            "best_uvd_by_f1_tol8": best_uvd,
            "best_d42_by_f1_tol8": best_d42,
            "sample_viz_gids": sample_gids,
            "segmenters": bm_seg_results,
            "elapsed_sec": round(time.monotonic() - t_bm, 1),
        }

        del p4_tensor, p4_by_gid, cls_by_gid, d3_cache, uvd_embs_cache
        torch.cuda.empty_cache()

    plot_tradeoff_summary(results, D8_PHASE0_DIR / "figures" / "fig_phase0_tradeoff.png")
    results["total_elapsed_sec"] = round(time.monotonic() - t0, 1)

    out_json = D8_PHASE0_DIR / "phase0_summary.json"
    atomic_write_json(results, out_json)
    write_phase0_markdown(results, D8_PHASE0_DIR / "PHASE0_REPORT.md")
    print(f"\n[Phase0] Completed in {results['total_elapsed_sec']:.1f}s -> {out_json}", flush=True)
    return results


def write_phase0_markdown(results: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = [
        "# D8 Phase 0 — Training-Free Visual Segmentation Diagnostics (Val-Only)",
        "",
        "> **Strict Protocol**: Purely visual segmentation (zero actions, gripper, Task ID, sim state, or labels). "
        "GT kinematics used strictly for offline auditing on **Val ONLY** (Combination Val `670` eps, Goal Chain Val `1,555` eps; **0 Test episodes**).",
        "",
    ]

    for bm in ("combination", "chain"):
        bd = results["benchmarks"][bm]
        segs = bd["segmenters"]
        lines.append(f"## {bm.upper()} Val (`N = {bd['n_val_episodes']}` eps)")
        lines.append("")
        lines.append("### 1. Boundary Alignment, Event Recall, Length / Token Budget, Purity & Over-Segmentation")
        lines.append("")
        lines.append(
            "| Segmenter | Fam | Segs/Ep | Tok/Ep | Len Raw (med/mean/p95/max) | "
            "Kin F1 ±4/±8/±16 | Kin P/R @±8 | Mac F1 @±8 | Grasp/Rel R @±8 | EvtErr Med | "
            "xStg>=20% ↓ | Kin Pur(w) ↑ | Mac Pur(w) ↑ | OverSeg ↓ | Intact>=70% ↑ |"
        )
        lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sk, sd in segs.items():
            m = sd["metrics"]
            lr = m["seg_len_raw"]
            kf = m["kin_boundary_prf"]
            mf = m["macro_boundary_prf"]
            ks = m["kin_stage_metrics"]
            ms = m["macro_stage_metrics"]
            lines.append(
                f"| `{sk}` | {sd['family']} | {m['segs_per_demo']['mean']:.2f} | {m['token_budget_per_demo']['mean']:.0f} | "
                f"{lr['med']:.0f}/{lr['mean']:.1f}/{lr['p95']:.0f}/{lr['max']:.0f} | "
                f"{kf['tol_4']['F1']*100:.1f}/{kf['tol_8']['F1']*100:.1f}/{kf['tol_16']['F1']*100:.1f}% | "
                f"{kf['tol_8']['P']*100:.1f}/{kf['tol_8']['R']*100:.1f}% | "
                f"{mf['tol_8']['F1']*100:.1f}% | "
                f"{m['grasp_recall']['tol_8']*100:.1f}/{m['release_recall']['tol_8']*100:.1f}% | "
                f"{m['loc_err_raw_frames']['event_to_pred_med']:.1f}f | "
                f"{ks['cross_stage_ge20pct_ratio']*100:.1f}% | "
                f"{ks['purity_frame_weighted']*100:.1f}% | "
                f"{ms['purity_frame_weighted']*100:.1f}% | "
                f"{ks['overseg_same_adj_cut_rate']*100:.1f}% | "
                f"{ks['intact_op_ge70_rate']*100:.1f}% |"
            )
        lines.append("")

        lines.append("### 2. Frozen D3-CellReuse Cross-Demo Candidate Coverage & Local Reuse Quality")
        lines.append("")
        if bm == "combination":
            lines.append(
                "| Segmenter | Tok/Ep | xTask Stg T1 | Grasp `SS_DG` T1 | Rel `DS_SG` T1 | MotCos T1 | "
                "B80 StgCov | B80 GrpSS / RelDS Cov | `ctx_start` R² / Null / Gain | `ctx_end` R² / Null / Gain |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        else:
            lines.append(
                "| Segmenter | Tok/Ep | xSc Stg T1 | xSc Beh T1 | xObj Beh T1 | MotCos T1 | "
                "B176 xScCov (Cands) | B176 xObjCov | `ctx_start` R² / Null / Gain | `ctx_end` R² / Null / Gain |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

        for sk, sd in segs.items():
            if "d3_reuse_audit" not in sd:
                continue
            au = sd["d3_reuse_audit"]
            ret = au["retrieval"]
            cs = au["frozen_d3_reuse"]["ctx_start"]
            ce = au["frozen_d3_reuse"]["ctx_end"]
            tok = sd["metrics"]["token_budget_per_demo"]["mean"]
            if bm == "combination":
                lines.append(
                    f"| `{sk}` | {tok:.0f} | {ret['xtask_same_kin_stage_top1']*100:.1f}% | "
                    f"{ret['grasp_ss_dg_top1']*100:.1f}% | {ret['release_ds_sg_top1']*100:.1f}% | "
                    f"{ret['xtask_motion_cos_top1']:.3f} | {ret['batch80_same_stage_cov']*100:.1f}% | "
                    f"{ret['batch80_grasp_ss_dg_cov']*100:.1f}% / {ret['batch80_release_ds_sg_cov']*100:.1f}% | "
                    f"{cs['soft_r2']:.3f} / {cs['null_r2']:.3f} / {cs['gain_over_null']:+.4f} | "
                    f"{ce['soft_r2']:.3f} / {ce['null_r2']:.3f} / {ce['gain_over_null']:+.4f} |"
                )
            else:
                lines.append(
                    f"| `{sk}` | {tok:.0f} | {ret['xsc_same_kin_stage_top1']*100:.1f}% | "
                    f"{ret['xsc_beh_compat_top1']*100:.1f}% | {ret['xobj_beh_compat_top1']*100:.1f}% | "
                    f"{ret['xsc_motion_cos_top1']:.3f} | {ret['batch176_xsc_compat_cov']*100:.1f}% ({ret['batch176_xsc_compat_mean_cands']:.1f}) | "
                    f"{ret['batch176_xobj_compat_cov']*100:.1f}% | "
                    f"{cs['soft_r2']:.3f} / {cs['null_r2']:.3f} / {cs['gain_over_null']:+.4f} | "
                    f"{ce['soft_r2']:.3f} / {ce['null_r2']:.3f} / {ce['gain_over_null']:+.4f} |"
                )
        lines.append("")

    lines.extend([
        "## Visualizations",
        "",
        f"- Combination Val trajectories: [fig_combination_trajectories.png](file://{D8_PHASE0_DIR / 'figures' / 'fig_combination_trajectories.png'})",
        f"- Goal Chain Val trajectories: [fig_chain_trajectories.png](file://{D8_PHASE0_DIR / 'figures' / 'fig_chain_trajectories.png'})",
        f"- Token Budget vs Quality Trade-offs: [fig_phase0_tradeoff.png](file://{D8_PHASE0_DIR / 'figures' / 'fig_phase0_tradeoff.png'})",
        "",
    ])
    out_md.write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description="D8 Phase 0 Val-Only Segmentation Diagnostics")
    p.add_argument("--max-chain-d3-eps", type=int, default=500)
    args = p.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_phase0(device=device, max_chain_d3_eps=args.max_chain_d3_eps)


if __name__ == "__main__":
    main()
