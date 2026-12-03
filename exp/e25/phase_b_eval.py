"""E25 Phase B — Comprehensive Offline Diagnostics for Reuse-Induced Behavioral Retrieval.

Evaluates all Phase A retrieval tables over the identical V100 bank (210,701 segments)
and Val queries (23,390 segments) on:
  1. Top-1 / Top-8 Retrieval Quality (MAE10, Normalized Action MAE7, D_act, Compat Hit@1/8,
     cross-scene post-hoc stratification, hubness Gini, Top-1 overlap matrix, Paired Bootstrap CIs).
  2. Grasp / Release Phase Agreement & F1 (5-class gripper phase + per-phase breakdown).
  3. Frozen E19 Predictor Cross-Demo Prediction Error (`forward_pred(v0_i, z_op_G2(j))` on ALL
     23,390 Val queries x Top-8 donors, with self/zero/random references & Excess MSE).
  4. Retrieval Score vs Actual Transfer Error Spearman Correlation:
       - Within-query shared candidate ranking (2,000 queries x 256 shared candidates:
         Full Pool, Hard Plausible Top-Pool, Cross-Scene Pool, and Partial Spearman | seg_v0_cos).
       - Across-query Top-1 calibration Spearman (all 23,390 queries).
  5. Directional Compatibility (`A <- B` vs `B <- A`):
       - Asymmetry magnitude, Val-to-Val mutual reciprocity, causal correlation with actual
         asymmetric transfer error `DeltaE_excess = Excess(B<-A) - Excess(A<-B)`,
         direction sign accuracy, and exact decomposition into marginal node bias vs
         pairwise interaction asymmetry.
  6. Latent Space Geometry Audit (`G2 Full` vs `G2-NoReuse`: erank, subspace energy,
     pairwise latent-action alignment, partial Spearman | seg_v0_cos, cross-scene separation).
  7. Zero-Training Frozen E24-B1 Policy Counterfactual Val DDIM Evaluation (`n=1,024`).

STRICT ANTI-LEAKAGE: Action labels are used EXCLUSIVELY for offline evaluation and the
Oracle Action upper bound, never for any encoder or retrieval scoring.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json
from e16.video_relations import ConditionalStateChangePredictor, compute_clip_state_change_targets
from e20 import DENSE_CACHE_DIR
from e23 import E23_CACHE_DIR
from e23.action_reusability import ActionReusabilityStats
from e24_c.audit_and_diagnostics import GRIP_PHASES, classify_gripper_phase
from e24_c.retrieval import _compute_clip_segment_features

from . import (
    ALL_METHOD_KEYS,
    CORE_METHOD_KEYS,
    E24_PHASE_B_DIR,
    E24_TABLES_DIR,
    E25_PHASE_B_DIR,
    E25_TABLES_DIR,
    EMBED_DIM,
    G2_FULL_CKPT,
    LOCAL_TOP_K,
    LOCAL_WINDOW_LEN,
    METHOD_DISPLAY_NAMES,
    OP_DIM,
)
from .audit import load_e19_reuse_heads_and_predictor
from .phase_a_retrieval import (
    compute_reuse_qk_embeddings,
    load_action_stats_and_all_actions,
    load_shared_segment_context,
)


def _gini(counts: np.ndarray) -> float:
    arr = np.sort(np.maximum(np.asarray(counts, dtype=np.float64), 0.0))
    n = len(arr)
    if n == 0 or arr.sum() <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * arr) / (n * np.sum(arr))) - (n + 1.0) / n)


def _rank_1d(x: np.ndarray) -> np.ndarray:
    """Average-tie rank in O(n log n) standardized to zero-mean unit-std."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_r
        i = j
    std = ranks.std()
    if std < 1e-12:
        return np.zeros(n, dtype=np.float64)
    return (ranks - ranks.mean()) / std


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = _rank_1d(x)
    ry = _rank_1d(y)
    if np.all(rx == 0) or np.all(ry == 0):
        return float("nan")
    return float(np.dot(rx, ry) / len(x))


def _partial_spearman_1d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    if len(x) < 4:
        return float("nan")
    rx = _rank_1d(x)
    ry = _rank_1d(y)
    rz = _rank_1d(z)
    if np.all(rx == 0) or np.all(ry == 0):
        return float("nan")
    if np.all(rz == 0):
        return float(np.dot(rx, ry) / len(x))
    denom_z = max(float(np.dot(rz, rz)), 1e-12)
    rx_res = rx - (float(np.dot(rx, rz)) / denom_z) * rz
    ry_res = ry - (float(np.dot(ry, rz)) / denom_z) * rz
    denom = math.sqrt(max(float(np.dot(rx_res, rx_res) * np.dot(ry_res, ry_res)), 1e-18))
    return float(np.dot(rx_res, ry_res) / denom)


def _rank_rows_2d(mat: np.ndarray) -> np.ndarray:
    """Fast vectorized per-row rank standardization (no ties assumed or negligible ties)."""
    n, m = mat.shape
    order = np.argsort(mat, axis=1)
    ranks = np.empty((n, m), dtype=np.float64)
    rows = np.arange(n)[:, None]
    ranks[rows, order] = np.arange(m, dtype=np.float64)[None, :]
    ranks -= ranks.mean(axis=1, keepdims=True)
    std = ranks.std(axis=1, keepdims=True)
    return np.where(std > 1e-12, ranks / np.maximum(std, 1e-12), 0.0)


def _rowwise_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute per-row Spearman correlation for `(N, M)` arrays."""
    rx = _rank_rows_2d(x)
    ry = _rank_rows_2d(y)
    return (rx * ry).mean(axis=1)


def _rowwise_partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    rx = _rank_rows_2d(x)
    ry = _rank_rows_2d(y)
    rz = _rank_rows_2d(z)
    zz = np.maximum((rz * rz).sum(axis=1, keepdims=True), 1e-12)
    rx_res = rx - ((rx * rz).sum(axis=1, keepdims=True) / zz) * rz
    ry_res = ry - ((ry * rz).sum(axis=1, keepdims=True) / zz) * rz
    denom = np.sqrt(np.maximum((rx_res * rx_res).sum(axis=1) * (ry_res * ry_res).sum(axis=1), 1e-18))
    return (rx_res * ry_res).sum(axis=1) / denom


def _paired_bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 25001,
) -> Dict[str, float]:
    """Paired bootstrap CI for `mean(b - a)`."""
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    # Chunked to avoid big memory
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 250
    for s in range(0, n_boot, chunk):
        e = min(s + chunk, n_boot)
        idx = rng.integers(0, n, size=(e - s, n))
        means[s:e] = diff[idx].mean(axis=1)
    pt = float(diff.mean())
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    p_two = float(2.0 * min(np.mean(means <= 0.0), np.mean(means >= 0.0)))
    return {
        "delta": round(pt, 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "significant_95": bool((lo > 0.0) or (hi < 0.0)),
        "p_boot": round(min(p_two, 1.0), 6),
    }


def _compute_effective_rank(x: torch.Tensor) -> float:
    """Compute effective rank exp(H(p)) of centered feature matrix `(N, D)`."""
    xf = x.float()
    xf = xf - xf.mean(dim=0, keepdim=True)
    # Use covariance eigenvalues via SVD on min(N, D)
    s = torch.linalg.svdvals(xf)
    eig = (s.double() ** 2)
    p = eig / eig.sum().clamp_min(1e-12)
    p = p[p > 1e-12]
    ent = -(p * torch.log(p)).sum().item()
    return float(math.exp(ent))


@torch.inference_mode()
def _gather_clip_targets_for_segments(
    seg_indices: np.ndarray,
    *,
    frame_feats: np.ndarray,
    frame_offs: np.ndarray,
    ep_lens: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(v0, delta_v_seg, seg_valid)` on CPU fp16/fp32 for a set of segment indices."""
    n = len(seg_indices)
    v0_out = torch.empty((n, 2, EMBED_DIM), dtype=torch.float16)
    dv_out = torch.empty((n, 4, 2, EMBED_DIM), dtype=torch.float16)
    sv_out = torch.empty((n, 4), dtype=torch.float32)
    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        si = seg_indices[s:e]
        eps = seg_ep_ids[si]
        st = anchor_steps[si].astype(np.int64)
        idx16 = st[:, None] + offs16
        pad = idx16 >= ep_lens[eps, None]
        safe16 = np.minimum(idx16, np.maximum(ep_lens[eps, None] - 1, 0))
        clips = torch.from_numpy(frame_feats[frame_offs[eps, None] + safe16]).to(device=device, dtype=torch.float32)
        pad_t = torch.from_numpy(pad).to(device=device)
        clips = clips.masked_fill(pad_t[:, :, None, None], 0.0)
        tgts = compute_clip_state_change_targets(clips, pad_t, None)
        v0_out[s:e] = tgts["v0"].half().cpu()
        dv_out[s:e] = tgts["delta_v_seg"].half().cpu()
        sv_out[s:e] = tgts["seg_valid"].float().cpu()
    return v0_out, dv_out, sv_out


@torch.inference_mode()
def _eval_forward_pred_mse_per_pair(
    fp: ConditionalStateChangePredictor,
    v0_q: torch.Tensor,
    dv_q: torch.Tensor,
    sv_q: torch.Tensor,
    z_op_donor: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    """Evaluate per-pair masked MSE `F_psi(v0_q, z_op_donor) vs dv_q` for `(N,)` aligned pairs."""
    n = v0_q.shape[0]
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        v0_b = v0_q[s:e].to(device=device, dtype=torch.float32)
        dv_b = dv_q[s:e].to(device=device, dtype=torch.float32)
        sv_b = sv_q[s:e].to(device=device, dtype=torch.float32)
        z_b = z_op_donor[s:e].to(device=device, dtype=torch.float32).reshape(e - s, -1)
        pred_dv, _ = fp(v0_b, z_b)
        sq = (pred_dv - dv_b).square().mean(dim=(2, 3))  # (B, 4)
        mse = (sq * sv_b).sum(dim=1) / sv_b.sum(dim=1).clamp_min(1.0)
        out[s:e] = mse.cpu().numpy()
    return out


def _compute_norm_mae7(
    qa7: np.ndarray,
    ra7: np.ndarray,
    stats: ActionReusabilityStats,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized 7D action MAE (weighted, unweighted, pos, rot, grip).

    qa7: `(N, 16, 7)`, ra7: `(N, K, 16, 7)`.
    Returns arrays of shape `(N, K)`.
    """
    diff = np.abs(ra7 - qa7[:, None, :, :])
    mae_pos = (diff[:, :, :, :3] / stats.pos_rms).mean(axis=(2, 3))
    mae_rot = (diff[:, :, :, 3:6] / stats.rot_rms).mean(axis=(2, 3))
    mae_grip = (diff[:, :, :, 6:7] / stats.grip_scale).mean(axis=(2, 3))
    w_mae = stats.w_pos * mae_pos + stats.w_rot * mae_rot + stats.w_grip * mae_grip
    unw_mae = (3.0 * mae_pos + 3.0 * mae_rot + 1.0 * mae_grip) / 7.0
    return w_mae, unw_mae, mae_pos, mae_rot, mae_grip


def _evaluate_split_table_metrics(
    *,
    method_key: str,
    ep_seg_map: Dict[int, np.ndarray],
    ep_score_map: Dict[int, np.ndarray],
    eval_eps: np.ndarray,
    ctx: Dict[str, Any],
    a10_seg: np.ndarray,
    a7_seg: np.ndarray,
    phi_seg: np.ndarray,
    grip_phase: np.ndarray,
    seg_v0_unit: torch.Tensor,
    stats: ActionReusabilityStats,
    fp: Optional[ConditionalStateChangePredictor] = None,
    val_v0: Optional[torch.Tensor] = None,
    val_dv: Optional[torch.Tensor] = None,
    val_sv: Optional[torch.Tensor] = None,
    val_self_mse: Optional[np.ndarray] = None,
    val_dv_ms_mean: float = 1.0,
    g2_mem_b: Optional[torch.Tensor] = None,
    device: torch.device = torch.device("cuda"),
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate all Phase B retrieval quality, grasp/release, and predictor metrics on a split."""
    mem_offsets = ctx["mem_offsets"]
    mem_lengths = ctx["mem_lengths"]
    seg_ep_ids = ctx["seg_ep_ids"]
    ep_tasks = ctx["ep_tasks"]
    ep_layouts = ctx["ep_layouts"]

    q_segs_l: List[int] = []
    ret_l: List[np.ndarray] = []
    sc_l: List[np.ndarray] = []
    for ep in eval_eps.tolist():
        lo, ln = int(mem_offsets[ep]), int(mem_lengths[ep])
        q_segs_l.extend(range(lo, lo + ln))
        ret_l.append(ep_seg_map[int(ep)])
        sc_l.append(ep_score_map[int(ep)])

    q_segs = np.array(q_segs_l, dtype=np.int64)
    ret8 = np.concatenate(ret_l, axis=0).astype(np.int64)  # (N, 8)
    sc8 = np.concatenate(sc_l, axis=0).astype(np.float32)  # (N, 8)
    n_q = len(q_segs)

    qa10 = a10_seg[q_segs]
    qa7 = a7_seg[q_segs]
    qphi = phi_seg[q_segs]
    qg = grip_phase[q_segs]

    ra10 = a10_seg[ret8]
    ra7 = a7_seg[ret8]
    rphi = phi_seg[ret8]
    rg = grip_phase[ret8]

    mae10_all = np.abs(ra10 - qa10[:, None, :, :]).mean(axis=(2, 3))  # (N, 8)
    nmae7_w, nmae7_unw, nmae_pos, nmae_rot, nmae_grip = _compute_norm_mae7(qa7, ra7, stats)
    d_act_all = np.linalg.norm(rphi - qphi[:, None, :], axis=-1)  # (N, 8)
    same_gp_all = rg == qg[:, None]
    compat_all = (d_act_all <= stats.seg_good_d_act) & same_gp_all
    mae03_all = mae10_all <= 0.03

    # Grasp / Release Phase metrics
    def _phase_stats(cls_id: int) -> Dict[str, Any]:
        q_pos = qg == cls_id
        r_pos1 = rg[:, 0] == cls_id
        tp = int(np.sum(q_pos & r_pos1))
        fp_c = int(np.sum((~q_pos) & r_pos1))
        fn = int(np.sum(q_pos & (~r_pos1)))
        prec = tp / max(tp + fp_c, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-8)
        hit8 = float(np.mean(np.any(rg[q_pos] == cls_id, axis=1))) if np.any(q_pos) else 0.0
        return {
            "count": int(q_pos.sum()),
            "top1_prec_pct": round(100.0 * prec, 2),
            "top1_rec_pct": round(100.0 * rec, 2),
            "top1_f1_pct": round(100.0 * f1, 2),
            "top8_hit_pct": round(100.0 * hit8, 2),
        }

    by_grip_phase: Dict[str, Any] = {}
    for g_idx, g_name in enumerate(GRIP_PHASES):
        m = qg == g_idx
        if int(m.sum()) == 0:
            continue
        by_grip_phase[g_name] = {
            "count": int(m.sum()),
            "mae10_top1": round(float(mae10_all[m, 0].mean()), 5),
            "norm_mae7_top1": round(float(nmae7_w[m, 0].mean()), 5),
            "d_act_top1": round(float(d_act_all[m, 0].mean()), 4),
            "same_gp_top1_pct": round(100.0 * float(same_gp_all[m, 0].mean()), 2),
            "compat_hit1_pct": round(100.0 * float(compat_all[m, 0].mean()), 2),
            "compat_hit8_pct": round(100.0 * float(np.any(compat_all[m], axis=1).mean()), 2),
        }

    # Post-hoc scene stratification (metadata used ONLY here for analysis)
    q_eps = seg_ep_ids[q_segs]
    r_eps1 = seg_ep_ids[ret8[:, 0]]
    same_lay1 = ep_layouts[q_eps] == ep_layouts[r_eps1]
    same_task1 = ep_tasks[q_eps] == ep_tasks[r_eps1]
    seg_v0_c1 = (seg_v0_unit[q_segs] * seg_v0_unit[ret8[:, 0]]).sum(dim=-1).numpy()

    # Hubness over V100 bank (210,701 segments)
    n_bank = len(ctx["train_global_seg_idx"])
    uniq1, cnt1 = np.unique(ret8[:, 0], return_counts=True)
    full_cnt1 = np.zeros(n_bank, dtype=np.int64)
    full_cnt1[: len(cnt1)] = cnt1
    uniq8, cnt8 = np.unique(ret8, return_counts=True)
    full_cnt8 = np.zeros(n_bank, dtype=np.int64)
    full_cnt8[: len(cnt8)] = cnt8

    # Frozen E19 Predictor Cross-Demo Prediction Error (when Val targets provided)
    pred_mse_all: Optional[np.ndarray] = None
    excess_mse_all: Optional[np.ndarray] = None
    pred_block: Dict[str, Any] = {}
    if fp is not None and val_v0 is not None and val_dv is not None and val_sv is not None and g2_mem_b is not None:
        pred_mse_all = np.empty((n_q, LOCAL_TOP_K), dtype=np.float32)
        for k_i in range(LOCAL_TOP_K):
            z_op_k = g2_mem_b[ret8[:, k_i], :, :OP_DIM]
            pred_mse_all[:, k_i] = _eval_forward_pred_mse_per_pair(
                fp, val_v0, val_dv, val_sv, z_op_k, device=device
            )
        assert val_self_mse is not None
        excess_mse_all = pred_mse_all - val_self_mse[:, None]
        pred_block = {
            "pred_mse_top1": round(float(pred_mse_all[:, 0].mean()), 6),
            "pred_mse_top8_mean": round(float(pred_mse_all.mean()), 6),
            "pred_mse_top8_min": round(float(pred_mse_all.min(axis=1).mean()), 6),
            "pred_r2_top1": round(float(1.0 - pred_mse_all[:, 0].mean() / max(val_dv_ms_mean, 1e-12)), 4),
            "pred_r2_top8_mean": round(float(1.0 - pred_mse_all.mean() / max(val_dv_ms_mean, 1e-12)), 4),
            "excess_pred_mse_top1": round(float(excess_mse_all[:, 0].mean()), 6),
            "excess_pred_mse_top8_mean": round(float(excess_mse_all.mean()), 6),
            "excess_pred_mse_top8_min": round(float(excess_mse_all.min(axis=1).mean()), 6),
        }

    # Scene regimes (including predictor error if available)
    scene_regimes: Dict[str, Any] = {}
    for rname, rmask in (
        ("same_layout", same_lay1),
        ("cross_layout_all", ~same_lay1),
        ("cross_layout_same_task", (~same_lay1) & same_task1),
        ("cross_layout_cross_task", (~same_lay1) & (~same_task1)),
        ("high_visual_seg_v0_ge_085", seg_v0_c1 >= 0.85),
        ("cross_visual_seg_v0_lt_085", seg_v0_c1 < 0.85),
    ):
        if int(rmask.sum()) == 0:
            continue
        reg = {
            "count": int(rmask.sum()),
            "frac_pct": round(100.0 * float(rmask.mean()), 2),
            "mae10_top1": round(float(mae10_all[rmask, 0].mean()), 5),
            "norm_mae7_top1": round(float(nmae7_w[rmask, 0].mean()), 5),
            "d_act_top1": round(float(d_act_all[rmask, 0].mean()), 4),
            "same_gp_top1_pct": round(100.0 * float(same_gp_all[rmask, 0].mean()), 2),
            "compat_hit1_pct": round(100.0 * float(compat_all[rmask, 0].mean()), 2),
        }
        if pred_mse_all is not None and excess_mse_all is not None:
            reg["pred_mse_top1"] = round(float(pred_mse_all[rmask, 0].mean()), 6)
            reg["excess_pred_mse_top1"] = round(float(excess_mse_all[rmask, 0].mean()), 6)
        scene_regimes[rname] = reg

    # Across-query Top-1 calibration Spearman (higher = higher score predicts lower error)
    calib_spearman: Dict[str, float] = {}
    if np.std(sc8[:, 0]) > 1e-8:
        calib_spearman["score_vs_neg_mae10"] = round(_spearman_1d(sc8[:, 0], -mae10_all[:, 0]), 4)
        calib_spearman["score_vs_neg_norm_mae7"] = round(_spearman_1d(sc8[:, 0], -nmae7_w[:, 0]), 4)
        calib_spearman["score_vs_neg_d_act"] = round(_spearman_1d(sc8[:, 0], -d_act_all[:, 0]), 4)
        if pred_mse_all is not None and excess_mse_all is not None:
            calib_spearman["score_vs_neg_pred_mse"] = round(_spearman_1d(sc8[:, 0], -pred_mse_all[:, 0]), 4)
            calib_spearman["score_vs_neg_excess_pred_mse"] = round(
                _spearman_1d(sc8[:, 0], -excess_mse_all[:, 0]), 4
            )

    summary = {
        "method_key": method_key,
        "display_name": METHOD_DISPLAY_NAMES[method_key],
        "is_core": method_key in CORE_METHOD_KEYS,
        "num_queries": int(n_q),
        "top1_score_mean": round(float(sc8[:, 0].mean()), 5),
        "top8_score_mean": round(float(sc8.mean()), 5),
        "mae10_top1": round(float(mae10_all[:, 0].mean()), 5),
        "mae10_top8_mean": round(float(mae10_all.mean()), 5),
        "mae10_top8_min": round(float(mae10_all.min(axis=1).mean()), 5),
        "norm_mae7_top1": round(float(nmae7_w[:, 0].mean()), 5),
        "norm_mae7_top8_mean": round(float(nmae7_w.mean()), 5),
        "norm_mae7_top8_min": round(float(nmae7_w.min(axis=1).mean()), 5),
        "norm_mae7_unw_top1": round(float(nmae7_unw[:, 0].mean()), 5),
        "norm_mae_pos_top1": round(float(nmae_pos[:, 0].mean()), 5),
        "norm_mae_rot_top1": round(float(nmae_rot[:, 0].mean()), 5),
        "norm_mae_grip_top1": round(float(nmae_grip[:, 0].mean()), 5),
        "d_act_top1": round(float(d_act_all[:, 0].mean()), 4),
        "d_act_top8_mean": round(float(d_act_all.mean()), 4),
        "d_act_top8_min": round(float(d_act_all.min(axis=1).mean()), 4),
        "same_grip_phase_top1_pct": round(100.0 * float(same_gp_all[:, 0].mean()), 2),
        "same_grip_phase_top8_mean_pct": round(100.0 * float(same_gp_all.mean()), 2),
        "grasp_phase": _phase_stats(1),
        "release_phase": _phase_stats(3),
        "compat_hit_at_1_pct": round(100.0 * float(compat_all[:, 0].mean()), 2),
        "compat_hit_at_8_pct": round(100.0 * float(np.any(compat_all, axis=1).mean()), 2),
        "compat_prec_at_8_pct": round(100.0 * float(compat_all.mean()), 2),
        "mae03_hit_at_1_pct": round(100.0 * float(mae03_all[:, 0].mean()), 2),
        "mae03_hit_at_8_pct": round(100.0 * float(np.any(mae03_all, axis=1).mean()), 2),
        "same_layout_top1_pct": round(100.0 * float(same_lay1.mean()), 2),
        "same_task_top1_pct": round(100.0 * float(same_task1.mean()), 2),
        "cross_layout_cross_task_top1_pct": round(100.0 * float(((~same_lay1) & (~same_task1)).mean()), 2),
        "seg_v0_cos_top1_mean": round(float(seg_v0_c1.mean()), 4),
        "hubness": {
            "unique_v100_segs_top1": int(len(uniq1)),
            "unique_v100_segs_top8": int(len(uniq8)),
            "unique_v100_eps_top1": int(len(np.unique(r_eps1))),
            "max_donor_freq_top1": int(cnt1.max()) if len(cnt1) else 0,
            "gini_top1": round(_gini(full_cnt1), 4),
            "gini_top8": round(_gini(full_cnt8), 4),
        },
        "e19_predictor": pred_block,
        "top1_calibration_spearman": calib_spearman,
        "scene_regimes": scene_regimes,
        "by_grip_phase": by_grip_phase,
    }

    per_seg = {
        "ret1": ret8[:, 0],
        "mae10_top1": mae10_all[:, 0],
        "mae10_top8_mean": mae10_all.mean(axis=1),
        "norm_mae7_top1": nmae7_w[:, 0],
        "norm_mae7_top8_mean": nmae7_w.mean(axis=1),
        "d_act_top1": d_act_all[:, 0],
        "d_act_top8_mean": d_act_all.mean(axis=1),
        "same_gp_top1": same_gp_all[:, 0].astype(np.float32),
        "compat_top1": compat_all[:, 0].astype(np.float32),
    }
    if pred_mse_all is not None and excess_mse_all is not None:
        per_seg["pred_mse_top1"] = pred_mse_all[:, 0]
        per_seg["pred_mse_top8_mean"] = pred_mse_all.mean(axis=1)
        per_seg["excess_pred_mse_top1"] = excess_mse_all[:, 0]
        per_seg["excess_pred_mse_top8_mean"] = excess_mse_all.mean(axis=1)

    return summary, per_seg


@torch.inference_mode()
def run_spearman_and_directional_diagnostics(
    *,
    ctx: Dict[str, Any],
    g2_mem_b: torch.Tensor,
    nr_mem_b: torch.Tensor,
    clip_16f_mean: Optional[torch.Tensor],
    clip_4f: Optional[torch.Tensor],
    seg_v0_unit: torch.Tensor,
    a10_seg: np.ndarray,
    a7_seg: np.ndarray,
    phi_seg: np.ndarray,
    stats: ActionReusabilityStats,
    reuse_bundle: Dict[str, Any],
    val_v0: torch.Tensor,
    val_dv: torch.Tensor,
    val_sv: torch.Tensor,
    val_self_mse: np.ndarray,
    frame_feats: np.ndarray,
    frame_offs: np.ndarray,
    ep_lens: np.ndarray,
    tables_val_ret8: Dict[str, np.ndarray],
    device: torch.device,
    n_queries: int = 2000,
    m_shared: int = 256,
    m_dir: int = 64,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run (A) Shared-Candidate Within-Query Spearman and (B) Directional Compatibility (A<-B vs B<-A)."""
    t0 = time.monotonic()
    rng = np.random.default_rng(25099)
    val_segs = ctx["val_global_seg_idx"]
    train_segs = ctx["train_global_seg_idx"]
    seg_ep_ids = ctx["seg_ep_ids"]
    anchor_steps = ctx["anchor_steps"]
    ep_layouts = ctx["ep_layouts"]
    ep_tasks = ctx["ep_tasks"]

    n_val = len(val_segs)
    q_local_idx = np.sort(rng.choice(n_val, size=min(n_queries, n_val), replace=False))
    q_global = val_segs[q_local_idx]
    nq = len(q_global)

    # Build IDENTICAL M=256 shared V100 candidates per query:
    # union of Top-8 across diverse methods (hard plausible candidates!) + random V100 candidates
    seed_methods = [
        "g2_full_cos",
        "g2_zop_cos",
        "e19_reuse_qk",
        "e19_reuse_kq_rev",
        "noreuse_zop_cos",
        "clip_16f_cos",
        "clip_4f_cos",
        "oracle_action",
    ]
    cand_mat = np.empty((nq, m_shared), dtype=np.int64)
    hard_counts = np.empty(nq, dtype=np.int32)
    n_bank = len(train_segs)
    for i, loc_i in enumerate(q_local_idx.tolist()):
        hard_set: List[int] = []
        seen = set()
        for mk in seed_methods:
            for seg_g in tables_val_ret8[mk][loc_i].tolist():
                if seg_g not in seen:
                    seen.add(seg_g)
                    hard_set.append(seg_g)
        hard_counts[i] = len(hard_set)
        while len(hard_set) < m_shared:
            r_idx = rng.integers(0, n_bank, size=m_shared)
            for c in train_segs[r_idx].tolist():
                if c not in seen:
                    seen.add(c)
                    hard_set.append(c)
                    if len(hard_set) == m_shared:
                        break
        cand_mat[i] = np.array(hard_set[:m_shared], dtype=np.int64)

    uniq_cands, cand_inv = np.unique(cand_mat, return_inverse=True)
    cand_inv = cand_inv.reshape(nq, m_shared)

    # Precompute centered unit vectors using V100 train-only means
    def _prep_unit(feat_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zm = feat_t[train_segs].float().mean(dim=0, keepdim=True)
        q_u = F.normalize((feat_t[q_global].float() - zm).reshape(nq, -1), dim=-1)
        c_u = F.normalize((feat_t[uniq_cands].float() - zm).reshape(len(uniq_cands), -1), dim=-1)
        return q_u.to(device), c_u.to(device)

    q_g2f, c_g2f = _prep_unit(g2_mem_b)
    q_g2op, c_g2op = _prep_unit(g2_mem_b[:, :, :OP_DIM])
    q_g2res, c_g2res = _prep_unit(g2_mem_b[:, :, OP_DIM:])
    q_nrf, c_nrf = _prep_unit(nr_mem_b)
    q_nrop, c_nrop = _prep_unit(nr_mem_b[:, :, :OP_DIM])
    # Load precomputed V100 train-only CLIP z_mean from E24-C banks and compute CLIP features
    # ONLY for the queried subset (q_global + uniq_cands) instead of all 234k segments!
    from e24_c import E24_C_TABLES_DIR

    def _compute_clip_subset(idx_arr: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        n = len(idx_arr)
        c16 = torch.empty((n, 2, EMBED_DIM), dtype=torch.float32)
        c4 = torch.empty((n, 4, 2, EMBED_DIM), dtype=torch.float32)
        offs16 = np.arange(16, dtype=np.int64)[None, :]
        sub4 = np.array([0, 5, 10, 15], dtype=np.int64)[None, :]
        for s in range(0, n, 4096):
            e = min(s + 4096, n)
            si = idx_arr[s:e]
            eps = seg_ep_ids[si]
            st = anchor_steps[si].astype(np.int64)
            eo = frame_offs[eps]
            el = ep_lens[eps]
            idx16 = st[:, None] + offs16
            pad = idx16 >= el[:, None]
            safe16 = np.minimum(idx16, np.maximum(el[:, None] - 1, 0))
            f16 = torch.from_numpy(frame_feats[eo[:, None] + safe16]).float()
            vm = torch.from_numpy(~pad).float()[:, :, None, None]
            c16[s:e] = (f16 * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
            idx4 = st[:, None] + sub4
            safe4 = np.minimum(idx4, np.maximum(el[:, None] - 1, 0))
            c4[s:e] = torch.from_numpy(frame_feats[eo[:, None] + safe4]).float()
        return c16, c4

    zm_c16 = torch.load(E24_C_TABLES_DIR / "v100_seg_bank_clip_16f_mean_fp16.pt", map_location="cpu", weights_only=False)["z_mean"].float().unsqueeze(0)
    zm_c4 = torch.load(E24_C_TABLES_DIR / "v100_seg_bank_clip_4f_fp16.pt", map_location="cpu", weights_only=False)["z_mean"].float().unsqueeze(0)
    q_c16_r, q_c4_r = _compute_clip_subset(q_global)
    c_c16_r, c_c4_r = _compute_clip_subset(uniq_cands)
    q_c16 = F.normalize((q_c16_r - zm_c16).reshape(nq, -1), dim=-1).to(device)
    c_c16 = F.normalize((c_c16_r - zm_c16).reshape(len(uniq_cands), -1), dim=-1).to(device)
    q_c4 = F.normalize((q_c4_r - zm_c4).reshape(nq, -1), dim=-1).to(device)
    c_c4 = F.normalize((c_c4_r - zm_c4).reshape(len(uniq_cands), -1), dim=-1).to(device)

    # Reuse Q/K embeddings on uncentered z_op
    q_proj, k_proj = reuse_bundle["q_proj"], reuse_bundle["k_proj"]
    q_rq, q_rk = compute_reuse_qk_embeddings(g2_mem_b, q_global, q_proj, k_proj, device=device)
    c_rq, c_rk = compute_reuse_qk_embeddings(g2_mem_b, uniq_cands, q_proj, k_proj, device=device)
    q_rq, q_rk = q_rq.to(device, dtype=torch.float32), q_rk.to(device, dtype=torch.float32)
    c_rq, c_rk = c_rq.to(device, dtype=torch.float32), c_rk.to(device, dtype=torch.float32)

    q_v0u = seg_v0_unit[q_global].to(device, dtype=torch.float32)
    c_v0u = seg_v0_unit[uniq_cands].to(device, dtype=torch.float32)

    # Gather scores `(nq, m_shared)` on GPU cleanly
    cand_inv_gpu = torch.from_numpy(cand_inv).to(device)

    def _pair_dots(qm: torch.Tensor, cm: torch.Tensor) -> np.ndarray:
        out = np.empty((nq, m_shared), dtype=np.float32)
        for s in range(0, nq, 256):
            e = min(s + 256, nq)
            c_g = cm[cand_inv_gpu[s:e]]  # (B, M, D)
            out[s:e] = torch.einsum("bd,bmd->bm", qm[s:e], c_g).cpu().numpy()
        return out

    scores_map: Dict[str, np.ndarray] = {
        "g2_full_cos": _pair_dots(q_g2f, c_g2f),
        "g2_zop_cos": _pair_dots(q_g2op, c_g2op),
        "g2_zres_cos": _pair_dots(q_g2res, c_g2res),
        "noreuse_zop_cos": _pair_dots(q_nrop, c_nrop),
        "noreuse_full_cos": _pair_dots(q_nrf, c_nrf),
        "e19_reuse_qk": _pair_dots(q_rq, c_rk),
        "e19_reuse_kq_rev": _pair_dots(q_rk, c_rq),
        "e19_reuse_qq": _pair_dots(q_rq, c_rq),
        "e19_reuse_kk": _pair_dots(q_rk, c_rk),
        "clip_16f_cos": _pair_dots(q_c16, c_c16),
        "clip_4f_cos": _pair_dots(q_c4, c_c4),
    }
    scores_map["e19_reuse_qk_sym"] = 0.5 * (scores_map["e19_reuse_qk"] + scores_map["e19_reuse_kq_rev"])
    seg_v0_mat = _pair_dots(q_v0u, c_v0u)

    # Actual transfer errors for all `(nq, m_shared)` pairs
    qa10_s = a10_seg[q_global]
    qa7_s = a7_seg[q_global]
    qphi_s = phi_seg[q_global]
    mae10_mat = np.empty((nq, m_shared), dtype=np.float32)
    nmae7_mat = np.empty((nq, m_shared), dtype=np.float32)
    dact_mat = np.empty((nq, m_shared), dtype=np.float32)
    for s in range(0, nq, 128):
        e = min(s + 128, nq)
        cm = cand_mat[s:e]
        ra10_b = a10_seg[cm]
        ra7_b = a7_seg[cm]
        rphi_b = phi_seg[cm]
        mae10_mat[s:e] = np.abs(ra10_b - qa10_s[s:e, None, :, :]).mean(axis=(2, 3))
        nmae7_mat[s:e], _, _, _, _ = _compute_norm_mae7(qa7_s[s:e], ra7_b, stats)
        dact_mat[s:e] = np.linalg.norm(rphi_b - qphi_s[s:e, None, :], axis=-1)
    scores_map["oracle_action"] = -dact_mat

    # Frozen E19 Predictor Cross-Demo Prediction Error on ALL `(nq, m_shared)` = 512,000 pairs!
    fp: ConditionalStateChangePredictor = reuse_bundle["forward_pred"]
    pred_err_mat = np.empty((nq, m_shared), dtype=np.float32)
    q_v0_sub = val_v0[q_local_idx]
    q_dv_sub = val_dv[q_local_idx]
    q_sv_sub = val_sv[q_local_idx]
    q_self_sub = val_self_mse[q_local_idx]

    c_zop_gpu = g2_mem_b[uniq_cands, :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(len(uniq_cands), -1)
    for i in range(0, nq, 32):
        j_end = min(i + 32, nq)
        b_sz = j_end - i
        v0_rep = q_v0_sub[i:j_end].to(device=device, dtype=torch.float32)[:, None, :, :].expand(b_sz, m_shared, 2, EMBED_DIM).reshape(b_sz * m_shared, 2, EMBED_DIM)
        dv_rep = q_dv_sub[i:j_end].to(device=device, dtype=torch.float32)[:, None, :, :, :].expand(b_sz, m_shared, 4, 2, EMBED_DIM).reshape(b_sz * m_shared, 4, 2, EMBED_DIM)
        sv_rep = q_sv_sub[i:j_end].to(device=device, dtype=torch.float32)[:, None, :].expand(b_sz, m_shared, 4).reshape(b_sz * m_shared, 4)
        z_rep = c_zop_gpu[cand_inv_gpu[i:j_end].reshape(-1)]
        # Process in chunks of 4096
        mses = np.empty(b_sz * m_shared, dtype=np.float32)
        for cs in range(0, b_sz * m_shared, 4096):
            ce = min(cs + 4096, b_sz * m_shared)
            pdv, _ = fp(v0_rep[cs:ce], z_rep[cs:ce])
            sq = (pdv - dv_rep[cs:ce]).square().mean(dim=(2, 3))
            mses[cs:ce] = ((sq * sv_rep[cs:ce]).sum(dim=1) / sv_rep[cs:ce].sum(dim=1).clamp_min(1.0)).cpu().numpy()
        pred_err_mat[i:j_end] = mses.reshape(b_sz, m_shared)
    excess_err_mat = pred_err_mat - q_self_sub[:, None]

    # Compute Within-Query Spearman across (1) Full M=256, (2) Hard Top-Pool only, (3) Cross-Scene only
    q_eps_s = seg_ep_ids[q_global]
    c_eps_m = seg_ep_ids[cand_mat]
    xscene_mask = (
        (ep_layouts[c_eps_m] != ep_layouts[q_eps_s][:, None])
        & (ep_tasks[c_eps_m] != ep_tasks[q_eps_s][:, None])
        & (seg_v0_mat < 0.85)
    )
    min_hard = int(hard_counts.min())

    spearman_res: Dict[str, Any] = {
        "n_queries": int(nq),
        "m_shared_candidates": int(m_shared),
        "hard_pool_mean_size": round(float(hard_counts.mean()), 1),
        "hard_pool_min_size": int(min_hard),
        "cross_scene_mean_candidates": round(float(xscene_mask.sum(axis=1).mean()), 1),
        "methods": {},
        "paired_bootstrap": {},
    }

    per_q_spearman_store: Dict[str, Dict[str, np.ndarray]] = {}
    for mk, sc_m in scores_map.items():
        # Full M=256 (vectorized)
        rho_mae = _rowwise_spearman(sc_m, -mae10_mat)
        rho_nmae = _rowwise_spearman(sc_m, -nmae7_mat)
        rho_dact = _rowwise_spearman(sc_m, -dact_mat)
        rho_pred = _rowwise_spearman(sc_m, -pred_err_mat)
        rho_part_dact = _rowwise_partial_spearman(sc_m, -dact_mat, seg_v0_mat)
        rho_part_pred = _rowwise_partial_spearman(sc_m, -pred_err_mat, seg_v0_mat)

        # Hard plausible pool only (per query variable length hard_counts[i])
        h_dact = np.empty(nq, dtype=np.float64)
        h_mae = np.empty(nq, dtype=np.float64)
        h_pred = np.empty(nq, dtype=np.float64)
        xs_dact = np.empty(nq, dtype=np.float64)
        xs_pred = np.empty(nq, dtype=np.float64)
        for i in range(nq):
            hc = int(hard_counts[i])
            h_dact[i] = _spearman_1d(sc_m[i, :hc], -dact_mat[i, :hc])
            h_mae[i] = _spearman_1d(sc_m[i, :hc], -mae10_mat[i, :hc])
            h_pred[i] = _spearman_1d(sc_m[i, :hc], -pred_err_mat[i, :hc])
            xm = xscene_mask[i]
            if int(xm.sum()) >= 10:
                xs_dact[i] = _spearman_1d(sc_m[i, xm], -dact_mat[i, xm])
                xs_pred[i] = _spearman_1d(sc_m[i, xm], -pred_err_mat[i, xm])
            else:
                xs_dact[i] = float("nan")
                xs_pred[i] = float("nan")

        per_q_spearman_store[mk] = {
            "full_dact": rho_dact,
            "full_pred": rho_pred,
            "hard_dact": h_dact,
            "hard_pred": h_pred,
            "partial_dact": rho_part_dact,
            "partial_pred": rho_part_pred,
        }
        spearman_res["methods"][mk] = {
            "display_name": METHOD_DISPLAY_NAMES.get(mk, mk),
            "full_m256": {
                "rho_neg_mae10": round(float(np.nanmean(rho_mae)), 4),
                "rho_neg_norm_mae7": round(float(np.nanmean(rho_nmae)), 4),
                "rho_neg_d_act": round(float(np.nanmean(rho_dact)), 4),
                "rho_neg_pred_mse": round(float(np.nanmean(rho_pred)), 4),
                "partial_rho_neg_d_act_given_v0": round(float(np.nanmean(rho_part_dact)), 4),
                "partial_rho_neg_pred_mse_given_v0": round(float(np.nanmean(rho_part_pred)), 4),
            },
            "hard_top_pool": {
                "rho_neg_mae10": round(float(np.nanmean(h_mae)), 4),
                "rho_neg_d_act": round(float(np.nanmean(h_dact)), 4),
                "rho_neg_pred_mse": round(float(np.nanmean(h_pred)), 4),
            },
            "cross_scene_pool": {
                "rho_neg_d_act": round(float(np.nanmean(xs_dact)), 4),
                "rho_neg_pred_mse": round(float(np.nanmean(xs_pred)), 4),
            },
        }

    for pair_name, a_k, b_k in (
        ("g2_zop_vs_g2_full", "g2_full_cos", "g2_zop_cos"),
        ("reuse_qk_vs_g2_zop", "g2_zop_cos", "e19_reuse_qk"),
        ("reuse_qk_vs_g2_full", "g2_full_cos", "e19_reuse_qk"),
        ("g2_zop_vs_noreuse_zop", "noreuse_zop_cos", "g2_zop_cos"),
        ("reuse_qk_vs_reuse_kq_rev", "e19_reuse_kq_rev", "e19_reuse_qk"),
        ("reuse_qk_sym_vs_reuse_qk", "e19_reuse_qk", "e19_reuse_qk_sym"),
        ("g2_zop_vs_clip16f", "clip_16f_cos", "g2_zop_cos"),
    ):
        spearman_res["paired_bootstrap"][pair_name] = {
            metric_k: _paired_bootstrap_diff(
                per_q_spearman_store[a_k][metric_k],
                per_q_spearman_store[b_k][metric_k],
                n_boot=2000,
                seed=25100,
            )
            for metric_k in ("full_dact", "full_pred", "hard_dact", "hard_pred", "partial_dact", "partial_pred")
        }

    # ------------------------------------------------------------------
    # PART B: Directional Compatibility (A <- B vs B <- A)
    # ------------------------------------------------------------------
    # Take first `m_dir` candidates per query (mix of retrieved top candidates + random)
    # Build exact bidirectional targets for ALL `uniq_dir_cands` so we can evaluate BOTH
    # PredErr(A <- B) and PredErr(B <- A)!
    dir_cand_mat = cand_mat[:, :m_dir]  # (nq, m_dir)
    uniq_dir_cands, dir_inv = np.unique(dir_cand_mat, return_inverse=True)
    dir_inv = dir_inv.reshape(nq, m_dir)

    b_v0, b_dv, b_sv = _gather_clip_targets_for_segments(
        uniq_dir_cands,
        frame_feats=frame_feats,
        frame_offs=frame_offs,
        ep_lens=ep_lens,
        seg_ep_ids=seg_ep_ids,
        anchor_steps=anchor_steps,
        device=device,
    )
    b_zop_all = g2_mem_b[uniq_dir_cands, :, :OP_DIM]
    b_self_mse = _eval_forward_pred_mse_per_pair(fp, b_v0, b_dv, b_sv, b_zop_all, device=device)

    # Evaluate reverse direction PredErr(B <- A) = F_psi(v0_B, z_op_A) vs dv_B
    q_zop_gpu = g2_mem_b[q_global, :, :OP_DIM].to(device=device, dtype=torch.float32).reshape(nq, -1)
    b_v0_gpu = b_v0.to(device=device, dtype=torch.float32)
    b_dv_gpu = b_dv.to(device=device, dtype=torch.float32)
    b_sv_gpu = b_sv.to(device=device, dtype=torch.float32)
    dir_inv_gpu = torch.from_numpy(dir_inv).to(device)

    pred_b_from_a = np.empty((nq, m_dir), dtype=np.float32)
    for i in range(0, nq, 64):
        j_end = min(i + 64, nq)
        b_sz = j_end - i
        idx_flat = dir_inv_gpu[i:j_end].reshape(-1)
        z_a_rep = q_zop_gpu[i:j_end, None, :].expand(b_sz, m_dir, -1).reshape(b_sz * m_dir, -1)
        mses = np.empty(b_sz * m_dir, dtype=np.float32)
        for cs in range(0, b_sz * m_dir, 4096):
            ce = min(cs + 4096, b_sz * m_dir)
            ii = idx_flat[cs:ce]
            pdv, _ = fp(b_v0_gpu[ii], z_a_rep[cs:ce])
            sq = (pdv - b_dv_gpu[ii]).square().mean(dim=(2, 3))
            mses[cs:ce] = ((sq * b_sv_gpu[ii]).sum(dim=1) / b_sv_gpu[ii].sum(dim=1).clamp_min(1.0)).cpu().numpy()
        pred_b_from_a[i:j_end] = mses.reshape(b_sz, m_dir)

    pred_a_from_b = pred_err_mat[:, :m_dir]
    exc_a_from_b = excess_err_mat[:, :m_dir]
    exc_b_from_a = pred_b_from_a - b_self_mse[dir_inv]

    s_ab = scores_map["e19_reuse_qk"][:, :m_dir]       # q_A . k_B  (A <- B)
    s_ba = scores_map["e19_reuse_kq_rev"][:, :m_dir]   # q_B . k_A  (B <- A)
    s_sym = 0.5 * (s_ab + s_ba)
    delta_s = s_ab - s_ba  # positive => Reuse prefers A<-B over B<-A
    delta_e_raw = pred_b_from_a - pred_a_from_b        # positive => A<-B actually has lower raw MSE
    delta_e_exc = exc_b_from_a - exc_a_from_b          # positive => A<-B actually has lower excess MSE

    # Marginal node-bias vs pairwise interaction decomposition:
    # Estimate global b_q(x) = E_y[q_x . k_y] and b_k(x) = E_y[q_y . k_x] using 16,384 V100 reference clips!
    ref_idx = train_segs[rng.choice(len(train_segs), size=16384, replace=False)]
    ref_q, ref_k = compute_reuse_qk_embeddings(g2_mem_b, ref_idx, q_proj, k_proj, device=device)
    mean_ref_k = ref_k.float().mean(dim=0).to(device)
    mean_ref_q = ref_q.float().mean(dim=0).to(device)

    bq_a = (q_rq @ mean_ref_k).cpu().numpy()  # (nq,)
    bk_a = (q_rk @ mean_ref_q).cpu().numpy()  # (nq,)
    dir_cq, dir_ck = compute_reuse_qk_embeddings(g2_mem_b, uniq_dir_cands, q_proj, k_proj, device=device)
    bq_b_u = (dir_cq.to(device, dtype=torch.float32) @ mean_ref_k).cpu().numpy()
    bk_b_u = (dir_ck.to(device, dtype=torch.float32) @ mean_ref_q).cpu().numpy()

    # delta_s_marginal(A, B) = (bq(A) + bk(B)) - (bq(B) + bk(A)) = (bq(A) - bk(A)) - (bq(B) - bk(B))
    net_bias_a = bq_a - bk_a
    net_bias_b = bq_b_u - bk_b_u
    delta_s_marginal = net_bias_a[:, None] - net_bias_b[dir_inv]
    delta_s_pairwise = delta_s - delta_s_marginal

    # Flatten for global directional evaluation
    ds_f = delta_s.reshape(-1)
    dsm_f = delta_s_marginal.reshape(-1)
    dsp_f = delta_s_pairwise.reshape(-1)
    der_f = delta_e_raw.reshape(-1)
    dee_f = delta_e_exc.reshape(-1)
    ssym_f = s_sym.reshape(-1)
    v0_f = seg_v0_mat[:, :m_dir].reshape(-1)

    # R^2 of marginal bias explaining delta_s
    var_ds = float(np.var(ds_f))
    cov_m_ds = float(np.cov(dsm_f, ds_f)[0, 1])
    slope_m = cov_m_ds / max(float(np.var(dsm_f)), 1e-12)
    r2_marginal_lin = float((np.corrcoef(dsm_f, ds_f)[0, 1]) ** 2)
    r2_marginal_exact = float(1.0 - np.var(dsp_f) / max(var_ds, 1e-12))

    def _dir_slice_stats(mask: np.ndarray) -> Dict[str, Any]:
        n_m = int(mask.sum())
        if n_m < 20:
            return {"count": n_m}
        ds_m, dsm_m, dsp_m = ds_f[mask], dsm_f[mask], dsp_f[mask]
        der_m, dee_m = der_f[mask], dee_f[mask]
        q75 = np.quantile(np.abs(ds_m), 0.75)
        topq = np.abs(ds_m) >= q75
        return {
            "count": n_m,
            "abs_delta_s_mean": round(float(np.abs(ds_m).mean()), 5),
            "abs_delta_s_p90": round(float(np.quantile(np.abs(ds_m), 0.90)), 5),
            "corr_s_ab_vs_s_ba": round(float(np.corrcoef(s_ab.reshape(-1)[mask], s_ba.reshape(-1)[mask])[0, 1]), 4),
            "spearman_delta_s_vs_delta_err_raw": round(_spearman_1d(ds_m, der_m), 4),
            "spearman_delta_s_vs_delta_err_excess": round(_spearman_1d(ds_m, dee_m), 4),
            "spearman_marginal_vs_delta_err_excess": round(_spearman_1d(dsm_m, dee_m), 4),
            "spearman_pairwise_vs_delta_err_excess": round(_spearman_1d(dsp_m, dee_m), 4),
            "sign_acc_all_raw_pct": round(100.0 * float(np.mean((ds_m > 0) == (der_m > 0))), 2),
            "sign_acc_all_excess_pct": round(100.0 * float(np.mean((ds_m > 0) == (dee_m > 0))), 2),
            "sign_acc_top25_abs_ds_raw_pct": round(100.0 * float(np.mean((ds_m[topq] > 0) == (der_m[topq] > 0))), 2),
            "sign_acc_top25_abs_ds_excess_pct": round(100.0 * float(np.mean((ds_m[topq] > 0) == (dee_m[topq] > 0))), 2),
            "mean_excess_err_a_from_b": round(float(exc_a_from_b.reshape(-1)[mask].mean()), 6),
            "mean_excess_err_b_from_a": round(float(exc_b_from_a.reshape(-1)[mask].mean()), 6),
        }

    # Val-to-Val mutual Top-1 / Top-8 reciprocity comparison (on 2,000 Val queries among themselves)
    val2000_ep = torch.from_numpy(seg_ep_ids[q_global]).to(device)
    same_ep_2k = val2000_ep[:, None] == val2000_ep[None, :]
    reciprocity = {}
    for rname, qm, km in (
        ("e19_reuse_qk", q_rq, q_rk),
        ("e19_reuse_qk_sym", q_rq, q_rk),
        ("g2_zop_cos", q_g2op, q_g2op),
        ("g2_full_cos", q_g2f, q_g2f),
        ("noreuse_zop_cos", q_nrop, q_nrop),
    ):
        sim2k = qm @ km.T
        if rname == "e19_reuse_qk_sym":
            sim2k = 0.5 * (sim2k + sim2k.T)
        sim2k.masked_fill_(same_ep_2k, -1e9)
        top8_i = torch.topk(sim2k, k=8, dim=1).indices.cpu().numpy()
        top1_i = top8_i[:, 0]
        mut1 = float(np.mean(top1_i[top1_i] == np.arange(nq)))
        mut1_in_8 = float(np.mean([i in top8_i[top1_i[i]] for i in range(nq)]))
        # Also compare top1 score forward vs reverse
        s_fwd = sim2k[torch.arange(nq, device=device), torch.from_numpy(top1_i).to(device)].cpu().numpy()
        s_rev = sim2k[torch.from_numpy(top1_i).to(device), torch.arange(nq, device=device)].cpu().numpy()
        reciprocity[rname] = {
            "mutual_top1_pct": round(100.0 * mut1, 2),
            "top1_in_reverse_top8_pct": round(100.0 * mut1_in_8, 2),
            "top1_fwd_score_mean": round(float(s_fwd.mean()), 4),
            "top1_rev_score_mean": round(float(s_rev.mean()), 4),
            "top1_abs_asymmetry_mean": round(float(np.abs(s_fwd - s_rev).mean()), 5),
        }

    # Also check ALL 2,000 Top-1 retrieved pairs of `e19_reuse_qk` specifically (A = Val query, B = Top-1 V100 donor)
    t1_mask = np.zeros((nq, m_dir), dtype=bool)
    # Locate each query's exact e19_reuse_qk Top-1 inside cand_mat[:, :m_dir]
    t1_qk_g = tables_val_ret8["e19_reuse_qk"][q_local_idx, 0]
    for i in range(nq):
        hits = np.flatnonzero(dir_cand_mat[i] == t1_qk_g[i])
        if len(hits) > 0:
            t1_mask[i, hits[0]] = True

    directional_res = {
        "n_ordered_pairs": int(nq * m_dir),
        "marginal_bias_decomposition": {
            "var_delta_s": round(var_ds, 6),
            "r2_marginal_linear": round(r2_marginal_lin, 4),
            "r2_marginal_exact_additive": round(r2_marginal_exact, 4),
            "marginal_slope": round(slope_m, 4),
            "corr_net_bias_with_self_pred_mse": round(_spearman_1d(net_bias_a, q_self_sub), 4),
            "corr_bq_with_self_pred_mse": round(_spearman_1d(bq_a, q_self_sub), 4),
            "corr_bk_with_self_pred_mse": round(_spearman_1d(bk_a, q_self_sub), 4),
        },
        "slices": {
            "all_pairs": _dir_slice_stats(np.ones(nq * m_dir, dtype=bool)),
            "high_compat_s_sym_ge_070": _dir_slice_stats(ssym_f >= 0.70),
            "cross_scene_v0_lt_085": _dir_slice_stats(v0_f < 0.85),
            "e19_reuse_qk_top1_pairs": _dir_slice_stats(t1_mask.reshape(-1)),
        },
        "val2000_mutual_reciprocity": reciprocity,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }

    return spearman_res, directional_res


@torch.inference_mode()
def run_latent_geometry_audit(
    *,
    ctx: Dict[str, Any],
    g2_mem_b: torch.Tensor,
    nr_mem_b: torch.Tensor,
    seg_v0_unit: torch.Tensor,
    phi_seg: np.ndarray,
    grip_phase: np.ndarray,
    stats: ActionReusabilityStats,
    reuse_bundle: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Audit whether Cross-Demo Reuse alters latent geometry (G2 Full vs G2-NoReuse)."""
    rng = np.random.default_rng(25202)
    val_segs = ctx["val_global_seg_idx"]
    train_segs = ctx["train_global_seg_idx"]
    seg_ep_ids = ctx["seg_ep_ids"]
    ep_layouts = ctx["ep_layouts"]

    # 1. Effective rank on 10,000 Val segments
    sel10k = val_segs[np.sort(rng.choice(len(val_segs), size=min(10000, len(val_segs)), replace=False))]
    g2_10k = g2_mem_b[sel10k].float()
    nr_10k = nr_mem_b[sel10k].float()
    q_10k, k_10k = compute_reuse_qk_embeddings(
        g2_mem_b, sel10k, reuse_bundle["q_proj"], reuse_bundle["k_proj"], device=device
    )

    eranks = {
        "g2_full_3072d": round(_compute_effective_rank(g2_10k.reshape(len(sel10k), -1)), 2),
        "g2_zop_1536d": round(_compute_effective_rank(g2_10k[:, :, :OP_DIM].reshape(len(sel10k), -1)), 2),
        "g2_zres_1536d": round(_compute_effective_rank(g2_10k[:, :, OP_DIM:].reshape(len(sel10k), -1)), 2),
        "g2_reuse_q_256d": round(_compute_effective_rank(q_10k.float()), 2),
        "g2_reuse_k_256d": round(_compute_effective_rank(k_10k.float()), 2),
        "noreuse_full_3072d": round(_compute_effective_rank(nr_10k.reshape(len(sel10k), -1)), 2),
        "noreuse_zop_1536d": round(_compute_effective_rank(nr_10k[:, :, :OP_DIM].reshape(len(sel10k), -1)), 2),
        "noreuse_zres_1536d": round(_compute_effective_rank(nr_10k[:, :, OP_DIM:].reshape(len(sel10k), -1)), 2),
    }

    # 2. Pairwise geometry on 2,000 Val segments (off-diagonal cross-episode pairs)
    sel2k = val_segs[np.sort(rng.choice(len(val_segs), size=2000, replace=False))]
    n2 = len(sel2k)
    eps2k = seg_ep_ids[sel2k]
    lays2k = ep_layouts[eps2k]
    gp2k = grip_phase[sel2k]
    off_mask = (eps2k[:, None] != eps2k[None, :]) & (np.triu(np.ones((n2, n2), dtype=bool), k=1))
    # Subsample 200,000 pairs deterministically
    ii, jj = np.nonzero(off_mask)
    sub_p = rng.choice(len(ii), size=min(200000, len(ii)), replace=False)
    ii, jj = ii[sub_p], jj[sub_p]

    phi2k = torch.from_numpy(phi_seg[sel2k]).to(device)
    dact_p = torch.linalg.norm(phi2k[ii] - phi2k[jj], dim=-1).cpu().numpy()
    v0_2k = seg_v0_unit[sel2k].to(device, dtype=torch.float32)
    v0_p = (v0_2k[ii] * v0_2k[jj]).sum(dim=-1).cpu().numpy()

    same_beh = (dact_p <= stats.seg_good_d_act) & (gp2k[ii] == gp2k[jj])
    diff_beh = dact_p >= 1.0
    xscene = (lays2k[ii] != lays2k[jj]) & (v0_p < 0.80)
    sscene = v0_p >= 0.90

    m_xscene_same_beh = xscene & same_beh
    m_sscene_diff_beh = sscene & diff_beh

    def _pair_sim_centered(feat_t: torch.Tensor) -> np.ndarray:
        zm = feat_t[train_segs].float().mean(dim=0, keepdim=True)
        u = F.normalize((feat_t[sel2k].float() - zm).reshape(n2, -1), dim=-1).to(device)
        return (u[ii] * u[jj]).sum(dim=-1).cpu().numpy()

    q2k, k2k = compute_reuse_qk_embeddings(g2_mem_b, sel2k, reuse_bundle["q_proj"], reuse_bundle["k_proj"], device=device)
    q2k_g, k2k_g = q2k.to(device, dtype=torch.float32), k2k.to(device, dtype=torch.float32)

    rep_sims = {
        "g2_full_cos": _pair_sim_centered(g2_mem_b),
        "g2_zop_cos": _pair_sim_centered(g2_mem_b[:, :, :OP_DIM]),
        "g2_zres_cos": _pair_sim_centered(g2_mem_b[:, :, OP_DIM:]),
        "e19_reuse_qk": (q2k_g[ii] * k2k_g[jj]).sum(dim=-1).cpu().numpy(),
        "e19_reuse_qk_sym": 0.5 * ((q2k_g[ii] * k2k_g[jj]).sum(dim=-1) + (k2k_g[ii] * q2k_g[jj]).sum(dim=-1)).cpu().numpy(),
        "noreuse_full_cos": _pair_sim_centered(nr_mem_b),
        "noreuse_zop_cos": _pair_sim_centered(nr_mem_b[:, :, :OP_DIM]),
        "noreuse_zres_cos": _pair_sim_centered(nr_mem_b[:, :, OP_DIM:]),
    }

    pairwise_geom: Dict[str, Any] = {}
    for rk, sv in rep_sims.items():
        s_xs_sb = sv[m_xscene_same_beh]
        s_ss_db = sv[m_sscene_diff_beh]
        pooled_sd = math.sqrt(0.5 * (float(np.var(s_xs_sb)) + float(np.var(s_ss_db)))) if (len(s_xs_sb) > 5 and len(s_ss_db) > 5) else 1.0
        cohen_d = (float(s_xs_sb.mean()) - float(s_ss_db.mean())) / max(pooled_sd, 1e-8)
        pairwise_geom[rk] = {
            "global_spearman_neg_d_act": round(_spearman_1d(sv, -dact_p), 4),
            "partial_spearman_neg_d_act_given_v0": round(_partial_spearman_1d(sv, -dact_p, v0_p), 4),
            "spearman_with_scene_v0": round(_spearman_1d(sv, v0_p), 4),
            "xscene_same_beh_sim_mean": round(float(s_xs_sb.mean()), 4) if len(s_xs_sb) else float("nan"),
            "sscene_diff_beh_sim_mean": round(float(s_ss_db.mean()), 4) if len(s_ss_db) else float("nan"),
            "behavior_over_scene_margin": round(float(s_xs_sb.mean() - s_ss_db.mean()), 4) if (len(s_xs_sb) and len(s_ss_db)) else float("nan"),
            "behavior_over_scene_cohen_d": round(cohen_d, 4),
        }

    return {
        "effective_ranks_10k_val": eranks,
        "pairwise_geometry_200k_val_pairs": {
            "n_xscene_same_beh_pairs": int(m_xscene_same_beh.sum()),
            "n_sscene_diff_beh_pairs": int(m_sscene_diff_beh.sum()),
            "representations": pairwise_geom,
        },
    }


@torch.inference_mode()
def run_frozen_b1_policy_counterfactual_val(
    *,
    device: torch.device,
    method_keys: Tuple[str, ...],
) -> Dict[str, Any]:
    """Zero-training readout: plug each E25 retrieval table into frozen E24 B1 policy on Val DDIM."""
    from e24.phase_b_server import load_phase_b_policy_from_ckpt
    from e24.train_phase_b import E24PhaseBTransferBank, evaluate_phase_b_validation

    b1_ckpt = E24_PHASE_B_DIR / "policies" / "B1_local_beh_aug" / "seed42" / "best.pt"
    if not b1_ckpt.is_file():
        return {"status": "MISSING_B1_CKPT"}

    policy, encoder, _ = load_phase_b_policy_from_ckpt(b1_ckpt, device=device)
    policy.eval()

    bank = E24PhaseBTransferBank(
        encoder=encoder,
        donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
        clip_table_path=E24_PHASE_B_DIR / "tables" / "b1_local_beh_aug_top8.pt",
        device=device,
        use_bf16=True,
    )
    total_mem_rows = int(bank.mem_b.shape[0])

    out: Dict[str, Any] = {}
    for mk in method_keys:
        tbl = torch.load(E25_TABLES_DIR / f"{mk}_top8.pt", map_location="cpu", weights_only=False)
        lookup = np.zeros((total_mem_rows, int(tbl["local_top_k"])), dtype=np.int64)
        for ep, arr in tbl["ep_seg_map"].items():
            lo = int(bank.mem_offsets_np[ep])
            ln = int(bank.mem_lengths_np[ep])
            lookup[lo : lo + ln] = arr.astype(np.int64)
        bank.aug_seg_lookup = torch.from_numpy(lookup).to(device)
        m = evaluate_phase_b_validation(policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=12345)
        out[mk] = {
            "display_name": METHOD_DISPLAY_NAMES[mk],
            "cross_mse10": round(float(m["ddim"]["cross"]["action10_mse"]), 6),
            "cross_grip_acc_pct": round(100.0 * float(m["ddim"]["cross"]["grip_sign_acc"]), 2),
            "wrong_demo_ratio": round(float(m["wrong_demo_ratio"]), 3),
            "no_demo_ratio": round(float(m["no_demo_ratio"]), 3),
            "aug_attn_mass_pct": round(100.0 * float(m["losses"]["aug_attn_mass"]), 2),
        }
        print(
            f"[E25 Frozen-B1 Val] {mk:<20s} | cross_mse10={out[mk]['cross_mse10']:.6f} "
            f"| aug_w={out[mk]['aug_attn_mass_pct']:.2f}%",
            flush=True,
        )
    del policy, encoder, bank
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def run_phase_b_diagnostics(device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    """Execute complete Phase B offline diagnostics and persist JSON + CSV summaries."""
    t0 = time.monotonic()
    E25_PHASE_B_DIR.mkdir(parents=True, exist_ok=True)

    ctx = load_shared_segment_context()
    val_eps = ctx["val_eps"]
    s5_eps = ctx["s5_eps"]
    val_segs = ctx["val_global_seg_idx"]

    stats, a10_seg, a7_seg, phi_seg = load_action_stats_and_all_actions(ctx)
    grip_phase = classify_gripper_phase(a7_seg[:, :, 6])

    g2_mem_b = torch.load(E23_CACHE_DIR / "e19_g2_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    nr_mem_b = torch.load(E23_CACHE_DIR / "g2_no_reuse_mem_b_fp16.pt", map_location="cpu", weights_only=False)["mem_b"]
    seg_v0 = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]
    seg_v0_unit = F.normalize(seg_v0.float().reshape(len(seg_v0), -1), dim=-1)

    reuse_bundle = load_e19_reuse_heads_and_predictor(G2_FULL_CKPT, device=device)
    fp: ConditionalStateChangePredictor = reuse_bundle["forward_pred"]

    # Gather exact ground-truth (v0, delta_v_seg, seg_valid) for ALL 23,390 Val segments
    t_v = time.monotonic()
    frame_feats = np.load(DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    frame_offs = np.load(DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
    ep_lens = ctx["ep_lengths"]
    val_v0, val_dv, val_sv = _gather_clip_targets_for_segments(
        val_segs,
        frame_feats=frame_feats,
        frame_offs=frame_offs,
        ep_lens=ep_lens,
        seg_ep_ids=ctx["seg_ep_ids"],
        anchor_steps=ctx["anchor_steps"],
        device=device,
    )
    # Reference baselines on Frozen E19 Predictor across all 23,390 Val segments
    val_zop_self = g2_mem_b[val_segs, :, :OP_DIM]
    val_self_mse = _eval_forward_pred_mse_per_pair(fp, val_v0, val_dv, val_sv, val_zop_self, device=device)
    val_zero_mse = _eval_forward_pred_mse_per_pair(
        fp, val_v0, val_dv, val_sv, torch.zeros_like(val_zop_self), device=device
    )
    val_dv_ms_per = (
        (val_dv.float().square().mean(dim=(2, 3)) * val_sv).sum(dim=1) / val_sv.sum(dim=1).clamp_min(1.0)
    ).numpy()
    val_dv_ms_mean = float(val_dv_ms_per.mean())
    print(
        f"[E25 Phase B] Precomputed Val E19 predictor targets ({len(val_segs):,} segs) in {time.monotonic()-t_v:.1f}s | "
        f"dv_ms={val_dv_ms_mean:.5f}, self_mse={val_self_mse.mean():.5f} (R2={1-val_self_mse.mean()/val_dv_ms_mean:.4f}), "
        f"zero_mse={val_zero_mse.mean():.5f}",
        flush=True,
    )

    # Evaluate every Phase A method on Val (primary) and S5 (secondary train-pool check)
    val_summaries: Dict[str, Any] = {}
    s5_summaries: Dict[str, Any] = {}
    val_per_seg: Dict[str, Dict[str, np.ndarray]] = {}
    tables_val_ret8: Dict[str, np.ndarray] = {}

    for mk in ALL_METHOD_KEYS:
        tbl = torch.load(E25_TABLES_DIR / f"{mk}_top8.pt", map_location="cpu", weights_only=False)
        v_sum, v_ps = _evaluate_split_table_metrics(
            method_key=mk,
            ep_seg_map=tbl["ep_seg_map"],
            ep_score_map=tbl["ep_score_map"],
            eval_eps=val_eps,
            ctx=ctx,
            a10_seg=a10_seg,
            a7_seg=a7_seg,
            phi_seg=phi_seg,
            grip_phase=grip_phase,
            seg_v0_unit=seg_v0_unit,
            stats=stats,
            fp=fp,
            val_v0=val_v0,
            val_dv=val_dv,
            val_sv=val_sv,
            val_self_mse=val_self_mse,
            val_dv_ms_mean=val_dv_ms_mean,
            g2_mem_b=g2_mem_b,
            device=device,
        )
        val_summaries[mk] = v_sum
        val_per_seg[mk] = v_ps
        # Store Val Top-8 array for shared-pool Spearman & overlap checks
        tables_val_ret8[mk] = np.concatenate([tbl["ep_seg_map"][int(ep)] for ep in val_eps.tolist()], axis=0).astype(
            np.int64
        )

        # Also evaluate S5 split (for core methods + key controls)
        if mk in CORE_METHOD_KEYS or mk in ("noreuse_full_cos", "e19_reuse_qk_sym", "e19_reuse_kq_rev", "clip_4f_cos"):
            s5_sum, _ = _evaluate_split_table_metrics(
                method_key=mk,
                ep_seg_map=tbl["ep_seg_map"],
                ep_score_map=tbl["ep_score_map"],
                eval_eps=s5_eps,
                ctx=ctx,
                a10_seg=a10_seg,
                a7_seg=a7_seg,
                phi_seg=phi_seg,
                grip_phase=grip_phase,
                seg_v0_unit=seg_v0_unit,
                stats=stats,
                device=device,
            )
            s5_summaries[mk] = s5_sum

        print(
            f"[E25 Phase B Val] {mk:<20s} | MAE10={v_sum['mae10_top1']:.5f} | NMAE7={v_sum['norm_mae7_top1']:.5f} "
            f"| D_act={v_sum['d_act_top1']:.4f} | GP={v_sum['same_grip_phase_top1_pct']:.1f}% "
            f"| G/R F1={v_sum['grasp_phase']['top1_f1_pct']:.1f}/{v_sum['release_phase']['top1_f1_pct']:.1f}% "
            f"| PredMSE={v_sum['e19_predictor']['pred_mse_top1']:.5f} (Exc={v_sum['e19_predictor']['excess_pred_mse_top1']:.5f})",
            flush=True,
        )

    # Pairwise Top-1 overlap matrix across key methods on Val
    overlap_keys = [
        "g2_full_cos",
        "g2_zop_cos",
        "e19_reuse_qk",
        "e19_reuse_kq_rev",
        "e19_reuse_qk_sym",
        "noreuse_zop_cos",
        "noreuse_full_cos",
        "clip_16f_cos",
        "oracle_action",
    ]
    top1_overlap_pct: Dict[str, Dict[str, float]] = {}
    for a in overlap_keys:
        top1_overlap_pct[a] = {}
        ra = val_per_seg[a]["ret1"]
        for b in overlap_keys:
            rb = val_per_seg[b]["ret1"]
            top1_overlap_pct[a][b] = round(100.0 * float(np.mean(ra == rb)), 2)

    # Paired Bootstrap 95% CIs on Val (all 23,390 queries)
    paired_contrasts_spec = [
        ("g2_zop_vs_g2_full", "g2_full_cos", "g2_zop_cos"),
        ("reuse_qk_vs_g2_zop", "g2_zop_cos", "e19_reuse_qk"),
        ("reuse_qk_vs_g2_full", "g2_full_cos", "e19_reuse_qk"),
        ("g2_zop_vs_noreuse_zop", "noreuse_zop_cos", "g2_zop_cos"),
        ("g2_full_vs_noreuse_full", "noreuse_full_cos", "g2_full_cos"),
        ("reuse_qk_vs_reuse_kq_rev", "e19_reuse_kq_rev", "e19_reuse_qk"),
        ("reuse_qk_sym_vs_reuse_qk", "e19_reuse_qk", "e19_reuse_qk_sym"),
        ("reuse_qk_vs_noreuse_zop", "noreuse_zop_cos", "e19_reuse_qk"),
        ("g2_zop_vs_clip16f", "clip_16f_cos", "g2_zop_cos"),
        ("reuse_qk_vs_clip16f", "clip_16f_cos", "e19_reuse_qk"),
        ("g2_zop_raw_vs_centered", "g2_zop_cos", "g2_zop_cos_raw"),
    ]
    paired_bootstrap_val: Dict[str, Any] = {}
    for cname, ak, bk in paired_contrasts_spec:
        paired_bootstrap_val[cname] = {
            m: _paired_bootstrap_diff(val_per_seg[ak][m], val_per_seg[bk][m], n_boot=2000, seed=25042)
            for m in (
                "mae10_top1",
                "norm_mae7_top1",
                "d_act_top1",
                "mae10_top8_mean",
                "norm_mae7_top8_mean",
                "pred_mse_top1",
                "pred_mse_top8_mean",
                "same_gp_top1",
                "compat_top1",
            )
        }

    print("[E25 Phase B] Running shared-candidate Spearman & Directional Compatibility diagnostics...", flush=True)
    spearman_res, directional_res = run_spearman_and_directional_diagnostics(
        ctx=ctx,
        g2_mem_b=g2_mem_b,
        nr_mem_b=nr_mem_b,
        clip_16f_mean=None,
        clip_4f=None,
        seg_v0_unit=seg_v0_unit,
        a10_seg=a10_seg,
        a7_seg=a7_seg,
        phi_seg=phi_seg,
        stats=stats,
        reuse_bundle=reuse_bundle,
        val_v0=val_v0,
        val_dv=val_dv,
        val_sv=val_sv,
        val_self_mse=val_self_mse,
        frame_feats=frame_feats,
        frame_offs=frame_offs,
        ep_lens=ep_lens,
        tables_val_ret8=tables_val_ret8,
        device=device,
    )

    print("[E25 Phase B] Running Latent Space Geometry Audit (G2 Full vs G2-NoReuse)...", flush=True)
    geom_res = run_latent_geometry_audit(
        ctx=ctx,
        g2_mem_b=g2_mem_b,
        nr_mem_b=nr_mem_b,
        seg_v0_unit=seg_v0_unit,
        phi_seg=phi_seg,
        grip_phase=grip_phase,
        stats=stats,
        reuse_bundle=reuse_bundle,
        device=device,
    )

    print("[E25 Phase B] Running Frozen E24-B1 Policy Counterfactual Val DDIM readout...", flush=True)
    frozen_b1_val = run_frozen_b1_policy_counterfactual_val(
        device=device,
        method_keys=(
            "g2_full_cos",
            "g2_zop_cos",
            "e19_reuse_qk",
            "e19_reuse_kq_rev",
            "e19_reuse_qk_sym",
            "noreuse_zop_cos",
            "noreuse_full_cos",
            "clip_16f_cos",
            "oracle_action",
            "random_v100",
        ),
    )

    full_results = {
        "experiment": "e25_phase_b",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "action_stats": stats.to_dict(),
        "e19_predictor_val_references": {
            "num_val_segments": int(len(val_segs)),
            "dv_gt_mean_square": round(val_dv_ms_mean, 6),
            "self_pred_mse": round(float(val_self_mse.mean()), 6),
            "self_pred_r2": round(float(1.0 - val_self_mse.mean() / max(val_dv_ms_mean, 1e-12)), 4),
            "zero_donor_mse": round(float(val_zero_mse.mean()), 6),
            "zero_donor_r2": round(float(1.0 - val_zero_mse.mean() / max(val_dv_ms_mean, 1e-12)), 4),
        },
        "val_retrieval_metrics": val_summaries,
        "s5_retrieval_metrics": s5_summaries,
        "val_top1_overlap_pct": top1_overlap_pct,
        "val_paired_bootstrap": paired_bootstrap_val,
        "within_query_spearman": spearman_res,
        "directional_compatibility": directional_res,
        "latent_geometry_audit": geom_res,
        "frozen_b1_policy_counterfactual_val": frozen_b1_val,
    }

    out_json = E25_PHASE_B_DIR / "phase_b_diagnostics.json"
    atomic_write_json(full_results, out_json)

    # Also write compact CSV summary table for Val
    import csv

    csv_path = E25_PHASE_B_DIR / "phase_b_val_summary.csv"
    cols = [
        "method_key",
        "display_name",
        "is_core",
        "mae10_top1",
        "mae10_top8_mean",
        "norm_mae7_top1",
        "norm_mae7_top8_mean",
        "d_act_top1",
        "d_act_top8_mean",
        "same_grip_phase_top1_pct",
        "grasp_f1_pct",
        "release_f1_pct",
        "compat_hit_at_1_pct",
        "compat_hit_at_8_pct",
        "pred_mse_top1",
        "pred_mse_top8_mean",
        "excess_pred_mse_top1",
        "pred_r2_top1",
        "gini_top1",
        "cross_layout_cross_task_top1_pct",
        "seg_v0_cos_top1_mean",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for mk in ALL_METHOD_KEYS:
            r = val_summaries[mk]
            w.writerow(
                {
                    "method_key": mk,
                    "display_name": r["display_name"],
                    "is_core": r["is_core"],
                    "mae10_top1": r["mae10_top1"],
                    "mae10_top8_mean": r["mae10_top8_mean"],
                    "norm_mae7_top1": r["norm_mae7_top1"],
                    "norm_mae7_top8_mean": r["norm_mae7_top8_mean"],
                    "d_act_top1": r["d_act_top1"],
                    "d_act_top8_mean": r["d_act_top8_mean"],
                    "same_grip_phase_top1_pct": r["same_grip_phase_top1_pct"],
                    "grasp_f1_pct": r["grasp_phase"]["top1_f1_pct"],
                    "release_f1_pct": r["release_phase"]["top1_f1_pct"],
                    "compat_hit_at_1_pct": r["compat_hit_at_1_pct"],
                    "compat_hit_at_8_pct": r["compat_hit_at_8_pct"],
                    "pred_mse_top1": r["e19_predictor"]["pred_mse_top1"],
                    "pred_mse_top8_mean": r["e19_predictor"]["pred_mse_top8_mean"],
                    "excess_pred_mse_top1": r["e19_predictor"]["excess_pred_mse_top1"],
                    "pred_r2_top1": r["e19_predictor"]["pred_r2_top1"],
                    "gini_top1": r["hubness"]["gini_top1"],
                    "cross_layout_cross_task_top1_pct": r["cross_layout_cross_task_top1_pct"],
                    "seg_v0_cos_top1_mean": r["seg_v0_cos_top1_mean"],
                }
            )
    print(f"[E25 Phase B] Saved {out_json} and {csv_path} ({full_results['elapsed_sec']}s)", flush=True)
    return full_results


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_phase_b_diagnostics(device=dev)
