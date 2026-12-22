#!/usr/bin/env python3
"""Phase 0C: Separability of Local Execution Differences vs Macro Reuse / Addressing Info.

Evaluates 6 representation views per candidate projection `P` (plus D10-A `full` & D3 baselines
and energy-matched controls `[z_ctx, em*(I-P)z_op]` & `[z_ctx, d3scale*z_op]`):
  `z_op`, `Pz_op`, `(I-P)z_op`, `z_ctx`, `[z_ctx, Pz_op]`, `[z_ctx, (I-P)z_op]`

0C.1 Local Execution Information:
  - D10 multi-scale difference decoding (Macro, Mid, Micro, descent_vz, decel_resid, mid_ee_disp_3d)
    strictly on Val-only across 4 regimes:
      (1) cross_task pairs, (2) same_task cross-trajectory pairs,
      (3) same_task + same_stage within-group residuals (ep-disjoint & cross-location holdout),
      (4) Fixed DINO Q1 nearest neighbors (NOT latent Q1).
  - Exact D6.1 fine-grained probes (All-8 R^2, BiB vz R^2, BiB XY MAE, RelMomRes, PairDiff)
    strictly on Combo Val (ep-disjoint & cross-location) PLUS read-only D6.1 Unseen-10 parity
    using frozen Val-only `P` (zero test-set fitting/selection).
  - Incremental residual gain of `Pz_op` given `z_ctx` and `(I-P)z_op`.

0C.2 Macro Behavior & Addressing Information:
  - D6.3 `Bal3 SwitchScore` (all & same), `NatAll Rel DS_SG`, `BiB Exact / SameBiB / OppBibSameGL`
    on both `val_only` and `all_heldout` slices, with exact cosine normalization + energy-matched controls.
  - Chain Val `SameBG Stage Margin`, `Cross-position Stage Retrieval (xPos)`, `xSc / xObj mAP`,
    `Stage F1` (both ep-disjoint & cross-scene layout holdout).
  - Combo Val `xTask mAP`, `Stage F1`, and `10-Loc Container AUROC` (`val_only` & `all_heldout`).

0C.3 5-Criteria Bidirectional Verification Summary.
"""

from __future__ import annotations

import collections
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from e29.eval_representation import compute_macro_f1
from exp_d.d2 import CTX_DIM, DEFAULT_SEED, OP_DIM
from exp_d.d2.eval_repr import (
    _r2,
    compute_retrieval_map_r1,
    extract_chain_val_kinematics,
    linear_cls_predict_gpu,
    ridge_cv_predict_gpu,
)
from exp_d.d4_4.stage_audit import fix_libero_kinematics
from exp_d.d6.eval_offline import compute_same_bg_margin_and_xpos
from exp_d.d6_1 import D61_GT_DIR
import exp_d.d6_1.diag1_encoder_probe as d61_p1
import exp_d.d6_3 as d63_pkg
import exp_d.d6_3.part1_cross_task_reuse as d63_p1
import exp_d.d6_3.part2_stage_switching as d63_p2
import exp_d.d6_3.routing_engine as d63_re
from exp_d.d7_a.eval_diagnostics import _dual_ridge_binary_cv_scores
from exp_d.d8_1.eval_diagnostics import encode_fixed16_clips_for_kinematics
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d10.multiscale_signals import compute_curr_fg_weights, pool_zop_views
from exp_d.d10.phase0_diag import (
    _quantile_buckets,
    fit_and_eval_bias_free_diff_probe,
    load_combo_val_dataset,
    load_frozen_local_encoder,
    sample_stratified_cross_ep_pairs,
)
from exp_d.d10_1 import (
    ALL_RANKS,
    D101_P0B_DIR,
    D101_P0C_DIR,
    MODELS,
    N_RAND_ORTH_SEEDS,
    PRIMARY_RANKS,
    ensure_dirs,
)


def _apply_proj_3d(z_op: torch.Tensor, V: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply orthogonal projection `V (384, r)` to `(..., 384)` tensor.

    mode in {'P', 'I_minus_P', 'I_minus_P_em'}:
      - 'P'            : (z @ V) @ V.T
      - 'I_minus_P'    : z - (z @ V) @ V.T
      - 'I_minus_P_em' : energy-matched `(I-P)z` rescaled by global RMS ratio so overall RMS matches `z`
    """
    pz = (z_op @ V) @ V.T
    if mode == "P":
        return pz
    ipz = z_op - pz
    if mode == "I_minus_P":
        return ipz
    if mode == "I_minus_P_em":
        rms_orig = z_op.square().mean().sqrt().clamp_min(1e-6)
        rms_ip = ipz.square().mean().sqrt().clamp_min(1e-6)
        return ipz * (rms_orig / rms_ip)
    raise ValueError(mode)


def _sample_same_task_cross_ep_pairs(
    indices: np.ndarray,
    ep_gid: np.ndarray,
    task_id: np.ndarray,
    n_pairs: int,
    seed: int = 10707,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample cross-trajectory pairs strictly within the SAME task (`task_i == task_j, ep_i != ep_j`)."""
    rng = np.random.default_rng(seed)
    by_t = collections.defaultdict(list)
    for idx in indices.tolist():
        by_t[int(task_id[idx])].append(idx)
    valid_t = [np.array(v, dtype=np.int64) for v in by_t.values() if len(np.unique(ep_gid[v])) >= 2]
    per_t = max(20, (n_pairs * 2) // max(len(valid_t), 1))
    ai, bi = [], []
    for arr in valid_t:
        a = rng.choice(arr, size=per_t, replace=True)
        b = rng.choice(arr, size=per_t, replace=True)
        ok = ep_gid[a] != ep_gid[b]
        ai.append(a[ok])
        bi.append(b[ok])
    fa = np.concatenate(ai)
    fb = np.concatenate(bi)
    # Deduplicate unordered pairs
    lo, hi = np.minimum(fa, fb), np.maximum(fa, fb)
    _, upos = np.unique(lo * 100000 + hi, return_index=True)
    fa, fb = fa[upos], fb[upos]
    if len(fa) > n_pairs:
        pick = rng.choice(len(fa), size=n_pairs, replace=False)
        fa, fb = fa[pick], fb[pick]
    flip = rng.random(len(fa)) < 0.5
    ia = np.where(flip, fb, fa)
    ib = np.where(flip, fa, fb)
    assert np.all((task_id[ia] == task_id[ib]) & (ep_gid[ia] != ep_gid[ib]))
    return ia.astype(np.int64), ib.astype(np.int64)


def _fast_ridge_single_point(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    ep_tr: np.ndarray,
    X_va: torch.Tensor,
    Y_va: torch.Tensor,
    alphas: Sequence[float] = (1e-1, 1.0, 1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4),
) -> Dict[str, Any]:
    """Fast GPU primal/dual Ridge regression with 3-fold episode-disjoint inner CV."""
    dev = X_tr.device
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    # Guard zero-variance dims (e.g., if P zeros out dimensions!)
    active = X_tr.std(dim=0) > 1e-6
    if not active.any():
        return {"r2": 0.0, "mae": float(np.abs(Y_va.cpu().numpy() - Y_va.mean(0).cpu().numpy()).mean())}
    # Standardize via global RMS (NOT per-dim!) when feature is projected into a low-rank subspace,
    # wait — per-dim standardization after P*z turns numerical noise in (I-P) directions into unit variance!
    # CRITICAL SUBSPACE HYGIENE: NEVER divide orthogonal-projected 384D coordinates by per-dim std!
    # Scale by global RMS of X_tr (isotropic scaling) so zero/null directions stay strictly zero!
    Xtr = X_tr - mu
    Xva = X_va - mu
    g_rms = Xtr.square().mean().sqrt().clamp_min(1e-5)
    Xtr = Xtr / g_rms
    Xva = Xva / g_rms

    Y_mu = Y_tr.mean(dim=0, keepdim=True)
    Y_sd = Y_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Ytr_n = (Y_tr - Y_mu) / Y_sd

    uniq_eps = np.unique(ep_tr)
    rng = np.random.default_rng(7722)
    perm = rng.permutation(uniq_eps)
    ep2f = {int(e): i % 3 for i, e in enumerate(perm)}
    fids = np.array([ep2f[int(e)] for e in ep_tr], dtype=np.int64)

    N, D = Xtr.shape
    use_primal = D <= N
    errs = {float(a): 0.0 for a in alphas}
    if use_primal:
        eye = torch.eye(D, device=dev, dtype=torch.float32)
        for f in range(3):
            vm = torch.from_numpy(fids == f).to(dev)
            tm = ~vm
            Xt, Yt, Xv, Yv = Xtr[tm], Ytr_n[tm], Xtr[vm], Ytr_n[vm]
            ev, U = torch.linalg.eigh(Xt.T @ Xt)
            ev = ev.clamp_min(0.0)
            UtXY = U.T @ (Xt.T @ Yt)
            XvU = Xv @ U
            for a in alphas:
                pr = XvU @ ((1.0 / (ev + float(a)))[:, None] * UtXY)
                errs[float(a)] += float((pr - Yv).square().mean().item())
        best_a = min(alphas, key=lambda a: errs[float(a)])
        W = torch.linalg.solve(Xtr.T @ Xtr + float(best_a) * eye, Xtr.T @ Ytr_n)
        pred = (Xva @ W) * Y_sd + Y_mu
    else:
        K = Xtr @ Xtr.T
        Kva = Xva @ Xtr.T
        for f in range(3):
            vm = torch.from_numpy(fids == f).to(dev)
            tm = ~vm
            ev, U = torch.linalg.eigh(K[tm][:, tm])
            ev = ev.clamp_min(0.0)
            UtY = U.T @ Ytr_n[tm]
            KV = K[vm][:, tm] @ U
            for a in alphas:
                pr = KV @ ((1.0 / (ev + float(a)))[:, None] * UtY)
                errs[float(a)] += float((pr - Ytr_n[vm]).square().mean().item())
        best_a = min(alphas, key=lambda a: errs[float(a)])
        dw = torch.linalg.solve(K + float(best_a) * torch.eye(N, device=dev), Ytr_n)
        pred = (Kva @ dw) * Y_sd + Y_mu

    yt = Y_va.detach().cpu().numpy()
    yp = pred.detach().cpu().numpy()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    return {
        "r2": round(1.0 - ss_res / max(ss_tot, 1e-12), 4),
        "mae": round(float(np.mean(np.abs(yt - yp))), 4),
        "best_alpha": float(best_a),
    }


def _isotropic_dual_ridge_cv(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    ep_tr: np.ndarray,
    alphas: Sequence[float] = (1e-1, 1.0, 1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4),
) -> Tuple[np.ndarray, float]:
    """Dual Ridge regression with ISOTROPIC (RMS) scaling so rank-deficient projections `P z`
    do NOT get numerical-noise amplification in the `(I-P)` nullspace!"""
    dev = X_tr.device
    mu = X_tr.mean(dim=0, keepdim=True)
    Xtr = X_tr - mu
    Xte = X_te - mu
    # Global isotropic RMS scaling (preserves exact subspace geometry & nullspace!)
    rms = Xtr.square().mean().sqrt().clamp_min(1e-5)
    scale = (float(Xtr.shape[1]) ** -0.5) / rms
    Xtr = Xtr * scale
    Xte = Xte * scale

    Y_mu = Y_tr.mean(dim=0, keepdim=True)
    Y_sd = Y_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Ytr_n = (Y_tr - Y_mu) / Y_sd

    uniq_eps = np.unique(ep_tr)
    rng = np.random.default_rng(1234)
    perm_eps = rng.permutation(uniq_eps)
    ep2f = {int(e): i % 3 for i, e in enumerate(perm_eps)}
    fids = np.array([ep2f[int(e)] for e in ep_tr], dtype=np.int64)

    K_full = Xtr @ Xtr.T
    K_te = Xte @ Xtr.T
    alpha_errs = {float(a): 0.0 for a in alphas}
    for f in range(3):
        va_m = torch.from_numpy(fids == f).to(dev)
        tr_m = ~va_m
        ev, U = torch.linalg.eigh(K_full[tr_m][:, tr_m])
        ev = ev.clamp_min(0.0)
        UtY = U.T @ Ytr_n[tr_m]
        KV = K_full[va_m][:, tr_m] @ U
        for a in alphas:
            pr = KV @ ((1.0 / (ev + float(a)))[:, None] * UtY)
            alpha_errs[float(a)] += float((pr - Ytr_n[va_m]).square().mean().item())
    best_a = min(alphas, key=lambda a: alpha_errs[float(a)])
    dw = torch.linalg.solve(K_full + float(best_a) * torch.eye(len(Xtr), device=dev), Ytr_n)
    pred = (K_te @ dw) * Y_sd + Y_mu
    return pred.detach().cpu().numpy(), float(best_a)


@torch.inference_mode()
def run_0c1_local_execution(
    combo: Dict[str, Any],
    z_ctx_co: torch.Tensor,   # (N, 32, 384) on GPU
    z_op_co: torch.Tensor,    # (N, 32, 384) on GPU
    z_ctx_co_d3: torch.Tensor,
    z_op_co_d3: torch.Tensor,
    co_wa: torch.Tensor,      # (N, 32) on GPU
    bases: Dict[int, Dict[str, Any]],
    splits: Dict[str, Any],
    energy_scale: float,
    device: torch.device,
) -> Dict[str, Any]:
    """0C.1: Local execution probes across 4 regimes + exact D6.1 Val & Unseen-10 parity."""
    t0 = time.monotonic()
    N = combo["N"]
    ep_gid = combo["ep_gid"]
    task_id = combo["task_id"]
    stage_idx = combo["stage_idx"]

    # Helper to pool (N, 32, D) -> fg_pool (N, D)
    def _fg(t3d: torch.Tensor) -> torch.Tensor:
        return (t3d * co_wa.unsqueeze(-1)).sum(dim=1)

    zop_fg_a = _fg(z_op_co)
    zctx_fg_a = _fg(z_ctx_co)
    zop_fg_3 = _fg(z_op_co_d3)
    zctx_fg_3 = _fg(z_ctx_co_d3)

    # Exact D10 Phase 0 Val splits & fixed pair sets
    tr_m = splits["combo_val_ep_fit_mask"]
    va_m = splits["combo_val_ep_holdout_mask"]
    xloc_tr_m = splits["combo_val_xloc_fit_mask"]
    xloc_va_m = splits["combo_val_xloc_holdout_mask"]

    # 1. Cross-task / general cross-ep pairs (exact D10 Phase 0 seeds!)
    co_tr_i, co_tr_j, _ = sample_stratified_cross_ep_pairs(
        np.where(tr_m)[0], ep_gid, combo["dino_desc"], n_pairs=16000, seed=10201
    )
    co_va_i, co_va_j, co_va_dd = sample_stratified_cross_ep_pairs(
        np.where(va_m)[0], ep_gid, combo["dino_desc"], n_pairs=12000, seed=10202
    )
    co_dino_bids, _ = _quantile_buckets(co_va_dd)
    co_xt_va_m = task_id[co_va_i] != task_id[co_va_j]

    # Micro release-window pairs (exact D10 Phase 0 seeds!)
    rel_w = (combo["ch_rel_offset"] >= -1) & (combo["ch_rel_offset"] <= 0)
    mic_tr_i, mic_tr_j, _ = sample_stratified_cross_ep_pairs(
        np.where(tr_m & rel_w)[0], ep_gid, combo["dino_desc"],
        n_pairs=12000, seed=10203, enrich_same_group=combo["gloc_id"], same_group_frac=0.35,
    )
    mic_va_i, mic_va_j, mic_va_dd = sample_stratified_cross_ep_pairs(
        np.where(va_m & rel_w)[0], ep_gid, combo["dino_desc"],
        n_pairs=10000, seed=10204, enrich_same_group=combo["gloc_id"], same_group_frac=0.35,
    )
    mic_dino_bids, _ = _quantile_buckets(mic_va_dd)

    # 2. Same-task cross-trajectory pairs (strictly task_i == task_j, ep_i != ep_j)
    st_tr_i, st_tr_j = _sample_same_task_cross_ep_pairs(np.where(tr_m)[0], ep_gid, task_id, n_pairs=12000, seed=10701)
    st_va_i, st_va_j = _sample_same_task_cross_ep_pairs(np.where(va_m)[0], ep_gid, task_id, n_pairs=8000, seed=10702)
    st_mic_tr_i, st_mic_tr_j = _sample_same_task_cross_ep_pairs(np.where(tr_m & rel_w)[0], ep_gid, task_id, n_pairs=6000, seed=10703)
    st_mic_va_i, st_mic_va_j = _sample_same_task_cross_ep_pairs(np.where(va_m & rel_w)[0], ep_gid, task_id, n_pairs=4000, seed=10704)

    # 3. Same-task + same-stage residual targets (subtract fit-split (task, stage) mean!)
    # Evaluated on BOTH ep-disjoint holdout AND cross-location holdout (subtracting task mean for cross-loc)!
    RESID_TARGETS = ("mid_ee_disp_3d", "micro_descent_vz", "micro_decel_resid", "micro_rel_height")
    resid_y_ep: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    resid_y_xloc: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    for tname in RESID_TARGETS:
        Y_raw = combo["phys"][tname].copy()
        is_mic = tname.startswith("micro_")
        m_tr = tr_m & rel_w if is_mic else tr_m
        m_va = va_m & rel_w if is_mic else va_m
        # Compute per-(task, stage) mean strictly on m_tr
        Y_tr_r = Y_raw[m_tr].copy()
        Y_va_r = Y_raw[m_va].copy()
        k_tr = task_id[m_tr] * 10 + stage_idx[m_tr]
        k_va = task_id[m_va] * 10 + stage_idx[m_va]
        g_mu = Y_raw[m_tr].mean(axis=0, keepdims=True)
        mu_map = {}
        for kv in np.unique(k_tr):
            mu_map[int(kv)] = Y_raw[m_tr][k_tr == kv].mean(axis=0, keepdims=True)
        for ii, kv in enumerate(k_tr):
            Y_tr_r[ii] -= mu_map[int(kv)][0]
        for ii, kv in enumerate(k_va):
            Y_va_r[ii] -= mu_map.get(int(kv), g_mu)[0]
        resid_y_ep[tname] = (
            torch.from_numpy(Y_tr_r).to(device),
            torch.from_numpy(Y_va_r).to(device),
        )
        # Cross-location: subtract per-(stage) mean strictly on xloc_tr (since tasks differ across locs)
        mx_tr = xloc_tr_m & rel_w if is_mic else xloc_tr_m
        mx_va = xloc_va_m & rel_w if is_mic else xloc_va_m
        Yx_tr = Y_raw[mx_tr].copy()
        Yx_va = Y_raw[mx_va].copy()
        for st_v in np.unique(stage_idx):
            s_tr = stage_idx[mx_tr] == st_v
            s_va = stage_idx[mx_va] == st_v
            if s_tr.any():
                sm = Yx_tr[s_tr].mean(axis=0, keepdims=True)
                Yx_tr[s_tr] -= sm
                if s_va.any():
                    Yx_va[s_va] -= sm
        resid_y_xloc[tname] = (
            torch.from_numpy(Yx_tr).to(device),
            torch.from_numpy(Yx_va).to(device),
        )

    MACRO_T = ("macro_stage_oh", "macro_grip_state", "macro_motion_energy")
    MID_T = ("mid_ee_disp_3d", "mid_ee_vel_3d", "mid_ee_dir_3d")
    MICRO_T = ("micro_rel_height", "micro_descent_vz", "micro_release_phase", "micro_decel_resid", "micro_container_type")
    Y_phys_gpu = {k: torch.from_numpy(v).to(device) for k, v in combo["phys"].items()}

    def _eval_4regimes_fg(Z_fg: torch.Tensor, *, fast: bool = False) -> Dict[str, Any]:
        """Evaluate Macro/Mid/Micro & key physical targets across all 4 regimes for one fg_pool tensor."""
        res: Dict[str, Any] = {}
        # A. Cross-task + Fixed DINO Q1 (general pairs)
        Xtr = Z_fg[co_tr_i] - Z_fg[co_tr_j]
        Xva = Z_fg[co_va_i] - Z_fg[co_va_j]
        bdict_g = {"dino_Q": co_dino_bids, "xtask": (~co_xt_va_m).astype(np.int64)}  # Q1 of xtask = cross-task!
        macro_all, macro_q1, macro_xt = [], [], []
        mid_all, mid_q1, mid_xt = [], [], []
        key_out: Dict[str, Any] = {}

        tlist = (MACRO_T + MID_T) if not fast else ("macro_stage_oh", "macro_motion_energy", "mid_ee_disp_3d", "mid_ee_dir_3d")
        for tn in tlist:
            Y = Y_phys_gpu[tn]
            r = fit_and_eval_bias_free_diff_probe(
                Xtr, Y[co_tr_i] - Y[co_tr_j], ep_gid[co_tr_i], ep_gid[co_tr_j],
                Xva, Y[co_va_i] - Y[co_va_j], bdict_g, is_vector_target=(Y.shape[1] >= 3),
            )
            r_all = r["overall"]["r2"]
            r_q1 = r["dino_Q"]["Q1"]["r2"]
            r_xt = r["xtask"]["Q1"]["r2"]  # xtask==0 -> cross-task!
            if tn in MACRO_T:
                macro_all.append(r_all); macro_q1.append(r_q1); macro_xt.append(r_xt)
            else:
                mid_all.append(r_all); mid_q1.append(r_q1); mid_xt.append(r_xt)
            if tn == "mid_ee_disp_3d":
                key_out["mid_ee_disp_3d"] = {"all": r_all, "dino_Q1": r_q1, "cross_task": r_xt}

        # Micro release-window pairs
        Xm_tr = Z_fg[mic_tr_i] - Z_fg[mic_tr_j]
        Xm_va = Z_fg[mic_va_i] - Z_fg[mic_va_j]
        bdict_m = {"dino_Q": mic_dino_bids}
        mic_all, mic_q1 = [], []
        mlist = MICRO_T if not fast else ("micro_descent_vz", "micro_decel_resid", "micro_container_type")
        for tn in mlist:
            Y = Y_phys_gpu[tn]
            r = fit_and_eval_bias_free_diff_probe(
                Xm_tr, Y[mic_tr_i] - Y[mic_tr_j], ep_gid[mic_tr_i], ep_gid[mic_tr_j],
                Xm_va, Y[mic_va_i] - Y[mic_va_j], bdict_m,
            )
            mic_all.append(r["overall"]["r2"])
            mic_q1.append(r["dino_Q"]["Q1"]["r2"])
            if tn in ("micro_descent_vz", "micro_decel_resid", "micro_container_type", "micro_rel_height"):
                key_out[tn] = {"all": r["overall"]["r2"], "dino_Q1": r["dino_Q"]["Q1"]["r2"]}

        res["macro_mid_micro"] = {
            "macro_all": round(float(np.mean(macro_all)), 4),
            "macro_dino_Q1": round(float(np.mean(macro_q1)), 4),
            "macro_cross_task": round(float(np.mean(macro_xt)), 4),
            "mid_all": round(float(np.mean(mid_all)), 4),
            "mid_dino_Q1": round(float(np.mean(mid_q1)), 4),
            "mid_cross_task": round(float(np.mean(mid_xt)), 4),
            "micro_all": round(float(np.mean(mic_all)), 4),
            "micro_dino_Q1": round(float(np.mean(mic_q1)), 4),
            "key_targets": key_out,
        }

        # B. Same-task cross-trajectory pairs
        st_out = {}
        for tn, (i_tr, j_tr, i_va, j_va) in (
            ("mid_ee_disp_3d", (st_tr_i, st_tr_j, st_va_i, st_va_j)),
            ("micro_descent_vz", (st_mic_tr_i, st_mic_tr_j, st_mic_va_i, st_mic_va_j)),
            ("micro_decel_resid", (st_mic_tr_i, st_mic_tr_j, st_mic_va_i, st_mic_va_j)),
        ):
            Y = Y_phys_gpu[tn]
            r = fit_and_eval_bias_free_diff_probe(
                Z_fg[i_tr] - Z_fg[j_tr], Y[i_tr] - Y[j_tr], ep_gid[i_tr], ep_gid[j_tr],
                Z_fg[i_va] - Z_fg[j_va], Y[i_va] - Y[j_va], {},
            )
            st_out[tn] = r["overall"]["r2"]
        res["same_task_xtraj_diff_r2"] = st_out

        # C. Same-task + same-stage residual (ep-disjoint & cross-location)
        sr_ep, sr_xl = {}, {}
        for tn in ("mid_ee_disp_3d", "micro_descent_vz", "micro_decel_resid"):
            is_mic = tn.startswith("micro_")
            m_tr = tr_m & rel_w if is_mic else tr_m
            m_va = va_m & rel_w if is_mic else va_m
            Ytr, Yva = resid_y_ep[tn]
            sr_ep[tn] = _fast_ridge_single_point(Z_fg[m_tr], Ytr, ep_gid[m_tr], Z_fg[m_va], Yva)["r2"]
            if not fast:
                mx_tr = xloc_tr_m & rel_w if is_mic else xloc_tr_m
                mx_va = xloc_va_m & rel_w if is_mic else xloc_va_m
                Yxt, Yxv = resid_y_xloc[tn]
                sr_xl[tn] = _fast_ridge_single_point(Z_fg[mx_tr], Yxt, ep_gid[mx_tr], Z_fg[mx_va], Yxv)["r2"]
        res["same_task_same_stage_resid_r2"] = sr_ep
        if sr_xl:
            res["cross_loc_stage_resid_r2"] = sr_xl
        return res

    # ---- Exact D6.1 Probes (Combo Val strictly non-test + read-only Unseen-10 parity) ----
    with open(D61_GT_DIR / "combo_fine_gt.pkl", "rb") as f:
        d61_eps = pickle.load(f)

    # Load D10-A & D3 chunk caches for exact D6.1 cell-level probes (N_win, 32, 384)
    pl_a = torch.load(MODELS["d10_diff"]["chunk_cache"], map_location="cpu", weights_only=False)
    pl_3 = torch.load(MODELS["d3_cell_reuse"]["chunk_cache"], map_location="cpu", weights_only=False)
    lat_a, span_a = pl_a["chunk_latents"], pl_a["ep_chunk_spans"]
    lat_3, span_3 = pl_3["chunk_latents"], pl_3["ep_chunk_spans"]

    chunk_tnames = [k for k, _ in d61_p1.CHUNK_TARGETS]
    ep_tnames = [k for k, _ in d61_p1.EP_RELEASE_TARGETS]

    # Build Combo Val D6.1 sets (strictly split == "val", 670 eps) AND Unseen-10 read-only sets
    def _build_d61_pack(split_filter: str):
        w_refs, w_Y, w_g, w_t, w_b = [], [], [], [], []
        r_refs, r_Y, r_g, r_t, r_b = [], [], [], [], []
        gids = sorted(g for g, ep in d61_eps.items() if (split_filter == "all" or ep["split"] == split_filter))
        for gid in gids:
            ep = d61_eps[gid]
            for ch in ep["chunks"]:
                if -2 <= int(ch["rel_chunk_offset"]) <= 1:
                    w_refs.append((gid, int(ch["m"])))
                    w_Y.append([float(ch[k]) for k in chunk_tnames])
                    w_g.append(gid); w_t.append(ep["task"]); w_b.append(bool(ep["is_bib"]))
            r_refs.append((gid, int(ep["m_release"])))
            r_Y.append([float(ep[k]) for k in ep_tnames])
            r_g.append(gid); r_t.append(ep["task"]); r_b.append(bool(ep["is_bib"]))

        def _gather(refs, lat, spans):
            zc = torch.empty((len(refs), 32, CTX_DIM), dtype=torch.float32)
            zo = torch.empty((len(refs), 32, OP_DIM), dtype=torch.float32)
            for i, (g, m) in enumerate(refs):
                o, ln = spans[g]
                row = lat[o + min(m, ln - 1)].float()
                zc[i] = row[:, :CTX_DIM]
                zo[i] = row[:, CTX_DIM:]
            return zc.to(device), zo.to(device)

        w_zc_a, w_zo_a = _gather(w_refs, lat_a, span_a)
        r_zc_a, r_zo_a = _gather(r_refs, lat_a, span_a)
        w_zc_3, w_zo_3 = _gather(w_refs, lat_3, span_3)
        r_zc_3, r_zo_3 = _gather(r_refs, lat_3, span_3)

        g2f = d61_p1._make_task_stratified_ep_folds(gids, d61_eps, n_folds=5, seed=DEFAULT_SEED)
        return {
            "w_zc_a": w_zc_a, "w_zo_a": w_zo_a, "r_zc_a": r_zc_a, "r_zo_a": r_zo_a,
            "w_zc_3": w_zc_3, "w_zo_3": w_zo_3, "r_zc_3": r_zc_3, "r_zo_3": r_zo_3,
            "w_Y": np.asarray(w_Y, dtype=np.float32), "w_g": np.asarray(w_g), "w_t": np.asarray(w_t),
            "w_b": np.asarray(w_b, dtype=bool), "w_s": np.array([d61_eps[g]["split"] for g in w_g]),
            "w_f": np.array([g2f[g] for g in w_g], dtype=np.int64),
            "r_Y": np.asarray(r_Y, dtype=np.float32), "r_g": np.asarray(r_g), "r_t": np.asarray(r_t),
            "r_b": np.asarray(r_b, dtype=bool), "r_f": np.array([g2f[g] for g in r_g], dtype=np.int64),
        }

    d61_val = _build_d61_pack("val")      # strictly Val-only!
    d61_all = _build_d61_pack("all")      # for exact D6.1 Unseen-Task (train+val -> test) read-only parity
    del pl_a, pl_3, lat_a, lat_3

    # Prebuild deterministic Within-Task PairDiff indices on Val (670 eps, 5 eps/task -> 60/40 split: 3 tr / 2 te)
    # and Test (500 eps, 50 eps/task -> exact D6.1 4 folds tr / 1 fold te)
    def _pair_idx(tasks_r, folds_r, bib_r, te_fold_min: int = 4, seed: int = 42 + 555):
        rng_p = np.random.default_rng(seed)
        tr_i, tr_j, te_i, te_j, te_b = [], [], [], [], []
        for t in sorted(set(tasks_r.tolist())):
            i_tr = np.where((tasks_r == t) & (folds_r < te_fold_min))[0]
            i_te = np.where((tasks_r == t) & (folds_r >= te_fold_min))[0]
            if len(i_tr) < 2 or len(i_te) < 2:
                continue
            all_tr = [(int(i_tr[a]), int(i_tr[b])) for a in range(len(i_tr)) for b in range(a + 1, len(i_tr))]
            ch = rng_p.choice(len(all_tr), size=min(120, len(all_tr)), replace=False)
            for ci in ch:
                a, b = all_tr[int(ci)]
                tr_i.append(a); tr_j.append(b)
            for a in range(len(i_te)):
                for b in range(a + 1, len(i_te)):
                    te_i.append(int(i_te[a])); te_j.append(int(i_te[b])); te_b.append(bool(bib_r[i_te[a]]))
        return (
            np.array(tr_i, dtype=np.int64),
            np.array(tr_j, dtype=np.int64),
            np.array(te_i, dtype=np.int64),
            np.array(te_j, dtype=np.int64),
            np.array(te_b, dtype=bool),
        )

    vp_tri, vp_trj, vp_tei, vp_tej, vp_teb = _pair_idx(d61_val["r_t"], d61_val["r_f"], d61_val["r_b"], te_fold_min=3, seed=10555)
    # Test Unseen-10 release-moment subset from d61_all
    te_r_mask = np.array([d61_eps[g]["split"] == "test" for g in d61_all["r_g"]])
    te_r_g = d61_all["r_g"][te_r_mask]
    te_g2f = d61_p1._make_task_stratified_ep_folds(te_r_g.tolist(), d61_eps, n_folds=5, seed=DEFAULT_SEED)
    te_r_f = np.array([te_g2f[g] for g in te_r_g], dtype=np.int64)
    te_r_t = d61_all["r_t"][te_r_mask]
    te_r_b = d61_all["r_b"][te_r_mask]
    te_r_Y = d61_all["r_Y"][te_r_mask]
    tp_tri, tp_trj, tp_tei, tp_tej, tp_teb = _pair_idx(te_r_t, te_r_f, te_r_b, te_fold_min=4, seed=42 + 555)

    def _eval_d61_view(
        Xw_val: torch.Tensor, Xr_val: torch.Tensor,
        Xw_all: Optional[torch.Tensor] = None, Xr_te: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Compute exact D6.1 metrics on Val-only (5-fold CV) + optional read-only Unseen-10 parity."""
        # 1. Val-only 5-fold Cross-Layout All-8, BiB vz R^2, BiB XY MAE
        Yw = d61_val["w_Y"]
        Yw_t = torch.from_numpy(Yw).to(device)
        oof_w = np.zeros_like(Yw)
        for f in range(5):
            va = d61_val["w_f"] == f
            tr = ~va
            oof_w[va], _ = _isotropic_dual_ridge_cv(Xw_val[tr], Yw_t[tr], Xw_val[va], d61_val["w_g"][tr])
        mw_val = d61_p1._metrics_from_preds(Yw, oof_w, d61_val["w_b"], chunk_tnames)

        # 2. Val-only Release-Moment Residual (5-fold ep-disjoint)
        Yr = d61_val["r_Y"]
        oof_r = np.zeros_like(Yr)
        Yr_res_true = np.zeros_like(Yr)
        for f in range(5):
            va = d61_val["r_f"] == f
            tr = ~va
            t_mu = {str(t): Yr[tr][d61_val["r_t"][tr] == t].mean(axis=0) for t in np.unique(d61_val["r_t"][tr])}
            g_mu = Yr[tr].mean(axis=0)
            y_tr_r = np.stack([Yr[tr][i] - t_mu.get(str(d61_val["r_t"][tr][i]), g_mu) for i in range(tr.sum())], 0)
            y_va_r = np.stack([Yr[va][i] - t_mu.get(str(d61_val["r_t"][va][i]), g_mu) for i in range(va.sum())], 0)
            Yr_res_true[va] = y_va_r
            oof_r[va], _ = _isotropic_dual_ridge_cv(
                Xr_val[tr], torch.from_numpy(y_tr_r.astype(np.float32)).to(device), Xr_val[va], d61_val["r_g"][tr]
            )
        mr_val = d61_p1._metrics_from_preds(Yr_res_true, oof_r, d61_val["r_b"], ep_tnames)

        # 3. Val-only PairDiff
        Xptr = Xr_val[vp_tri] - Xr_val[vp_trj]
        Yptr = torch.from_numpy((Yr[vp_tri] - Yr[vp_trj]).astype(np.float32)).to(device)
        Xpte = Xr_val[vp_tei] - Xr_val[vp_tej]
        Ypte = (Yr[vp_tei] - Yr[vp_tej]).astype(np.float32)
        pr_vp, _ = _isotropic_dual_ridge_cv(Xptr, Yptr, Xpte, d61_val["r_g"][vp_tri])
        mp_val = d61_p1._metrics_from_preds(Ypte, pr_vp, vp_teb, ep_tnames)

        res = {
            "val_all8_r2": mw_val["all"]["macro_r2"],
            "val_bib_vz_r2": mw_val["bib"]["per_target"]["descent_vz_cms"]["r2"],
            "val_bib_xy_mae_cm": mw_val["bib"]["per_target"]["obj_goal_dxy_cm"]["mae"],
            "val_rel_mom_resid_r2": mr_val["all"]["macro_r2"],
            "val_pair_diff_r2": mp_val["all"]["macro_r2"],
        }

        if Xw_all is not None and Xr_te is not None:
            # Read-only Unseen-10 parity (zero fitting/model selection on test!)
            is_te = d61_all["w_s"] == "test"
            is_tv = ~is_te
            Ywa_t = torch.from_numpy(d61_all["w_Y"]).to(device)
            pr_ut, _ = _isotropic_dual_ridge_cv(Xw_all[is_tv], Ywa_t[is_tv], Xw_all[is_te], d61_all["w_g"][is_tv])
            m_ut = d61_p1._metrics_from_preds(d61_all["w_Y"][is_te], pr_ut, d61_all["w_b"][is_te], chunk_tnames)

            # Unseen-10 RelMomRes & PairDiff
            oof_tr = np.zeros_like(te_r_Y)
            te_res_true = np.zeros_like(te_r_Y)
            for f in range(5):
                va = te_r_f == f
                tr = ~va
                t_mu = {str(t): te_r_Y[tr][te_r_t[tr] == t].mean(0) for t in np.unique(te_r_t[tr])}
                y_tr_r = np.stack([te_r_Y[tr][i] - t_mu[str(te_r_t[tr][i])] for i in range(tr.sum())], 0)
                y_va_r = np.stack([te_r_Y[va][i] - t_mu[str(te_r_t[va][i])] for i in range(va.sum())], 0)
                te_res_true[va] = y_va_r
                oof_tr[va], _ = _isotropic_dual_ridge_cv(
                    Xr_te[tr], torch.from_numpy(y_tr_r.astype(np.float32)).to(device), Xr_te[va], te_r_g[tr]
                )
            m_tr = d61_p1._metrics_from_preds(te_res_true, oof_tr, te_r_b, ep_tnames)

            pr_tp, _ = _isotropic_dual_ridge_cv(
                Xr_te[tp_tri] - Xr_te[tp_trj],
                torch.from_numpy((te_r_Y[tp_tri] - te_r_Y[tp_trj]).astype(np.float32)).to(device),
                Xr_te[tp_tei] - Xr_te[tp_tej],
                te_r_g[tp_tri],
            )
            m_tp = d61_p1._metrics_from_preds((te_r_Y[tp_tei] - te_r_Y[tp_tej]).astype(np.float32), pr_tp, tp_teb, ep_tnames)
            res["unseen10_readonly"] = {
                "all8_r2": m_ut["all"]["macro_r2"],
                "bib_vz_r2": m_ut["bib"]["per_target"]["descent_vz_cms"]["r2"],
                "bib_xy_mae_cm": m_ut["bib"]["per_target"]["obj_goal_dxy_cm"]["mae"],
                "rel_mom_resid_r2": m_tr["all"]["macro_r2"],
                "pair_diff_r2": m_tp["all"]["macro_r2"],
            }
        return res

    # --- Evaluate Baselines (D3 & D10-A original: z_op, z_ctx, full, full_d3scale) ---
    baselines: Dict[str, Any] = {}
    te_r_mask_t = torch.from_numpy(te_r_mask).to(device)
    for tag, zfg, zw, zr, zwa, zrt in (
        ("d3_z_op", zop_fg_3, d61_val["w_zo_3"].flatten(1), d61_val["r_zo_3"].flatten(1),
         d61_all["w_zo_3"].flatten(1), d61_all["r_zo_3"][te_r_mask_t].flatten(1)),
        ("d3_z_ctx", zctx_fg_3, d61_val["w_zc_3"].flatten(1), d61_val["r_zc_3"].flatten(1),
         d61_all["w_zc_3"].flatten(1), d61_all["r_zc_3"][te_r_mask_t].flatten(1)),
        ("d3_full", torch.cat([zctx_fg_3, zop_fg_3], -1),
         torch.cat([d61_val["w_zc_3"], d61_val["w_zo_3"]], -1).flatten(1),
         torch.cat([d61_val["r_zc_3"], d61_val["r_zo_3"]], -1).flatten(1),
         torch.cat([d61_all["w_zc_3"], d61_all["w_zo_3"]], -1).flatten(1),
         torch.cat([d61_all["r_zc_3"], d61_all["r_zo_3"]], -1)[te_r_mask_t].flatten(1)),
        ("d10a_z_op", zop_fg_a, d61_val["w_zo_a"].flatten(1), d61_val["r_zo_a"].flatten(1),
         d61_all["w_zo_a"].flatten(1), d61_all["r_zo_a"][te_r_mask_t].flatten(1)),
        ("d10a_z_ctx", zctx_fg_a, d61_val["w_zc_a"].flatten(1), d61_val["r_zc_a"].flatten(1),
         d61_all["w_zc_a"].flatten(1), d61_all["r_zc_a"][te_r_mask_t].flatten(1)),
        ("d10a_full", torch.cat([zctx_fg_a, zop_fg_a], -1),
         torch.cat([d61_val["w_zc_a"], d61_val["w_zo_a"]], -1).flatten(1),
         torch.cat([d61_val["r_zc_a"], d61_val["r_zo_a"]], -1).flatten(1),
         torch.cat([d61_all["w_zc_a"], d61_all["w_zo_a"]], -1).flatten(1),
         torch.cat([d61_all["r_zc_a"], d61_all["r_zo_a"]], -1)[te_r_mask_t].flatten(1)),
        ("d10a_full_d3scale", torch.cat([zctx_fg_a, energy_scale * zop_fg_a], -1),
         torch.cat([d61_val["w_zc_a"], energy_scale * d61_val["w_zo_a"]], -1).flatten(1),
         torch.cat([d61_val["r_zc_a"], energy_scale * d61_val["r_zo_a"]], -1).flatten(1),
         torch.cat([d61_all["w_zc_a"], energy_scale * d61_all["w_zo_a"]], -1).flatten(1),
         torch.cat([d61_all["r_zc_a"], energy_scale * d61_all["r_zo_a"]], -1)[te_r_mask_t].flatten(1)),
    ):
        baselines[tag] = {
            "diff_4regimes": _eval_4regimes_fg(zfg, fast=False),
            "d61": _eval_d61_view(zw, zr, zwa, zrt),
        }
        print(
            f"  [0C.1 base:{tag:17s}] Macro/Mid/Micro={baselines[tag]['diff_4regimes']['macro_mid_micro']['macro_all']:.3f}/"
            f"{baselines[tag]['diff_4regimes']['macro_mid_micro']['mid_all']:.3f}/"
            f"{baselines[tag]['diff_4regimes']['macro_mid_micro']['micro_all']:.3f} | "
            f"ST_Resid(vz/decel)={baselines[tag]['diff_4regimes']['same_task_same_stage_resid_r2']['micro_descent_vz']:.3f}/"
            f"{baselines[tag]['diff_4regimes']['same_task_same_stage_resid_r2']['micro_decel_resid']:.3f} | "
            f"D61_Val(All8/BiBvz/XY/RMR/PD)={baselines[tag]['d61']['val_all8_r2']:.3f}/"
            f"{baselines[tag]['d61']['val_bib_vz_r2']:.3f}/{baselines[tag]['d61']['val_bib_xy_mae_cm']:.2f}/"
            f"{baselines[tag]['d61']['val_rel_mom_resid_r2']:.3f}/{baselines[tag]['d61']['val_pair_diff_r2']:.3f}",
            flush=True,
        )

    # --- Evaluate Projections across ranks ---
    by_rank: Dict[str, Any] = {}
    for r in ALL_RANKS:
        br = bases[r]
        is_prim = r in PRIMARY_RANKS
        cands = (
            ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint",
             "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca", "sup_resid_cca"]
            if is_prim
            else ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv"]
        )
        r_res: Dict[str, Any] = {}
        for nm in cands:
            if nm not in br:
                continue
            V = torch.from_numpy(br[nm]).to(device=device, dtype=torch.float32)
            pz_fg = _apply_proj_3d(zop_fg_a, V, "P")
            ipz_fg = _apply_proj_3d(zop_fg_a, V, "I_minus_P")
            ipz_fg_em = _apply_proj_3d(zop_fg_a, V, "I_minus_P_em")

            entry: Dict[str, Any] = {
                "eff_rank": int(V.shape[1]),
                "Pz_op": {"diff_4regimes": _eval_4regimes_fg(pz_fg, fast=(not is_prim))},
                "I_minus_P_z_op": {"diff_4regimes": _eval_4regimes_fg(ipz_fg, fast=(not is_prim))},
                "ctx_plus_Pz_op": {"diff_4regimes": _eval_4regimes_fg(torch.cat([zctx_fg_a, pz_fg], -1), fast=(not is_prim))},
                "ctx_plus_I_minus_P_z_op": {"diff_4regimes": _eval_4regimes_fg(torch.cat([zctx_fg_a, ipz_fg], -1), fast=(not is_prim))},
            }
            if is_prim:
                # Add energy-matched [z_ctx, em*(I-P)z_op] AND full cell-level D6.1 for all primary projections!
                entry["ctx_plus_I_minus_P_z_op_em"] = {
                    "diff_4regimes": _eval_4regimes_fg(torch.cat([zctx_fg_a, ipz_fg_em], -1), fast=False)
                }
                # Cell-level D6.1 probes for Pz_op, (I-P)z_op, [z_ctx, Pz_op], [z_ctx, (I-P)z_op]
                w_pz = _apply_proj_3d(d61_val["w_zo_a"], V, "P")
                r_pz = _apply_proj_3d(d61_val["r_zo_a"], V, "P")
                w_ip = _apply_proj_3d(d61_val["w_zo_a"], V, "I_minus_P")
                r_ip = _apply_proj_3d(d61_val["r_zo_a"], V, "I_minus_P")
                wa_pz = _apply_proj_3d(d61_all["w_zo_a"], V, "P") if nm in ("W_joint", "W_fine", "W_fine_ssm", "W_fine_vis", "W_mid", "pca_top", "pca_eqvar") else None
                rt_pz = _apply_proj_3d(d61_all["r_zo_a"][te_r_mask_t], V, "P") if wa_pz is not None else None
                wa_ip = _apply_proj_3d(d61_all["w_zo_a"], V, "I_minus_P") if wa_pz is not None else None
                rt_ip = _apply_proj_3d(d61_all["r_zo_a"][te_r_mask_t], V, "I_minus_P") if wa_pz is not None else None

                entry["Pz_op"]["d61"] = _eval_d61_view(
                    w_pz.flatten(1), r_pz.flatten(1),
                    wa_pz.flatten(1) if wa_pz is not None else None,
                    rt_pz.flatten(1) if rt_pz is not None else None,
                )
                entry["I_minus_P_z_op"]["d61"] = _eval_d61_view(
                    w_ip.flatten(1), r_ip.flatten(1),
                    wa_ip.flatten(1) if wa_ip is not None else None,
                    rt_ip.flatten(1) if rt_ip is not None else None,
                )
                entry["ctx_plus_Pz_op"]["d61"] = _eval_d61_view(
                    torch.cat([d61_val["w_zc_a"], w_pz], -1).flatten(1),
                    torch.cat([d61_val["r_zc_a"], r_pz], -1).flatten(1),
                    torch.cat([d61_all["w_zc_a"], wa_pz], -1).flatten(1) if wa_pz is not None else None,
                    torch.cat([d61_all["r_zc_a"][te_r_mask_t], rt_pz], -1).flatten(1) if rt_pz is not None else None,
                )
                entry["ctx_plus_I_minus_P_z_op"]["d61"] = _eval_d61_view(
                    torch.cat([d61_val["w_zc_a"], w_ip], -1).flatten(1),
                    torch.cat([d61_val["r_zc_a"], r_ip], -1).flatten(1),
                    torch.cat([d61_all["w_zc_a"], wa_ip], -1).flatten(1) if wa_ip is not None else None,
                    torch.cat([d61_all["r_zc_a"][te_r_mask_t], rt_ip], -1).flatten(1) if rt_ip is not None else None,
                )
            r_res[nm] = entry
            if is_prim:
                pm = entry["Pz_op"]["diff_4regimes"]["macro_mid_micro"]
                im = entry["I_minus_P_z_op"]["diff_4regimes"]["macro_mid_micro"]
                print(
                    f"  [0C.1 r={r:2d} {nm:13s}] Pz(M/Md/Mc)={pm['macro_all']:.3f}/{pm['mid_all']:.3f}/{pm['micro_all']:.3f} | "
                    f"(I-P)z={im['macro_all']:.3f}/{im['mid_all']:.3f}/{im['micro_all']:.3f} | "
                    f"D61 Val All8: Pz={entry['Pz_op']['d61']['val_all8_r2']:.3f} (I-P)z={entry['I_minus_P_z_op']['d61']['val_all8_r2']:.3f} "
                    f"RMR: Pz={entry['Pz_op']['d61']['val_rel_mom_resid_r2']:.3f}",
                    flush=True,
                )

        # 20-seed random orthogonal control (all 20 seeds on fg_pool 4regimes + 5 seeds on D6.1)
        ro_pz, ro_ip, ro_c_pz, ro_c_ip = [], [], [], []
        ro_d61_pz, ro_d61_ip = [], []
        for si in range(N_RAND_ORTH_SEEDS):
            Vr = torch.from_numpy(br["rand_orth"][si]).to(device=device, dtype=torch.float32)
            pz_r = _apply_proj_3d(zop_fg_a, Vr, "P")
            ip_r = _apply_proj_3d(zop_fg_a, Vr, "I_minus_P")
            ro_pz.append(_eval_4regimes_fg(pz_r, fast=True))
            ro_ip.append(_eval_4regimes_fg(ip_r, fast=True))
            if is_prim and si < 5:
                ro_c_pz.append(_eval_4regimes_fg(torch.cat([zctx_fg_a, pz_r], -1), fast=True))
                ro_c_ip.append(_eval_4regimes_fg(torch.cat([zctx_fg_a, ip_r], -1), fast=True))
                ro_d61_pz.append(_eval_d61_view(_apply_proj_3d(d61_val["w_zo_a"], Vr, "P").flatten(1), _apply_proj_3d(d61_val["r_zo_a"], Vr, "P").flatten(1)))
                ro_d61_ip.append(_eval_d61_view(_apply_proj_3d(d61_val["w_zo_a"], Vr, "I_minus_P").flatten(1), _apply_proj_3d(d61_val["r_zo_a"], Vr, "I_minus_P").flatten(1)))

        def _agg_rand_4r(lst):
            keys_top = ("macro_all", "macro_dino_Q1", "mid_all", "mid_dino_Q1", "micro_all", "micro_dino_Q1")
            out_m = {
                k: {"mean": round(float(np.mean([x["macro_mid_micro"][k] for x in lst])), 4),
                    "std": round(float(np.std([x["macro_mid_micro"][k] for x in lst])), 4)}
                for k in keys_top
            }
            out_m["same_task_same_stage_resid_r2"] = {
                tk: {"mean": round(float(np.mean([x["same_task_same_stage_resid_r2"][tk] for x in lst])), 4),
                     "std": round(float(np.std([x["same_task_same_stage_resid_r2"][tk] for x in lst])), 4)}
                for tk in ("mid_ee_disp_3d", "micro_descent_vz", "micro_decel_resid")
            }
            out_m["key_targets"] = {
                tk: {"all_mean": round(float(np.mean([x["macro_mid_micro"]["key_targets"][tk]["all"] for x in lst])), 4),
                     "all_std": round(float(np.std([x["macro_mid_micro"]["key_targets"][tk]["all"] for x in lst])), 4),
                     "q1_mean": round(float(np.mean([x["macro_mid_micro"]["key_targets"][tk]["dino_Q1"] for x in lst])), 4)}
                for tk in ("mid_ee_disp_3d", "micro_descent_vz", "micro_decel_resid")
            }
            return out_m

        def _agg_rand_d61(lst):
            return {
                k: {"mean": round(float(np.mean([x[k] for x in lst])), 4),
                    "std": round(float(np.std([x[k] for x in lst])), 4)}
                for k in lst[0].keys()
            }

        r_res["rand_orth_20"] = {
            "Pz_op": _agg_rand_4r(ro_pz),
            "I_minus_P_z_op": _agg_rand_4r(ro_ip),
            **({"ctx_plus_Pz_op_5": _agg_rand_4r(ro_c_pz), "ctx_plus_I_minus_P_z_op_5": _agg_rand_4r(ro_c_ip),
                "d61_Pz_5": _agg_rand_d61(ro_d61_pz), "d61_I_minus_P_5": _agg_rand_d61(ro_d61_ip)} if is_prim else {}),
        }
        by_rank[str(r)] = r_res

    print(f"[0C.1 DONE] ({time.monotonic()-t0:.1f}s)", flush=True)
    return {"baselines": baselines, "by_rank": by_rank}


@torch.no_grad()
def run_0c2_d63(
    bases: Dict[int, Dict[str, Any]],
    energy_scale: float,
    device: torch.device,
    *,
    d63_ranks: Sequence[int] = ALL_RANKS,
    do_d63_base: bool = True,
) -> Dict[str, Any]:
    """0C.2 Part 1: D6.3 Routing, Bal3 SwitchScore, BiB routing, 10-Loc Container AUROC."""
    t0 = time.monotonic()
    ranks_use = list(d63_ranks)

    # ------------------------------------------------------------------
    # Part 1: D6.3 Routing & Stage Switching + 10-Loc Container AUROC
    # ------------------------------------------------------------------
    meta = torch.load(d63_pkg.D63_CACHE_DIR / "shared_meta.pt", map_location="cpu", weights_only=False)
    priors = torch.load(d63_pkg.D63_CACHE_DIR / "exact_priors.pt", map_location="cpu", weights_only=False)
    bal_pools = torch.load(d63_pkg.D63_CACHE_DIR / "balanced_pools.pt", map_location="cpu", weights_only=False)
    mc_a = torch.load(MODELS["d10_diff"]["d63_cache"], map_location="cpu", weights_only=False)
    mc_3 = torch.load(MODELS["d3_cell_reuse"]["d63_cache"], map_location="cpu", weights_only=False)

    ch = meta["ch"]
    ep = meta["ep"]
    N_d63 = len(ch["task_id"])
    st = ch["macro_stage"]
    sp = ch["split"]  # 0=val, 1=test_unseen10
    bib = ch["is_bib"]
    gl_all = ch["goal_loc_id"]
    gid_all = ch["gid"]

    ch_slices = {
        "val_only": sp == 0,
        "all_heldout": np.ones(N_d63, dtype=bool),
        "bib_val": bib & (sp == 0),
        "bib_all": bib,
    }
    ep_slices = {
        "val_only": ep["split"] == 0,
        "all_heldout": np.ones(len(ep["gid"]), dtype=bool),
    }

    # Container AUROC subsets (10 shared goal locs, val_only AND all_heldout)
    rel_mask = st == 3
    shared_locs_all = [
        int(l) for l in np.unique(gl_all[rel_mask])
        if (bib[rel_mask & (gl_all == l)].sum() >= 5) and ((~bib[rel_mask & (gl_all == l)]).sum() >= 5)
    ]
    cont_idx_val = np.where(rel_mask & (sp == 0) & np.isin(gl_all, shared_locs_all))[0]
    cont_idx_all = np.where(rel_mask & np.isin(gl_all, shared_locs_all))[0]

    z_op_a_d63 = mc_a["z_op"].to(device=device, dtype=torch.float32)    # (14113, 32, 384)
    z_ctx_a_d63 = mc_a["z_ctx"].to(device=device, dtype=torch.float32)  # (14113, 32, 384)
    z_op_3_d63 = mc_3["z_op"].to(device=device, dtype=torch.float32)
    z_ctx_3_d63 = mc_3["z_ctx"].to(device=device, dtype=torch.float32)
    gate_d63 = meta["saliency_gate"].to(device=device, dtype=torch.float32)
    del mc_a, mc_3

    def _eval_d63_feature(X_flat: torch.Tensor, *, with_container: bool = True) -> Dict[str, Any]:
        """Fast exact D6.3 routing + Bal3 SwitchScore + BiB routing + Container AUROC."""
        xn = F.normalize(X_flat.float(), dim=-1, eps=1e-6)
        sc = (xn @ xn.T) / 0.07
        r = d63_re.evaluate_dense_score_matrix(sc, meta, bal_pools, top_k=16, device=device)
        del xn, sc

        # Extract concise key metrics for both val_only & all_heldout
        out_m: Dict[str, Any] = {}
        for sl_nm in ("val_only", "all_heldout"):
            # Bal3 SwitchScore (all & same)
            sw_res = {}
            for pname in ("bal3_all", "bal3_same"):
                pr_nat = priors["nat_all"] if pname == "bal3_all" else priors["nat_same"]
                w_ss, w_ds, l_ss, l_ds, v_ch = d63_p2._reconstruct_full_arrays(r[pname], pname, N_d63, pr_nat)
                ep_r = d63_p2._analyze_episode_switching(w_ss, w_ds, l_ss, l_ds, v_ch, meta)
                s = d63_p2._summarize_switching_slice(ep_r, ep_slices[sl_nm])
                sw_res[pname] = {
                    "switch_score_w": s["switch_score_w"],
                    "flip_strict_pct": s["flip_strict_pct"],
                    "src_pref_w": s["src_pref_w"],
                    "goal_pref_w": s["goal_pref_w"],
                }
            # NatAll Grasp SS_DG, Rel DS_SG, and BiB Release Exact / SameBiB / OppBibSameGL
            p1_nat = d63_p1._summarize_natural_pool(r["nat_all"], priors["nat_all"], priors["conf_nat_all"], st, ch_slices[sl_nm])
            bib_key = "bib_val" if sl_nm == "val_only" else "bib_all"
            p1_bib = d63_p1._summarize_natural_pool(r["nat_all"], priors["nat_all"], priors["conf_nat_all"], st, ch_slices[bib_key])
            out_m[sl_nm] = {
                "bal3_all_switch": sw_res["bal3_all"]["switch_score_w"],
                "bal3_all_flip_pct": sw_res["bal3_all"]["flip_strict_pct"],
                "bal3_same_switch": sw_res["bal3_same"]["switch_score_w"],
                "nat_grasp_ssdg_pct": p1_nat["grasp"]["categories"]["SS_DG"]["weight_pct"],
                "nat_rel_dssg_pct": p1_nat["release"]["categories"]["DS_SG"]["weight_pct"],
                "nat_same_stage_pct": p1_nat["overall"]["same_stage_w_pct"],
                "bib_rel_exact_pct": p1_bib["release"]["categories"]["DS_SG"]["weight_pct"],
                "bib_rel_same_bib_pct": p1_bib["release"]["goal_loc_confusion"]["same_bib"]["weight_pct"],
                "bib_rel_ds_oppgl_pct": p1_bib["release"]["goal_loc_confusion"]["DS_sameGoalLoc_oppBib"]["weight_pct"],
            }

        if with_container:
            # Dual ridge binary CV (strictly isotropic scaling handled cleanly inside _dual_ridge_binary_cv_scores?
            # Wait: check! _dual_ridge_binary_cv_scores uses global std or raw? Let's pass X_flat scaled cleanly!)
            # Actually _dual_ridge_binary_cv_scores uses L2-normalized rows (cosine kernel), which is 100% invariant to nullspace zeros!
            c_val = _dual_ridge_binary_cv_scores(X_flat[cont_idx_val], bib[cont_idx_val], gid_all[cont_idx_val], gl_all[cont_idx_val], seed=DEFAULT_SEED)
            c_all = _dual_ridge_binary_cv_scores(X_flat[cont_idx_all], bib[cont_idx_all], gid_all[cont_idx_all], gl_all[cont_idx_all], seed=DEFAULT_SEED)
            out_m["container_auroc_val"] = c_val["auroc_pooled"]
            out_m["container_auroc_all"] = c_all["auroc_pooled"]
        return out_m

    d63_baselines = {}
    if do_d63_base:
        for tag, Xf in (
            ("d3_z_op", z_op_3_d63.flatten(1)),
            ("d3_z_ctx", z_ctx_3_d63.flatten(1)),
            ("d3_full", torch.cat([z_ctx_3_d63, z_op_3_d63], -1).flatten(1)),
            ("d10a_z_op", z_op_a_d63.flatten(1)),
            ("d10a_z_ctx", z_ctx_a_d63.flatten(1)),
            ("d10a_full", torch.cat([z_ctx_a_d63, z_op_a_d63], -1).flatten(1)),
            ("d10a_full_d3scale", torch.cat([z_ctx_a_d63, energy_scale * z_op_a_d63], -1).flatten(1)),
        ):
            d63_baselines[tag] = _eval_d63_feature(Xf, with_container=True)
            vo = d63_baselines[tag]["val_only"]
            ao = d63_baselines[tag]["all_heldout"]
            print(
                f"  [0C.2 D6.3 base:{tag:17s}] Val Bal3Sw={vo['bal3_all_switch']:+.4f} (All {ao['bal3_all_switch']:+.4f}) | "
                f"BiB Ex/Same={ao['bib_rel_exact_pct']:.1f}/{ao['bib_rel_same_bib_pct']:.1f}% | "
                f"ContAUC(val/all)={d63_baselines[tag]['container_auroc_val']:.4f}/{d63_baselines[tag]['container_auroc_all']:.4f}",
                flush=True,
            )

    d63_by_rank: Dict[str, Any] = {}
    for r in ranks_use:
        br = bases[r]
        is_prim = r in PRIMARY_RANKS
        cands = (
            ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint",
             "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca", "sup_resid_cca"]
            if is_prim
            else ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv"]
        )
        r_d: Dict[str, Any] = {}
        for nm in cands:
            if nm not in br:
                continue
            V = torch.from_numpy(br[nm]).to(device=device, dtype=torch.float32)
            pz = _apply_proj_3d(z_op_a_d63, V, "P")
            ipz = _apply_proj_3d(z_op_a_d63, V, "I_minus_P")
            ipz_em = _apply_proj_3d(z_op_a_d63, V, "I_minus_P_em")
            r_d[nm] = {
                "Pz_op": _eval_d63_feature(pz.flatten(1), with_container=is_prim),
                "I_minus_P_z_op": _eval_d63_feature(ipz.flatten(1), with_container=is_prim),
                "ctx_plus_Pz_op": _eval_d63_feature(torch.cat([z_ctx_a_d63, pz], -1).flatten(1), with_container=is_prim),
                "ctx_plus_I_minus_P_z_op": _eval_d63_feature(torch.cat([z_ctx_a_d63, ipz], -1).flatten(1), with_container=is_prim),
                "ctx_plus_I_minus_P_z_op_em": _eval_d63_feature(torch.cat([z_ctx_a_d63, ipz_em], -1).flatten(1), with_container=False),
            }
            if is_prim:
                e_ip = r_d[nm]["I_minus_P_z_op"]["all_heldout"]
                e_pz = r_d[nm]["Pz_op"]["all_heldout"]
                e_cip = r_d[nm]["ctx_plus_I_minus_P_z_op"]["all_heldout"]
                e_cip_em = r_d[nm]["ctx_plus_I_minus_P_z_op_em"]["all_heldout"]
                print(
                    f"  [0C.2 D6.3 r={r:2d} {nm:13s}] Bal3Sw: Pz={e_pz['bal3_all_switch']:+.4f} "
                    f"(I-P)z={e_ip['bal3_all_switch']:+.4f} [ctx,(I-P)z]={e_cip['bal3_all_switch']:+.4f} "
                    f"(em {e_cip_em['bal3_all_switch']:+.4f}) | ContAUC(Pz/(I-P)z)="
                    f"{r_d[nm]['Pz_op']['container_auroc_val']:.4f}/{r_d[nm]['I_minus_P_z_op']['container_auroc_val']:.4f}",
                    flush=True,
                )
        # 20-seed random orthogonal control on D6.3 (fast: ~0.4s each!)
        ro_pz, ro_ip, ro_cip, ro_cip_em = [], [], [], []
        for si in range(N_RAND_ORTH_SEEDS):
            Vr = torch.from_numpy(br["rand_orth"][si]).to(device=device, dtype=torch.float32)
            pz_r = _apply_proj_3d(z_op_a_d63, Vr, "P")
            ip_r = _apply_proj_3d(z_op_a_d63, Vr, "I_minus_P")
            ip_r_em = _apply_proj_3d(z_op_a_d63, Vr, "I_minus_P_em")
            ro_pz.append(_eval_d63_feature(pz_r.flatten(1), with_container=(is_prim and si < 5)))
            ro_ip.append(_eval_d63_feature(ip_r.flatten(1), with_container=(is_prim and si < 5)))
            if is_prim:
                ro_cip.append(_eval_d63_feature(torch.cat([z_ctx_a_d63, ip_r], -1).flatten(1), with_container=False))
                ro_cip_em.append(_eval_d63_feature(torch.cat([z_ctx_a_d63, ip_r_em], -1).flatten(1), with_container=False))

        def _agg_d63_rand(lst):
            out_a = {}
            for sl in ("val_only", "all_heldout"):
                out_a[sl] = {
                    k: {"mean": round(float(np.mean([x[sl][k] for x in lst])), 4),
                        "std": round(float(np.std([x[sl][k] for x in lst])), 4)}
                    for k in ("bal3_all_switch", "bal3_same_switch", "nat_rel_dssg_pct", "bib_rel_exact_pct", "bib_rel_same_bib_pct")
                }
            if "container_auroc_val" in lst[0]:
                c_l = [x for x in lst if "container_auroc_val" in x]
                out_a["container_auroc_val_mean"] = round(float(np.mean([x["container_auroc_val"] for x in c_l])), 4)
                out_a["container_auroc_all_mean"] = round(float(np.mean([x["container_auroc_all"] for x in c_l])), 4)
            return out_a

        r_d["rand_orth_20"] = {
            "Pz_op": _agg_d63_rand(ro_pz),
            "I_minus_P_z_op": _agg_d63_rand(ro_ip),
            **({"ctx_plus_I_minus_P_z_op": _agg_d63_rand(ro_cip), "ctx_plus_I_minus_P_z_op_em": _agg_d63_rand(ro_cip_em)} if is_prim else {}),
        }
        d63_by_rank[str(r)] = r_d

    del z_op_a_d63, z_ctx_a_d63, z_op_3_d63, z_ctx_3_d63, gate_d63
    torch.cuda.empty_cache()
    print(f"[0C.2 D6.3 DONE] ranks={ranks_use} ({time.monotonic()-t0:.1f}s)", flush=True)
    return {"baselines": d63_baselines, "by_rank": d63_by_rank}


@torch.no_grad()
def run_0c2_chain(
    bases: Dict[int, Dict[str, Any]],
    splits: Dict[str, Any],
    energy_scale: float,
    device: torch.device,
) -> Dict[str, Any]:
    """0C.2 Part 2: Chain Val SameBG Margin, xPos, xSc mAP, xObj mAP, Stage F1."""
    t0 = time.monotonic()
    print("[0C.2] Loading Chain Val kinematics (500 eps)...", flush=True)
    chain_kin = fix_libero_kinematics(extract_chain_val_kinematics(max_eps=500, seed=42))

    # Encode Chain Val with D10-A & D3
    enc_a, _ = load_frozen_d3_encoder(MODELS["d10_diff"]["encoder_ckpt"], device=device)
    ch_fa = encode_fixed16_clips_for_kinematics(enc_a, benchmark="chain", ep_arr=chain_kin["ep_arr"], fr_arr=chain_kin["fr_arr"], device=device)
    del enc_a
    enc_3, _ = load_frozen_d3_encoder(MODELS["d3_cell_reuse"]["encoder_ckpt"], device=device)
    ch_f3 = encode_fixed16_clips_for_kinematics(enc_3, benchmark="chain", ep_arr=chain_kin["ep_arr"], fr_arr=chain_kin["fr_arr"], device=device)
    del enc_3
    torch.cuda.empty_cache()

    N_ch = len(chain_kin["ep_arr"])
    ch_full_a = torch.from_numpy(ch_fa["full"].reshape(N_ch, 32, 768)).to(device)
    ch_zctx_a = ch_full_a[:, :, :CTX_DIM].contiguous()
    ch_zop_a = ch_full_a[:, :, CTX_DIM:].contiguous()
    ch_full_3 = torch.from_numpy(ch_f3["full"].reshape(N_ch, 32, 768)).to(device)
    ch_zctx_3 = ch_full_3[:, :, :CTX_DIM].contiguous()
    ch_zop_3 = ch_full_3[:, :, CTX_DIM:].contiguous()
    del ch_fa, ch_f3, ch_full_a, ch_full_3

    # Fixed top-8 active cell indices from original D10-A / D3 z_op norms (consistent with D6/D10)
    _, top8_a = torch.topk(ch_zop_a.norm(dim=-1), k=8, dim=-1)
    _, top8_3 = torch.topk(ch_zop_3.norm(dim=-1), k=8, dim=-1)
    top8_a_np = top8_a.cpu().numpy()
    top8_3_np = top8_3.cpu().numpy()

    ch_ep = chain_kin["ep_arr"]
    ch_act = chain_kin["a7_seq"].reshape(N_ch, -1).astype(np.float32)
    ch_obj = chain_kin["obj_motion_12d"].astype(np.float32)
    ch_stg = chain_kin["manip_stage"].astype(np.int64)
    ch_gb = chain_kin["grip_bin"].astype(np.int64)
    ch_lay = chain_kin["layout_arr"]
    ch_ocat = chain_kin["obj_cat_arr"]

    # Cross-layout holdout mask on Chain Val (15 held-out layouts from Phase 0B!)
    ho_lays = set(int(x) for x in splits["chain_xsc_holdout_layouts"])
    ch_xsc_te_m = np.isin(ch_lay, list(ho_lays))

    def _eval_chain_macro(Z_3d: torch.Tensor, top8_np: np.ndarray, *, with_probes: bool = True) -> Dict[str, Any]:
        Z_np = Z_3d.reshape(N_ch, -1).cpu().numpy()
        # SameBG Stage Margin & xPos retrieval (only on 384D cell-wise z_op; for 768D use general cosine margin!)
        if Z_3d.shape[-1] == OP_DIM:
            sbg = compute_same_bg_margin_and_xpos(Z_np, chain_kin, top8_np, device)["fixed_sign"]
            # Also compute SameBG Stage Margin strictly on cross-layout holdout subset
            sub_idx = np.where(ch_xsc_te_m)[0]
            if len(sub_idx) > 200:
                sub_kin = {k: v[sub_idx] for k, v in chain_kin.items() if isinstance(v, np.ndarray) and len(v) == N_ch}
                sbg_xsc = compute_same_bg_margin_and_xpos(Z_np[sub_idx], sub_kin, top8_np[sub_idx], device)["fixed_sign"]
            else:
                sbg_xsc = sbg
        else:
            # SameBG Stage Margin directly on full 768D clip vector
            zn = F.normalize(Z_3d.reshape(N_ch, -1), dim=-1, eps=1e-6)
            ep_t = torch.from_numpy(ch_ep.astype(np.int64)).to(device)
            st_t = torch.from_numpy(ch_stg).to(device)
            rng_q = np.random.default_rng(123)
            qi = torch.from_numpy(rng_q.choice(N_ch, size=min(1000, N_ch), replace=False)).to(device)
            se = ep_t[qi, None] == ep_t[None, :]
            ss = se & (st_t[qi, None] == st_t[None, :]) & (qi[:, None] != torch.arange(N_ch, device=device)[None, :])
            ds = se & (st_t[qi, None] != st_t[None, :])
            sm = zn[qi] @ zn.T
            cs = float(sm[ss].mean().item())
            cd = float(sm[ds].mean().item())
            sbg = {"stage_margin": round(cs - cd, 4), "cos_same_stage": round(cs, 4), "cos_diff_stage": round(cd, 4), "xPos_mAP_pct": None, "xPos_R1_pct": None}
            sbg_xsc = None

        xsc = compute_retrieval_map_r1(Z_np, ep_id=ch_ep, group_excl=ch_lay, stage=ch_stg, grip_bin=ch_gb, act_flat=ch_act, device=device)
        xobj = compute_retrieval_map_r1(Z_np, ep_id=ch_ep, group_excl=ch_ocat, stage=ch_stg, grip_bin=ch_gb, act_flat=ch_act, device=device)
        out_c: Dict[str, Any] = {
            "same_bg_margin": sbg["stage_margin"],
            "xpos_map_pct": sbg["xPos_mAP_pct"],
            "xpos_r1_pct": sbg["xPos_R1_pct"],
            "xsc_map_pct": xsc["mAP_pct"],
            "xsc_r1_pct": xsc["R1_pct"],
            "xobj_map_pct": xobj["mAP_pct"],
            "xobj_r1_pct": xobj["R1_pct"],
        }
        if sbg_xsc is not None:
            out_c["xsc_holdout_same_bg_margin"] = sbg_xsc["stage_margin"]
            out_c["xsc_holdout_xpos_r1_pct"] = sbg_xsc["xPos_R1_pct"]

        if with_probes:
            # Stage F1 (linear cls) strictly with isotropic scaling (no nullspace noise amplification!)
            tr = (ch_ep % 2) == 0
            te = ~tr
            Z_t = Z_3d.reshape(N_ch, -1).float().detach()
            mu = Z_t[tr].mean(0, keepdim=True)
            rms = (Z_t[tr] - mu).square().mean().sqrt().clamp_min(1e-5)
            Ztr_n = ((Z_t[tr] - mu) / rms).detach()
            Zte_n = ((Z_t[te] - mu) / rms).detach()
            # Linear Stage F1 via GPU logistic regression (matching D2/D3 protocol cleanly on isotropic features)
            with torch.enable_grad():
                torch.manual_seed(42)
                clf = torch.nn.Linear(Ztr_n.shape[1], 6).to(device)
                opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-2)
                y_tr_t = torch.from_numpy(ch_stg[tr]).to(device)
                for _ in range(80):
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(clf(Ztr_n), y_tr_t)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                p_stg = clf(Zte_n).argmax(dim=-1).cpu().numpy()
            out_c["stage_f1_pct"] = round(100.0 * compute_macro_f1(ch_stg[te], p_stg, 6), 2)
        return out_c

    chain_baselines = {}
    for tag, Z3d, t8 in (
        ("d3_z_op", ch_zop_3, top8_3_np),
        ("d3_z_ctx", ch_zctx_3, top8_3_np),
        ("d3_full", torch.cat([ch_zctx_3, ch_zop_3], -1), top8_3_np),
        ("d10a_z_op", ch_zop_a, top8_a_np),
        ("d10a_z_ctx", ch_zctx_a, top8_a_np),
        ("d10a_full", torch.cat([ch_zctx_a, ch_zop_a], -1), top8_a_np),
        ("d10a_full_d3scale", torch.cat([ch_zctx_a, energy_scale * ch_zop_a], -1), top8_a_np),
    ):
        chain_baselines[tag] = _eval_chain_macro(Z3d, t8, with_probes=True)
        cb = chain_baselines[tag]
        print(
            f"  [0C.2 Chain base:{tag:17s}] SameBG={cb['same_bg_margin']:.4f} xPosR1={cb['xpos_r1_pct']} "
            f"xSc={cb['xsc_map_pct']:.2f}% xObj={cb['xobj_map_pct']:.2f}% StgF1={cb['stage_f1_pct']:.2f}%",
            flush=True,
        )

    chain_by_rank: Dict[str, Any] = {}
    for r in ALL_RANKS:
        br = bases[r]
        is_prim = r in PRIMARY_RANKS
        cands = (
            ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint",
             "pca_top", "pca_eqvar", "diff_low_sv", "sup_local_cca", "sup_resid_cca"]
            if is_prim
            else ["W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv"]
        )
        r_c: Dict[str, Any] = {}
        for nm in cands:
            if nm not in br:
                continue
            V = torch.from_numpy(br[nm]).to(device=device, dtype=torch.float32)
            pz = _apply_proj_3d(ch_zop_a, V, "P")
            ipz = _apply_proj_3d(ch_zop_a, V, "I_minus_P")
            ipz_em = _apply_proj_3d(ch_zop_a, V, "I_minus_P_em")
            r_c[nm] = {
                "Pz_op": _eval_chain_macro(pz, top8_a_np, with_probes=is_prim),
                "I_minus_P_z_op": _eval_chain_macro(ipz, top8_a_np, with_probes=is_prim),
                "ctx_plus_Pz_op": _eval_chain_macro(torch.cat([ch_zctx_a, pz], -1), top8_a_np, with_probes=is_prim),
                "ctx_plus_I_minus_P_z_op": _eval_chain_macro(torch.cat([ch_zctx_a, ipz], -1), top8_a_np, with_probes=is_prim),
                "ctx_plus_I_minus_P_z_op_em": _eval_chain_macro(torch.cat([ch_zctx_a, ipz_em], -1), top8_a_np, with_probes=False),
            }
            if is_prim:
                e_ip = r_c[nm]["I_minus_P_z_op"]
                e_pz = r_c[nm]["Pz_op"]
                print(
                    f"  [0C.2 Chain r={r:2d} {nm:13s}] SameBG: Pz={e_pz['same_bg_margin']:.4f} (I-P)z={e_ip['same_bg_margin']:.4f} | "
                    f"xSc: Pz={e_pz['xsc_map_pct']:.2f}% (I-P)z={e_ip['xsc_map_pct']:.2f}% | "
                    f"StgF1: Pz={e_pz['stage_f1_pct']:.1f}% (I-P)z={e_ip['stage_f1_pct']:.1f}%",
                    flush=True,
                )
        # 20-seed random orth control on Chain Val
        ro_pz, ro_ip = [], []
        for si in range(N_RAND_ORTH_SEEDS):
            Vr = torch.from_numpy(br["rand_orth"][si]).to(device=device, dtype=torch.float32)
            ro_pz.append(_eval_chain_macro(_apply_proj_3d(ch_zop_a, Vr, "P"), top8_a_np, with_probes=(is_prim and si < 5)))
            ro_ip.append(_eval_chain_macro(_apply_proj_3d(ch_zop_a, Vr, "I_minus_P"), top8_a_np, with_probes=(is_prim and si < 5)))

        def _agg_ch(lst):
            out_m = {
                k: {"mean": round(float(np.mean([x[k] for x in lst if x[k] is not None])), 4),
                    "std": round(float(np.std([x[k] for x in lst if x[k] is not None])), 4)}
                for k in ("same_bg_margin", "xpos_r1_pct", "xsc_map_pct", "xobj_map_pct")
            }
            if "stage_f1_pct" in lst[0]:
                sl = [x["stage_f1_pct"] for x in lst if "stage_f1_pct" in x]
                out_m["stage_f1_pct_mean"] = round(float(np.mean(sl)), 2)
                out_m["stage_f1_pct_std"] = round(float(np.std(sl)), 2)
            return out_m

        r_c["rand_orth_20"] = {"Pz_op": _agg_ch(ro_pz), "I_minus_P_z_op": _agg_ch(ro_ip)}
        chain_by_rank[str(r)] = r_c

    print(f"[0C.2 Chain DONE] ({time.monotonic()-t0:.1f}s)", flush=True)
    return {"baselines": chain_baselines, "by_rank": chain_by_rank}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=("all", "d63_a", "d63_b", "chain", "merge"))
    args = ap.parse_args()

    ensure_dirs()
    t0 = time.monotonic()
    seed_everything(DEFAULT_SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    bundle = torch.load(D101_P0B_DIR / "subspaces.pt", map_location="cpu", weights_only=False)
    bases = bundle["bases"]
    splits = bundle["splits"]
    energy_scale = float(bundle["energy_audit"]["combo_val_fit"]["scale_d10a_to_d3_ratio"])

    p0c1_cache = D101_P0C_DIR / "phase0c1_cache.json"
    p_d63_a = D101_P0C_DIR / "phase0c2_d63_a.json"
    p_d63_b = D101_P0C_DIR / "phase0c2_d63_b.json"
    p_chain = D101_P0C_DIR / "phase0c2_chain.json"
    p_combo_xt = D101_P0C_DIR / "phase0c2_combo_xt.json"

    if args.part == "d63_a":
        d63_a = run_0c2_d63(bases, energy_scale, device, d63_ranks=(8, 16, 64), do_d63_base=True)
        atomic_write_json(d63_a, p_d63_a)
        print(f"[Saved {p_d63_a}]", flush=True)
        return

    if args.part == "d63_b":
        d63_b = run_0c2_d63(bases, energy_scale, device, d63_ranks=(32, 128), do_d63_base=False)
        atomic_write_json(d63_b, p_d63_b)
        print(f"[Saved {p_d63_b}]", flush=True)
        return

    if args.part == "chain":
        combo = load_combo_val_dataset()
        N_co = combo["N"]
        def _enc_c(ckpt_path):
            enc = load_frozen_local_encoder(ckpt_path, device=device)
            zc = torch.empty((N_co, 32, CTX_DIM), dtype=torch.float32)
            zo = torch.empty((N_co, 32, OP_DIM), dtype=torch.float32)
            with torch.inference_mode():
                for s in range(0, N_co, 256):
                    e = min(s + 256, N_co)
                    cc = combo["clip_curr"][s:e].to(device=device, dtype=torch.float32)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        b = enc(cc)
                    zc[s:e] = b[:, :, :CTX_DIM].float().cpu()
                    zo[s:e] = b[:, :, CTX_DIM:].float().cpu()
            del enc
            torch.cuda.empty_cache()
            return zc.to(device), zo.to(device)
        z_ctx_co, z_op_co = _enc_c(MODELS["d10_diff"]["encoder_ckpt"])
        z_ctx_co_d3, z_op_co_d3 = _enc_c(MODELS["d3_cell_reuse"]["encoder_ckpt"])

        co_ep = combo["ep_gid"].astype(np.int64)
        co_task = combo["task_id"].astype(np.int64)
        co_stg = combo["stage_idx"].astype(np.int64)
        co_act_proxy = np.concatenate(
            [combo["phys"]["mid_ee_disp_3d"], combo["phys"]["mid_ee_vel_3d"],
             combo["phys"]["macro_grip_state"], combo["phys"]["micro_descent_vz"]],
            axis=1,
        ).astype(np.float32)
        co_act_proxy = (co_act_proxy - co_act_proxy.mean(0, keepdims=True)) / np.maximum(co_act_proxy.std(0, keepdims=True), 1e-6)
        co_gb = ((co_stg >= 2) & (co_stg <= 3)).astype(np.int64)
        co_ep_tr = (co_ep % 2) == 0
        co_ep_te = ~co_ep_tr

        def _eval_combo_xtask(Z_3d: torch.Tensor, *, with_f1: bool = True) -> Dict[str, Any]:
            Z_np = Z_3d.reshape(N_co, -1).cpu().numpy()
            xt = compute_retrieval_map_r1(
                Z_np, ep_id=co_ep, group_excl=co_task, stage=co_stg, grip_bin=co_gb, act_flat=co_act_proxy, device=device
            )
            out_xt: Dict[str, Any] = {"xtask_map_pct": xt["mAP_pct"], "xtask_r1_pct": xt["R1_pct"]}
            if with_f1:
                Z_t = Z_3d.reshape(N_co, -1).float().detach()
                mu = Z_t[co_ep_tr].mean(0, keepdim=True)
                rms = (Z_t[co_ep_tr] - mu).square().mean().sqrt().clamp_min(1e-5)
                Ztr_n = ((Z_t[co_ep_tr] - mu) / rms).detach()
                Zte_n = ((Z_t[co_ep_te] - mu) / rms).detach()
                with torch.enable_grad():
                    torch.manual_seed(42)
                    clf = torch.nn.Linear(Ztr_n.shape[1], 5).to(device)
                    opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-2)
                    y_t = torch.from_numpy(co_stg[co_ep_tr]).to(device)
                    for _ in range(80):
                        opt.zero_grad(set_to_none=True)
                        F.cross_entropy(clf(Ztr_n), y_t).backward()
                        opt.step()
                with torch.no_grad():
                    p = clf(Zte_n).argmax(dim=-1).cpu().numpy()
                out_xt["combo_stage_f1_pct"] = round(100.0 * compute_macro_f1(co_stg[co_ep_te], p, 5), 2)
            return out_xt

        combo_xt_res: Dict[str, Any] = {"baselines": {}, "by_rank": {}}
        for tag, Z3d in (
            ("d3_z_op", z_op_co_d3), ("d3_z_ctx", z_ctx_co_d3), ("d3_full", torch.cat([z_ctx_co_d3, z_op_co_d3], -1)),
            ("d10a_z_op", z_op_co), ("d10a_z_ctx", z_ctx_co), ("d10a_full", torch.cat([z_ctx_co, z_op_co], -1)),
            ("d10a_full_d3scale", torch.cat([z_ctx_co, energy_scale * z_op_co], -1)),
        ):
            combo_xt_res["baselines"][tag] = _eval_combo_xtask(Z3d, with_f1=True)
            print(f"  [0C.2 Combo base:{tag:17s}] xTask mAP={combo_xt_res['baselines'][tag]['xtask_map_pct']:.2f}% StgF1={combo_xt_res['baselines'][tag]['combo_stage_f1_pct']:.2f}%", flush=True)
        for r in PRIMARY_RANKS:
            br = bases[r]
            r_xt = {}
            for nm in ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar", "diff_low_sv"):
                V = torch.from_numpy(br[nm]).to(device=device, dtype=torch.float32)
                pz = _apply_proj_3d(z_op_co, V, "P")
                ipz = _apply_proj_3d(z_op_co, V, "I_minus_P")
                r_xt[nm] = {
                    "Pz_op": _eval_combo_xtask(pz, with_f1=True),
                    "I_minus_P_z_op": _eval_combo_xtask(ipz, with_f1=True),
                    "ctx_plus_Pz_op": _eval_combo_xtask(torch.cat([z_ctx_co, pz], -1), with_f1=True),
                    "ctx_plus_I_minus_P_z_op": _eval_combo_xtask(torch.cat([z_ctx_co, ipz], -1), with_f1=True),
                }
            ro_p, ro_i = [], []
            for si in range(5):
                Vr = torch.from_numpy(br["rand_orth"][si]).to(device=device, dtype=torch.float32)
                ro_p.append(_eval_combo_xtask(_apply_proj_3d(z_op_co, Vr, "P"), with_f1=True))
                ro_i.append(_eval_combo_xtask(_apply_proj_3d(z_op_co, Vr, "I_minus_P"), with_f1=True))
            r_xt["rand_orth_5"] = {
                "Pz_op": {k: round(float(np.mean([x[k] for x in ro_p])), 2) for k in ("xtask_map_pct", "xtask_r1_pct", "combo_stage_f1_pct")},
                "I_minus_P_z_op": {k: round(float(np.mean([x[k] for x in ro_i])), 2) for k in ("xtask_map_pct", "xtask_r1_pct", "combo_stage_f1_pct")},
            }
            combo_xt_res["by_rank"][str(r)] = r_xt
        atomic_write_json(combo_xt_res, p_combo_xt)
        del z_ctx_co, z_op_co, z_ctx_co_d3, z_op_co_d3, combo
        torch.cuda.empty_cache()

        ch_res = run_0c2_chain(bases, splits, energy_scale, device)
        atomic_write_json(ch_res, p_chain)
        print(f"[Saved {p_combo_xt} and {p_chain}]", flush=True)
        return

    if args.part == "merge":
        with open(p0c1_cache) as f:
            res_0c1 = json.load(f)
        with open(p_d63_a) as f:
            da = json.load(f)
        with open(p_d63_b) as f:
            db = json.load(f)
        with open(p_chain) as f:
            ch_res = json.load(f)
        with open(p_combo_xt) as f:
            combo_xt_res = json.load(f)
        d63_merged = {
            "baselines": da["baselines"],
            "by_rank": {**da["by_rank"], **db["by_rank"]},
        }
        res_0c2 = {"d63": d63_merged, "chain": ch_res, "combo_xtask": combo_xt_res}
    else:
        combo = load_combo_val_dataset()
        N = combo["N"]
        co_wa = torch.empty((N, 32), dtype=torch.float32)
        for s in range(0, N, 256):
            e = min(s + 256, N)
            wa, _, _ = compute_curr_fg_weights(combo["clip_curr"][s:e].to(device=device, dtype=torch.float32))
            co_wa[s:e] = wa.cpu()
        co_wa = co_wa.to(device)
        def _enc(ckpt_path):
            enc = load_frozen_local_encoder(ckpt_path, device=device)
            zc = torch.empty((N, 32, CTX_DIM), dtype=torch.float32)
            zo = torch.empty((N, 32, OP_DIM), dtype=torch.float32)
            with torch.inference_mode():
                for s in range(0, N, 256):
                    e = min(s + 256, N)
                    cc = combo["clip_curr"][s:e].to(device=device, dtype=torch.float32)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        b = enc(cc)
                    zc[s:e] = b[:, :, :CTX_DIM].float().cpu()
                    zo[s:e] = b[:, :, CTX_DIM:].float().cpu()
            del enc
            torch.cuda.empty_cache()
            return zc.to(device), zo.to(device)
        z_ctx_co, z_op_co = _enc(MODELS["d10_diff"]["encoder_ckpt"])
        z_ctx_co_d3, z_op_co_d3 = _enc(MODELS["d3_cell_reuse"]["encoder_ckpt"])
        if p0c1_cache.exists():
            with open(p0c1_cache) as f:
                res_0c1 = json.load(f)
        else:
            res_0c1 = run_0c1_local_execution(combo, z_ctx_co, z_op_co, z_ctx_co_d3, z_op_co_d3, co_wa, bases, splits, energy_scale, device)
            atomic_write_json(res_0c1, p0c1_cache)
        del z_ctx_co, z_op_co, z_ctx_co_d3, z_op_co_d3, co_wa, combo
        torch.cuda.empty_cache()
        res_0c2 = {
            "d63": run_0c2_d63(bases, energy_scale, device),
            "chain": run_0c2_chain(bases, splits, energy_scale, device),
        }

    # 0C.3 Bidirectional Verification Checklist for Primary Ranks r=16, 32
    def _micro3(mm_dict: Dict[str, Any]) -> float:
        kt = mm_dict["key_targets"]
        return float(np.mean([kt["micro_descent_vz"]["all"], kt["micro_decel_resid"]["all"], kt["micro_container_type"]["all"]]))

    verif: Dict[str, Any] = {}
    for r in PRIMARY_RANKS:
        rs = str(r)
        v_r = {}
        r1_ro = res_0c1["by_rank"][rs]["rand_orth_20"]
        r2_d63_ro = res_0c2["d63"]["by_rank"][rs]["rand_orth_20"]
        r2_ch_ro = res_0c2["chain"]["by_rank"][rs]["rand_orth_20"]
        base_mic3 = _micro3(res_0c1["baselines"]["d10a_z_op"]["diff_4regimes"]["macro_mid_micro"])
        base_vz_res = res_0c1["baselines"]["d10a_z_op"]["diff_4regimes"]["same_task_same_stage_resid_r2"]["micro_descent_vz"]
        base_sw = res_0c2["d63"]["baselines"]["d10a_z_op"]["all_heldout"]["bal3_all_switch"]
        base_sbg = res_0c2["chain"]["baselines"]["d10a_z_op"]["same_bg_margin"]
        for nm in ("W_coarse", "W_mid", "W_fine_ssm", "W_fine_vis", "W_fine", "W_joint", "pca_top", "pca_eqvar"):
            e1 = res_0c1["by_rank"][rs][nm]
            e2_d63 = res_0c2["d63"]["by_rank"][rs][nm]
            e2_ch = res_0c2["chain"]["by_rank"][rs][nm]
            pz_mic3 = _micro3(e1["Pz_op"]["diff_4regimes"]["macro_mid_micro"])
            ip_mic3 = _micro3(e1["I_minus_P_z_op"]["diff_4regimes"]["macro_mid_micro"])
            pz_vz_res = e1["Pz_op"]["diff_4regimes"]["same_task_same_stage_resid_r2"]["micro_descent_vz"]
            ip_vz_res = e1["I_minus_P_z_op"]["diff_4regimes"]["same_task_same_stage_resid_r2"]["micro_descent_vz"]
            ro_pz_mic3 = r1_ro["Pz_op"]["micro_all"]["mean"]
            ro_ip_mic3 = r1_ro["I_minus_P_z_op"]["micro_all"]["mean"]
            ro_pz_vz_res = r1_ro["Pz_op"]["same_task_same_stage_resid_r2"]["micro_descent_vz"]["mean"]
            ip_sw = e2_d63["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]
            ro_ip_sw = r2_d63_ro["I_minus_P_z_op"]["all_heldout"]["bal3_all_switch"]["mean"]
            ip_sbg = e2_ch["I_minus_P_z_op"]["same_bg_margin"]
            ro_ip_sbg = r2_ch_ro["I_minus_P_z_op"]["same_bg_margin"]["mean"]
            v_r[nm] = {
                "c1_Pz_micro3_vs_rand": round(pz_mic3 - ro_pz_mic3, 4),
                "c1_Pz_vz_resid_vs_rand": round(pz_vz_res - ro_pz_vz_res, 4),
                "c2_remove_P_micro3_drop": round(ip_mic3 - base_mic3, 4),
                "c2_remove_P_micro3_vs_rand": round(ip_mic3 - ro_ip_mic3, 4),
                "c2_remove_P_vz_resid_drop": round(ip_vz_res - base_vz_res, 4),
                "c3_remove_P_d63_sw_gain": round(ip_sw - base_sw, 4),
                "c3_remove_P_d63_sw_vs_rand": round(ip_sw - ro_ip_sw, 4),
                "c3_remove_P_chain_sbg_gain": round(ip_sbg - base_sbg, 4),
                "c3_remove_P_chain_sbg_vs_rand": round(ip_sbg - ro_ip_sbg, 4),
                "c5_xsc_holdout_sbg": e2_ch["I_minus_P_z_op"].get("xsc_holdout_same_bg_margin"),
            }
        verif[rs] = v_r

    out = {
        "strict_val_fit_only": True,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "energy_scale_d10a_to_d3": energy_scale,
        "phase0c1_local_exec": res_0c1,
        "phase0c2_macro_addressing": res_0c2,
        "phase0c3_bidirectional_verif": verif,
    }
    out_path = D101_P0C_DIR / "phase0c_separability.json"
    atomic_write_json(out, out_path)
    print("\n=== PHASE 0C.3 BIDIRECTIONAL VERIFICATION (r=32) ===")
    print(json.dumps(verif["32"], indent=2), flush=True)
    print(f"[Phase 0C DONE] Saved -> {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
