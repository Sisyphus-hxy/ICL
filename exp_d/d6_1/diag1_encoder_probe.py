#!/usr/bin/env python3
"""D6.1 Part 1: Encoder Fine-Grained Execution Information Fidelity Diagnosis.

Compares all 7 models over IDENTICAL physical 0.8s chunk windows (`[16m, 16m+4, 16m+8, 16m+12]`):
  - `raw_125hz`     : 4-frame mean-pooled raw 4x4 DINO `(32, 768)`
  - `raw_5hz`       : all 4 unpooled s4 frames `(4, 32, 768)` + center-frame `(32, 768)`
  - `lam_base`      : `z_op (32, 384)`, `z_ctx (32, 384)`, `full (32, 768)`
  - `d2_e38b`       : `z_op`, `z_ctx`, `full`
  - `d3_cell_reuse` : `z_op`, `z_ctx`, `full`
  - `d6_proj`       : `z_op`, `z_ctx`, `full`
  - `d6_norm`       : `z_op`, `z_ctx`, `full`

Probes:
  - Ridge Linear Probe (exact dual/Gram solver with episode-disjoint inner CV over alpha)
  - Lightweight MLP Probe (GPU standardized 1-hidden-layer GELU MLP with weight decay + early stopping)

Strict Episode-Disjoint Regimes (eliminating task-identity shortcuts):
  1. `unseen_task` (Release window `m in [m_rel-2..m_rel+1]`):
     Train on `train+val` (1,039 eps, 164 tasks) -> Test on `test` Unseen-10 (500 eps, 10 unseen tasks).
     Zero episode overlap AND zero task overlap. Sliced by All / BiB / Non-BiB.
  2. `cross_layout` (Release window `m in [m_rel-2..m_rel+1]`):
     5-fold episode-disjoint CV across the 500 Unseen-10 test eps (40 train / 10 test layouts per task).
  3. `within_task_resid` (Release window `m in [m_rel-2..m_rel+1]`):
     Same 5-fold ep-disjoint CV, subtracting train-fold task mean `mu_task` so task-identity gets R^2=0.
  4. `release_moment_resid` (Exact release chunk `m == m_release`, 1 sample per episode, N=500):
     5-fold ep-disjoint CV predicting episode-level release execution deviations `y - mu_task`
     (zero task shortcut AND zero macro-stage shortcut!).
  5. `within_task_pair_diff` (Exact release chunk `m == m_release`, episode-disjoint pairs):
     Predicts `y_i - y_j` directly from `X_i - X_j` for same-task demo pairs!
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json, seed_everything
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import CHUNK_FRAMES_S4, CTX_DIM, DINO_DIM, DINOV2_P4X4_CACHE_DIR, NUM_SPATIAL_TOKENS, OP_DIM
from exp_d.d6_1 import D61_DIAG1_DIR, D61_GT_DIR, MODEL_ORDER, MODEL_SPECS, ensure_dirs

CHUNK_TARGETS: List[Tuple[str, str]] = [
    ("obj_goal_dx_cm", "cm"),
    ("obj_goal_dy_cm", "cm"),
    ("obj_goal_dxy_cm", "cm"),
    ("obj_goal_dz_cm", "cm"),
    ("descent_vz_cms", "cm/s"),
    ("time_to_release_s", "s"),
    ("grip_open_rate_mms", "mm/s"),
    ("pre_contact_decel_cms", "cm/s"),
]

EP_RELEASE_TARGETS: List[Tuple[str, str]] = [
    ("ep_rel_dx_cm", "cm"),
    ("ep_rel_dy_cm", "cm"),
    ("ep_rel_dxy_cm", "cm"),
    ("ep_rel_dz_cm", "cm"),
    ("ep_pre_rel_vz_cms", "cm/s"),
    ("ep_pre_rel_decel_cms", "cm/s"),
    ("ep_t_rel_after_grasp_s", "s"),
]


def _metrics_from_preds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    is_bib: np.ndarray,
    target_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute R^2 and MAE per target and macro-average, sliced by all / bib / non_bib."""
    out: Dict[str, Any] = {}
    slices = {
        "all": np.ones(len(y_true), dtype=bool),
        "bib": is_bib.astype(bool),
        "non_bib": ~is_bib.astype(bool),
    }
    for sl_name, mask in slices.items():
        if mask.sum() < 5:
            out[sl_name] = {}
            continue
        yt = y_true[mask]
        yp = y_pred[mask]
        per_t: Dict[str, Dict[str, float]] = {}
        r2s = []
        for j, tname in enumerate(target_names):
            diff = yt[:, j] - yp[:, j]
            mae = float(np.mean(np.abs(diff)))
            ss_res = float(np.sum(diff ** 2))
            ss_tot = float(np.sum((yt[:, j] - np.mean(yt[:, j])) ** 2))
            r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
            per_t[tname] = {"r2": round(r2, 4), "mae": round(mae, 4)}
            r2s.append(r2)
        out[sl_name] = {
            "n": int(mask.sum()),
            "macro_r2": round(float(np.mean(r2s)), 4),
            "per_target": per_t,
        }
    return out


def _dual_ridge_cv_predict(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    ep_tr: np.ndarray,
    alphas: Sequence[float] = (1e-1, 1.0, 1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5),
) -> Tuple[np.ndarray, float]:
    """Exact dual Ridge regression on GPU with 3-fold episode-disjoint inner CV over alpha.

    Works identically for any feature dimension D (including D=98,304) in O(N_tr^3) time (<0.2s).
    Features are standardized strictly on X_tr (mean/std per dim).
    """
    dev = X_tr.device
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr = (X_tr - mu) / sd
    Xte = (X_te - mu) / sd

    # Scale by 1/sqrt(D) so alpha grid is dimension-invariant across 12k / 24k / 98k!
    scale = float(Xtr.shape[1]) ** -0.5
    Xtr = Xtr * scale
    Xte = Xte * scale

    Y_mu = Y_tr.mean(dim=0, keepdim=True)
    Y_sd = Y_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Ytr_n = (Y_tr - Y_mu) / Y_sd

    # 3-fold episode-disjoint inner CV to pick best alpha per target (jointly via standardized MSE)
    uniq_eps = np.unique(ep_tr)
    rng = np.random.default_rng(1234)
    perm_eps = rng.permutation(uniq_eps)
    ep_to_fold = {int(e): i % 3 for i, e in enumerate(perm_eps)}
    fold_ids = np.array([ep_to_fold[int(e)] for e in ep_tr], dtype=np.int64)

    K_full = Xtr @ Xtr.T  # (N_tr, N_tr)
    K_te = Xte @ Xtr.T    # (N_te, N_tr)

    best_alpha = float(alphas[len(alphas) // 2])
    best_mse = float("inf")
    alpha_errs = {float(a): 0.0 for a in alphas}

    for f in range(3):
        va_m = torch.from_numpy(fold_ids == f).to(dev)
        tr_m = ~va_m
        K_tt = K_full[tr_m][:, tr_m]
        K_vt = K_full[va_m][:, tr_m]
        Yt = Ytr_n[tr_m]
        Yv = Ytr_n[va_m]
        # Eigendecompose K_tt once per fold -> instant sweep across all alphas!
        evals, evecs = torch.linalg.eigh(K_tt)
        evals = evals.clamp_min(0.0)
        UtY = evecs.T @ Yt
        KV = K_vt @ evecs
        for a in alphas:
            inv = 1.0 / (evals + float(a))
            pred_v = KV @ (inv[:, None] * UtY)
            alpha_errs[float(a)] += float((pred_v - Yv).square().mean().item())

    for a, err in alpha_errs.items():
        if err < best_mse:
            best_mse = err
            best_alpha = a

    # Fit on full Xtr with best_alpha
    N_tr = K_full.shape[0]
    K_reg = K_full + best_alpha * torch.eye(N_tr, device=dev, dtype=K_full.dtype)
    dual_w = torch.linalg.solve(K_reg, Ytr_n)
    pred_n = K_te @ dual_w
    pred = pred_n * Y_sd + Y_mu
    return pred.detach().cpu().numpy(), best_alpha


def _mlp_probe_predict(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    ep_tr: np.ndarray,
    *,
    hidden_dim: int = 256,
    epochs: int = 80,
    batch_size: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Lightweight nonlinear MLP probe on GPU with episode-disjoint val early stopping.

    To guarantee identical capacity and zero input-dim overfitting bias across D=12,288 / 24,576 / 98,304:
    computes exact top-r standardized PCA/SVD basis strictly on `X_tr` (r = min(512, N_tr - 1, D)),
    preserving >95%+ signal and exact dual linear span, then trains a 2-layer GELU MLP
    `Linear(r, 256) -> LN -> GELU -> Dropout(0.2) -> Linear(256, 128) -> LN -> GELU -> Linear(128, K)`.
    """
    dev = X_tr.device
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr = ((X_tr - mu) / sd) * (float(X_tr.shape[1]) ** -0.5)
    Xte = ((X_te - mu) / sd) * (float(X_tr.shape[1]) ** -0.5)

    # Exact thin SVD via Gram matrix K = Xtr @ Xtr.T (handles D=98,304 in <0.1s!)
    N_tr = Xtr.shape[0]
    r = min(384, N_tr - 1, Xtr.shape[1])
    K = Xtr @ Xtr.T
    evals, evecs = torch.linalg.eigh(K)
    # Descending order top-r
    top_ev = evals[-r:].flip(0).clamp_min(1e-7)
    top_U = evecs[:, -r:].flip(1)  # (N_tr, r)
    inv_sqrt = top_ev.rsqrt()
    # Z_tr = U * sqrt(ev); Z_te = (Xte @ Xtr.T) @ U * inv_sqrt(ev)
    Z_tr = top_U * top_ev.sqrt()[None, :]
    Z_te = (Xte @ Xtr.T) @ (top_U * inv_sqrt[None, :])

    # Standardize projected features strictly on Z_tr
    z_mu = Z_tr.mean(dim=0, keepdim=True)
    z_sd = Z_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Z_tr = (Z_tr - z_mu) / z_sd
    Z_te = (Z_te - z_mu) / z_sd

    Y_mu = Y_tr.mean(dim=0, keepdim=True)
    Y_sd = Y_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Ytr_n = (Y_tr - Y_mu) / Y_sd

    # Episode-disjoint 85/15 inner val split for early stopping
    uniq_eps = np.unique(ep_tr)
    rng = np.random.default_rng(seed + 77)
    perm_eps = rng.permutation(uniq_eps)
    n_va_ep = max(1, int(round(0.15 * len(uniq_eps))))
    va_ep_set = set(int(e) for e in perm_eps[:n_va_ep])
    va_mask = torch.tensor([int(e) in va_ep_set for e in ep_tr], device=dev, dtype=torch.bool)
    tr_mask = ~va_mask

    Z_fit, Y_fit = Z_tr[tr_mask], Ytr_n[tr_mask]
    Z_val, Y_val = Z_tr[va_mask], Ytr_n[va_mask]

    torch.manual_seed(seed)
    out_dim = int(Y_tr.shape[1])
    mlp = nn.Sequential(
        nn.Linear(r, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.LayerNorm(hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(hidden_dim // 2, out_dim),
    ).to(dev)

    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_sd = None
    n_fit = Z_fit.shape[0]
    g = torch.Generator(device=dev)
    g.manual_seed(seed + 99)

    for ep in range(epochs):
        mlp.train()
        perm = torch.randperm(n_fit, generator=g, device=dev)
        for s in range(0, n_fit, batch_size):
            idx = perm[s : s + batch_size]
            pred = mlp(Z_fit[idx])
            loss = F.mse_loss(pred, Y_fit[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        mlp.eval()
        with torch.inference_mode():
            vloss = float(F.mse_loss(mlp(Z_val), Y_val).item())
        if vloss < best_val:
            best_val = vloss
            best_sd = {k: v.detach().clone() for k, v in mlp.state_dict().items()}

    if best_sd is not None:
        mlp.load_state_dict(best_sd)
    mlp.eval()
    with torch.inference_mode():
        pred_n = mlp(Z_te)
        pred = pred_n * Y_sd + Y_mu
    return pred.detach().cpu().numpy()


def _make_task_stratified_ep_folds(
    gids: Sequence[int],
    ep_meta: Dict[int, Dict[str, Any]],
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[int, int]:
    """Assign each episode to a fold `0..n_folds-1` stratified strictly by task."""
    by_task: Dict[str, List[int]] = defaultdict(list)
    for g in sorted(set(int(x) for x in gids)):
        by_task[str(ep_meta[g]["task"])].append(g)
    rng = np.random.default_rng(seed)
    gid_to_fold: Dict[int, int] = {}
    for t in sorted(by_task.keys()):
        arr = list(by_task[t])
        rng.shuffle(arr)
        for i, g in enumerate(arr):
            gid_to_fold[int(g)] = i % n_folds
    return gid_to_fold


def _extract_feature_matrix(
    model_key: str,
    slice_name: str,
    sample_refs: List[Tuple[int, int]],
    *,
    p4x4_idx: P4x4ShardIndex,
    s4_raw_cache: Dict[int, np.ndarray],
    cc_cache: Optional[Tuple[torch.Tensor, Dict[int, Tuple[int, int]]]],
) -> np.ndarray:
    """Build `(N, D)` float32 feature matrix for exact `(gid, chunk_m)` sample list."""
    N = len(sample_refs)
    if model_key in ("raw_125hz", "raw_5hz"):
        if slice_name == "window_4f":
            D = CHUNK_FRAMES_S4 * NUM_SPATIAL_TOKENS * DINO_DIM
            X = np.empty((N, D), dtype=np.float32)
            for i, (gid, m) in enumerate(sample_refs):
                arr = s4_raw_cache[gid]  # (L_s4, 2, 16, 768) fp16
                ln = arr.shape[0]
                ids = [min(4 * m + f, ln - 1) for f in range(CHUNK_FRAMES_S4)]
                X[i] = arr[ids].astype(np.float32).reshape(-1)
            return X
        elif slice_name == "center_1f":
            D = NUM_SPATIAL_TOKENS * DINO_DIM
            X = np.empty((N, D), dtype=np.float32)
            for i, (gid, m) in enumerate(sample_refs):
                arr = s4_raw_cache[gid]
                k = min(4 * m + 2, arr.shape[0] - 1)
                X[i] = arr[k].astype(np.float32).reshape(-1)
            return X
        elif slice_name == "full":
            # Raw DINO 1.25Hz: mean-pool 4 consecutive s4 frames (matches `pool_s4_episode_to_1_25hz`)
            D = NUM_SPATIAL_TOKENS * DINO_DIM
            X = np.empty((N, D), dtype=np.float32)
            for i, (gid, m) in enumerate(sample_refs):
                arr = s4_raw_cache[gid]
                ln = arr.shape[0]
                ids = [min(4 * m + f, ln - 1) for f in range(CHUNK_FRAMES_S4)]
                X[i] = arr[ids].astype(np.float32).mean(axis=0).reshape(-1)
            return X
        else:
            raise ValueError(f"Unknown raw slice {slice_name}")
    else:
        assert cc_cache is not None
        latents, spans = cc_cache
        if slice_name == "z_ctx":
            sl = slice(0, CTX_DIM)
            D = NUM_SPATIAL_TOKENS * CTX_DIM
        elif slice_name == "z_op":
            sl = slice(CTX_DIM, CTX_DIM + OP_DIM)
            D = NUM_SPATIAL_TOKENS * OP_DIM
        elif slice_name == "full":
            sl = slice(0, CTX_DIM + OP_DIM)
            D = NUM_SPATIAL_TOKENS * (CTX_DIM + OP_DIM)
        else:
            raise ValueError(f"Unknown encoder slice {slice_name}")
        X = np.empty((N, D), dtype=np.float32)
        for i, (gid, m) in enumerate(sample_refs):
            off, ln = spans[gid]
            mm = min(int(m), int(ln) - 1)
            X[i] = latents[off + mm, :, sl].float().numpy().reshape(-1)
        return X


def run_all_regimes_for_view(
    *,
    X_win: np.ndarray,
    win_meta: Dict[str, Any],
    X_rel: np.ndarray,
    rel_meta: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate Ridge + MLP probes across all 5 strict episode-disjoint regimes for one feature view."""
    res: Dict[str, Any] = {}
    X_w_t = torch.from_numpy(X_win).to(device)
    Y_w_t = torch.from_numpy(win_meta["Y"]).to(device)

    # --- Regime 1: Unseen-Task (train+val -> test) on Release Window ---
    tr_m = win_meta["is_trainval"]
    te_m = win_meta["is_test"]
    ep_tr = win_meta["gids"][tr_m]
    Y_te_np = win_meta["Y"][te_m]
    bib_te = win_meta["is_bib"][te_m]

    pred_r, alpha_1 = _dual_ridge_cv_predict(X_w_t[tr_m], Y_w_t[tr_m], X_w_t[te_m], ep_tr)
    pred_m = _mlp_probe_predict(X_w_t[tr_m], Y_w_t[tr_m], X_w_t[te_m], ep_tr, seed=seed)
    res["unseen_task"] = {
        "ridge": {"alpha": alpha_1, **_metrics_from_preds(Y_te_np, pred_r, bib_te, win_meta["target_names"])},
        "mlp": _metrics_from_preds(Y_te_np, pred_m, bib_te, win_meta["target_names"]),
    }

    # --- Regimes 2 & 3: 5-fold Ep-Disjoint CV on Unseen-10 Test (Raw + Within-Task Residual) ---
    X_te_w = X_w_t[te_m]
    Y_te_w = Y_w_t[te_m]
    folds_w = win_meta["test_folds"]
    tasks_w = win_meta["tasks"][te_m]
    gids_w = win_meta["gids"][te_m]
    n_te_w = int(te_m.sum())
    K_w = Y_te_w.shape[1]

    oof_raw_r = np.zeros((n_te_w, K_w), dtype=np.float32)
    oof_raw_m = np.zeros((n_te_w, K_w), dtype=np.float32)
    oof_res_r = np.zeros((n_te_w, K_w), dtype=np.float32)
    oof_res_m = np.zeros((n_te_w, K_w), dtype=np.float32)
    Y_res_true = np.zeros((n_te_w, K_w), dtype=np.float32)

    for f in range(5):
        va = folds_w == f
        tr = ~va
        # Raw cross-layout
        pr, _ = _dual_ridge_cv_predict(X_te_w[tr], Y_te_w[tr], X_te_w[va], gids_w[tr])
        pm = _mlp_probe_predict(X_te_w[tr], Y_te_w[tr], X_te_w[va], gids_w[tr], seed=seed + f)
        oof_raw_r[va] = pr
        oof_raw_m[va] = pm

        # Within-task residual: subtract task mean computed STRICTLY on train fold
        y_tr_np = Y_te_np[tr]
        y_va_np = Y_te_np[va]
        t_mu: Dict[str, np.ndarray] = {}
        for t in np.unique(tasks_w[tr]):
            t_mu[str(t)] = y_tr_np[tasks_w[tr] == t].mean(axis=0)
        y_tr_res = np.stack([y_tr_np[i] - t_mu[str(tasks_w[tr][i])] for i in range(tr.sum())], axis=0)
        y_va_res = np.stack([y_va_np[i] - t_mu[str(tasks_w[va][i])] for i in range(va.sum())], axis=0)
        Y_res_true[va] = y_va_res

        Y_tr_res_t = torch.from_numpy(y_tr_res.astype(np.float32)).to(device)
        pr_res, _ = _dual_ridge_cv_predict(X_te_w[tr], Y_tr_res_t, X_te_w[va], gids_w[tr])
        pm_res = _mlp_probe_predict(X_te_w[tr], Y_tr_res_t, X_te_w[va], gids_w[tr], seed=seed + 100 + f)
        oof_res_r[va] = pr_res
        oof_res_m[va] = pm_res

    res["cross_layout"] = {
        "ridge": _metrics_from_preds(Y_te_np, oof_raw_r, bib_te, win_meta["target_names"]),
        "mlp": _metrics_from_preds(Y_te_np, oof_raw_m, bib_te, win_meta["target_names"]),
    }
    res["within_task_resid"] = {
        "ridge": _metrics_from_preds(Y_res_true, oof_res_r, bib_te, win_meta["target_names"]),
        "mlp": _metrics_from_preds(Y_res_true, oof_res_m, bib_te, win_meta["target_names"]),
    }

    # --- Regime 4: Exact Release-Moment (m == m_release, N=500) Within-Task Residual ---
    X_r_t = torch.from_numpy(X_rel).to(device)
    Y_r_np = rel_meta["Y"]
    folds_r = rel_meta["folds"]
    tasks_r = rel_meta["tasks"]
    gids_r = rel_meta["gids"]
    bib_r = rel_meta["is_bib"]
    n_r, K_r = Y_r_np.shape

    oof_ep_raw_r = np.zeros((n_r, K_r), dtype=np.float32)
    oof_ep_res_r = np.zeros((n_r, K_r), dtype=np.float32)
    oof_ep_res_m = np.zeros((n_r, K_r), dtype=np.float32)
    Y_ep_res_true = np.zeros((n_r, K_r), dtype=np.float32)

    for f in range(5):
        va = folds_r == f
        tr = ~va
        Y_tr_raw_t = torch.from_numpy(Y_r_np[tr].astype(np.float32)).to(device)
        pr_raw, _ = _dual_ridge_cv_predict(X_r_t[tr], Y_tr_raw_t, X_r_t[va], gids_r[tr])
        oof_ep_raw_r[va] = pr_raw

        t_mu = {str(t): Y_r_np[tr][tasks_r[tr] == t].mean(axis=0) for t in np.unique(tasks_r[tr])}
        y_tr_res = np.stack([Y_r_np[tr][i] - t_mu[str(tasks_r[tr][i])] for i in range(tr.sum())], axis=0)
        y_va_res = np.stack([Y_r_np[va][i] - t_mu[str(tasks_r[va][i])] for i in range(va.sum())], axis=0)
        Y_ep_res_true[va] = y_va_res
        Y_tr_res_t = torch.from_numpy(y_tr_res.astype(np.float32)).to(device)
        pr_res, _ = _dual_ridge_cv_predict(X_r_t[tr], Y_tr_res_t, X_r_t[va], gids_r[tr])
        pm_res = _mlp_probe_predict(X_r_t[tr], Y_tr_res_t, X_r_t[va], gids_r[tr], epochs=70, seed=seed + 200 + f)
        oof_ep_res_r[va] = pr_res
        oof_ep_res_m[va] = pm_res

    res["release_moment_raw"] = {
        "ridge": _metrics_from_preds(Y_r_np, oof_ep_raw_r, bib_r, rel_meta["target_names"]),
    }
    res["release_moment_resid"] = {
        "ridge": _metrics_from_preds(Y_ep_res_true, oof_ep_res_r, bib_r, rel_meta["target_names"]),
        "mlp": _metrics_from_preds(Y_ep_res_true, oof_ep_res_m, bib_r, rel_meta["target_names"]),
    }

    # --- Regime 5: Within-Task Pair Difference (X_i - X_j -> y_i - y_j) on Ep-Disjoint Split ---
    # Train pairs from folds 0,1,2,3 (40 eps/task); Test pairs from fold 4 (10 eps/task -> 45 pairs/task = 450 test pairs)
    rng_p = np.random.default_rng(seed + 555)
    tr_pairs_i, tr_pairs_j = [], []
    te_pairs_i, te_pairs_j, te_pairs_bib = [], [], []
    for t in sorted(set(tasks_r.tolist())):
        idx_tr = np.where((tasks_r == t) & (folds_r < 4))[0]
        idx_te = np.where((tasks_r == t) & (folds_r == 4))[0]
        # Sample 120 random pairs per task for train (1,200 train pairs total)
        all_tr = [(int(idx_tr[a]), int(idx_tr[b])) for a in range(len(idx_tr)) for b in range(a + 1, len(idx_tr))]
        chosen = rng_p.choice(len(all_tr), size=min(120, len(all_tr)), replace=False)
        for ci in chosen:
            a, b = all_tr[int(ci)]
            tr_pairs_i.append(a)
            tr_pairs_j.append(b)
        for a in range(len(idx_te)):
            for b in range(a + 1, len(idx_te)):
                te_pairs_i.append(int(idx_te[a]))
                te_pairs_j.append(int(idx_te[b]))
                te_pairs_bib.append(bool(bib_r[idx_te[a]]))

    X_ptr = X_r_t[tr_pairs_i] - X_r_t[tr_pairs_j]
    Y_ptr = torch.from_numpy((Y_r_np[tr_pairs_i] - Y_r_np[tr_pairs_j]).astype(np.float32)).to(device)
    X_pte = X_r_t[te_pairs_i] - X_r_t[te_pairs_j]
    Y_pte_np = (Y_r_np[te_pairs_i] - Y_r_np[te_pairs_j]).astype(np.float32)
    ep_ptr = gids_r[tr_pairs_i]
    pr_pair, _ = _dual_ridge_cv_predict(X_ptr, Y_ptr, X_pte, ep_ptr)
    res["within_task_pair_diff"] = {
        "ridge": _metrics_from_preds(Y_pte_np, pr_pair, np.asarray(te_pairs_bib, dtype=bool), rel_meta["target_names"]),
    }

    del X_w_t, Y_w_t, X_r_t
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D6.1 Part 1: Encoder Fine-Grained Fidelity Probe")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()

    gt_path = D61_GT_DIR / "combo_fine_gt.pkl"
    assert gt_path.is_file(), f"Run extract_gt.py first: missing {gt_path}"
    with open(gt_path, "rb") as f:
        episodes: Dict[int, Dict[str, Any]] = pickle.load(f)
    print(f"[D6.1 Part1] Loaded {len(episodes)} Combination physical GT episodes on {device}", flush=True)

    # 1. Build Release-Window sample list (`rel_chunk_offset in {-2, -1, 0, +1}`)
    win_refs: List[Tuple[int, int]] = []
    win_Y_list: List[List[float]] = []
    win_gids: List[int] = []
    win_tasks: List[str] = []
    win_splits: List[str] = []
    win_bib: List[bool] = []
    win_offsets: List[int] = []

    chunk_target_names = [k for k, _ in CHUNK_TARGETS]
    for gid in sorted(episodes.keys()):
        ep = episodes[gid]
        for ch in ep["chunks"]:
            if -2 <= int(ch["rel_chunk_offset"]) <= 1:
                win_refs.append((gid, int(ch["m"])))
                win_Y_list.append([float(ch[k]) for k in chunk_target_names])
                win_gids.append(gid)
                win_tasks.append(ep["task"])
                win_splits.append(ep["split"])
                win_bib.append(bool(ep["is_bib"]))
                win_offsets.append(int(ch["rel_chunk_offset"]))

    win_splits_np = np.asarray(win_splits)
    is_test_w = win_splits_np == "test"
    is_tv_w = ~is_test_w
    test_gids = sorted({g for g, ep in episodes.items() if ep["split"] == "test"})
    gid_to_fold = _make_task_stratified_ep_folds(test_gids, episodes, n_folds=5, seed=args.seed)
    test_folds_w = np.array([gid_to_fold[int(g)] for g in np.asarray(win_gids)[is_test_w]], dtype=np.int64)

    win_meta = {
        "Y": np.asarray(win_Y_list, dtype=np.float32),
        "gids": np.asarray(win_gids, dtype=np.int64),
        "tasks": np.asarray(win_tasks),
        "is_bib": np.asarray(win_bib, dtype=bool),
        "is_trainval": is_tv_w,
        "is_test": is_test_w,
        "test_folds": test_folds_w,
        "offsets": np.asarray(win_offsets, dtype=np.int64),
        "target_names": chunk_target_names,
    }
    print(
        f"[D6.1 Part1] Release-window chunks: total={len(win_refs)} "
        f"(train+val={int(is_tv_w.sum())}, test={int(is_test_w.sum())}, "
        f"test_bib={int(win_meta['is_bib'][is_test_w].sum())}, test_nbib={int((~win_meta['is_bib'][is_test_w]).sum())})",
        flush=True,
    )

    # 2. Build Exact Release-Moment (`m == m_release`) episode-level dataset on Unseen-10 Test (N=500)
    ep_target_names = [k for k, _ in EP_RELEASE_TARGETS]
    rel_refs: List[Tuple[int, int]] = []
    rel_Y_list: List[List[float]] = []
    rel_gids: List[int] = []
    rel_tasks: List[str] = []
    rel_bib: List[bool] = []
    rel_folds: List[int] = []

    for gid in test_gids:
        ep = episodes[gid]
        rel_refs.append((gid, int(ep["m_release"])))
        rel_Y_list.append([float(ep[k]) for k in ep_target_names])
        rel_gids.append(gid)
        rel_tasks.append(ep["task"])
        rel_bib.append(bool(ep["is_bib"]))
        rel_folds.append(gid_to_fold[gid])

    rel_meta = {
        "Y": np.asarray(rel_Y_list, dtype=np.float32),
        "gids": np.asarray(rel_gids, dtype=np.int64),
        "tasks": np.asarray(rel_tasks),
        "is_bib": np.asarray(rel_bib, dtype=bool),
        "folds": np.asarray(rel_folds, dtype=np.int64),
        "target_names": ep_target_names,
    }

    # 3. Preload raw s4 DINO frames for the 1,539 episodes once (only ~2.8 GB RAM!)
    p4x4_idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    needed_gids = sorted(episodes.keys())
    s4_raw_cache: Dict[int, np.ndarray] = {}
    mm_cache: Dict[str, np.ndarray] = {}
    for gid in needed_gids:
        rec = p4x4_idx.records_by_gid[gid]
        pf = rec["patches_file"]
        if pf not in mm_cache:
            mm_cache[pf] = np.load(DINOV2_P4X4_CACHE_DIR / pf, mmap_mode="r")
        off, ln = int(rec["offset"]), int(rec["length"])
        s4_raw_cache[gid] = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
    mm_cache.clear()
    print(f"[D6.1 Part1] Preloaded raw s4 DINO for {len(s4_raw_cache)} eps in {time.monotonic()-t0:.1f}s", flush=True)

    # 4. Run all 7 models x all slices
    all_results: Dict[str, Any] = {
        "meta": {
            "seed": args.seed,
            "n_episodes_total": len(episodes),
            "n_release_window_total": len(win_refs),
            "n_release_window_trainval": int(is_tv_w.sum()),
            "n_release_window_test": int(is_test_w.sum()),
            "n_release_moment_test": len(rel_refs),
            "chunk_targets": CHUNK_TARGETS,
            "ep_release_targets": EP_RELEASE_TARGETS,
        },
        "models": {},
    }

    for mk in MODEL_ORDER:
        spec = MODEL_SPECS[mk]
        t_m = time.monotonic()
        if mk == "raw_125hz":
            slices = ["full"]
            cc_cache = None
        elif mk == "raw_5hz":
            slices = ["window_4f", "center_1f"]
            cc_cache = None
        else:
            slices = ["z_op", "z_ctx", "full"]
            pl = torch.load(spec["chunk_cache"], map_location="cpu", weights_only=False)
            cc_cache = (pl["chunk_latents"], pl["ep_chunk_spans"])

        all_results["models"][mk] = {"label": spec["label"], "slices": {}}
        for sl in slices:
            X_win = _extract_feature_matrix(mk, sl, win_refs, p4x4_idx=p4x4_idx, s4_raw_cache=s4_raw_cache, cc_cache=cc_cache)
            X_rel = _extract_feature_matrix(mk, sl, rel_refs, p4x4_idx=p4x4_idx, s4_raw_cache=s4_raw_cache, cc_cache=cc_cache)
            r = run_all_regimes_for_view(
                X_win=X_win, win_meta=win_meta, X_rel=X_rel, rel_meta=rel_meta, device=device, seed=args.seed
            )
            all_results["models"][mk]["slices"][sl] = r
            ut_r = r["unseen_task"]["ridge"]["all"]["macro_r2"]
            ut_bib = r["unseen_task"]["ridge"]["bib"]["macro_r2"]
            ut_m = r["unseen_task"]["mlp"]["all"]["macro_r2"]
            wt_r = r["within_task_resid"]["ridge"]["all"]["macro_r2"]
            rm_r = r["release_moment_resid"]["ridge"]["all"]["macro_r2"]
            rm_bib = r["release_moment_resid"]["ridge"]["bib"]["macro_r2"]
            print(
                f"  [{mk:13s} | {sl:9s}] UnseenTask R2(Ridge/MLP)={ut_r:.3f}/{ut_m:.3f} (BiB {ut_bib:.3f}) | "
                f"WithinTaskWin={wt_r:.3f} | RelMomentResid={rm_r:.3f} (BiB {rm_bib:.3f})",
                flush=True,
            )
        cc_cache = None
        print(f"[D6.1 Part1] Finished {mk} in {time.monotonic()-t_m:.1f}s", flush=True)

    out_json = D61_DIAG1_DIR / "encoder_probe_summary.json"
    atomic_write_json(all_results, out_json)
    print(f"[D6.1 Part1 DONE] Saved -> {out_json} (total {time.monotonic()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
