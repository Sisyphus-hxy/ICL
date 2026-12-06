"""Step 3: Factorized Subspace Geometry, Linear Probes, Causal Ablation & Cross-Dataset Probe Transfer.

Strictly offline & frozen encoder (`z_op` 1536D loaded from cache).
Strictly separates:
  - Natural unsupervised clustering in Raw / Global-Centered / Per-Domain-Centered `z_op`
  - Linear decodability & linear-subspace neighborhood graphs via lightweight episode-disjoint probes

Analyses:
  1. Episode-disjoint Linear Probes for Motion, Interaction, Phase, Scene/Task, and Domain-ID
  2. Factorized Linear-Subspace kNN Graphs (G_probe_M, G_probe_I, G_probe_P) on identical held-out demos:
       - 3x3 Cross-Factor Retrieval Matrix (kNN@5, mAP, Cross-Scene mAP, Hard-Negative Intrusion@5)
       - Full 10x10 Neighbor Jaccard Overlap@10 & Adjacency Correlation matrix
         (Raw, GlobalCent, DomainCent, Probe-M, Probe-I, Probe-P, GT-M, GT-I, GT-P, Visual)
  3. Subspace Orthogonality & Principal Angles (Euclidean & Data-Covariance weighted)
  4. Spectral / PC Factor Attribution (PC 1..20 individual R^2 + Top-k PC cumulative & removal curves)
  5. Causal Linear Subspace Projection-Out Ablation (project out Motion / Interaction / Phase / PC1 / Domain)
  6. Token-Level (4 x 384D) Specialization Audit (Raw vs Domain-Centered inter-token cosine & per-token probes)
  7. Cross-Dataset Zero-Shot Linear Probe Transfer across all 6 directed pairs (Raw / GlobalCent / DomainCent)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from e5.train import atomic_write_json
from e29.eval_representation import compute_macro_f1

from . import (
    ALL_DATASETS,
    CACHE_DIR,
    DATASETS,
    METRICS_DIR,
    NUM_TOKENS,
    OP_DIM,
    REPR_MODES,
    ensure_dirs,
)
from .diagnose_knn_graphs import (
    _build_factor_pos_fns,
    _build_gt_sim_matrices,
    _compute_global_3ds_mean,
    _eval_factor_retrieval_and_hard_neg,
    _knn_jaccard_and_corr,
    _l2_norm,
    _load_pack,
    _prepare_reprs,
)


def _r2_np(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(axis=0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


def _fit_ridge_closed_form(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    alphas: Tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Closed-form GPU Ridge regression with internal 80/20 val selection over alphas.

    Returns `(Y_pred_te, W (D, C), b (C,), best_alpha)` in standardized X space or original X space.
    We keep X centered (`X - x_mean`), so `Y_pred = (X - x_mean) @ W + y_mean` directly defines
    the exact linear readout subspace `W` in `R^D`!
    """
    xt = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(Y_tr.astype(np.float32)).to(device)
    if yt.ndim == 1:
        yt = yt[:, None]
    xte = torch.from_numpy(X_te.astype(np.float32)).to(device)

    n = xt.shape[0]
    n_val = max(1, int(0.2 * n))
    # Deterministic split of train into sub-train / sub-val for alpha selection
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42), device="cpu").to(device)
    iv, it = perm[:n_val], perm[n_val:]

    x_st = xt[it]
    y_st = yt[it]
    xm_st = x_st.mean(dim=0, keepdim=True)
    ym_st = y_st.mean(dim=0, keepdim=True)
    xc_st = (x_st - xm_st).double()
    yc_st = (y_st - ym_st).double()
    xv_c = (xt[iv] - xm_st).double()
    yv = yt[iv].double()

    D = xt.shape[1]
    eye = torch.eye(D, device=device, dtype=torch.float64)
    xtx_st = xc_st.T @ xc_st
    xty_st = xc_st.T @ yc_st

    best_alpha = alphas[0]
    best_mse = float("inf")
    for a in alphas:
        W_try = torch.linalg.solve(xtx_st + float(a) * eye, xty_st)
        pred_v = xv_c @ W_try + ym_st.double()
        mse = float((pred_v - yv).square().mean().item())
        if mse < best_mse:
            best_mse = mse
            best_alpha = a

    # Refit on full X_tr with best_alpha
    xm = xt.mean(dim=0, keepdim=True)
    ym = yt.mean(dim=0, keepdim=True)
    xc = (xt - xm).double()
    yc = (yt - ym).double()
    W = torch.linalg.solve(xc.T @ xc + float(best_alpha) * eye, xc.T @ yc).float()
    b = (ym - xm @ W).squeeze(0).float()
    pred_te = (xte @ W + b[None, :]).cpu().numpy()
    return pred_te, W.cpu().numpy(), b.cpu().numpy(), float(best_alpha)


def _fit_linear_clf_with_weights(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    num_classes: int,
    device: torch.device,
    seed: int = 42,
    steps: int = 350,
    lr: float = 0.05,
    wd: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lightweight GPU L2-regularized multinomial logistic regression returning `(pred_cls, logits_te, W (D, C), b (C,))`."""
    torch.manual_seed(seed)
    xt = torch.from_numpy(X_tr.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    xte = torch.from_numpy(X_te.astype(np.float32)).to(device)

    xm = xt.mean(dim=0, keepdim=True)
    xs = xt.std(dim=0, keepdim=True).clamp_min(1e-4)
    xt_n = (xt - xm) / xs
    xte_n = (xte - xm) / xs

    D = xt.shape[1]
    head = nn.Linear(D, num_classes).to(device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)

    # Class-balanced weights to avoid minority collapse on skewed stages/contacts
    counts = torch.bincount(yt, minlength=num_classes).float()
    present = counts > 0
    w_cls = torch.zeros(num_classes, device=device)
    w_cls[present] = counts[present].sum() / (present.sum().float() * counts[present])
    w_cls = w_cls.clamp(max=8.0)

    head.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(xt_n), yt, weight=w_cls)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        logits_te = head(xte_n).cpu().numpy()
        pred_te = logits_te.argmax(axis=1)
        # Convert weights back to original unscaled X space: (X - xm)/xs @ W_n^T + b_n = X @ (W_n / xs)^T + ...
        W_orig = (head.weight / xs).T.cpu().numpy()  # (D, C)
        b_orig = (head.bias - (xm / xs) @ head.weight.T).squeeze(0).cpu().numpy()
    return pred_te, logits_te, W_orig, b_orig


def _orthonormal_basis(W: np.ndarray, rank_tol: float = 1e-4) -> np.ndarray:
    """Given W (D, C), return orthonormal basis U (D, r) of column space of W."""
    if W.ndim == 1:
        W = W[:, None]
    u, s, _ = np.linalg.svd(W.astype(np.float64), full_matrices=False)
    if len(s) == 0 or s[0] < 1e-12:
        return np.zeros((W.shape[0], 0), dtype=np.float32)
    r = int(np.sum(s > rank_tol * s[0]))
    return u[:, :r].astype(np.float32)


def _subspace_overlap_stats(
    U1: np.ndarray,
    U2: np.ndarray,
    Sigma_sqrt: np.ndarray | None = None,
) -> Dict[str, float]:
    """Principal angles & Grassmannian projection affinity between two subspaces U1 (D, r1), U2 (D, r2).

    If `Sigma_sqrt` (D, D) is provided, transforms both subspaces into the data-covariance metric
    `orth(Sigma_sqrt @ U)` so angles reflect correlation of actual projections on the data manifold!
    """
    if Sigma_sqrt is not None:
        A1 = _orthonormal_basis(Sigma_sqrt @ U1)
        A2 = _orthonormal_basis(Sigma_sqrt @ U2)
    else:
        A1 = _orthonormal_basis(U1)
        A2 = _orthonormal_basis(U2)
    r1, r2 = A1.shape[1], A2.shape[1]
    if r1 == 0 or r2 == 0:
        return {"r1": r1, "r2": r2, "mean_cos_angle": 0.0, "max_cos_angle": 0.0, "min_angle_deg": 90.0, "mean_angle_deg": 90.0, "grassmann_overlap": 0.0}
    s = np.linalg.svd(A1.T @ A2, compute_uv=False)
    s = np.clip(s, 0.0, 1.0)
    angles_deg = np.degrees(np.arccos(s))
    overlap = float(np.sum(s ** 2) / min(r1, r2))
    return {
        "r1": int(r1),
        "r2": int(r2),
        "max_cos_angle": round(float(s[0]), 4),
        "mean_cos_angle": round(float(s.mean()), 4),
        "min_angle_deg": round(float(angles_deg[0]), 2),
        "mean_angle_deg": round(float(angles_deg.mean()), 2),
        "grassmann_overlap": round(overlap, 4),
    }


def _compute_cov_sqrt(Z: np.ndarray) -> np.ndarray:
    zc = (Z - Z.mean(axis=0, keepdims=True)).astype(np.float64)
    cov = (zc.T @ zc) / max(len(Z) - 1, 1)
    ev, V = np.linalg.eigh(cov)
    ev = np.clip(ev, 0.0, None)
    return (V * np.sqrt(ev)[None, :]) @ V.T


def _project_out_subspace(X: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Orthogonally project out subspace spanned by columns of U (D, r) from centered X."""
    if U.shape[1] == 0:
        return X.copy()
    return (X - (X @ U) @ U.T).astype(np.float32)


def _eval_chain_subspaces_and_probes(
    pk: Dict[str, np.ndarray],
    mu_global: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Deep factorized subspace analysis on Chain val_v100 (richest physical annotations)."""
    print("[Subspace] === [1/4] Chain val_v100 Factorized Subspaces, Linear Probes & Causal Ablation ===", flush=True)
    Z = pk["z_op"].astype(np.float32)
    N, D = Z.shape
    tr = pk["probe_is_train"].astype(bool)
    te = ~tr
    mu_tr = Z[tr].mean(axis=0, keepdims=True)
    Zc = Z - mu_tr  # Train-mean centered (no test leakage!)

    # Targets
    y_act_pos = pk["a7_pos_seq"].reshape(N, -1).astype(np.float32)  # 48D
    y_mot_vec = pk["motion_vec"].astype(np.float32)  # 11D
    y_dz = pk["dz_sign"].astype(np.int64)
    y_dza = pk["dz_active"].astype(bool)
    y_dir7 = pk["motion_dir7"].astype(np.int64)

    y_obj12 = pk["obj_motion_12d"].astype(np.float32)  # 12D
    y_cs7 = pk["contact_state"].astype(np.int64)
    y_ca = pk["contact_active"].astype(np.int64)
    y_gp5 = pk["grip_phase_u"].astype(np.int64)

    y_st8 = pk["manip_stage_8"].astype(np.int64)
    y_st6 = pk["manip_stage_u"].astype(np.int64)
    y_scene = pk["scene_id"].astype(np.int64)
    n_scenes = int(y_scene.max() + 1)

    # --- 1. Fit lightweight Linear Probes strictly on train episodes ---
    pred_act, W_act, _, a_act = _fit_ridge_closed_form(Zc[tr], y_act_pos[tr], Zc[te], device)
    pred_mv, W_mv, _, a_mv = _fit_ridge_closed_form(Zc[tr], y_mot_vec[tr], Zc[te], device)
    pred_dir7, log_dir7, W_dir7, b_dir7 = _fit_linear_clf_with_weights(Zc[tr], y_dir7[tr], Zc[te], 7, device)
    pred_dz, _, W_dz, _ = _fit_linear_clf_with_weights(Zc[tr & y_dza], y_dz[tr & y_dza], Zc[te & y_dza], 2, device)

    pred_obj12, W_obj12, _, a_obj = _fit_ridge_closed_form(Zc[tr], y_obj12[tr], Zc[te], device)
    pred_cs7, log_cs7, W_cs7, b_cs7 = _fit_linear_clf_with_weights(Zc[tr], y_cs7[tr], Zc[te], 7, device)
    pred_ca, _, W_ca, _ = _fit_linear_clf_with_weights(Zc[tr], y_ca[tr], Zc[te], 2, device)
    pred_gp5, _, W_gp5, _ = _fit_linear_clf_with_weights(Zc[tr], y_gp5[tr], Zc[te], 5, device)

    pred_st8, log_st8, W_st8, b_st8 = _fit_linear_clf_with_weights(Zc[tr], y_st8[tr], Zc[te], 8, device)
    pred_st6, _, W_st6, _ = _fit_linear_clf_with_weights(Zc[tr], y_st6[tr], Zc[te], 6, device)
    pred_sc, _, W_sc, _ = _fit_linear_clf_with_weights(Zc[tr], y_scene[tr], Zc[te], n_scenes, device, steps=250)

    probe_summary = {
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "motion": {
            "a7_pos_48d_r2": round(_r2_np(pred_act, y_act_pos[te]), 4),
            "motion_vec_11d_r2": round(_r2_np(pred_mv, y_mot_vec[te]), 4),
            "motion_dir7_acc_pct": round(100.0 * float((pred_dir7 == y_dir7[te]).mean()), 2),
            "motion_dir7_macro_f1_pct": round(100.0 * float(compute_macro_f1(y_dir7[te], pred_dir7, 7)), 2),
            "dz_active_acc_pct": round(100.0 * float((pred_dz == y_dz[te & y_dza]).mean()), 2),
        },
        "interaction": {
            "obj_motion_12d_r2": round(_r2_np(pred_obj12, y_obj12[te]), 4),
            "contact_state7_acc_pct": round(100.0 * float((pred_cs7 == y_cs7[te]).mean()), 2),
            "contact_state7_macro_f1_pct": round(100.0 * float(compute_macro_f1(y_cs7[te], pred_cs7, 7)), 2),
            "contact_active_acc_pct": round(100.0 * float((pred_ca == y_ca[te]).mean()), 2),
            "grip_phase5_macro_f1_pct": round(100.0 * float(compute_macro_f1(y_gp5[te], pred_gp5, 5)), 2),
        },
        "phase": {
            "manip_stage8_acc_pct": round(100.0 * float((pred_st8 == y_st8[te]).mean()), 2),
            "manip_stage8_macro_f1_pct": round(100.0 * float(compute_macro_f1(y_st8[te], pred_st8, 8)), 2),
            "manip_stage6_acc_pct": round(100.0 * float((pred_st6 == y_st6[te]).mean()), 2),
            "manip_stage6_macro_f1_pct": round(100.0 * float(compute_macro_f1(y_st6[te], pred_st6, 6)), 2),
        },
        "context_control": {
            "scene50_acc_pct": round(100.0 * float((pred_sc == y_scene[te]).mean()), 2),
            "scene50_random_pct": round(100.0 / n_scenes, 2),
        },
    }
    print(
        f"  [Chain Linear Probes] Motion(mv R2={probe_summary['motion']['motion_vec_11d_r2']}, dir7 F1={probe_summary['motion']['motion_dir7_macro_f1_pct']}%) | "
        f"Inter(obj12 R2={probe_summary['interaction']['obj_motion_12d_r2']}, cs7 F1={probe_summary['interaction']['contact_state7_macro_f1_pct']}%) | "
        f"Phase(st8 F1={probe_summary['phase']['manip_stage8_macro_f1_pct']}%) | Scene50={probe_summary['context_control']['scene50_acc_pct']}%",
        flush=True,
    )

    # --- 2. Build Factorized Linear Subspaces & Evaluate 3x3 Cross-Factor kNN Graphs on Held-Out Test Split ---
    # Construct standardized readout embeddings on held-out test split (strictly no test leakage!)
    def _std_proj(X_tr_p: np.ndarray, X_te_p: np.ndarray) -> torch.Tensor:
        mu = X_tr_p.mean(axis=0, keepdims=True)
        sd = X_tr_p.std(axis=0, keepdims=True).clip(min=1e-4)
        return _l2_norm(torch.from_numpy(((X_te_p - mu) / sd).astype(np.float32)).to(device))

    # Motion readout embedding: [pred_mv (11D), pred_dir7_logits (7D)]
    h_m_tr = np.concatenate([Zc[tr] @ W_mv, Zc[tr] @ W_dir7 + b_dir7[None, :]], axis=1)
    h_m_te = np.concatenate([Zc[te] @ W_mv, Zc[te] @ W_dir7 + b_dir7[None, :]], axis=1)
    Z_probe_M = _std_proj(h_m_tr, h_m_te)

    # Interaction readout embedding: [pred_obj12 (12D), pred_cs7_logits (7D)]
    h_i_tr = np.concatenate([Zc[tr] @ W_obj12, Zc[tr] @ W_cs7 + b_cs7[None, :]], axis=1)
    h_i_te = np.concatenate([Zc[te] @ W_obj12, Zc[te] @ W_cs7 + b_cs7[None, :]], axis=1)
    Z_probe_I = _std_proj(h_i_tr, h_i_te)

    # Phase readout embedding: [pred_st8_logits (8D)]
    h_p_tr = Zc[tr] @ W_st8 + b_st8[None, :]
    h_p_te = Zc[te] @ W_st8 + b_st8[None, :]
    Z_probe_P = _std_proj(h_p_tr, h_p_te)

    # Isometric orthonormal subspace projections (preserving z_op's own geometry inside each probe's rowspace!)
    U_M = _orthonormal_basis(np.concatenate([W_mv, W_dir7], axis=1))  # rank <= 18
    U_I = _orthonormal_basis(np.concatenate([W_obj12, W_cs7], axis=1))  # rank <= 19
    U_P = _orthonormal_basis(W_st8)  # rank <= 8
    U_S = _orthonormal_basis(W_sc)  # rank <= 50

    Z_iso_M = _l2_norm(torch.from_numpy(Zc[te] @ U_M).to(device))
    Z_iso_I = _l2_norm(torch.from_numpy(Zc[te] @ U_I).to(device))
    Z_iso_P = _l2_norm(torch.from_numpy(Zc[te] @ U_P).to(device))

    # Build held-out test pack for exact retrieval comparison
    te_idx = np.flatnonzero(te)
    te_pack = {k: v[te_idx] for k, v in pk.items() if isinstance(v, np.ndarray) and len(v) == N}
    mu_dom = Z.mean(axis=0, dtype=np.float64).astype(np.float32)
    te_unsup = _prepare_reprs(Z[te_idx], mu_global, mu_dom, device)

    rng_q = np.random.default_rng(36500)
    q_te = rng_q.choice(len(te_idx), size=min(1500, len(te_idx)), replace=False)
    ep_te = torch.from_numpy(te_pack["ep_id"].astype(np.int64)).to(device)
    sc_te = torch.from_numpy(te_pack["scene_id"].astype(np.int64)).to(device)
    v0_te = _l2_norm(torch.from_numpy(te_pack["v0_agent"].astype(np.float32)).to(device))
    vis_low = float(pk["vis_ag_low"][0])
    vis_high = float(pk["vis_ag_high"][0])
    pos_fns_te = _build_factor_pos_fns(te_pack, "chain", device)

    graph_spaces = {
        "raw": te_unsup["raw"],
        "global_centered": te_unsup["global_centered"],
        "domain_centered": te_unsup["domain_centered"],
        "probe_motion": Z_probe_M,
        "probe_interaction": Z_probe_I,
        "probe_phase": Z_probe_P,
        "iso_subspace_motion": Z_iso_M,
        "iso_subspace_interaction": Z_iso_I,
        "iso_subspace_phase": Z_iso_P,
    }
    cross_factor_eval: Dict[str, Dict[str, Any]] = {}
    for gname, zg in graph_spaces.items():
        cross_factor_eval[gname] = {}
        for fname in ("motion", "interaction", "phase"):
            cross_factor_eval[gname][fname] = _eval_factor_retrieval_and_hard_neg(
                zg, q_te, ep_te, sc_te, v0_te, vis_low, vis_high, pos_fns_te[fname], device, use_vis_for_scene=True
            )

    # Full 10x10 Neighbor Jaccard Overlap & Adjacency Correlation on 1,500 identical held-out test clips!
    sub_te = rng_q.choice(len(te_idx), size=min(1500, len(te_idx)), replace=False)
    gt_te = _build_gt_sim_matrices(te_pack, sub_te, device, rich_chain=True)
    valid_te = ep_te[sub_te, None] != ep_te[None, sub_te]
    sim_mats_10 = {
        "Raw z_op": te_unsup["raw"][sub_te] @ te_unsup["raw"][sub_te].T,
        "GlobalCent z_op": te_unsup["global_centered"][sub_te] @ te_unsup["global_centered"][sub_te].T,
        "DomainCent z_op": te_unsup["domain_centered"][sub_te] @ te_unsup["domain_centered"][sub_te].T,
        "Probe Motion": Z_probe_M[sub_te] @ Z_probe_M[sub_te].T,
        "Probe Inter": Z_probe_I[sub_te] @ Z_probe_I[sub_te].T,
        "Probe Phase": Z_probe_P[sub_te] @ Z_probe_P[sub_te].T,
        "GT Motion": gt_te["S_gt_motion"],
        "GT Inter": gt_te["S_gt_interaction"],
        "GT Phase": gt_te["S_gt_phase"],
        "Visual CLIP": gt_te["S_visual"],
    }
    names10, jacc10, pear10, spear10 = _knn_jaccard_and_corr(sim_mats_10, valid_te, k=10)

    # Also compute Probe-Subspace similarity matrices on 240 balanced held-out test clips for Fig 1!
    rng_v = np.random.default_rng(36241)
    picked_te = []
    for sid in range(8):
        cand = np.flatnonzero(te_pack["manip_stage_8"] == sid)
        picked_te.append(rng_v.choice(cand, size=min(30, len(cand)), replace=False))
    v_te = np.concatenate(picked_te)
    gt_v_te = _build_gt_sim_matrices(te_pack, v_te, device, rich_chain=True)
    probe_vis_npz = {
        "v_te": v_te,
        "ep_id": te_pack["ep_id"][v_te],
        "scene_id": te_pack["scene_id"][v_te],
        "motion_dir7": te_pack["motion_dir7"][v_te],
        "dz": te_pack["dz"][v_te],
        "contact_state": te_pack["contact_state"][v_te],
        "manip_stage_8": te_pack["manip_stage_8"][v_te],
        "S_raw": (te_unsup["raw"][v_te] @ te_unsup["raw"][v_te].T).cpu().numpy().astype(np.float32),
        "S_global": (te_unsup["global_centered"][v_te] @ te_unsup["global_centered"][v_te].T).cpu().numpy().astype(np.float32),
        "S_domain": (te_unsup["domain_centered"][v_te] @ te_unsup["domain_centered"][v_te].T).cpu().numpy().astype(np.float32),
        "S_probe_motion": (Z_probe_M[v_te] @ Z_probe_M[v_te].T).cpu().numpy().astype(np.float32),
        "S_probe_interaction": (Z_probe_I[v_te] @ Z_probe_I[v_te].T).cpu().numpy().astype(np.float32),
        "S_probe_phase": (Z_probe_P[v_te] @ Z_probe_P[v_te].T).cpu().numpy().astype(np.float32),
        "S_gt_motion": gt_v_te["S_gt_motion"].cpu().numpy().astype(np.float32),
        "S_gt_interaction": gt_v_te["S_gt_interaction"].cpu().numpy().astype(np.float32),
        "S_gt_phase": gt_v_te["S_gt_phase"].cpu().numpy().astype(np.float32),
    }

    # --- 3. Subspace Orthogonality & Principal Angles (Euclidean & Data-Covariance Weighted) ---
    print("  [Chain] Computing Subspace Principal Angles (Euclidean & Cov-Weighted)...", flush=True)
    Sigma_sqrt = _compute_cov_sqrt(Zc[tr])
    mu_dir = _orthonormal_basis(mu_dom[:, None])
    sub_dict = {
        "Motion": U_M,
        "Interaction": U_I,
        "Phase": U_P,
        "Scene": U_S,
        "DomainMean": mu_dir,
    }
    sub_names = list(sub_dict.keys())
    angles_euclid: Dict[str, Any] = {}
    angles_cov: Dict[str, Any] = {}
    for i in range(len(sub_names)):
        for j in range(i + 1, len(sub_names)):
            ni, nj = sub_names[i], sub_names[j]
            angles_euclid[f"{ni}_vs_{nj}"] = _subspace_overlap_stats(sub_dict[ni], sub_dict[nj], None)
            angles_cov[f"{ni}_vs_{nj}"] = _subspace_overlap_stats(sub_dict[ni], sub_dict[nj], Sigma_sqrt)

    # --- 4. Spectral / Principal Component Factor Attribution (PC 1..20 & Cumulative / Removal) ---
    print("  [Chain] Running Spectral / PC Factor Attribution...", flush=True)
    # SVD on Zc[tr] (train-only PCA basis)
    z_tr_t = torch.from_numpy(Zc[tr]).to(device=device, dtype=torch.float64)
    _, S_svd, Vh = torch.linalg.svd(z_tr_t, full_matrices=False)
    eigvals = (S_svd ** 2) / max(len(z_tr_t) - 1, 1)
    var_ratio = (eigvals / eigvals.sum().clamp_min(1e-12)).cpu().numpy()
    V_pca = Vh.T.float().cpu().numpy()  # (1536, 1536) columns are PCs

    # Individual PC (1..20) linear R^2 / correlation with Motion, Interaction, Phase, Visual
    pc_scores_te = Zc[te] @ V_pca[:, :20]  # (N_te, 20)
    pc_scores_tr = Zc[tr] @ V_pca[:, :20]
    pc_individual = []
    # Standardize continuous targets & one-hot discrete targets for exact single-PC R^2
    st8_oh_tr = np.eye(8, dtype=np.float32)[y_st8[tr]]
    st8_oh_te = np.eye(8, dtype=np.float32)[y_st8[te]]
    cs7_oh_tr = np.eye(7, dtype=np.float32)[y_cs7[tr]]
    cs7_oh_te = np.eye(7, dtype=np.float32)[y_cs7[te]]
    v0_te_f = pk["v0_agent"][te].astype(np.float32)
    v0_tr_f = pk["v0_agent"][tr].astype(np.float32)

    for p_i in range(20):
        xtr_1 = pc_scores_tr[:, p_i : p_i + 1]
        xte_1 = pc_scores_te[:, p_i : p_i + 1]
        # Fast closed-form 1D regression R^2
        def _1d_r2(Ytr: np.ndarray, Yte: np.ndarray) -> float:
            xc1 = xtr_1 - xtr_1.mean()
            yc1 = Ytr - Ytr.mean(0, keepdims=True)
            w = (xc1.T @ yc1) / max(float((xc1 ** 2).sum()), 1e-12)
            pred = (xte_1 - xtr_1.mean()) @ w + Ytr.mean(0, keepdims=True)
            return round(max(_r2_np(pred, Yte), 0.0), 5)

        pc_individual.append({
            "pc": p_i + 1,
            "var_ratio_pct": round(100.0 * float(var_ratio[p_i]), 3),
            "motion_mv_r2": _1d_r2(y_mot_vec[tr], y_mot_vec[te]),
            "motion_dz_r2": _1d_r2(pk["dz"][tr, None], pk["dz"][te, None]),
            "inter_obj12_r2": _1d_r2(y_obj12[tr], y_obj12[te]),
            "inter_cs7_r2": _1d_r2(cs7_oh_tr, cs7_oh_te),
            "phase_st8_r2": _1d_r2(st8_oh_tr, st8_oh_te),
            "visual_v0_r2": _1d_r2(v0_tr_f, v0_te_f),
        })

    # Cumulative Top-k PC probe curve (k = 1, 2, 3, 5, 10, 20, 40, 80, 200, 1536)
    pc_cum_curve = []
    for k_pc in (1, 2, 3, 5, 10, 20, 40, 80, 200, D):
        Vk = V_pca[:, :k_pc]
        Xk_tr = Zc[tr] @ Vk
        Xk_te = Zc[te] @ Vk
        pm, _, _, _ = _fit_ridge_closed_form(Xk_tr, y_mot_vec[tr], Xk_te, device)
        po, _, _, _ = _fit_ridge_closed_form(Xk_tr, y_obj12[tr], Xk_te, device)
        pcs, _, _, _ = _fit_linear_clf_with_weights(Xk_tr, y_cs7[tr], Xk_te, 7, device, steps=220)
        pst, _, _, _ = _fit_linear_clf_with_weights(Xk_tr, y_st8[tr], Xk_te, 8, device, steps=220)
        pc_cum_curve.append({
            "k_pcs": int(k_pc),
            "cum_var_pct": round(100.0 * float(var_ratio[:k_pc].sum()), 2),
            "motion_mv_r2": round(_r2_np(pm, y_mot_vec[te]), 4),
            "inter_obj12_r2": round(_r2_np(po, y_obj12[te]), 4),
            "inter_cs7_f1_pct": round(100.0 * float(compute_macro_f1(y_cs7[te], pcs, 7)), 2),
            "phase_st8_f1_pct": round(100.0 * float(compute_macro_f1(y_st8[te], pst, 8)), 2),
        })

    # --- 5. Causal Linear Subspace Projection-Out Ablation (incl. Iterative Nullspace Projection INLP!) ---
    print("  [Chain] Running Causal Linear Subspace Projection-Out Ablation (Single-Step + INLP)...", flush=True)

    def _inlp_project_out(X_tr_in: np.ndarray, X_te_in: np.ndarray, mode: str, n_iters: int = 12) -> Tuple[np.ndarray, np.ndarray, int]:
        """Iteratively project out all linear directions predictive of a factor (Ravfogel et al., INLP)."""
        Xt = X_tr_in.copy()
        Xe = X_te_in.copy()
        total_rank = 0
        for it in range(n_iters):
            if mode == "motion":
                _, W1, _, _ = _fit_ridge_closed_form(Xt, y_mot_vec[tr], Xe, device, alphas=(1.0, 10.0, 100.0))
                U = _orthonormal_basis(W1)
            elif mode == "interaction":
                _, W1, _, _ = _fit_ridge_closed_form(Xt, y_obj12[tr], Xe, device, alphas=(1.0, 10.0, 100.0))
                _, _, W2, _ = _fit_linear_clf_with_weights(Xt, y_cs7[tr], Xe, 7, device, steps=160)
                U = _orthonormal_basis(np.concatenate([W1, W2], axis=1))
            elif mode == "phase":
                _, _, W1, _ = _fit_linear_clf_with_weights(Xt, y_st8[tr], Xe, 8, device, steps=160)
                U = _orthonormal_basis(W1)
            else:
                raise ValueError(mode)
            if U.shape[1] == 0:
                break
            Xt = _project_out_subspace(Xt, U)
            Xe = _project_out_subspace(Xe, U)
            total_rank += int(U.shape[1])
        return Xt, Xe, total_rank

    def _eval_ablation_metrics(Xab_tr: np.ndarray, Xab_te: np.ndarray, removed_rank: int) -> Dict[str, Any]:
        var_rem_pct = 100.0 * float(np.sum(Xab_te ** 2) / max(np.sum(Zc[te] ** 2), 1e-12))
        pm, _, _, _ = _fit_ridge_closed_form(Xab_tr, y_mot_vec[tr], Xab_te, device)
        pa, _, _, _ = _fit_ridge_closed_form(Xab_tr, y_act_pos[tr], Xab_te, device)
        po, _, _, _ = _fit_ridge_closed_form(Xab_tr, y_obj12[tr], Xab_te, device)
        pcs, _, _, _ = _fit_linear_clf_with_weights(Xab_tr, y_cs7[tr], Xab_te, 7, device, steps=250)
        pst, _, _, _ = _fit_linear_clf_with_weights(Xab_tr, y_st8[tr], Xab_te, 8, device, steps=250)
        return {
            "removed_rank": int(removed_rank),
            "retained_var_pct": round(var_rem_pct, 2),
            "motion_act48_r2": round(_r2_np(pa, y_act_pos[te]), 4),
            "motion_mv11_r2": round(_r2_np(pm, y_mot_vec[te]), 4),
            "inter_obj12_r2": round(_r2_np(po, y_obj12[te]), 4),
            "inter_cs7_f1_pct": round(100.0 * float(compute_macro_f1(y_cs7[te], pcs, 7)), 2),
            "phase_st8_f1_pct": round(100.0 * float(compute_macro_f1(y_st8[te], pst, 8)), 2),
        }

    ablation_targets = {
        "none (full_centered)": np.zeros((D, 0), dtype=np.float32),
        "remove_DomainMean": mu_dir,
        "remove_PC1": V_pca[:, :1],
        "remove_PC1_5": V_pca[:, :5],
        "remove_Motion_1step": U_M,
        "remove_Interaction_1step": U_I,
        "remove_Phase_1step": U_P,
        "remove_Scene_1step": U_S,
    }
    ablation_results: Dict[str, Any] = {}
    for ab_name, U_rem in ablation_targets.items():
        Xab_tr = _project_out_subspace(Zc[tr], U_rem)
        Xab_te = _project_out_subspace(Zc[te], U_rem)
        ablation_results[ab_name] = _eval_ablation_metrics(Xab_tr, Xab_te, U_rem.shape[1])

    for mode_inlp, label_inlp, n_it in (
        ("motion", "INLP_erase_Motion", 12),
        ("interaction", "INLP_erase_Interaction", 10),
        ("phase", "INLP_erase_Phase", 12),
    ):
        Xab_tr, Xab_te, r_tot = _inlp_project_out(Zc[tr], Zc[te], mode_inlp, n_iters=n_it)
        ablation_results[label_inlp] = _eval_ablation_metrics(Xab_tr, Xab_te, r_tot)
        print(f"    [{label_inlp}] rank={r_tot} -> {ablation_results[label_inlp]}", flush=True)

    # --- 6. Token-Level (4 x 384D) Specialization Audit ---
    print("  [Chain] Running Token-Level (4 x 384D) Specialization Audit...", flush=True)
    tok_raw = pk["z_op_tok"].astype(np.float32)  # (N, 4, 384)
    tok_cent = tok_raw - tok_raw.mean(axis=0, keepdims=True)
    # Inter-token cosine (raw vs centered)
    def _inter_tok_cos(arr: np.ndarray) -> np.ndarray:
        sub = arr[: min(4000, len(arr))]
        nrm = sub / np.maximum(np.linalg.norm(sub, axis=-1, keepdims=True), 1e-8)
        mat = np.einsum("nid,njd->nij", nrm, nrm).mean(axis=0)
        return np.round(mat, 4)

    tok_cos_raw = _inter_tok_cos(tok_raw)
    tok_cos_cent = _inter_tok_cos(tok_cent)
    per_token_probes = []
    for ti in range(NUM_TOKENS):
        Xt_tr = tok_cent[tr, ti, :]
        Xt_te = tok_cent[te, ti, :]
        pm, _, _, _ = _fit_ridge_closed_form(Xt_tr, y_mot_vec[tr], Xt_te, device)
        po, _, _, _ = _fit_ridge_closed_form(Xt_tr, y_obj12[tr], Xt_te, device)
        pcs, _, _, _ = _fit_linear_clf_with_weights(Xt_tr, y_cs7[tr], Xt_te, 7, device, steps=220)
        pst, _, _, _ = _fit_linear_clf_with_weights(Xt_tr, y_st8[tr], Xt_te, 8, device, steps=220)
        per_token_probes.append({
            "token_idx": ti,
            "motion_mv11_r2": round(_r2_np(pm, y_mot_vec[te]), 4),
            "inter_obj12_r2": round(_r2_np(po, y_obj12[te]), 4),
            "inter_cs7_f1_pct": round(100.0 * float(compute_macro_f1(y_cs7[te], pcs, 7)), 2),
            "phase_st8_f1_pct": round(100.0 * float(compute_macro_f1(y_st8[te], pst, 8)), 2),
        })

    return {
        "linear_probes": probe_summary,
        "cross_factor_knn_eval": cross_factor_eval,
        "graph_overlap_10x10": {
            "names": names10,
            "knn10_jaccard": np.round(jacc10, 4).tolist(),
            "adj_pearson": np.round(pear10, 4).tolist(),
            "adj_spearman": np.round(spear10, 4).tolist(),
        },
        "subspace_angles_euclidean": angles_euclid,
        "subspace_angles_cov_weighted": angles_cov,
        "pc_individual_top20": pc_individual,
        "pc_cumulative_curve": pc_cum_curve,
        "causal_subspace_ablation": ablation_results,
        "token_specialization": {
            "inter_token_cos_raw": tok_cos_raw.tolist(),
            "inter_token_cos_centered": tok_cos_cent.tolist(),
            "per_token_probes": per_token_probes,
        },
    }, probe_vis_npz


def _eval_other_dataset_probes(
    packs: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
) -> Dict[str, Any]:
    """Within-dataset linear probes on Combination, RLBench, and libero_unseen for complete comparison."""
    print("[Subspace] === [2/4] Within-Dataset Linear Probes (Combo, RLBench, libero_unseen) ===", flush=True)
    out = {}
    for ds in ("combination", "rlbench", "libero_unseen"):
        pk = packs[ds]
        Z = pk["z_op"].astype(np.float32)
        tr = pk["probe_is_train"].astype(bool)
        te = ~tr
        Zc = Z - Z[tr].mean(axis=0, keepdims=True)

        pm, _, _, _ = _fit_ridge_closed_form(Zc[tr], pk["motion_vec"][tr], Zc[te], device)
        po, _, _, _ = _fit_ridge_closed_form(Zc[tr], pk["obj_motion_12d"][tr], Zc[te], device)
        pdir, _, _, _ = _fit_linear_clf_with_weights(Zc[tr], pk["motion_dir7"][tr], Zc[te], 7, device, steps=250)
        dza = pk["dz_active"].astype(bool)
        pdz, _, _, _ = _fit_linear_clf_with_weights(Zc[tr & dza], pk["dz_sign"][tr & dza], Zc[te & dza], 2, device, steps=250)
        pca, _, _, _ = _fit_linear_clf_with_weights(Zc[tr], pk["contact_active"][tr], Zc[te], 2, device, steps=250)
        pgp, _, _, _ = _fit_linear_clf_with_weights(Zc[tr], pk["grip_phase_u"][tr], Zc[te], 5, device, steps=250)
        pst, _, _, _ = _fit_linear_clf_with_weights(Zc[tr], pk["manip_stage_u"][tr], Zc[te], 6, device, steps=250)

        res = {
            "n_train": int(tr.sum()),
            "n_test": int(te.sum()),
            "motion_mv11_r2": round(_r2_np(pm, pk["motion_vec"][te]), 4),
            "motion_dir7_f1_pct": round(100.0 * float(compute_macro_f1(pk["motion_dir7"][te], pdir, 7)), 2),
            "motion_dz_acc_pct": round(100.0 * float((pdz == pk["dz_sign"][te & dza]).mean()), 2),
            "inter_obj12_r2": round(_r2_np(po, pk["obj_motion_12d"][te]), 4),
            "inter_contact_active_f1_pct": round(100.0 * float(compute_macro_f1(pk["contact_active"][te], pca, 2)), 2),
            "inter_grip_phase5_f1_pct": round(100.0 * float(compute_macro_f1(pk["grip_phase_u"][te], pgp, 5)), 2),
            "phase_stage6_acc_pct": round(100.0 * float((pst == pk["manip_stage_u"][te]).mean()), 2),
            "phase_stage6_f1_pct": round(100.0 * float(compute_macro_f1(pk["manip_stage_u"][te], pst, 6)), 2),
        }
        if "contact_state" in pk and "manip_stage_8" in pk:
            pcs7, _, _, _ = _fit_linear_clf_with_weights(Zc[tr], pk["contact_state"][tr], Zc[te], 7, device, steps=250)
            pst8, _, _, _ = _fit_linear_clf_with_weights(Zc[tr], pk["manip_stage_8"][tr], Zc[te], 8, device, steps=250)
            res["inter_cs7_f1_pct"] = round(100.0 * float(compute_macro_f1(pk["contact_state"][te], pcs7, 7)), 2)
            res["phase_stage8_f1_pct"] = round(100.0 * float(compute_macro_f1(pk["manip_stage_8"][te], pst8, 8)), 2)
        out[ds] = res
        print(
            f"  [{ds}] Motion(mv={res['motion_mv11_r2']}, dz={res['motion_dz_acc_pct']}%) | "
            f"Inter(obj12={res['inter_obj12_r2']}, ca_F1={res['inter_contact_active_f1_pct']}%) | "
            f"Phase(st6_F1={res['phase_stage6_f1_pct']}%)",
            flush=True,
        )
    return out


def _eval_pooled_domain_and_cross_ds_probes(
    packs: Dict[str, Dict[str, np.ndarray]],
    mu_global: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Pooled 3-Dataset Domain vs Behavior Subspace Analysis + Zero-Shot Cross-Dataset Probe Transfer."""
    print("[Subspace] === [3/4] Pooled 3-Dataset Domain vs Behavior Subspaces ===", flush=True)
    rng = np.random.default_rng(35042)
    sub_idx = {d: rng.choice(len(packs[d]["z_op"]), size=2000, replace=False) for d in DATASETS}

    # Build train/test masks strictly episode-disjoint inside the 6000 pool
    Z_raw_l, Z_glob_l, Z_dom_l = [], [], []
    ds_l, tr_l, dzs_l, dza_l, dpos_u_l, ca_l, gb_l, gp_l, ms_l = [], [], [], [], [], [], [], [], []
    for di, d in enumerate(DATASETS):
        pk = packs[d]
        si = sub_idx[d]
        z = pk["z_op"][si].astype(np.float32)
        mu_d = pk["z_op"].mean(axis=0, dtype=np.float64).astype(np.float32)
        Z_raw_l.append(z)
        Z_glob_l.append(z - mu_global[None, :])
        Z_dom_l.append(z - mu_d[None, :])
        ds_l.append(np.full(len(si), di, dtype=np.int64))
        tr_l.append(pk["probe_is_train"][si].astype(bool))
        dzs_l.append(pk["dz_sign"][si].astype(np.int64))
        dza_l.append(pk["dz_active"][si].astype(bool))
        dpos_u_l.append(pk["dpos_unit"][si].astype(np.float32))
        ca_l.append(pk["contact_active"][si].astype(np.int64))
        gb_l.append(pk["grip_bin"][si].astype(np.int64))
        gp_l.append(pk["grip_phase_u"][si].astype(np.int64))
        ms_l.append(pk["manip_stage_u"][si].astype(np.int64))

    Z_raw = np.concatenate(Z_raw_l, axis=0)
    Z_glob = np.concatenate(Z_glob_l, axis=0)
    Z_dom = np.concatenate(Z_dom_l, axis=0)
    ds_id = np.concatenate(ds_l)
    tr = np.concatenate(tr_l)
    te = ~tr
    dzs = np.concatenate(dzs_l)
    dza = np.concatenate(dza_l)
    dpos_u = np.concatenate(dpos_u_l, axis=0)
    ca = np.concatenate(ca_l)
    gb = np.concatenate(gb_l)
    gp = np.concatenate(gp_l)
    ms = np.concatenate(ms_l)
    cg4 = ca * 2 + gb

    # 1. Pooled PCA: how much variance of Pooled Raw z_op is explained by Domain vs Motion vs Interaction vs Phase?
    z_tr_p = torch.from_numpy((Z_raw[tr] - Z_raw[tr].mean(0, keepdims=True)).astype(np.float64)).to(device)
    _, S_p, Vh_p = torch.linalg.svd(z_tr_p, full_matrices=False)
    ev_p = (S_p ** 2) / max(len(z_tr_p) - 1, 1)
    vr_p = (ev_p / ev_p.sum().clamp_min(1e-12)).cpu().numpy()
    V_p = Vh_p.T.float().cpu().numpy()

    ds_oh_tr = np.eye(3, dtype=np.float32)[ds_id[tr]]
    ds_oh_te = np.eye(3, dtype=np.float32)[ds_id[te]]
    ms_oh_tr = np.eye(6, dtype=np.float32)[ms[tr]]
    ms_oh_te = np.eye(6, dtype=np.float32)[ms[te]]
    cg4_oh_tr = np.eye(4, dtype=np.float32)[cg4[tr]]
    cg4_oh_te = np.eye(4, dtype=np.float32)[cg4[te]]

    zc_p_tr = Z_raw[tr] - Z_raw[tr].mean(0, keepdims=True)
    zc_p_te = Z_raw[te] - Z_raw[tr].mean(0, keepdims=True)
    pc_pool_top15 = []
    for p_i in range(15):
        x1_tr = (zc_p_tr @ V_p[:, p_i : p_i + 1])
        x1_te = (zc_p_te @ V_p[:, p_i : p_i + 1])

        def _1d(Ytr: np.ndarray, Yte: np.ndarray) -> float:
            xc = x1_tr - x1_tr.mean()
            yc = Ytr - Ytr.mean(0, keepdims=True)
            w = (xc.T @ yc) / max(float((xc ** 2).sum()), 1e-12)
            pred = (x1_te - x1_tr.mean()) @ w + Ytr.mean(0, keepdims=True)
            return round(max(_r2_np(pred, Yte), 0.0), 5)

        pc_pool_top15.append({
            "pc": p_i + 1,
            "var_ratio_pct": round(100.0 * float(vr_p[p_i]), 3),
            "domain_r2": _1d(ds_oh_tr, ds_oh_te),
            "motion_dpos_r2": _1d(dpos_u[tr], dpos_u[te]),
            "inter_cg4_r2": _1d(cg4_oh_tr, cg4_oh_te),
            "phase_st6_r2": _1d(ms_oh_tr, ms_oh_te),
        })

    # 2. Dataset Identity Linear Probe under Raw / GlobalCent / DomainCent
    dom_id_acc = {}
    for m_name, Xm in (("raw", Z_raw), ("global_centered", Z_glob), ("domain_centered", Z_dom)):
        p_ds, _, _, _ = _fit_linear_clf_with_weights(Xm[tr], ds_id[tr], Xm[te], 3, device, steps=250)
        dom_id_acc[m_name] = round(100.0 * float((p_ds == ds_id[te]).mean()), 2)

    # 3. Pooled Domain-Centered Subspace Orthogonality (Motion vs Interaction vs Phase vs Domain-Shift)
    _, W_p_m, _, _ = _fit_ridge_closed_form(Z_dom[tr], dpos_u[tr], Z_dom[te], device)
    _, _, W_p_i, _ = _fit_linear_clf_with_weights(Z_dom[tr], cg4[tr], Z_dom[te], 4, device, steps=250)
    _, _, W_p_p, _ = _fit_linear_clf_with_weights(Z_dom[tr], ms[tr], Z_dom[te], 6, device, steps=250)
    # Domain shift basis (2D span of mu_chain - mu_global, mu_combo - mu_global, mu_rlb - mu_global)
    mus_3 = np.stack([packs[d]["z_op"].mean(axis=0) for d in DATASETS], axis=0).astype(np.float32)
    U_dom_shift = _orthonormal_basis((mus_3 - mus_3.mean(0, keepdims=True)).T)
    U_pm = _orthonormal_basis(W_p_m)
    U_pi = _orthonormal_basis(W_p_i)
    U_pp = _orthonormal_basis(W_p_p)
    Sigma_p_sqrt = _compute_cov_sqrt(Z_dom[tr])

    pooled_sub_angles = {}
    p_subs = {"Motion": U_pm, "Interaction": U_pi, "Phase": U_pp, "DomainShift": U_dom_shift}
    p_snames = list(p_subs.keys())
    for i in range(len(p_snames)):
        for j in range(i + 1, len(p_snames)):
            ni, nj = p_snames[i], p_snames[j]
            pooled_sub_angles[f"{ni}_vs_{nj}"] = {
                "euclidean": _subspace_overlap_stats(p_subs[ni], p_subs[nj], None),
                "cov_weighted": _subspace_overlap_stats(p_subs[ni], p_subs[nj], Sigma_p_sqrt),
            }

    # 4. Zero-Shot Cross-Dataset Linear Probe Transfer (all 6 directed pairs, Raw vs GlobalCent vs DomainCent!)
    print("[Subspace] === [4/4] Zero-Shot Cross-Dataset Linear Probe Transfer (6 Pairs x 3 Reprs) ===", flush=True)
    # Use full datasets (train split of src -> test split of dst)
    ds_full_reprs: Dict[str, Dict[str, np.ndarray]] = {}
    for d in DATASETS:
        z = packs[d]["z_op"].astype(np.float32)
        mu_d = z.mean(axis=0, dtype=np.float64).astype(np.float32)
        # Note: L2-normalized inputs for Raw/GlobalCent/DomainCent so linear probe transfer reflects directional alignment!
        def _l2(a: np.ndarray) -> np.ndarray:
            return (a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
        ds_full_reprs[d] = {
            "raw": _l2(z),
            "global_centered": _l2(z - mu_global[None, :]),
            "domain_centered": _l2(z - mu_d[None, :]),
        }

    zs_transfer: Dict[str, Dict[str, Any]] = {}
    for src in DATASETS:
        ps = packs[src]
        s_tr = ps["probe_is_train"].astype(bool)
        s_dza = ps["dz_active"].astype(bool)
        s_cg4 = ps["contact_active"] * 2 + ps["grip_bin"]

        for dst in DATASETS:
            if src == dst:
                continue
            pd = packs[dst]
            d_te = ~pd["probe_is_train"].astype(bool)
            d_dza = pd["dz_active"].astype(bool)
            d_cg4 = pd["contact_active"] * 2 + pd["grip_bin"]
            pair_key = f"{src}_to_{dst}"
            zs_transfer[pair_key] = {}

            for m in REPR_MODES:
                Xs = ds_full_reprs[src][m]
                Xd = ds_full_reprs[dst][m]

                # Motion: dz_sign (active), 3D dpos_unit direction cosine
                p_dz, _, _, _ = _fit_linear_clf_with_weights(Xs[s_tr & s_dza], ps["dz_sign"][s_tr & s_dza], Xd[d_te & d_dza], 2, device, steps=220)
                pred_u, _, _, _ = _fit_ridge_closed_form(Xs[s_tr], ps["dpos_unit"][s_tr], Xd[d_te], device)
                pred_un = pred_u / np.maximum(np.linalg.norm(pred_u, axis=-1, keepdims=True), 1e-6)
                gt_u = pd["dpos_unit"][d_te]
                mov = pd["speed_norm"][d_te] > 0.25
                dir_cos_mean = float(np.sum(pred_un[mov] * gt_u[mov], axis=-1).mean())
                dz_corr = float(np.corrcoef(pred_u[:, 2], gt_u[:, 2])[0, 1])

                # Interaction: contact_active, grip_bin, contact+grip 4-class, grip_phase 5-class
                p_ca, _, _, _ = _fit_linear_clf_with_weights(Xs[s_tr], ps["contact_active"][s_tr], Xd[d_te], 2, device, steps=220)
                p_gb, _, _, _ = _fit_linear_clf_with_weights(Xs[s_tr], ps["grip_bin"][s_tr], Xd[d_te], 2, device, steps=220)
                p_cg4, _, _, _ = _fit_linear_clf_with_weights(Xs[s_tr], s_cg4[s_tr], Xd[d_te], 4, device, steps=220)
                p_gp, _, _, _ = _fit_linear_clf_with_weights(Xs[s_tr], ps["grip_phase_u"][s_tr], Xd[d_te], 5, device, steps=220)

                # Phase: manip_stage_u (6-class)
                p_ms, _, _, _ = _fit_linear_clf_with_weights(Xs[s_tr], ps["manip_stage_u"][s_tr], Xd[d_te], 6, device, steps=220)

                zs_transfer[pair_key][m] = {
                    "motion_dz_acc_pct": round(100.0 * float((p_dz == pd["dz_sign"][d_te & d_dza]).mean()), 2),
                    "motion_dir3d_cos": round(dir_cos_mean, 4),
                    "motion_uz_corr": round(dz_corr, 4),
                    "inter_contact_acc_pct": round(100.0 * float((p_ca == pd["contact_active"][d_te]).mean()), 2),
                    "inter_contact_f1_pct": round(100.0 * float(compute_macro_f1(pd["contact_active"][d_te], p_ca, 2)), 2),
                    "inter_grip_acc_pct": round(100.0 * float((p_gb == pd["grip_bin"][d_te]).mean()), 2),
                    "inter_4cls_acc_pct": round(100.0 * float((p_cg4 == d_cg4[d_te]).mean()), 2),
                    "inter_4cls_f1_pct": round(100.0 * float(compute_macro_f1(d_cg4[d_te], p_cg4, 4)), 2),
                    "inter_gphase5_f1_pct": round(100.0 * float(compute_macro_f1(pd["grip_phase_u"][d_te], p_gp, 5)), 2),
                    "phase_stage6_acc_pct": round(100.0 * float((p_ms == pd["manip_stage_u"][d_te]).mean()), 2),
                    "phase_stage6_f1_pct": round(100.0 * float(compute_macro_f1(pd["manip_stage_u"][d_te], p_ms, 6)), 2),
                }
            print(
                f"  [ZS-Transfer {pair_key}] "
                f"dz(Raw/Glb/Dom)={zs_transfer[pair_key]['raw']['motion_dz_acc_pct']:.1f}/{zs_transfer[pair_key]['global_centered']['motion_dz_acc_pct']:.1f}/{zs_transfer[pair_key]['domain_centered']['motion_dz_acc_pct']:.1f} | "
                f"grip={zs_transfer[pair_key]['raw']['inter_grip_acc_pct']:.1f}/{zs_transfer[pair_key]['global_centered']['inter_grip_acc_pct']:.1f}/{zs_transfer[pair_key]['domain_centered']['inter_grip_acc_pct']:.1f} | "
                f"stage6_F1={zs_transfer[pair_key]['raw']['phase_stage6_f1_pct']:.1f}/{zs_transfer[pair_key]['global_centered']['phase_stage6_f1_pct']:.1f}/{zs_transfer[pair_key]['domain_centered']['phase_stage6_f1_pct']:.1f}",
                flush=True,
            )

    return {
        "pooled_pc_top15": pc_pool_top15,
        "dataset_identity_probe_acc_pct": dom_id_acc,
        "pooled_subspace_angles": pooled_sub_angles,
        "zero_shot_cross_dataset_probe_transfer": zs_transfer,
    }


def run_all(device: torch.device) -> None:
    ensure_dirs()
    t0 = time.monotonic()
    packs = {d: _load_pack(d) for d in ALL_DATASETS}
    mu_global = _compute_global_3ds_mean(packs)

    chain_sub, probe_vis_npz = _eval_chain_subspaces_and_probes(packs["chain"], mu_global, device)
    other_probes = _eval_other_dataset_probes(packs, device)
    pooled_and_zs = _eval_pooled_domain_and_cross_ds_probes(packs, mu_global, device)

    out = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "chain_subspace_analysis": chain_sub,
        "other_datasets_linear_probes": other_probes,
        "pooled_and_cross_dataset_subspaces": pooled_and_zs,
    }
    atomic_write_json(out, METRICS_DIR / "subspace_probe_diagnostics.json")
    np.savez(METRICS_DIR / "chain_probe_vis_adj240.npz", **probe_vis_npz)
    print(f"[Subspace ALL DONE] Elapsed {out['elapsed_sec']}s -> {METRICS_DIR / 'subspace_probe_diagnostics.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_all(device)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
