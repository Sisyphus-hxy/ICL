#!/usr/bin/env python3
"""D6.2 Phase 0.5: Incremental Action Prediction R² from Demo Fine-Grained Execution Attributes.

Core question:
  Conditioned on Query's current observation `obs_4x4(q, k)` (and task identity `T`), does
  additionally providing Demo's fine-grained execution attributes `g_demo` improve prediction
  accuracy of Query's subsequent ground-truth action chunk `A_q(k)`?

Strictly episode-disjoint 5-fold CV (task-stratified where applicable), evaluated with BOTH:
  - Regularized multi-output Ridge (GPU closed-form Cholesky with inner alpha selection)
  - Nonlinear 2-layer Residual MLP (PyTorch AdamW on GPU)

Evaluated across:
  1. `s5_train` (N=369 eps, 16,852 starts, u in {1,2}) on EXACT training target `actions_10d (16x10)`
     AND `exec_7d (12x7)` (pos_xy, pos_z, rot, grip).
  2. `val_u4`   (N=670 eps, ~30K starts, u=4) on `exec_7d (12x7)`.
  3. `test_u49` (N=500 eps, ~22K starts, u=49) on `exec_7d (12x7)` (tests large-pool headroom!).

Feature ablation ladder (all strictly episode-disjoint):
  - `M0_obs_only`           : Query current `obs_4x4(q, k)` only
  - `M0_plus_g_actual`      : `obs_4x4 + g_demo(actual/random)` (shows total gain incl. coarse task info)
  - `M1_obs_task`           : `obs_4x4 + Task_ID` (coarse task baseline!)
  - `M2a_actual_cross`      : `M1 + g_demo(actual_s5 / random_same_task)` -> Delta R² vs M1
  - `M2b_visual_v0`         : `M1 + g_demo(visual_dino_v0_top1)` -> Delta R² vs M1
  - `M2c_causal_step_d3`    : `M1 + g_demo(causal_step_prefix_d3_top1)` -> Delta R² vs M1
  - `M2d_diag_full_d3_zop`  : `M1 + g_demo(diag_full_d3_zop_top1)` (diagnostic full-video upper bound)
  - `M2e_oracle_core8`      : `M1 + g_demo(oracle_core8_top1)` (diagnostic physical Oracle for pool)
  - `M2f_query_self_ceil`   : `M1 + g_query_self` (Query's OWN fine-grained attrs — statistical power ceiling!)
  - `M2g_shuffled_wt_null`  : `M1 + g_demo(shuffled_within_task)` (null control -> ~0.000)

Broken down by:
  - All starts vs Release/Pre-Release window (`m in [m_rel-1, m_rel]`) vs per-stage (`0..4`)
  - All vs BiB (套碗) vs Non-BiB (非套碗)
  - Action dims: All, Pos XY, Pos Z, Rot, Gripper
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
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
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d6_2 import D3_CHUNK_CACHE, D62_GT_DIR, D62_PHASE0_DIR, MACRO_STAGE_NAMES, ensure_dirs
from exp_d.d6_2.phase0_pairing_compat import CORE8_ATTRS, SCALAR_ATTRS, STAGE_CHUNK_ATTRS, _stage_summaries, _unbiased_within_task_var

EP_ATTR_KEYS = [k for k, _ in SCALAR_ATTRS]  # 16D episode fine-grained attributes
STAGE_ATTR_KEYS = STAGE_CHUNK_ATTRS + ["ee_disp_x_cm", "ee_disp_y_cm", "ee_disp_z_cm"]  # 12D stage attributes


def _resample_torch_seq(x: torch.Tensor, n_pts: int = 10) -> torch.Tensor:
    L = int(x.shape[0])
    rest = x.shape[1:]
    flat = x.reshape(L, -1).transpose(0, 1).unsqueeze(0)
    out = F.interpolate(flat, size=n_pts, mode="linear", align_corners=(L > 1))
    return out.squeeze(0).transpose(0, 1).reshape((n_pts,) + rest)


def _extract_compact_obs_feat(s4_ep: torch.Tensor, k_idx: np.ndarray) -> np.ndarray:
    """Extract compact spatial+temporal feature from `obs_4x4 = [f_{k-1}, f_k]` (zero future frames!).

    Input `s4_ep`: `(L, 2, 16, 768)` float16/32.
    For each `k`:
      - cam0 & cam1 2x2 pooled patches of `f_k`: `2 * 4 * 768` -> mean-pooled + quadrant contrast -> compact
      - Actually: cam0 mean (768), cam1 mean (768), cam0 delta (768), cam1 delta (768) = 3,072D,
        then reduced to 256D via fold-internal SVD!
    """
    k_t = torch.from_numpy(k_idx.astype(np.int64))
    kp = (k_t - 1).clamp_min(0)
    fk = s4_ep[k_t].float()   # (N, 2, 16, 768)
    fp = s4_ep[kp].float()    # (N, 2, 16, 768)
    # 2x2 spatial grid mean for cam0/cam1 on fk + global mean delta
    fk_2x2 = fk.reshape(-1, 2, 4, 4, 768).reshape(-1, 2, 2, 2, 2, 2, 768).mean(dim=(3, 5))  # (N, 2, 2, 2, 768)
    fk_mean = fk.mean(dim=2)  # (N, 2, 768)
    df_mean = (fk - fp).mean(dim=2)  # (N, 2, 768)
    # Combine: global cam means (1536) + temporal deltas (1536) + 2x2 spatial std/quadrant PCA later
    # Keep 2x2 spatial means averaged over channel groups or full 2*4*768?
    # Better: concatenate [fk_mean (1536), df_mean (1536), fk_2x2_cam0_diff_LR (768), fk_2x2_cam0_diff_TB (768),
    #                      fk_2x2_cam1_diff_LR (768), fk_2x2_cam1_diff_TB (768)] = 6,144D (rich spatial + temporal!)
    c_lr = fk_2x2[:, :, :, 1, :].mean(dim=2) - fk_2x2[:, :, :, 0, :].mean(dim=2)  # (N, 2, 768)
    c_tb = fk_2x2[:, :, 1, :, :].mean(dim=2) - fk_2x2[:, :, 0, :, :].mean(dim=2)  # (N, 2, 768)
    out = torch.cat([fk_mean, df_mean, c_lr, c_tb], dim=1).reshape(len(k_idx), -1)  # (N, 6144)
    return out.numpy().astype(np.float32)


def _gpu_ridge_fit_predict(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    alphas: Tuple[float, ...] = (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0),
) -> torch.Tensor:
    """Fast GPU multi-output Ridge with internal 20% holdout alpha selection."""
    N, D = X_tr.shape
    # Center & standardize using train stats
    mu_x = X_tr.mean(dim=0, keepdim=True)
    sd_x = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr_n = (X_tr - mu_x) / sd_x
    Xte_n = (X_te - mu_x) / sd_x
    mu_y = Y_tr.mean(dim=0, keepdim=True)
    Ytr_c = Y_tr - mu_y

    # Deterministic 80/20 inner split for alpha selection
    n_in = int(0.8 * N)
    Xi_tr, Yi_tr = Xtr_n[:n_in], Ytr_c[:n_in]
    Xi_va, Yi_va = Xtr_n[n_in:], Ytr_c[n_in:]

    XtX_in = Xi_tr.T @ Xi_tr
    XtY_in = Xi_tr.T @ Yi_tr
    eye = torch.eye(D, device=X_tr.device, dtype=torch.float32)

    best_a = alphas[0]
    best_mse = float("inf")
    for a in alphas:
        W = torch.linalg.solve(XtX_in + a * eye, XtY_in)
        pred_va = Xi_va @ W
        mse = float(((pred_va - Yi_va) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_a = a

    # Refit on full train fold with best_a
    XtX = Xtr_n.T @ Xtr_n
    XtY = Xtr_n.T @ Ytr_c
    W_full = torch.linalg.solve(XtX + best_a * eye, XtY)
    return Xte_n @ W_full + mu_y


def _gpu_mlp_fit_predict(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_te: torch.Tensor,
    *,
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 512,
    hidden: int = 256,
) -> torch.Tensor:
    """Fast GPU 2-layer MLP with residual linear skip, AdamW, cosine LR, and inner early-stop."""
    torch.manual_seed(seed)
    N, D = X_tr.shape
    M = Y_tr.shape[1]
    dev = X_tr.device

    mu_x = X_tr.mean(dim=0, keepdim=True)
    sd_x = X_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Xtr_n = (X_tr - mu_x) / sd_x
    Xte_n = (X_te - mu_x) / sd_x
    mu_y = Y_tr.mean(dim=0, keepdim=True)
    sd_y = Y_tr.std(dim=0, keepdim=True).clamp_min(1e-5)
    Ytr_n = (Y_tr - mu_y) / sd_y

    # 85/15 inner split for early stopping
    perm = torch.randperm(N, device=dev)
    n_in = int(0.85 * N)
    tr_i, va_i = perm[:n_in], perm[n_in:]

    model = nn.Sequential(
        nn.Linear(D, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(hidden, M),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_va = float("inf")
    best_sd = None
    for ep in range(epochs):
        model.train()
        p_tr = tr_i[torch.randperm(len(tr_i), device=dev)]
        for s in range(0, len(p_tr), batch_size):
            b = p_tr[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(Xtr_n[b]), Ytr_n[b])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            va_loss = float(F.mse_loss(model(Xtr_n[va_i]), Ytr_n[va_i]).item())
            if va_loss < best_va:
                best_va = va_loss
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    with torch.inference_mode():
        pred_n = model(Xte_n)
    return pred_n * sd_y + mu_y


def _compute_action_r2(Y_true: np.ndarray, Y_pred: np.ndarray, mode: str = "exec7") -> Dict[str, float]:
    """Compute variance-weighted R² overall and by action semantic group."""
    def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
        return round(1.0 - ss_res / max(ss_tot, 1e-12), 5)

    out = {"all": _r2(Y_true, Y_pred)}
    if mode == "exec7":
        H = Y_true.shape[1] // 7
        yt3 = Y_true.reshape(-1, H, 7)
        yp3 = Y_pred.reshape(-1, H, 7)
        out["pos_xy"] = _r2(yt3[:, :, :2].reshape(-1, H * 2), yp3[:, :, :2].reshape(-1, H * 2))
        out["pos_z"] = _r2(yt3[:, :, 2:3].reshape(-1, H), yp3[:, :, 2:3].reshape(-1, H))
        out["rot"] = _r2(yt3[:, :, 3:6].reshape(-1, H * 3), yp3[:, :, 3:6].reshape(-1, H * 3))
        out["grip"] = _r2(yt3[:, :, 6:7].reshape(-1, H), yp3[:, :, 6:7].reshape(-1, H))
        out["step0_all"] = _r2(yt3[:, 0, :], yp3[:, 0, :])
    elif mode == "act10":
        H = Y_true.shape[1] // 10
        yt3 = Y_true.reshape(-1, H, 10)
        yp3 = Y_pred.reshape(-1, H, 10)
        out["pos_xy"] = _r2(yt3[:, :, :2].reshape(-1, H * 2), yp3[:, :, :2].reshape(-1, H * 2))
        out["pos_z"] = _r2(yt3[:, :, 2:3].reshape(-1, H), yp3[:, :, 2:3].reshape(-1, H))
        out["rot6d"] = _r2(yt3[:, :, 3:9].reshape(-1, H * 6), yp3[:, :, 3:9].reshape(-1, H * 6))
        out["grip"] = _r2(yt3[:, :, 9:10].reshape(-1, H), yp3[:, :, 9:10].reshape(-1, H))
    return out


def _build_split_dataset(
    split_name: str,
    gids: List[int],
    gt_all: Dict[int, Dict[str, Any]],
    stage_sum: Dict[int, Dict[int, Dict[str, float]]],
    s4_feats_cpu: torch.Tensor,
    loc_gid: Dict[int, Tuple[int, int]],
    chunk_latents_cpu: torch.Tensor,
    ep_chunk_spans: Dict[int, Tuple[int, int]],
    bm: Dict[str, Any],
    *,
    action_mode: str = "exec7",
    seed: int = 42,
) -> Dict[str, Any]:
    """Assemble stride-4 query starts, compact visual obs, task IDs, action chunks, and matched demo attrs."""
    rng = np.random.default_rng(seed)
    by_task: Dict[str, List[int]] = defaultdict(list)
    for g in sorted(gids):
        by_task[gt_all[g]["task"]].append(g)
    tasks_sorted = sorted(by_task.keys())
    task_to_id = {t: i for i, t in enumerate(tasks_sorted)}

    # Unbiased Core-8 std for Oracle pairing
    core8_std = np.array(
        [max(np.sqrt(_unbiased_within_task_var(by_task, lambda g, kk=k: gt_all[g][kk])), 1e-6) for k in CORE8_ATTRS],
        dtype=np.float64,
    )

    # Precompute episode-level pairing tables within each task
    v0_map, d3_seq_map, full_zop_map = {}, {}, {}
    ep_attr_vec: Dict[int, np.ndarray] = {}
    for g in gids:
        off, L = loc_gid[g]
        s4 = s4_feats_cpu[off : off + L].float()
        v0_map[g] = s4[0].reshape(32, -1).numpy()
        c_off, M = ep_chunk_spans[g]
        zc = chunk_latents_cpu[c_off : c_off + M].float()
        dm = zc.mean(dim=1).numpy()
        d3_seq_map[g] = (dm / (np.linalg.norm(dm, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)
        full_zop_map[g] = _resample_torch_seq(zc[:, :, CTX_DIM:].mean(dim=1), 10).reshape(-1).numpy()
        ep_attr_vec[g] = np.array([gt_all[g][k] for k in EP_ATTR_KEYS], dtype=np.float32)

    # Build episode-level donor maps for each pairing strategy
    donor_maps: Dict[str, Dict[int, int]] = {
        "actual_cross": {},
        "visual_v0": {},
        "diag_full_d3_zop": {},
        "oracle_core8": {},
        "shuffled_wt": {},
    }
    for t, t_gids in by_task.items():
        n_t = len(t_gids)
        v0_arr = np.stack([v0_map[g] for g in t_gids], axis=0)
        v0_n = v0_arr / (np.linalg.norm(v0_arr, axis=-1, keepdims=True) + 1e-8)
        S_v0 = np.einsum("npd,mpd->nm", v0_n, v0_n) / 32.0

        zop_arr = np.stack([full_zop_map[g] for g in t_gids], axis=0)
        zop_n = zop_arr / (np.linalg.norm(zop_arr, axis=-1, keepdims=True) + 1e-8)
        S_zop = zop_n @ zop_n.T

        c8 = np.stack([[gt_all[g][k] for k in CORE8_ATTRS] for g in t_gids], axis=0) / core8_std[None, :]
        S_ora = -np.linalg.norm(c8[:, None, :] - c8[None, :, :], axis=-1)

        for i, qg in enumerate(t_gids):
            others = [t_gids[j] for j in range(n_t) if j != i]
            donor_maps["actual_cross"][qg] = int(others[rng.integers(0, len(others))])
            donor_maps["shuffled_wt"][qg] = int(others[rng.integers(0, len(others))])
            sv = S_v0[i].copy()
            sv[i] = -1e18
            donor_maps["visual_v0"][qg] = t_gids[int(np.argmax(sv))]
            sz = S_zop[i].copy()
            sz[i] = -1e18
            donor_maps["diag_full_d3_zop"][qg] = t_gids[int(np.argmax(sz))]
            so = S_ora[i].copy()
            so[i] = -1e18
            donor_maps["oracle_core8"][qg] = t_gids[int(np.argmax(so))]

    # Helper to build 28D demo attribute vector strictly from Demo `dg` ONLY (ZERO Query GT stage leakage!):
    # 16D episode fine-grained attributes + 12D demo's release-stage (stage 3) fine-grained attributes
    def _demo_attr_vec(dg: int) -> np.ndarray:
        ev = ep_attr_vec[dg]
        st_d = stage_sum[dg].get(3) or next(iter(stage_sum[dg].values()))
        sv = np.array([st_d[k] for k in STAGE_ATTR_KEYS], dtype=np.float32)
        return np.concatenate([ev, sv], axis=0)  # (28,)

    # Load actions & build start-level arrays
    ep_base = int(bm["ep_id_base"])
    act_offsets_all = bm["act_offsets"]
    act_strict_all = bm["actions_10d_strict"]
    ep_lengths_all = bm["ep_lengths"]

    obs_list, y_list, gid_list, tid_list, stage_list, bib_list, is_relwin_list = [], [], [], [], [], [], []
    g_feats: Dict[str, List[np.ndarray]] = {
        "actual_cross": [],
        "visual_v0": [],
        "causal_step_d3": [],
        "diag_full_d3_zop": [],
        "oracle_core8": [],
        "query_self": [],
        "shuffled_wt": [],
    }

    # Cache open HDF5 handles by path for fast 7D raw action reading
    h5_cache: Dict[str, h5py.File] = {}
    try:
        for g in sorted(gids):
            ep = gt_all[g]
            T20 = int(ep["T"])
            off_s4, len_s4 = loc_gid[g]
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            ks = np.clip(ks, 0, len_s4 - 1)
            n_k = len(ks)

            obs_ep = _extract_compact_obs_feat(s4_feats_cpu[off_s4 : off_s4 + len_s4], ks)
            obs_list.append(obs_ep)

            if action_mode == "act10":
                loc_ep = g - ep_base
                a_off = int(act_offsets_all[loc_ep])
                ep_act = act_strict_all[a_off : a_off + int(ep_lengths_all[loc_ep])]
                t_grid = np.minimum(fs[:, None] + np.arange(ACTION_HORIZON)[None, :], len(ep_act) - 1)
                y_ep = ep_act[t_grid].reshape(n_k, -1).astype(np.float32)  # (n_k, 160)
            else:
                hp = ep["h5_path"]
                if hp not in h5_cache:
                    h5_cache[hp] = h5py.File(hp, "r")
                raw_a = np.asarray(h5_cache[hp]["data"][ep["demo_key"]]["actions"][:], dtype=np.float32)  # (T, 7)
                t_grid = np.minimum(fs[:, None] + np.arange(EXEC_HORIZON)[None, :], len(raw_a) - 1)
                y_ep = raw_a[t_grid].reshape(n_k, -1).astype(np.float32)  # (n_k, 84)
            y_list.append(y_ep)

            M = int(ep["M"])
            ms = np.clip(ks // CHUNK_FRAMES_S4, 0, M - 1)
            m_rel = int(ep["m_release"])
            stages = np.array([int(ep["chunks"][int(m)]["macro_stage"]) for m in ms], dtype=np.int32)
            relwin = (ms >= max(0, m_rel - 1)) & (ms <= m_rel)

            gid_list.append(np.full(n_k, g, dtype=np.int32))
            tid_list.append(np.full(n_k, task_to_id[ep["task"]], dtype=np.int32))
            stage_list.append(stages)
            bib_list.append(np.full(n_k, int(ep["is_bib"]), dtype=np.int32))
            is_relwin_list.append(relwin.astype(np.int32))

            # Causal step-level D3 prefix donor per chunk m_step (strictly <= m_step, ZERO future frames!)
            t_gids = by_task[ep["task"]]
            qd3 = d3_seq_map[g]
            causal_donor_by_m: Dict[int, int] = {}
            for m_u in sorted(set(ms.tolist())):
                q_pref = qd3[: m_u + 1]
                best_d, best_s = -1, -1e18
                for dg in t_gids:
                    if dg == g:
                        continue
                    dd3 = d3_seq_map[dg]
                    idx_d = np.minimum(np.arange(m_u + 1), len(dd3) - 1)
                    sc = float(np.mean(np.sum(q_pref * dd3[idx_d], axis=-1)))
                    if sc > best_s:
                        best_s = sc
                        best_d = dg
                causal_donor_by_m[m_u] = best_d

            # Assemble 28D demo attributes strictly from Demo `dg` (ZERO Query GT stage leakage!)
            for kname in ("actual_cross", "visual_v0", "diag_full_d3_zop", "oracle_core8", "shuffled_wt"):
                dg = donor_maps[kname][g]
                dv = _demo_attr_vec(dg)
                g_feats[kname].append(np.repeat(dv[None, :], n_k, axis=0))
            qv = _demo_attr_vec(g)
            g_feats["query_self"].append(np.repeat(qv[None, :], n_k, axis=0))
            g_feats["causal_step_d3"].append(
                np.stack([_demo_attr_vec(causal_donor_by_m[int(m)]) for m in ms], axis=0)
            )
    finally:
        for f in h5_cache.values():
            f.close()

    # Build 5-fold episode-disjoint task-stratified folds
    ep_fold: Dict[int, int] = {}
    for t_idx, t in enumerate(tasks_sorted):
        t_gids = sorted(by_task[t])
        for i, g in enumerate(t_gids):
            ep_fold[g] = (i + t_idx) % 5

    gids_arr = np.concatenate(gid_list)
    folds_arr = np.array([ep_fold[int(g)] for g in gids_arr], dtype=np.int32)

    return {
        "split_name": split_name,
        "action_mode": action_mode,
        "n_tasks": len(tasks_sorted),
        "X_obs_raw": np.concatenate(obs_list, axis=0),
        "Y": np.concatenate(y_list, axis=0),
        "gids": gids_arr,
        "tids": np.concatenate(tid_list),
        "stages": np.concatenate(stage_list),
        "is_bib": np.concatenate(bib_list),
        "is_relwin": np.concatenate(is_relwin_list),
        "folds": folds_arr,
        "g_feats": {k: np.concatenate(v, axis=0) for k, v in g_feats.items()},
    }


def _run_cv_suite(
    ds: Dict[str, Any],
    device: torch.device,
    *,
    obs_pca_dim: int = 256,
    run_mlp: bool = True,
) -> Dict[str, Any]:
    """Run 5-fold episode-disjoint CV on Ridge (and MLP) for all feature ladders."""
    X_raw = ds["X_obs_raw"]
    Y_np = ds["Y"]
    tids = ds["tids"]
    folds = ds["folds"]
    n_tasks = ds["n_tasks"]
    N = len(Y_np)
    amode = ds["action_mode"]

    # Task one-hot matrix (N, n_tasks)
    T_oh = np.zeros((N, n_tasks), dtype=np.float32)
    T_oh[np.arange(N), tids] = 1.0

    # Precompute fold-strict SVD projection of X_raw (zero leakage across folds!)
    X_obs_folds: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for fi in range(5):
        tr_m = folds != fi
        te_m = folds == fi
        Xtr_t = torch.from_numpy(X_raw[tr_m]).to(device)
        Xte_t = torch.from_numpy(X_raw[te_m]).to(device)
        mu = Xtr_t.mean(dim=0, keepdim=True)
        Xtr_c = Xtr_t - mu
        Xte_c = Xte_t - mu
        # Randomized low-rank SVD on GPU (super fast!)
        _, _, V = torch.svd_lowrank(Xtr_c, q=min(obs_pca_dim + 16, Xtr_c.shape[1]), niter=3)
        V_k = V[:, :obs_pca_dim]
        X_obs_folds[fi] = (Xtr_c @ V_k, Xte_c @ V_k)

    # Feature configurations to evaluate
    configs = [
        ("M0_obs_only", False, None),
        ("M0_plus_g_actual", False, "actual_cross"),
        ("M1_obs_task", True, None),
        ("M2a_actual_cross", True, "actual_cross"),
        ("M2b_visual_v0", True, "visual_v0"),
        ("M2c_causal_step_d3", True, "causal_step_d3"),
        ("M2d_diag_full_d3_zop", True, "diag_full_d3_zop"),
        ("M2e_oracle_core8", True, "oracle_core8"),
        ("M2f_query_self_ceil", True, "query_self"),
        ("M2g_shuffled_wt_null", True, "shuffled_wt"),
    ]

    # Pre-split masks for detailed reporting
    slices: Dict[str, np.ndarray] = {
        "all_starts": np.ones(N, dtype=bool),
        "bib_all": ds["is_bib"] == 1,
        "non_bib_all": ds["is_bib"] == 0,
        "release_win_all": ds["is_relwin"] == 1,
        "release_win_bib": (ds["is_relwin"] == 1) & (ds["is_bib"] == 1),
        "release_win_non_bib": (ds["is_relwin"] == 1) & (ds["is_bib"] == 0),
    }
    for s in range(5):
        slices[f"stage_{MACRO_STAGE_NAMES[s]}"] = ds["stages"] == s

    def _eval_model_family(family: str) -> Dict[str, Any]:
        preds_by_cfg: Dict[str, np.ndarray] = {}
        for cname, use_task, g_key in configs:
            # For MLP, run the core set to keep runtime fast (~1 min)
            if family == "mlp" and cname not in (
                "M0_obs_only",
                "M1_obs_task",
                "M2a_actual_cross",
                "M2b_visual_v0",
                "M2e_oracle_core8",
                "M2f_query_self_ceil",
            ):
                continue
            oof = np.empty_like(Y_np)
            for fi in range(5):
                tr_m = folds != fi
                te_m = folds == fi
                tr_parts = [X_obs_folds[fi][0]]
                te_parts = [X_obs_folds[fi][1]]
                if use_task:
                    tr_parts.append(torch.from_numpy(T_oh[tr_m]).to(device))
                    te_parts.append(torch.from_numpy(T_oh[te_m]).to(device))
                if g_key is not None:
                    tr_parts.append(torch.from_numpy(ds["g_feats"][g_key][tr_m]).to(device))
                    te_parts.append(torch.from_numpy(ds["g_feats"][g_key][te_m]).to(device))
                Xtr = torch.cat(tr_parts, dim=1)
                Xte = torch.cat(te_parts, dim=1)
                Ytr = torch.from_numpy(Y_np[tr_m]).to(device)
                if family == "ridge":
                    p_te = _gpu_ridge_fit_predict(Xtr, Ytr, Xte)
                else:
                    p_te = _gpu_mlp_fit_predict(Xtr, Ytr, Xte, seed=42 + fi)
                oof[te_m] = p_te.cpu().numpy()
            preds_by_cfg[cname] = oof

        # Compute R² and incremental ΔR² (vs M1_obs_task!) for every slice
        res: Dict[str, Any] = {}
        for sl_name, sl_mask in slices.items():
            if int(sl_mask.sum()) < 20:
                continue
            yt_sl = Y_np[sl_mask]
            sl_res: Dict[str, Any] = {"n_samples": int(sl_mask.sum())}
            m1_metrics = _compute_action_r2(yt_sl, preds_by_cfg["M1_obs_task"][sl_mask], mode=amode)
            m0_metrics = _compute_action_r2(yt_sl, preds_by_cfg["M0_obs_only"][sl_mask], mode=amode)
            for cname, oof in preds_by_cfg.items():
                m = _compute_action_r2(yt_sl, oof[sl_mask], mode=amode)
                delta_vs_m1 = {k: round(m[k] - m1_metrics[k], 5) for k in m}
                delta_vs_m0 = {k: round(m[k] - m0_metrics[k], 5) for k in m}
                sl_res[cname] = {
                    "r2": m,
                    "delta_r2_vs_M1_obs_task": delta_vs_m1,
                    "delta_r2_vs_M0_obs": delta_vs_m0,
                }
            res[sl_name] = sl_res
        return res

    out = {"ridge": _eval_model_family("ridge")}
    if run_mlp:
        out["mlp"] = _eval_model_family("mlp")
    return out


def main() -> None:
    ensure_dirs()
    t0 = time.monotonic()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(42)

    with open(D62_GT_DIR / "combo_fine_gt_aug.pkl", "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)
    stage_sum = _stage_summaries(gt_all)

    bm = load_benchmark_metadata_and_actions("combination")
    all_gids = sorted(gt_all.keys())
    idx = P4x4ShardIndex(p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, benchmark="combination")
    s4_feats_cpu, loc_gid = idx.load_episodes_to_gpu(all_gids, device=torch.device("cpu"))

    cc = torch.load(D3_CHUNK_CACHE, map_location="cpu", weights_only=False)
    chunk_latents_cpu = cc["chunk_latents"]
    ep_chunk_spans = cc["ep_chunk_spans"]
    del cc

    s5_gids = [g for g in all_gids if gt_all[g]["split"] == "train"]
    val_gids = [g for g in all_gids if gt_all[g]["split"] == "val"]
    test_gids = [g for g in all_gids if gt_all[g]["split"] == "test"]

    report: Dict[str, Any] = {"experiments": {}}
    specs = [
        ("s5_train_act10", s5_gids, "act10", True),
        ("s5_train_exec7", s5_gids, "exec7", True),
        ("val_u4_exec7", val_gids, "exec7", False),
        ("test_u49_exec7", test_gids, "exec7", True),
    ]

    for exp_name, gids, amode, do_mlp in specs:
        t1 = time.monotonic()
        print(f"[D6.2 Phase 0.5] Building dataset `{exp_name}` (N_eps={len(gids)}, mode={amode})...", flush=True)
        ds = _build_split_dataset(
            exp_name, gids, gt_all, stage_sum, s4_feats_cpu, loc_gid, chunk_latents_cpu, ep_chunk_spans, bm, action_mode=amode
        )
        print(f"  -> {len(ds['Y']):,} starts, Y={ds['Y'].shape}; running 5-fold CV (ridge + mlp={do_mlp})...", flush=True)
        res = _run_cv_suite(ds, device=device, obs_pca_dim=256, run_mlp=do_mlp)
        report["experiments"][exp_name] = {
            "n_episodes": len(gids),
            "n_starts": int(len(ds["Y"])),
            "action_mode": amode,
            "results": res,
            "elapsed_sec": round(time.monotonic() - t1, 2),
        }
        # Print concise key table
        for fam in res:
            print(f"\n  [{exp_name} | {fam}] Incremental R² vs M1 (Obs + Task_ID):", flush=True)
            for sl in ("all_starts", "release_win_all", "release_win_bib", "release_win_non_bib"):
                if sl not in res[fam]:
                    continue
                sdict = res[fam][sl]
                m0 = sdict["M0_obs_only"]["r2"]["all"]
                m1 = sdict["M1_obs_task"]["r2"]["all"]
                print(f"    Slice `{sl}` (n={sdict['n_samples']}): M0(obs)={m0:.4f}, M1(obs+task)={m1:.4f} (Δtask={m1-m0:+.4f})", flush=True)
                for cname in ("M2a_actual_cross", "M2b_visual_v0", "M2c_causal_step_d3", "M2d_diag_full_d3_zop", "M2e_oracle_core8", "M2f_query_self_ceil", "M2g_shuffled_wt_null"):
                    if cname not in sdict:
                        continue
                    c = sdict[cname]
                    dr = c["delta_r2_vs_M1_obs_task"]
                    print(
                        f"      {cname:22s} | R2={c['r2']['all']:.4f} | ΔR2_all={dr['all']:+.5f} "
                        f"| Δxy={dr['pos_xy']:+.5f} Δz={dr['pos_z']:+.5f} Δgrip={dr['grip']:+.5f}",
                        flush=True,
                    )

    report["elapsed_sec"] = round(time.monotonic() - t0, 2)
    out_path = D62_PHASE0_DIR / "phase0_5_action_incremental_r2.json"
    atomic_write_json(report, out_path)
    print(f"\n[D6.2 Phase 0.5 DONE] Saved -> {out_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
