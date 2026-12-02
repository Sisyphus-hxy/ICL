#!/usr/bin/env python3
"""DEX1 Phase 4 — Comprehensive Dexterous Behavior Representation Evaluation Suite.

STRICT ZERO-LEAKAGE PROTOCOL:
  - Loads frozen pretrained encoders ONLY (`last_ema.pt` or `best.pt`).
  - Action/state/task/scene labels from `dex1/cache/eval_only/` are used EXCLUSIVELY here
    for offline probing and retrieval evaluation — NEVER during pretraining!
  - All linear/Ridge/logistic probes are fitted STRICTLY on `train` split of the 46 seen tasks
    (hyperparameters selected on `val`), and evaluated ZERO-SHOT on:
      (a) `test_id` (46 seen tasks, unseen sessions, including unseen-table `Wood049`)
      (b) `test_unseen` (8 completely unseen object/interaction tasks!)

Covers all 8 Phase 4 evaluation axes + full `z_full` vs `z_op` vs `z_res` decomposition:
  1. Cross-Object Behavior Retrieval (strictly masking same-task/object candidates!)
  2. Cross-Scene Behavior Consistency (across different scenes & unseen table `Wood049` + scene leakage probe)
  3. Fingertip-Object Relative Motion Prediction (future 4-horizon palm + 40D finger delta + action delta)
  4. Multi-Finger Coordination Prediction (5-finger flexion velocities, thumb-finger pinch coupling, bimanual coord)
  5. Contact State / Transition Prediction (finger compliance contact intensity, binary contact AUROC,
     contact onset/release transition AUROC, 4-phase manipulation balanced accuracy)
  6. Grasp Configuration Representation (mid-window 40D multi-finger grasp posture + palm orientation R2)
  7. Unseen Object / Interaction Generalization (per-task breakdown across all 8 held-out unseen tasks)
  8. Dual-Rank Information Division & Effective Rank (`erank_full`, `erank_op`, `erank_res`, `res/op RMS`,
     and side-by-side `z_op` vs `z_res` vs `z_full` metrics across all benchmarks)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

REPO_ROOT = Path("/data2/huangxiangyun/project/icl")
sys.path.insert(0, str(REPO_ROOT))

from dex.dex1 import EVAL_CACHE_DIR, OUTPUT_DIR, VISUAL_CACHE_DIR, WINDOW_LEN
from dex.dex1.models import DEXPretrainModel
from dex.dex1.pretrain import atomic_write_json, compute_effective_rank


def sample_eval_clip_indices(
    episodes: List[Dict[str, Any]],
    ep_lengths: np.ndarray,
    *,
    train_clips: int = 12000,
    val_clips: int = 3000,
    test_id_clips: int = 4000,
    test_unseen_clips: int = 4000,
    seed: int = 202612,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Deterministically sample balanced clip (ep_id, start_frame) pools per split."""
    rng = np.random.default_rng(seed)
    target_counts = {
        "train": train_clips,
        "val": val_clips,
        "test_id": test_id_clips,
        "test_unseen": test_unseen_clips,
    }
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for split_name, target_n in target_counts.items():
        ep_ids = [int(e["dex1_ep_id"]) for e in episodes if e["dex1_split"] == split_name]
        # Stratified across episodes (and therefore tasks/sessions)
        all_e, all_f = [], []
        per_ep = max(2, int(math.ceil(target_n / max(len(ep_ids), 1))))
        for eid in ep_ids:
            L = int(ep_lengths[eid])
            max_s = max(1, L - WINDOW_LEN)
            if max_s <= per_ep:
                starts = np.arange(0, max_s, dtype=np.int32)
            else:
                # Evenly spaced + small random jitter to cover start/middle/end phases
                grid = np.linspace(0, max_s - 1, per_ep, dtype=np.int32)
                starts = np.unique(grid)
            all_e.append(np.full(len(starts), eid, dtype=np.int32))
            all_f.append(starts)

        e_cat = np.concatenate(all_e)
        f_cat = np.concatenate(all_f)
        if len(e_cat) > target_n:
            idx = rng.choice(len(e_cat), size=target_n, replace=False)
            idx.sort()
            e_cat = e_cat[idx]
            f_cat = f_cat[idx]
        out[split_name] = (e_cat, f_cat)
    return out


def build_eval_targets(
    ep_ids: np.ndarray,
    start_frames: np.ndarray,
    states_52d: np.ndarray,
    actions_52d: np.ndarray,
    ep_offsets: np.ndarray,
    ep_lengths: np.ndarray,
    episodes: List[Dict[str, Any]],
    contact_thresholds: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Build all physical dexterous evaluation targets for a pool of clips."""
    N = len(ep_ids)
    L = WINDOW_LEN
    win = np.arange(L, dtype=np.int64)[None, :]
    c_len = ep_lengths[ep_ids].astype(np.int64)
    c_off = ep_offsets[ep_ids].astype(np.int64)
    raw = start_frames[:, None].astype(np.int64) + win
    clamped = np.minimum(raw, np.maximum(c_len - 1, 0)[:, None])
    g_idx = c_off[:, None] + clamped  # (N, 16)

    st = states_52d[g_idx]   # (N, 16, 52)
    ac = actions_52d[g_idx]  # (N, 16, 52)

    # 1. Fingertip-Object Relative Motion Targets (4 horizons: t+4, t+8, t+12, t+15 minus t)
    horizons = [3, 7, 11, 15]
    # Palm 6-DoF relative motion: R[0:6], L[26:32] -> (N, 4, 12)
    palm_idx = list(range(0, 6)) + list(range(26, 32))
    finger_idx = list(range(6, 26)) + list(range(32, 52))
    delta_palm = (st[:, horizons][:, :, palm_idx] - st[:, 0:1, palm_idx]).reshape(N, -1)       # 48D
    delta_finger = (st[:, horizons][:, :, finger_idx] - st[:, 0:1, finger_idx]).reshape(N, -1)  # 160D
    delta_action = (ac[:, horizons] - st[:, 0:1]).reshape(N, -1)                                # 208D
    # Combined relative motion descriptor for kinematic retrieval distance
    kin_motion_vec = np.concatenate([delta_palm * 3.0, delta_finger], axis=-1)  # scale meters vs rads

    # 2. Multi-Finger Coordination Targets
    # Reshape 20 finger joints per hand into (5 fingers, 4 joints)
    r_f = st[:, :, 6:26].reshape(N, L, 5, 4)   # right 5 fingers x 4 joints
    l_f = st[:, :, 32:52].reshape(N, L, 5, 4)  # left 5 fingers x 4 joints
    r_curl = r_f.mean(axis=-1)  # (N, L, 5) mean curl per finger
    l_curl = l_f.mean(axis=-1)  # (N, L, 5)
    # Per-finger curl change over window (10D)
    r_dcurl = r_curl[:, -1] - r_curl[:, 0]  # (N, 5)
    l_dcurl = l_curl[:, -1] - l_curl[:, 0]  # (N, 5)
    # Thumb-index & thumb-middle pinch coupling (change in thumb vs index/middle difference)
    r_pinch = np.stack(
        [
            (r_curl[:, -1, 0] + r_curl[:, -1, 1]) - (r_curl[:, 0, 0] + r_curl[:, 0, 1]),
            (r_curl[:, -1, 0] - r_curl[:, -1, 1]) - (r_curl[:, 0, 0] - r_curl[:, 0, 1]),
            (r_curl[:, -1, 0] + r_curl[:, -1, 2]) - (r_curl[:, 0, 0] + r_curl[:, 0, 2]),
            r_curl[:, 8, 1:].std(axis=-1),   # mid-window inter-finger spread (index..pinky)
            r_curl[:, -1, 1:].std(axis=-1) - r_curl[:, 0, 1:].std(axis=-1),
        ],
        axis=-1,
    )
    l_pinch = np.stack(
        [
            (l_curl[:, -1, 0] + l_curl[:, -1, 1]) - (l_curl[:, 0, 0] + l_curl[:, 0, 1]),
            (l_curl[:, -1, 0] - l_curl[:, -1, 1]) - (l_curl[:, 0, 0] - l_curl[:, 0, 1]),
            (l_curl[:, -1, 0] + l_curl[:, -1, 2]) - (l_curl[:, 0, 0] + l_curl[:, 0, 2]),
            l_curl[:, 8, 1:].std(axis=-1),
            l_curl[:, -1, 1:].std(axis=-1) - l_curl[:, 0, 1:].std(axis=-1),
        ],
        axis=-1,
    )
    # Cross-finger temporal synergy: normalized dot product of thumb velocity vs other fingers
    r_vel = np.diff(r_curl, axis=1)  # (N, 15, 5)
    l_vel = np.diff(l_curl, axis=1)
    r_syn = np.einsum("nt,ntf->nf", r_vel[:, :, 0], r_vel[:, :, 1:]) / (
        np.linalg.norm(r_vel[:, :, 0], axis=1, keepdims=True)
        * np.linalg.norm(r_vel[:, :, 1:], axis=1)
        + 1e-4
    )  # (N, 4)
    l_syn = np.einsum("nt,ntf->nf", l_vel[:, :, 0], l_vel[:, :, 1:]) / (
        np.linalg.norm(l_vel[:, :, 0], axis=1, keepdims=True)
        * np.linalg.norm(l_vel[:, :, 1:], axis=1)
        + 1e-4
    )  # (N, 4)
    # Bimanual coordination: palm distance change, relative palm displacement, bimanual speed ratio
    p_dist = np.linalg.norm(st[:, :, 0:3] - st[:, :, 26:29], axis=-1)  # (N, 16)
    r_sp = np.linalg.norm(np.diff(st[:, :, 0:3], axis=1), axis=-1).mean(axis=1)
    l_sp = np.linalg.norm(np.diff(st[:, :, 26:29], axis=1), axis=-1).mean(axis=1)
    biman_coord = np.stack(
        [
            p_dist[:, -1] - p_dist[:, 0],
            p_dist[:, 8],
            r_sp - l_sp,
            (r_sp + l_sp),
            l_sp / (r_sp + l_sp + 1e-4),
        ],
        axis=-1,
    )  # (N, 5)
    multifinger_coord = np.concatenate(
        [r_dcurl, l_dcurl, r_pinch, l_pinch, r_syn, l_syn, biman_coord], axis=-1
    ).astype(np.float32)  # 33D

    # 3. Contact State & Transition Targets (PhysX position-control finger compliance residual!)
    r_comp = np.linalg.norm(ac[:, :, 6:26] - st[:, :, 6:26], axis=-1)    # (N, 16)
    l_comp = np.linalg.norm(ac[:, :, 32:52] - st[:, :, 32:52], axis=-1)  # (N, 16)
    comp = np.maximum(r_comp, l_comp)  # (N, 16)
    comp_start = comp[:, :4].mean(axis=1)
    comp_mid = comp[:, 6:10].mean(axis=1)
    comp_end = comp[:, 12:].mean(axis=1)

    if contact_thresholds is None:
        contact_thresholds = {
            "tau_mid": float(np.percentile(comp_mid, 50)),
            "tau_low": float(np.percentile(comp_mid, 40)),
            "tau_high": float(np.percentile(comp_mid, 60)),
            "tau_delta": float(np.percentile(np.abs(comp_end - comp_start), 65)),
        }

    tau_mid = contact_thresholds["tau_mid"]
    tau_low = contact_thresholds["tau_low"]
    tau_high = contact_thresholds["tau_high"]
    tau_delta = contact_thresholds["tau_delta"]

    contact_state_bin = (comp_mid >= tau_mid).astype(np.int64)
    is_onset = ((comp_start < tau_low) & (comp_end > tau_high)) | (
        (comp_end - comp_start) > tau_delta
    )
    is_release = ((comp_start > tau_high) & (comp_end < tau_low)) | (
        (comp_start - comp_end) > tau_delta
    )
    contact_trans_bin = (is_onset | is_release).astype(np.int64)
    # 4-phase: 0=free/approach, 1=contact_onset, 2=sustained_contact, 3=release
    phase_4 = np.zeros(N, dtype=np.int64)
    phase_4[comp_mid >= tau_mid] = 2
    phase_4[is_onset] = 1
    phase_4[is_release] = 3

    d_comp = comp_end - comp_start
    contact_reg = np.stack(
        [
            np.log1p(np.maximum(r_comp[:, 8], 0.0)),
            np.log1p(np.maximum(l_comp[:, 8], 0.0)),
            np.log1p(np.maximum(comp_start, 0.0)),
            np.log1p(np.maximum(comp_mid, 0.0)),
            np.log1p(np.maximum(comp_end, 0.0)),
            np.sign(d_comp) * np.log1p(np.abs(d_comp)),
        ],
        axis=-1,
    ).astype(np.float32)
    assert np.isfinite(contact_reg).all(), "Non-finite contact_reg!"

    # 4. Grasp Configuration Targets (mid-window 40D finger joints + 6D palm orientations + 10D finger curls)
    grasp_joints_40 = st[:, 8, finger_idx].astype(np.float32)
    palm_rot_6 = np.concatenate([st[:, 8, 3:6], st[:, 8, 29:32]], axis=-1).astype(np.float32)
    grasp_config = np.concatenate(
        [grasp_joints_40, palm_rot_6, r_curl[:, 8], l_curl[:, 8]], axis=-1
    ).astype(np.float32)  # 56D

    # Metadata arrays
    task_names = np.array([episodes[int(e)]["source_task"] for e in ep_ids])
    fam_names = np.array([episodes[int(e)]["behavior_family"] for e in ep_ids])
    table_names = np.array([episodes[int(e)]["table"] for e in ep_ids])
    scene_names = np.array([episodes[int(e)]["scene_id"] for e in ep_ids])
    is_unseen_table = np.array([bool(episodes[int(e)]["is_unseen_table"]) for e in ep_ids], dtype=bool)
    is_bimanual = np.array([len(episodes[int(e)]["active_sides"]) == 2 for e in ep_ids], dtype=bool)

    return (
        {
            "delta_palm": delta_palm.astype(np.float32),
            "delta_finger": delta_finger.astype(np.float32),
            "delta_action": delta_action.astype(np.float32),
            "kin_motion_vec": kin_motion_vec.astype(np.float32),
            "multifinger_coord": multifinger_coord,
            "contact_reg": contact_reg,
            "contact_state_bin": contact_state_bin,
            "contact_trans_bin": contact_trans_bin,
            "phase_4": phase_4,
            "grasp_config": grasp_config,
            "task_names": task_names,
            "fam_names": fam_names,
            "table_names": table_names,
            "scene_names": scene_names,
            "is_unseen_table": is_unseen_table,
            "is_bimanual": is_bimanual,
        },
        contact_thresholds,
    )


def fit_eval_ridge_gpu(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    alphas: Tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> Dict[str, Any]:
    """Fast GPU closed-form Ridge regression with alpha selected strictly on `val`."""
    # Standardize X using train stats only
    x_mean = X_tr.mean(axis=0, keepdims=True)
    x_std = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    y_std = np.maximum(Y_tr.std(axis=0, keepdims=True), 1e-5)

    Xtr_t = torch.from_numpy(((X_tr - x_mean) / x_std).astype(np.float32)).to(device)
    Ytr_t = torch.from_numpy(((Y_tr - y_mean) / y_std).astype(np.float32)).to(device)
    Xva_t = torch.from_numpy(((X_va - x_mean) / x_std).astype(np.float32)).to(device)
    Yva_t = torch.from_numpy(((Y_va - y_mean) / y_std).astype(np.float32)).to(device)

    D = Xtr_t.shape[1]
    XtX = Xtr_t.T @ Xtr_t
    XtY = Xtr_t.T @ Ytr_t
    eye = torch.eye(D, device=device, dtype=torch.float32)

    best_alpha = alphas[0]
    best_va_mse = float("inf")
    best_W = None
    for a in alphas:
        W = torch.linalg.solve(XtX + float(a) * eye, XtY)
        pred_va = Xva_t @ W
        mse = float((pred_va - Yva_t).square().mean().item())
        if mse < best_va_mse:
            best_va_mse = mse
            best_alpha = a
            best_W = W

    assert best_W is not None
    res: Dict[str, Any] = {"best_alpha": best_alpha}
    for name, (Xe, Ye) in eval_sets.items():
        Xe_t = torch.from_numpy(((Xe - x_mean) / x_std).astype(np.float32)).to(device)
        Ye_t = torch.from_numpy(((Ye - y_mean) / y_std).astype(np.float32)).to(device)
        pred = Xe_t @ best_W
        sse = float((pred - Ye_t).square().sum().item())
        sst = float((Ye_t - Ye_t.mean(dim=0, keepdim=True)).square().sum().item())
        r2 = 1.0 - sse / max(sst, 1e-8)
        nmse = float((pred - Ye_t).square().mean().item())
        res[f"{name}_r2"] = round(r2, 4)
        res[f"{name}_nmse"] = round(nmse, 5)
    return res


def fit_eval_classifier(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    eval_sets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    *,
    is_binary: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Exact convex L2-regularized balanced linear probe on GPU (100x faster than CPU sklearn)."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_mean = X_tr.mean(axis=0, keepdims=True)
    x_std = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)

    Xtr_t = torch.from_numpy(((X_tr - x_mean) / x_std).astype(np.float32)).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    num_classes = 2 if is_binary else int(y_tr.max()) + 1

    # Class-balanced weights matching sklearn class_weight="balanced"
    counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
    weights = len(y_tr) / (num_classes * np.maximum(counts, 1.0))
    cw_t = torch.from_numpy(weights).to(dev)

    D = Xtr_t.shape[1]
    head = torch.nn.Linear(D, num_classes).to(dev)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)

    # Convex L2-regularized multinomial logistic regression solved with GPU L-BFGS (exact!)
    l2_reg = 5.0 / max(len(y_tr), 1)
    opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=60, history_size=20, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        logits = head(Xtr_t)
        loss = F.cross_entropy(logits, ytr_t, weight=cw_t) + 0.5 * l2_reg * head.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)

    out: Dict[str, float] = {}
    with torch.no_grad():
        for name, (Xe, ye) in eval_sets.items():
            Xe_t = torch.from_numpy(((Xe - x_mean) / x_std).astype(np.float32)).to(dev)
            logits = head(Xe_t)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            yp = probs.argmax(axis=-1)
            if is_binary:
                out[f"{name}_auroc"] = round(float(roc_auc_score(ye, probs[:, 1])), 4)
                out[f"{name}_f1"] = round(float(f1_score(ye, yp)), 4)
            else:
                out[f"{name}_bal_acc"] = round(float(balanced_accuracy_score(ye, yp)), 4)
                out[f"{name}_macro_f1"] = round(float(f1_score(ye, yp, average="macro")), 4)
    return out


def eval_cross_object_retrieval(
    Z_query: np.ndarray,
    meta_query: Dict[str, np.ndarray],
    Z_bank: np.ndarray,
    meta_bank: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate strict Cross-Object Behavior Retrieval (masking ALL same-task/object candidates!)."""
    zq = F.normalize(torch.from_numpy(Z_query.astype(np.float32)).to(device), dim=-1)
    zb = F.normalize(torch.from_numpy(Z_bank.astype(np.float32)).to(device), dim=-1)
    sim = zq @ zb.T  # (Nq, Nb)

    # Strictly mask out SAME source_task (forces 100% cross-object retrieval!)
    tq = meta_query["task_names"]
    tb = meta_bank["task_names"]
    same_task = torch.from_numpy(tq[:, None] == tb[None, :]).to(device)
    sim_xobj = sim.masked_fill(same_task, -1e4)

    top5 = torch.topk(sim_xobj, k=5, dim=-1).indices.cpu().numpy()  # (Nq, 5)
    top1 = top5[:, 0]

    fq = meta_query["fam_names"]
    fb = meta_bank["fam_names"]
    r1_fam = float(np.mean(fb[top1] == fq))
    r5_fam = float(np.mean(np.any(fb[top5] == fq[:, None], axis=1)))

    # Kinematic motion alignment of Top-1 Cross-Object retrieved donor (pure motion transferability!)
    kq = meta_query["kin_motion_vec"]
    kb = meta_bank["kin_motion_vec"]
    k_std = np.maximum(kb.std(axis=0, keepdims=True), 1e-4)
    kq_n = kq / k_std
    kb_n = kb / k_std
    top1_kin_mse = float(np.mean((kq_n - kb_n[top1]) ** 2))

    # Random cross-object baseline for normalized reduction ratio
    rng = np.random.default_rng(0)
    rand_idx = rng.integers(0, len(kb_n), size=len(kq_n))
    rand_kin_mse = float(np.mean((kq_n - kb_n[rand_idx]) ** 2))
    kin_mse_red = 1.0 - top1_kin_mse / max(rand_kin_mse, 1e-8)

    return {
        "xobj_fam_r1": round(r1_fam, 4),
        "xobj_fam_r5": round(r5_fam, 4),
        "xobj_top1_kin_mse": round(top1_kin_mse, 4),
        "xobj_kin_mse_red": round(kin_mse_red, 4),
    }


def eval_cross_scene_consistency(
    Z_id: np.ndarray,
    meta_id: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate Cross-Scene Behavior Consistency (across different visual scenes & unseen table Wood049)."""
    N = len(Z_id)
    z = F.normalize(torch.from_numpy(Z_id.astype(np.float32)).to(device), dim=-1)
    sim_z = (z @ z.T).cpu().numpy()

    # Find kinematically matched pairs across DIFFERENT scenes (same behavior, different scene!)
    kn = meta_id["kin_motion_vec"]
    kn = kn / np.maximum(kn.std(axis=0, keepdims=True), 1e-4)
    kn_t = torch.from_numpy(kn.astype(np.float32)).to(device)
    # Pairwise squared L2 distance in kinematics
    sq = (kn_t ** 2).sum(dim=1, keepdim=True)
    d2 = (sq + sq.T - 2.0 * (kn_t @ kn_t.T)).clamp_min(0.0).cpu().numpy()

    scenes = meta_id["scene_names"]
    tables = meta_id["table_names"]
    is_ut = meta_id["is_unseen_table"]

    # (a) Different scene_id (different table/palette/context)
    diff_scene = scenes[:, None] != scenes[None, :]
    d2_ds = np.where(diff_scene, d2, 1e9)
    kin_nn_ds = np.argmin(d2_ds, axis=1)
    cos_xscene = float(np.mean(sim_z[np.arange(N), kin_nn_ds]))

    # Random cross-scene cosine baseline
    cos_rand = float(np.mean(sim_z[diff_scene]))
    xscene_margin = cos_xscene - cos_rand

    # (b) Specifically Seen-Table <-> Unseen-Table (Wood049) cross-scene consistency!
    cross_ut = (is_ut[:, None] != is_ut[None, :])
    d2_ut = np.where(cross_ut, d2, 1e9)
    kin_nn_ut = np.argmin(d2_ut, axis=1)
    cos_unseen_table = float(np.mean(sim_z[np.arange(N), kin_nn_ut]))
    cos_ut_rand = float(np.mean(sim_z[cross_ut]))
    unseen_table_margin = cos_unseen_table - cos_ut_rand

    # (c) Visual Scene Leakage Probe: predict table texture (4-class) from latent (GPU L-BFGS)
    # Lower scene leakage in z_op = stronger scene invariance!
    uniq_tbl = sorted(set(tables.tolist()))
    tbl_y = np.array([uniq_tbl.index(t) for t in tables], dtype=np.int64)
    half = N // 2
    sc_res = fit_eval_classifier(
        Z_id[:half], tbl_y[:half], {"te": (Z_id[half:], tbl_y[half:])}, is_binary=False, device=device
    )
    scene_acc = float(sc_res["te_bal_acc"])

    return {
        "xscene_kin_pair_cos": round(cos_xscene, 4),
        "xscene_cos_margin": round(xscene_margin, 4),
        "unseen_table_cos": round(cos_unseen_table, 4),
        "unseen_table_margin": round(unseen_table_margin, 4),
        "scene_table_leakage_acc": round(scene_acc, 4),
    }


@torch.inference_mode()
def extract_encoder_latents(
    ckpt_path: Path,
    clip_pools: Dict[str, Tuple[np.ndarray, np.ndarray]],
    cls_gpu: torch.Tensor,
    sp_gpu: torch.Tensor,
    ep_offsets_gpu: torch.Tensor,
    ep_lengths_gpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Extract frozen encoder Dual-Rank latents (N, 4, 512) for all 4 splits from GPU-resident cache."""
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl["config"]
    model = DEXPretrainModel(variant=cfg["variant"]).to(device).eval()
    model.load_state_dict(pl["model"], strict=True)

    win = torch.arange(WINDOW_LEN, dtype=torch.long, device=device)[None, :]
    out: Dict[str, np.ndarray] = {}

    for sp_name, (ep_ids, starts) in clip_pools.items():
        N = len(ep_ids)
        Z = np.empty((N, 4, 512), dtype=np.float32)
        ep_t = torch.from_numpy(ep_ids.astype(np.int64)).to(device)
        fr_t = torch.from_numpy(starts.astype(np.int64)).to(device)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            c_ep = ep_t[s:e]
            c_fr = fr_t[s:e]
            c_len = ep_lengths_gpu[c_ep]
            c_off = ep_offsets_gpu[c_ep]
            raw = c_fr[:, None] + win
            c_pad = raw >= c_len[:, None]
            clamped = torch.minimum(raw, (c_len - 1).clamp_min(0)[:, None])
            g_idx = c_off[:, None] + clamped

            c_cls = cls_gpu[g_idx].to(dtype=torch.float32)
            c_sp = sp_gpu[g_idx].to(dtype=torch.float32)
            c_cls = c_cls.masked_fill(c_pad[:, :, None, None], 0.0)
            c_sp = c_sp.masked_fill(c_pad[:, :, None, None, None], 0.0)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b_t = model.encode(c_cls, c_sp, c_pad, return_view_summaries=False)
            Z[s:e] = b_t.float().cpu().numpy()
        out[sp_name] = Z

    return out, cfg


def evaluate_single_checkpoint(
    ckpt_path: Path,
    clip_pools: Dict[str, Tuple[np.ndarray, np.ndarray]],
    targets: Dict[str, Dict[str, np.ndarray]],
    cls_mm: np.ndarray,
    sp_mm: np.ndarray,
    ep_offsets: np.ndarray,
    ep_lengths: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    latents, cfg = extract_encoder_latents(
        ckpt_path, clip_pools, cls_mm, sp_mm, ep_offsets, ep_lengths, device
    )

    # Prepare full / z_op / z_res views for every split
    def _views(Z: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            "full": Z.reshape(len(Z), -1),
            "op": Z[:, :, :256].reshape(len(Z), -1),
            "res": Z[:, :, 256:].reshape(len(Z), -1),
        }

    V_tr = _views(latents["train"])
    V_va = _views(latents["val"])
    V_id = _views(latents["test_id"])
    V_un = _views(latents["test_unseen"])

    # Unseen-table mask inside test_id
    ut_mask = targets["test_id"]["is_unseen_table"]
    st_mask = ~ut_mask

    # 8. Dual-Rank Effective Rank & RMS stats (on test_id and test_unseen)
    dual_rank = {}
    for sp_k, V_sp in (("test_id", V_id), ("test_unseen", V_un)):
        op_rms = float(np.sqrt(np.mean(V_sp["op"] ** 2)))
        res_rms = float(np.sqrt(np.mean(V_sp["res"] ** 2)))
        dual_rank[sp_k] = {
            "erank_full": round(compute_effective_rank(V_sp["full"]), 2),
            "erank_op": round(compute_effective_rank(V_sp["op"]), 2),
            "erank_res": round(compute_effective_rank(V_sp["res"]), 2),
            "op_rms": round(op_rms, 4),
            "res_rms": round(res_rms, 4),
            "res_over_op_rms": round(res_rms / max(op_rms, 1e-6), 4),
        }

    # Evaluate across all 3 subspaces: full, op, res!
    subspace_results: Dict[str, Dict[str, Any]] = {}
    for sub in ("full", "op", "res"):
        Xtr, Xva, Xid, Xun = V_tr[sub], V_va[sub], V_id[sub], V_un[sub]

        # 1. Cross-Object Behavior Retrieval
        ret_id = eval_cross_object_retrieval(Xid, targets["test_id"], Xid, targets["test_id"], device)
        ret_un_to_id = eval_cross_object_retrieval(Xun, targets["test_unseen"], Xid, targets["test_id"], device)

        # 2. Cross-Scene Consistency
        xscene = eval_cross_scene_consistency(Xid, targets["test_id"], device)

        # 3. Fingertip-Object Relative Motion Prediction (Palm + Finger + Action Delta)
        palm_p = fit_eval_ridge_gpu(
            Xtr, targets["train"]["delta_palm"], Xva, targets["val"]["delta_palm"],
            {
                "id": (Xid, targets["test_id"]["delta_palm"]),
                "id_seen_tbl": (Xid[st_mask], targets["test_id"]["delta_palm"][st_mask]),
                "id_unseen_tbl": (Xid[ut_mask], targets["test_id"]["delta_palm"][ut_mask]),
                "unseen": (Xun, targets["test_unseen"]["delta_palm"]),
            },
            device,
        )
        finger_p = fit_eval_ridge_gpu(
            Xtr, targets["train"]["delta_finger"], Xva, targets["val"]["delta_finger"],
            {
                "id": (Xid, targets["test_id"]["delta_finger"]),
                "id_unseen_tbl": (Xid[ut_mask], targets["test_id"]["delta_finger"][ut_mask]),
                "unseen": (Xun, targets["test_unseen"]["delta_finger"]),
            },
            device,
        )
        act_p = fit_eval_ridge_gpu(
            Xtr, targets["train"]["delta_action"], Xva, targets["val"]["delta_action"],
            {
                "id": (Xid, targets["test_id"]["delta_action"]),
                "unseen": (Xun, targets["test_unseen"]["delta_action"]),
            },
            device,
        )

        # 4. Multi-Finger Coordination Prediction
        coord_p = fit_eval_ridge_gpu(
            Xtr, targets["train"]["multifinger_coord"], Xva, targets["val"]["multifinger_coord"],
            {
                "id": (Xid, targets["test_id"]["multifinger_coord"]),
                "unseen": (Xun, targets["test_unseen"]["multifinger_coord"]),
            },
            device,
        )

        # 5. Contact State & Transition Prediction
        contact_reg_p = fit_eval_ridge_gpu(
            Xtr, targets["train"]["contact_reg"], Xva, targets["val"]["contact_reg"],
            {
                "id": (Xid, targets["test_id"]["contact_reg"]),
                "unseen": (Xun, targets["test_unseen"]["contact_reg"]),
            },
            device,
        )
        contact_bin_p = fit_eval_classifier(
            Xtr, targets["train"]["contact_state_bin"],
            {
                "id": (Xid, targets["test_id"]["contact_state_bin"]),
                "unseen": (Xun, targets["test_unseen"]["contact_state_bin"]),
            },
            is_binary=True,
        )
        contact_trans_p = fit_eval_classifier(
            Xtr, targets["train"]["contact_trans_bin"],
            {
                "id": (Xid, targets["test_id"]["contact_trans_bin"]),
                "unseen": (Xun, targets["test_unseen"]["contact_trans_bin"]),
            },
            is_binary=True,
        )
        phase4_p = fit_eval_classifier(
            Xtr, targets["train"]["phase_4"],
            {
                "id": (Xid, targets["test_id"]["phase_4"]),
                "unseen": (Xun, targets["test_unseen"]["phase_4"]),
            },
            is_binary=False,
        )

        # 6. Grasp Configuration Representation
        grasp_p = fit_eval_ridge_gpu(
            Xtr, targets["train"]["grasp_config"], Xva, targets["val"]["grasp_config"],
            {
                "id": (Xid, targets["test_id"]["grasp_config"]),
                "unseen": (Xun, targets["test_unseen"]["grasp_config"]),
            },
            device,
        )

        subspace_results[sub] = {
            "cross_object_id": ret_id,
            "cross_object_unseen_to_id": ret_un_to_id,
            "cross_scene": xscene,
            "palm_motion": palm_p,
            "finger_motion": finger_p,
            "action_delta": act_p,
            "multifinger_coord": coord_p,
            "contact_reg": contact_reg_p,
            "contact_state_bin": contact_bin_p,
            "contact_trans_bin": contact_trans_p,
            "phase_4": phase4_p,
            "grasp_config": grasp_p,
        }

    # 7. Per-Task Breakdown across ALL 8 Unseen Object / Interaction Tasks (using z_full & z_op)
    unseen_per_task: Dict[str, Any] = {}
    un_tasks = sorted(set(targets["test_unseen"]["task_names"].tolist()))
    # Fit full-z finger_motion & grasp_config probes once for per-task breakdown
    for t_name in un_tasks:
        t_mask = targets["test_unseen"]["task_names"] == t_name
        # Quick per-task R2 for finger_motion, grasp_config, contact_state_auroc, cross-object retrieval
        fm_t = fit_eval_ridge_gpu(
            V_tr["full"], targets["train"]["delta_finger"], V_va["full"], targets["val"]["delta_finger"],
            {"t": (V_un["full"][t_mask], targets["test_unseen"]["delta_finger"][t_mask])},
            device,
        )
        gc_t = fit_eval_ridge_gpu(
            V_tr["full"], targets["train"]["grasp_config"], V_va["full"], targets["val"]["grasp_config"],
            {"t": (V_un["full"][t_mask], targets["test_unseen"]["grasp_config"][t_mask])},
            device,
        )
        ret_t = eval_cross_object_retrieval(
            V_un["op"][t_mask],
            {k: v[t_mask] for k, v in targets["test_unseen"].items()},
            V_id["op"],
            targets["test_id"],
            device,
        )
        unseen_per_task[t_name] = {
            "n_clips": int(t_mask.sum()),
            "finger_motion_r2": fm_t["t_r2"],
            "grasp_config_r2": gc_t["t_r2"],
            "xobj_op_fam_r5": ret_t["xobj_fam_r5"],
            "xobj_op_kin_mse": ret_t["xobj_top1_kin_mse"],
        }

    return {
        "variant": cfg["variant"],
        "seed": cfg["seed"],
        "checkpoint": str(ckpt_path),
        "encoder_params": cfg["encoder_params"],
        "dual_rank": dual_rank,
        "subspaces": subspace_results,
        "unseen_per_task": unseen_per_task,
        "eval_wall_s": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-root", type=str, default=str(OUTPUT_DIR / "checkpoints"))
    p.add_argument("--ckpt-name", type=str, default="last_ema.pt")
    p.add_argument("--out-dir", type=str, default=str(OUTPUT_DIR / "eval"))
    p.add_argument("--variants", nargs="+", default=["main_only", "late_fusion", "xattn_compact", "xattn_noreuse", "xattn_preserve_res"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 777])
    p.add_argument("--skip-existing", action="store_true", default=False)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load eval-only kinematics & visual memmaps
    episodes = json.loads((EVAL_CACHE_DIR / "eval_episodes.json").read_text())
    states_52d = np.load(EVAL_CACHE_DIR / "states_52d.npy")
    actions_52d = np.load(EVAL_CACHE_DIR / "actions_52d.npy")
    ep_offsets = np.load(EVAL_CACHE_DIR / "ep_offsets.npy")
    ep_lengths = np.load(EVAL_CACHE_DIR / "ep_lengths.npy")

    print("[DEX1-Eval] Loading full 4-split visual cache onto GPU (35.9 GB) for blazing-fast eval...", flush=True)
    cls_gpu = torch.from_numpy(np.load(VISUAL_CACHE_DIR / "cls_feats.npy")).to(device)
    sp_gpu = torch.from_numpy(np.load(VISUAL_CACHE_DIR / "spatial_feats.npy")).to(device)
    ep_offsets_gpu = torch.from_numpy(ep_offsets.astype(np.int64)).to(device)
    ep_lengths_gpu = torch.from_numpy(ep_lengths.astype(np.int64)).to(device)
    print(f"[DEX1-Eval] Visual cache GPU-resident ({torch.cuda.memory_allocated()/1e9:.2f} GB) in {time.monotonic()-t0:.1f}s!", flush=True)

    clip_pools = sample_eval_clip_indices(episodes, ep_lengths)
    print(
        "[DEX1-Eval] Eval clip pools: "
        + ", ".join(f"{k}={len(v[0])}" for k, v in clip_pools.items()),
        flush=True,
    )

    # Compute ground-truth physical targets (contact thresholds strictly from TRAIN!)
    targets: Dict[str, Dict[str, np.ndarray]] = {}
    tr_tgts, contact_th = build_eval_targets(
        clip_pools["train"][0], clip_pools["train"][1],
        states_52d, actions_52d, ep_offsets, ep_lengths, episodes, contact_thresholds=None,
    )
    targets["train"] = tr_tgts
    for sp in ("val", "test_id", "test_unseen"):
        targets[sp], _ = build_eval_targets(
            clip_pools[sp][0], clip_pools[sp][1],
            states_52d, actions_52d, ep_offsets, ep_lengths, episodes, contact_thresholds=contact_th,
        )
    print(f"[DEX1-Eval] Contact thresholds (from train): {contact_th}", flush=True)

    all_results: List[Dict[str, Any]] = []
    ckpt_root = Path(args.ckpt_root)
    for var in args.variants:
        for seed in args.seeds:
            out_json = out_dir / f"{var}_seed{seed}.json"
            if args.skip_existing and out_json.is_file():
                print(f"[DEX1-Eval] Reusing cached {out_json}", flush=True)
                all_results.append(json.loads(out_json.read_text()))
                continue
            ckpt = ckpt_root / var / f"seed{seed}" / args.ckpt_name
            if not ckpt.is_file():
                print(f"[DEX1-Eval] WARNING: missing {ckpt}, skipping.", flush=True)
                continue
            print(f"[DEX1-Eval] Evaluating {var}/seed{seed} ...", flush=True)
            r = evaluate_single_checkpoint(
                ckpt, clip_pools, targets, cls_gpu, sp_gpu, ep_offsets_gpu, ep_lengths_gpu, device
            )
            atomic_write_json(r, out_json)
            all_results.append(r)

            s_full = r["subspaces"]["full"]
            s_op = r["subspaces"]["op"]
            dr = r["dual_rank"]["test_id"]
            print(
                f"  -> {var}/s{seed} | erank={dr['erank_full']:.1f}({dr['erank_op']:.1f}/{dr['erank_res']:.1f}) | "
                f"xObj(op) R5={s_op['cross_object_id']['xobj_fam_r5']:.3f} unR5={s_op['cross_object_unseen_to_id']['xobj_fam_r5']:.3f} | "
                f"xScene(op) mgn={s_op['cross_scene']['xscene_cos_margin']:.3f} leak={s_op['cross_scene']['scene_table_leakage_acc']:.3f} | "
                f"FingerR2(id/un)={s_full['finger_motion']['id_r2']:.3f}/{s_full['finger_motion']['unseen_r2']:.3f} | "
                f"CoordR2(id/un)={s_full['multifinger_coord']['id_r2']:.3f}/{s_full['multifinger_coord']['unseen_r2']:.3f} | "
                f"TransAUC(id/un)={s_full['contact_trans_bin']['id_auroc']:.3f}/{s_full['contact_trans_bin']['unseen_auroc']:.3f} | "
                f"GraspR2(id/un)={s_full['grasp_config']['id_r2']:.3f}/{s_full['grasp_config']['unseen_r2']:.3f}",
                flush=True,
            )

    atomic_write_json(
        {
            "contact_thresholds": contact_th,
            "results": all_results,
            "total_wall_s": round(time.monotonic() - t0, 2),
        },
        out_dir / "dex1_eval_all.json",
    )
    print(f"[DEX1-Eval] ALL {len(all_results)} EVALUATIONS DONE in {(time.monotonic()-t0)/60:.2f}m!", flush=True)


if __name__ == "__main__":
    main()
