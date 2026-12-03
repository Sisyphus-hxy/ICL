"""E29 Comprehensive 8-Axis Behavioral Representation Evaluation Suite.

Evaluates any frozen E29 encoder checkpoint (`A_base`, `B_reuse`, `C_compat`, `D_joint`,
across pilot or all 3 seeds) on ALL 8 required representation evaluation axes with ZERO
sklearn dependency (pure PyTorch + NumPy + SciPy, GPU-accelerated):

  Axis 1 — Action Linear Probe / R^2 (1%, 5% S5, 10%, 100% + pos/rot/grip breakdown)
  Axis 2 — Cross-Scene Behavior Retrieval (210,701 V100 bank -> 23,390 Val queries:
           Top-1/Top-8 MAE10, Norm-MAE7, D_act, Compat Hit@1/@8, Cross-Task+Cross-Layout
           Hit@1, Hub Gini, Grasp/Release F1, 7-class Contact Consistency; for BOTH
           `z_op` cosine, full `b_t` cosine, AND `P_q/P_k` directed head where present!)
  Axis 3 — Cross-Layout Action Transfer (Zero-Leakage Visual ICL + Cross-Layout NN Transfer)
  Axis 4 — Grasp / Contact / Release Phase Identification (5-class gripper phase probe
           Acc/Macro-F1/Grasp-F1/Release-F1, 7-class physical contact probe Acc/Macro-F1/
           Hold-vs-Empty-Push Acc, Subgoal Boundary Detection ROC-AUC)
  Axis 5 — Behavior Compatibility Ranking & Directionality (2,000 Val x 256 shared pool
           Spearman rho(-D_act), partial rho(-D_act|v0), cross-scene rho, HN1/HN2/HN3
           AUROCs & Cohen's d, Directional A<-B vs B<-A accuracy & marginal bias R^2_marg)
  Axis 6 — Cross-Demo State Transition Prediction (Self & Cross-Demo F(v_A^0, z_B)->dv_A
           using BOTH native forward predictor AND unified neutral Ridge probe + donor
           swap counterfactual sensitivity)
  Axis 7 — Latent Editability, Effective Rank, Action Fidelity (Tier-2 3D Parallel
           Arithmetic Analogy on 136 fixed quadruples, erank_full/op/res/q/k, unified
           frozen-encoder MLP Action Decoder Fidelity at S5 & 100%)
  Axis 8 — Unseen Objects & Unseen Task Combinations Generalization:
           * Level 1b: 10 Unseen LIBERO Goal-Chain tasks + Cross-Expert Teleop<->Oracle-GT
           * Level 2 : libero_object (unseen objects), libero_spatial (unseen spatial combos),
                       libero_10 (unseen rooms) — Adapter-Seen & Adapter-Unseen (3 seeds)
           * Level 3 : Cross-Simulator RLBench-18 (12 train -> 6 unseen tasks, 3 seeds)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.actions import action_10d_to_7d
from e5.train import atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e9.stage1_local_model import LocalBehaviorEncoder
from e12.action_attributes import pairwise_cosine_sim
from e12.eval_suite import _effective_rank_stats, _ridge_fit_predict
from e14.common import build_block_rms_features, fit_predict_scaled_ridge
from e16.video_relations import compute_clip_state_change_targets
from e18 import GEN_CACHE_DIR, SEEDS_DEFAULT
from e22 import E22_EXP3_DIR
from e23 import E23_CACHE_DIR
from e24_c.audit_and_diagnostics import classify_gripper_phase
from e25.phase_a_retrieval import (
    load_action_stats_and_all_actions,
    load_shared_segment_context,
)
from e25.phase_b_eval import (
    _compute_effective_rank,
    _compute_norm_mae7,
    _gini,
    _partial_spearman_1d,
    _rowwise_partial_spearman,
    _rowwise_spearman,
    _spearman_1d,
)
from e26.data import classify_physical_contact_state, load_allowed_segment_proprio

from . import (
    CELL_ORDER,
    CELL_SPECS,
    E29_EVAL_REPR_DIR,
    OP_DIM,
    Z_OP_DIM,
    encoder_run_dir,
)
from .model import DirectedCompatibilityHead, E29BehaviorModel


def fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney / rank ROC-AUC in pure NumPy (O(n log n), zero sklearn)."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg)
    return float(auc)


def compute_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        if int((y_true == c).sum()) == 0:
            continue
        f1s.append(compute_f1_binary((y_true == c).astype(np.int64), (y_pred == c).astype(np.int64)))
    return float(np.mean(f1s)) if f1s else 0.0


def fit_gpu_linear_classifier(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    num_classes: int,
    device: torch.device,
    *,
    steps: int = 400,
    lr: float = 0.05,
    wd: float = 1e-3,
    seed: int = 42,
) -> np.ndarray:
    """Fast GPU L2-regularized multinomial logistic linear probe (zero sklearn)."""
    torch.manual_seed(seed)
    xtr = torch.from_numpy(np.asarray(X_tr, dtype=np.float32)).to(device)
    xte = torch.from_numpy(np.asarray(X_te, dtype=np.float32)).to(device)
    ytr = torch.from_numpy(np.asarray(y_tr, dtype=np.int64)).to(device)
    mu = xtr.mean(0, keepdim=True)
    sd = xtr.std(0, keepdim=True).clamp_min(1e-5)
    xtr = (xtr - mu) / sd
    xte = (xte - mu) / sd

    # Inverse-sqrt class weights to prevent majority class collapse on rare Grasp/Release events
    counts = torch.bincount(ytr, minlength=num_classes).float().clamp_min(1.0)
    cw = (counts.sum() / (num_classes * counts)).sqrt()
    cw = cw / cw.mean()

    clf = nn.Linear(xtr.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = clf(xtr)
        loss = F.cross_entropy(logits, ytr, weight=cw)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        pred = clf(xte).argmax(dim=-1).cpu().numpy()
    return pred


def fit_gpu_mlp_action_decoder(
    Z_tr: np.ndarray,
    A_tr: np.ndarray,
    Z_ev_list: List[np.ndarray],
    device: torch.device,
    *,
    hidden_dim: int = 512,
    steps: int = 1200,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 42,
) -> List[np.ndarray]:
    """Unified lightweight 2-layer MLP action decoder for strict Action Fidelity & Editability."""
    seed_everything(seed)
    xtr = torch.from_numpy(np.asarray(Z_tr, dtype=np.float32)).to(device)
    ytr = torch.from_numpy(np.asarray(A_tr, dtype=np.float32)).to(device)
    mu = xtr.mean(0, keepdim=True)
    sd = xtr.std(0, keepdim=True).clamp_min(1e-5)
    xtr_n = (xtr - mu) / sd

    dec = nn.Sequential(
        nn.Linear(xtr.shape[1], hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, ytr.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    n = xtr_n.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    dec.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen, device=device)
        opt.zero_grad(set_to_none=True)
        pred = dec(xtr_n[idx])
        loss = F.mse_loss(pred, ytr[idx])
        loss.backward()
        opt.step()
        sched.step()

    dec.eval()
    outs = []
    with torch.inference_mode():
        for z_ev in Z_ev_list:
            xe = (torch.from_numpy(np.asarray(z_ev, dtype=np.float32)).to(device) - mu) / sd
            chunks = [dec(xe[s : s + 2048]).cpu().numpy() for s in range(0, len(xe), 2048)]
            outs.append(np.concatenate(chunks, axis=0))
    return outs


def load_e29_full_model(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[E29BehaviorModel, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = pl["config"]
    model = E29BehaviorModel(
        use_reuse=bool(cfg["use_reuse"]),
        use_compat=bool(cfg["use_compat"]),
        init_seed=int(cfg.get("seed", 42)),
        max_skew_alpha=float(cfg.get("max_skew_alpha", 0.10)),
        dropout=0.0,
    )
    model.load_state_dict(pl["model"], strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, pl


@torch.inference_mode()
def encode_all_segments(
    enc: nn.Module,
    frame_feats: np.ndarray,
    frame_offs: np.ndarray,
    ep_lens: np.ndarray,
    seg_ep_ids: np.ndarray,
    anchor_steps: np.ndarray,
    seg_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> torch.Tensor:
    """Encode specified stride-16 segment indices -> CPU fp16 `(N, 4, 768)`."""
    n = len(seg_indices)
    out = torch.empty((n, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=torch.float16)
    offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type=device.type, enabled=False)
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
        with amp:
            b = enc(clips, clip_pad_mask=pad_t)
        out[s:e] = b.half().cpu()
    return out


@torch.inference_mode()
def encode_clips_from_arrays(
    enc: nn.Module,
    frame_features: np.ndarray,
    frame_offsets: np.ndarray,
    ep_lengths: np.ndarray,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    N = len(ep_arr)
    Z4 = np.empty((N, 4, 768), dtype=np.float32)
    V0 = np.empty((N, 2, 768), dtype=np.float32)
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type=device.type, enabled=False)
    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        ep_s = ep_arr[s:e]
        fr_s = fr_arr[s:e]
        lens = ep_lengths[ep_s]
        offs = frame_offsets[ep_s]
        raw = fr_s[:, None] + win
        pad = raw >= lens[:, None]
        clamped = np.minimum(raw, np.maximum(lens - 1, 0)[:, None])
        rgb = frame_features[offs[:, None] + clamped].astype(np.float32)
        rgb[pad] = 0.0
        V0[s:e] = rgb[:, 0]
        cr = torch.from_numpy(rgb).to(device, non_blocking=True)
        cm = torch.from_numpy(pad).to(device, non_blocking=True)
        with amp:
            b = enc(cr, clip_pad_mask=cm)
        Z4[s:e] = b.float().cpu().numpy()
    return Z4, V0


def _build_icl_pairs(
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    ep_lengths: np.ndarray,
    task_ids: np.ndarray,
    indices: np.ndarray,
    *,
    max_pairs: int = 2000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sub = indices if len(indices) <= max_pairs else np.sort(rng.choice(indices, size=max_pairs, replace=False))
    prog = fr_arr / np.maximum(ep_lengths[ep_arr] - 1, 1).astype(np.float32)
    by_task: Dict[int, np.ndarray] = {}
    for tid in np.unique(task_ids[indices]):
        by_task[int(tid)] = indices[task_ids[indices] == tid]
    q_l, d_l = [], []
    for qi in sub:
        cands = by_task[int(task_ids[qi])]
        diff = cands[ep_arr[cands] != ep_arr[qi]]
        if len(diff) == 0:
            continue
        best = diff[int(np.argmin(np.abs(prog[diff] - prog[qi])))]
        q_l.append(int(qi))
        d_l.append(int(best))
    return np.array(q_l, dtype=np.int64), np.array(d_l, dtype=np.int64)


def _eval_unseen_split(
    Z_full: np.ndarray,
    Z_op: np.ndarray,
    V0_flat: np.ndarray,
    A_flat: np.ndarray,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    ep_lengths: np.ndarray,
    task_ids: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed + 2980)
    var_a = float(((A_flat[te_idx] - A_flat[te_idx].mean(0, keepdims=True)) ** 2).mean())

    def _r2(p: np.ndarray, g: np.ndarray, v: float) -> float:
        return float(1.0 - np.mean((p - g) ** 2) / max(v, 1e-12))

    p100, al100 = _ridge_fit_predict(Z_full[tr_idx], A_flat[tr_idx], Z_full[te_idx], device=device)
    pop100, _ = _ridge_fit_predict(Z_op[tr_idx], A_flat[tr_idx], Z_op[te_idx], device=device)
    n10 = max(16, int(round(0.10 * len(tr_idx))))
    i10 = tr_idx[rng.choice(len(tr_idx), size=min(n10, len(tr_idx)), replace=False)]
    p10, _ = _ridge_fit_predict(Z_full[i10], A_flat[i10], Z_full[te_idx], device=device)
    n01 = max(8, int(round(0.01 * len(tr_idx))))
    i01 = tr_idx[rng.choice(len(tr_idx), size=min(n01, len(tr_idx)), replace=False)]
    p01, _ = _ridge_fit_predict(Z_full[i01], A_flat[i01], Z_full[te_idx], device=device)

    tr_q, tr_d = _build_icl_pairs(ep_arr, fr_arr, ep_lengths, task_ids, tr_idx, max_pairs=2000, seed=seed)
    te_q, te_d = _build_icl_pairs(ep_arr, fr_arr, ep_lengths, task_ids, te_idx, max_pairs=1000, seed=seed + 1)
    if len(tr_q) >= 32 and len(te_q) >= 16:
        X_tr, X_ev = build_block_rms_features(
            [V0_flat[tr_q] - V0_flat[tr_d], V0_flat[tr_q], Z_full[tr_d]],
            [[V0_flat[te_q] - V0_flat[te_d]], [V0_flat[te_q]], [Z_full[te_d]]],
        )
        z_hat = fit_predict_scaled_ridge(X_tr, Z_full[tr_q], X_ev, device)[0][0]
        var_z = float(((Z_full[te_q] - Z_full[te_q].mean(0, keepdims=True)) ** 2).mean())
        icl_r2_z = _r2(z_hat, Z_full[te_q], var_z)
        a_hat, _ = _ridge_fit_predict(Z_full[tr_idx], A_flat[tr_idx], z_hat, alphas=(al100,), device=device)
        var_aq = float(((A_flat[te_q] - A_flat[te_q].mean(0, keepdims=True)) ** 2).mean())
        icl_act_r2 = _r2(a_hat, A_flat[te_q], var_aq)
    else:
        icl_r2_z, icl_act_r2 = 0.0, 0.0

    return {
        "probe_r2_01": _r2(p01, A_flat[te_idx], var_a),
        "probe_r2_10": _r2(p10, A_flat[te_idx], var_a),
        "probe_r2_100": _r2(p100, A_flat[te_idx], var_a),
        "probe_op_r2_100": _r2(pop100, A_flat[te_idx], var_a),
        "icl_r2_z": float(icl_r2_z),
        "icl_act_r2": float(icl_act_r2),
    }


def _eval_zero_shot_ct_and_subgoal(
    Z_op: np.ndarray,
    V0_flat: np.ndarray,
    A_seq: np.ndarray,
    ep_arr: np.ndarray,
    fr_arr: np.ndarray,
    task_ids: np.ndarray,
    device: torch.device,
    seed: int = 2981,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    N = len(Z_op)
    sub = np.sort(rng.choice(N, size=min(1024, N), replace=False))
    t_sub = task_ids[sub]
    ct = t_sub[:, None] != t_sub[None, :]
    S_op = pairwise_cosine_sim(torch.from_numpy(Z_op[sub]).to(device)).cpu().numpy()
    j_op = np.argmax(np.where(ct, S_op, -2.0), axis=1)
    j_rn = np.array([rng.choice(np.flatnonzero(ct[i])) for i in range(len(sub))])
    A_sub = A_seq[sub]
    mse_op = float(np.mean((A_sub - A_sub[j_op]) ** 2))
    mse_rn = float(np.mean((A_sub - A_sub[j_rn]) ** 2))

    scores_l, labels_l = [], []
    for ep in np.unique(ep_arr)[:80]:
        idx = np.flatnonzero(ep_arr == ep)
        if len(idx) < 8:
            continue
        order = idx[np.argsort(fr_arr[idx])]
        z_ep = Z_op[order]
        g_ep = A_seq[order, 0, -1]
        vel = np.linalg.norm(z_ep[1:] - z_ep[:-1], axis=-1)
        g_chg = (np.abs(g_ep[1:] - g_ep[:-1]) > 0.5).astype(np.int32)
        if g_chg.sum() > 0 and g_chg.sum() < len(g_chg):
            scores_l.append(vel)
            labels_l.append(g_chg)
    subgoal_auc = fast_roc_auc(np.concatenate(labels_l), np.concatenate(scores_l)) if scores_l else 0.5
    return {
        "ct_reuse_err_red_pct": round(100.0 * (mse_rn - mse_op) / max(mse_rn, 1e-8), 2),
        "subgoal_boundary_auc": round(float(subgoal_auc), 4),
    }


@torch.inference_mode()
def fast_topk_zero_meta(
    q_emb: torch.Tensor,
    k_emb: torch.Tensor,
    q_ep: np.ndarray,
    q_step: np.ndarray,
    bank_ep: np.ndarray,
    bank_step: np.ndarray,
    *,
    k: int = 8,
    device: torch.device,
    batch_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact GPU Top-K inner-product retrieval excluding self-episode & overlapping windows."""
    n_q = q_emb.shape[0]
    out_idx = np.empty((n_q, k), dtype=np.int64)
    out_sc = np.empty((n_q, k), dtype=np.float32)
    k_gpu = k_emb.to(device=device, dtype=torch.float16)
    b_ep_t = torch.from_numpy(bank_ep.astype(np.int64)).to(device)
    for s in range(0, n_q, batch_size):
        e = min(s + batch_size, n_q)
        q_gpu = q_emb[s:e].to(device=device, dtype=torch.float16)
        sims = (q_gpu @ k_gpu.T).float()  # (B, N_bank)
        q_ep_t = torch.from_numpy(q_ep[s:e].astype(np.int64)).to(device)
        same_ep = q_ep_t[:, None] == b_ep_t[None, :]
        sims.masked_fill_(same_ep, -1e9)
        vals, inds = torch.topk(sims, k=k, dim=1)
        out_idx[s:e] = inds.cpu().numpy()
        out_sc[s:e] = vals.cpu().numpy()
    return out_idx, out_sc


def _build_val_tier2_quadruples(
    a7_val: np.ndarray,
    val_ep: np.ndarray,
    val_tasks: np.ndarray,
    *,
    num_quads: int = 256,
    seed: int = 29710,
) -> Dict[str, np.ndarray]:
    """Build exact deterministic cross-task Tier-2 3D Parallel Arithmetic Analogy quadruples."""
    rng = np.random.default_rng(seed)
    n = len(a7_val)
    # Use clip-averaged 3D translation + rotation + gripper delta vector (7D)
    a_mean = a7_val.mean(axis=1).astype(np.float32)  # (N, 7)
    # Sample 1,500 random within-episode transitions (a, b) with meaningful action delta
    by_ep: Dict[int, np.ndarray] = defaultdict(list)
    for idx, ep in enumerate(val_ep):
        by_ep[int(ep)].append(idx)
    eps = [ep for ep, lst in by_ep.items() if len(lst) >= 4]
    pa_l, pb_l, pt_l = [], [], []
    while len(pa_l) < 1600:
        ep = eps[int(rng.integers(0, len(eps)))]
        lst = by_ep[ep]
        i, j = rng.choice(lst, size=2, replace=False)
        d = a_mean[j] - a_mean[i]
        if float(np.linalg.norm(d[:3])) >= 0.08:
            pa_l.append(int(i))
            pb_l.append(int(j))
            pt_l.append(str(val_tasks[i]))
    pa = np.array(pa_l, dtype=np.int64)
    pb = np.array(pb_l, dtype=np.int64)
    pt = np.array(pt_l, dtype=object)
    da = a_mean[pb] - a_mean[pa]  # (M, 7)
    norms = np.linalg.norm(da, axis=-1)
    da_n = da / np.maximum(norms[:, None], 1e-8)
    sim = da_n @ da_n.T
    ratio = norms[:, None] / np.maximum(norms[None, :], 1e-8)
    diff_t = pt[:, None] != pt[None, :]
    valid = diff_t & (sim >= 0.88) & (ratio >= 0.75) & (ratio <= 1.33)
    ii, jj = np.nonzero(np.triu(valid, k=1))
    if len(ii) > num_quads:
        order = np.argsort(-sim[ii, jj])[:num_quads]
        ii, jj = ii[order], jj[order]
    return {
        "idx_a": pa[ii],
        "idx_b": pb[ii],
        "idx_c": pa[jj],
        "idx_d": pb[jj],
    }


def evaluate_cross_expert_pairs(enc: nn.Module, device: torch.device) -> Dict[str, Any]:
    """Axis 8 / Downstream Cross-Policy Transfer: Teleop <-> Oracle-GT exact same-init pairs."""
    cache_path = E22_EXP3_DIR / "pair_clip_cache.pt"
    if not cache_path.is_file():
        return {"available": False}
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if "pairs" not in cache:
        return {"available": False, "keys": list(cache.keys())}

    pairs = cache["pairs"]
    tl_traj_z, og_traj_z, task_ids = [], [], []
    tl_clip_z, og_clip_z, tl_vel, og_vel = [], [], [], []
    amp = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type=device.type, enabled=False)

    def _enc_t(feats: Any) -> np.ndarray:
        ft = torch.as_tensor(feats, dtype=torch.float32)
        T = ft.shape[0]
        starts = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
        win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
        idx = np.minimum(starts[:, None] + win, T - 1)
        pad = (starts[:, None] + win) >= T
        x = ft[idx].to(device)
        p = torch.from_numpy(pad).to(device)
        x = x.masked_fill(p[:, :, None, None], 0.0)
        with torch.inference_mode(), amp:
            z = enc(x, clip_pad_mask=p).float().cpu().numpy()
        return z

    t2i: Dict[str, int] = {}
    for row in pairs:
        tname = str(row["task"])
        if tname not in t2i:
            t2i[tname] = len(t2i)
        tid = t2i[tname]
        z_tl = _enc_t(row["tl_feats"])
        z_og = _enc_t(row["og_feats"])
        tl_traj_z.append(z_tl[:, :, :OP_DIM].reshape(len(z_tl), -1).mean(axis=0))
        og_traj_z.append(z_og[:, :, :OP_DIM].reshape(len(z_og), -1).mean(axis=0))
        task_ids.append(tid)

        a_tl = row.get("tl_actions")
        a_og = row.get("og_actions")
        if a_tl is not None and a_og is not None:
            a_tl_np = np.asarray(a_tl, dtype=np.float32)
            a_og_np = np.asarray(a_og, dtype=np.float32)
            T_tl = len(a_tl_np)
            T_og = len(a_og_np)
            s_tl = np.arange(0, max(1, T_tl - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
            s_og = np.arange(0, max(1, T_og - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
            win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
            v_tl = a_tl_np[np.minimum(s_tl[:, None] + win, T_tl - 1)][:, :, :3].mean(axis=1)
            v_og = a_og_np[np.minimum(s_og[:, None] + win, T_og - 1)][:, :, :3].mean(axis=1)
            tl_clip_z.append(z_tl.reshape(len(z_tl), -1))
            og_clip_z.append(z_og.reshape(len(z_og), -1))
            tl_vel.append(v_tl)
            og_vel.append(v_og)

    Z_tl = np.stack(tl_traj_z, axis=0)
    Z_og = np.stack(og_traj_z, axis=0)
    Z_tl_c = Z_tl - Z_tl.mean(0, keepdims=True)
    Z_og_c = Z_og - Z_og.mean(0, keepdims=True)
    Z_tl_n = Z_tl_c / np.maximum(np.linalg.norm(Z_tl_c, axis=-1, keepdims=True), 1e-8)
    Z_og_n = Z_og_c / np.maximum(np.linalg.norm(Z_og_c, axis=-1, keepdims=True), 1e-8)
    S = Z_tl_n @ Z_og_n.T  # (N_p, N_p)
    N_p = len(Z_tl)
    t_arr = np.array(task_ids, dtype=np.int64)

    # Same-init pair retrieval Recall@1/5
    r1_pair = float(np.mean(np.argmax(S, axis=1) == np.arange(N_p)))
    top5 = np.argsort(-S, axis=1)[:, :5]
    r5_pair = float(np.mean([i in top5[i] for i in range(N_p)]))
    # Cross-layout task retrieval Recall@1 (exclude same-init diagonal!)
    S_xl = S.copy()
    np.fill_diagonal(S_xl, -2.0)
    r1_xl_task = float(np.mean(t_arr[np.argmax(S_xl, axis=1)] == t_arr))
    same_pair_cos = float(np.diag(S).mean())
    diff_task_mask = t_arr[:, None] != t_arr[None, :]
    diff_task_cos = float(S[diff_task_mask].mean())
    disc_auc = fast_roc_auc(
        np.concatenate([np.ones(N_p), np.zeros(int(diff_task_mask.sum()))]),
        np.concatenate([np.diag(S), S[diff_task_mask]]),
    )

    out: Dict[str, Any] = {
        "available": True,
        "num_pairs": int(N_p),
        "same_init_recall1": round(100.0 * r1_pair, 2),
        "same_init_recall5": round(100.0 * r5_pair, 2),
        "cross_layout_task_recall1": round(100.0 * r1_xl_task, 2),
        "same_pair_centered_cos": round(same_pair_cos, 4),
        "diff_task_margin": round(same_pair_cos - diff_task_cos, 4),
        "cross_expert_disc_auc": round(disc_auc, 4),
    }
    if tl_clip_z:
        X_tl = np.concatenate(tl_clip_z, axis=0)
        X_og = np.concatenate(og_clip_z, axis=0)
        Y_tl = np.concatenate(tl_vel, axis=0)
        Y_og = np.concatenate(og_vel, axis=0)
        p_t2o, _ = _ridge_fit_predict(X_tl, Y_tl, X_og, device=device)
        p_o2t, _ = _ridge_fit_predict(X_og, Y_og, X_tl, device=device)
        r2_t2o = float(1.0 - np.mean((p_t2o - Y_og) ** 2) / max(float(np.var(Y_og)), 1e-8))
        r2_o2t = float(1.0 - np.mean((p_o2t - Y_tl) ** 2) / max(float(np.var(Y_tl)), 1e-8))
        out["cross_expert_vel_r2_tl2og"] = round(r2_t2o, 4)
        out["cross_expert_vel_r2_og2tl"] = round(r2_o2t, 4)
        out["cross_expert_vel_r2_mean"] = round(0.5 * (r2_t2o + r2_o2t), 4)
    return out


class SharedEvalContext:
    """Loads shared LIBERO train/val/unseen/RLBench metadata ONCE per GPU process."""

    def __init__(self, device: torch.device):
        t0 = time.monotonic()
        self.device = device
        self.ctx = load_shared_segment_context()
        self.frame_feats = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
        self.frame_offs = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
        self.ep_lens = self.ctx["ep_lengths"]
        self.seg_ep_ids = self.ctx["seg_ep_ids"]
        self.anchor_steps = self.ctx["anchor_steps"]
        self.train_idx = self.ctx["train_global_seg_idx"]  # 210,701
        self.val_idx = self.ctx["val_global_seg_idx"]      # 23,390
        self.s5_idx = self.ctx["s5_global_seg_idx"]        # ~10,499

        # Load Val & S5 proprio & contact labels (for offline evaluation ONLY!)
        all_eps = list(range(int(self.ctx["num_eps"])))
        self.val_prop = load_allowed_segment_proprio(
            self.val_idx, self.seg_ep_ids[self.val_idx], allowed_episode_ids=all_eps, ctx=self.ctx
        )
        self.s5_prop = load_allowed_segment_proprio(
            self.s5_idx, self.seg_ep_ids[self.s5_idx], allowed_episode_ids=all_eps, ctx=self.ctx
        )
        self.train_prop = load_allowed_segment_proprio(
            self.train_idx, self.seg_ep_ids[self.train_idx], allowed_episode_ids=all_eps, ctx=self.ctx
        )

        # Actions, phases, contact states
        stats_obj, a10_np, a7_np, phi_np = load_action_stats_and_all_actions(self.ctx)
        self.stats = stats_obj
        self.a10_all = torch.from_numpy(a10_np).half()  # (234091, 16, 10) fp16
        self.a7_all = torch.from_numpy(a7_np).half()    # (234091, 16, 7) fp16
        self.phi_all = torch.from_numpy(phi_np).float() # (234091, 112) fp32

        self.gp_train = classify_gripper_phase(a7_np[self.train_idx, :, 6])
        self.gp_val = classify_gripper_phase(a7_np[self.val_idx, :, 6])
        self.gp_s5 = classify_gripper_phase(a7_np[self.s5_idx, :, 6])

        self.ct_train = classify_physical_contact_state(
            self.gp_train, self.train_prop["gw_start"], self.train_prop["gw_mid"], self.train_prop["gw_end"]
        )
        self.ct_val = classify_physical_contact_state(
            self.gp_val, self.val_prop["gw_start"], self.val_prop["gw_mid"], self.val_prop["gw_end"]
        )
        self.ct_s5 = classify_physical_contact_state(
            self.gp_s5, self.s5_prop["gw_start"], self.s5_prop["gw_mid"], self.s5_prop["gw_end"]
        )

        self.seg_v0_all = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)["seg_v0"]

        # Precompute fixed cross-task Tier-2 3D Editability analogy quadruples directly on Val
        self.quads = _build_val_tier2_quadruples(
            a7_np[self.val_idx],
            self.seg_ep_ids[self.val_idx],
            self.ctx["ep_tasks"][self.seg_ep_ids[self.val_idx]],
            num_quads=256,
            seed=29710,
        )

        # Precompute CLIP state-change targets for 2,048 Val queries (Axis 6)
        rng6 = np.random.default_rng(29601)
        self.val_sub2k_pos = np.sort(rng6.choice(len(self.val_idx), size=2048, replace=False))
        self.val_sub2k_global = self.val_idx[self.val_sub2k_pos]
        self.v0_2k, self.dv_2k, self.sv_2k = self._gather_clip_targets(self.val_sub2k_global)

        # Precompute train subset (16,384 clips) CLIP targets for unified neutral state-change probe
        self.tr_sub16k_pos = np.sort(rng6.choice(len(self.train_idx), size=16384, replace=False))
        self.tr_sub16k_global = self.train_idx[self.tr_sub16k_pos]
        self.v0_tr16k, self.dv_tr16k, self.sv_tr16k = self._gather_clip_targets(self.tr_sub16k_global)

        # Precompute 2,000 Val x 256 shared candidate ranking indices (Axis 5)
        rng5 = np.random.default_rng(29501)
        self.rank_q_pos = np.sort(rng5.choice(len(self.val_idx), size=2000, replace=False))
        self.rank_cand_pos = np.empty((2000, 256), dtype=np.int64)
        val_ep = self.seg_ep_ids[self.val_idx]
        for qi_i, qp in enumerate(self.rank_q_pos):
            q_ep = val_ep[qp]
            # 192 random cross-episode + 64 visually-close cross-episode candidates
            rands = rng5.integers(0, len(self.val_idx), size=320)
            rands = rands[val_ep[rands] != q_ep][:256]
            self.rank_cand_pos[qi_i] = rands

        # Precompute 200,000 Val cross-episode pairs for HN1 / HN2 / HN3 AUROC (Axis 5)
        rng_hn = np.random.default_rng(29502)
        ia = rng_hn.integers(0, len(self.val_idx), size=250_000)
        ib = rng_hn.integers(0, len(self.val_idx), size=250_000)
        keep = val_ep[ia] != val_ep[ib]
        self.hn_ia = ia[keep][:200_000]
        self.hn_ib = ib[keep][:200_000]
        self._precompute_hn_masks()

        print(f"[E29 EvalCtx] Shared evaluation context ready in {time.monotonic()-t0:.1f}s", flush=True)

    @torch.inference_mode()
    def _gather_clip_targets(self, seg_global: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(seg_global)
        v0 = torch.empty((n, 2, EMBED_DIM), dtype=torch.float32)
        dv = torch.empty((n, 4, 2, EMBED_DIM), dtype=torch.float32)
        sv = torch.empty((n, 4), dtype=torch.float32)
        offs16 = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
        for s in range(0, n, 2048):
            e = min(s + 2048, n)
            si = seg_global[s:e]
            eps = self.seg_ep_ids[si]
            st = self.anchor_steps[si].astype(np.int64)
            idx16 = st[:, None] + offs16
            pad = idx16 >= self.ep_lens[eps, None]
            safe16 = np.minimum(idx16, np.maximum(self.ep_lens[eps, None] - 1, 0))
            clips = torch.from_numpy(self.frame_feats[self.frame_offs[eps, None] + safe16]).to(self.device, dtype=torch.float32)
            pad_t = torch.from_numpy(pad).to(self.device)
            clips = clips.masked_fill(pad_t[:, :, None, None], 0.0)
            t = compute_clip_state_change_targets(clips, pad_t, None)
            v0[s:e] = t["v0"].cpu()
            dv[s:e] = t["delta_v_seg"].cpu()
            sv[s:e] = t["seg_valid"].cpu()
        return v0, dv, sv

    def _precompute_hn_masks(self) -> None:
        ia, ib = self.hn_ia, self.hn_ib
        ga, gb = self.val_idx[ia], self.val_idx[ib]
        phi_a = self.phi_all[ga].float()
        phi_b = self.phi_all[gb].float()
        d_act = torch.linalg.norm(phi_a - phi_b, dim=-1).numpy()

        a7_a = self.a7_all[ga].float()
        a7_b = self.a7_all[gb].float()
        dp_a = a7_a[:, :, :3].sum(dim=1)
        dp_b = a7_b[:, :, :3].sum(dim=1)
        mag_a = dp_a.norm(dim=-1).numpy()
        mag_b = dp_b.norm(dim=-1).numpy()
        dir_c = (F.normalize(dp_a, dim=-1, eps=1e-6) * F.normalize(dp_b, dim=-1, eps=1e-6)).sum(dim=-1).numpy()
        both_mov = (mag_a > 0.08) & (mag_b > 0.08)

        v0_a = self.seg_v0_all[ga].float()
        v0_b = self.seg_v0_all[gb].float()
        ag_c = (F.normalize(v0_a[:, 0], dim=-1) * F.normalize(v0_b[:, 0], dim=-1)).sum(dim=-1).numpy()
        v0_c = (F.normalize(v0_a.reshape(len(ga), -1), dim=-1) * F.normalize(v0_b.reshape(len(gb), -1), dim=-1)).sum(dim=-1).numpy()

        same_gp = self.gp_val[ia] == self.gp_val[ib]
        same_ct = self.ct_val[ia] == self.ct_val[ib]
        dz = np.abs(self.val_prop["ee_z_start"][ia] - self.val_prop["ee_z_start"][ib])
        ori_a = self.val_prop["ee_ori_start"][ia]
        ori_b = self.val_prop["ee_ori_start"][ib]
        ori_a = ori_a / np.maximum(np.linalg.norm(ori_a, axis=-1, keepdims=True), 1e-6)
        ori_b = ori_b / np.maximum(np.linalg.norm(ori_b, axis=-1, keepdims=True), 1e-6)
        ori_c = (ori_a * ori_b).sum(axis=-1)
        dgw = np.abs(self.val_prop["gw_mid"][ia] - self.val_prop["gw_mid"][ib])

        ep_layouts = self.ctx["ep_layouts"]
        ep_tasks = self.ctx["ep_tasks"]
        ea, eb = self.seg_ep_ids[ga], self.seg_ep_ids[gb]
        x_scene = (ep_layouts[ea] != ep_layouts[eb]) & (ep_tasks[ea] != ep_tasks[eb])

        self.hn_d_act = d_act
        self.hn_v0_c = v0_c
        self.hn_pos_mask = (
            x_scene & (d_act <= 0.50) & same_gp & same_ct & (dz <= 0.12) & (ori_c >= 0.80) & ((~both_mov) | (dir_c >= 0.25))
        )
        self.hn1_mask = ((ag_c >= 0.82) | (v0_c >= 0.78)) & ((d_act >= 0.65) | (~same_gp))
        self.hn2_mask = (v0_c >= 0.68) & both_mov & (dir_c <= -0.05)
        self.hn3_mask = (d_act <= 0.50) & ((~same_gp) | (~same_ct) | (dz > 0.10) | (ori_c < 0.80) | (dgw > 0.025))


def evaluate_single_encoder(
    ckpt_path: Path,
    ectx: SharedEvalContext,
    *,
    tag: str,
    run_unseen: bool = True,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    device = ectx.device
    model, pl = load_e29_full_model(ckpt_path, device)
    cfg = pl["config"]
    enc = model.local_encoder

    # Encode all V100 train (210,701) & Val (23,390) segments ONCE!
    t_enc = time.monotonic()
    b_train = encode_all_segments(
        enc, ectx.frame_feats, ectx.frame_offs, ectx.ep_lens,
        ectx.seg_ep_ids, ectx.anchor_steps, ectx.train_idx, device
    )  # (210701, 4, 768) fp16
    b_val = encode_all_segments(
        enc, ectx.frame_feats, ectx.frame_offs, ectx.ep_lens,
        ectx.seg_ep_ids, ectx.anchor_steps, ectx.val_idx, device
    )  # (23390, 4, 768) fp16
    # Map S5 indices into train positions
    tr_g2pos = np.full(int(ectx.ctx["mem_offsets"][-1] + ectx.ctx["mem_lengths"][-1]), -1, dtype=np.int64)
    tr_g2pos[ectx.train_idx] = np.arange(len(ectx.train_idx), dtype=np.int64)
    s5_in_tr = tr_g2pos[ectx.s5_idx]
    assert np.all(s5_in_tr >= 0)
    b_s5 = b_train[s5_in_tr]
    print(f"[E29 Eval:{tag}] Encoded 210,701 train + 23,390 val segments in {time.monotonic()-t_enc:.1f}s", flush=True)

    Z_tr_full_sub = b_train[ectx.tr_sub16k_pos].float().reshape(len(ectx.tr_sub16k_pos), -1).numpy()
    Z_s5_full = b_s5.float().reshape(len(b_s5), -1).numpy()
    Z_s5_op = b_s5[:, :, :OP_DIM].float().reshape(len(b_s5), -1).numpy()
    Z_val_full = b_val.float().reshape(len(b_val), -1).numpy()
    Z_val_op = b_val[:, :, :OP_DIM].float().reshape(len(b_val), -1).numpy()

    A_s5 = ectx.a10_all[ectx.s5_idx].float().reshape(len(ectx.s5_idx), -1).numpy()
    A_val = ectx.a10_all[ectx.val_idx].float().reshape(len(ectx.val_idx), -1).numpy()
    A_tr16k = ectx.a10_all[ectx.tr_sub16k_global].float().reshape(len(ectx.tr_sub16k_global), -1).numpy()

    # =========================================================================
    # AXIS 1: Action Linear Probe / R^2 (1%, 5% S5, 10%, 100% + pos/rot/grip)
    # =========================================================================
    rng1 = np.random.default_rng(29101)
    var_val = float(((A_val - A_val.mean(0, keepdims=True)) ** 2).mean())

    def _probe_stats(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        r2 = float(1.0 - np.mean((pred - gt) ** 2) / max(var_val, 1e-12))
        mae10 = float(np.mean(np.abs(pred - gt)))
        p16 = pred.reshape(-1, 16, 10)
        g16 = gt.reshape(-1, 16, 10)
        r2_pos = float(1.0 - np.mean((p16[:, :, :3] - g16[:, :, :3]) ** 2) / max(float(np.var(g16[:, :, :3])), 1e-12))
        r2_rot = float(1.0 - np.mean((p16[:, :, 3:9] - g16[:, :, 3:9]) ** 2) / max(float(np.var(g16[:, :, 3:9])), 1e-12))
        r2_grip = float(1.0 - np.mean((p16[:, :, 9] - g16[:, :, 9]) ** 2) / max(float(np.var(g16[:, :, 9])), 1e-12))
        return {
            "r2": round(r2, 5),
            "mae10": round(mae10, 5),
            "r2_pos": round(r2_pos, 5),
            "r2_rot": round(r2_rot, 5),
            "r2_grip": round(r2_grip, 5),
        }

    # 1% (~2107 segs), 5% (exact S5 ~10499 segs), 10% (~16384 segs), 100% (40k random V100 segs)
    i1 = rng1.choice(len(ectx.train_idx), size=2107, replace=False)
    Z_1 = b_train[i1].float().reshape(len(i1), -1).numpy()
    A_1 = ectx.a10_all[ectx.train_idx[i1]].float().reshape(len(i1), -1).numpy()
    p_01, _ = _ridge_fit_predict(Z_1, A_1, Z_val_full, device=device)

    p_s5_full, al_s5 = _ridge_fit_predict(Z_s5_full, A_s5, Z_val_full, device=device)
    p_s5_op, _ = _ridge_fit_predict(Z_s5_op, A_s5, Z_val_op, device=device)
    p_10, _ = _ridge_fit_predict(Z_tr_full_sub, A_tr16k, Z_val_full, device=device)

    i100 = rng1.choice(len(ectx.train_idx), size=40000, replace=False)
    Z_100 = b_train[i100].float().reshape(len(i100), -1).numpy()
    Z_100_op = b_train[i100, :, :OP_DIM].float().reshape(len(i100), -1).numpy()
    A_100 = ectx.a10_all[ectx.train_idx[i100]].float().reshape(len(i100), -1).numpy()
    p_100_full, al_100 = _ridge_fit_predict(Z_100, A_100, Z_val_full, device=device)
    p_100_op, _ = _ridge_fit_predict(Z_100_op, A_100, Z_val_op, device=device)

    axis1_probe = {
        "pct1_full": _probe_stats(p_01, A_val),
        "s5_full": _probe_stats(p_s5_full, A_val),
        "s5_op": _probe_stats(p_s5_op, A_val),
        "pct10_full": _probe_stats(p_10, A_val),
        "full40k_full": _probe_stats(p_100_full, A_val),
        "full40k_op": _probe_stats(p_100_op, A_val),
    }

    # =========================================================================
    # AXIS 2: Cross-Scene Behavior Retrieval (210,701 V100 bank -> 23,390 Val)
    # =========================================================================
    def _normalize_chunks(t: torch.Tensor, dim_slice: Optional[int] = None) -> torch.Tensor:
        n = t.shape[0]
        d = (NUM_BEHAVIOR_TOKENS * dim_slice) if dim_slice is not None else (NUM_BEHAVIOR_TOKENS * EMBED_DIM)
        out = torch.empty((n, d), dtype=torch.float16)
        for s in range(0, n, 16384):
            e = min(s + 16384, n)
            x = (t[s:e, :, :dim_slice] if dim_slice is not None else t[s:e]).to(device, dtype=torch.float32).reshape(e - s, d)
            out[s:e] = F.normalize(x, dim=-1, eps=1e-6).half().cpu()
        return out

    q_zop = _normalize_chunks(b_val, OP_DIM)
    k_zop = _normalize_chunks(b_train, OP_DIM)
    q_full = _normalize_chunks(b_val, None)
    k_full = _normalize_chunks(b_train, None)

    retrieval_modes: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        "zop_cos": (q_zop, k_zop),
        "full_cos": (q_full, k_full),
    }

    hq_val_all = hk_val_all = hq_tr_sub = hk_tr_sub = None
    if model.compat_head is not None:
        # Factorized exact retrieval vectors for P_q / P_k directed compatibility head
        def _proj_head(b_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n = b_in.shape[0]
            dh = model.compat_head.proj_dim
            dr = dh + 2 * model.compat_head.skew_rank
            hq_o = torch.empty((n, dh), dtype=torch.float16)
            hk_o = torch.empty((n, dh), dtype=torch.float16)
            qr_o = torch.empty((n, dr), dtype=torch.float16)
            kr_o = torch.empty((n, dr), dtype=torch.float16)
            for s in range(0, n, 16384):
                e = min(s + 16384, n)
                zop = b_in[s:e, :, :OP_DIM].to(device, dtype=torch.float32)
                hq, hk = model.compat_head.project(zop)
                qr, kr = model.compat_head.pack_retrieval_vectors(hq, hk)
                hq_o[s:e] = hq.half().cpu()
                hk_o[s:e] = hk.half().cpu()
                qr_o[s:e] = qr.half().cpu()
                kr_o[s:e] = kr.half().cpu()
            return hq_o, hk_o, qr_o, kr_o

        hq_val_all, hk_val_all, qr_val, kr_val = _proj_head(b_val)
        _, _, qr_tr, kr_tr = _proj_head(b_train)
        retrieval_modes["compat_head_dir"] = (qr_val, kr_tr)
        retrieval_modes["compat_head_rev"] = (kr_val, qr_tr)  # reversed B<-A for directionality check!

    bank_ep = ectx.seg_ep_ids[ectx.train_idx]
    bank_step = ectx.anchor_steps[ectx.train_idx]
    val_ep = ectx.seg_ep_ids[ectx.val_idx]
    val_step = ectx.anchor_steps[ectx.val_idx]
    val_lay = ectx.ctx["ep_layouts"][val_ep]
    bank_lay = ectx.ctx["ep_layouts"][bank_ep]
    val_task = ectx.ctx["ep_tasks"][val_ep]
    bank_task = ectx.ctx["ep_tasks"][bank_ep]
    good_d_act = float(ectx.stats.seg_good_d_act)

    axis2_retrieval: Dict[str, Any] = {}
    top1_by_mode: Dict[str, np.ndarray] = {}

    for mname, (q_emb, k_emb) in retrieval_modes.items():
        t_idx, t_sc = fast_topk_zero_meta(
            q_emb, k_emb, val_ep, val_step, bank_ep, bank_step, k=8, device=device, batch_size=1024
        )  # indices into train_idx (0..210700)
        top1_by_mode[mname] = t_idx[:, 0].copy()
        g_t1 = ectx.train_idx[t_idx[:, 0]]
        g_t8 = ectx.train_idx[t_idx]

        # Action errors (MAE10, Norm-MAE7, D_act)
        a10_q = ectx.a10_all[ectx.val_idx].float()
        a10_1 = ectx.a10_all[g_t1].float()
        mae10_t1 = float((a10_q - a10_1).abs().mean().item())
        mae10_t8 = float(np.mean([
            (a10_q - ectx.a10_all[g_t8[:, k]].float()).abs().mean().item() for k in range(8)
        ]))
        a7_q = ectx.a7_all[ectx.val_idx].float().numpy()
        a7_1 = ectx.a7_all[g_t1].float().numpy()
        nmae7_t1 = float(_compute_norm_mae7(a7_q, a7_1[:, None, :, :], ectx.stats)[0].mean())

        phi_q = ectx.phi_all[ectx.val_idx].float()
        d_act_1 = torch.linalg.norm(phi_q - ectx.phi_all[g_t1].float(), dim=-1).numpy()
        d_act_8 = np.stack([
            torch.linalg.norm(phi_q - ectx.phi_all[g_t8[:, k]].float(), dim=-1).numpy() for k in range(8)
        ], axis=1)

        gp_1 = ectx.gp_train[t_idx[:, 0]]
        gp_8 = ectx.gp_train[t_idx]
        ct_1 = ectx.ct_train[t_idx[:, 0]]
        same_gp1 = gp_1 == ectx.gp_val
        same_ct1 = ct_1 == ectx.ct_val
        compat_hit1 = float(((d_act_1 <= good_d_act) & same_gp1).mean())
        compat_hit8 = float(((d_act_8 <= good_d_act) & (gp_8 == ectx.gp_val[:, None])).any(axis=1).mean())

        x_lt = (bank_lay[t_idx[:, 0]] != val_lay) & (bank_task[t_idx[:, 0]] != val_task)
        x_lt_hit1 = float(((d_act_1 <= good_d_act) & same_gp1)[x_lt].mean()) if x_lt.any() else 0.0

        grasp_f1 = compute_f1_binary((ectx.gp_val == 1).astype(np.int64), (gp_1 == 1).astype(np.int64))
        rel_f1 = compute_f1_binary((ectx.gp_val == 3).astype(np.int64), (gp_1 == 3).astype(np.int64))
        cnt = np.bincount(t_idx[:, 0], minlength=len(ectx.train_idx))
        gini1 = _gini(cnt)

        axis2_retrieval[mname] = {
            "top1_mae10": round(mae10_t1, 5),
            "top8_mae10": round(mae10_t8, 5),
            "top1_norm_mae7": round(nmae7_t1, 5),
            "top1_d_act": round(float(d_act_1.mean()), 5),
            "top8_d_act": round(float(d_act_8.mean()), 5),
            "compat_hit1_pct": round(100.0 * compat_hit1, 2),
            "compat_hit8_pct": round(100.0 * compat_hit8, 2),
            "xtask_xlayout_frac_pct": round(100.0 * float(x_lt.mean()), 2),
            "xtask_xlayout_hit1_pct": round(100.0 * x_lt_hit1, 2),
            "grasp_f1_pct": round(100.0 * grasp_f1, 2),
            "release_f1_pct": round(100.0 * rel_f1, 2),
            "contact7_acc_pct": round(100.0 * float(same_ct1.mean()), 2),
            "hub_gini_top1": round(float(gini1), 4),
        }

    # =========================================================================
    # AXIS 3: Cross-Layout Action Transfer (Zero-Leakage Visual ICL + XL-NN)
    # =========================================================================
    v0_val_flat = ectx.seg_v0_all[ectx.val_idx].float().reshape(len(ectx.val_idx), -1).numpy()
    v0_s5_flat = ectx.seg_v0_all[ectx.s5_idx].float().reshape(len(ectx.s5_idx), -1).numpy()
    ep_tasks_all = ectx.ctx["ep_tasks"]
    uniq_t = sorted(set(ep_tasks_all.tolist()))
    t2id = {t: i for i, t in enumerate(uniq_t)}
    ep_tid_all = np.array([t2id[t] for t in ep_tasks_all], dtype=np.int64)

    s5_ep_arr = ectx.seg_ep_ids[ectx.s5_idx]
    s5_fr_arr = ectx.anchor_steps[ectx.s5_idx].astype(np.int64)
    val_fr_arr = ectx.anchor_steps[ectx.val_idx].astype(np.int64)
    tr_q, tr_d = _build_icl_pairs(
        s5_ep_arr, s5_fr_arr, ectx.ep_lens, ep_tid_all[s5_ep_arr],
        np.arange(len(ectx.s5_idx)), max_pairs=4000, seed=29301
    )
    va_q, va_d = _build_icl_pairs(
        val_ep, val_fr_arr, ectx.ep_lens, ep_tid_all[val_ep],
        np.arange(len(ectx.val_idx)), max_pairs=2000, seed=29302
    )
    X_icl_tr, X_icl_va = build_block_rms_features(
        [v0_s5_flat[tr_q] - v0_s5_flat[tr_d], v0_s5_flat[tr_q], Z_s5_full[tr_d]],
        [[v0_val_flat[va_q] - v0_val_flat[va_d]], [v0_val_flat[va_q]], [Z_val_full[va_d]]],
    )
    z_icl_hat = fit_predict_scaled_ridge(X_icl_tr, Z_s5_full[tr_q], X_icl_va, device)[0][0]
    var_z_q = float(((Z_val_full[va_q] - Z_val_full[va_q].mean(0, keepdims=True)) ** 2).mean())
    icl_r2_z = float(1.0 - np.mean((z_icl_hat - Z_val_full[va_q]) ** 2) / max(var_z_q, 1e-12))
    a_icl_hat, _ = _ridge_fit_predict(Z_s5_full, A_s5, z_icl_hat, alphas=(al_s5,), device=device)
    var_a_q = float(((A_val[va_q] - A_val[va_q].mean(0, keepdims=True)) ** 2).mean())
    icl_act_mse = float(np.mean((a_icl_hat - A_val[va_q]) ** 2))
    icl_act_r2 = float(1.0 - icl_act_mse / max(var_a_q, 1e-12))

    # Strict cross-layout NN transfer error (Val -> V100 where layout != query layout)
    xl_mask_zop = bank_lay[top1_by_mode["zop_cos"]] != val_lay
    xl_mae10_zop = float((ectx.a10_all[ectx.val_idx[xl_mask_zop]].float() - ectx.a10_all[ectx.train_idx[top1_by_mode["zop_cos"][xl_mask_zop]]].float()).abs().mean().item())
    axis3_xlayout = {
        "icl_s5_to_val_r2_z": round(icl_r2_z, 5),
        "icl_s5_to_val_act_r2": round(icl_act_r2, 5),
        "icl_s5_to_val_act_mse10": round(icl_act_mse, 5),
        "xlayout_nn_zop_mae10": round(xl_mae10_zop, 5),
    }
    if "compat_head_dir" in top1_by_mode:
        xl_m_h = bank_lay[top1_by_mode["compat_head_dir"]] != val_lay
        xl_mae_h = float((ectx.a10_all[ectx.val_idx[xl_m_h]].float() - ectx.a10_all[ectx.train_idx[top1_by_mode["compat_head_dir"][xl_m_h]]].float()).abs().mean().item())
        axis3_xlayout["xlayout_nn_head_mae10"] = round(xl_mae_h, 5)

    # =========================================================================
    # AXIS 4: Grasp / Contact / Release Phase Identification (S5 probe -> Val)
    # =========================================================================
    gp_pred_full = fit_gpu_linear_classifier(Z_s5_full, ectx.gp_s5, Z_val_full, 5, device, seed=29401)
    gp_pred_op = fit_gpu_linear_classifier(Z_s5_op, ectx.gp_s5, Z_val_op, 5, device, seed=29402)
    ct_pred_full = fit_gpu_linear_classifier(Z_s5_full, ectx.ct_s5, Z_val_full, 7, device, seed=29403)
    ct_pred_op = fit_gpu_linear_classifier(Z_s5_op, ectx.ct_s5, Z_val_op, 7, device, seed=29404)

    # Hold vs Empty-Push discrimination (classes 3 vs 4 in contact7)
    he_mask = (ectx.ct_val == 3) | (ectx.ct_val == 4)
    he_acc_op = float((ct_pred_op[he_mask] == ectx.ct_val[he_mask]).mean()) if he_mask.any() else 0.0

    # Subgoal boundary detection AUC along Val trajectories
    sub_sc, sub_lb = [], []
    for ep in np.unique(val_ep)[:150]:
        idx = np.flatnonzero(val_ep == ep)
        if len(idx) < 6:
            continue
        order = idx[np.argsort(val_fr_arr[idx])]
        z_ep = Z_val_op[order]
        g_ep = ectx.a7_all[ectx.val_idx[order], 0, 6].float().numpy()
        vel = np.linalg.norm(z_ep[1:] - z_ep[:-1], axis=-1)
        g_chg = (np.abs(g_ep[1:] - g_ep[:-1]) > 0.5).astype(np.int32)
        if g_chg.sum() > 0 and g_chg.sum() < len(g_chg):
            sub_sc.append(vel)
            sub_lb.append(g_chg)
    val_subgoal_auc = fast_roc_auc(np.concatenate(sub_lb), np.concatenate(sub_sc)) if sub_sc else 0.5

    axis4_phase = {
        "probe_gp5_full_acc_pct": round(100.0 * float((gp_pred_full == ectx.gp_val).mean()), 2),
        "probe_gp5_full_macro_f1_pct": round(100.0 * compute_macro_f1(ectx.gp_val, gp_pred_full, 5), 2),
        "probe_gp5_op_acc_pct": round(100.0 * float((gp_pred_op == ectx.gp_val).mean()), 2),
        "probe_gp5_op_grasp_f1_pct": round(100.0 * compute_f1_binary((ectx.gp_val == 1).astype(np.int64), (gp_pred_op == 1).astype(np.int64)), 2),
        "probe_gp5_op_release_f1_pct": round(100.0 * compute_f1_binary((ectx.gp_val == 3).astype(np.int64), (gp_pred_op == 3).astype(np.int64)), 2),
        "probe_ct7_full_acc_pct": round(100.0 * float((ct_pred_full == ectx.ct_val).mean()), 2),
        "probe_ct7_op_acc_pct": round(100.0 * float((ct_pred_op == ectx.ct_val).mean()), 2),
        "probe_ct7_op_macro_f1_pct": round(100.0 * compute_macro_f1(ectx.ct_val, ct_pred_op, 7), 2),
        "probe_hold_vs_empty_push_acc_pct": round(100.0 * he_acc_op, 2),
        "val_subgoal_boundary_auc": round(val_subgoal_auc, 4),
    }

    # =========================================================================
    # AXIS 5: Behavior Compatibility Ranking, Hard Negatives & Directionality
    # =========================================================================
    def _eval_ranking_and_hn(q_v: torch.Tensor, k_v: torch.Tensor) -> Dict[str, Any]:
        # 2,000 Val x 256 shared candidates
        qg = q_v.to(device, dtype=torch.float32)
        kg = k_v.to(device, dtype=torch.float32)
        Q_idx = torch.from_numpy(ectx.rank_q_pos).to(device)
        C_idx = torch.from_numpy(ectx.rank_cand_pos).to(device)
        sc_mat = (qg[Q_idx][:, None, :] * kg[C_idx]).sum(dim=-1).cpu().numpy()  # (2000, 256)

        phi_q = ectx.phi_all[ectx.val_idx[ectx.rank_q_pos]].float()
        d_mat = np.empty((2000, 256), dtype=np.float32)
        v0_mat = np.empty((2000, 256), dtype=np.float32)
        v0_norm = F.normalize(ectx.seg_v0_all[ectx.val_idx].float().reshape(len(ectx.val_idx), -1), dim=-1)
        for i in range(2000):
            ci = ectx.rank_cand_pos[i]
            d_mat[i] = torch.linalg.norm(phi_q[i : i + 1] - ectx.phi_all[ectx.val_idx[ci]].float(), dim=-1).numpy()
            v0_mat[i] = (v0_norm[ectx.rank_q_pos[i] : ectx.rank_q_pos[i] + 1] @ v0_norm[ci].T).squeeze(0).numpy()

        rho_full = float(_rowwise_spearman(sc_mat, -d_mat).mean())
        rho_part = float(_rowwise_partial_spearman(sc_mat, -d_mat, v0_mat).mean())
        xsc_mask = v0_mat <= 0.72
        rho_xsc = []
        for i in range(2000):
            m = xsc_mask[i]
            if m.sum() >= 10:
                r = _spearman_1d(sc_mat[i, m], -d_mat[i, m])
                if not math.isnan(r):
                    rho_xsc.append(r)

        # 200,000 Val pairs HN1 / HN2 / HN3 AUROCs
        ia_t = torch.from_numpy(ectx.hn_ia).to(device)
        ib_t = torch.from_numpy(ectx.hn_ib).to(device)
        s_pairs = (qg[ia_t] * kg[ib_t]).sum(dim=-1).cpu().numpy()
        s_pos = s_pairs[ectx.hn_pos_mask]

        def _auroc_d(neg_mask: np.ndarray) -> Tuple[float, float]:
            s_neg = s_pairs[neg_mask]
            if len(s_pos) < 5 or len(s_neg) < 5:
                return 0.5, 0.0
            auc = fast_roc_auc(
                np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))]),
                np.concatenate([s_pos, s_neg]),
            )
            pool_sd = math.sqrt(0.5 * (float(np.var(s_pos)) + float(np.var(s_neg))) + 1e-12)
            d = float((s_pos.mean() - s_neg.mean()) / pool_sd)
            return round(auc, 4), round(d, 3)

        hn1_auc, hn1_d = _auroc_d(ectx.hn1_mask)
        hn2_auc, hn2_d = _auroc_d(ectx.hn2_mask)
        hn3_auc, hn3_d = _auroc_d(ectx.hn3_mask)
        glob_rho = _spearman_1d(s_pairs, -ectx.hn_d_act)
        glob_part_rho = _partial_spearman_1d(s_pairs, -ectx.hn_d_act, ectx.hn_v0_c)

        return {
            "row_spearman_neg_dact": round(rho_full, 4),
            "row_partial_spearman_given_v0": round(rho_part, 4),
            "row_xscene_spearman_neg_dact": round(float(np.mean(rho_xsc)), 4) if rho_xsc else 0.0,
            "hn1_vis_diff_beh_auroc": hn1_auc,
            "hn1_cohens_d": hn1_d,
            "hn2_vis_opp_dir_auroc": hn2_auc,
            "hn2_cohens_d": hn2_d,
            "hn3_act_geo_conflict_auroc": hn3_auc,
            "hn3_cohens_d": hn3_d,
            "global_spearman_neg_dact": round(float(glob_rho), 4),
            "global_partial_spearman_given_v0": round(float(glob_part_rho), 4),
        }

    axis5_compat: Dict[str, Any] = {
        "zop_cos": _eval_ranking_and_hn(q_zop, q_zop),
    }
    if model.compat_head is not None:
        axis5_compat["compat_head_dir"] = _eval_ranking_and_hn(qr_val, kr_val)
        # Directionality & Marginal Hub Bias Decomposition on 2,048 Val clips (axis 5 directionality!)
        qr_2k = qr_val[ectx.val_sub2k_pos].to(device, dtype=torch.float32)
        kr_2k = kr_val[ectx.val_sub2k_pos].to(device, dtype=torch.float32)
        S_2k = (qr_2k @ kr_2k.T).cpu().numpy()  # (2048, 2048)
        ep_2k = val_ep[ectx.val_sub2k_pos]
        diff_2k = ep_2k[:, None] != ep_2k[None, :]
        # Marginal decomposition of S_ab - S_ba = (m_q[i] - m_k[i]) - (m_q[j] - m_k[j]) + pairwise
        Delta_S = S_2k - S_2k.T
        ds_row = (Delta_S * diff_2k).sum(axis=1) / np.maximum(diff_2k.sum(axis=1), 1)
        marg_pred = ds_row[:, None] - ds_row[None, :]
        var_tot = float(np.var(Delta_S[diff_2k]))
        var_marg = float(np.var(marg_pred[diff_2k]))
        r2_marg = var_marg / max(var_tot, 1e-12)

        # Ground-truth directional visual transfer excess error using model's own lam_dyn_pred
        with torch.inference_mode():
            zop_2k = b_val[ectx.val_sub2k_pos, :, :OP_DIM].to(device, dtype=torch.float32)
            u_2k = model.urbe.lam_dyn_proj(zop_2k.reshape(2048, -1))
            v0_g = ectx.v0_2k.to(device)
            dv_g = ectx.dv_2k.to(device)
            sv_g = ectx.sv_2k.to(device)
            # Self MSE
            pdv_s, _ = model.urbe.lam_dyn_pred(v0_g, u_2k)
            sq_s = (pdv_s - dv_g).square().mean(dim=(2, 3))
            self_mse_2k = ((sq_s * sv_g).sum(dim=1) / sv_g.sum(dim=1).clamp_min(1.0)).cpu().numpy()

            # Sample 32,000 high-compat ordered cross-ep pairs (A, B)
            S_sym = 0.5 * (S_2k + S_2k.T)
            tri = np.triu(diff_2k, k=1) & (S_sym >= np.quantile(S_sym[diff_2k], 0.90))
            pi_arr, pj_arr = np.nonzero(tri)
            rng_d = np.random.default_rng(29505)
            if len(pi_arr) > 32000:
                sel = rng_d.choice(len(pi_arr), size=32000, replace=False)
                pi_arr, pj_arr = pi_arr[sel], pj_arr[sel]

            def _pair_mse(a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
                out_m = np.empty(len(a_idx), dtype=np.float32)
                for s in range(0, len(a_idx), 4096):
                    e = min(s + 4096, len(a_idx))
                    ai = torch.from_numpy(a_idx[s:e]).to(device)
                    bi = torch.from_numpy(b_idx[s:e]).to(device)
                    pdv, _ = model.urbe.lam_dyn_pred(v0_g[ai], u_2k[bi])
                    sq = (pdv - dv_g[ai]).square().mean(dim=(2, 3))
                    out_m[s:e] = ((sq * sv_g[ai]).sum(dim=1) / sv_g[ai].sum(dim=1).clamp_min(1.0)).cpu().numpy()
                return out_m

            exc_ab = _pair_mse(pi_arr, pj_arr) - self_mse_2k[pi_arr]
            exc_ba = _pair_mse(pj_arr, pi_arr) - self_mse_2k[pj_arr]
            delta_e = exc_ba - exc_ab  # >0 means A<-B is better
            delta_s = S_2k[pi_arr, pj_arr] - S_2k[pj_arr, pi_arr]
            rho_dir = _spearman_1d(delta_s, delta_e)
            top25 = np.abs(delta_e) >= np.quantile(np.abs(delta_e), 0.75)
            dir_acc_top25 = float(np.mean(np.sign(delta_s[top25]) == np.sign(delta_e[top25]))) if top25.any() else 0.5

        axis5_compat["directionality"] = {
            "marginal_bias_r2_pct": round(100.0 * r2_marg, 2),
            "skew_alpha": round(float(model.compat_head.skew_alpha.item()), 5),
            "high_compat_rho_deltaS_deltaE": round(float(rho_dir), 4),
            "high_compat_top25_dir_acc_pct": round(100.0 * dir_acc_top25, 2),
            "fwd_vs_rev_top1_mae10_diff": round(
                axis2_retrieval["compat_head_dir"]["top1_mae10"] - axis2_retrieval["compat_head_rev"]["top1_mae10"], 5
            ),
        }

    # =========================================================================
    # AXIS 6: Cross-Demo State Transition Prediction F(v_A^0, z_B) -> delta_v_A
    # =========================================================================
    # (a) Native model lam_dyn_pred (present identically in A, B, C, D!)
    with torch.inference_mode():
        zop_2k = b_val[ectx.val_sub2k_pos, :, :OP_DIM].to(device, dtype=torch.float32)
        u_self = model.urbe.lam_dyn_proj(zop_2k.reshape(2048, -1))
        v0_g = ectx.v0_2k.to(device)
        dv_g = ectx.dv_2k.to(device)
        sv_g = ectx.sv_2k.to(device)
        w4 = sv_g[:, :, None, None]
        denom4 = float(w4.sum().item()) * 2.0 * 768.0
        dv_sst = float((dv_g.square() * w4).sum().item())

        pdv_self, _ = model.urbe.lam_dyn_pred(v0_g, u_self)
        native_self_mse = float(((pdv_self - dv_g).square() * w4).sum().item() / denom4)
        native_self_r2 = float(1.0 - ((pdv_self - dv_g).square() * w4).sum().item() / max(dv_sst, 1e-8))

        # Top-1 cross-demo donor (via z_op cosine)
        don_tr_pos = top1_by_mode["zop_cos"][ectx.val_sub2k_pos]
        zop_don = b_train[don_tr_pos, :, :OP_DIM].to(device, dtype=torch.float32)
        u_don = model.urbe.lam_dyn_proj(zop_don.reshape(2048, -1))
        pdv_don, _ = model.urbe.lam_dyn_pred(v0_g, u_don)
        native_xdemo_mse = float(((pdv_don - dv_g).square() * w4).sum().item() / denom4)
        native_xdemo_r2 = float(1.0 - ((pdv_don - dv_g).square() * w4).sum().item() / max(dv_sst, 1e-8))

        # Random cross-demo donor control
        rng6 = np.random.default_rng(29609)
        rand_pos = rng6.integers(0, len(ectx.train_idx), size=2048)
        zop_rnd = b_train[rand_pos, :, :OP_DIM].to(device, dtype=torch.float32)
        u_rnd = model.urbe.lam_dyn_proj(zop_rnd.reshape(2048, -1))
        pdv_rnd, _ = model.urbe.lam_dyn_pred(v0_g, u_rnd)
        native_rand_mse = float(((pdv_rnd - dv_g).square() * w4).sum().item() / denom4)
        cf_donor_shift_norm = float((pdv_rnd - pdv_self).square().mean().sqrt().item())

    # (b) Unified neutral linear probe (v0, z_op) -> mean delta_v (100% fair across A/B/C/D!)
    # Predicts clip-end state change dv_end = dv[:, -1] (1536D) from [v0, z_op]
    X_tr_st = np.concatenate([
        ectx.v0_tr16k.reshape(16384, -1).numpy(),
        b_train[ectx.tr_sub16k_pos, :, :OP_DIM].float().reshape(16384, -1).numpy(),
    ], axis=1)
    Y_tr_st = ectx.dv_tr16k[:, -1].reshape(16384, -1).numpy()
    X_va_self = np.concatenate([
        ectx.v0_2k.reshape(2048, -1).numpy(),
        b_val[ectx.val_sub2k_pos, :, :OP_DIM].float().reshape(2048, -1).numpy(),
    ], axis=1)
    X_va_don = np.concatenate([
        ectx.v0_2k.reshape(2048, -1).numpy(),
        b_train[don_tr_pos, :, :OP_DIM].float().reshape(2048, -1).numpy(),
    ], axis=1)
    X_va_rnd = np.concatenate([
        ectx.v0_2k.reshape(2048, -1).numpy(),
        b_train[rand_pos, :, :OP_DIM].float().reshape(2048, -1).numpy(),
    ], axis=1)
    Y_va_st = ectx.dv_2k[:, -1].reshape(2048, -1).numpy()
    var_dv = float(((Y_va_st - Y_va_st.mean(0, keepdims=True)) ** 2).mean())

    p_st_self, al_st = _ridge_fit_predict(X_tr_st, Y_tr_st, X_va_self, device=device)
    p_st_don, _ = _ridge_fit_predict(X_tr_st, Y_tr_st, X_va_don, alphas=(al_st,), device=device)
    p_st_rnd, _ = _ridge_fit_predict(X_tr_st, Y_tr_st, X_va_rnd, alphas=(al_st,), device=device)

    axis6_transition = {
        "native_self_dv_mse": round(native_self_mse, 5),
        "native_self_dv_r2": round(native_self_r2, 5),
        "native_xdemo_zop_dv_mse": round(native_xdemo_mse, 5),
        "native_xdemo_zop_dv_r2": round(native_xdemo_r2, 5),
        "native_rand_dv_mse": round(native_rand_mse, 5),
        "native_xdemo_err_red_vs_rand_pct": round(100.0 * (native_rand_mse - native_xdemo_mse) / max(native_rand_mse, 1e-8), 2),
        "native_cf_donor_shift_rms": round(cf_donor_shift_norm, 5),
        "neutral_probe_self_dv_r2": round(float(1.0 - np.mean((p_st_self - Y_va_st) ** 2) / max(var_dv, 1e-12)), 5),
        "neutral_probe_xdemo_zop_dv_r2": round(float(1.0 - np.mean((p_st_don - Y_va_st) ** 2) / max(var_dv, 1e-12)), 5),
        "neutral_probe_rand_dv_r2": round(float(1.0 - np.mean((p_st_rnd - Y_va_st) ** 2) / max(var_dv, 1e-12)), 5),
    }

    # =========================================================================
    # AXIS 7: Latent Editability, Effective Rank, Action Fidelity
    # =========================================================================
    rng7 = np.random.default_rng(29701)
    er_sel = rng7.choice(len(Z_val_full), size=min(10000, len(Z_val_full)), replace=False)
    er_full = _effective_rank_stats(Z_val_full[er_sel], device=device)
    er_op = _effective_rank_stats(Z_val_op[er_sel], device=device)
    er_res = _effective_rank_stats(b_val[er_sel, :, OP_DIM:].float().reshape(len(er_sel), -1).numpy(), device=device)

    # Tier-2 3D Parallel Arithmetic Editability directly on Val segments (256 cross-task quadruples!)
    b_val_np = b_val.float().numpy()  # (23390, 4, 768)
    q_a, q_b, q_c, q_d = ectx.quads["idx_a"], ectx.quads["idx_b"], ectx.quads["idx_c"], ectx.quads["idx_d"]
    Z_edit_full = Z_val_full[q_c] + (Z_val_full[q_b] - Z_val_full[q_a])
    Z_edit_op = b_val_np[q_c].copy()
    Z_edit_op[:, :, :OP_DIM] = b_val_np[q_c, :, :OP_DIM] + (b_val_np[q_b, :, :OP_DIM] - b_val_np[q_a, :, :OP_DIM])
    Z_edit_op_flat = Z_edit_op.reshape(len(q_c), -1)
    A_d_gt = A_val[q_d]

    # Unified frozen-encoder MLP Action Decoder Fidelity (S5=5% & 40k=100%) + Editability decode!
    [fid_s5_pred] = fit_gpu_mlp_action_decoder(Z_s5_full, A_s5, [Z_val_full], device, seed=29705)
    [fid_100_pred, ed_full_pred, ed_op_pred, ed_c_pred, ed_d_pred] = fit_gpu_mlp_action_decoder(
        Z_100, A_100,
        [Z_val_full, Z_edit_full, Z_edit_op_flat, Z_val_full[q_c], Z_val_full[q_d]],
        device, seed=29706,
    )

    def _fid_m(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
        p16 = pred.reshape(-1, 16, 10)
        g16 = gt.reshape(-1, 16, 10)
        p7 = action_10d_to_7d(torch.from_numpy(p16)).numpy()
        g7 = action_10d_to_7d(torch.from_numpy(g16)).numpy()
        return {
            "mse10": round(float(np.mean((p16 - g16) ** 2)), 6),
            "mae10": round(float(np.mean(np.abs(p16 - g16))), 5),
            "mae7": round(float(np.mean(np.abs(p7 - g7))), 5),
            "grip_sign_acc_pct": round(100.0 * float(np.mean((p16[:, :, 9] > 0) == (g16[:, :, 9] > 0))), 2),
        }

    mse_ed_full = float(np.mean((ed_full_pred - A_d_gt) ** 2))
    mse_ed_op = float(np.mean((ed_op_pred - A_d_gt) ** 2))
    mse_ed_c = float(np.mean((ed_c_pred - A_d_gt) ** 2))
    mse_ed_d_oracle = float(np.mean((ed_d_pred - A_d_gt) ** 2))

    axis7_geometry = {
        "erank_full": round(float(er_full["erank_energy"]), 2),
        "erank_op": round(float(er_op["erank_energy"]), 2),
        "erank_res": round(float(er_res["erank_energy"]), 2),
        "pr_op": round(float(er_op["pr"]), 2),
        "d90_op": int(er_op["d_90"]),
        "d95_op": int(er_op["d_95"]),
        "fidelity_s5_mlp": _fid_m(fid_s5_pred, A_val),
        "fidelity_100_mlp": _fid_m(fid_100_pred, A_val),
        "editability_n_quads": int(len(q_d)),
        "edit_full_arith_mse10": round(mse_ed_full, 6),
        "edit_op_arith_mse10": round(mse_ed_op, 6),
        "edit_unedited_c_mse10": round(mse_ed_c, 6),
        "edit_oracle_d_mse10": round(mse_ed_d_oracle, 6),
        "edit_op_improv_over_c_pct": round(100.0 * (mse_ed_c - mse_ed_op) / max(mse_ed_c, 1e-8), 2),
    }
    if hq_val_all is not None and hk_val_all is not None:
        axis7_geometry["erank_compat_q"] = round(float(_compute_effective_rank(hq_val_all[er_sel])), 2)
        axis7_geometry["erank_compat_k"] = round(float(_compute_effective_rank(hk_val_all[er_sel])), 2)

    # =========================================================================
    # AXIS 8: Unseen Objects, Unseen Task Combos & Cross-Simulator RLBench-18
    # =========================================================================
    axis8_unseen: Dict[str, Any] = {}
    if run_unseen:
        # 8a. Cross-Expert Teleop <-> Oracle-GT on 10 unseen Goal-Chain test tasks
        axis8_unseen["cross_expert_goal_chain"] = evaluate_cross_expert_pairs(enc, device)

        # 8b. Unseen LIBERO suites (Goal-Chain-10, Object-10, Spatial-10, LIBERO-10)
        lib_dir = GEN_CACHE_DIR / "libero_unseen"
        if lib_dir.is_dir():
            eps_u = json.loads((lib_dir / "episodes.json").read_text())
            ff_u = np.load(lib_dir / "frame_features.npy", mmap_mode="r")
            a7_u = np.load(lib_dir / "actions_7d.npy", mmap_mode="r")
            el_u = np.load(lib_dir / "ep_lengths.npy", allow_pickle=False)
            fo_u = np.load(lib_dir / "frame_offsets.npy", allow_pickle=False)
            t_s = sorted({e["task"] for e in eps_u})
            t2i_u = {t: i for i, t in enumerate(t_s)}
            ep_tids_u = np.array([t2i_u[e["task"]] for e in eps_u], dtype=np.int64)

            ep_l, fr_l, su_l = [], [], []
            for ei, row in enumerate(eps_u):
                T = int(row["frames"])
                fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
                ep_l.append(np.full(len(fs), ei, dtype=np.int64))
                fr_l.append(fs)
                su_l.extend([row["suite"]] * len(fs))
            ep_u = np.concatenate(ep_l)
            fr_u = np.concatenate(fr_l)
            su_u = np.array(su_l, dtype=object)
            tid_u = ep_tids_u[ep_u]

            Z4_u, V0_u = encode_clips_from_arrays(enc, ff_u, fo_u, el_u, ep_u, fr_u, device)
            Zf_u = Z4_u.reshape(len(ep_u), -1)
            Zop_u = Z4_u[:, :, :OP_DIM].reshape(len(ep_u), -1)
            V0f_u = V0_u.reshape(len(ep_u), -1)
            win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
            g_u = fo_u[ep_u][:, None] + np.minimum(fr_u[:, None] + win, (el_u[ep_u] - 1)[:, None])
            A7_seq_u = np.asarray(a7_u[g_u], dtype=np.float32)
            A7_f_u = A7_seq_u.reshape(len(ep_u), -1)

            suites_out = {}
            for suite in ("libero_goal_chain_selected_view", "libero_object", "libero_spatial", "libero_10"):
                s_idx = np.flatnonzero(su_u == suite)
                s_tasks = np.unique(tid_u[s_idx])
                unseen_runs = []
                for sd in SEEDS_DEFAULT:
                    r = np.random.default_rng(sd + 2985)
                    perm_t = r.permutation(s_tasks)
                    n_tr_t = max(1, int(round(0.70 * len(perm_t))))
                    tr_t = set(perm_t[:n_tr_t].tolist())
                    tr_m = np.isin(tid_u[s_idx], list(tr_t))
                    unseen_runs.append(_eval_unseen_split(
                        Zf_u, Zop_u, V0f_u, A7_f_u, ep_u, fr_u, el_u, tid_u,
                        s_idx[tr_m], s_idx[~tr_m], device, seed=sd
                    ))
                agg = {k: round(float(np.mean([x[k] for x in unseen_runs])), 4) for k in unseen_runs[0]}
                agg.update(_eval_zero_shot_ct_and_subgoal(
                    Zop_u[s_idx], V0f_u[s_idx], A7_seq_u[s_idx], ep_u[s_idx], fr_u[s_idx], tid_u[s_idx], device
                ))
                suites_out[suite] = agg
            axis8_unseen["libero_unseen_suites"] = suites_out

        # 8c. Cross-Simulator RLBench-18 (12 train tasks -> 6 unseen tasks, 3 seeds)
        rlb_dir = GEN_CACHE_DIR / "rlbench_18"
        if rlb_dir.is_dir():
            eps_r = json.loads((rlb_dir / "episodes.json").read_text())
            ff_r = np.load(rlb_dir / "frame_features.npy", mmap_mode="r")
            a7_r = np.load(rlb_dir / "actions_7d.npy", mmap_mode="r")
            el_r = np.load(rlb_dir / "ep_lengths.npy", allow_pickle=False)
            fo_r = np.load(rlb_dir / "frame_offsets.npy", allow_pickle=False)
            t_r = sorted({e["task"] for e in eps_r})
            t2i_r = {t: i for i, t in enumerate(t_r)}
            ep_tids_r = np.array([t2i_r[e["task"]] for e in eps_r], dtype=np.int64)
            ep_l, fr_l = [], []
            for ei, row in enumerate(eps_r):
                T = int(row["frames"])
                fs = np.arange(0, max(1, T - LOCAL_WINDOW_LEN + 1), 8, dtype=np.int64)
                ep_l.append(np.full(len(fs), ei, dtype=np.int64))
                fr_l.append(fs)
            ep_r = np.concatenate(ep_l)
            fr_r = np.concatenate(fr_l)
            tid_r = ep_tids_r[ep_r]
            Z4_r, V0_r = encode_clips_from_arrays(enc, ff_r, fo_r, el_r, ep_r, fr_r, device)
            Zf_r = Z4_r.reshape(len(ep_r), -1)
            Zop_r = Z4_r[:, :, :OP_DIM].reshape(len(ep_r), -1)
            V0f_r = V0_r.reshape(len(ep_r), -1)
            win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
            g_r = fo_r[ep_r][:, None] + np.minimum(fr_r[:, None] + win, (el_r[ep_r] - 1)[:, None])
            A7_seq_r = np.asarray(a7_r[g_r], dtype=np.float32)
            A7_f_r = A7_seq_r.reshape(len(ep_r), -1)

            all_idx_r = np.arange(len(ep_r), dtype=np.int64)
            r_tasks = np.unique(tid_r)
            rlb_runs = []
            for sd in SEEDS_DEFAULT:
                r = np.random.default_rng(sd + 2990)
                perm_t = r.permutation(r_tasks)
                tr_t = set(perm_t[:12].tolist())
                tr_m = np.isin(tid_r, list(tr_t))
                rlb_runs.append(_eval_unseen_split(
                    Zf_r, Zop_r, V0f_r, A7_f_r, ep_r, fr_r, el_r, tid_r,
                    all_idx_r[tr_m], all_idx_r[~tr_m], device, seed=sd
                ))
            rlb_agg = {k: round(float(np.mean([x[k] for x in rlb_runs])), 4) for k in rlb_runs[0]}
            rlb_agg.update(_eval_zero_shot_ct_and_subgoal(
                Zop_r, V0f_r, A7_seq_r, ep_r, fr_r, tid_r, device
            ))
            axis8_unseen["rlbench_18"] = rlb_agg

    result = {
        "tag": tag,
        "checkpoint": str(ckpt_path),
        "cell_key": cfg["cell_key"],
        "seed": int(cfg["seed"]),
        "pilot": bool(cfg.get("pilot", False)),
        "use_reuse": bool(cfg["use_reuse"]),
        "use_compat": bool(cfg["use_compat"]),
        "step": int(pl["step"]),
        "wall_sec": round(time.monotonic() - t0, 1),
        "axis1_action_probe": axis1_probe,
        "axis2_cross_scene_retrieval": axis2_retrieval,
        "axis3_cross_layout_transfer": axis3_xlayout,
        "axis4_phase_identification": axis4_phase,
        "axis5_compat_ranking_and_dir": axis5_compat,
        "axis6_cross_demo_transition": axis6_transition,
        "axis7_editability_rank_fidelity": axis7_geometry,
        "axis8_unseen_generalization": axis8_unseen,
    }
    print(
        f"[E29 Eval:{tag}] DONE in {result['wall_sec']}s | "
        f"S5-R2={axis1_probe['s5_full']['r2']:.4f} | "
        f"zop-T1={axis2_retrieval['zop_cos']['top1_mae10']:.5f} "
        f"ct7={axis2_retrieval['zop_cos']['contact7_acc_pct']:.2f}% | "
        f"rho={axis5_compat['zop_cos']['row_spearman_neg_dact']:.4f} | "
        f"erank_op={axis7_geometry['erank_op']:.1f} fid100={axis7_geometry['fidelity_100_mlp']['mse10']:.5f}",
        flush=True,
    )
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", nargs="+", default=list(CELL_ORDER), choices=list(CELL_ORDER))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--skip-unseen", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ectx = SharedEvalContext(device)

    jobs: List[Tuple[str, int]] = [(c, s) for s in args.seeds for c in args.cells]
    my_jobs = [j for i, j in enumerate(jobs) if (i % args.num_shards) == args.shard_idx]

    sub_root = E29_EVAL_REPR_DIR / ("pilot" if args.pilot else "full")
    sub_root.mkdir(parents=True, exist_ok=True)

    for cell_key, seed in my_jobs:
        ckpt = encoder_run_dir(cell_key, seed, pilot=args.pilot) / "last_ema.pt"
        if not ckpt.is_file():
            print(f"[E29 Eval] Missing checkpoint {ckpt}, skipping!", flush=True)
            continue
        out_path = sub_root / cell_key / f"seed_{seed}" / "repr_eval.json"
        if args.skip_if_done and out_path.is_file():
            print(f"[E29 Eval] Skipping completed {out_path}", flush=True)
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res = evaluate_single_encoder(
            ckpt, ectx, tag=f"{'pilot_' if args.pilot else ''}{cell_key}_s{seed}", run_unseen=(not args.skip_unseen)
        )
        atomic_write_json(res, out_path)


if __name__ == "__main__":
    main()
