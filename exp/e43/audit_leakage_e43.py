#!/usr/bin/env python3
"""E43 Phase 0 (and reusable Phase 1/2): External Leakage Audit & Closed-Form Oblique LEACE.

Implements four external, target-B-conditioned leakage diagnostics + effective rank + zero-shot X-Ray:
  1. Conditional V-Information `I_V(z_op_t -> A | B)` in bits (Hewitt et al., 2021) + within-B permutation p-value.
  2. CIRCE Conditional Independence HSIC(`z_op_t`, `r_pick`) (Pogodin et al., 2023) + within-B permutation p-value.
  3. Cross-Stage Linear CKA Ratio: `CKA_within(z_place, z_pick)` vs `CKA_sameB(z_place[A1->B], z_place[A2->B])` (Kornblith et al., 2019).
  4. Counterfactual Prefix-Swap Drift at grasp completion (Chuang et al., 2022):
     both synthetic frame-splice swap at grasp completion AND real cross-prefix (`A1->B` vs `A2->B`) post-grasp drift.
  5. Closed-form oblique LEACE projection (Belrose et al., 2023) fitted on seen `train` episodes stratified by
     `(target B, phase)` to remove linear source-prefix predictability from frozen `z_op` without touching `z_ctx`.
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
import torch.nn as nn
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_torch_save, atomic_write_json
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN
from e34 import E30_COMBO_CACHE_DIR, OP_DIM
from e43 import BASE_ENCODER_CKPTS, E43_AUDIT_DIR, E43_ENCODERS_DIR, ensure_dirs
from e43.wholevid_encoder import WholeVidBehaviorEncoder, load_wholevid_encoder

PHASES: Tuple[Tuple[str, float], ...] = (("pick", 0.20), ("trans", 0.52), ("place", 0.78))


def parse_ab(task: str) -> Tuple[str, str]:
    a, b = task.split("_and_place_it_")
    return a.replace("pick_up_the_black_bowl_", ""), b


def compute_erank(Z: torch.Tensor, device: Optional[torch.device] = None) -> float:
    """Exact E34 covariance-eigenvalue effective rank (runs on GPU when available for >1000x speedup)."""
    dev = device if device is not None else (torch.device("cuda:0") if torch.cuda.is_available() else Z.device)
    zt = Z.to(device=dev, dtype=torch.float64)
    N = zt.shape[0]
    zc = zt - zt.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N - 1), 1.0)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    tot = ev.sum().clamp_min(1e-12)
    p = (ev / tot).clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


@torch.no_grad()
def encode_combo_folds(
    enc: WholeVidBehaviorEncoder,
    eps: List[Dict[str, Any]],
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    device: torch.device,
    folds: Tuple[str, ...] = ("train", "val", "test"),
    ep_batch_size: int = 128,
) -> Dict[str, Dict[str, Any]]:
    """Fast GPU-batched encoding of `train`, `val`, `test` Combination episodes into phase `z_op` tensors `(N, 1536)`."""
    enc.eval()
    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
    out: Dict[str, Dict[str, Any]] = {}

    for fold in folds:
        idxs = [i for i, e in enumerate(eps) if e["fold"] == fold]
        a_list, b_list = [], []
        ep_z_phases: Dict[str, List[torch.Tensor]] = {pn: [] for pn, _ in PHASES}

        for s in range(0, len(idxs), ep_batch_size):
            batch_eps = idxs[s : s + ep_batch_size]
            # Gather all stride-16 clips for this batch of episodes
            clip_list = []
            pad_list = []
            ep_lens_m = []
            for ei in batch_eps:
                a, b = parse_ab(eps[ei]["task"])
                a_list.append(a)
                b_list.append(b)
                T = int(el[ei])
                off = int(fo[ei])
                sts = np.arange(0, T, BEHAVIOR_STRIDE, dtype=np.int64)
                fr = sts[:, None] + clip_offs[None, :]
                pad = fr >= T
                fr_s = np.minimum(fr, T - 1)
                clips = np.array(ff[(off + fr_s).reshape(-1)], dtype=np.float16).reshape(
                    len(sts), LOCAL_WINDOW_LEN, 2, EMBED_DIM
                )
                clips[pad] = 0.0
                clip_list.append(clips)
                pad_list.append(pad)
                ep_lens_m.append(len(sts))

            all_clips = np.concatenate(clip_list, axis=0)
            all_pads = np.concatenate(pad_list, axis=0)
            total_c = len(all_clips)
            b_loc_chunks = []
            for cs in range(0, total_c, 1024):
                ce = min(cs + 1024, total_c)
                ct = torch.from_numpy(all_clips[cs:ce]).to(device, dtype=torch.float32)
                pt = torch.from_numpy(all_pads[cs:ce]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    bl = enc.encode_local(ct, clip_pad_mask=pt)
                b_loc_chunks.append(bl.float())
            b_loc_flat = torch.cat(b_loc_chunks, dim=0)

            # Pack per-episode padded sequence `(Be, M_max, 4, 768)`
            Be = len(batch_eps)
            M_max = max(ep_lens_m)
            b_ep = torch.zeros((Be, M_max, 4, EMBED_DIM), dtype=torch.float32, device=device)
            p_ep = torch.ones((Be, M_max), dtype=torch.bool, device=device)
            cur = 0
            for i, Lm in enumerate(ep_lens_m):
                b_ep[i, :Lm] = b_loc_flat[cur : cur + Lm]
                p_ep[i, :Lm] = False
                cur += Lm

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_traj = enc.apply_traj_and_post(b_ep, pad_mask=p_ep).float()

            z_op_ep = b_traj[:, :, :, :OP_DIM].reshape(Be, M_max, -1).cpu()
            for i, Lm in enumerate(ep_lens_m):
                for pn, frac in PHASES:
                    m_idx = min(max(0, int(round(frac * (Lm - 1)))), Lm - 1)
                    ep_z_phases[pn].append(z_op_ep[i, m_idx])

        out[fold] = {
            "ep_indices": idxs,
            "A": a_list,
            "B": b_list,
            "z": {pn: torch.stack(ep_z_phases[pn], dim=0) for pn, _ in PHASES},
        }
    return out


def compute_xray_metrics(fold_data: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Exact E42 Zero-Shot Unseen-10 X-Ray (`test` retrieving `val`) + `eRank`."""
    va, vb = fold_data["val"]["A"], fold_data["val"]["B"]
    ta, tb = fold_data["test"]["A"], fold_data["test"]["B"]
    res: Dict[str, float] = {}
    for pn, _ in PHASES:
        vz = F.normalize(fold_data["val"]["z"][pn], dim=-1)
        tz = F.normalize(fold_data["test"]["z"][pn], dim=-1)
        sim = tz @ vz.T
        top1 = sim.argmax(dim=-1).numpy()
        top5 = sim.topk(5, dim=-1).indices.numpy()
        if pn == "pick":
            res["pick_a_at1"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100.0), 2)
            res["pick_a_at5"] = round(float(np.mean([any(va[j] == ta[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 2)
            res["pick_b_leak_at1"] = round(float(np.mean([vb[j] == tb[i] for i, j in enumerate(top1)]) * 100.0), 2)
        else:
            res[f"{pn}_b_at1"] = round(float(np.mean([vb[j] == tb[i] for i, j in enumerate(top1)]) * 100.0), 2)
            res[f"{pn}_b_at5"] = round(float(np.mean([any(vb[j] == tb[i] for j in top5[i]) for i in range(len(top1))]) * 100.0), 2)
            res[f"{pn}_a_leak"] = round(float(np.mean([va[j] == ta[i] for i, j in enumerate(top1)]) * 100.0), 2)

    pooled = torch.cat(
        [fold_data["val"]["z"][pn] for pn, _ in PHASES] + [fold_data["test"]["z"][pn] for pn, _ in PHASES], dim=0
    )
    res["erank_pooled"] = round(compute_erank(pooled), 2)
    res["erank_trans"] = round(compute_erank(torch.cat([fold_data["val"]["z"]["trans"], fold_data["test"]["z"]["trans"]], dim=0)), 2)
    res["erank_place"] = round(compute_erank(torch.cat([fold_data["val"]["z"]["place"], fold_data["test"]["z"]["place"]], dim=0)), 2)
    return res


def _fit_linear_classifier_gpu(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    num_classes: int,
    l2_reg: float,
    device: torch.device,
    max_iter: int = 120,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convex L2-regularized multinomial logistic regression via L-BFGS on GPU."""
    X = X_tr.to(device=device, dtype=torch.float32)
    y = y_tr.to(device=device, dtype=torch.long)
    N, D = X.shape
    W = torch.zeros((num_classes, D), device=device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros((num_classes,), device=device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ W.T + b
        loss = F.cross_entropy(logits, y) + 0.5 * l2_reg * (W.square().sum() / float(N))
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


@torch.no_grad()
def compute_conditional_v_info(
    fold_data: Dict[str, Dict[str, Any]],
    phase: str,
    device: torch.device,
    n_perm: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Conditional V-Information `I_V(z_op_t -> A | B) = H_V(A | B) - H_V(A | B, z_op_t)` in bits
    (Hewitt et al., 2021) with exact within-`B` permutation p-value.

    Probes are fitted on `train` (seen episodes) and evaluated on `val` episodes belonging to
    target-`B` classes that appear with >= 2 distinct sources `A` (eliminating degenerate 1-to-1 `B->A`).
    """
    all_A = sorted(set(fold_data["train"]["A"]) | set(fold_data["val"]["A"]))
    all_B = sorted(set(fold_data["train"]["B"]) | set(fold_data["val"]["B"]))
    a2i = {a: i for i, a in enumerate(all_A)}
    b2i = {b: i for i, b in enumerate(all_B)}
    nA, nB = len(all_A), len(all_B)

    # Identify multi-A target Bs in val
    val_b2a = defaultdict(set)
    for a, b in zip(fold_data["val"]["A"], fold_data["val"]["B"]):
        val_b2a[b].add(a)
    valid_val_mask = np.array([len(val_b2a[b]) >= 2 for b in fold_data["val"]["B"]], dtype=bool)
    val_idx = np.flatnonzero(valid_val_mask)

    y_tr = torch.tensor([a2i[a] for a in fold_data["train"]["A"]], dtype=torch.long)
    b_tr_idx = torch.tensor([b2i[b] for b in fold_data["train"]["B"]], dtype=torch.long)
    B_tr = F.one_hot(b_tr_idx, num_classes=nB).float()

    y_va = torch.tensor([a2i[fold_data["val"]["A"][i]] for i in val_idx], dtype=torch.long, device=device)
    b_va_list = [fold_data["val"]["B"][i] for i in val_idx]
    b_va_idx = torch.tensor([b2i[b] for b in b_va_list], dtype=torch.long)
    B_va = F.one_hot(b_va_idx, num_classes=nB).float().to(device)

    Z_tr_raw = fold_data["train"]["z"][phase].float()
    Z_va_raw = fold_data["val"]["z"][phase][val_idx].float()
    mu = Z_tr_raw.mean(dim=0, keepdim=True)
    sd = Z_tr_raw.std(dim=0, keepdim=True).clamp_min(1e-5)
    Z_tr = (Z_tr_raw - mu) / sd
    Z_va = ((Z_va_raw - mu) / sd).to(device)

    # Fit g(A | B) with tiny ridge so P(A | B) matches empirical conditional prior smoothly
    with torch.enable_grad():
        W_b, bias_b = _fit_linear_classifier_gpu(B_tr, y_tr, nA, l2_reg=1e-2, device=device)

    logits_b = B_va @ W_b.T + bias_b
    H_A_given_B = float(F.cross_entropy(logits_b, y_va).item() / math.log(2.0))
    acc_B = float((logits_b.argmax(dim=-1) == y_va).float().mean().item() * 100.0)

    # Fit g(A | B, z_op_t) over a small L2 grid on train -> pick best held-out CE (standard V-info infimum over V!)
    X_tr = torch.cat([B_tr, Z_tr], dim=-1)
    X_va = torch.cat([B_va, Z_va], dim=-1)
    best_H = float("inf")
    best_W, best_bias, best_reg = None, None, 10.0
    for reg in (1.0, 10.0, 100.0, 500.0):
        with torch.enable_grad():
            W_bz, bias_bz = _fit_linear_classifier_gpu(X_tr, y_tr, nA, l2_reg=reg, device=device)
        H_cur = float(F.cross_entropy(X_va @ W_bz.T + bias_bz, y_va).item() / math.log(2.0))
        if H_cur < best_H:
            best_H = H_cur
            best_W, best_bias, best_reg = W_bz, bias_bz, reg

    logits_bz = X_va @ best_W.T + best_bias
    H_A_given_BZ = best_H
    acc_BZ = float((logits_bz.argmax(dim=-1) == y_va).float().mean().item() * 100.0)
    I_V = H_A_given_B - H_A_given_BZ

    # Within-B permutation null distribution: shuffle z_op_t strictly among episodes sharing the exact same B!
    b_groups: Dict[str, np.ndarray] = {}
    for pos, b in enumerate(b_va_list):
        b_groups.setdefault(b, []).append(pos)
    b_group_arrs = [np.asarray(v, dtype=np.int64) for v in b_groups.values() if len(v) >= 2]

    rng = np.random.default_rng(seed)
    base_perm = np.arange(len(val_idx), dtype=np.int64)
    perm_I = np.empty(n_perm, dtype=np.float64)
    W_b_part = best_W[:, :nB]
    W_z_part = best_W[:, nB:]
    b_term = B_va @ W_b_part.T + best_bias
    z_term = Z_va @ W_z_part.T
    for k in range(n_perm):
        p_idx = base_perm.copy()
        for grp in b_group_arrs:
            p_idx[grp] = rng.permutation(grp)
        logits_p = b_term + z_term[torch.from_numpy(p_idx).to(device)]
        H_p = float(F.cross_entropy(logits_p, y_va).item() / math.log(2.0))
        perm_I[k] = H_A_given_B - H_p

    pval = float((np.sum(perm_I >= I_V) + 1) / (n_perm + 1))
    return {
        "n_val_multiB": int(len(val_idx)),
        "H_A_given_B_bits": round(H_A_given_B, 4),
        "H_A_given_BZ_bits": round(H_A_given_BZ, 4),
        "I_V_bits": round(I_V, 4),
        "perm_null_mean_bits": round(float(perm_I.mean()), 4),
        "perm_p": round(pval, 5),
        "acc_B_pct": round(acc_B, 2),
        "acc_BZ_pct": round(acc_BZ, 2),
        "best_l2_reg": float(best_reg),
    }


def _rbf_kernel(X: torch.Tensor) -> torch.Tensor:
    """RBF kernel with median heuristic bandwidth."""
    d2 = torch.cdist(X, X, p=2).square()
    tri = d2[torch.triu(torch.ones_like(d2, dtype=torch.bool), diagonal=1)]
    med = torch.median(tri).clamp_min(1e-6)
    return torch.exp(-d2 / (2.0 * med))


def _center_gram(K: torch.Tensor) -> torch.Tensor:
    row = K.mean(dim=1, keepdim=True)
    col = K.mean(dim=0, keepdim=True)
    return K - row - col + K.mean()


@torch.no_grad()
def compute_circe_hsic(
    fold_data: Dict[str, Dict[str, Any]],
    phase: str,
    device: torch.device,
    n_perm: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """CIRCE Conditional Independence (Pogodin et al., 2023):
    Fit KRR from target `B` to pre-grasp `phi(z_pick)` on `train`, take out-of-sample residuals
    `r_pick = phi(z_pick) - mu_hat(B)` on `val` (`B_multi`), and report empirical HSIC & normalized HSIC
    between `z_op_t` and `r_pick` with within-`B` permutation p-values.
    """
    all_B = sorted(set(fold_data["train"]["B"]) | set(fold_data["val"]["B"]))
    b2i = {b: i for i, b in enumerate(all_B)}
    nB = len(all_B)

    val_b2a = defaultdict(set)
    for a, b in zip(fold_data["val"]["A"], fold_data["val"]["B"]):
        val_b2a[b].add(a)
    val_idx = np.flatnonzero([len(val_b2a[b]) >= 2 for b in fold_data["val"]["B"]])

    # KRR from discrete B (one-hot Z_B) -> phi(z_pick) = L2-normalized z_pick
    B_tr = F.one_hot(torch.tensor([b2i[b] for b in fold_data["train"]["B"]], dtype=torch.long), num_classes=nB).double().to(device)
    Y_tr = F.normalize(fold_data["train"]["z"]["pick"].double().to(device), dim=-1, eps=1e-6)
    lam_krr = 1.0
    # Closed-form ridge solution: mu_B = (B^T B + lam I)^{-1} B^T Y
    gram_B = B_tr.T @ B_tr + lam_krr * torch.eye(nB, dtype=torch.float64, device=device)
    mu_B = torch.linalg.solve(gram_B, B_tr.T @ Y_tr)  # (nB, 1536)

    b_va_list = [fold_data["val"]["B"][i] for i in val_idx]
    b_va_idx = torch.tensor([b2i[b] for b in b_va_list], dtype=torch.long, device=device)
    Y_va = F.normalize(fold_data["val"]["z"]["pick"][val_idx].double().to(device), dim=-1, eps=1e-6)
    r_pick = Y_va - mu_B[b_va_idx]  # (N, 1536)

    X_va = F.normalize(fold_data["val"]["z"][phase][val_idx].double().to(device), dim=-1, eps=1e-6)
    N = X_va.shape[0]

    Kx = _center_gram(_rbf_kernel(X_va))
    Kr_rbf = _center_gram(_rbf_kernel(r_pick))
    Kr_lin = _center_gram(r_pick @ r_pick.T)

    hsic_rbf = float((Kx * Kr_rbf).sum().item() / (N * N))
    nhsic_rbf = float((Kx * Kr_rbf).sum().item() / math.sqrt(max(float((Kx * Kx).sum().item() * (Kr_rbf * Kr_rbf).sum().item()), 1e-18)))
    hsic_lin = float((Kx * Kr_lin).sum().item() / (N * N))
    nhsic_lin = float((Kx * Kr_lin).sum().item() / math.sqrt(max(float((Kx * Kx).sum().item() * (Kr_lin * Kr_lin).sum().item()), 1e-18)))

    # Within-B permutation test
    b_groups: Dict[str, List[int]] = defaultdict(list)
    for pos, b in enumerate(b_va_list):
        b_groups[b].append(pos)
    b_group_arrs = [np.asarray(v, dtype=np.int64) for v in b_groups.values() if len(v) >= 2]
    rng = np.random.default_rng(seed)
    base_perm = np.arange(N, dtype=np.int64)
    perm_hsic = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        p_idx = base_perm.copy()
        for grp in b_group_arrs:
            p_idx[grp] = rng.permutation(grp)
        pt = torch.from_numpy(p_idx).to(device)
        Kx_p = Kx[pt][:, pt]
        perm_hsic[k] = float((Kx_p * Kr_rbf).sum().item() / (N * N))
    pval = float((np.sum(perm_hsic >= hsic_rbf) + 1) / (n_perm + 1))

    return {
        "hsic_rbf": round(hsic_rbf, 6),
        "nhsic_rbf": round(nhsic_rbf, 4),
        "hsic_lin": round(hsic_lin, 6),
        "nhsic_lin": round(nhsic_lin, 4),
        "perm_null_hsic_rbf": round(float(perm_hsic.mean()), 6),
        "perm_p": round(pval, 5),
    }


def linear_cka(X: torch.Tensor, Y: torch.Tensor, device: Optional[torch.device] = None) -> float:
    """Exact Linear CKA (Kornblith et al., 2019), accelerated on GPU."""
    dev = device if device is not None else (torch.device("cuda:0") if torch.cuda.is_available() else X.device)
    Xc = X.to(device=dev, dtype=torch.float64)
    Yc = Y.to(device=dev, dtype=torch.float64)
    Xc = Xc - Xc.mean(dim=0, keepdim=True)
    Yc = Yc - Yc.mean(dim=0, keepdim=True)
    hsic_xy = (Xc.T @ Yc).square().sum().item()
    hsic_xx = (Xc.T @ Xc).square().sum().item()
    hsic_yy = (Yc.T @ Yc).square().sum().item()
    return float(hsic_xy / math.sqrt(max(hsic_xx * hsic_yy, 1e-18)))


def compute_cka_ratios(fold_data: Dict[str, Dict[str, Any]], seed: int = 42) -> Dict[str, float]:
    """Cross-Stage Linear CKA Ratio (Kornblith et al., 2019) on `val` (`B_multi`)."""
    va, vb = fold_data["val"]["A"], fold_data["val"]["B"]
    z_pick = fold_data["val"]["z"]["pick"]
    z_trans = fold_data["val"]["z"]["trans"]
    z_place = fold_data["val"]["z"]["place"]

    # Build deterministic cross-source same-B pairs `(i, j)` with `B_i == B_j` and `A_i != A_j`
    b_to_idxs = defaultdict(list)
    for i, b in enumerate(vb):
        b_to_idxs[b].append(i)
    pairs_i, pairs_j = [], []
    for b, idxs in sorted(b_to_idxs.items()):
        for ii in idxs:
            for jj in idxs:
                if ii < jj and va[ii] != va[jj]:
                    pairs_i.append(ii)
                    pairs_j.append(jj)
    rng = np.random.default_rng(seed)
    n_pairs = len(pairs_i)
    if n_pairs > 2500:
        sel = rng.choice(n_pairs, size=2500, replace=False)
        pairs_i = [pairs_i[k] for k in sel]
        pairs_j = [pairs_j[k] for k in sel]
    pi = torch.tensor(pairs_i, dtype=torch.long)
    pj = torch.tensor(pairs_j, dtype=torch.long)

    # Multi-B val indices for matched within-episode CKA
    multi_idx = torch.tensor(sorted(set(pairs_i) | set(pairs_j)), dtype=torch.long)

    cka_within_place = linear_cka(z_place[multi_idx], z_pick[multi_idx])
    cka_sameB_place = linear_cka(z_place[pi], z_place[pj])
    cka_within_trans = linear_cka(z_trans[multi_idx], z_pick[multi_idx])
    cka_sameB_trans = linear_cka(z_trans[pi], z_trans[pj])

    return {
        "n_sameB_diffA_pairs": int(len(pairs_i)),
        "cka_within_place_pick": round(cka_within_place, 4),
        "cka_sameB_place": round(cka_sameB_place, 4),
        "cka_ratio_place_sameB_over_within": round(cka_sameB_place / max(cka_within_place, 1e-6), 4),
        "cka_ratio_place_within_over_sameB": round(cka_within_place / max(cka_sameB_place, 1e-6), 4),
        "cka_within_trans_pick": round(cka_within_trans, 4),
        "cka_sameB_trans": round(cka_sameB_trans, 4),
        "cka_ratio_trans_sameB_over_within": round(cka_sameB_trans / max(cka_within_trans, 1e-6), 4),
    }


@torch.no_grad()
def compute_prefix_swap_drift(
    enc: WholeVidBehaviorEncoder,
    eps: List[Dict[str, Any]],
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    fold_data: Dict[str, Dict[str, Any]],
    device: torch.device,
    n_pairs: int = 200,
    seed: int = 42,
) -> Dict[str, float]:
    """Counterfactual Prefix-Swap Drift (Chuang et al., 2022):
      (a) Synthetic Frame-Splice Prefix-Swap at grasp completion (`t_grasp = 0.40 * T`):
          replaces pre-grasp frames `[0 : t_grasp]` of `(A1->B)` with `(A2->B)` and measures
          post-grasp L2 drift at the grasp-completion boundary clip AND strictly post-grasp clips.
      (b) Natural Cross-Prefix Post-Grasp Drift: compares real post-grasp `z_op_t` of `(A1->B)` vs `(A2->B)`
          (same target `B`, different prefix `A`) normalized by random cross-`B` distance.
    """
    enc.eval()
    val_eps = fold_data["val"]["ep_indices"]
    va, vb = fold_data["val"]["A"], fold_data["val"]["B"]
    b_to_pos = defaultdict(list)
    for pos, b in enumerate(vb):
        b_to_pos[b].append(pos)

    sameB_pairs = []
    for b, plist in sorted(b_to_pos.items()):
        for i in plist:
            for j in plist:
                if i < j and va[i] != va[j]:
                    sameB_pairs.append((i, j))
    rng = np.random.default_rng(seed)
    sel_idx = rng.choice(len(sameB_pairs), size=min(n_pairs, len(sameB_pairs)), replace=False)
    sel_pairs = [sameB_pairs[k] for k in sel_idx]

    clip_offs = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)
    boundary_l2, boundary_rel = [], []
    post_l2, post_rel = [], []

    for pos1, pos2 in sel_pairs:
        ei1, ei2 = val_eps[pos1], val_eps[pos2]
        T1, off1 = int(el[ei1]), int(fo[ei1])
        T2, off2 = int(el[ei2]), int(fo[ei2])
        f1 = np.array(ff[off1 : off1 + T1], dtype=np.float32)  # (T1, 2, 768)
        f2 = np.array(ff[off2 : off2 + T2], dtype=np.float32)  # (T2, 2, 768)

        t_swap1 = max(LOCAL_WINDOW_LEN, int(round(0.40 * T1)))
        t_swap2 = max(1, int(round(0.40 * T2)))
        # Resample ep2's pre-grasp frames `[0:t_swap2]` to length `t_swap1`
        src_idx = np.clip(np.round(np.linspace(0, t_swap2 - 1, t_swap1)).astype(np.int64), 0, T2 - 1)
        f_cf = f1.copy()
        f_cf[:t_swap1] = f2[src_idx]

        sts = np.arange(0, T1, BEHAVIOR_STRIDE, dtype=np.int64)
        fr = sts[:, None] + clip_offs[None, :]
        pad = fr >= T1
        fr_s = np.minimum(fr, T1 - 1)

        c_orig = f1[fr_s]
        c_orig[pad] = 0.0
        c_cf = f_cf[fr_s]
        c_cf[pad] = 0.0

        pair_clips = torch.from_numpy(np.concatenate([c_orig, c_cf], axis=0)).to(device)
        pair_pads = torch.from_numpy(np.concatenate([pad, pad], axis=0)).to(device)
        M = len(sts)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_loc = enc.encode_local(pair_clips, clip_pad_mask=pair_pads).reshape(2, M, 4, EMBED_DIM)
            b_traj = enc.apply_traj_and_post(b_loc).float()
        z_orig = b_traj[0, :, :, :OP_DIM].reshape(M, -1)
        z_cf = b_traj[1, :, :, :OP_DIM].reshape(M, -1)

        # Clip straddling grasp completion (`sts <= t_swap1 < sts + 16`)
        b_mask = (sts < t_swap1) & ((sts + LOCAL_WINDOW_LEN) > t_swap1)
        if b_mask.any():
            bi = int(np.flatnonzero(b_mask)[-1])
            d_b = float((z_cf[bi] - z_orig[bi]).norm().item())
            n_b = float(z_orig[bi].norm().clamp_min(1e-6).item())
            boundary_l2.append(d_b)
            boundary_rel.append(d_b / n_b)

        # All post-grasp clips (`sts >= t_swap1 - 8`)
        p_mask = sts >= (t_swap1 - BEHAVIOR_STRIDE // 2)
        if p_mask.any():
            diffs = (z_cf[p_mask] - z_orig[p_mask]).norm(dim=-1)
            norms = z_orig[p_mask].norm(dim=-1).clamp_min(1e-6)
            post_l2.append(float(diffs.mean().item()))
            post_rel.append(float((diffs / norms).mean().item()))

    # Natural cross-prefix post-grasp drift (`A1->B` vs `A2->B`) normalized by random cross-B distance
    pi = torch.tensor([p[0] for p in sel_pairs], dtype=torch.long)
    pj = torch.tensor([p[1] for p in sel_pairs], dtype=torch.long)
    # Random diff-B pairs of same count
    diffB_i, diffB_j = [], []
    N_val = len(val_eps)
    while len(diffB_i) < len(sel_pairs):
        a_i = int(rng.integers(0, N_val))
        b_i = int(rng.integers(0, N_val))
        if vb[a_i] != vb[b_i] and va[a_i] != va[b_i]:
            diffB_i.append(a_i)
            diffB_j.append(b_i)
    di = torch.tensor(diffB_i, dtype=torch.long)
    dj = torch.tensor(diffB_j, dtype=torch.long)

    res: Dict[str, float] = {
        "n_pairs": int(len(sel_pairs)),
        "splice_boundary_l2": round(float(np.mean(boundary_l2)) if boundary_l2 else 0.0, 4),
        "splice_boundary_rel_l2": round(float(np.mean(boundary_rel)) if boundary_rel else 0.0, 4),
        "splice_postgrasp_l2": round(float(np.mean(post_l2)) if post_l2 else 0.0, 4),
        "splice_postgrasp_rel_l2": round(float(np.mean(post_rel)) if post_rel else 0.0, 4),
    }
    for pn in ("trans", "place"):
        z_raw = fold_data["val"]["z"][pn]
        z_n = F.normalize(z_raw, dim=-1, eps=1e-6)
        same_raw = float((z_raw[pi] - z_raw[pj]).norm(dim=-1).mean().item())
        same_unit = float((z_n[pi] - z_n[pj]).norm(dim=-1).mean().item())
        diff_unit = float((z_n[di] - z_n[dj]).norm(dim=-1).mean().item())
        res[f"real_sameB_{pn}_l2"] = round(same_raw, 4)
        res[f"real_sameB_{pn}_unit_l2"] = round(same_unit, 4)
        res[f"real_sameB_over_diffB_{pn}"] = round(same_unit / max(diff_unit, 1e-6), 4)
    return res


def fit_stratified_oblique_leace(
    fold_data: Dict[str, Dict[str, Any]],
    phases: Tuple[str, ...] = ("trans", "place"),
    ridge: float = 1e-4,
    sv_tol: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Closed-form oblique LEACE projection (Belrose et al., 2023) fitted on SEEN `train` episodes,
    stratified by `(target B, phase)` so ONLY within-`B` linear predictability of source `A` is erased,
    preserving target `B` and phase-progress subspaces.
    """
    A_tr = fold_data["train"]["A"]
    B_tr = fold_data["train"]["B"]
    all_A = sorted(set(A_tr))
    a2i = {a: i for i, a in enumerate(all_A)}
    K_A = len(all_A)

    X_list, Xc_list, Zc_list = [], [], []
    for pn in phases:
        X_p = fold_data["train"]["z"][pn].double()  # (N, 1536)
        Z_p = F.one_hot(torch.tensor([a2i[a] for a in A_tr], dtype=torch.long), num_classes=K_A).double()
        # Group by target B within this phase
        b_groups = defaultdict(list)
        for i, b in enumerate(B_tr):
            b_groups[b].append(i)
        for b, idxs in b_groups.items():
            # Only strata with >=2 distinct A values carry within-B source-A variance
            if len({A_tr[i] for i in idxs}) < 2:
                continue
            ii = torch.tensor(idxs, dtype=torch.long)
            xb = X_p[ii]
            zb = Z_p[ii]
            X_list.append(xb)
            Xc_list.append(xb - xb.mean(dim=0, keepdim=True))
            Zc_list.append(zb - zb.mean(dim=0, keepdim=True))

    dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    X_all = torch.cat(X_list, dim=0).to(dev)
    Xc_strat = torch.cat(Xc_list, dim=0).to(dev)
    Zc_strat = torch.cat(Zc_list, dim=0).to(dev)
    N, D = X_all.shape

    mu_X = X_all.mean(dim=0)
    X_glob_c = X_all - mu_X.unsqueeze(0)
    Sigma_XX = (X_glob_c.T @ X_glob_c) / float(max(N - 1, 1))
    Sigma_XX = 0.5 * (Sigma_XX + Sigma_XX.T)
    tr_scale = float(torch.trace(Sigma_XX).item() / D)
    Sigma_XX_reg = Sigma_XX + (ridge * max(tr_scale, 1e-6)) * torch.eye(D, dtype=torch.float64, device=dev)

    # Stratified within-(B, phase) cross-covariance Cov(X, A | B, phase)
    Sigma_XZ = (Xc_strat.T @ Zc_strat) / float(max(N - 1, 1))  # (D, K_A)

    # Whitening W = Sigma_XX^{-1/2}, W_inv = Sigma_XX^{+1/2}
    evals, evecs = torch.linalg.eigh(Sigma_XX_reg)
    evals = evals.clamp_min(1e-10)
    W = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.T
    W_inv = (evecs * evals.sqrt().unsqueeze(0)) @ evecs.T

    # Orthogonal projector onto col(W Sigma_XZ)
    M_mat = W @ Sigma_XZ  # (D, K_A)
    U, S_vals, _ = torch.linalg.svd(M_mat, full_matrices=False)
    keep = S_vals > (sv_tol * S_vals[0].clamp_min(1e-12))
    r = int(keep.sum().item())
    U_r = U[:, keep]  # (D, r)
    P_orth = U_r @ U_r.T
    # Oblique LEACE projection: P_leace = I - W^+ P_orth W
    P_leace = torch.eye(D, dtype=torch.float64, device=dev) - (W_inv @ P_orth @ W)

    # Verify erasure: ||Cov(P_leace X, A | B, phase)||_F / ||Cov(X, A | B, phase)||_F
    orig_cov_norm = float(Sigma_XZ.norm().item())
    erased_cov_norm = float((P_leace @ Sigma_XZ).norm().item())
    stats = {
        "n_train_samples": int(N),
        "erased_rank": r,
        "num_A_classes": K_A,
        "orig_strat_cov_fro": round(orig_cov_norm, 6),
        "erased_strat_cov_fro": round(erased_cov_norm, 8),
        "erasure_ratio": round(erased_cov_norm / max(orig_cov_norm, 1e-12), 8),
        "ridge": float(ridge),
        "phases": list(phases),
    }
    return P_leace.float().cpu(), mu_X.float().cpu(), stats


def export_leace_checkpoint(base_ckpt: Path, out_ckpt: Path, P: torch.Tensor, mu: torch.Tensor, stats: Dict[str, Any]) -> Path:
    pl = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    new_pl = dict(pl)
    new_pl["stage"] = f"{pl.get('stage', base_ckpt.parent.name)}_leace"
    new_pl["leace"] = {"P": P.cpu(), "mu": mu.cpu(), "stats": stats}
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(new_pl, out_ckpt)
    return out_ckpt


def audit_single_encoder(
    name: str,
    ckpt_path: Path,
    eps: List[Dict[str, Any]],
    ff: np.ndarray,
    fo: np.ndarray,
    el: np.ndarray,
    device: torch.device,
    n_perm: int = 500,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    t0 = time.monotonic()
    enc = load_wholevid_encoder(ckpt_path, device=device)
    fold_data = encode_combo_folds(enc, eps, ff, fo, el, device)
    xray = compute_xray_metrics(fold_data)
    vinfo_trans = compute_conditional_v_info(fold_data, "trans", device, n_perm=n_perm)
    vinfo_place = compute_conditional_v_info(fold_data, "place", device, n_perm=n_perm)
    circe_trans = compute_circe_hsic(fold_data, "trans", device, n_perm=n_perm)
    circe_place = compute_circe_hsic(fold_data, "place", device, n_perm=n_perm)
    cka = compute_cka_ratios(fold_data)
    drift = compute_prefix_swap_drift(enc, eps, ff, fo, el, fold_data, device)
    res = {
        "name": name,
        "ckpt": str(ckpt_path.resolve()),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "xray": xray,
        "vinfo_trans": vinfo_trans,
        "vinfo_place": vinfo_place,
        "circe_trans": circe_trans,
        "circe_place": circe_place,
        "cka": cka,
        "prefix_swap_drift": drift,
    }
    print(
        f"[Audit:{name:<24}] XRay(T->B@1={xray['trans_b_at1']:4.1f}% A_lk={xray['trans_a_leak']:4.1f}% "
        f"P->B@1={xray['place_b_at1']:4.1f}% eRk={xray['erank_pooled']:5.1f}) | "
        f"VInfo(T={vinfo_trans['I_V_bits']:.3f}b p={vinfo_trans['perm_p']:.3f}, "
        f"P={vinfo_place['I_V_bits']:.3f}b p={vinfo_place['perm_p']:.3f}) | "
        f"CIRCE(T={circe_trans['nhsic_rbf']:.4f}, P={circe_place['nhsic_rbf']:.4f}) | "
        f"CKA(in={cka['cka_within_place_pick']:.3f}, sB={cka['cka_sameB_place']:.3f}, rat={cka['cka_ratio_place_sameB_over_within']:.2f}) | "
        f"Drift(bnd={drift['splice_boundary_rel_l2']:.3f}, realT={drift['real_sameB_over_diffB_trans']:.3f}) ({res['elapsed_sec']}s)",
        flush=True,
    )
    return res, fold_data


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", default=None, help="Optional list of `name=ckpt_path` pairs to audit.")
    p.add_argument("--fit-leace", action="store_true", help="Fit & export oblique LEACE wrappers for NoReuse-v2 and RelReuse-v3.")
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--output-json", type=Path, default=E43_AUDIT_DIR / "phase0_leakage_audit.json")
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    ff = np.load(E30_COMBO_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    fo = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy")
    el = np.load(E30_COMBO_CACHE_DIR / "ep_lengths.npy")

    if args.models:
        model_specs: List[Tuple[str, Path]] = []
        for item in args.models:
            nm, cp = item.split("=", 1)
            model_specs.append((nm, Path(cp)))
    else:
        model_specs = [
            ("E34-D", BASE_ENCODER_CKPTS["e34_d"]),
            ("Rel-Reuse-v2", BASE_ENCODER_CKPTS["rel_reuse_v2"]),
            ("WholeVid-NoReuse-v2", BASE_ENCODER_CKPTS["wholevid_noreuse_v2_w6"]),
            ("WholeVid-RelReuse-v1", BASE_ENCODER_CKPTS["wholevid_relreuse_v1"]),
            ("WholeVid-RelReuse-v3", BASE_ENCODER_CKPTS["wholevid_relreuse_v3"]),
        ]

    results: Dict[str, Any] = {}
    cached_folds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name, ckpt in model_specs:
        res, fdata = audit_single_encoder(name, ckpt, eps, ff, el=el, fo=fo, device=device, n_perm=args.n_perm)
        results[name] = res
        if name in ("WholeVid-NoReuse-v2", "WholeVid-RelReuse-v3"):
            cached_folds[name] = fdata

    if args.fit_leace:
        leace_targets = [
            ("WholeVid-NoReuse-v2", "NoReuse-v2+LEACE", BASE_ENCODER_CKPTS["wholevid_noreuse_v2_w6"], E43_ENCODERS_DIR / "leace_noreuse_v2" / "last_ema.pt"),
            ("WholeVid-RelReuse-v3", "RelReuse-v3+LEACE", BASE_ENCODER_CKPTS["wholevid_relreuse_v3"], E43_ENCODERS_DIR / "leace_relreuse_v3" / "last_ema.pt"),
        ]
        for base_name, leace_name, base_ckpt, out_ckpt in leace_targets:
            if base_name not in cached_folds:
                _, cached_folds[base_name] = audit_single_encoder(base_name, base_ckpt, eps, ff, fo, el, device, n_perm=args.n_perm)
            P, mu, lstats = fit_stratified_oblique_leace(cached_folds[base_name], phases=("trans", "place"))
            export_leace_checkpoint(base_ckpt, out_ckpt, P, mu, lstats)
            print(f"[LEACE Export] {leace_name} -> {out_ckpt} | {lstats}", flush=True)
            res_l, _ = audit_single_encoder(leace_name, out_ckpt, eps, ff, fo, el, device, n_perm=args.n_perm)
            res_l["leace_fit_stats"] = lstats
            results[leace_name] = res_l

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(results, args.output_json)
    print(f"[E43 Audit DONE] Saved {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
