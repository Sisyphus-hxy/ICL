#!/usr/bin/env python3
"""Experiment A — DROID Cross-View Relation Consistency (Δz_L ≈ Δz_R).

Tests whether synchronized Left and Right external cameras on held-out DROID validation
episodes produce aligned behavior-change vectors across non-overlapping 16-frame windows:
    Δz_L = z_L(W_2) - z_L(W_1)  ≈  Δz_R = z_R(W_2) - z_R(W_1)

Strict Zero-Shared-Camera Protocol:
  - Primary: `masked_wrist` (camera-1 / wrist tokens strictly masked in Transformer
    `src_key_padding_mask` for BOTH local_encoder AND anchor_encoder Static-Twin!)
  - Robustness zero-shared controls: `dup_ext` ((L,L) vs (R,R)), `zero_wrist` ((L,0) vs (R,0))
  - Non-strict shortcut reference: `shared_wrist` ((L,W) vs (R,W)) — clearly marked reference only
  - Zero-learning baseline: `raw_clip_ext_only`

Evaluates BOTH:
  1. Delta Alignment (Delta Cosine, Random-Pair Control, Margin, Centered Delta Cosine,
     Pairwise Win Rate, Dim Sign Agreement, Magnitude Spearman, Delta Retrieval R@1/R@5/MRR,
     OU Mean-Reversion cos(Δz, -z_1), and High-vs-Low Motion stratification) for gap=16 & gap=32.
  2. Within-Episode Cross-View Analogy Retrieval (same-episode, same-camera candidate pool of
     M=6 non-overlapping windows, removing ALL scene/episode identity shortcuts!):
     compares `cos_knn_R1`, `analogy_add` (z_R1 + Δz_L), `analogy_3cosadd`, `shuffled_delta`,
     and `direct_L2` on BOTH consecutive (W1->W2) and non-adjacent (W1->W3) transitions!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37 import E37_DROID_CACHE_DIR, E37_MANIFEST_DIR, OP_DIM, Z_OP_DIM
from e37.data import _gather_windows_from_mm, _open_feat_memmap
from e37_metric_calibration.audit_eval import _encode_single_cam_masked_wrist
from e38.edge_audit_e38 import load_e38_model

from e39.analogy_audit import (
    EXP_A_DIR,
    LOCAL_WINDOW_LEN,
    MODEL_SPECS,
    STATIC_ALPHA,
    ensure_dirs,
)

EXP_A_SEED = 39100


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 39101) -> Dict[str, float]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = v[idx].mean(axis=1)
    return {
        "mean": round(float(v.mean()), 5),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
    }


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / max(denom, 1e-12))


def _make_static_np(arr: np.ndarray, pad: np.ndarray) -> np.ndarray:
    st = np.broadcast_to(arr[:, :1, :, :], arr.shape).copy()
    if pad.any():
        st[pad] = 0.0
    return st


@torch.inference_mode()
def _encode_clips(
    enc: torch.nn.Module,
    arr: np.ndarray,
    pad: np.ndarray,
    mode: str,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Encode clips under strict zero-shared-camera or reference modes."""
    if mode == "masked_wrist":
        return _encode_single_cam_masked_wrist(enc, arr, pad, device)

    if mode == "dup_ext":
        x_in = arr.copy()
        x_in[:, :, 1, :] = arr[:, :, 0, :]
    elif mode == "zero_wrist":
        x_in = arr.copy()
        x_in[:, :, 1, :] = 0.0
    elif mode == "shared_wrist":
        x_in = arr
    else:
        raise ValueError(f"Unknown camera mode: {mode}")

    outs = []
    for s in range(0, len(x_in), batch_size):
        e = min(s + batch_size, len(x_in))
        x = torch.from_numpy(x_in[s:e]).to(device=device, dtype=torch.float32)
        p = torch.from_numpy(pad[s:e]).to(device=device, dtype=torch.bool)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b = enc(x, clip_pad_mask=p)
        outs.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
    return torch.cat(outs, dim=0)


def _eval_delta_alignment(
    z_l1: torch.Tensor,
    z_l2: torch.Tensor,
    z_r1: torch.Tensor,
    z_r2: torch.Tensor,
    motion_mag: np.ndarray,
    seed: int = 39110,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Comprehensive evaluation of Δz_L ≈ Δz_R across N synchronized episodes."""
    N = z_l1.shape[0]
    dev = z_l1.device
    ar = torch.arange(N, device=dev)

    dl = (z_l2 - z_l1).float()
    dr = (z_r2 - z_r1).float()

    # Raw (uncentered) delta cosine matrix (N, N)
    dlu = F.normalize(dl, dim=-1, eps=1e-6)
    dru = F.normalize(dr, dim=-1, eps=1e-6)
    sim = dlu @ dru.T
    diag = torch.diag(sim)
    off_mean_per_q = (sim.sum(dim=1) - diag) / float(N - 1)
    margin_per_q = diag - off_mean_per_q

    # Centered delta cosine (removes any global temporal drift!)
    dlc = F.normalize(dl - dl.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    drc = F.normalize(dr - dr.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    sim_c = dlc @ drc.T
    diag_c = torch.diag(sim_c)
    off_c = (sim_c.sum(dim=1) - diag_c) / float(N - 1)

    # Unit-normalized delta: (z2/||z2|| - z1/||z1||)
    dl_unit = F.normalize(F.normalize(z_l2.float(), dim=-1, eps=1e-6) - F.normalize(z_l1.float(), dim=-1, eps=1e-6), dim=-1, eps=1e-6)
    dr_unit = F.normalize(F.normalize(z_r2.float(), dim=-1, eps=1e-6) - F.normalize(z_r1.float(), dim=-1, eps=1e-6), dim=-1, eps=1e-6)
    unit_diag = (dl_unit * dr_unit).sum(dim=-1)

    # Pairwise win rate: fraction of j != i with sim[i, i] > sim[i, j]
    win_per_q = ((sim < diag[:, None]).float().sum(dim=1)) / float(N - 1)

    # Retrieval R@1, R@5, MRR, Median Rank of matching Δz_R^{(i)} given Δz_L^{(i)}
    ranks = (sim > diag[:, None]).sum(dim=1).float() + 1.0
    r1_vec = (sim.argmax(dim=1) == ar).float().cpu().numpy() * 100.0
    r5_vec = (torch.topk(sim, 5, dim=1).indices == ar[:, None]).any(dim=1).float().cpu().numpy() * 100.0
    mrr_vec = (1.0 / ranks).cpu().numpy()

    # Centered retrieval
    ranks_c = (sim_c > diag_c[:, None]).sum(dim=1).float() + 1.0
    r1_c_vec = (sim_c.argmax(dim=1) == ar).float().cpu().numpy() * 100.0
    mrr_c_vec = (1.0 / ranks_c).cpu().numpy()

    # State-to-state retrieval baseline (z_L(W_1) -> z_R(W_1))
    zl1u = F.normalize(z_l1.float(), dim=-1, eps=1e-6)
    zr1u = F.normalize(z_r1.float(), dim=-1, eps=1e-6)
    sim_st = zl1u @ zr1u.T
    diag_st = torch.diag(sim_st)
    ranks_st = (sim_st > diag_st[:, None]).sum(dim=1).float() + 1.0
    st_r1_vec = (sim_st.argmax(dim=1) == ar).float().cpu().numpy() * 100.0
    st_mrr_vec = (1.0 / ranks_st).cpu().numpy()

    # Dimension-wise sign agreement: same episode vs shifted random episode
    s_l = torch.sign(dl)
    s_r = torch.sign(dr)
    sign_same = (s_l == s_r).float().mean(dim=-1).cpu().numpy() * 100.0
    perm = torch.roll(ar, shifts=17)
    sign_rand = (s_l == s_r[perm]).float().mean(dim=-1).cpu().numpy() * 100.0

    # Magnitude agreement & relative delta norm ||Δz|| / ||z_1||
    norm_dl = dl.norm(dim=-1).cpu().numpy()
    norm_dr = dr.norm(dim=-1).cpu().numpy()
    rel_norm_l = (dl.norm(dim=-1) / z_l1.float().norm(dim=-1).clamp_min(1e-6)).cpu().numpy()
    rel_norm_r = (dr.norm(dim=-1) / z_r1.float().norm(dim=-1).clamp_min(1e-6)).cpu().numpy()
    mag_spearman = _spearman_1d(norm_dl, norm_dr)
    mag_pearson = float(np.corrcoef(norm_dl, norm_dr)[0, 1])

    # OU Mean-Reversion check: cos(Δz, -z_1)
    ou_l = (dlu * (-zl1u)).sum(dim=-1).cpu().numpy()
    ou_r = (dru * (-zr1u)).sum(dim=-1).cpu().numpy()

    diag_np = diag.cpu().numpy()
    off_np = off_mean_per_q.cpu().numpy()
    margin_np = margin_per_q.cpu().numpy()
    diag_c_np = diag_c.cpu().numpy()

    # Motion magnitude stratification (Top 25% vs Bottom 25% visual change)
    q25, q75 = np.percentile(motion_mag, [25, 75])
    hi_m = motion_mag >= q75
    lo_m = motion_mag <= q25

    stats = {
        "n_episodes": int(N),
        "delta_cos_same": _bootstrap_ci(diag_np, seed=seed),
        "delta_cos_rand": _bootstrap_ci(off_np, seed=seed + 1),
        "delta_cos_margin": _bootstrap_ci(margin_np, seed=seed + 2),
        "delta_cos_centered_same": _bootstrap_ci(diag_c_np, seed=seed + 3),
        "delta_cos_centered_margin": _bootstrap_ci((diag_c - off_c).cpu().numpy(), seed=seed + 4),
        "unit_delta_cos_same": _bootstrap_ci(unit_diag.cpu().numpy(), seed=seed + 5),
        "pairwise_win_rate_pct": _bootstrap_ci(win_per_q.cpu().numpy() * 100.0, seed=seed + 6),
        "sign_agree_same_pct": _bootstrap_ci(sign_same, seed=seed + 7),
        "sign_agree_rand_pct": _bootstrap_ci(sign_rand, seed=seed + 8),
        "sign_agree_margin_pct": _bootstrap_ci(sign_same - sign_rand, seed=seed + 9),
        "delta_ret_r1_pct": _bootstrap_ci(r1_vec, seed=seed + 10),
        "delta_ret_r5_pct": _bootstrap_ci(r5_vec, seed=seed + 11),
        "delta_ret_mrr": _bootstrap_ci(mrr_vec, seed=seed + 12),
        "delta_ret_median_rank": round(float(torch.median(ranks).item()), 1),
        "delta_ret_centered_r1_pct": _bootstrap_ci(r1_c_vec, seed=seed + 13),
        "delta_ret_centered_mrr": _bootstrap_ci(mrr_c_vec, seed=seed + 14),
        "state_ret_r1_pct": _bootstrap_ci(st_r1_vec, seed=seed + 15),
        "state_ret_mrr": _bootstrap_ci(st_mrr_vec, seed=seed + 16),
        "state_cos_same_mean": round(float(diag_st.mean().item()), 5),
        "mag_spearman": round(mag_spearman, 4),
        "mag_pearson": round(mag_pearson, 4),
        "rel_delta_norm_mean": round(float(0.5 * (rel_norm_l.mean() + rel_norm_r.mean())), 4),
        "ou_mean_reversion_cos": round(float(0.5 * (ou_l.mean() + ou_r.mean())), 4),
        "high_motion_q75_delta_cos": round(float(diag_np[hi_m].mean()), 5),
        "low_motion_q25_delta_cos": round(float(diag_np[lo_m].mean()), 5),
        "high_motion_q75_r1_pct": round(float(r1_vec[hi_m].mean()), 2),
        "low_motion_q25_r1_pct": round(float(r1_vec[lo_m].mean()), 2),
    }
    return stats, diag_np


def _eval_within_episode_cross_view_analogy(
    Z_l_seq: torch.Tensor,  # (N, M, D)
    Z_r_seq: torch.Tensor,  # (N, M, D)
    seed: int = 39150,
) -> Dict[str, Any]:
    """Within-episode, same-camera cross-view analogy retrieval!

    For each episode i with M=6 non-overlapping chronological windows W_0..W_5:
      Query origin = W_1 (index 1).
      Candidate pool in Right view = {W_0, W_2, W_3, W_4, W_5} (5 windows, ALL same episode & same camera!).
      Two transition targets tested:
        1. `adjacent_W1_to_W2`: target = W_2 (notice W_0 is EQUIDISTANT in time from W_1: -16 vs +16!)
        2. `nonadj_W1_to_W3`:   target = W_3 (W_0 and W_2 are temporally CLOSER to W_1 than W_3 is!)
      Compares:
        - `cos_knn_R1`:       cos(z_R(W_1), z_R(c))
        - `analogy_add`:      cos(z_R(W_1) + (z_L(W_t) - z_L(W_1)), z_R(c))
        - `analogy_3cosadd`:  cos(u_R(W_1) + u_L(W_t) - u_L(W_1), u_R(c))
        - `shuffled_delta`:   cos(z_R(W_1) + (z_L(W_t') - z_L(W_1')), z_R(c))  [random other episode]
        - `direct_Lt`:        cos(z_L(W_t), z_R(c))
    """
    N, M, D = Z_l_seq.shape
    assert M >= 6
    dev = Z_l_seq.device
    cand_indices = [0, 2, 3, 4, 5]  # exclude origin W_1
    Z_r_pool = Z_r_seq[:, cand_indices, :].float()  # (N, 5, D)
    U_r_pool = F.normalize(Z_r_pool, dim=-1, eps=1e-6)

    perm = torch.roll(torch.arange(N, device=dev), shifts=37)
    out: Dict[str, Any] = {"n_episodes": int(N), "pool_size": len(cand_indices)}

    for tname, tgt_w, tgt_pos_in_pool in (("adjacent_W1_to_W2", 2, 1), ("nonadj_W1_to_W3", 3, 2)):
        zr1 = Z_r_seq[:, 1, :].float()
        zl1 = Z_l_seq[:, 1, :].float()
        zlt = Z_l_seq[:, tgt_w, :].float()
        dl = zlt - zl1
        dl_shuf = dl[perm]

        ur1 = F.normalize(zr1, dim=-1, eps=1e-6)
        ul1 = F.normalize(zl1, dim=-1, eps=1e-6)
        ult = F.normalize(zlt, dim=-1, eps=1e-6)

        queries = {
            "cos_knn_R1": zr1,
            "analogy_add": zr1 + dl,
            "analogy_3cosadd": ur1 + ult - ul1,
            "shuffled_delta": zr1 + dl_shuf,
            "direct_Lt": zlt,
        }
        res_t: Dict[str, Any] = {}
        for qname, qv in queries.items():
            qu = F.normalize(qv, dim=-1, eps=1e-6)
            scores = torch.einsum("nd,nkd->nk", qu, U_r_pool)  # (N, 5)
            tgt_s = scores[:, tgt_pos_in_pool]
            ranks = (scores > tgt_s[:, None]).sum(dim=1).float() + 1.0
            r1 = (scores.argmax(dim=1) == tgt_pos_in_pool).float().cpu().numpy() * 100.0
            mrr = (1.0 / ranks).cpu().numpy()
            # Specifically for W1->W2: symmetric time control W_2 (+16) vs W_0 (-16)
            win_vs_past = (scores[:, 1] > scores[:, 0]).float().cpu().numpy() * 100.0
            res_t[qname] = {
                "r1_pct": _bootstrap_ci(r1, seed=seed),
                "mrr": _bootstrap_ci(mrr, seed=seed + 1),
                "beat_past_W0_pct": _bootstrap_ci(win_vs_past, seed=seed + 2),
            }
        # Paired bootstrap gain of analogy_add over cos_knn_R1 and shuffled_delta
        s_an = torch.einsum("nd,nkd->nk", F.normalize(queries["analogy_add"], dim=-1, eps=1e-6), U_r_pool)
        s_kn = torch.einsum("nd,nkd->nk", F.normalize(queries["cos_knn_R1"], dim=-1, eps=1e-6), U_r_pool)
        s_sh = torch.einsum("nd,nkd->nk", F.normalize(queries["shuffled_delta"], dim=-1, eps=1e-6), U_r_pool)
        r1_an = (s_an.argmax(dim=1) == tgt_pos_in_pool).float().cpu().numpy() * 100.0
        r1_kn = (s_kn.argmax(dim=1) == tgt_pos_in_pool).float().cpu().numpy() * 100.0
        r1_sh = (s_sh.argmax(dim=1) == tgt_pos_in_pool).float().cpu().numpy() * 100.0
        res_t["gain_analogy_minus_knn_r1_pct"] = _bootstrap_ci(r1_an - r1_kn, seed=seed + 20)
        res_t["gain_analogy_minus_shuf_r1_pct"] = _bootstrap_ci(r1_an - r1_sh, seed=seed + 21)
        out[tname] = res_t
    return out


def run_exp_a_for_model(model_key: str, device: torch.device, n_eps: int = 1000) -> Dict[str, Any]:
    t0 = time.monotonic()
    ensure_dirs()
    spec = MODEL_SPECS[model_key]
    ckpt_path = Path(str(spec["ckpt"]))
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    fm, pl = load_e38_model(ckpt_path, str(spec["e38_variant"]), device)

    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    d_va = splits["droid_val_eps"]
    va_mm = _open_feat_memmap(E37_DROID_CACHE_DIR / "val_feats.raw")
    va_off = np.load(E37_DROID_CACHE_DIR / "val_offsets.npy", allow_pickle=False).astype(np.int64)
    va_len = np.load(E37_DROID_CACHE_DIR / "val_lengths.npy", allow_pickle=False).astype(np.int64)

    # Filter episodes with length >= 96 (6 non-overlapping 16-frame windows = 96 frames!)
    elig = [i for i, e in enumerate(d_va) if int(va_len[int(e["local_ep_idx"])]) >= 6 * LOCAL_WINDOW_LEN]
    rng = np.random.default_rng(EXP_A_SEED)
    k = min(int(n_eps), len(elig))
    chosen_idx = np.sort(rng.choice(elig, size=k, replace=False))
    loc_ep = np.array([int(d_va[i]["local_ep_idx"]) for i in chosen_idx], dtype=np.int64)
    ep_names = [str(d_va[i].get("id", d_va[i].get("ep_id", f"droid_val_{i}"))) for i in chosen_idx]
    lens = va_len[loc_ep]

    # Sample M=6 consecutive non-overlapping 16-frame windows W_0..W_5 starting at base_t
    # so W_1 -> W_2 is consecutive (gap=16), W_1 -> W_3 is gap=32, W_0 is symmetric past (-16)
    M = 6
    base_t = np.array(
        [int(rng.integers(0, max(1, int(L) - M * LOCAL_WINDOW_LEN + 1))) for L in lens],
        dtype=np.int64,
    )
    cam_l = np.tile(np.array([[0, 2]], dtype=np.int64), (k, 1))
    cam_r = np.tile(np.array([[1, 2]], dtype=np.int64), (k, 1))

    cl_list, pl_list, cr_list, pr_list = [], [], [], []
    for m in range(M):
        st = base_t + m * LOCAL_WINDOW_LEN
        cl_m, pl_m = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, st, cam_sel=cam_l)
        cr_m, pr_m = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, st, cam_sel=cam_r)
        assert not pl_m.any() and not pr_m.any(), "Unexpected padding in DROID Exp A windows!"
        cl_list.append(cl_m)
        pl_list.append(pl_m)
        cr_list.append(cr_m)
        pr_list.append(pr_m)

    # Visual external motion magnitude between W_1 and W_2 (for stratification & raw CLIP baseline)
    clip_l1 = torch.from_numpy(cl_list[1][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)
    clip_l2 = torch.from_numpy(cl_list[2][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)
    clip_l3 = torch.from_numpy(cl_list[3][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)
    clip_r1 = torch.from_numpy(cr_list[1][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)
    clip_r2 = torch.from_numpy(cr_list[2][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)
    clip_r3 = torch.from_numpy(cr_list[3][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device)

    motion_mag_12 = (
        0.5
        * (
            (clip_l2 - clip_l1).norm(dim=-1) / clip_l1.norm(dim=-1).clamp_min(1e-6)
            + (clip_r2 - clip_r1).norm(dim=-1) / clip_r1.norm(dim=-1).clamp_min(1e-6)
        )
    ).cpu().numpy()
    motion_mag_13 = (
        0.5
        * (
            (clip_l3 - clip_l1).norm(dim=-1) / clip_l1.norm(dim=-1).clamp_min(1e-6)
            + (clip_r3 - clip_r1).norm(dim=-1) / clip_r1.norm(dim=-1).clamp_min(1e-6)
        )
    ).cpu().numpy()

    results: Dict[str, Any] = {
        "model_key": model_key,
        "label": str(spec["label"]),
        "ckpt": str(ckpt_path),
        "step": int(pl.get("step", -1)),
        "n_episodes": k,
        "n_windows_per_ep": M,
        "seed": EXP_A_SEED,
        "camera_modes": {},
    }

    # Raw CLIP ext-only reference (saved once per run for self-contained JSON)
    clip_res_12, _ = _eval_delta_alignment(clip_l1, clip_l2, clip_r1, clip_r2, motion_mag_12, seed=39190)
    clip_res_13, _ = _eval_delta_alignment(clip_l1, clip_l3, clip_r1, clip_r3, motion_mag_13, seed=39195)
    clip_l_seq = torch.stack(
        [torch.from_numpy(cl_list[m][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device) for m in range(M)],
        dim=1,
    )
    clip_r_seq = torch.stack(
        [torch.from_numpy(cr_list[m][:, :, 0, :].astype(np.float32).mean(axis=1)).to(device) for m in range(M)],
        dim=1,
    )
    results["raw_clip_ext_only"] = {
        "gap16_W1_to_W2": clip_res_12,
        "gap32_W1_to_W3": clip_res_13,
        "within_ep_analogy": _eval_within_episode_cross_view_analogy(clip_l_seq, clip_r_seq),
    }

    # Evaluate primary strict `masked_wrist` (all 6 windows for within-ep analogy too)
    # + robustness zero-shared controls (`dup_ext`, `zero_wrist`) + shortcut ref (`shared_wrist`)
    for mode in ("masked_wrist", "dup_ext", "zero_wrist", "shared_wrist"):
        win_indices = list(range(M)) if mode in ("masked_wrist", "dup_ext") else [1, 2, 3]
        zl_raw_d, zr_raw_d, zl_dyn_d, zr_dyn_d = {}, {}, {}, {}
        for m in win_indices:
            zl = _encode_clips(fm.local_encoder, cl_list[m], pl_list[m], mode, device)
            zr = _encode_clips(fm.local_encoder, cr_list[m], pr_list[m], mode, device)
            c0l = _encode_clips(
                fm.anchor_encoder, _make_static_np(cl_list[m], pl_list[m]), pl_list[m], mode, device
            )
            c0r = _encode_clips(
                fm.anchor_encoder, _make_static_np(cr_list[m], pr_list[m]), pr_list[m], mode, device
            )
            zl_raw_d[m] = zl
            zr_raw_d[m] = zr
            zl_dyn_d[m] = zl - STATIC_ALPHA * c0l
            zr_dyn_d[m] = zr - STATIC_ALPHA * c0r

        mode_out: Dict[str, Any] = {}
        for rname, (zld, zrd) in (("raw", (zl_raw_d, zr_raw_d)), ("dyn", (zl_dyn_d, zr_dyn_d))):
            res12, diag12 = _eval_delta_alignment(zld[1], zld[2], zrd[1], zrd[2], motion_mag_12)
            res13, _ = _eval_delta_alignment(zld[1], zld[3], zrd[1], zrd[3], motion_mag_13)
            r_out: Dict[str, Any] = {
                "gap16_W1_to_W2": res12,
                "gap32_W1_to_W3": res13,
            }
            if len(win_indices) == M:
                zl_seq = torch.stack([zld[m] for m in range(M)], dim=1)
                zr_seq = torch.stack([zrd[m] for m in range(M)], dim=1)
                r_out["within_ep_analogy"] = _eval_within_episode_cross_view_analogy(zl_seq, zr_seq)

            if mode == "masked_wrist":
                order = np.argsort(diag12)
                r_out["case_studies"] = {
                    "top5_success": [
                        {
                            "ep": ep_names[int(i)],
                            "start_frame": int(base_t[int(i)] + LOCAL_WINDOW_LEN),
                            "delta_cos": round(float(diag12[int(i)]), 4),
                            "motion_mag": round(float(motion_mag_12[int(i)]), 4),
                        }
                        for i in order[-5:][::-1]
                    ],
                    "bottom5_failure": [
                        {
                            "ep": ep_names[int(i)],
                            "start_frame": int(base_t[int(i)] + LOCAL_WINDOW_LEN),
                            "delta_cos": round(float(diag12[int(i)]), 4),
                            "motion_mag": round(float(motion_mag_12[int(i)]), 4),
                        }
                        for i in order[:5]
                    ],
                }
            mode_out[rname] = r_out
        results["camera_modes"][mode] = mode_out

    results["elapsed_sec"] = round(time.monotonic() - t0, 1)
    out_p = EXP_A_DIR / f"exp_a_{model_key}.json"
    atomic_write_json(results, out_p)

    mw_r = results["camera_modes"]["masked_wrist"]["raw"]["gap16_W1_to_W2"]
    mw_d = results["camera_modes"]["masked_wrist"]["dyn"]["gap16_W1_to_W2"]
    an_r = results["camera_modes"]["masked_wrist"]["raw"]["within_ep_analogy"]["nonadj_W1_to_W3"]
    an_d = results["camera_modes"]["masked_wrist"]["dyn"]["within_ep_analogy"]["nonadj_W1_to_W3"]
    print(
        f"[ExpA:{model_key}] ({results['elapsed_sec']}s) STRICT masked_wrist (N={k}):\n"
        f"  Raw Δcos={mw_r['delta_cos_same']['mean']:+.4f} (rand={mw_r['delta_cos_rand']['mean']:+.4f}, "
        f"centered={mw_r['delta_cos_centered_same']['mean']:+.4f}, win={mw_r['pairwise_win_rate_pct']['mean']:.1f}%, "
        f"Δ-R@1={mw_r['delta_ret_r1_pct']['mean']:.2f}%, MRR={mw_r['delta_ret_mrr']['mean']:.4f})\n"
        f"  Dyn Δcos={mw_d['delta_cos_same']['mean']:+.4f} (rand={mw_d['delta_cos_rand']['mean']:+.4f}, "
        f"centered={mw_d['delta_cos_centered_same']['mean']:+.4f}, win={mw_d['pairwise_win_rate_pct']['mean']:.1f}%, "
        f"Δ-R@1={mw_d['delta_ret_r1_pct']['mean']:.2f}%, MRR={mw_d['delta_ret_mrr']['mean']:.4f})\n"
        f"  Within-Ep W1->W3 Analogy R@1 (kNN/Analogy/Shuf): "
        f"Raw={an_r['cos_knn_R1']['r1_pct']['mean']:.1f}%/{an_r['analogy_add']['r1_pct']['mean']:.1f}%/{an_r['shuffled_delta']['r1_pct']['mean']:.1f}% | "
        f"Dyn={an_d['cos_knn_R1']['r1_pct']['mean']:.1f}%/{an_d['analogy_add']['r1_pct']['mean']:.1f}%/{an_d['shuffled_delta']['r1_pct']['mean']:.1f}%",
        flush=True,
    )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_SPECS.keys()))
    p.add_argument("--n-eps", type=int, default=1000)
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_exp_a_for_model(args.model, dev, n_eps=args.n_eps)


if __name__ == "__main__":
    main()
