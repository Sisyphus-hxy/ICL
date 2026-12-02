"""E23 Phase 1: Comprehensive Offline Relation Calibration & Matching Evaluation.

STRICT ANTI-LEAKAGE BOUNDARY:
  This is the ONLY module in E23 permitted to read the hidden 95% training actions (U_95%),
  held-out validation actions (Val), and episode `task_id` / `procedure` labels — strictly
  for offline evaluation and Action Oracle upper bounds. ZERO signals from this script ever
  flow back into scorer weights, hyperparameters, No-Match thresholds, or Phase 2 donor tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from e5.train import atomic_write_json
from e20 import E5_CACHE_DIR
from e22.encoders import load_e22_frozen_encoder
from e22.exp3_cross_expert_analysis import PAIR_CLIP_CACHE_PATH

from . import (
    DEFAULT_SEED,
    E23_CACHE_DIR,
    E23_PHASE1_DIR,
    E23_SCORERS_DIR,
    LOCAL_WINDOW_LEN,
)
from .action_reusability import (
    ActionReusabilityStats,
    build_episode_binned_action_phi,
    compute_decomposed_action_metrics,
    compute_pairwise_episode_action_dist,
    extract_weighted_action_phi,
    load_allowed_segment_actions,
    load_segment_metadata,
)
from .audit_and_cache import CAL_SPLIT_PATH
from .retrieval import (
    MatcherBundle,
    build_episode_repr,
    build_matcher,
    calibrate_matcher_nomatch_on_s5_cal_val,
    encode_segments_repr,
    export_phase2_donor_table,
    load_encoder_cache,
    retrieve_topk_clips_repr,
    retrieve_topk_episodes_repr,
)

MATCHER_ORDER: List[str] = [
    "random",
    "raw_g2_reuse_qk",
    "raw_g2_cosine",
    "raw_noreuse_cosine",
    "full_anchor",
    "noreuse_anchor",
    "action_oracle",
]


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 2323) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _paired_bootstrap_delta(
    vals_b: np.ndarray, vals_a: np.ndarray, n_boot: int = 4000, seed: int = 2324
) -> Dict[str, float]:
    diff = vals_b.astype(np.float64) - vals_a.astype(np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mean_b": round(float(vals_b.mean()), 5),
        "mean_a": round(float(vals_a.mean()), 5),
        "delta": round(float(diff.mean()), 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "p_boot": round(float(p_val), 6),
    }


def _evaluate_episode_retrieval(
    top_pos: np.ndarray,
    top_sc: np.ndarray,
    *,
    q_ep_ids: np.ndarray,
    pool_ep_ids: np.ndarray,
    ep_tasks: np.ndarray,
    ep_procs: np.ndarray,
    ep_layouts: np.ndarray,
    ep_phi_all: torch.Tensor,
    ep_v0_norm: torch.Tensor,
    nomatch_tau: Optional[float],
    stats: ActionReusabilityStats,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    Nq, K = top_pos.shape
    ret_eps = pool_ep_ids[top_pos]
    q_tasks = ep_tasks[q_ep_ids]
    ret_tasks = ep_tasks[ret_eps]
    q_procs = ep_procs[q_ep_ids]
    ret_procs = ep_procs[ret_eps]
    q_lay = ep_layouts[q_ep_ids]
    ret_lay = ep_layouts[ret_eps]

    same_task = ret_tasks == q_tasks[:, None]
    same_proc = ret_procs == q_procs[:, None]
    diff_lay = ret_lay != q_lay[:, None]
    cross_layout_same = same_task & diff_lay
    cross_layout_proc = same_proc & diff_lay

    p1 = same_task[:, 0].astype(np.float64)
    p5 = same_task[:, : min(5, K)].mean(axis=1)
    hit5 = same_task[:, : min(5, K)].any(axis=1).astype(np.float64)
    p10 = same_task[:, : min(10, K)].mean(axis=1)
    cl_p1 = cross_layout_same[:, 0].astype(np.float64)
    fmr1 = 1.0 - p1

    proc_p1 = same_proc[:, 0].astype(np.float64)
    proc_cl_p1 = cross_layout_proc[:, 0].astype(np.float64)
    proc_p5 = same_proc[:, : min(5, K)].mean(axis=1)
    proc_hit5 = same_proc[:, : min(5, K)].any(axis=1).astype(np.float64)
    proc_fmr1 = 1.0 - proc_p1

    q_phi = ep_phi_all[q_ep_ids]
    G = q_phi.shape[1]
    d1_phi = ep_phi_all[ret_eps[:, 0]]
    ep_d1 = torch.linalg.norm((q_phi - d1_phi).reshape(Nq, -1), dim=-1).numpy() / float(np.sqrt(G))

    k5 = min(5, K)
    d5_phi = ep_phi_all[ret_eps[:, :k5].reshape(-1)].reshape(Nq, k5, G, -1)
    ep_d5 = (
        torch.linalg.norm((q_phi[:, None] - d5_phi).reshape(Nq, k5, -1), dim=-1).mean(dim=-1).numpy()
        / float(np.sqrt(G))
    )
    v0_cos1 = (ep_v0_norm[q_ep_ids] * ep_v0_norm[ret_eps[:, 0]]).sum(dim=-1).numpy()

    if nomatch_tau is not None:
        accepted = top_sc[:, 0] >= float(nomatch_tau)
        n_acc = int(accepted.sum())
        nomatch_rate = float(np.mean(~accepted))
        acc_p1 = float(p1[accepted].mean()) if n_acc > 0 else float("nan")
        acc_proc_p1 = float(proc_p1[accepted].mean()) if n_acc > 0 else float("nan")
        acc_ep_d1 = float(ep_d1[accepted].mean()) if n_acc > 0 else float("nan")
    else:
        nomatch_rate = 0.0
        acc_p1 = float(p1.mean())
        acc_proc_p1 = float(proc_p1.mean())
        acc_ep_d1 = float(ep_d1.mean())

    p1_lo, p1_hi = _bootstrap_ci(p1)
    proc_lo, proc_hi = _bootstrap_ci(proc_p1)
    d1_lo, d1_hi = _bootstrap_ci(ep_d1)
    good_act1 = (ep_d1 <= stats.ep_good_d_act).astype(np.float64)

    summary = {
        "n_queries": int(Nq),
        "p_at_1": round(100.0 * float(p1.mean()), 2),
        "p_at_1_ci": [round(100.0 * p1_lo, 2), round(100.0 * p1_hi, 2)],
        "cross_layout_p_at_1": round(100.0 * float(cl_p1.mean()), 2),
        "p_at_5": round(100.0 * float(p5.mean()), 2),
        "hit_at_5": round(100.0 * float(hit5.mean()), 2),
        "p_at_10": round(100.0 * float(p10.mean()), 2),
        "fmr_at_1": round(100.0 * float(fmr1.mean()), 2),
        "proc_p_at_1": round(100.0 * float(proc_p1.mean()), 2),
        "proc_p_at_1_ci": [round(100.0 * proc_lo, 2), round(100.0 * proc_hi, 2)],
        "proc_cl_p_at_1": round(100.0 * float(proc_cl_p1.mean()), 2),
        "proc_p_at_5": round(100.0 * float(proc_p5.mean()), 2),
        "proc_hit_at_5": round(100.0 * float(proc_hit5.mean()), 2),
        "proc_fmr_at_1": round(100.0 * float(proc_fmr1.mean()), 2),
        "ep_d_act_1": round(float(ep_d1.mean()), 4),
        "ep_d_act_1_ci": [round(d1_lo, 4), round(d1_hi, 4)],
        "ep_d_act_5": round(float(ep_d5.mean()), 4),
        "good_act_rate_1": round(100.0 * float(good_act1.mean()), 2),
        "v0_scene_cos_1": round(float(v0_cos1.mean()), 4),
        "nomatch_tau": None if nomatch_tau is None else round(float(nomatch_tau), 4),
        "nomatch_reject_rate": round(100.0 * nomatch_rate, 2),
        "accepted_p_at_1": None if np.isnan(acc_p1) else round(100.0 * acc_p1, 2),
        "accepted_proc_p_at_1": None if np.isnan(acc_proc_p1) else round(100.0 * acc_proc_p1, 2),
        "accepted_ep_d_act_1": None if np.isnan(acc_ep_d1) else round(acc_ep_d1, 4),
    }
    raw_arrays = {"p1": p1, "proc_p1": proc_p1, "ep_d1": ep_d1, "fmr1": fmr1, "top1_score": top_sc[:, 0]}
    return summary, raw_arrays


def _evaluate_clip_retrieval(
    top_pos: np.ndarray,
    top_sc: np.ndarray,
    *,
    q_seg_global: np.ndarray,
    pool_seg_global: np.ndarray,
    seg_ep_ids_all: np.ndarray,
    seg_tau_all: np.ndarray,
    ep_tasks: np.ndarray,
    actions_7d_all: torch.Tensor,
    seg_phi_all: torch.Tensor,
    stats: ActionReusabilityStats,
    nomatch_tau: Optional[float],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    Nq, K = top_pos.shape
    ret_seg_global = pool_seg_global[top_pos]
    q_a7 = actions_7d_all[q_seg_global]
    d1_a7 = actions_7d_all[ret_seg_global[:, 0]]
    dec = compute_decomposed_action_metrics(q_a7, d1_a7, stats)

    d_act1 = dec["d_act"].numpy()
    d_pos1 = dec["d_pos"].numpy()
    d_rot1 = dec["d_rot"].numpy()
    d_grip1 = dec["d_grip"].numpy()
    grip_acc1 = dec["grip_sign_acc"].numpy()
    dir_cos1 = dec["dir_cos"].numpy()
    d_tau1 = np.abs(seg_tau_all[q_seg_global] - seg_tau_all[ret_seg_global[:, 0]])

    k5 = min(5, K)
    q_phi = seg_phi_all[q_seg_global]
    d5_phi = seg_phi_all[ret_seg_global[:, :k5].reshape(-1)].reshape(Nq, k5, -1)
    d_act5 = torch.linalg.norm(q_phi[:, None, :] - d5_phi, dim=-1).mean(dim=-1).numpy()

    same_task1 = (ep_tasks[seg_ep_ids_all[q_seg_global]] == ep_tasks[seg_ep_ids_all[ret_seg_global[:, 0]]]).astype(np.float64)
    good_clip1 = (d_act1 <= stats.seg_good_d_act).astype(np.float64)

    if nomatch_tau is not None:
        acc = top_sc[:, 0] >= float(nomatch_tau)
        rej = float(np.mean(~acc))
        acc_d1 = float(d_act1[acc].mean()) if acc.any() else float("nan")
        acc_good = float(good_clip1[acc].mean()) if acc.any() else float("nan")
    else:
        rej = 0.0
        acc_d1 = float(d_act1.mean())
        acc_good = float(good_clip1.mean())

    d1_lo, d1_hi = _bootstrap_ci(d_act1)
    summary = {
        "n_clips": int(Nq),
        "clip_d_act_1": round(float(d_act1.mean()), 4),
        "clip_d_act_1_ci": [round(d1_lo, 4), round(d1_hi, 4)],
        "clip_d_act_5": round(float(d_act5.mean()), 4),
        "d_pos_1": round(float(d_pos1.mean()), 4),
        "d_rot_1": round(float(d_rot1.mean()), 4),
        "d_grip_1": round(float(d_grip1.mean()), 4),
        "grip_sign_acc_1": round(100.0 * float(grip_acc1.mean()), 2),
        "dir_cos_1": round(float(dir_cos1.mean()), 4),
        "d_tau_1": round(float(d_tau1.mean()), 4),
        "same_task_1": round(100.0 * float(same_task1.mean()), 2),
        "good_clip_rate_1": round(100.0 * float(good_clip1.mean()), 2),
        "nomatch_reject_rate": round(100.0 * rej, 2),
        "accepted_clip_d_act_1": None if np.isnan(acc_d1) else round(acc_d1, 4),
        "accepted_good_clip_rate_1": None if np.isnan(acc_good) else round(100.0 * acc_good, 2),
    }
    return summary, {"d_act1": d_act1, "same_task1": same_task1, "good_clip1": good_clip1}


def _evaluate_ood_nomatch_canonical_proc(
    bundle: MatcherBundle,
    val_ep_repr: Dict[str, Optional[torch.Tensor]],
    val_ep_ids: np.ndarray,
    ep_procs: np.ndarray,
    *,
    device: torch.device,
) -> Dict[str, Any]:
    """True OOD No-Match test: hold out 20% of the 166 CANONICAL PROCEDURES from the Val pool!

    Guarantees ZERO same-procedure donors exist for the held-out unmatchable queries!
    """
    val_procs = sorted({str(ep_procs[e]) for e in val_ep_ids})
    rng = np.random.default_rng(2399)
    ood_procs = set(rng.choice(val_procs, size=int(round(0.20 * len(val_procs))), replace=False).tolist())

    in_pool_mask = np.array([str(ep_procs[e]) not in ood_procs for e in val_ep_ids], dtype=bool)
    pool_pos = np.flatnonzero(in_pool_mask)
    pool_eps = val_ep_ids[pool_pos]
    pool_repr = {
        k: (None if v is None else v[pool_pos])
        for k, v in val_ep_repr.items()
    }

    _, top_sc = retrieve_topk_episodes_repr(
        bundle, val_ep_repr, val_ep_ids, pool_repr, pool_eps, k=1, device=device
    )
    scores = top_sc[:, 0]
    y_true = in_pool_mask.astype(np.int32)
    auroc = float(roc_auc_score(y_true, scores))
    auprc = float(average_precision_score(y_true, scores))

    out: Dict[str, Any] = {
        "n_matchable": int(y_true.sum()),
        "n_unmatchable": int((1 - y_true).sum()),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "mean_score_matchable": round(float(scores[y_true == 1].mean()), 4),
        "mean_score_unmatchable": round(float(scores[y_true == 0].mean()), 4),
    }
    tau = bundle.nomatch_ep_tau
    if tau > -1e8:
        pred_acc = scores >= float(tau)
        tpr = float(pred_acc[y_true == 1].mean())
        tnr = float((~pred_acc)[y_true == 0].mean())
        bal_acc = 0.5 * (tpr + tnr)
        tp = float(np.sum(pred_acc & (y_true == 1)))
        fp = float(np.sum(pred_acc & (y_true == 0)))
        prec = tp / max(tp + fp, 1.0)
        f1 = 2.0 * prec * tpr / max(prec + tpr, 1e-8)
        out.update(
            {
                "tau": round(float(tau), 4),
                "matchable_accept_tpr": round(100.0 * tpr, 2),
                "unmatchable_reject_tnr": round(100.0 * tnr, 2),
                "balanced_acc": round(100.0 * bal_acc, 2),
                "f1": round(100.0 * f1, 2),
            }
        )
    return out


@torch.inference_mode()
def evaluate_unseen_cross_expert_exp3(
    bundles: Dict[str, MatcherBundle],
    stats: ActionReusabilityStats,
    device: torch.device,
) -> Dict[str, Any]:
    """Testbed 3: Strictly unseen-task cross-expert generalization (107 Teleop <-> Oracle-GT pairs)."""
    if not PAIR_CLIP_CACHE_PATH.is_file():
        return {}

    t0 = time.monotonic()
    data = torch.load(PAIR_CLIP_CACHE_PATH, map_location="cpu", weights_only=False)
    pairs = data["pairs"]
    n_pairs = len(pairs)
    ep_bins = stats.ep_bins

    pair_tasks = np.array([p["task"] for p in pairs], dtype=object)
    tl_ep_starts_all, og_ep_starts_all = [], []
    dtw_tl_starts_all, dtw_og_starts_all = [], []
    tl_ep_a7, og_ep_a7 = [], []
    dtw_tl_a7_list, dtw_og_a7_list, dtw_pair_ids = [], [], []

    def _gather_a7_chunk(act: np.ndarray, start: int) -> np.ndarray:
        L = len(act)
        idx = np.minimum(start + np.arange(LOCAL_WINDOW_LEN), L - 1)
        return act[idx]

    for pi, p in enumerate(pairs):
        Lt, Lo = len(p["tl_feats"]), len(p["og_feats"])
        tl_st = np.linspace(0, max(Lt - 1, 0), ep_bins).round().astype(np.int64)
        og_st = np.linspace(0, max(Lo - 1, 0), ep_bins).round().astype(np.int64)
        tl_ep_starts_all.append(tl_st)
        og_ep_starts_all.append(og_st)
        tl_ep_a7.append(np.stack([_gather_a7_chunk(p["tl_actions"], int(s)) for s in tl_st]))
        og_ep_a7.append(np.stack([_gather_a7_chunk(p["og_actions"], int(s)) for s in og_st]))

        dtw_map = p["dtw_tl_to_og"]
        st_list = np.arange(0, max(Lt - 1, 1), 16, dtype=np.int64)
        og_m = np.array([int(dtw_map[min(int(s), len(dtw_map) - 1)]) for s in st_list], dtype=np.int64)
        dtw_tl_starts_all.append(st_list)
        dtw_og_starts_all.append(og_m)
        for s_t, s_o in zip(st_list, og_m):
            dtw_tl_a7_list.append(_gather_a7_chunk(p["tl_actions"], int(s_t)))
            dtw_og_a7_list.append(_gather_a7_chunk(p["og_actions"], int(s_o)))
            dtw_pair_ids.append(pi)

    tl_ep_phi = extract_weighted_action_phi(torch.from_numpy(np.stack(tl_ep_a7)).float().reshape(-1, 16, 7), stats).reshape(n_pairs, ep_bins, -1)
    og_ep_phi = extract_weighted_action_phi(torch.from_numpy(np.stack(og_ep_a7)).float().reshape(-1, 16, 7), stats).reshape(n_pairs, ep_bins, -1)
    dtw_tl_phi = extract_weighted_action_phi(torch.from_numpy(np.stack(dtw_tl_a7_list)).float(), stats)
    dtw_og_phi = extract_weighted_action_phi(torch.from_numpy(np.stack(dtw_og_a7_list)).float(), stats)
    dtw_pair_ids_arr = np.array(dtw_pair_ids, dtype=np.int64)

    def _encode_clips(enc: torch.nn.Module, feats: torch.Tensor, starts: np.ndarray) -> torch.Tensor:
        L = len(feats)
        raw_idx = starts[:, None] + np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
        pad_mask = torch.from_numpy(raw_idx >= L).to(device)
        safe_idx = torch.from_numpy(np.minimum(raw_idx, L - 1))
        clips = feats[safe_idx].to(device=device, dtype=torch.float32)
        clips = clips.masked_fill(pad_mask[:, :, None, None], 0.0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            z = enc(clips, clip_pad_mask=pad_mask)
        return z.float().cpu()

    enc_raw: Dict[str, Dict[str, torch.Tensor]] = {}
    for ek in ("e19_g2", "g2_no_reuse"):
        enc = load_e22_frozen_encoder(ek, device=device)
        assert enc is not None
        tl_ep_z, og_ep_z, tl_dtw_z, og_dtw_z = [], [], [], []
        for pi, p in enumerate(pairs):
            tl_ep_z.append(_encode_clips(enc, p["tl_feats"], tl_ep_starts_all[pi]))
            og_ep_z.append(_encode_clips(enc, p["og_feats"], og_ep_starts_all[pi]))
            tl_dtw_z.append(_encode_clips(enc, p["tl_feats"], dtw_tl_starts_all[pi]))
            og_dtw_z.append(_encode_clips(enc, p["og_feats"], dtw_og_starts_all[pi]))
        enc_raw[ek] = {
            "tl_ep_z": torch.stack(tl_ep_z),
            "og_ep_z": torch.stack(og_ep_z),
            "tl_dtw_z": torch.cat(tl_dtw_z, dim=0),
            "og_dtw_z": torch.cat(og_dtw_z, dim=0),
        }
        del enc
        torch.cuda.empty_cache()

    results: Dict[str, Any] = {"n_pairs": n_pairs, "n_dtw_clips": len(dtw_pair_ids_arr), "matchers": {}}
    ep_d_mat_tl_og = compute_pairwise_episode_action_dist(tl_ep_phi, og_ep_phi).numpy()
    clip_d_mat_tl_og = torch.cdist(dtw_tl_phi, dtw_og_phi, p=2).numpy()

    for mk in MATCHER_ORDER:
        if mk == "random":
            rng = np.random.default_rng(2342)
            sim_ep = rng.standard_normal((n_pairs, n_pairs)).astype(np.float32)
            sim_clip = rng.standard_normal((len(dtw_pair_ids_arr), len(dtw_pair_ids_arr))).astype(np.float32)
        elif mk == "action_oracle":
            sim_ep = -ep_d_mat_tl_og
            sim_clip = -clip_d_mat_tl_og
        else:
            b = bundles[mk]
            assert b.encoder_key is not None
            er = enc_raw[b.encoder_key]
            rt_e = encode_segments_repr(b, er["tl_ep_z"].reshape(-1, 4, 768), device=device, out_device=device)
            ro_e = encode_segments_repr(b, er["og_ep_z"].reshape(-1, 4, 768), device=device, out_device=device)
            Qt = rt_e["Q"].float().reshape(n_pairs, ep_bins, -1)
            Ko = ro_e["K"].float().reshape(n_pairs, ep_bins, -1)
            s_ep = torch.einsum("ngd,mgd->nm", Qt, Ko) / float(ep_bins)
            if b.scorer is not None and rt_e["phi_hat"] is not None and ro_e["phi_hat"] is not None:
                Pt = rt_e["phi_hat"].float().reshape(n_pairs, -1) / float(np.sqrt(ep_bins))
                Po = ro_e["phi_hat"].float().reshape(n_pairs, -1) / float(np.sqrt(ep_bins))
                s_ep = s_ep - float(b.scorer.beta_ep.item()) * torch.cdist(Pt, Po, p=2)
            sim_ep = s_ep.cpu().numpy()

            rt_c = encode_segments_repr(b, er["tl_dtw_z"], device=device, out_device=device)
            ro_c = encode_segments_repr(b, er["og_dtw_z"], device=device, out_device=device)
            s_c = rt_c["Q"].float() @ ro_c["K"].float().T
            if b.scorer is not None and rt_c["phi_hat"] is not None and ro_c["phi_hat"] is not None:
                s_c = s_c - float(b.scorer.beta_clip.item()) * torch.cdist(rt_c["phi_hat"].float(), ro_c["phi_hat"].float(), p=2)
            sim_clip = s_c.cpu().numpy()

        r1_list, r5_list, r10_list = [], [], []
        for mat in (sim_ep, sim_ep.T):
            order = np.argsort(-mat, axis=1)
            gt = np.arange(n_pairs)
            r1_list.append(float(np.mean(order[:, 0] == gt)))
            r5_list.append(float(np.mean([gt[i] in order[i, :5] for i in range(n_pairs)])))
            r10_list.append(float(np.mean([gt[i] in order[i, :10] for i in range(n_pairs)])))

        sim_xl = sim_ep.copy()
        np.fill_diagonal(sim_xl, -1e9)
        top1_xl = np.argmax(sim_xl, axis=1)
        xl_p1 = float(np.mean(pair_tasks[top1_xl] == pair_tasks))
        xl_ep_d1 = float(np.mean(ep_d_mat_tl_og[np.arange(n_pairs), top1_xl]))

        top5_c = np.argpartition(-sim_clip, kth=5, axis=1)[:, :5]
        top1_c = np.argmax(sim_clip, axis=1)
        gt_c = np.arange(len(dtw_pair_ids_arr))
        clip_r1 = float(np.mean(top1_c == gt_c))
        clip_r5 = float(np.mean([gt_c[i] in top5_c[i] for i in range(len(gt_c))]))
        clip_d1 = float(np.mean(clip_d_mat_tl_og[gt_c, top1_c]))
        same_pair = dtw_pair_ids_arr[:, None] == dtw_pair_ids_arr[None, :]
        sim_clip_xl = np.where(same_pair, -1e9, sim_clip)
        top1_c_xl = np.argmax(sim_clip_xl, axis=1)
        clip_xl_d1 = float(np.mean(clip_d_mat_tl_og[gt_c, top1_c_xl]))
        clip_xl_same_task = float(np.mean(pair_tasks[dtw_pair_ids_arr[top1_c_xl]] == pair_tasks[dtw_pair_ids_arr]))

        results["matchers"][mk] = {
            "pair_r1": round(100.0 * float(np.mean(r1_list)), 2),
            "pair_r5": round(100.0 * float(np.mean(r5_list)), 2),
            "pair_r10": round(100.0 * float(np.mean(r10_list)), 2),
            "xlayout_same_task_p1": round(100.0 * xl_p1, 2),
            "xlayout_ep_d_act_1": round(xl_ep_d1, 4),
            "dtw_clip_r1": round(100.0 * clip_r1, 2),
            "dtw_clip_r5": round(100.0 * clip_r5, 2),
            "clip_top1_d_act": round(clip_d1, 4),
            "xlayout_clip_d_act_1": round(clip_xl_d1, 4),
            "xlayout_clip_same_task_1": round(100.0 * clip_xl_same_task, 2),
        }

    print(f"[Phase1 Exp3] Evaluated unseen cross-expert generalization in {time.monotonic()-t0:.1f}s", flush=True)
    return results


def run_phase1_offline_eval(seed: int = DEFAULT_SEED, device: torch.device = torch.device("cuda")) -> Dict[str, Any]:
    t0 = time.monotonic()
    E23_PHASE1_DIR.mkdir(parents=True, exist_ok=True)

    scorer_pl = torch.load(
        E23_SCORERS_DIR / f"e19_g2_anchor_s{seed}" / "best_scorer.pt", map_location="cpu", weights_only=False
    )
    stats = ActionReusabilityStats.from_dict(scorer_pl["action_stats"])

    episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
    n_eps = len(episodes)
    ep_tasks = np.array([str(e["task"]) for e in episodes], dtype=object)
    ep_procs = np.array([str(e["procedure"]).split(" | ")[0] for e in episodes], dtype=object)
    ep_layouts = np.array([int(e["layout"]) for e in episodes], dtype=np.int64)

    cal_split = json.loads(CAL_SPLIT_PATH.read_text())
    s5_eps = np.array(cal_split["s5_episode_indices"], dtype=np.int64)
    s5_set = set(s5_eps.tolist())
    v100_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "train"], dtype=np.int64)
    u95_eps = np.array([i for i in v100_eps if int(i) not in s5_set], dtype=np.int64)
    val_eps = np.array([i for i, e in enumerate(episodes) if e["fold"] == "val"], dtype=np.int64)

    print("[Phase1 Eval] Loading ground-truth action tensors (OFFLINE EVAL ONLY)...", flush=True)
    all_act = load_allowed_segment_actions(range(n_eps), allowed_episode_ids=None)
    actions_7d_all = all_act["actions_7d"]
    seg_phi_all = extract_weighted_action_phi(actions_7d_all, stats)
    ep_phi_all = build_episode_binned_action_phi(seg_phi_all, all_act["ep_local_offsets"], ep_bins=stats.ep_bins)

    meta = load_segment_metadata()
    mem_offs, mem_lens = meta["mem_offsets"], meta["mem_lengths"]
    seg_ep_ids_all, seg_tau_all = meta["seg_ep_ids"], meta["seg_tau"]

    v0_pl = torch.load(E23_CACHE_DIR / "segment_v0_fp16.pt", map_location="cpu", weights_only=False)
    ep_v0_norm = F.normalize(v0_pl["ep_v0"].float().reshape(n_eps, -1), dim=-1)

    s5_seg_global = np.concatenate([np.arange(mem_offs[e], mem_offs[e] + mem_lens[e]) for e in s5_eps])
    v100_seg_global = np.concatenate([np.arange(mem_offs[e], mem_offs[e] + mem_lens[e]) for e in v100_eps])
    val_seg_global = np.concatenate([np.arange(mem_offs[e], mem_offs[e] + mem_lens[e]) for e in val_eps])
    rng_sub = np.random.default_rng(2311)
    val_clip_sub_idx = np.sort(rng_sub.choice(val_seg_global, size=min(4000, len(val_seg_global)), replace=False))
    s5_clip_sub_idx = np.sort(rng_sub.choice(s5_seg_global, size=min(4000, len(s5_seg_global)), replace=False))

    enc_caches = {ek: load_encoder_cache(ek) for ek in ("e19_g2", "g2_no_reuse")}

    bundles: Dict[str, MatcherBundle] = {}
    seg_repr_by_matcher: Dict[str, Dict[str, Optional[torch.Tensor]]] = {}
    for mk in MATCHER_ORDER:
        if mk == "action_oracle":
            continue
        b = build_matcher(mk, seed=seed, device=device, encoder_caches=enc_caches)
        if b.encoder_key is not None:
            sr = encode_segments_repr(b, enc_caches[b.encoder_key]["mem_b"], device=device, out_device=torch.device("cpu"))
            b = calibrate_matcher_nomatch_on_s5_cal_val(b, sr, device=device)
            seg_repr_by_matcher[mk] = sr
        bundles[mk] = b

    # Export strictly zero-task-id, zero-U95-action Phase 2 donor tables (S_5% -> V_100%)
    for mk in ("raw_g2_reuse_qk", "raw_g2_cosine", "full_anchor", "noreuse_anchor"):
        export_phase2_donor_table(mk, top_k=16, seed=seed, device=device, encoder_caches=enc_caches)

    results: Dict[str, Any] = {
        "seed": int(seed),
        "action_stats": stats.to_dict(),
        "scorer_cal_val_r2": {
            "full_anchor": torch.load(E23_SCORERS_DIR / f"e19_g2_anchor_s{seed}" / "best_scorer.pt", map_location="cpu", weights_only=False)["config"]["cal_val_action_r2"],
            "noreuse_anchor": torch.load(E23_SCORERS_DIR / f"g2_no_reuse_anchor_s{seed}" / "best_scorer.pt", map_location="cpu", weights_only=False)["config"]["cal_val_action_r2"],
        },
        "s5_to_v100_ep": {},
        "s5_to_u95_ep": {},
        "s5_to_v100_clip": {},
        "val_to_val_ep": {},
        "val_to_v100_ep": {},
        "val_to_v100_clip": {},
        "val_ood_nomatch": {},
    }
    raw_store: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {
        "s5_to_v100_ep": {},
        "s5_to_u95_ep": {},
        "val_to_val_ep": {},
        "val_to_v100_ep": {},
        "val_to_v100_clip": {},
    }

    def _run_ep_query_pool(mk: str, q_eps: np.ndarray, pool_eps: np.ndarray, k: int = 16) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
        if mk == "random":
            rng = np.random.default_rng(2300 + len(q_eps) + len(pool_eps))
            pos = np.empty((len(q_eps), k), dtype=np.int64)
            for i, qe in enumerate(q_eps):
                cands = np.flatnonzero(pool_eps != qe)
                pos[i] = rng.choice(cands, size=k, replace=False)
            return pos, np.zeros((len(q_eps), k), dtype=np.float32), None
        if mk == "action_oracle":
            dmat = compute_pairwise_episode_action_dist(ep_phi_all[q_eps].to(device), ep_phi_all[pool_eps].to(device))
            dmat = dmat.masked_fill(torch.from_numpy(q_eps).to(device)[:, None] == torch.from_numpy(pool_eps).to(device)[None, :], 1e9)
            vals, idx = torch.topk(dmat, k=k, dim=-1, largest=False)
            return idx.cpu().numpy(), (-vals).cpu().numpy(), None
        b = bundles[mk]
        sr = seg_repr_by_matcher[mk]
        qr = build_episode_repr(sr, mem_offs, mem_lens, q_eps, ep_bins=stats.ep_bins)
        pr = build_episode_repr(sr, mem_offs, mem_lens, pool_eps, ep_bins=stats.ep_bins)
        pos, sc = retrieve_topk_episodes_repr(b, qr, q_eps, pr, pool_eps, k=k, device=device)
        return pos, sc, b.nomatch_ep_tau

    def _run_clip_query_pool(mk: str, q_seg: np.ndarray, pool_seg: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
        q_ep = seg_ep_ids_all[q_seg]
        p_ep = seg_ep_ids_all[pool_seg]
        if mk == "random":
            rng = np.random.default_rng(2350 + len(q_seg))
            return rng.integers(0, len(pool_seg), size=(len(q_seg), k), dtype=np.int64), np.zeros((len(q_seg), k), dtype=np.float32), None
        if mk == "action_oracle":
            qp = seg_phi_all[q_seg].to(device)
            pp = seg_phi_all[pool_seg].to(device)
            p_ep_t = torch.from_numpy(p_ep).to(device)
            out_pos = np.empty((len(q_seg), k), dtype=np.int64)
            out_sc = np.empty((len(q_seg), k), dtype=np.float32)
            for s in range(0, len(q_seg), 256):
                e = min(s + 256, len(q_seg))
                d = torch.cdist(qp[s:e], pp, p=2)
                d = d.masked_fill(torch.from_numpy(q_ep[s:e]).to(device)[:, None] == p_ep_t[None, :], 1e9)
                vals, idx = torch.topk(d, k=k, dim=-1, largest=False)
                out_pos[s:e] = idx.cpu().numpy()
                out_sc[s:e] = (-vals).cpu().numpy()
            return out_pos, out_sc, None
        b = bundles[mk]
        sr = seg_repr_by_matcher[mk]
        pos, sc = retrieve_topk_clips_repr(b, sr, q_seg, q_ep, pool_seg, p_ep, k=k, device=device)
        return pos, sc, b.nomatch_clip_tau

    for mk in MATCHER_ORDER:
        tm = time.monotonic()
        pos, sc, tau = _run_ep_query_pool(mk, s5_eps, v100_eps)
        res, raw = _evaluate_episode_retrieval(
            pos, sc, q_ep_ids=s5_eps, pool_ep_ids=v100_eps, ep_tasks=ep_tasks, ep_procs=ep_procs,
            ep_layouts=ep_layouts, ep_phi_all=ep_phi_all, ep_v0_norm=ep_v0_norm, nomatch_tau=tau, stats=stats
        )
        results["s5_to_v100_ep"][mk] = res
        raw_store["s5_to_v100_ep"][mk] = raw

        pos, sc, tau = _run_ep_query_pool(mk, s5_eps, u95_eps)
        res, raw = _evaluate_episode_retrieval(
            pos, sc, q_ep_ids=s5_eps, pool_ep_ids=u95_eps, ep_tasks=ep_tasks, ep_procs=ep_procs,
            ep_layouts=ep_layouts, ep_phi_all=ep_phi_all, ep_v0_norm=ep_v0_norm, nomatch_tau=tau, stats=stats
        )
        results["s5_to_u95_ep"][mk] = res
        raw_store["s5_to_u95_ep"][mk] = raw

        pos_c, sc_c, tau_c = _run_clip_query_pool(mk, s5_clip_sub_idx, v100_seg_global)
        res_c, _ = _evaluate_clip_retrieval(
            pos_c, sc_c, q_seg_global=s5_clip_sub_idx, pool_seg_global=v100_seg_global,
            seg_ep_ids_all=seg_ep_ids_all, seg_tau_all=seg_tau_all, ep_tasks=ep_tasks,
            actions_7d_all=actions_7d_all, seg_phi_all=seg_phi_all, stats=stats, nomatch_tau=tau_c
        )
        results["s5_to_v100_clip"][mk] = res_c

        pos, sc, tau = _run_ep_query_pool(mk, val_eps, val_eps)
        res, raw = _evaluate_episode_retrieval(
            pos, sc, q_ep_ids=val_eps, pool_ep_ids=val_eps, ep_tasks=ep_tasks, ep_procs=ep_procs,
            ep_layouts=ep_layouts, ep_phi_all=ep_phi_all, ep_v0_norm=ep_v0_norm, nomatch_tau=tau, stats=stats
        )
        results["val_to_val_ep"][mk] = res
        raw_store["val_to_val_ep"][mk] = raw

        pos, sc, tau = _run_ep_query_pool(mk, val_eps, v100_eps)
        res, raw = _evaluate_episode_retrieval(
            pos, sc, q_ep_ids=val_eps, pool_ep_ids=v100_eps, ep_tasks=ep_tasks, ep_procs=ep_procs,
            ep_layouts=ep_layouts, ep_phi_all=ep_phi_all, ep_v0_norm=ep_v0_norm, nomatch_tau=tau, stats=stats
        )
        results["val_to_v100_ep"][mk] = res
        raw_store["val_to_v100_ep"][mk] = raw

        pos_c, sc_c, tau_c = _run_clip_query_pool(mk, val_clip_sub_idx, v100_seg_global)
        res_c, raw_c = _evaluate_clip_retrieval(
            pos_c, sc_c, q_seg_global=val_clip_sub_idx, pool_seg_global=v100_seg_global,
            seg_ep_ids_all=seg_ep_ids_all, seg_tau_all=seg_tau_all, ep_tasks=ep_tasks,
            actions_7d_all=actions_7d_all, seg_phi_all=seg_phi_all, stats=stats, nomatch_tau=tau_c
        )
        results["val_to_v100_clip"][mk] = res_c
        raw_store["val_to_v100_clip"][mk] = raw_c

        if mk in seg_repr_by_matcher:
            val_er = build_episode_repr(seg_repr_by_matcher[mk], mem_offs, mem_lens, val_eps, ep_bins=stats.ep_bins)
            results["val_ood_nomatch"][mk] = _evaluate_ood_nomatch_canonical_proc(
                bundles[mk], val_er, val_eps, ep_procs, device=device
            )

        print(
            f"[Phase1] {mk:18s} | S5->U95 Proc@1={results['s5_to_u95_ep'][mk]['proc_p_at_1']:5.1f}% "
            f"(d={results['s5_to_u95_ep'][mk]['ep_d_act_1']:.4f}) | "
            f"Val->V100 Proc@1={results['val_to_v100_ep'][mk]['proc_p_at_1']:5.1f}% "
            f"(Task@1={results['val_to_v100_ep'][mk]['p_at_1']:4.1f}%, d={results['val_to_v100_ep'][mk]['ep_d_act_1']:.4f}) | "
            f"ValClip d1={results['val_to_v100_clip'][mk]['clip_d_act_1']:.4f} | "
            f"OOD AUC={results['val_ood_nomatch'].get(mk, {}).get('auroc', 0.0):.4f} ({time.monotonic()-tm:.1f}s)",
            flush=True,
        )

    results["unseen_cross_expert_exp3"] = evaluate_unseen_cross_expert_exp3(bundles, stats, device)

    paired: Dict[str, Any] = {}
    pairs_to_test = [
        ("full_anchor_vs_raw_g2_reuse_qk", "full_anchor", "raw_g2_reuse_qk"),
        ("full_anchor_vs_raw_g2_cosine", "full_anchor", "raw_g2_cosine"),
        ("noreuse_anchor_vs_raw_noreuse", "noreuse_anchor", "raw_noreuse_cosine"),
        ("full_anchor_vs_noreuse_anchor", "full_anchor", "noreuse_anchor"),
        ("raw_g2_cosine_vs_raw_noreuse", "raw_g2_cosine", "raw_noreuse_cosine"),
    ]
    for pname, mb, ma in pairs_to_test:
        paired[pname] = {
            "val_to_v100_p1": _paired_bootstrap_delta(
                100.0 * raw_store["val_to_v100_ep"][mb]["p1"], 100.0 * raw_store["val_to_v100_ep"][ma]["p1"]
            ),
            "val_to_v100_proc_p1": _paired_bootstrap_delta(
                100.0 * raw_store["val_to_v100_ep"][mb]["proc_p1"], 100.0 * raw_store["val_to_v100_ep"][ma]["proc_p1"]
            ),
            "val_to_v100_ep_d1": _paired_bootstrap_delta(
                raw_store["val_to_v100_ep"][mb]["ep_d1"], raw_store["val_to_v100_ep"][ma]["ep_d1"]
            ),
            "val_to_val_proc_p1": _paired_bootstrap_delta(
                100.0 * raw_store["val_to_val_ep"][mb]["proc_p1"], 100.0 * raw_store["val_to_val_ep"][ma]["proc_p1"]
            ),
            "s5_to_u95_proc_p1": _paired_bootstrap_delta(
                100.0 * raw_store["s5_to_u95_ep"][mb]["proc_p1"], 100.0 * raw_store["s5_to_u95_ep"][ma]["proc_p1"]
            ),
            "val_clip_d1": _paired_bootstrap_delta(
                raw_store["val_to_v100_clip"][mb]["d_act1"], raw_store["val_to_v100_clip"][ma]["d_act1"]
            ),
        }
    results["paired_stats"] = paired

    # Objective Phase 2 Gate:
    # Check BOTH (1) vs G2's native B->A Reuse Q/K relation head AND (2) vs 3072D Raw G2 Cosine on action distance!
    vs_reuse_qk = paired["full_anchor_vs_raw_g2_reuse_qk"]
    vs_raw_cos = paired["full_anchor_vs_raw_g2_cosine"]
    beats_native_g2_all = (
        vs_reuse_qk["val_to_v100_proc_p1"]["ci_lo"] > 0.0
        and vs_reuse_qk["val_to_v100_ep_d1"]["ci_hi"] < 0.0
        and vs_reuse_qk["val_clip_d1"]["ci_hi"] < 0.0
    )
    beats_raw_cos_action_dist = (
        vs_raw_cos["val_to_v100_ep_d1"]["ci_hi"] < 0.0
        and vs_raw_cos["val_clip_d1"]["ci_hi"] < 0.0
    )
    gate_pass = beats_native_g2_all and beats_raw_cos_action_dist
    results["phase2_gate"] = {
        "beats_native_raw_g2_reuse_qk_all_metrics": bool(beats_native_g2_all),
        "beats_raw_g2_cosine_both_action_distances": bool(beats_raw_cos_action_dist),
        "vs_raw_g2_reuse_qk": vs_reuse_qk,
        "vs_raw_g2_cosine": vs_raw_cos,
        "gate_passed": bool(gate_pass),
        "decision": "PROCEED_TO_PHASE2" if gate_pass else "STOP_AT_PHASE1_ANALYZE_FAILURE",
    }
    results["elapsed_sec"] = round(time.monotonic() - t0, 1)

    out_json = E23_PHASE1_DIR / "phase1_offline_results.json"
    atomic_write_json(results, out_json)

    csv_path = E23_PHASE1_DIR / "phase1_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "matcher",
            "s5_u95_proc_p1", "s5_u95_p1", "s5_u95_ep_d1",
            "val_v100_proc_p1", "val_v100_p1", "val_v100_hit5", "val_v100_proc_fmr1", "val_v100_ep_d1",
            "val_val_proc_p1", "val_val_p1", "val_val_ep_d1",
            "val_clip_d1", "val_clip_grip_acc", "val_clip_d_tau",
            "ood_nomatch_auroc",
            "exp3_pair_r1", "exp3_xl_p1", "exp3_dtw_r1", "exp3_xl_clip_d1",
        ])
        for mk in MATCHER_ORDER:
            e3 = results["unseen_cross_expert_exp3"].get("matchers", {}).get(mk, {})
            ood = results["val_ood_nomatch"].get(mk, {})
            w.writerow([
                mk,
                results["s5_to_u95_ep"][mk]["proc_p_at_1"],
                results["s5_to_u95_ep"][mk]["p_at_1"],
                results["s5_to_u95_ep"][mk]["ep_d_act_1"],
                results["val_to_v100_ep"][mk]["proc_p_at_1"],
                results["val_to_v100_ep"][mk]["p_at_1"],
                results["val_to_v100_ep"][mk]["hit_at_5"],
                results["val_to_v100_ep"][mk]["proc_fmr_at_1"],
                results["val_to_v100_ep"][mk]["ep_d_act_1"],
                results["val_to_val_ep"][mk]["proc_p_at_1"],
                results["val_to_val_ep"][mk]["p_at_1"],
                results["val_to_val_ep"][mk]["ep_d_act_1"],
                results["val_to_v100_clip"][mk]["clip_d_act_1"],
                results["val_to_v100_clip"][mk]["grip_sign_acc_1"],
                results["val_to_v100_clip"][mk]["d_tau_1"],
                ood.get("auroc", ""),
                e3.get("pair_r1", ""),
                e3.get("xlayout_same_task_p1", ""),
                e3.get("dtw_clip_r1", ""),
                e3.get("xlayout_clip_d_act_1", ""),
            ])

    print(f"\n[Phase1 Eval] Saved {out_json} & {csv_path} in {results['elapsed_sec']}s", flush=True)
    print(f"[Phase1 Gate] {results['phase2_gate']['decision']}", flush=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_phase1_offline_eval(seed=args.seed, device=dev)


if __name__ == "__main__":
    main()
