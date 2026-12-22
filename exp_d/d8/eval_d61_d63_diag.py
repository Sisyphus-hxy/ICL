#!/usr/bin/env python3
"""D8 Phase 2 Unified Offline Diagnostics: D6.1 Fine-Grained Probing + D6.3 Stage Switching,
Reuse Gain, Donor Necessity, Candidate Coverage, Cross-Speed Reuse & Container Discrimination.

Evaluates all D8 arms (`d8_lam`, `d8_reuse`, `d8_aligned`) natively on their frozen variable-duration
segments (`d42_mid_cap12_all.npz`) across:
  1. Held-out Combination (1,170 eps = val 670 + test 500, 144 tasks, strictly `d.task != q.task & d.ep != q.ep`):
     - Part A: Candidate coverage (natural pool + simulated B=80 Combo pretraining slices).
     - Part B: Stage-dependent cross-task reuse (`NatAll`, `Bal3_All`, `Bal3_Same`), Grasp `SS_DG`,
               Release `DS_SG`, Same-Stage weight, and Same-Location Different-Container (`BiB` vs `OppBibSameGL`).
     - Part C: Stage Switching (`SourcePref`, `GoalPref`, `SwitchScore`, `Strict/Robust Flip %`, `In-Carry %`).
     - Part D: Reuse Gain & Donor Necessity (`Null / Self / Router_Soft / Router_T1 / Shuffle`),
               Cross-Speed (`|ΔL| >= 3` s4) vs Same-Speed (`|ΔL| <= 1` s4) Reuse Gain,
               and Forced Category Replacement (`SS_DG / DS_SG / DS_DG / BiB Exact vs OppBibSameGL`).
     - Part E: D6.1 Fine-Grained Execution Probing (`Unseen-Task All-8 / BiB dyn5 / BiB XY MAE`,
               `Release-Moment Resid`, `Within-Task PairDiff`) across `z_op`, `z_ctx`, `full`.
  2. Goal Chain Val (500 stratified val eps):
     - Geometry (`eRank_tok`, `std`, `aniso`), Cross-Scene (`xSc`) & Cross-Object (`xObj`) retrieval,
       Action / Stage linear probe, and Active-Cell Reuse Gain & Donor Necessity (Overall & Cross-Speed).

Zero mutations to historical D2/D3/D6.1/D6.3 directories!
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
import torch.nn.functional as F
from scipy.stats import spearmanr, wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2 import (
    CHUNK_FRAMES_S4,
    CTX_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    OP_DIM,
    STATIC_ALPHA,
)
from exp_d.d2.model import make_static_twin_p4x4
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3 import BG_SALIENCY_FLOOR, TOP_K_ACTIVE_CELLS
from exp_d.d3.model import compute_self_supervised_saliency, detrend_2d_spatial_position
from exp_d.d6_1.diag1_encoder_probe import (
    CHUNK_TARGETS,
    EP_RELEASE_TARGETS,
    _dual_ridge_cv_predict,
    _metrics_from_preds,
)
from exp_d.d6_3 import parse_combination_task

from exp_d.d8 import (
    D62_COMBO_GT_PKL,
    D8_DIAG_DIR,
    D8_PHASE0_DIR,
    D8_SEG_CACHE_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d8.model import (
    D8AlignedCellReuseModule,
    D8BehaviorModel,
    D8FrozenBehaviorEncoder,
    load_frozen_d8_encoder,
)
from exp_d.d8.segmenters import FrozenSegmentLookup


DEFAULT_SEG_CACHE = D8_SEG_CACHE_DIR / "d42_mid_cap12_all.npz"


def load_d8_full_model_ema(
    variant: str,
    seed: int,
    device: torch.device,
) -> D8BehaviorModel:
    """Load complete D8BehaviorModel with EMA weights applied (encoder + anchor E0 + reuse_module)."""
    spec = VARIANT_SPECS[variant]
    ckpt = variant_pretrain_dir(variant, seed) / "latest_full.pt"
    pl = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    model = D8BehaviorModel(
        active_cell_reuse=bool(spec["active_cell_reuse"]),
        progress_aligned=bool(spec["progress_aligned"]),
        max_seg_frames=int(cfg.get("max_seg_frames", 12)),
        top_k_active_cells=int(spec["top_k_active_cells"]),
        top_k_donors=int(spec["top_k_donors"]),
    )
    model.load_state_dict(pl["model"], strict=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    shadow = pl["ema"]["shadow_params"]
    assert len(trainable) == len(shadow)
    for p, s in zip(trainable, shadow):
        p.data.copy_(s.to(dtype=p.dtype))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _assign_combo_segment_macro_stage(a_r: int, b_r: int, t_grasp: int, t_release: int) -> int:
    """Map variable-duration Combination segment `[a_r, b_r)` -> 5-class D6.3 macro stage:
    0=approach, 1=grasp, 2=carry, 3=release, 4=retreat.
    """
    mid = 0.5 * (a_r + b_r)
    if a_r <= t_grasp < b_r or abs(mid - t_grasp) <= 6.0:
        return 1  # grasp
    if a_r <= t_release < b_r or abs(mid - t_release) <= 6.0:
        return 3  # release
    if mid < t_grasp:
        return 0  # approach
    if mid < t_release:
        return 2  # carry
    return 4  # retreat


@torch.inference_mode()
def build_combo_varseg_dataset(
    seg_lookup: FrozenSegmentLookup,
    device: torch.device,
) -> Dict[str, Any]:
    """Build shared held-out Combination (`val+test`, 1,170 eps) + S5 (`train`, 369 eps) variable-segment pack."""
    with open(D62_COMBO_GT_PKL, "rb") as f:
        gt_all = pickle.load(f)

    p4_idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR, benchmark="combination"
    )
    all_gids = sorted(gt_all.keys())  # 1,539 eps: 369 train S5 + 670 val + 500 test
    L_max = int(seg_lookup.max_seg_len_s4)

    # First pass: count segments & collect metadata
    ep_meta: List[Dict[str, Any]] = []
    seg_meta: Dict[str, List[Any]] = defaultdict(list)

    tasks_all = sorted({str(gt_all[g]["task"]) for g in all_gids})
    parsed_by_gid = {g: parse_combination_task(str(gt_all[g]["task"]), gt_all[g]) for g in all_gids}
    task2id = {t: i for i, t in enumerate(tasks_all)}
    src2id = {x: i for i, x in enumerate(sorted({p["src_loc"] for p in parsed_by_gid.values()}))}
    gex2id = {x: i for i, x in enumerate(sorted({p["goal_exact"] for p in parsed_by_gid.values()}))}
    gloc2id = {x: i for i, x in enumerate(sorted({p["goal_loc"] for p in parsed_by_gid.values()}))}
    gcon2id = {x: i for i, x in enumerate(sorted({p["goal_container"] for p in parsed_by_gid.values()}))}

    total_segs = 0
    for ei, g in enumerate(all_gids):
        ep = gt_all[g]
        pt = parsed_by_gid[g]
        spans = seg_lookup.get_spans(g)
        T = int(ep["T"])
        s4_len = int(ep["s4_len"])
        t_g = int(ep["t_grasp"])
        t_r = int(ep["t_release"])
        sp_code = 0 if ep["split"] == "train" else (1 if ep["split"] == "val" else 2)

        ep_meta.append(
            {
                "ei": ei,
                "gid": g,
                "split_code": sp_code,
                "task_id": task2id[pt["task"]],
                "src_loc_id": src2id[pt["src_loc"]],
                "goal_exact_id": gex2id[pt["goal_exact"]],
                "goal_loc_id": gloc2id[pt["goal_loc"]],
                "goal_container_id": gcon2id[pt["goal_container"]],
                "goal_container_name": pt["goal_container"],
                "is_bib": bool(pt["is_bib"]),
                "T": T,
                "s4_len": s4_len,
                "t_grasp": t_g,
                "t_release": t_r,
                "seg_start_idx": total_segs,
                "seg_end_idx": total_segs + len(spans),
                "ep_rel_dz_cm": float(ep["ep_rel_dz_cm"]),
                "ep_pre_rel_vz_cms": float(ep["ep_pre_rel_vz_cms"]),
                "ep_targets": np.array([float(ep[k]) for k, _ in EP_RELEASE_TARGETS], dtype=np.float32),
            }
        )

        chunks_125 = ep["chunks"]  # original 1.25Hz chunk physics GT (indexed by m = t // 16)
        M125 = len(chunks_125)
        for si, (a, b) in enumerate(spans):
            a_r = min(4 * a, T - 1)
            b_r = min(4 * b, T)
            if b_r <= a_r:
                b_r = min(a_r + 1, T)
            t_mid = 0.5 * (a_r + b_r)
            st = _assign_combo_segment_macro_stage(a_r, b_r, t_g, t_r)
            # Map segment midpoint to closest 1.25Hz chunk physics target for D6.1 fine probing
            m_ref = int(np.clip(int(t_mid) // 16, 0, M125 - 1))
            # For release-moment probing, mark exact segment containing t_release (or closest)
            contains_rel = bool(a_r <= t_r < b_r)
            ch_tgt = np.array([float(chunks_125[m_ref][k]) for k, _ in CHUNK_TARGETS], dtype=np.float32)

            seg_meta["ep_idx"].append(ei)
            seg_meta["gid"].append(g)
            seg_meta["split_code"].append(sp_code)
            seg_meta["seg_i"].append(si)
            seg_meta["n_segs"].append(len(spans))
            seg_meta["a_s4"].append(a)
            seg_meta["b_s4"].append(b)
            seg_meta["len_s4"].append(b - a)
            seg_meta["has_next"].append(bool(b < s4_len))
            seg_meta["t_mid"].append(t_mid)
            seg_meta["macro_stage"].append(st)
            seg_meta["contains_rel"].append(contains_rel)
            seg_meta["dist_to_rel_frames"].append(abs(t_mid - t_r))
            seg_meta["task_id"].append(task2id[pt["task"]])
            seg_meta["src_loc_id"].append(src2id[pt["src_loc"]])
            seg_meta["goal_exact_id"].append(gex2id[pt["goal_exact"]])
            seg_meta["goal_loc_id"].append(gloc2id[pt["goal_loc"]])
            seg_meta["goal_container_id"].append(gcon2id[pt["goal_container"]])
            seg_meta["is_bib"].append(bool(pt["is_bib"]))
            seg_meta["ep_rel_dz_cm"].append(float(ep["ep_rel_dz_cm"]))
            seg_meta["ep_pre_rel_vz_cms"].append(float(ep["ep_pre_rel_vz_cms"]))
            seg_meta["chunk_targets"].append(ch_tgt)
        total_segs += len(spans)

    # Ensure exactly 1 `is_rel_moment` segment per episode (closest to t_release if boundary split it)
    is_rel_moment = np.zeros(total_segs, dtype=bool)
    for em in ep_meta:
        s0, s1 = em["seg_start_idx"], em["seg_end_idx"]
        cands = [i for i in range(s0, s1) if seg_meta["contains_rel"][i]]
        if cands:
            pick = cands[0]
        else:
            pick = min(range(s0, s1), key=lambda i: seg_meta["dist_to_rel_frames"][i])
        is_rel_moment[pick] = True
    seg_meta["is_rel_moment"] = is_rel_moment

    # Load raw DINO 4x4 features for all 1,539 episodes once onto CPU (~3.5 GiB fp16)
    p4_t, p4_loc = p4_idx.load_episodes_to_gpu(all_gids, device=torch.device("cpu"))
    clip_curr = torch.zeros((total_segs, L_max, 2, 16, 768), dtype=torch.float16)
    pad_curr = torch.ones((total_segs, L_max), dtype=torch.bool)
    clip_fut = torch.empty((total_segs, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    step4 = torch.arange(CHUNK_FRAMES_S4, dtype=torch.long)

    ptr = 0
    for em in ep_meta:
        g = em["gid"]
        off, ln = p4_loc[g]
        ep_x = p4_t[off : off + ln]
        for a, b in seg_lookup.get_spans(g):
            sl = b - a
            clip_curr[ptr, :sl] = ep_x[a:b]
            pad_curr[ptr, :sl] = False
            f_idx = (b + step4).clamp_max(ln - 1)
            clip_fut[ptr] = ep_x[f_idx]
            ptr += 1
    assert ptr == total_segs
    del p4_t

    ch = {
        k: (v if isinstance(v, np.ndarray) else np.asarray(v))
        for k, v in seg_meta.items()
    }
    return {
        "ep_meta": ep_meta,
        "ch": ch,
        "clip_curr": clip_curr,
        "pad_curr": pad_curr,
        "clip_fut": clip_fut,
        "goal_container_names": sorted({p["goal_container"] for p in parsed_by_gid.values()}),
    }


@torch.inference_mode()
def extract_d8_features_for_combo(
    model: D8BehaviorModel,
    ds: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Encode all 1,539 Combination episodes' variable-duration segments + E0 anchor signals."""
    cc = ds["clip_curr"]
    pc = ds["pad_curr"]
    cf = ds["clip_fut"]
    N = cc.shape[0]

    z_ctx = torch.empty((N, 32, CTX_DIM), dtype=torch.float16)
    z_op_raw = torch.empty((N, 32, OP_DIM), dtype=torch.float16)
    u_prog = torch.empty((N, 4, 32, OP_DIM), dtype=torch.float16) if model.progress_aligned else None
    ctx_e0 = torch.empty((N, 32, OP_DIM), dtype=torch.float16)
    tgt_e0 = torch.empty((N, 32, OP_DIM), dtype=torch.float16)
    gate_all = torch.empty((N, 32), dtype=torch.float32)
    tidx_all = torch.empty((N, TOP_K_ACTIVE_CELLS), dtype=torch.long)

    bs = 128
    for s in range(0, N, bs):
        e = min(s + bs, N)
        cb = cc[s:e].to(device=device, dtype=torch.float32)
        pb = pc[s:e].to(device=device)
        fb = cf[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_t, u_p = model.local_encoder(cb, clip_pad_mask=pb, return_progress=True)
        z_ctx[s:e] = b_t[:, :, :CTX_DIM].half().cpu()
        z_op_raw[s:e] = b_t[:, :, CTX_DIM:].half().cpu()
        if u_prog is not None and u_p is not None:
            u_prog[s:e] = u_p.half().cpu()

        anc = model.encode_d8_anchor_signals(cb, pb, fb, None)
        ctx_e0[s:e] = anc["ctx_reuse"].half().cpu()
        tgt_e0[s:e] = anc["tgt_reuse"].half().cpu()
        g_b, ti_b, _, _ = compute_self_supervised_saliency(
            anc["tgt_reuse"], top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        gate_all[s:e] = g_b.cpu()
        tidx_all[s:e] = ti_b.cpu()

    # Exported z_op applies Active-Cell saliency gate when active_cell_reuse is ON (matching export)
    z_op_exp = (z_op_raw.float() * gate_all.unsqueeze(-1)).half() if model.active_cell_reuse else z_op_raw
    return {
        "z_ctx": z_ctx,
        "z_op_raw": z_op_raw,
        "z_op_exp": z_op_exp,
        "u_prog": u_prog,
        "ctx_e0": ctx_e0,
        "tgt_e0": tgt_e0,
        "gate": gate_all,
        "top_idx": tidx_all,
    }


def _eval_d61_fine_probes_combo(
    feats: Dict[str, torch.Tensor],
    ds: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """D6.1 Part 1 Fine-Grained Execution Linear Probes on Combination variable-duration segments."""
    ch = ds["ch"]
    ep_meta = ds["ep_meta"]
    sp = ch["split_code"]  # 0=train(S5), 1=val, 2=test(Unseen-10)
    is_bib_ch = ch["is_bib"].astype(bool)
    ep_idx_ch = ch["ep_idx"].astype(np.int64)
    # Release-neighborhood window: within ±32 raw frames (1.6s) of t_release (matching D6.1 [m_rel-2..m_rel+1])
    rel_win = ch["dist_to_rel_frames"] <= 32.0
    tr_win = rel_win & (sp < 2)
    te_win = rel_win & (sp == 2)

    Y_tr_win = torch.from_numpy(ch["chunk_targets"][tr_win]).to(device=device, dtype=torch.float32)
    Y_te_win = ch["chunk_targets"][te_win]
    ep_tr_win = ep_idx_ch[tr_win]
    bib_te_win = is_bib_ch[te_win]
    tgt_names_8 = [k for k, _ in CHUNK_TARGETS]
    dyn5_keys = ("obj_goal_dz_cm", "descent_vz_cms", "time_to_release_s", "grip_open_rate_mms", "pre_contact_decel_cms")

    # Release-moment segments on Test Unseen-10 (N = 500, 1 segment per episode -> zero macro-stage shortcut!)
    rel_mom_te = ch["is_rel_moment"] & (sp == 2)
    rm_ep_ids = ep_idx_ch[rel_mom_te]
    rm_task_ids = ch["task_id"][rel_mom_te]
    rm_bib = is_bib_ch[rel_mom_te]
    Y_rm = np.stack([ep_meta[ei]["ep_targets"] for ei in rm_ep_ids], axis=0)  # (500, 7)
    rm_names = [k for k, _ in EP_RELEASE_TARGETS]

    # Deterministic 5-fold episode-disjoint split stratified by task for Release-Moment Resid & PairDiff
    rng = np.random.default_rng(42)
    fold_of = np.zeros(len(rm_ep_ids), dtype=np.int64)
    for t in np.unique(rm_task_ids):
        idx_t = np.flatnonzero(rm_task_ids == t)
        perm_t = rng.permutation(idx_t)
        for j, idx_j in enumerate(perm_t):
            fold_of[idx_j] = j % 5

    out: Dict[str, Any] = {}
    slices = {
        "z_op": feats["z_op_exp"].flatten(1),
        "z_ctx": feats["z_ctx"].flatten(1),
        "full": torch.cat([feats["z_ctx"], feats["z_op_exp"]], dim=-1).flatten(1),
    }

    for sname, X_all in slices.items():
        # 1. Unseen-Task (train+val -> test Unseen-10)
        X_tr = X_all[tr_win].to(device=device, dtype=torch.float32)
        X_te = X_all[te_win].to(device=device, dtype=torch.float32)
        pred_ut, _ = _dual_ridge_cv_predict(X_tr, Y_tr_win, X_te, ep_tr_win)
        m_ut = _metrics_from_preds(Y_te_win, pred_ut, bib_te_win, tgt_names_8)
        bib_dyn5 = float(np.mean([m_ut["bib"]["per_target"][k]["r2"] for k in dyn5_keys]))
        bib_xy_mae = float(m_ut["bib"]["per_target"]["obj_goal_dxy_cm"]["mae"])
        nb_dyn5 = float(np.mean([m_ut["non_bib"]["per_target"][k]["r2"] for k in dyn5_keys]))

        # 2. Release-Moment Within-Task Residual (5-fold ep-disjoint CV, subtracting train-fold task mean)
        X_rm = X_all[rel_mom_te].to(device=device, dtype=torch.float32)
        pred_rm_res = np.zeros_like(Y_rm)
        gt_rm_res = np.zeros_like(Y_rm)
        for f in range(5):
            te_m = fold_of == f
            tr_m = ~te_m
            # Subtract train-fold task means
            t_means = {}
            for t in np.unique(rm_task_ids):
                t_means[int(t)] = Y_rm[tr_m & (rm_task_ids == t)].mean(axis=0)
            ytr_r = np.stack([Y_rm[i] - t_means[int(rm_task_ids[i])] for i in np.flatnonzero(tr_m)], axis=0)
            yte_r = np.stack([Y_rm[i] - t_means[int(rm_task_ids[i])] for i in np.flatnonzero(te_m)], axis=0)
            gt_rm_res[te_m] = yte_r
            p_f, _ = _dual_ridge_cv_predict(
                X_rm[tr_m],
                torch.from_numpy(ytr_r).to(device=device, dtype=torch.float32),
                X_rm[te_m],
                rm_ep_ids[tr_m],
            )
            pred_rm_res[te_m] = p_f
        m_rm = _metrics_from_preds(gt_rm_res, pred_rm_res, rm_bib, rm_names)

        # 3. Within-Task Pair Diff (5-fold ep-disjoint CV on same-task pairs)
        pd_gt_l, pd_pr_l, pd_bib_l = [], [], []
        for f in range(5):
            te_m = fold_of == f
            tr_m = ~te_m
            tr_pairs, te_pairs = [], []
            for t in np.unique(rm_task_ids):
                i_tr = np.flatnonzero(tr_m & (rm_task_ids == t))
                i_te = np.flatnonzero(te_m & (rm_task_ids == t))
                # Sample deterministic pairs per task (up to 60 train pairs, 20 test pairs)
                for a_i in range(len(i_tr)):
                    for b_i in range(a_i + 1, min(len(i_tr), a_i + 4)):
                        tr_pairs.append((int(i_tr[a_i]), int(i_tr[b_i])))
                for a_i in range(len(i_te)):
                    for b_i in range(a_i + 1, len(i_te)):
                        te_pairs.append((int(i_te[a_i]), int(i_te[b_i])))
            ia_tr = np.array([p[0] for p in tr_pairs])
            ib_tr = np.array([p[1] for p in tr_pairs])
            ia_te = np.array([p[0] for p in te_pairs])
            ib_te = np.array([p[1] for p in te_pairs])
            Xp_tr = X_rm[ia_tr] - X_rm[ib_tr]
            Yp_tr = torch.from_numpy(Y_rm[ia_tr] - Y_rm[ib_tr]).to(device=device, dtype=torch.float32)
            Xp_te = X_rm[ia_te] - X_rm[ib_te]
            p_pd, _ = _dual_ridge_cv_predict(Xp_tr, Yp_tr, Xp_te, rm_ep_ids[ia_tr])
            pd_gt_l.append(Y_rm[ia_te] - Y_rm[ib_te])
            pd_pr_l.append(p_pd)
            pd_bib_l.append(rm_bib[ia_te])
        m_pd = _metrics_from_preds(
            np.concatenate(pd_gt_l, axis=0),
            np.concatenate(pd_pr_l, axis=0),
            np.concatenate(pd_bib_l, axis=0),
            rm_names,
        )

        out[sname] = {
            "unseen_task_all8_r2": m_ut["all"]["macro_r2"],
            "unseen_task_bib_dyn5_r2": round(bib_dyn5, 4),
            "unseen_task_bib_xy_mae_cm": round(bib_xy_mae, 3),
            "unseen_task_non_bib_dyn5_r2": round(nb_dyn5, 4),
            "unseen_task_bib_dz_mae_cm": m_ut["bib"]["per_target"]["obj_goal_dz_cm"]["mae"],
            "unseen_task_bib_vz_mae_cms": m_ut["bib"]["per_target"]["descent_vz_cms"]["mae"],
            "release_moment_resid_r2": m_rm["all"]["macro_r2"],
            "within_task_pair_diff_r2": m_pd["all"]["macro_r2"],
        }
    return out


@torch.inference_mode()
def _eval_d63_combo_heldout(
    variant: str,
    model: D8BehaviorModel,
    feats: Dict[str, torch.Tensor],
    ds: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """D6.3 Parts 1, 2, 3 on held-out Combination (`val+test`, 1,170 eps, strictly `d.task != q.task & d.ep != q.ep`)."""
    ch_all = ds["ch"]
    ho_mask = ch_all["split_code"] >= 1  # val (1) + test (2) = 1,170 episodes
    ch = {k: v[ho_mask] for k, v in ch_all.items()}
    N = int(ho_mask.sum())

    z_ctx = feats["z_ctx"][ho_mask].to(device=device, dtype=torch.float32)
    z_op_raw = feats["z_op_raw"][ho_mask].to(device=device, dtype=torch.float32)
    z_op_exp = feats["z_op_exp"][ho_mask].to(device=device, dtype=torch.float32)
    u_prog = feats["u_prog"][ho_mask].to(device=device, dtype=torch.float32) if feats["u_prog"] is not None else None
    ctx_e0 = feats["ctx_e0"][ho_mask].to(device=device, dtype=torch.float32)
    tgt_e0 = feats["tgt_e0"][ho_mask].to(device=device, dtype=torch.float32)
    gate = feats["gate"][ho_mask].to(device=device, dtype=torch.float32)
    tidx = feats["top_idx"][ho_mask].to(device=device, dtype=torch.long)

    tid = ch["task_id"].astype(np.int64)
    ep_id = ch["gid"].astype(np.int64)
    src = ch["src_loc_id"].astype(np.int64)
    gex = ch["goal_exact_id"].astype(np.int64)
    gloc = ch["goal_loc_id"].astype(np.int64)
    gcon = ch["goal_container_id"].astype(np.int64)
    is_bib = ch["is_bib"].astype(bool)
    stage = ch["macro_stage"].astype(np.int64)
    seg_len = ch["len_s4"].astype(np.int64)
    has_next = ch["has_next"].astype(bool)
    rdz = ch["ep_rel_dz_cm"].astype(np.float32)
    rvz = ch["ep_pre_rel_vz_cms"].astype(np.float32)
    t_mid = ch["t_mid"].astype(np.float32)

    gc_names = ds["goal_container_names"]
    ccls = np.array(
        ["black_bowl" if gc_names[int(c)] == "black_bowl" else ("table_region" if gc_names[int(c)].startswith("main_table_") else gc_names[int(c)]) for c in gcon]
    )

    # Geometry stats on held-out segments
    geom_stats = {
        "z_op": _compute_token_geom(z_op_exp),
        "z_ctx": _compute_token_geom(z_ctx),
    }

    # Candidate Coverage Audit on held-out pool (1,170 eps, strictly d.task != q.task)
    uniq_eps_ho = np.unique(ch["ep_idx"])
    ep_cov_ss, ep_cov_ds, ep_cov_bib_ds, ep_cov_nb_ds = [], [], [], []
    ep_cnt_bib_ds, ep_cnt_nb_ds = [], []
    ep_meta = ds["ep_meta"]
    ep_tids = np.array([ep_meta[e]["task_id"] for e in uniq_eps_ho])
    ep_srcs = np.array([ep_meta[e]["src_loc_id"] for e in uniq_eps_ho])
    ep_gexs = np.array([ep_meta[e]["goal_exact_id"] for e in uniq_eps_ho])
    ep_bibs = np.array([ep_meta[e]["is_bib"] for e in uniq_eps_ho])
    for i in range(len(uniq_eps_ho)):
        diff_t = ep_tids != ep_tids[i]
        ss_dg = int((diff_t & (ep_srcs == ep_srcs[i]) & (ep_gexs != ep_gexs[i])).sum())
        ds_sg = int((diff_t & (ep_srcs != ep_srcs[i]) & (ep_gexs == ep_gexs[i])).sum())
        ep_cov_ss.append(ss_dg > 0)
        ep_cov_ds.append(ds_sg > 0)
        if ep_bibs[i]:
            ep_cov_bib_ds.append(ds_sg > 0)
            ep_cnt_bib_ds.append(ds_sg)
        else:
            ep_cov_nb_ds.append(ds_sg > 0)
            ep_cnt_nb_ds.append(ds_sg)

    coverage_stats = {
        "n_heldout_eps": int(len(uniq_eps_ho)),
        "n_heldout_segments": int(N),
        "mean_segs_per_ep": round(float(N / max(len(uniq_eps_ho), 1)), 2),
        "ss_dg_ep_cov": round(float(np.mean(ep_cov_ss)), 4),
        "ds_sg_ep_cov": round(float(np.mean(ep_cov_ds)), 4),
        "bib_ds_sg_ep_cov": round(float(np.mean(ep_cov_bib_ds)), 4),
        "bib_ds_sg_mean_eps": round(float(np.mean(ep_cnt_bib_ds)), 2),
        "non_bib_ds_sg_ep_cov": round(float(np.mean(ep_cov_nb_ds)), 4),
        "non_bib_ds_sg_mean_eps": round(float(np.mean(ep_cnt_nb_ds)), 2),
    }

    # Build routing similarity matrices for channels: `z_op_cos`, `full_cos`, and (if reuse) `router`
    tid_t = torch.from_numpy(tid).to(device)
    valid_xtask = tid_t[:, None] != tid_t[None, :]  # (N, N) — excludes same task & same ep!
    tau_cos = 0.07

    # Precompute active-cell Router projections if active_cell_reuse
    q_cell = k_cell = None
    router_temp = 0.07
    if model.active_cell_reuse:
        rm = model.reuse_module
        router_temp = float(rm.log_temp.exp().clamp(0.05, 0.50).item())
        K_act = TOP_K_ACTIVE_CELLS
        b_ar = torch.arange(N, device=device)[:, None].expand(N, K_act)
        z_act = (z_op_raw * gate.unsqueeze(-1))[b_ar, tidx].reshape(N * K_act, OP_DIM)
        c_flat = tidx.reshape(N * K_act)
        sp_f = c_flat % NUM_PATCHES_4X4
        cam_f = c_flat // NUM_PATCHES_4X4
        z_det = detrend_2d_spatial_position(z_act, sp_f)
        if model.progress_aligned and isinstance(rm, D8AlignedCellReuseModule) and u_prog is not None:
            P_a = u_prog.shape[1]
            u_g = (u_prog * gate[:, None, :, None]).permute(0, 2, 1, 3)  # (N, 32, P, 384)
            u_act = u_g[b_ar, tidx].reshape(N * K_act, P_a, OP_DIM)
            u_det = rm._detrend_progress_cells(u_act, sp_f)
            alpha = rm.prog_route_alpha.clamp(0.0, 1.0)
            pq = rm.prog_q_out(rm.prog_tok_q(u_det).flatten(1))
            pk = rm.prog_k_out(rm.prog_tok_k(u_det).flatten(1))
            q_cell = F.normalize(rm.q_proj(z_det) + alpha * pq + rm.cam_emb(cam_f), dim=-1, eps=1e-6).reshape(N, K_act, -1)
            k_cell = F.normalize(rm.k_proj(z_det) + alpha * pk + rm.cam_emb(cam_f), dim=-1, eps=1e-6).reshape(N, K_act, -1)
        else:
            q_cell = F.normalize(rm.q_proj(z_det) + rm.cam_emb(cam_f), dim=-1, eps=1e-6).reshape(N, K_act, -1)
            k_cell = F.normalize(rm.k_proj(z_det) + rm.cam_emb(cam_f), dim=-1, eps=1e-6).reshape(N, K_act, -1)

    def _eval_channel(ch_name: str) -> Dict[str, Any]:
        # Compute Top-16 cross-task weights W_k (N, 16) and indices idx_k (N, 16)
        if ch_name in ("z_op_cos", "full_cos"):
            X = z_op_exp.flatten(1) if ch_name == "z_op_cos" else torch.cat([z_ctx, z_op_exp], dim=-1).flatten(1)
            Xn = F.normalize(X, dim=-1, eps=1e-6)
            sim = (Xn @ Xn.T) / tau_cos
            sim = sim.masked_fill(~valid_xtask, -1e9)
            top_v, top_i = torch.topk(sim, k=16, dim=-1)
            W_k = torch.softmax(top_v, dim=-1).cpu().numpy()
            I_k = top_i.cpu().numpy()
            # Also store raw cosine for balanced-3 pool evaluation
            raw_sim = (Xn @ Xn.T).cpu().numpy()
        else:
            assert q_cell is not None and k_cell is not None
            # Active-cell routing aggregated to segment-level top-16 weights (exact D6.3 d3_cell protocol)
            K_act = q_cell.shape[1]
            kf = k_cell.reshape(N * K_act, -1)  # (N*8, 256)
            d_seg_of_cell = torch.arange(N, device=device)[:, None].expand(N, K_act).reshape(N * K_act)
            tid_cell = tid_t[d_seg_of_cell]
            W_k = np.zeros((N, 16), dtype=np.float32)
            I_k = np.zeros((N, 16), dtype=np.int64)
            # Also compute segment-level mean-max router affinity for Bal3 switching
            raw_sim = np.zeros((N, N), dtype=np.float32)
            bs_q = 64
            for s in range(0, N, bs_q):
                e = min(s + bs_q, N)
                B_q = e - s
                qf = q_cell[s:e].reshape(B_q * K_act, -1)
                sc = (qf @ kf.T) / router_temp  # (B_q*8, N*8)
                vm = tid_t[s:e, None].expand(B_q, K_act).reshape(B_q * K_act, 1) != tid_cell[None, :]
                sc_m = sc.masked_fill(~vm, -1e9)
                tv, ti = torch.topk(sc_m, k=16, dim=-1)
                wc = torch.softmax(tv, dim=-1)  # (B_q*8, 16)
                # Aggregate cell weights onto donor segments
                w_seg = torch.zeros((B_q, N), device=device, dtype=torch.float32)
                q_row = torch.arange(B_q, device=device)[:, None, None].expand(B_q, K_act, 16).reshape(-1)
                d_col = (ti // K_act).reshape(-1)
                w_seg.index_put_((q_row, d_col), (wc / float(K_act)).reshape(-1), accumulate=True)
                ws_v, ws_i = torch.topk(w_seg, k=16, dim=-1)
                ws_v = ws_v / ws_v.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                W_k[s:e] = ws_v.cpu().numpy()
                I_k[s:e] = ws_i.cpu().numpy()
                # Segment-level max-over-donor-cells mean-over-query-cells score for Bal3
                sc_seg = sc.reshape(B_q, K_act, N, K_act).max(dim=-1).values.mean(dim=1) * router_temp
                raw_sim[s:e] = sc_seg.cpu().numpy()

        # Part 1: Natural-pool Grasp SS_DG, Release DS_SG, Same-Stage, and BiB Container Discrimination
        q_idx = np.arange(N)[:, None]
        d_src = src[I_k]
        d_gex = gex[I_k]
        d_gloc = gloc[I_k]
        d_bib = is_bib[I_k]
        d_st = stage[I_k]
        d_ccls = ccls[I_k]

        ss_dg_m = (d_src == src[:, None]) & (d_gex != gex[:, None])
        ds_sg_m = (d_src != src[:, None]) & (d_gex == gex[:, None])
        same_st_m = (d_st == stage[:, None])
        same_bib_m = (d_bib == is_bib[:, None])
        same_gl_opp_bib = (d_gloc == gloc[:, None]) & (~same_bib_m)
        xloc_same_cont = (d_gloc != gloc[:, None]) & (d_ccls == ccls[:, None])
        sameloc_diff_cont = (d_gloc == gloc[:, None]) & (d_ccls != ccls[:, None])

        w_ss_dg = (W_k * ss_dg_m).sum(axis=1)
        w_ds_sg = (W_k * ds_sg_m).sum(axis=1)
        w_same_st = (W_k * same_st_m).sum(axis=1)
        w_same_bib = (W_k * same_bib_m).sum(axis=1)
        w_sgl_opp = (W_k * same_gl_opp_bib).sum(axis=1)

        gr_m = stage == 1
        rl_m = stage == 3
        bib_rl_m = rl_m & is_bib
        nb_rl_m = rl_m & (~is_bib)

        t1 = I_k[:, 0]
        bib_t1_exact = float((gex[t1[bib_rl_m]] == gex[bib_rl_m]).mean()) if bib_rl_m.any() else 0.0
        bib_t1_same_bib = float((is_bib[t1[bib_rl_m]] == is_bib[bib_rl_m]).mean()) if bib_rl_m.any() else 0.0
        bib_t1_xloc_same = float(((gloc[t1[bib_rl_m]] != gloc[bib_rl_m]) & (ccls[t1[bib_rl_m]] == ccls[bib_rl_m])).mean()) if bib_rl_m.any() else 0.0
        bib_t1_sameloc_diff = float(((gloc[t1[bib_rl_m]] == gloc[bib_rl_m]) & (ccls[t1[bib_rl_m]] != ccls[bib_rl_m])).mean()) if bib_rl_m.any() else 0.0
        rel_t1_abs_dz = float(np.abs(rdz[rl_m] - rdz[t1[rl_m]]).mean()) if rl_m.any() else 0.0
        bib_t1_signed_dz = float((rdz[t1[bib_rl_m]] - rdz[bib_rl_m]).mean()) if bib_rl_m.any() else 0.0
        bib_t1_signed_vz = float((rvz[t1[bib_rl_m]] - rvz[bib_rl_m]).mean()) if bib_rl_m.any() else 0.0

        # Part 2: Trajectory-level Stage Switching (NatAll + Bal3_All)
        # Group segments by held-out episode
        by_ep: Dict[int, List[int]] = defaultdict(list)
        for i in range(N):
            by_ep[int(ch["ep_idx"][i])].append(i)

        # Build deterministic Bal3_All weights for each segment (equal M<=16 per category: SS_DG, DS_SG, DS_DG)
        rng_b = np.random.default_rng(42)
        bal3_w_ss = np.zeros(N, dtype=np.float32)
        bal3_w_ds = np.zeros(N, dtype=np.float32)
        bal3_valid = np.zeros(N, dtype=bool)
        # Pre-index by (src, gex) for speed
        for i in range(N):
            vt = tid != tid[i]
            c_ss = np.flatnonzero(vt & (src == src[i]) & (gex != gex[i]))
            c_ds = np.flatnonzero(vt & (src != src[i]) & (gex == gex[i]))
            c_dd = np.flatnonzero(vt & (src != src[i]) & (gex != gex[i]))
            m_c = min(16, len(c_ss), len(c_ds), len(c_dd))
            if m_c < 1:
                continue
            bal3_valid[i] = True
            p_ss = rng_b.choice(c_ss, size=m_c, replace=False) if len(c_ss) > m_c else c_ss
            p_ds = rng_b.choice(c_ds, size=m_c, replace=False) if len(c_ds) > m_c else c_ds
            p_dd = rng_b.choice(c_dd, size=m_c, replace=False) if len(c_dd) > m_c else c_dd
            cand = np.concatenate([p_ss, p_ds, p_dd])
            sc_c = raw_sim[i, cand] / tau_cos
            sc_c = sc_c - sc_c.max()
            ew = np.exp(sc_c)
            ew = ew / max(float(ew.sum()), 1e-8)
            bal3_w_ss[i] = float(ew[:m_c].sum())
            bal3_w_ds[i] = float(ew[m_c : 2 * m_c].sum())

        nat_src_p, nat_goal_p, nat_flip = [], [], []
        bal_src_p, bal_goal_p, bal_flip, bal_rob_flip = [], [], [], []
        bal_bib_flip, bal_nb_flip = [], []
        in_carry_hits = []
        for ei_k, seg_ids in by_ep.items():
            seg_ids = sorted(seg_ids, key=lambda idx_: int(ch["seg_i"][idx_]))
            sts = np.array([stage[i] for i in seg_ids])
            early = [i for i in seg_ids if stage[i] <= 1]
            late = [i for i in seg_ids if stage[i] >= 3]
            if not early or not late or not all(bal3_valid[i] for i in seg_ids):
                continue
            sp_nat = float(np.mean([w_ss_dg[i] - w_ds_sg[i] for i in early]))
            gp_nat = float(np.mean([w_ds_sg[i] - w_ss_dg[i] for i in late]))
            nat_src_p.append(sp_nat)
            nat_goal_p.append(gp_nat)
            nat_flip.append(sp_nat > 0.0 and gp_nat > 0.0)

            sp_b = float(np.mean([bal3_w_ss[i] - bal3_w_ds[i] for i in early]))
            gp_b = float(np.mean([bal3_w_ds[i] - bal3_w_ss[i] for i in late]))
            bal_src_p.append(sp_b)
            bal_goal_p.append(gp_b)
            fl = (sp_b > 0.0 and gp_b > 0.0)
            bal_flip.append(fl)
            bal_rob_flip.append(sp_b > 0.10 and gp_b > 0.10)
            if ep_meta[ei_k]["is_bib"]:
                bal_bib_flip.append(fl)
            else:
                bal_nb_flip.append(fl)

            # Check zero crossing inside [t_grasp, t_release]
            if fl:
                diff_s = np.array([bal3_w_ss[i] - bal3_w_ds[i] for i in seg_ids])
                ts = np.array([t_mid[i] for i in seg_ids])
                t_g = float(ep_meta[ei_k]["t_grasp"])
                t_r = float(ep_meta[ei_k]["t_release"])
                t_sw = None
                for k_s in range(len(diff_s) - 1):
                    if diff_s[k_s] >= 0.0 and diff_s[k_s + 1] < 0.0:
                        frac = diff_s[k_s] / max(diff_s[k_s] - diff_s[k_s + 1], 1e-6)
                        t_sw = ts[k_s] + frac * (ts[k_s + 1] - ts[k_s])
                        break
                if t_sw is not None:
                    in_carry_hits.append(t_g <= t_sw <= t_r)

        return {
            "nat_grasp_ss_dg_w": round(float(w_ss_dg[gr_m].mean()), 4),
            "nat_grasp_ss_dg_t1": round(float(ss_dg_m[gr_m, 0].mean()), 4),
            "nat_release_ds_sg_w": round(float(w_ds_sg[rl_m].mean()), 4),
            "nat_release_ds_sg_t1": round(float(ds_sg_m[rl_m, 0].mean()), 4),
            "nat_same_stage_w": round(float(w_same_st.mean()), 4),
            "bib_rel_exact_ds_sg_w": round(float(w_ds_sg[bib_rl_m].mean()), 4),
            "bib_rel_same_bib_w": round(float(w_same_bib[bib_rl_m].mean()), 4),
            "bib_rel_samegl_oppbib_w": round(float(w_sgl_opp[bib_rl_m].mean()), 4),
            "bib_rel_t1_exact_pct": round(100.0 * bib_t1_exact, 2),
            "bib_rel_t1_same_bib_pct": round(100.0 * bib_t1_same_bib, 2),
            "bib_rel_t1_xloc_same_cont_pct": round(100.0 * bib_t1_xloc_same, 2),
            "bib_rel_t1_sameloc_diff_cont_pct": round(100.0 * bib_t1_sameloc_diff, 2),
            "rel_t1_abs_drelz_cm": round(rel_t1_abs_dz, 3),
            "bib_rel_t1_signed_drelz_cm": round(bib_t1_signed_dz, 3),
            "bib_rel_t1_signed_dvz_cms": round(bib_t1_signed_vz, 3),
            "bal3_rel_bib_ds_sg_w": round(float(bal3_w_ds[bib_rl_m & bal3_valid].mean()), 4),
            "bal3_rel_nonbib_ds_sg_w": round(float(bal3_w_ds[nb_rl_m & bal3_valid].mean()), 4),
            "nat_switch_score": round(float(np.mean(nat_src_p) + np.mean(nat_goal_p)), 4),
            "nat_flip_strict_pct": round(100.0 * float(np.mean(nat_flip)), 2),
            "bal3_src_pref": round(float(np.mean(bal_src_p)), 4),
            "bal3_goal_pref": round(float(np.mean(bal_goal_p)), 4),
            "bal3_switch_score": round(float(np.mean(bal_src_p) + np.mean(bal_goal_p)), 4),
            "bal3_flip_strict_pct": round(100.0 * float(np.mean(bal_flip)), 2),
            "bal3_flip_robust_pct": round(100.0 * float(np.mean(bal_rob_flip)), 2),
            "bal3_bib_flip_pct": round(100.0 * float(np.mean(bal_bib_flip)), 2),
            "bal3_nonbib_flip_pct": round(100.0 * float(np.mean(bal_nb_flip)), 2),
            "in_carry_switch_pct": round(100.0 * float(np.mean(in_carry_hits)) if in_carry_hits else 0.0, 2),
        }

    channels_out: Dict[str, Any] = {}
    for ch_n in (("z_op_cos", "full_cos", "router") if model.active_cell_reuse else ("z_op_cos", "full_cos")):
        channels_out[ch_n] = _eval_channel(ch_n)

    # Part 3: Donor Necessity, Cross-Speed Reuse Gain, & Forced Role Replacement (for Reuse arms)
    donor_nec_out: Dict[str, Any] = {}
    if model.active_cell_reuse:
        rm = model.reuse_module
        fut_idx = np.flatnonzero(has_next)
        # Use up to 2,500 held-out segments for fast exact active-cell forward_pred audit
        if len(fut_idx) > 2500:
            rng_f = np.random.default_rng(123)
            fut_idx = np.sort(rng_f.choice(fut_idx, size=2500, replace=False))
        fi_t = torch.from_numpy(fut_idx).to(device)
        M = len(fut_idx)
        K_act = TOP_K_ACTIVE_CELLS
        b_ar = torch.arange(M, device=device)[:, None].expand(M, K_act)

        tidx_m = tidx[fi_t]
        z_act = (z_op_raw[fi_t] * gate[fi_t].unsqueeze(-1))[b_ar, tidx_m].reshape(M * K_act, OP_DIM)
        ctx_act = ctx_e0[fi_t][b_ar, tidx_m].reshape(M * K_act, OP_DIM)
        tgt_act = tgt_e0[fi_t][b_ar, tidx_m].reshape(M * K_act, OP_DIM)
        cell_id = tidx_m.reshape(M * K_act)
        tid_c = tid_t[fi_t][:, None].expand(M, K_act).reshape(M * K_act)
        sl_c = torch.from_numpy(seg_len[fut_idx]).to(device)[:, None].expand(M, K_act).reshape(M * K_act)

        NC = M * K_act
        u_act = None
        if model.progress_aligned and isinstance(rm, D8AlignedCellReuseModule) and u_prog is not None:
            P_a = u_prog.shape[1]
            u_g = (u_prog[fi_t] * gate[fi_t][:, None, :, None]).permute(0, 2, 1, 3)
            u_act = u_g[b_ar, tidx_m].reshape(NC, P_a, OP_DIM)

        # Route strictly excluding same-task & same-episode (`tid_c != tid_c`)
        qf = q_cell[fi_t].reshape(NC, -1)
        kf = k_cell[fi_t].reshape(NC, -1)
        inv_temp = 1.0 / router_temp
        z_soft = torch.empty((NC, OP_DIM), device=device, dtype=torch.float32)
        u_soft = torch.empty_like(u_act) if u_act is not None else None
        top1_all = torch.empty((NC,), device=device, dtype=torch.long)
        for s in range(0, NC, 1024):
            e = min(s + 1024, NC)
            sc = (qf[s:e] @ kf.T) * inv_temp
            vm = tid_c[s:e, None] != tid_c[None, :]
            sc = sc.masked_fill(~vm, -1e9)
            tv, ti = torch.topk(sc, k=16, dim=-1)
            w = torch.softmax(tv, dim=-1)
            z_soft[s:e] = torch.einsum("bk,bkd->bd", w, z_act[ti])
            if u_soft is not None and u_act is not None:
                u_soft[s:e] = torch.einsum("bk,bkpd->bpd", w, u_act[ti])
            top1_all[s:e] = ti[:, 0]

        perm_s = torch.randperm(NC, device=device)
        z_t1 = z_act[top1_all]
        z_shuf = z_act[perm_s]

        if u_act is not None and isinstance(rm, D8AlignedCellReuseModule) and u_soft is not None:
            z_soft_in, A_s = rm.warp_and_fuse_donor(z_soft, u_act, u_soft)
            z_t1_in, _ = rm.warp_and_fuse_donor(z_t1, u_act, u_act[top1_all])
            z_self_in, _ = rm.warp_and_fuse_donor(z_act, u_act, u_act)
            z_shuf_in, _ = rm.warp_and_fuse_donor(z_shuf, u_act, u_act[perm_s])
            align_diag = float(torch.diagonal(A_s, dim1=-2, dim2=-1).mean().item())
        else:
            z_soft_in, z_t1_in, z_self_in, z_shuf_in = z_soft, z_t1, z_act, z_shuf
            align_diag = None

        def _eval_pred(z_in: torch.Tensor) -> Tuple[np.ndarray, float]:
            losses = torch.empty(NC, device=device, dtype=torch.float32)
            mse_s = 0.0
            for s in range(0, NC, 2048):
                e = min(s + 2048, NC)
                p = rm.forward_pred(ctx_act[s:e], z_in[s:e], cell_id[s:e])
                losses[s:e] = rm.per_cell_pred_loss(p, tgt_act[s:e])
                mse_s += float((p - tgt_act[s:e]).square().mean(dim=-1).sum().item())
            var_t = float((tgt_act - tgt_act.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())
            return losses.cpu().numpy(), 1.0 - (mse_s / NC) / var_t

        l_null, r2_null = _eval_pred(torch.zeros_like(z_act))
        l_self, r2_self = _eval_pred(z_self_in)
        l_soft, r2_soft = _eval_pred(z_soft_in)
        l_t1, r2_t1 = _eval_pred(z_t1_in)
        l_shuf, r2_shuf = _eval_pred(z_shuf_in)

        # Cross-speed vs same-speed Top-1 donor necessity (|L_q - L_d| >= 3 vs <= 1 s4-frames)
        dl_np = (sl_c - sl_c[top1_all]).abs().cpu().numpy()
        xspd_m = dl_np >= 3
        sspd_m = dl_np <= 1

        donor_nec_out = {
            "n_cells": int(NC),
            "null_loss": round(float(l_null.mean()), 5),
            "null_r2": round(float(r2_null), 4),
            "self_r2": round(float(r2_self), 4),
            "self_gain_vs_null": round(float((l_null - l_self).mean()), 5),
            "soft_r2": round(float(r2_soft), 4),
            "soft_gain_vs_null": round(float((l_null - l_soft).mean()), 5),
            "soft_gain_vs_shuf": round(float((l_shuf - l_soft).mean()), 5),
            "top1_r2": round(float(r2_t1), 4),
            "top1_gain_vs_null": round(float((l_null - l_t1).mean()), 5),
            "top1_gain_vs_shuf": round(float((l_shuf - l_t1).mean()), 5),
            "shuf_loss": round(float(l_shuf.mean()), 5),
            "shuf_r2": round(float(r2_shuf), 4),
            "xspeed_ge3s4_frac": round(float(xspd_m.mean()), 4),
            "xspeed_ge3s4_gain_vs_null": round(float((l_null[xspd_m] - l_t1[xspd_m]).mean()) if xspd_m.any() else 0.0, 5),
            "xspeed_ge3s4_gain_vs_shuf": round(float((l_shuf[xspd_m] - l_t1[xspd_m]).mean()) if xspd_m.any() else 0.0, 5),
            "samespeed_le1s4_gain_vs_null": round(float((l_null[sspd_m] - l_t1[sspd_m]).mean()) if sspd_m.any() else 0.0, 5),
            "align_diag_mass": round(align_diag, 4) if align_diag is not None else None,
        }

    return {
        "geometry": geom_stats,
        "coverage": coverage_stats,
        "channels": channels_out,
        "donor_necessity": donor_nec_out,
    }


@torch.inference_mode()
def _eval_chain_val_varseg(
    variant: str,
    model: D8BehaviorModel,
    seg_lookup: FrozenSegmentLookup,
    device: torch.device,
    max_eps: int = 500,
) -> Dict[str, Any]:
    """Evaluate Goal Chain Val (500 stratified val eps) geometry, xSc/xObj retrieval & cross-speed Reuse Gain."""
    with open(D8_PHASE0_DIR / "phase0_val_gt.pkl", "rb") as f:
        gt_eps = pickle.load(f)["benchmarks"]["chain"]["episodes"]
    all_val_gids = sorted(gt_eps.keys())
    rng = np.random.default_rng(42)
    by_sg = defaultdict(list)
    for g in all_val_gids:
        by_sg[gt_eps[g]["split_group"]].append(g)
    sel_gids: List[int] = []
    for _, gl in sorted(by_sg.items()):
        k_t = max(1, int(round(max_eps * len(gl) / len(all_val_gids))))
        sel_gids.extend(sorted(rng.choice(gl, size=min(k_t, len(gl)), replace=False).tolist()))
    sel_gids = sorted(sel_gids)[:max_eps]

    p4_idx = P4x4ShardIndex(
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR, s4_cache_dir=DINOV2_S4_CACHE_DIR, benchmark="chain"
    )
    p4_t, p4_loc = p4_idx.load_episodes_to_gpu(sel_gids, device=torch.device("cpu"))
    L_max = int(seg_lookup.max_seg_len_s4)

    total_segs = sum(len(seg_lookup.get_spans(g)) for g in sel_gids)
    cc = torch.zeros((total_segs, L_max, 2, 16, 768), dtype=torch.float16)
    pc = torch.ones((total_segs, L_max), dtype=torch.bool)
    cf = torch.empty((total_segs, CHUNK_FRAMES_S4, 2, 16, 768), dtype=torch.float16)
    step4 = torch.arange(CHUNK_FRAMES_S4, dtype=torch.long)

    s_gid, s_lay, s_cat, s_kin, s_len, s_has_fut, s_disp = [], [], [], [], [], [], []
    ptr = 0
    for g in sel_gids:
        ep = gt_eps[g]
        T = int(ep["T"])
        off, ln = p4_loc[g]
        ep_x = p4_t[off : off + ln]
        for a, b in seg_lookup.get_spans(g):
            sl = b - a
            cc[ptr, :sl] = ep_x[a:b]
            pc[ptr, :sl] = False
            cf[ptr] = ep_x[(b + step4).clamp_max(ln - 1)]
            a_r, b_r = min(4 * a, T - 1), max(min(4 * b, T), min(4 * a + 1, T))
            ks = ep["kin_stage_20hz"][a_r:b_r]
            vals, cnts = np.unique(ks, return_counts=True)
            s_kin.append(int(vals[int(np.argmax(cnts))]))
            cats = ep["s4_obj_cat"][a:b]
            cu, cc_ = np.unique(cats, return_counts=True)
            s_cat.append(str(cu[int(np.argmax(cc_))]))
            s_gid.append(g)
            s_lay.append(int(ep["layout"]))
            s_len.append(sl)
            s_has_fut.append(bool(b < ln))
            s_disp.append((ep["ee_pos_20hz"][b_r - 1] - ep["ee_pos_20hz"][a_r]).astype(np.float32))
            ptr += 1
    del p4_t

    z_ctx = torch.empty((total_segs, 32, CTX_DIM), dtype=torch.float16)
    z_op_raw = torch.empty((total_segs, 32, OP_DIM), dtype=torch.float16)
    u_prog = torch.empty((total_segs, 4, 32, OP_DIM), dtype=torch.float16) if model.progress_aligned else None
    ctx_e0 = torch.empty((total_segs, 32, OP_DIM), dtype=torch.float16)
    tgt_e0 = torch.empty((total_segs, 32, OP_DIM), dtype=torch.float16)
    gate = torch.empty((total_segs, 32), dtype=torch.float32)
    tidx = torch.empty((total_segs, TOP_K_ACTIVE_CELLS), dtype=torch.long)

    for s in range(0, total_segs, 128):
        e = min(s + 128, total_segs)
        cb = cc[s:e].to(device=device, dtype=torch.float32)
        pb = pc[s:e].to(device=device)
        fb = cf[s:e].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b_t, u_p = model.local_encoder(cb, clip_pad_mask=pb, return_progress=True)
        z_ctx[s:e] = b_t[:, :, :CTX_DIM].half().cpu()
        z_op_raw[s:e] = b_t[:, :, CTX_DIM:].half().cpu()
        if u_prog is not None and u_p is not None:
            u_prog[s:e] = u_p.half().cpu()
        anc = model.encode_d8_anchor_signals(cb, pb, fb, None)
        ctx_e0[s:e] = anc["ctx_reuse"].half().cpu()
        tgt_e0[s:e] = anc["tgt_reuse"].half().cpu()
        g_b, ti_b, _, _ = compute_self_supervised_saliency(
            anc["tgt_reuse"], top_k=TOP_K_ACTIVE_CELLS, bg_floor=BG_SALIENCY_FLOOR
        )
        gate[s:e] = g_b.cpu()
        tidx[s:e] = ti_b.cpu()

    z_op_exp = (z_op_raw.float() * gate.unsqueeze(-1)).to(device) if model.active_cell_reuse else z_op_raw.float().to(device)
    z_ctx_d = z_ctx.float().to(device)
    geom = {"z_op": _compute_token_geom(z_op_exp), "z_ctx": _compute_token_geom(z_ctx_d)}

    # Cross-Scene & Cross-Object retrieval
    gid_t = torch.tensor(s_gid, device=device)
    lay_t = torch.tensor(s_lay, device=device)
    cat_v = {c: i for i, c in enumerate(sorted(set(s_cat)))}
    cat_t = torch.tensor([cat_v[c] for c in s_cat], device=device)
    kin_np = np.asarray(s_kin, dtype=np.int64)
    disp_np = np.stack(s_disp, axis=0)
    dn = disp_np / np.maximum(np.linalg.norm(disp_np, axis=-1, keepdims=True), 1e-6)

    ret_out: Dict[str, Any] = {}
    for ch_n, X in (("z_op", z_op_exp.flatten(1)), ("full", torch.cat([z_ctx_d, z_op_exp], dim=-1).flatten(1))):
        Xn = F.normalize(X, dim=-1, eps=1e-6)
        sim = Xn @ Xn.T
        diff_ep = gid_t[:, None] != gid_t[None, :]
        t1_xsc = sim.masked_fill(~(diff_ep & (lay_t[:, None] != lay_t[None, :])), -1e9).argmax(dim=-1).cpu().numpy()
        t1_xobj = sim.masked_fill(~(diff_ep & (cat_t[:, None] != cat_t[None, :])), -1e9).argmax(dim=-1).cpu().numpy()
        cos_xsc = (dn * dn[t1_xsc]).sum(axis=-1)
        cos_xobj = (dn * dn[t1_xobj]).sum(axis=-1)
        ret_out[ch_n] = {
            "xsc_stage_t1": round(float(np.mean(kin_np == kin_np[t1_xsc])), 4),
            "xsc_beh_t1": round(float(np.mean((kin_np == kin_np[t1_xsc]) & (cos_xsc >= 0.50))), 4),
            "xsc_motion_cos": round(float(cos_xsc.mean()), 4),
            "xobj_stage_t1": round(float(np.mean(kin_np == kin_np[t1_xobj])), 4),
            "xobj_beh_t1": round(float(np.mean((kin_np == kin_np[t1_xobj]) & (cos_xobj >= 0.50))), 4),
        }

    # Active-Cell Donor Necessity & Cross-Speed Gain on Chain Val
    dn_out: Dict[str, Any] = {}
    if model.active_cell_reuse:
        rm = model.reuse_module
        fut_idx = np.flatnonzero(np.asarray(s_has_fut, dtype=bool))
        if len(fut_idx) > 2000:
            fut_idx = np.sort(np.random.default_rng(123).choice(fut_idx, size=2000, replace=False))
        fi_t = torch.from_numpy(fut_idx).to(device)
        M = len(fut_idx)
        K_act = TOP_K_ACTIVE_CELLS
        b_ar = torch.arange(M, device=device)[:, None].expand(M, K_act)
        tidx_m = tidx[fut_idx].to(device)
        z_act = (z_op_raw[fut_idx].to(device).float() * gate[fut_idx].to(device).unsqueeze(-1))[b_ar, tidx_m].reshape(M * K_act, OP_DIM)
        ctx_act = ctx_e0[fut_idx].to(device).float()[b_ar, tidx_m].reshape(M * K_act, OP_DIM)
        tgt_act = tgt_e0[fut_idx].to(device).float()[b_ar, tidx_m].reshape(M * K_act, OP_DIM)
        cell_id = tidx_m.reshape(M * K_act)
        ep_c = gid_t[fi_t][:, None].expand(M, K_act).reshape(M * K_act)
        sl_c = torch.tensor(s_len, device=device)[fi_t][:, None].expand(M, K_act).reshape(M * K_act)
        NC = M * K_act
        sp_f = cell_id % NUM_PATCHES_4X4
        cam_f = cell_id // NUM_PATCHES_4X4
        z_det = detrend_2d_spatial_position(z_act, sp_f)
        u_act = None
        if model.progress_aligned and isinstance(rm, D8AlignedCellReuseModule) and u_prog is not None:
            P_a = u_prog.shape[1]
            u_g = (u_prog[fut_idx].to(device).float() * gate[fut_idx].to(device)[:, None, :, None]).permute(0, 2, 1, 3)
            u_act = u_g[b_ar, tidx_m].reshape(NC, P_a, OP_DIM)
            u_det = rm._detrend_progress_cells(u_act, sp_f)
            alpha = rm.prog_route_alpha.clamp(0.0, 1.0)
            qf = F.normalize(rm.q_proj(z_det) + alpha * rm.prog_q_out(rm.prog_tok_q(u_det).flatten(1)) + rm.cam_emb(cam_f), dim=-1, eps=1e-6)
            kf = F.normalize(rm.k_proj(z_det) + alpha * rm.prog_k_out(rm.prog_tok_k(u_det).flatten(1)) + rm.cam_emb(cam_f), dim=-1, eps=1e-6)
        else:
            qf = F.normalize(rm.q_proj(z_det) + rm.cam_emb(cam_f), dim=-1, eps=1e-6)
            kf = F.normalize(rm.k_proj(z_det) + rm.cam_emb(cam_f), dim=-1, eps=1e-6)

        inv_temp = 1.0 / float(rm.log_temp.exp().clamp(0.05, 0.50).item())
        z_soft = torch.empty((NC, OP_DIM), device=device, dtype=torch.float32)
        u_soft = torch.empty_like(u_act) if u_act is not None else None
        top1_all = torch.empty((NC,), device=device, dtype=torch.long)
        for s in range(0, NC, 1024):
            e = min(s + 1024, NC)
            sc = (qf[s:e] @ kf.T) * inv_temp
            sc = sc.masked_fill(ep_c[s:e, None] == ep_c[None, :], -1e9)
            tv, ti = torch.topk(sc, k=16, dim=-1)
            w = torch.softmax(tv, dim=-1)
            z_soft[s:e] = torch.einsum("bk,bkd->bd", w, z_act[ti])
            if u_soft is not None and u_act is not None:
                u_soft[s:e] = torch.einsum("bk,bkpd->bpd", w, u_act[ti])
            top1_all[s:e] = ti[:, 0]

        perm_s = torch.randperm(NC, device=device)
        if u_act is not None and isinstance(rm, D8AlignedCellReuseModule) and u_soft is not None:
            z_soft_in, _ = rm.warp_and_fuse_donor(z_soft, u_act, u_soft)
            z_t1_in, _ = rm.warp_and_fuse_donor(z_act[top1_all], u_act, u_act[top1_all])
            z_shuf_in, _ = rm.warp_and_fuse_donor(z_act[perm_s], u_act, u_act[perm_s])
        else:
            z_soft_in, z_t1_in, z_shuf_in = z_soft, z_act[top1_all], z_act[perm_s]

        var_t = float((tgt_act - tgt_act.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item())

        def _ep(zin):
            ls = torch.empty(NC, device=device)
            ms = 0.0
            for s in range(0, NC, 2048):
                e = min(s + 2048, NC)
                p = rm.forward_pred(ctx_act[s:e], zin[s:e], cell_id[s:e])
                ls[s:e] = rm.per_cell_pred_loss(p, tgt_act[s:e])
                ms += float((p - tgt_act[s:e]).square().mean(dim=-1).sum().item())
            return ls.cpu().numpy(), 1.0 - (ms / NC) / var_t

        ln_, r2_n = _ep(torch.zeros_like(z_act))
        ls_, r2_s = _ep(z_soft_in)
        lt_, r2_t = _ep(z_t1_in)
        lf_, r2_f = _ep(z_shuf_in)
        dl = (sl_c - sl_c[top1_all]).abs().cpu().numpy()
        xm, sm = dl >= 3, dl <= 1
        dn_out = {
            "null_r2": round(float(r2_n), 4),
            "soft_r2": round(float(r2_s), 4),
            "top1_r2": round(float(r2_t), 4),
            "shuf_r2": round(float(r2_f), 4),
            "soft_gain_vs_null": round(float((ln_ - ls_).mean()), 5),
            "soft_gain_vs_shuf": round(float((lf_ - ls_).mean()), 5),
            "xspeed_ge3s4_frac": round(float(xm.mean()), 4),
            "xspeed_ge3s4_gain_vs_null": round(float((ln_[xm] - lt_[xm]).mean()) if xm.any() else 0.0, 5),
            "samespeed_le1s4_gain_vs_null": round(float((ln_[sm] - lt_[sm]).mean()) if sm.any() else 0.0, 5),
        }

    return {
        "n_episodes": len(sel_gids),
        "n_segments": total_segs,
        "geometry": geom,
        "retrieval": ret_out,
        "donor_necessity": dn_out,
    }


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D8 Phase 2 D6.1 + D6.3 Offline Diagnostics")
    p.add_argument("--variants", nargs="+", default=["d8_lam", "d8_reuse", "d8_aligned"])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--seg-cache", type=Path, default=DEFAULT_SEG_CACHE)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seg_lookup = FrozenSegmentLookup(args.seg_cache)

    t0 = time.monotonic()
    print("[D8Diag] Building Combination variable-duration segment dataset (1,539 eps)...", flush=True)
    combo_ds = build_combo_varseg_dataset(seg_lookup, device)

    out_path = D8_DIAG_DIR / f"d8_d61_d63_diag_seed{args.seed}.json"
    summary: Dict[str, Any] = json.loads(out_path.read_text()) if out_path.is_file() else {"variants": {}}

    for v in args.variants:
        t_v = time.monotonic()
        print(f"\n=== [D8Diag:{v}] Loading EMA model & running D6.1 + D6.3 diagnostics ===", flush=True)
        model = load_d8_full_model_ema(v, args.seed, device)
        c_feats = extract_d8_features_for_combo(model, combo_ds, device)
        d61_res = _eval_d61_fine_probes_combo(c_feats, combo_ds, device)
        d63_res = _eval_d63_combo_heldout(v, model, c_feats, combo_ds, device)
        chain_res = _eval_chain_val_varseg(v, model, seg_lookup, device, max_eps=500)
        summary["variants"][v] = {
            "label": VARIANT_SPECS[v]["label"],
            "combination_d61_fine_probes": d61_res,
            "combination_d63_reuse_switching": d63_res,
            "chain_val_varseg": chain_res,
            "elapsed_sec": round(time.monotonic() - t_v, 1),
        }
        del model, c_feats
        torch.cuda.empty_cache()

        zop_c = d63_res["channels"]["z_op_cos"]
        dn_c = d63_res["donor_necessity"]
        print(
            f"[D8Diag:{v}] Combo z_op: GrpSS={zop_c['nat_grasp_ss_dg_w']*100:.1f}% RelDS={zop_c['nat_release_ds_sg_w']*100:.1f}% "
            f"Bal3Sw={zop_c['bal3_switch_score']:+.3f} (Flip={zop_c['bal3_flip_strict_pct']:.1f}%) "
            f"BiB SameBiB={zop_c['bib_rel_same_bib_w']*100:.1f}% | "
            f"D6.1 full All8={d61_res['full']['unseen_task_all8_r2']:.3f} BiB_dyn5={d61_res['full']['unseen_task_bib_dyn5_r2']:.3f} "
            f"RelMomRes={d61_res['full']['release_moment_resid_r2']:.3f}",
            flush=True,
        )
        if dn_c:
            print(
                f"  DonorNec Combo: SoftR2={dn_c['soft_r2']:.3f} Null={dn_c['null_r2']:.3f} Shuf={dn_c['shuf_r2']:.3f} "
                f"Gain={dn_c['soft_gain_vs_null']:+.4f} xSpdGain={dn_c['xspeed_ge3s4_gain_vs_null']:+.4f}",
                flush=True,
            )
        ch_r = chain_res["retrieval"]["z_op"]
        print(
            f"  Chain Val z_op: xScStg={ch_r['xsc_stage_t1']*100:.1f}% xScBeh={ch_r['xsc_beh_t1']*100:.1f}% "
            f"xObjBeh={ch_r['xobj_beh_t1']*100:.1f}% eRank={chain_res['geometry']['z_op']['erank_tok']}",
            flush=True,
        )
        atomic_write_json(summary, out_path)

    summary["total_elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(summary, out_path)
    print(f"\n[D8Diag] Saved {out_path} in {summary['total_elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
