#!/usr/bin/env python3
"""Step 1 — Frozen E0 Target Audit for E38 (Context-Conditioned Dynamic Reuse).

Audits the proposed Future Dynamic Target:
    y_t = sg[E_0(V_{t+16}) - 0.5 * E_0(S(V_{t+16}))]
against E37's first-difference target:
    Δz_t^0 = sg[E_0(V_{t+16}) - E_0(V_t)]
and reference targets on the frozen Stage-1 Anchor E0 (stage1_4000.pt, sha=e0f56fbaf623d537).

Evaluates:
  1. Geometry (Effective Rank, Anisotropy, Uniformity, RMS, Mean-Reversion cos(target, -z0))
  2. Context vs Dynamic predictability headroom (5-fold episode-disjoint Ridge R^2)
  3. 1,536 x 1,536 Pairwise Physical Relevance vs Visual/Temporal-Visual Bias
     (Query-wise Spearman, Partial Spearman, 5-fold CV 3-Way Venn Variance Decomposition,
      Top-16 Target-Cosine Physical Purity ceiling)
  4. Linear Probes on Future Window & Current Window GT (Motion R^2, Obj Motion R^2, Stage F1, Grip Acc)
  5. LIBERO Chain val_v100 Retrieval & Probes for E0 Raw vs Dynamic-only vs Dynamic+Context
  6. 60K Train-Bank RMS scale calibration for y_t (exact parity with E37 delta_z0_rms)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e9 import DEFAULT_DENSE_CACHE_DIR
from e12.eval_suite import _ridge_fit_predict
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import compute_macro_f1, encode_all_segments, fit_gpu_linear_classifier
from e32 import E32_CACHE_DIR, E32_PAIRS_DIR
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    compute_spectral_and_collapse_stats,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
)
from e37 import OP_DIM, Z_OP_DIM
from e37.data import DEFAULT_PER_RANK_SPLITS, E37MultiSourceDataBank
from e37.edge_audit import AUDIT_BANK_NPZ, AUDIT_CLIPS_NPZ
from e37.edge_audit.exp_a_anchor_mechanism import _cos_xy
from e37.edge_audit.exp_a_attribution import (
    _bootstrap_mean_ci,
    _querywise_partial_spearman,
    _row_ranks_torch,
    _standardize_within_query,
    _venn_3way_decomposition,
)
from e37.edge_audit.exp_c_mutual_hub import _topk_mask
from e37.edge_audit.pairwise_features import MACRO_GROUPS_PHYS, build_pairwise_feature_dict
from e37.eval_repr import load_e37_encoder_and_optional_model
from e37.model import module_sha256
from e37.pretrain import _compute_geom_torch
from e37_metric_calibration.diag_visual_decouple import encode_static_twins

from e38 import (
    E37_STAGE1_CKPT,
    E38_TARGET_AUDIT_DIR,
    EXPECTED_E0_SHA256,
    STATIC_ALPHA,
    ensure_dirs,
)


def make_static_twin_torch(
    clip: torch.Tensor, pad: torch.Tensor | None = None
) -> torch.Tensor:
    """Repeat initial frame v_0 across all L timesteps, preserving exact valid padding."""
    st = clip[:, :1, :, :].expand_as(clip).clone()
    if pad is not None and pad.any():
        st = st.masked_fill(pad[:, :, None, None], 0.0)
    return st


@torch.inference_mode()
def encode_zop_clips(
    enc: torch.nn.Module,
    clips_np: np.ndarray,
    device: torch.device,
    *,
    static_twin: bool = False,
    first_k: int | None = None,
    batch_size: int = 128,
) -> torch.Tensor:
    outs = []
    N = len(clips_np)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        x = torch.from_numpy(clips_np[s:e]).to(device=device, dtype=torch.float32)
        if static_twin:
            x = make_static_twin_torch(x, None)
        elif first_k is not None:
            x = x[:, :first_k]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b = enc(x, clip_pad_mask=None)
        outs.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
    return torch.cat(outs, dim=0)


def _r2_np(pred: np.ndarray, gt: np.ndarray) -> float:
    var = float(((gt - gt.mean(axis=0, keepdims=True)) ** 2).mean())
    return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))


def _kfold_ridge_r2(
    X: np.ndarray, Y: np.ndarray, folds: np.ndarray, device: torch.device
) -> float:
    preds = np.zeros_like(Y, dtype=np.float32)
    for f in range(5):
        te = folds == f
        tr = ~te
        p, _ = _ridge_fit_predict(X[tr], Y[tr], X[te], device=device)
        preds[te] = p
    return _r2_np(preds, Y)


def _kfold_linear_cls(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray, num_classes: int, device: torch.device
) -> Dict[str, float]:
    preds = np.zeros_like(y, dtype=np.int64)
    for f in range(5):
        te = folds == f
        tr = ~te
        preds[te] = fit_gpu_linear_classifier(
            X[tr], y[tr], X[te], num_classes, device, steps=400, lr=0.05, wd=1e-3, seed=42 + f
        )
    acc = float(np.mean(preds == y) * 100.0)
    f1 = float(compute_macro_f1(y, preds, num_classes) * 100.0)
    return {"acc_pct": round(acc, 2), "macro_f1_pct": round(f1, 2)}


def _topk_purity(
    cos_mat: np.ndarray,
    feats: Dict[str, np.ndarray],
    bank: Dict[str, np.ndarray],
    k: int = 16,
) -> Dict[str, float]:
    mask = _topk_mask(cos_mat, k)
    qi, dj = np.nonzero(mask)
    cur_traj = feats["cur_traj_cos"][qi, dj]
    fut_traj = feats["fut_traj_cos"][qi, dj]
    same_st = feats["same_stage"][qi, dj] > 0.5
    same_fst = feats["same_fut_stage"][qi, dj] > 0.5
    same_gb = feats["same_grip_bin"][qi, dj] > 0.5
    same_sc = feats["same_scene"][qi, dj] > 0.5
    same_ds = feats["same_dataset"][qi, dj] > 0.5

    cur_match = same_st & same_gb & (cur_traj > 0.35)
    fut_match = same_fst & (fut_traj > 0.35)
    both_match = cur_match & fut_match

    xsc_mask = ~same_sc
    xsc_cur = float(cur_match[xsc_mask].mean() * 100.0) if xsc_mask.any() else float("nan")
    xsc_fut = float(fut_match[xsc_mask].mean() * 100.0) if xsc_mask.any() else float("nan")
    return {
        "cur_match_pct": round(100.0 * float(cur_match.mean()), 2),
        "fut_match_pct": round(100.0 * float(fut_match.mean()), 2),
        "both_match_pct": round(100.0 * float(both_match.mean()), 2),
        "xscene_cur_match_pct": round(xsc_cur, 2),
        "xscene_fut_match_pct": round(xsc_fut, 2),
        "same_stage_pct": round(100.0 * float(same_st.mean()), 2),
        "same_fut_stage_pct": round(100.0 * float(same_fst.mean()), 2),
        "same_scene_pct": round(100.0 * float(same_sc.mean()), 2),
        "same_dataset_pct": round(100.0 * float(same_ds.mean()), 2),
        "vis_ext_cos": round(float(feats["vis_ext_cos"][qi, dj].mean()), 4),
        "vis_wrist_cos": round(float(feats["vis_wrist_cos"][qi, dj].mean()), 4),
    }


@torch.inference_mode()
def calibrate_train_target_rms(
    anchor_enc: torch.nn.Module, device: torch.device, seed: int = 38000
) -> Dict[str, float]:
    """Calibrate exact RMS scale of y_t and dz0 on 60K train clips (8 batches of B=256)."""
    bank = E37MultiSourceDataBank(warm_page_cache=False)
    rngs = [np.random.default_rng(seed + i) for i in range(4)]
    splits = tuple(2 * x for x in DEFAULT_PER_RANK_SPLITS)  # global B=256

    acc = {k: [0.0, 0.0] for k in ("dz0_e37", "y_e38_a0.5", "z0_fut", "d0_curr_a0.5", "c0_static")}
    anchor_enc.eval()
    for _ in range(8):
        batch = bank.sample_batch(splits, rngs, device)
        cc = batch["clip_curr"].float()
        pc = batch["pad_curr"]
        cf = batch["clip_fut"].float()
        pf = batch["pad_fut"]
        sc = make_static_twin_torch(cc, pc)
        sf = make_static_twin_torch(cf, pf)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            zc = anchor_enc(cc, clip_pad_mask=pc)[:, :, :OP_DIM].float().reshape(cc.shape[0], Z_OP_DIM)
            zf = anchor_enc(cf, clip_pad_mask=pf)[:, :, :OP_DIM].float().reshape(cf.shape[0], Z_OP_DIM)
            cs = anchor_enc(sc, clip_pad_mask=pc)[:, :, :OP_DIM].float().reshape(cc.shape[0], Z_OP_DIM)
            cf_s = anchor_enc(sf, clip_pad_mask=pf)[:, :, :OP_DIM].float().reshape(cf.shape[0], Z_OP_DIM)
        vecs = {
            "dz0_e37": zf - zc,
            "y_e38_a0.5": zf - STATIC_ALPHA * cf_s,
            "z0_fut": zf,
            "d0_curr_a0.5": zc - STATIC_ALPHA * cs,
            "c0_static": cs,
        }
        for k, v in vecs.items():
            acc[k][0] += float(v.double().square().sum().item())
            acc[k][1] += float(v.numel())
    return {k: round(math.sqrt(s / max(n, 1.0)), 6) for k, (s, n) in acc.items()}


def main() -> None:
    t0 = time.monotonic()
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[E38 Target Audit] Loading frozen Stage-1 E0 from {E37_STAGE1_CKPT} on {device}...", flush=True)
    _, fm, _ = load_e37_encoder_and_optional_model(E37_STAGE1_CKPT, device)
    assert fm is not None and bool(fm.anchor_frozen_ready.item()), "Missing frozen anchor E0!"
    e0 = fm.anchor_encoder
    e0.eval()
    e0_sha = module_sha256(e0)
    assert e0_sha == EXPECTED_E0_SHA256, f"Anchor SHA mismatch: {e0_sha} != {EXPECTED_E0_SHA256}"
    print(f"  Verified frozen Anchor E0 sha={e0_sha} | E37 delta_z0_rms={float(fm.delta_z0_rms.item()):.6f}", flush=True)

    # 1. Load 1,536 held-out Edge Audit Bank (strictly non-overlapping curr & fut windows!)
    clips = np.load(AUDIT_CLIPS_NPZ, allow_pickle=False)
    clip_curr = clips["clip_curr"]  # (1536, 16, 2, 768)
    clip_fut = clips["clip_fut"]    # (1536, 16, 2, 768)
    bank = np.load(AUDIT_BANK_NPZ, allow_pickle=False)
    ds_id = bank["ds_id"]
    N = len(ds_id)
    feats, composites = build_pairwise_feature_dict()

    # Encode all E0 representations on 1,536 bank
    z0_curr = encode_zop_clips(e0, clip_curr, device)
    z0_fut = encode_zop_clips(e0, clip_fut, device)
    c0_curr = encode_zop_clips(e0, clip_curr, device, static_twin=True)
    c0_fut = encode_zop_clips(e0, clip_fut, device, static_twin=True)
    ctx0_2f = encode_zop_clips(e0, clip_curr, device, first_k=2)

    dz0_e37 = z0_fut - z0_curr
    y_e38_a05 = z0_fut - 0.5 * c0_fut
    y_a08 = z0_fut - 0.8 * c0_fut
    y_a10 = z0_fut - 1.0 * c0_fut
    d0_curr_a05 = z0_curr - 0.5 * c0_curr

    # Self-geometry & Context similarity
    z0_u = F.normalize(z0_curr, dim=-1, eps=1e-6)
    d0_u = F.normalize(d0_curr_a05, dim=-1, eps=1e-6)
    c0_u = F.normalize(c0_curr, dim=-1, eps=1e-6)
    ctx2_u = F.normalize(ctx0_2f, dim=-1, eps=1e-6)
    ctx_cos_c0_vs_2f = float((c0_u * ctx2_u).sum(dim=-1).mean().item())

    candidates: Dict[str, torch.Tensor] = {
        "dz0_e37": dz0_e37,
        "y_e38_a0.5": y_e38_a05,
        "z0_fut_raw": z0_fut,
        "y_a0.8": y_a08,
        "y_a1.0": y_a10,
        "z0_curr_raw": z0_curr,
        "d0_curr_a0.5": d0_curr_a05,
        "c0_static": c0_curr,
    }

    # Stratified 5-fold query IDs (exact match to exp_a_attribution.py!)
    rng_f = np.random.default_rng(37810)
    query_fold = np.zeros(N, dtype=np.int64)
    for d in range(3):
        idx_d = np.flatnonzero(ds_id == d)
        perm_d = rng_f.permutation(idx_d)
        for rank_i, qi in enumerate(perm_d):
            query_fold[qi] = rank_i % 5

    # Masks
    off_np = ~np.eye(N, dtype=bool)
    within_np = off_np & (ds_id[:, None] == ds_id[None, :])
    cross_np = off_np & (ds_id[:, None] != ds_id[None, :])
    masks = {
        "all": torch.from_numpy(off_np).to(device),
        "within_ds": torch.from_numpy(within_np).to(device),
        "cross_ds": torch.from_numpy(cross_np).to(device),
    }

    # Additional temporal visual change matrices
    dv_ext = bank["v_ext_fut_mean"] - bank["v_ext_mean"]
    dv_wri = bank["v_wrist_fut_mean"] - bank["v_wrist_mean"]
    dv_ext_cos = _cos_xy(dv_ext, dv_ext)
    dv_wri_cos = _cos_xy(dv_wri, dv_wri)

    spearman_mats = {
        "cur_traj_cos": feats["cur_traj_cos"],
        "cur_dir_cos": feats["cur_dir_cos"],
        "same_stage": feats["same_stage"],
        "same_grip_bin": feats["same_grip_bin"],
        "obj_motion_cos": feats["obj_motion_cos"],
        "fut_traj_cos": feats["fut_traj_cos"],
        "fut_dir_cos": feats["fut_dir_cos"],
        "same_fut_stage": feats["same_fut_stage"],
        "same_fut_grip_bin": feats["same_fut_grip_bin"],
        "fut_obj_cos": feats["fut_obj_cos"],
        "delta_v_phys_cos": feats["delta_v_phys_cos"],
        "vis_ext_cos": feats["vis_ext_cos"],
        "vis_wrist_cos": feats["vis_wrist_cos"],
        "vis_both_cos": feats["vis_both_cos"],
        "same_dataset": feats["same_dataset"],
        "same_scene": feats["same_scene"],
        "dv_vis_ext_cos": dv_ext_cos,
        "dv_vis_wrist_cos": dv_wri_cos,
        "comp_Current": composites["Current_all"],
        "comp_Future": composites["Future_all"],
        "comp_Visual": composites["Visual_all"],
    }
    r_feats = {
        sc: {k: _row_ranks_torch(torch.from_numpy(m).to(device), vm) for k, m in spearman_mats.items()}
        for sc, vm in masks.items()
    }

    # Build CV Ridge feature matrices for 3-way Venn (Current / Future / Visual) for `all` & `within_ds`
    all_phys_cols = sorted({f for fl in MACRO_GROUPS_PHYS.values() for f in fl})
    feat_to_col = {f: i for i, f in enumerate(all_phys_cols)}
    cv_data: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for sc, mask_np in (("all", off_np), ("within_ds", within_np)):
        qi_e, dj_e = np.nonzero(mask_np)
        X_cols = []
        for fn in all_phys_cols:
            v = feats[fn][qi_e, dj_e].astype(np.float32)
            v = (v - v.mean()) / max(float(v.std()), 1e-6)
            X_cols.append(v)
        X_t = torch.from_numpy(np.stack(X_cols, axis=1)).to(device)
        f_t = torch.from_numpy(query_fold[qi_e]).to(device)
        cv_data[sc] = (X_t, f_t)

    # Future & Current GT arrays on 1,536 bank for linear probe check
    gt_fut_traj = bank["fut_dpos_seq"].reshape(N, -1).astype(np.float32)
    gt_fut_obj = bank["fut_obj_motion"].astype(np.float32)
    gt_fut_stage = bank["fut_stage"].astype(np.int64)
    gt_fut_grip = (bank["fut_grip_bin"] > 0).astype(np.int64)
    gt_cur_traj = bank["cur_dpos_seq"].reshape(N, -1).astype(np.float32)
    gt_cur_stage = bank["cur_stage"].astype(np.int64)

    # 2. Audit each candidate target / representation
    target_results: Dict[str, Any] = {}
    print("\n================ FROZEN E0 TARGET AUDIT (1,536 HELD-OUT BANK) ================", flush=True)
    for name, T in candidates.items():
        gm = _compute_geom_torch(T)
        rms = float(T.square().mean().sqrt().item())
        T_u = F.normalize(T, dim=-1, eps=1e-6)
        mean_rev = float((T_u * (-z0_u)).sum(dim=-1).mean().item())
        cos_z0 = float((T_u * z0_u).sum(dim=-1).mean().item())
        cos_d0 = float((T_u * d0_u).sum(dim=-1).mean().item())
        cos_c0 = float((T_u * c0_u).sum(dim=-1).mean().item())

        cos_mat_t = T_u @ T_u.T
        cos_mat_np = cos_mat_t.cpu().numpy()

        # Query-wise Spearman + Partial Spearman
        sp_out: Dict[str, Any] = {}
        part_out: Dict[str, Any] = {}
        for sc in ("all", "within_ds", "cross_ds"):
            vm = masks[sc]
            vm_f = vm.float()
            cnt = vm_f.sum(dim=1).clamp_min(2.0)
            Yr = _row_ranks_torch(cos_mat_t, vm)
            sc_d = {}
            for k, Xr in r_feats[sc].items():
                x_var = (Xr * Xr * vm_f).sum(dim=1)
                rho = ((Yr * Xr * vm_f).sum(dim=1) / cnt).cpu().numpy()
                rho[x_var.cpu().numpy() < 1e-3] = np.nan
                sc_d[k] = round(float(np.nanmean(rho)), 4)
            sp_out[sc] = sc_d

            rC = r_feats[sc]["comp_Current"]
            rF = r_feats[sc]["comp_Future"]
            rV = r_feats[sc]["comp_Visual"]
            part_out[sc] = {
                "cur_given_fut_vis": _querywise_partial_spearman(Yr, rC, [rF, rV], vm)["mean"],
                "fut_given_cur_vis": _querywise_partial_spearman(Yr, rF, [rC, rV], vm)["mean"],
                "vis_given_cur_fut": _querywise_partial_spearman(Yr, rV, [rC, rF], vm)["mean"],
            }

        # 3-Way Venn (All & Within-DS)
        venn_out: Dict[str, Any] = {}
        for sc, mask_np in (("all", off_np), ("within_ds", within_np)):
            Y_std = _standardize_within_query(cos_mat_t, masks[sc])
            qi_e, dj_e = np.nonzero(mask_np)
            y_e = Y_std[torch.from_numpy(qi_e).to(device), torch.from_numpy(dj_e).to(device)]
            X_t, f_t = cv_data[sc]
            venn_out[sc] = _venn_3way_decomposition(
                X_t, y_e, f_t, feat_to_col,
                ("Current", MACRO_GROUPS_PHYS["Current"]),
                ("Future", MACRO_GROUPS_PHYS["Future"]),
                ("Visual", MACRO_GROUPS_PHYS["Visual"]),
            )["partitions"]

        # Top-16 Target-Cosine Neighbor Purity
        purity = _topk_purity(cos_mat_np, feats, bank, k=16)

        # Linear Probes on 1,536 bank GT (5-fold episode-disjoint!)
        T_np = T.cpu().numpy().astype(np.float32)
        probes_1536 = {
            "fut_traj_r2": round(_kfold_ridge_r2(T_np, gt_fut_traj, query_fold, device), 4),
            "fut_obj_r2": round(_kfold_ridge_r2(T_np, gt_fut_obj, query_fold, device), 4),
            "fut_stage": _kfold_linear_cls(T_np, gt_fut_stage, query_fold, 6, device),
            "fut_grip": _kfold_linear_cls(T_np, gt_fut_grip, query_fold, 2, device),
            "cur_traj_r2": round(_kfold_ridge_r2(T_np, gt_cur_traj, query_fold, device), 4),
            "cur_stage": _kfold_linear_cls(T_np, gt_cur_stage, query_fold, 6, device),
        }

        target_results[name] = {
            "geometry": {
                **gm,
                "rms": round(rms, 5),
                "mean_rev_cos_neg_z0": round(mean_rev, 4),
                "cos_with_z0_curr": round(cos_z0, 4),
                "cos_with_d0_curr": round(cos_d0, 4),
                "cos_with_c0_static": round(cos_c0, 4),
            },
            "spearman": sp_out,
            "partial_spearman_3way": part_out,
            "venn_3way": venn_out,
            "top16_purity": purity,
            "probes_1536": probes_1536,
        }

        print(
            f"  {name:14s} | eRank={gm['erank']:5.1f} aniso={gm['aniso']:.4f} rms={rms:.3f} mRev={mean_rev:+.3f} | "
            f"W-DS rho: Cur={sp_out['within_ds']['comp_Current']:+.3f} Fut={sp_out['within_ds']['comp_Future']:+.3f} "
            f"Vis={sp_out['within_ds']['comp_Visual']:+.3f} dvWri={sp_out['within_ds']['dv_vis_wrist_cos']:+.3f} | "
            f"Top16 FutM={purity['fut_match_pct']:5.1f}% xScFut={purity['xscene_fut_match_pct']:5.1f}% SameDS={purity['same_dataset_pct']:5.1f}% | "
            f"FutTrjR2={probes_1536['fut_traj_r2']:.3f} FutStgF1={probes_1536['fut_stage']['macro_f1_pct']:.1f}%",
            flush=True,
        )

    # 3. Context-only vs Dynamic-conditioned predictability headroom (5-fold CV Ridge R^2)
    print("\n--- Context vs Dynamic Predictability Headroom (5-fold CV R^2 on 1,536 bank) ---", flush=True)
    X_ctx2 = ctx0_2f.cpu().numpy().astype(np.float32)
    X_c0 = c0_curr.cpu().numpy().astype(np.float32)
    X_d0 = d0_curr_a05.cpu().numpy().astype(np.float32)
    X_z0 = z0_curr.cpu().numpy().astype(np.float32)
    X_c0_d0 = np.concatenate([X_c0, X_d0], axis=1)
    X_ctx2_z0 = np.concatenate([X_ctx2, X_z0], axis=1)

    headroom: Dict[str, Any] = {"cos_c0_static_vs_ctx0_2frame": round(ctx_cos_c0_vs_2f, 4)}
    for tname, T_t in (("dz0_e37", dz0_e37), ("y_e38_a0.5", y_e38_a05), ("z0_fut_raw", z0_fut)):
        Y_np = T_t.cpu().numpy().astype(np.float32)
        r_ctx2 = _kfold_ridge_r2(X_ctx2, Y_np, query_fold, device)
        r_c0 = _kfold_ridge_r2(X_c0, Y_np, query_fold, device)
        r_d0 = _kfold_ridge_r2(X_d0, Y_np, query_fold, device)
        r_z0 = _kfold_ridge_r2(X_z0, Y_np, query_fold, device)
        r_c0_d0 = _kfold_ridge_r2(X_c0_d0, Y_np, query_fold, device)
        r_ctx2_z0 = _kfold_ridge_r2(X_ctx2_z0, Y_np, query_fold, device)
        headroom[tname] = {
            "from_ctx0_2frame_r2": round(r_ctx2, 4),
            "from_c0_static_r2": round(r_c0, 4),
            "from_d0_only_r2": round(r_d0, 4),
            "from_z0_only_r2": round(r_z0, 4),
            "from_c0_plus_d0_r2": round(r_c0_d0, 4),
            "from_ctx2_plus_z0_r2": round(r_ctx2_z0, 4),
            "dynamic_gain_over_c0": round(r_c0_d0 - r_c0, 4),
            "z0_gain_over_ctx2": round(r_ctx2_z0 - r_ctx2, 4),
        }
        print(
            f"  Target={tname:12s} | ctx2={r_ctx2:.4f} c0={r_c0:.4f} | d0={r_d0:.4f} | "
            f"c0+d0={r_c0_d0:.4f} (gain={r_c0_d0-r_c0:+.4f}) | ctx2+z0={r_ctx2_z0:.4f} (gain={r_ctx2_z0-r_ctx2:+.4f})",
            flush=True,
        )

    # 4. LIBERO Chain val_v100: E0 Raw vs Dynamic-only vs Dynamic+Context
    print("\n--- LIBERO Chain val_v100 (Frozen E0: Raw vs Dynamic-only vs Dynamic+Context) ---", flush=True)
    ctx_ch = load_shared_segment_context()
    v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
    v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
    v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)

    b_ch = encode_all_segments(
        e0, v100_ff, v100_fo, ctx_ch["ep_lengths"], ctx_ch["seg_ep_ids"], ctx_ch["anchor_steps"],
        ctx_ch["val_global_seg_idx"], device, batch_size=2048,
    )
    Z_ch = extract_repr_array(b_ch, "z_op")
    ch_ep = ctx_ch["seg_ep_ids"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    ch_st = ctx_ch["anchor_steps"][ctx_ch["val_global_seg_idx"]].astype(np.int64)
    C_ch = encode_static_twins(e0, v100_ff, v100_fo, ctx_ch["ep_lengths"], ch_ep, ch_st, device, mode="first_frame")
    D_ch = Z_ch - STATIC_ALPHA * C_ch
    DC_ch = np.concatenate([D_ch, C_ch], axis=1)

    tr = v100_kin["probe_is_train"]
    te = ~tr
    a10 = v100_kin["a10"].reshape(len(Z_ch), -1).astype(np.float32)
    om = v100_kin["obj_motion_12d"].astype(np.float32)
    st = v100_kin["manip_stage"]

    chain_e0: Dict[str, Any] = {}
    for vname, Xv in (("raw_z0", Z_ch), ("dyn_d0_a0.5", D_ch), ("dyn_plus_ctx", DC_ch)):
        p_act, _ = _ridge_fit_predict(Xv[tr], a10[tr], Xv[te], device=device)
        p_om, _ = _ridge_fit_predict(Xv[tr], om[tr], Xv[te], device=device)
        st_pred = fit_gpu_linear_classifier(Xv[tr], st[tr], Xv[te], 8, device, steps=400, lr=0.05, wd=1e-3, seed=42)
        rec: Dict[str, Any] = {
            "act_r2": round(_r2_np(p_act, a10[te]), 4),
            "obj_r2": round(_r2_np(p_om, om[te]), 4),
            "stage_f1_pct": round(100.0 * compute_macro_f1(st[te], st_pred, 8), 2),
        }
        if Xv.shape[1] == Z_OP_DIM:
            spec = compute_spectral_and_collapse_stats(Xv, device)
            geom, _ = compute_geometry_and_controls(Xv, v100_kin, v100_pairs, device)
            ret, _ = evaluate_retrieval_and_multiscale(Xv, v100_kin, v100_pairs, device, save_top10=False)
            rec.update({
                "erank": round(float(spec["effective_rank"]), 2),
                "aniso": round(float(geom["alignment_uniformity"]["anisotropy_mean_cos_raw"]), 4),
                "xsc_mAP": round(float(ret["retrieval"]["cross_scene"]["mAP_pct"]), 2),
                "xobj_mAP": round(float(ret["retrieval"]["cross_object"]["mAP_pct"]), 2),
                "hn_auroc": round(float(geom["ratios_and_aurocs"]["auroc_xscene_vs_samescene_raw"]), 4),
                "rho_beh_given_vis": round(float(geom["correlations"]["partial_spearman_dbeh_given_vis"]), 4),
                "rho_vis_given_beh": round(float(geom["correlations"]["partial_spearman_vis_given_dbeh"]), 4),
            })
        chain_e0[vname] = rec
        print(f"  {vname:14s}: {rec}", flush=True)

    # 5. Calibrate exact train-bank RMS for y_e38_a0.5 (8 batches of B=256)
    print("\n--- 60K Train-Bank RMS Calibration ---", flush=True)
    train_rms = calibrate_train_target_rms(e0, device, seed=38000)
    print(f"  Train-bank RMS: {train_rms}", flush=True)

    out = {
        "anchor_e0_sha256": e0_sha,
        "e37_saved_delta_z0_rms": round(float(fm.delta_z0_rms.item()), 6),
        "static_alpha": STATIC_ALPHA,
        "train_bank_rms": train_rms,
        "targets_1536": target_results,
        "predictability_headroom_1536": headroom,
        "chain_val_v100_e0": chain_e0,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    out_p = E38_TARGET_AUDIT_DIR / "e0_target_audit.json"
    atomic_write_json(out, out_p)
    print(f"\n[E38 Frozen E0 Target Audit DONE in {time.monotonic()-t0:.1f}s] -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
