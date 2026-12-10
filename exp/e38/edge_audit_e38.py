#!/usr/bin/env python3
"""E38 Reuse Graph Semantic Audit (1,536x1,536 Held-Out Bank + DROID De-Shared-Camera Audit).

Reuses E37's exact 1,536 held-out Edge Audit Bank (`audit_bank_1536.npz`, `audit_clips_1536.npz`)
and 6-factor / 3-way attribution + Mutual High-U / Hub / Wrist-Counterfactual / DROID protocols,
strictly adapted to each variant's exact `(ctx_reuse, dyn_input, tgt_reuse)` interface.

Evaluates a single model checkpoint (`--variant`, `--step-tag`, `--ckpt`) so multiple models can
be audited in parallel across GPUs 2, 3, 4.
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

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37 import E37_DROID_CACHE_DIR, E37_MANIFEST_DIR, OP_DIM, Z_OP_DIM
from e37.data import _gather_windows_from_mm, _open_feat_memmap
from e37.edge_audit import AUDIT_BANK_NPZ, AUDIT_CLIPS_NPZ
from e37.edge_audit.exp_a_anchor_mechanism import _cos_xy
from e37.edge_audit.exp_a_attribution import (
    _bootstrap_mean_ci,
    _querywise_partial_spearman,
    _row_ranks_torch,
    _standardize_within_query,
    _variance_decomposition_groups,
    _venn_3way_decomposition,
)
from e37.edge_audit.exp_c_mutual_hub import (
    _edge_purity_stats,
    _gini,
    _query_clustered_purity_diff,
    _row_percentile_rank,
    _topk_mask,
)
from e37.edge_audit.pairwise_features import (
    FACTOR_GROUPS,
    FACTOR_ORDER,
    MACRO_GROUPS_PHYS,
    build_pairwise_feature_dict,
)
from e37.model import module_sha256
from e37.pretrain import _compute_geom_torch
from e37_metric_calibration.audit_eval import _encode_single_cam_masked_wrist

from e38 import (
    E38_EDGE_AUDIT_DIR,
    EXPECTED_E0_SHA256,
    STATIC_ALPHA,
    VARIANT_SPECS,
    encoder_ckpt,
    ensure_dirs,
)
from e38.model import E38BehaviorModel, make_static_twin


def load_e38_model(
    ckpt_path: Path, variant: str, device: torch.device
) -> Tuple[E38BehaviorModel, Dict[str, Any]]:
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = VARIANT_SPECS[variant]
    fm = E38BehaviorModel(
        dynamic_input=bool(spec["dynamic_input"]),
        dynamic_target=bool(spec["dynamic_target"]),
        static_alpha=float(STATIC_ALPHA),
        init_seed=int(pl.get("config", {}).get("seed", 42)),
        dropout=0.0,
    )
    if "target_y_rms" in pl["model"]:
        fm.load_state_dict(pl["model"], strict=True)
    else:
        fm.load_e37_stage1_weights(pl["model"])
    fm.eval().to(device)
    for p in fm.parameters():
        p.requires_grad_(False)
    sha = module_sha256(fm.anchor_encoder)
    assert sha == EXPECTED_E0_SHA256, f"Anchor E0 SHA mismatch: {sha} != {EXPECTED_E0_SHA256}"
    return fm, pl


@torch.inference_mode()
def encode_e38_bank_1536(
    fm: E38BehaviorModel,
    clip_curr_np: np.ndarray,
    clip_fut_np: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    z_raw_l, c0_l, d_a05_l, d_in_l, ctx_l, tgt_l, y_e38_l, dz0_l = [], [], [], [], [], [], [], []
    N = len(clip_curr_np)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        cc = torch.from_numpy(clip_curr_np[s:e]).to(device=device, dtype=torch.float32)
        cf = torch.from_numpy(clip_fut_np[s:e]).to(device=device, dtype=torch.float32)
        st_c = make_static_twin(cc, None)
        st_f = make_static_twin(cf, None)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_raw = fm.extract_z_op(fm.local_encoder(cc, clip_pad_mask=None)).float()
            z0_c = fm.extract_z_op(fm.anchor_encoder(cc, clip_pad_mask=None)).float()
            z0_f = fm.extract_z_op(fm.anchor_encoder(cf, clip_pad_mask=None)).float()
            c0_c = fm.extract_z_op(fm.anchor_encoder(st_c, clip_pad_mask=None)).float()
            c0_f = fm.extract_z_op(fm.anchor_encoder(st_f, clip_pad_mask=None)).float()
        anc = fm.encode_e38_anchor_signals(cc, None, cf, None)
        d_in = fm.compute_dynamic_input(z_raw, anc.get("c0_curr"))
        z_raw_l.append(z_raw)
        c0_l.append(c0_c)
        d_a05_l.append(z_raw - STATIC_ALPHA * c0_c)
        d_in_l.append(d_in)
        ctx_l.append(anc["ctx_reuse"])
        tgt_l.append(anc["tgt_reuse"])
        y_e38_l.append(z0_f - STATIC_ALPHA * c0_f)
        dz0_l.append(z0_f - z0_c)
    return {
        "Z_raw": torch.cat(z_raw_l, dim=0),
        "C0_static": torch.cat(c0_l, dim=0),
        "D_a05": torch.cat(d_a05_l, dim=0),
        "D_in": torch.cat(d_in_l, dim=0),
        "CTX": torch.cat(ctx_l, dim=0),
        "TGT": torch.cat(tgt_l, dim=0),
        "Y_e38": torch.cat(y_e38_l, dim=0),
        "DZ0": torch.cat(dz0_l, dim=0),
    }


@torch.inference_mode()
def compute_router_and_utility(
    fm: E38BehaviorModel,
    d_q: torch.Tensor,
    d_d: torch.Tensor,
    ctx_q: torch.Tensor,
    tgt_q: torch.Tensor,
    ep_q: torch.Tensor,
    ep_d: torch.Tensor,
    row_chunk: int = 32,
) -> Dict[str, torch.Tensor]:
    rm = fm.reuse_module
    rm.eval()
    pred_mod = rm.forward_pred
    pred_mod.eval()

    dq = d_q.float()
    dd = d_d.float()
    qn = F.normalize(rm.q_proj(dq), dim=-1, eps=1e-6)
    kn = F.normalize(rm.k_proj(dd), dim=-1, eps=1e-6)
    temp = rm.log_temp.exp().clamp(0.05, 0.5)
    S_scaled = (qn @ kn.T) / temp
    W_topk16, _, _ = rm.compute_relation_weights(dq, dd, ep_q, ep_d)

    N_q, N_d = ctx_q.shape[0], dd.shape[0]
    dev = ctx_q.device
    hc_all = pred_mod.encode_ctx(ctx_q.float())
    hd_all = pred_mod.encode_donor(dd)
    hd_zero = pred_mod.encode_donor(torch.zeros((1, Z_OP_DIM), device=dev, dtype=torch.float32))
    pred_null = pred_mod.predict_from_encoded(hc_all, hd_zero.expand(N_q, -1))
    L_null = rm.per_sample_pred_loss(pred_null, tgt_q.float())

    U_mat = torch.empty((N_q, N_d), device=dev, dtype=torch.float32)
    for rs in range(0, N_q, row_chunk):
        re = min(rs + row_chunk, N_q)
        nr = re - rs
        hc_r = hc_all[rs:re, None, :].expand(nr, N_d, -1).reshape(nr * N_d, -1)
        hd_r = hd_all[None, :, :].expand(nr, N_d, -1).reshape(nr * N_d, -1)
        tgt_r = tgt_q[rs:re, None, :].float().expand(nr, N_d, -1).reshape(nr * N_d, -1)
        p_ij = pred_mod.predict_from_encoded(hc_r, hd_r)
        l_ij = rm.per_sample_pred_loss(p_ij, tgt_r).reshape(nr, N_d)
        U_mat[rs:re] = L_null[rs:re, None] - l_ij

    p_soft16 = pred_mod(ctx_q.float(), W_topk16 @ dd)
    L_soft16 = rm.per_sample_pred_loss(p_soft16, tgt_q.float())
    top1_idx = torch.argmax(W_topk16, dim=-1)
    p_top1 = pred_mod(ctx_q.float(), dd[top1_idx])
    L_top1 = rm.per_sample_pred_loss(p_top1, tgt_q.float())

    tgt_var = (tgt_q - tgt_q.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()
    r2_null = float(1.0 - (pred_null - tgt_q).square().mean().item() / tgt_var)
    r2_soft16 = float(1.0 - (p_soft16 - tgt_q).square().mean().item() / tgt_var)
    r2_top1 = float(1.0 - (p_top1 - tgt_q).square().mean().item() / tgt_var)

    return {
        "S_scaled": S_scaled,
        "W_topk16": W_topk16,
        "U_mat": U_mat,
        "L_null": L_null,
        "L_soft16": L_soft16,
        "L_top1": L_top1,
        "r2_null": r2_null,
        "r2_soft16": r2_soft16,
        "r2_top1": r2_top1,
        "temp": float(temp.item()),
    }


@torch.inference_mode()
def run_droid_deshared_camera_audit(
    fm: E38BehaviorModel, device: torch.device, n_eps: int = 400
) -> Dict[str, Any]:
    """DROID 400-ep Left <-> Right cross-view audit under Shared Wrist vs Masked-Wrist-Both
    (zero shared camera!), evaluating Raw z_t, Dynamic d_t, Router S, and Utility U."""
    splits = json.loads((E37_MANIFEST_DIR / "selected_splits.json").read_text())
    d_va = splits["droid_val_eps"]
    va_mm = _open_feat_memmap(E37_DROID_CACHE_DIR / "val_feats.raw")
    va_off = np.load(E37_DROID_CACHE_DIR / "val_offsets.npy", allow_pickle=False).astype(np.int64)
    va_len = np.load(E37_DROID_CACHE_DIR / "val_lengths.npy", allow_pickle=False).astype(np.int64)

    rng = np.random.default_rng(37999)
    k = min(int(n_eps), len(d_va))
    chosen = rng.choice(len(d_va), size=k, replace=False)
    loc_ep = np.array([d_va[i]["local_ep_idx"] for i in chosen], dtype=np.int64)
    lens = va_len[loc_ep]
    starts = np.array([int(rng.integers(0, max(1, int(L) - 32))) for L in lens], dtype=np.int64)
    futs = np.minimum(starts + 16, np.maximum(lens - 16, 0))

    cam_l = np.tile(np.array([[0, 2]], dtype=np.int64), (k, 1))
    cam_r = np.tile(np.array([[1, 2]], dtype=np.int64), (k, 1))
    cl_curr, pl_curr = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_l)
    cr_curr, pr_curr = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, starts, cam_sel=cam_r)
    cl_fut, pl_fut = _gather_windows_from_mm(va_mm, va_off, va_len, loc_ep, futs, cam_sel=cam_l)

    def _enc_std(enc: torch.nn.Module, arr: np.ndarray, pad: np.ndarray) -> torch.Tensor:
        outs = []
        for s in range(0, len(arr), 128):
            e = min(s + 128, len(arr))
            x = torch.from_numpy(arr[s:e]).to(device=device, dtype=torch.float32)
            p = torch.from_numpy(pad[s:e]).to(device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b = enc(x, clip_pad_mask=p)
            outs.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
        return torch.cat(outs, dim=0)

    def _static_np(arr: np.ndarray, pad: np.ndarray) -> np.ndarray:
        st = np.broadcast_to(arr[:, :1, :, :], arr.shape).copy()
        if pad.any():
            st[pad] = 0.0
        return st

    cl_st = _static_np(cl_curr, pl_curr)
    cr_st = _static_np(cr_curr, pr_curr)

    # Standard (Ext + Wrist)
    z_l_std = _enc_std(fm.local_encoder, cl_curr, pl_curr)
    z_r_std = _enc_std(fm.local_encoder, cr_curr, pr_curr)
    c0_l_std = _enc_std(fm.anchor_encoder, cl_st, pl_curr)
    c0_r_std = _enc_std(fm.anchor_encoder, cr_st, pr_curr)
    d_l_std = z_l_std - STATIC_ALPHA * c0_l_std
    d_r_std = z_r_std - STATIC_ALPHA * c0_r_std

    # Zero-shared-camera (Masked Wrist Both)
    z_l_msk = _encode_single_cam_masked_wrist(fm.local_encoder, cl_curr, pl_curr, device)
    z_r_msk = _encode_single_cam_masked_wrist(fm.local_encoder, cr_curr, pr_curr, device)
    c0_l_msk = _encode_single_cam_masked_wrist(fm.anchor_encoder, cl_st, pl_curr, device)
    c0_r_msk = _encode_single_cam_masked_wrist(fm.anchor_encoder, cr_st, pr_curr, device)
    d_l_msk = z_l_msk - STATIC_ALPHA * c0_l_msk
    d_r_msk = z_r_msk - STATIC_ALPHA * c0_r_msk

    # Query anchor context & target for Reuse Utility
    ctx_l_list, tgt_l_list = [], []
    for s in range(0, k, 128):
        e = min(s + 128, k)
        anc = fm.encode_e38_anchor_signals(
            torch.from_numpy(cl_curr[s:e]).to(device=device, dtype=torch.float32),
            torch.from_numpy(pl_curr[s:e]).to(device=device),
            torch.from_numpy(cl_fut[s:e]).to(device=device, dtype=torch.float32),
            torch.from_numpy(pl_fut[s:e]).to(device=device),
        )
        ctx_l_list.append(anc["ctx_reuse"])
        tgt_l_list.append(anc["tgt_reuse"])
    ctx_q = torch.cat(ctx_l_list, dim=0)
    tgt_q = torch.cat(tgt_l_list, dim=0)

    ar = torch.arange(k, device=device)

    def _diag_stats(M: torch.Tensor) -> Dict[str, float]:
        diag = torch.diag(M)
        off = (M.sum(dim=1) - diag) / float(k - 1)
        diff = (diag - off).cpu().numpy()
        ranks = (M > diag[:, None]).sum(dim=1).float() + 1.0
        r1 = float((M.argmax(dim=1) == ar).float().mean().item()) * 100.0
        r5 = float((torch.topk(M, 5, dim=1).indices == ar[:, None]).any(dim=1).float().mean().item()) * 100.0
        return {
            "same_ep_mean": round(float(diag.mean().item()), 5),
            "diff_ep_mean": round(float(off.mean().item()), 5),
            "delta_mean": round(float(diff.mean()), 5),
            "win_rate_pct": round(100.0 * float((diag > off).float().mean().item()), 2),
            "r1_pct": round(r1, 2),
            "r5_pct": round(r5, 2),
            "median_rank": round(float(torch.median(ranks).item()), 1),
        }

    rm = fm.reuse_module
    out: Dict[str, Any] = {"n_episodes": k}
    for rname, (zq_raw, zd_raw, zq_dyn, zd_dyn) in (
        ("shared_wrist", (z_l_std, z_r_std, d_l_std, d_r_std)),
        ("masked_wrist_both", (z_l_msk, z_r_msk, d_l_msk, d_r_msk)),
    ):
        C_raw = F.normalize(zq_raw.float(), dim=-1, eps=1e-6) @ F.normalize(zd_raw.float(), dim=-1, eps=1e-6).T
        C_dyn = F.normalize(zq_dyn.float(), dim=-1, eps=1e-6) @ F.normalize(zd_dyn.float(), dim=-1, eps=1e-6).T

        dq_in = zq_dyn if fm.dynamic_input else zq_raw
        dd_in = zd_dyn if fm.dynamic_input else zd_raw
        qn = F.normalize(rm.q_proj(dq_in.float()), dim=-1, eps=1e-6)
        kn = F.normalize(rm.k_proj(dd_in.float()), dim=-1, eps=1e-6)
        S_mat = (qn @ kn.T) / rm.log_temp.exp().clamp(0.05, 0.5)

        ep_dummy_q = torch.arange(k, device=device)
        ep_dummy_d = torch.arange(k, device=device) + 10000
        ru = compute_router_and_utility(fm, dq_in, dd_in, ctx_q, tgt_q, ep_dummy_q, ep_dummy_d, row_chunk=64)

        out[rname] = {
            "raw_cosine": _diag_stats(C_raw),
            "dyn_cosine": _diag_stats(C_dyn),
            "router_score": _diag_stats(S_mat),
            "utility": _diag_stats(ru["U_mat"]),
        }
    return out


def run_edge_audit_for_model(
    variant: str, step_tag: str, ckpt_path: Path, device: torch.device
) -> Dict[str, Any]:
    t0 = time.monotonic()
    ensure_dirs()
    fm, pl = load_e38_model(ckpt_path, variant, device)

    clips = np.load(AUDIT_CLIPS_NPZ, allow_pickle=False)
    clip_curr = clips["clip_curr"]
    clip_fut = clips["clip_fut"]
    bank = np.load(AUDIT_BANK_NPZ, allow_pickle=False)
    ep_ids = torch.from_numpy(bank["global_ep_id"]).to(device=device, dtype=torch.long)
    ds_id = bank["ds_id"]
    N = len(ds_id)
    feats, composites = build_pairwise_feature_dict()

    # 1. Encode all signals & compute Router, Utility, RawCos, DynCos
    enc_d = encode_e38_bank_1536(fm, clip_curr, clip_fut, device)
    Z_raw = enc_d["Z_raw"]
    D_a05 = enc_d["D_a05"]
    D_in = enc_d["D_in"]
    CTX = enc_d["CTX"]
    TGT = enc_d["TGT"]

    ru = compute_router_and_utility(fm, D_in, D_in, CTX, TGT, ep_ids, ep_ids, row_chunk=32)
    C_raw_t = F.normalize(Z_raw, dim=-1, eps=1e-6) @ F.normalize(Z_raw, dim=-1, eps=1e-6).T
    C_dyn_t = F.normalize(D_a05, dim=-1, eps=1e-6) @ F.normalize(D_a05, dim=-1, eps=1e-6).T
    S_t = ru["S_scaled"]
    U_t = ru["U_mat"]
    W16_t = ru["W_topk16"]
    L_null_np = ru["L_null"].cpu().numpy()

    # Model-specific target cosine (for F5_target_dyn attribution!)
    tgt_u = F.normalize(TGT, dim=-1, eps=1e-6)
    tgt_cos_np = (tgt_u @ tgt_u.T).cpu().numpy().astype(np.float32)
    tgt_mag = torch.norm(TGT, dim=-1).cpu().numpy().astype(np.float32)
    tgt_mag_sim = (-np.minimum(np.abs(np.log(tgt_mag + 1e-3)[:, None] - np.log(tgt_mag + 1e-3)[None, :]), 4.0)).astype(np.float32)

    feats_m = dict(feats)
    feats_m["model_tgt_cos"] = tgt_cos_np
    feats_m["model_tgt_mag_sim"] = tgt_mag_sim

    # Also build composite for model's actual target F5
    off_np = ~np.eye(N, dtype=bool)
    z_tc = (tgt_cos_np - tgt_cos_np[off_np].mean()) / max(float(tgt_cos_np[off_np].std()), 1e-6)
    z_tm = (tgt_mag_sim - tgt_mag_sim[off_np].mean()) / max(float(tgt_mag_sim[off_np].std()), 1e-6)
    composites_m = dict(composites)
    composites_m["F5_model_tgt"] = (0.5 * (z_tc + z_tm)).astype(np.float32)

    factor_groups_m = dict(FACTOR_GROUPS)
    factor_groups_m["F5_model_tgt"] = ["model_tgt_cos", "model_tgt_mag_sim"]
    factor_order_m = ("F1_cur_motion", "F2_interaction", "F3_phase", "F4_fut_dynamics", "F5_model_tgt", "F6_visual_domain")

    # 2. Geometry on 1,536 bank
    geom_raw = _compute_geom_torch(Z_raw)
    geom_dyn = _compute_geom_torch(D_a05)

    # 3. Experiment A: 6-factor Independent Partial Spearman & 5-fold CV Variance Decomposition
    within_np = off_np & (ds_id[:, None] == ds_id[None, :])
    masks = {
        "all": torch.from_numpy(off_np).to(device),
        "within_ds": torch.from_numpy(within_np).to(device),
    }
    rng_f = np.random.default_rng(37810)
    query_fold = np.zeros(N, dtype=np.int64)
    for d in range(3):
        idx_d = np.flatnonzero(ds_id == d)
        perm_d = rng_f.permutation(idx_d)
        for rank_i, qi in enumerate(perm_d):
            query_fold[qi] = rank_i % 5

    # Temporal visual change diagnostics
    dv_wri = bank["v_wrist_fut_mean"] - bank["v_wrist_mean"]
    dv_wri_cos = _cos_xy(dv_wri, dv_wri)

    r_comps = {
        sc: {
            **{g: _row_ranks_torch(torch.from_numpy(composites_m[g]).to(device), vm) for g in factor_order_m},
            "F5_anchor_dz0": _row_ranks_torch(torch.from_numpy(composites["F5_anchor_dyn"]).to(device), vm),
            "Current_all": _row_ranks_torch(torch.from_numpy(composites["Current_all"]).to(device), vm),
            "Future_all": _row_ranks_torch(torch.from_numpy(composites["Future_all"]).to(device), vm),
            "Visual_all": _row_ranks_torch(torch.from_numpy(composites["Visual_all"]).to(device), vm),
            "dv_vis_wrist": _row_ranks_torch(torch.from_numpy(dv_wri_cos).to(device), vm),
            "cur_traj_cos": _row_ranks_torch(torch.from_numpy(feats["cur_traj_cos"]).to(device), vm),
            "fut_traj_cos": _row_ranks_torch(torch.from_numpy(feats["fut_traj_cos"]).to(device), vm),
            "vis_both_cos": _row_ranks_torch(torch.from_numpy(feats["vis_both_cos"]).to(device), vm),
        }
        for sc, vm in masks.items()
    }

    all_6f_cols = sorted({f for g in factor_order_m for f in factor_groups_m[g]})
    f2c = {f: i for i, f in enumerate(all_6f_cols)}
    cv_pack: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    for sc, mask_np in (("all", off_np), ("within_ds", within_np)):
        qi_e, dj_e = np.nonzero(mask_np)
        cols = []
        for fn in all_6f_cols:
            v = feats_m[fn][qi_e, dj_e].astype(np.float32)
            v = (v - v.mean()) / max(float(v.std()), 1e-6)
            cols.append(v)
        cv_pack[sc] = (
            torch.from_numpy(np.stack(cols, axis=1)).to(device),
            torch.from_numpy(query_fold[qi_e]).to(device),
        )

    attribution: Dict[str, Any] = {}
    for mat_name, Mt in (("U_mat", U_t), ("S_scaled", S_t), ("C_raw", C_raw_t), ("C_dyn", C_dyn_t)):
        attribution[mat_name] = {}
        for sc, mask_np in (("all", off_np), ("within_ds", within_np)):
            vm = masks[sc]
            vm_f = vm.float()
            cnt = vm_f.sum(dim=1).clamp_min(2.0)
            Yr = _row_ranks_torch(Mt, vm)

            sp = {}
            for k, Xr in r_comps[sc].items():
                rho = ((Yr * Xr * vm_f).sum(dim=1) / cnt).cpu().numpy()
                sp[k] = round(float(np.nanmean(rho)), 4)

            part6 = {}
            for g in factor_order_m:
                ctrls = [r_comps[sc][o] for o in factor_order_m if o != g]
                part6[g] = _querywise_partial_spearman(Yr, r_comps[sc][g], ctrls, vm)["mean"]

            part3 = {
                "cur_given_fut_vis": _querywise_partial_spearman(Yr, r_comps[sc]["Current_all"], [r_comps[sc]["Future_all"], r_comps[sc]["Visual_all"]], vm)["mean"],
                "fut_given_cur_vis": _querywise_partial_spearman(Yr, r_comps[sc]["Future_all"], [r_comps[sc]["Current_all"], r_comps[sc]["Visual_all"]], vm)["mean"],
                "vis_given_cur_fut": _querywise_partial_spearman(Yr, r_comps[sc]["Visual_all"], [r_comps[sc]["Current_all"], r_comps[sc]["Future_all"]], vm)["mean"],
            }

            Y_std = _standardize_within_query(Mt, vm)
            qi_e, dj_e = np.nonzero(mask_np)
            y_e = Y_std[torch.from_numpy(qi_e).to(device), torch.from_numpy(dj_e).to(device)]
            X_t, f_t = cv_pack[sc]
            v6 = _variance_decomposition_groups(
                X_t, y_e, f_t, f2c, {g: factor_groups_m[g] for g in factor_order_m}
            )
            venn3 = _venn_3way_decomposition(
                X_t, y_e, f_t, f2c,
                ("Current", MACRO_GROUPS_PHYS["Current"]),
                ("Future", MACRO_GROUPS_PHYS["Future"]),
                ("Visual", MACRO_GROUPS_PHYS["Visual"]),
            )["partitions"]
            attribution[mat_name][sc] = {
                "spearman": sp,
                "partial_spearman_6f": part6,
                "partial_spearman_3way": part3,
                "cv_r2_6f": v6,
                "venn_3way_phys_vis": venn3,
            }

    # 4. Experiment C: Mutual High-U Purity, Cross-Scene Purity, Router vs RawCos vs DynCos, Hub Audit
    U_np = U_t.cpu().numpy()
    S_np = S_t.cpu().numpy()
    C_raw_np = C_raw_t.cpu().numpy()
    C_dyn_np = C_dyn_t.cpu().numpy()
    W16_np = W16_t.cpu().numpy()

    pct_U = _row_percentile_rank(U_np)
    margin_thr = np.maximum(0.02, 0.03 * L_null_np)[:, None]
    E_hi = off_np & (pct_U >= 0.85) & (U_np >= margin_thr)
    E_mut = E_hi & E_hi.T
    E_oneway = E_hi & (~E_hi.T)

    E_tr_hi = off_np & (pct_U >= 0.80) & (U_np > 0.0)
    E_tr_mut = E_tr_hi & E_tr_hi.T

    R_top16 = _topk_mask(S_np, 16)
    C_raw_top16 = _topk_mask(C_raw_np, 16)
    C_dyn_top16 = _topk_mask(C_dyn_np, 16)
    C_in_top16 = C_dyn_top16 if fm.dynamic_input else C_raw_top16
    Both_RC = R_top16 & C_in_top16
    Only_R = R_top16 & (~C_in_top16)
    xscene_mask = off_np & (feats["same_scene"] < 0.5)

    # Physical match matrix for bootstrap CI comparisons
    phys_cur_mat = (feats["same_stage"] > 0.5) & (feats["same_grip_bin"] > 0.5) & (feats["cur_traj_cos"] > 0.35)
    phys_fut_mat = (feats["same_fut_stage"] > 0.5) & (feats["fut_traj_cos"] > 0.35)

    edge_sets = {
        "Mutual_HighU": E_mut,
        "OneWay_HighU": E_oneway,
        "Train_MutualPos": E_tr_mut,
        "Router_Top16": R_top16,
        "RawCos_Top16": C_raw_top16,
        "DynCos_Top16": C_dyn_top16,
        "Both_R_and_Cin": Both_RC,
        "Only_Router": Only_R,
        "Random_CrossEp": off_np,
    }
    purity_all: Dict[str, Any] = {}
    purity_xscene: Dict[str, Any] = {}
    for ename, emask in edge_sets.items():
        purity_all[ename] = _edge_purity_stats(emask, feats, bank, U_np, S_np, C_dyn_np if fm.dynamic_input else C_raw_np)
        purity_xscene[ename] = _edge_purity_stats(emask, feats, bank, U_np, S_np, C_dyn_np if fm.dynamic_input else C_raw_np, sub_mask=xscene_mask)

    recip_ehi = round(100.0 * float(E_mut.sum() / max(E_hi.sum(), 1)), 2)

    # Hub Gini & Top-5% hub static ratio
    def _hub_stats(adj: np.ndarray) -> Dict[str, float]:
        in_deg = adj.sum(axis=0).astype(np.float64)
        top5_k = max(1, int(0.05 * N))
        order = np.argsort(-in_deg)
        top_idx = order[:top5_k]
        return {
            "gini": round(_gini(in_deg), 4),
            "top5_edge_share_pct": round(100.0 * float(in_deg[top_idx].sum() / max(in_deg.sum(), 1.0)), 2),
            "max_in_deg": int(in_deg.max()),
            "hub_static_pct": round(100.0 * float(bank["cur_is_static"][top_idx].mean()), 2),
        }

    hubs = {
        "Mutual_HighU": _hub_stats(E_mut),
        "Utility_Ehi": _hub_stats(E_hi),
        "Router_Top16": _hub_stats(R_top16),
        "RawCos_Top16": _hub_stats(C_raw_top16),
        "DynCos_Top16": _hub_stats(C_dyn_top16),
    }

    # 5. Wrist-camera donor ablation on 1,536 pool (Top-1 Router Donor U under Standard vs Masked-Wrist)
    pad_false = np.zeros((N, clip_curr.shape[1]), dtype=bool)
    Z_msk_w = _encode_single_cam_masked_wrist(fm.local_encoder, clip_curr, pad_false, device)
    clip_curr_st = np.broadcast_to(clip_curr[:, :1, :, :], clip_curr.shape).copy()
    C0_msk_w = _encode_single_cam_masked_wrist(fm.anchor_encoder, clip_curr_st, pad_false, device)
    D_msk_w = (Z_msk_w - STATIC_ALPHA * C0_msk_w) if fm.dynamic_input else Z_msk_w

    ru_msk = compute_router_and_utility(fm, D_msk_w, D_msk_w, CTX, TGT, ep_ids, ep_ids, row_chunk=32)
    top1_std = torch.argmax(W16_t, dim=-1)
    ar_n = torch.arange(N, device=device)
    u_top1_std = float(U_t[ar_n, top1_std].mean().item())
    # Evaluate same top1 donors when their wrist camera is masked
    U_donor_msk, _ = (
        compute_router_and_utility(fm, D_in, D_msk_w, CTX, TGT, ep_ids, ep_ids, row_chunk=32)["U_mat"],
        None,
    )
    u_top1_donor_msk = float(U_donor_msk[ar_n, top1_std].mean().item())

    wrist_1536 = {
        "top1_U_standard": round(u_top1_std, 5),
        "top1_U_donor_masked_wrist": round(u_top1_donor_msk, 5),
        "r2_soft16_standard": round(ru["r2_soft16"], 4),
        "r2_soft16_both_masked_wrist": round(ru_msk["r2_soft16"], 4),
        "r2_null": round(ru["r2_null"], 4),
    }

    # 6. DROID 400-ep De-Shared-Camera Audit
    droid_audit = run_droid_deshared_camera_audit(fm, device, n_eps=400)

    out = {
        "variant": variant,
        "label": str(VARIANT_SPECS[variant]["label"]),
        "step_tag": step_tag,
        "step": int(pl.get("step", -1)),
        "ckpt": str(ckpt_path),
        "dynamic_input": bool(fm.dynamic_input),
        "dynamic_target": bool(fm.dynamic_target),
        "anchor_e0_sha256": EXPECTED_E0_SHA256,
        "delta_z0_rms": round(float(fm.delta_z0_rms.item()), 6),
        "target_y_rms": round(float(fm.target_y_rms.item()), 6),
        "router_temp": round(ru["temp"], 4),
        "reuse_1536_pred": {
            "r2_null": round(ru["r2_null"], 4),
            "r2_soft16": round(ru["r2_soft16"], 4),
            "r2_top1": round(ru["r2_top1"], 4),
            "mean_L_null": round(float(ru["L_null"].mean().item()), 5),
            "mean_L_soft16": round(float(ru["L_soft16"].mean().item()), 5),
            "mean_L_top1": round(float(ru["L_top1"].mean().item()), 5),
            "u_pos_frac_pct": round(100.0 * float((U_np[off_np] > 0.0).mean()), 2),
            "recip_ehi_pct": recip_ehi,
        },
        "geometry_1536": {"raw_z_op": geom_raw, "dyn_a05": geom_dyn},
        "attribution": attribution,
        "purity_all": purity_all,
        "purity_xscene": purity_xscene,
        "purity_diffs": {
            "mutual_vs_oneway_cur": _query_clustered_purity_diff(E_mut, E_oneway, phys_cur_mat),
            "mutual_vs_random_cur": _query_clustered_purity_diff(E_mut, off_np, phys_cur_mat),
            "mutual_vs_oneway_fut": _query_clustered_purity_diff(E_mut, E_oneway, phys_fut_mat),
        },
        "hubs": hubs,
        "wrist_1536": wrist_1536,
        "droid_deshared_camera": droid_audit,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }

    out_p = E38_EDGE_AUDIT_DIR / f"edge_audit_{variant}_{step_tag}.json"
    atomic_write_json(out, out_p)

    m_all = purity_all["Mutual_HighU"]
    m_xsc = purity_xscene["Mutual_HighU"]
    r_all = purity_all["Router_Top16"]
    c_all = purity_all["RawCos_Top16"]
    d_all = purity_all["DynCos_Top16"]
    u_w = attribution["U_mat"]["within_ds"]["partial_spearman_6f"]
    dr_m = droid_audit["masked_wrist_both"]
    print(
        f"[EdgeAudit:{variant}@{step_tag}] ({time.monotonic()-t0:.1f}s) | "
        f"R2(null/soft16)={ru['r2_null']:.3f}/{ru['r2_soft16']:.3f} | "
        f"MutHighU CurM={m_all.get('phys_cur_match_pct',0):.1f}% FutM={m_all.get('phys_fut_match_pct',0):.1f}% xScCur={m_xsc.get('phys_cur_match_pct',0):.1f}% SameDS={m_all.get('same_dataset_pct',0):.1f}% | "
        f"Router16 CurM={r_all['phys_cur_match_pct']:.1f}% | Raw16/Dyn16 CurM={c_all['phys_cur_match_pct']:.1f}%/{d_all['phys_cur_match_pct']:.1f}% | "
        f"U part6(W-DS): Cur={u_w['F1_cur_motion']:+.3f} Fut={u_w['F4_fut_dynamics']:+.3f} Tgt={u_w['F5_model_tgt']:+.3f} Vis={u_w['F6_visual_domain']:+.3f} | "
        f"DROID no-wrist R@1(raw/dyn/router)={dr_m['raw_cosine']['r1_pct']:.1f}%/{dr_m['dyn_cosine']['r1_pct']:.1f}%/{dr_m['router_score']['r1_pct']:.1f}%",
        flush=True,
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--step-tag", type=str, required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    args = p.parse_args()
    ckpt = args.ckpt if args.ckpt is not None else encoder_ckpt(args.variant, args.step_tag, seed=42)
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_edge_audit_for_model(args.variant, args.step_tag, ckpt, dev)


if __name__ == "__main__":
    main()
