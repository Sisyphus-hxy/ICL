#!/usr/bin/env python3
"""Extract Frozen 1536x1536 Matrices (C, S, W, U), Wrist-Camera Ablations, and DROID Camera Audit.

Strictly read-only frozen inference on E37 checkpoints (`0x`, `M10`, `M20`, `M50`).
Supports running a single model (`--model 0x`) or all models, allowing parallel execution
across physical GPUs 2, 3, 4.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.train import atomic_write_json
from e37 import E37_DROID_CACHE_DIR, E37_MANIFEST_DIR, OP_DIM, Z_OP_DIM
from e37.data import _gather_windows_from_mm, _open_feat_memmap
from e37.eval_repr import load_e37_encoder_and_optional_model
from e37.model import E37BehaviorMetricModel, module_sha256
from e37_metric_calibration.audit_eval import _encode_single_cam_masked_wrist

from e37.edge_audit import (
    AUDIT_BANK_NPZ,
    AUDIT_CLIPS_NPZ,
    DATA_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    MODELS_DATA_DIR,
    ensure_audit_dirs,
)


@torch.inference_mode()
def encode_z_op_standard(
    enc: torch.nn.Module,
    clips_np: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> torch.Tensor:
    outs = []
    N = len(clips_np)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        x = torch.from_numpy(clips_np[s:e]).to(device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            b = enc(x, clip_pad_mask=None)
        outs.append(b[:, :, :OP_DIM].float().reshape(e - s, Z_OP_DIM))
    return torch.cat(outs, dim=0)


@torch.inference_mode()
def encode_anchor_targets_all(
    fm: E37BehaviorMetricModel,
    clip_curr_np: np.ndarray,
    clip_fut_np: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z0_l, ctx_l, dz0_l = [], [], []
    N = len(clip_curr_np)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        cc = torch.from_numpy(clip_curr_np[s:e]).to(device=device, dtype=torch.float32)
        cf = torch.from_numpy(clip_fut_np[s:e]).to(device=device, dtype=torch.float32)
        z0, ctx, dz0 = fm.encode_anchor_targets(cc, None, cf, None, use_fixed_anchor=True)
        z0_l.append(z0.float())
        ctx_l.append(ctx.float())
        dz0_l.append(dz0.float())
    return torch.cat(z0_l, dim=0), torch.cat(ctx_l, dim=0), torch.cat(dz0_l, dim=0)


@torch.inference_mode()
def compute_router_and_cosine(
    fm: E37BehaviorMetricModel,
    z_q: torch.Tensor,
    z_d: torch.Tensor,
    ep_q: torch.Tensor,
    ep_d: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute Raw Cosine C, Router Score S (scaled logits), Router Cosine S_cos,
    exact Top-16 softmax W_topk16, and dense softmax W_dense (strictly masking ep_q == ep_d)."""
    rm = fm.reuse_module
    rm.eval()
    zq = z_q.float()
    zd = z_d.float()

    zn_q = F.normalize(zq, dim=-1, eps=1e-6)
    zn_d = F.normalize(zd, dim=-1, eps=1e-6)
    C_raw = zn_q @ zn_d.T  # (N_q, N_d)

    qn = F.normalize(rm.q_proj(zq), dim=-1, eps=1e-6)
    kn = F.normalize(rm.k_proj(zd), dim=-1, eps=1e-6)
    temp = rm.log_temp.exp().clamp(0.05, 0.5)
    S_cos = qn @ kn.T
    S_scaled = S_cos / temp

    valid = ep_q[:, None] != ep_d[None, :]
    logits_dense = S_scaled.masked_fill(~valid, -1e9)
    W_dense = torch.softmax(logits_dense, dim=-1)

    W_topk16, _, l_bal = rm.compute_relation_weights(zq, zd, ep_q, ep_d)
    return {
        "C_raw": C_raw,
        "S_cos": S_cos,
        "S_scaled": S_scaled,
        "W_topk16": W_topk16,
        "W_dense": W_dense,
        "temp": temp,
        "l_bal": l_bal,
    }


@torch.inference_mode()
def compute_utility_matrix(
    fm: E37BehaviorMetricModel,
    ctx_q: torch.Tensor,
    dz0_q: torch.Tensor,
    z_d: torch.Tensor,
    row_chunk: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact directed prediction Utility `U[i, j] = L(i | ∅) - L(i | j)` in fp32
    using strictly frozen `reuse_module.forward_pred` in `eval()` mode."""
    rm = fm.reuse_module
    pred_mod = rm.forward_pred
    pred_mod.eval()

    N_q = ctx_q.shape[0]
    N_d = z_d.shape[0]
    dev = ctx_q.device

    hc_all = pred_mod.encode_ctx(ctx_q.float())  # (N_q, H)
    hd_all = pred_mod.encode_donor(z_d.float())  # (N_d, H)
    hd_zero = pred_mod.encode_donor(torch.zeros((1, Z_OP_DIM), device=dev, dtype=torch.float32))

    # Null baseline L(i | ∅)
    pred_null = pred_mod.predict_from_encoded(hc_all, hd_zero.expand(N_q, -1))
    L_null = rm.per_sample_pred_loss(pred_null, dz0_q.float())  # (N_q,)

    # Full N_q x N_d loss matrix in fp32 (fast on RTX 6000D: ~4s for 1536x1536!)
    U_mat = torch.empty((N_q, N_d), device=dev, dtype=torch.float32)
    for rs in range(0, N_q, row_chunk):
        re = min(rs + row_chunk, N_q)
        nr = re - rs
        hc_r = hc_all[rs:re, None, :].expand(nr, N_d, -1).reshape(nr * N_d, -1)
        hd_r = hd_all[None, :, :].expand(nr, N_d, -1).reshape(nr * N_d, -1)
        tgt_r = dz0_q[rs:re, None, :].float().expand(nr, N_d, -1).reshape(nr * N_d, -1)
        p_ij = pred_mod.predict_from_encoded(hc_r, hd_r)
        l_ij = rm.per_sample_pred_loss(p_ij, tgt_r).reshape(nr, N_d)
        U_mat[rs:re] = L_null[rs:re, None] - l_ij

    return U_mat, L_null


@torch.inference_mode()
def run_droid_camera_reuse_audit(
    enc: torch.nn.Module,
    fm: E37BehaviorMetricModel,
    device: torch.device,
    n_eps: int = 400,
) -> Dict[str, Any]:
    """DROID Held-Out Val Shared-Wrist vs Zero-Shared-Wrist Audit for Utility, Router, and Raw Cosine.

    Query = Left exterior view + Wrist `[t, t+16)` predicting Left+Wrist Anchor Δz^0.
    Donor pool = 400 Right exterior view episodes (`i == j` is same-episode cross-view match;
    `i != j` are 399 cross-episode donors).
    Evaluates:
      1. `shared_wrist`             : Q=(L, W_i) vs D=(R, W_i)   [shared identical wrist frames!]
      2. `masked_wrist_donor`       : Q=(L, W_i) vs D=(R, mask)  [donor has ZERO wrist camera]
      3. `masked_wrist_both`        : Q=(L, mask) vs D=(R, mask) [BOTH query & donor have ZERO wrist]
      4. `shuffled_wrist_donor`     : Q=(L, W_i) vs D=(R, W_perm)[donor wrist replaced with random ep]
    """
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

    # Shuffled wrist derangement
    perm = np.roll(np.arange(k, dtype=np.int64), shift=17)
    cr_shuf = cr_curr.copy()
    cr_shuf[:, :, 1, :] = cr_curr[perm, :, 1, :]

    # Anchor targets for Query (Left, Wrist)
    _, ctx_q, dz0_q = encode_anchor_targets_all(fm, cl_curr, cl_fut, device)

    z_l_std = encode_z_op_standard(enc, cl_curr, device)
    z_r_std = encode_z_op_standard(enc, cr_curr, device)
    z_l_mask = _encode_single_cam_masked_wrist(enc, cl_curr, pl_curr, device)
    z_r_mask = _encode_single_cam_masked_wrist(enc, cr_curr, pr_curr, device)
    z_r_shuf = encode_z_op_standard(enc, cr_shuf, device)

    regimes = {
        "shared_wrist": (z_l_std, z_r_std),
        "masked_wrist_donor": (z_l_std, z_r_mask),
        "masked_wrist_both": (z_l_mask, z_r_mask),
        "shuffled_wrist_donor": (z_l_std, z_r_shuf),
    }

    rm = fm.reuse_module
    eye = torch.eye(k, device=device, dtype=torch.bool)
    ar = torch.arange(k, device=device)

    out: Dict[str, Any] = {"n_episodes": k}
    for rname, (zq, zd) in regimes.items():
        U_mat, L_null = compute_utility_matrix(fm, ctx_q, dz0_q, zd, row_chunk=64)
        zn_q = F.normalize(zq.float(), dim=-1, eps=1e-6)
        zn_d = F.normalize(zd.float(), dim=-1, eps=1e-6)
        C_mat = zn_q @ zn_d.T

        qn = F.normalize(rm.q_proj(zq.float()), dim=-1, eps=1e-6)
        kn = F.normalize(rm.k_proj(zd.float()), dim=-1, eps=1e-6)
        S_mat = (qn @ kn.T) / rm.log_temp.exp().clamp(0.05, 0.5)

        def _diag_vs_off(M: torch.Tensor) -> Dict[str, float]:
            diag = torch.diag(M)
            off_mean_per_q = (M.sum(dim=1) - diag) / float(k - 1)
            diff = (diag - off_mean_per_q).cpu().numpy()
            # Bootstrap 95% CI of paired (same-ep cross-view minus mean cross-ep)
            rng_b = np.random.default_rng(42)
            idx_b = rng_b.integers(0, k, size=(2000, k))
            boots = diff[idx_b].mean(axis=1)
            ranks = (M > diag[:, None]).sum(dim=1).float() + 1.0
            r1 = float((M.argmax(dim=1) == ar).float().mean().item()) * 100.0
            r5 = float((torch.topk(M, 5, dim=1).indices == ar[:, None]).any(dim=1).float().mean().item()) * 100.0
            return {
                "same_ep_mean": round(float(diag.mean().item()), 5),
                "diff_ep_mean": round(float(off_mean_per_q.mean().item()), 5),
                "delta_mean": round(float(diff.mean()), 5),
                "delta_ci95_lo": round(float(np.percentile(boots, 2.5)), 5),
                "delta_ci95_hi": round(float(np.percentile(boots, 97.5)), 5),
                "win_rate_pct": round(100.0 * float((diag > off_mean_per_q).float().mean().item()), 2),
                "r1_pct": round(r1, 2),
                "r5_pct": round(r5, 2),
                "median_rank": round(float(torch.median(ranks).item()), 1),
                "mean_pct_rank": round(float((1.0 - (ranks - 1.0) / float(k - 1)).mean().item()), 4),
            }

        out[rname] = {
            "utility": _diag_vs_off(U_mat),
            "router_score": _diag_vs_off(S_mat),
            "raw_cosine": _diag_vs_off(C_mat),
            "mean_L_null": round(float(L_null.mean().item()), 5),
        }
    return out


def extract_for_model(model_key: str, device: torch.device, force: bool = False) -> None:
    ensure_audit_dirs()
    spec = MODEL_SPECS[model_key]
    out_dir = MODELS_DATA_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    main_npz = out_dir / "matrices_1536.npz"
    wrist_npz = out_dir / "wrist_ablation_1536.npz"
    summary_json = out_dir / "extract_summary.json"

    if (not force) and main_npz.is_file() and wrist_npz.is_file() and summary_json.is_file():
        print(f"[Extract:{model_key}] Reusing cached outputs in {out_dir}", flush=True)
        return

    t0 = time.monotonic()
    print(f"[Extract:{model_key}] Loading frozen checkpoint {spec['ckpt']} on {device}...", flush=True)
    enc, fm, pl = load_e37_encoder_and_optional_model(Path(spec["ckpt"]), device)
    assert fm is not None and bool(fm.anchor_frozen_ready.item()), f"Missing full model / anchor in {model_key}"
    anc_sha = module_sha256(fm.anchor_encoder)
    dz0_rms = float(fm.delta_z0_rms.item())
    assert anc_sha == "e0f56fbaf623d537", f"Unexpected anchor sha: {anc_sha}"

    clips = np.load(AUDIT_CLIPS_NPZ, allow_pickle=False)
    clip_curr = clips["clip_curr"]  # (1536, 16, 2, 768) fp16
    clip_fut = clips["clip_fut"]
    bank = np.load(AUDIT_BANK_NPZ, allow_pickle=False)
    ep_ids = torch.from_numpy(bank["global_ep_id"]).to(device=device, dtype=torch.long)
    ds_id = bank["ds_id"]
    N = len(clip_curr)

    # 1. Anchor targets (identical across all 4 models!)
    z0_curr, ctx_0, dz0_norm = encode_anchor_targets_all(fm, clip_curr, clip_fut, device)
    anchor_npz = DATA_DIR / "anchor_dz0_1536.npz"
    if not anchor_npz.is_file():
        dz0_u = F.normalize(dz0_norm, dim=-1, eps=1e-6)
        z0_u = F.normalize(z0_curr, dim=-1, eps=1e-6)
        tmp_anc = DATA_DIR / f"anchor_dz0_1536.{model_key}.tmp.npz"
        np.savez(
            tmp_anc,
            z0_curr=z0_curr.cpu().numpy().astype(np.float32),
            ctx_0=ctx_0.cpu().numpy().astype(np.float32),
            dz0_norm=dz0_norm.cpu().numpy().astype(np.float32),
            dz0_mag=torch.norm(dz0_norm, dim=-1).cpu().numpy().astype(np.float32),
            anchor_dz_cos=(dz0_u @ dz0_u.T).cpu().numpy().astype(np.float32),
            anchor_z0_cos=(z0_u @ z0_u.T).cpu().numpy().astype(np.float32),
        )
        tmp_anc.replace(anchor_npz)

    # 2. Standard frozen Z_op, Router, Cosine, Utility
    Z_op = encode_z_op_standard(enc, clip_curr, device)
    rc = compute_router_and_cosine(fm, Z_op, Z_op, ep_ids, ep_ids)
    U_mat, L_null = compute_utility_matrix(fm, ctx_0, dz0_norm, Z_op, row_chunk=32)

    rm = fm.reuse_module
    p_soft16 = rm.forward_pred(ctx_0, rc["W_topk16"] @ Z_op)
    L_soft16 = rm.per_sample_pred_loss(p_soft16, dz0_norm)
    top1_idx = torch.argmax(rc["W_topk16"], dim=-1)
    p_top1 = rm.forward_pred(ctx_0, Z_op[top1_idx])
    L_top1 = rm.per_sample_pred_loss(p_top1, dz0_norm)
    L_self = L_null - torch.diag(U_mat)

    tgt_var = (dz0_norm - dz0_norm.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8).item()
    p_null = rm.forward_pred(ctx_0, torch.zeros_like(Z_op))
    r2_null = float(1.0 - (p_null - dz0_norm).square().mean().item() / tgt_var)
    r2_soft16 = float(1.0 - (p_soft16 - dz0_norm).square().mean().item() / tgt_var)
    r2_top1 = float(1.0 - (p_top1 - dz0_norm).square().mean().item() / tgt_var)

    np.savez(
        main_npz,
        Z_op=Z_op.cpu().numpy().astype(np.float32),
        C_raw=rc["C_raw"].cpu().numpy().astype(np.float32),
        S_cos=rc["S_cos"].cpu().numpy().astype(np.float32),
        S_scaled=rc["S_scaled"].cpu().numpy().astype(np.float32),
        W_topk16=rc["W_topk16"].cpu().numpy().astype(np.float32),
        W_dense=rc["W_dense"].cpu().numpy().astype(np.float32),
        U_mat=U_mat.cpu().numpy().astype(np.float32),
        L_null=L_null.cpu().numpy().astype(np.float32),
        L_self=L_self.cpu().numpy().astype(np.float32),
        L_soft16=L_soft16.cpu().numpy().astype(np.float32),
        L_top1=L_top1.cpu().numpy().astype(np.float32),
    )

    # 3. Wrist-camera ablations on the EXACT SAME 1536 pool
    print(f"[Extract:{model_key}] Running wrist-camera interventions on 1536 pool...", flush=True)
    pad_false = np.zeros((N, clip_curr.shape[1]), dtype=bool)
    Z_masked_w = _encode_single_cam_masked_wrist(enc, clip_curr, pad_false, device)

    clip_zero_w = clip_curr.copy()
    clip_zero_w[:, :, 1, :] = 0.0
    Z_zero_w = encode_z_op_standard(enc, clip_zero_w, device)

    # Within-dataset derangement for shuffled wrist (preserves domain, destroys true wrist behavior!)
    rng_w = np.random.default_rng(37888)
    shuf_idx = np.arange(N, dtype=np.int64)
    for d in range(3):
        idx_d = np.flatnonzero(ds_id == d)
        perm_d = rng_w.permutation(idx_d)
        # Ensure zero fixed points
        fixed = perm_d == idx_d
        if fixed.any():
            perm_d = np.roll(idx_d, 13)
        shuf_idx[idx_d] = perm_d
    clip_shuf_w = clip_curr.copy()
    clip_shuf_w[:, :, 1, :] = clip_curr[shuf_idx, :, 1, :]
    Z_shuf_w = encode_z_op_standard(enc, clip_shuf_w, device)

    # Utility & Router under wrist interventions
    U_donor_masked_w, _ = compute_utility_matrix(fm, ctx_0, dz0_norm, Z_masked_w, row_chunk=32)
    U_donor_zero_w, _ = compute_utility_matrix(fm, ctx_0, dz0_norm, Z_zero_w, row_chunk=32)
    U_donor_shuf_w, _ = compute_utility_matrix(fm, ctx_0, dz0_norm, Z_shuf_w, row_chunk=32)

    rc_both_mask = compute_router_and_cosine(fm, Z_masked_w, Z_masked_w, ep_ids, ep_ids)
    rc_donor_mask = compute_router_and_cosine(fm, Z_op, Z_masked_w, ep_ids, ep_ids)
    rc_donor_shuf = compute_router_and_cosine(fm, Z_op, Z_shuf_w, ep_ids, ep_ids)

    p_soft_mask_both = rm.forward_pred(ctx_0, rc_both_mask["W_topk16"] @ Z_masked_w)
    r2_soft_mask_both = float(1.0 - (p_soft_mask_both - dz0_norm).square().mean().item() / tgt_var)
    p_soft_donor_shuf = rm.forward_pred(ctx_0, rc_donor_shuf["W_topk16"] @ Z_shuf_w)
    r2_soft_donor_shuf = float(1.0 - (p_soft_donor_shuf - dz0_norm).square().mean().item() / tgt_var)

    np.savez(
        wrist_npz,
        Z_masked_wrist=Z_masked_w.cpu().numpy().astype(np.float32),
        Z_zero_wrist=Z_zero_w.cpu().numpy().astype(np.float32),
        Z_shuf_wrist=Z_shuf_w.cpu().numpy().astype(np.float32),
        U_donor_masked_wrist=U_donor_masked_w.cpu().numpy().astype(np.float32),
        U_donor_zero_wrist=U_donor_zero_w.cpu().numpy().astype(np.float32),
        U_donor_shuf_wrist=U_donor_shuf_w.cpu().numpy().astype(np.float32),
        S_both_masked_wrist=rc_both_mask["S_scaled"].cpu().numpy().astype(np.float32),
        C_both_masked_wrist=rc_both_mask["C_raw"].cpu().numpy().astype(np.float32),
        S_donor_masked_wrist=rc_donor_mask["S_scaled"].cpu().numpy().astype(np.float32),
        S_donor_shuf_wrist=rc_donor_shuf["S_scaled"].cpu().numpy().astype(np.float32),
    )

    # 4. DROID Held-Out Val Non-Shared-Wrist Reuse/Router/Utility Audit
    print(f"[Extract:{model_key}] Running DROID non-shared-wrist Reuse/Router/Utility audit...", flush=True)
    droid_cam_audit = run_droid_camera_reuse_audit(enc, fm, device, n_eps=400)

    off = ~torch.eye(N, device=device, dtype=torch.bool)
    u_off = U_mat[off]
    summary = {
        "model_key": model_key,
        "label": spec["label"],
        "ckpt": spec["ckpt"],
        "step": int(pl.get("step", -1)),
        "anchor_e0_sha256": anc_sha,
        "delta_z0_rms": round(dz0_rms, 6),
        "router_temp": round(float(rc["temp"].item()), 5),
        "n_samples": N,
        "r2_null": round(r2_null, 5),
        "r2_soft16": round(r2_soft16, 5),
        "r2_top1": round(r2_top1, 5),
        "r2_soft16_masked_wrist_both": round(r2_soft_mask_both, 5),
        "r2_soft16_shuf_wrist_donor": round(r2_soft_donor_shuf, 5),
        "mean_L_null": round(float(L_null.mean().item()), 5),
        "mean_L_self": round(float(L_self.mean().item()), 5),
        "mean_L_soft16": round(float(L_soft16.mean().item()), 5),
        "mean_L_top1": round(float(L_top1.mean().item()), 5),
        "mean_gain_soft16_over_null": round(float((L_null - L_soft16).mean().item()), 5),
        "mean_gain_top1_over_null": round(float((L_null - L_top1).mean().item()), 5),
        "u_offdiag_mean": round(float(u_off.mean().item()), 5),
        "u_offdiag_std": round(float(u_off.std().item()), 5),
        "u_offdiag_pos_frac": round(float((u_off > 0).float().mean().item()), 4),
        "u_offdiag_p90": round(float(torch.quantile(u_off, 0.90).item()), 5),
        "u_offdiag_p95": round(float(torch.quantile(u_off, 0.95).item()), 5),
        "droid_camera_reuse_audit": droid_cam_audit,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(summary, summary_json)
    print(
        f"[Extract:{model_key} DONE] {summary['elapsed_sec']}s | "
        f"R2(null={r2_null:.4f}, soft16={r2_soft16:.4f}, top1={r2_top1:.4f}, maskW={r2_soft_mask_both:.4f}) | "
        f"U_pos={summary['u_offdiag_pos_frac']*100:.1f}% | "
        f"DROID U_R@1(sharedW={droid_cam_audit['shared_wrist']['utility']['r1_pct']:.1f}%, "
        f"maskBoth={droid_cam_audit['masked_wrist_both']['utility']['r1_pct']:.1f}%)",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=list(MODEL_ORDER), choices=list(MODEL_ORDER))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for mk in args.models:
        extract_for_model(mk, device, force=args.force)


if __name__ == "__main__":
    main()
