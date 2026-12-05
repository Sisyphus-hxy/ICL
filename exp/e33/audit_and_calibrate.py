"""E33 Stage 1 — Gradient Scale Calibration & Independent-Val (`S5_cal_val`) Weight Sweep.

Strict Zero-Leakage Guarantee:
  - Uses ONLY `S5_cal_val` (140 episodes) and `S5_cal_train` (560 episodes, for linear probe fit).
  - NEVER touches `val_v100` (1,555 held-out Val eps) or `libero_unseen` (800 unseen Test eps).

Two modes:
  1. `--mode grad_audit`:
     Runs unmodified `B_reuse` (seed 42) and measures exact `LocalBehaviorEncoder` (42.55M)
     gradient norms & pairwise cosine alignments at step=600 and step=2000 for:
       L_LAM, 0.25*L_CVGeo, 0.25*L_reuse, base_sum, L_mean, L_uni (t=2),
       L_vicreg (full 1536D), L_vic_var, and L_vic_cov.
  2. `--mode sweep`:
     Runs short controlled training runs (default 3,000 steps, bit-identical seed-42 init &
     data stream) across candidate weights calibrated from the gradient audit, evaluating
     global geometry, local behavior geometry, and behavior preservation strictly on `S5_cal_val`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.train import atomic_write_json, seed_everything
from e16.video_relations import RichPairedBatchSampler, VideoMotionLocalBank, compute_clip_state_change_targets
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e29.compat_data import build_or_load_e29_s5_compat_cache
from e29.eval_representation import fast_roc_auc
from e29.model import E29BehaviorModel
from e29.pretrain import evaluate_s5_cal_val_compat

from . import (
    CV_GEO_CCA_CKPT,
    DEFAULT_DENSE_CACHE_DIR,
    E5_CACHE_DIR,
    E33_AUDIT_DIR,
    MOTION_CACHE_DIR,
    OP_DIM,
    ensure_dirs,
)
from .regularizers import (
    compute_e33_geo_reg_loss,
    compute_mean_centering_loss,
    compute_uniformity_loss,
    compute_vicreg_zop_loss,
)


def _flat_encoder_grad(model: E29BehaviorModel, loss: torch.Tensor) -> torch.Tensor:
    params = [p for p in model.local_encoder.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    parts = [
        (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device))
        for g, p in zip(grads, params)
    ]
    return torch.cat(parts, dim=0)


def measure_e33_gradient_diagnostics(
    model: E29BehaviorModel,
    cv_geo_enc: LinearCVCCAEncoder,
    u_batch: Dict[str, Any],
    *,
    lambda_vid: float = 0.25,
    lambda_reuse: float = 0.25,
    unif_t: float = 2.0,
    vic_std_target: float = 1.0,
    vic_cov_weight: float = 0.04,
) -> Dict[str, Any]:
    """Compute per-term `LocalBehaviorEncoder` gradient norms and pairwise cosines."""
    model.train()
    device = next(model.parameters()).device
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    with amp_ctx:
        b_u = model.encode_local_behavior(u_batch["clip_rgb"], u_batch["clip_pad_mask"])

    lam_loss, _ = model.urbe.compute_lam_loss(b_u, u_batch["clip_rgb"], u_batch["clip_pad_mask"], None)
    with torch.no_grad():
        u_cv, agree = cv_geo_enc.encode_canonical(u_batch["clip_motion"], u_batch["clip_pad_mask"])
        pw = torch.sigmoid((agree - 0.15) / 0.20)
    z_op_u = b_u[:, :, :OP_DIM]
    vid_loss, _ = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)

    assert model.reuse_module is not None
    z_reuse = b_u[:, :, : model.urbe.reuse_dim]
    reu_loss, _ = model.reuse_module.forward_loss(
        z_reuse,
        z_reuse,
        u_batch["clip_rgb"],
        u_batch["clip_pad_mask"],
        u_batch["ep_ids"],
        task_ids=None,
        clip_motion=None,
        encoder_fn=model.encode_local_behavior,
        extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
        use_cycle=True,
        use_equiv=True,
    )

    l_mean, s_mean = compute_mean_centering_loss(z_op_u)
    l_unif, s_unif = compute_uniformity_loss(z_op_u, t=unif_t)
    l_vic, s_vic = compute_vicreg_zop_loss(z_op_u, std_target=vic_std_target, cov_weight=vic_cov_weight)
    # Also isolate variance vs covariance gradients separately for clean VICReg balance audit!
    x_v = z_op_u.float().reshape(z_op_u.shape[0], -1)
    xc_v = x_v - x_v.mean(dim=0, keepdim=True)
    std_v = torch.sqrt(xc_v.var(dim=0, unbiased=False) + 1e-4)
    l_vic_var = F.relu(float(vic_std_target) - std_v).mean()
    cov_v = (xc_v.T @ xc_v) / max(float(x_v.shape[0] - 1), 1.0)
    off_v = ~torch.eye(x_v.shape[1], device=x_v.device, dtype=torch.bool)
    l_vic_cov = cov_v[off_v].square().sum() / float(x_v.shape[1])

    g_lam = _flat_encoder_grad(model, lam_loss)
    g_vid = _flat_encoder_grad(model, lambda_vid * vid_loss)
    g_reu = _flat_encoder_grad(model, lambda_reuse * reu_loss)
    g_mean = _flat_encoder_grad(model, l_mean)
    g_unif = _flat_encoder_grad(model, l_unif)
    g_vic = _flat_encoder_grad(model, l_vic)
    g_vic_var = _flat_encoder_grad(model, l_vic_var)
    g_vic_cov = _flat_encoder_grad(model, l_vic_cov)

    vecs = {
        "lam": g_lam,
        "cvgeo_w": g_vid,
        "reuse_w": g_reu,
        "base_sum": g_lam + g_vid + g_reu,
        "mean_raw": g_mean,
        "unif_raw": g_unif,
        "vicreg_raw": g_vic,
        "vic_var_raw": g_vic_var,
        "vic_cov_raw": g_vic_cov,
    }
    norms = {k: float(v.norm().item()) for k, v in vecs.items()}
    cosines: Dict[str, float] = {}
    keys = list(vecs.keys())
    for i, ki in enumerate(keys):
        for kj in keys[i + 1 :]:
            c = float(torch.dot(vecs[ki], vecs[kj]).item() / max(norms[ki] * norms[kj], 1e-12))
            cosines[f"{ki}__vs__{kj}"] = round(c, 5)

    suggested: Dict[str, Dict[str, float]] = {}
    for rk in ("mean_raw", "unif_raw", "vicreg_raw", "vic_var_raw", "vic_cov_raw"):
        gn = max(norms[rk], 1e-12)
        suggested[rk] = {
            f"pct_{p}_of_base": round((p / 100.0) * norms["base_sum"] / gn, 5)
            for p in (5, 10, 20, 40)
        }
        suggested[rk]["pct_25_of_reuse"] = round(0.25 * norms["reuse_w"] / gn, 5)
        suggested[rk]["pct_50_of_reuse"] = round(0.50 * norms["reuse_w"] / gn, 5)

    return {
        "loss_values": {
            "lam": round(float(lam_loss.item()), 5),
            "cvgeo_raw": round(float(vid_loss.item()), 5),
            "reuse_raw": round(float(reu_loss.item()), 5),
            "mean_raw": round(float(l_mean.item()), 5),
            "unif_raw": round(float(l_unif.item()), 5),
            "vicreg_raw": round(float(l_vic.item()), 5),
            "vic_var_raw": round(float(l_vic_var.item()), 5),
            "vic_cov_raw": round(float(l_vic_cov.item()), 5),
            "zop_std_mean": round(float(s_vic["geo_reg_zop_std_mean"].item()), 5),
            "zop_std_min": round(float(s_vic["geo_reg_zop_std_min"].item()), 5),
            "batch_aniso": round(float(s_mean["geo_reg_batch_aniso"].item()), 5),
        },
        "encoder_grad_norms": {k: round(v, 5) for k, v in norms.items()},
        "grad_norm_ratio_vs_base": {
            k: round(norms[k] / max(norms["base_sum"], 1e-12), 5) for k in keys
        },
        "suggested_lambdas": suggested,
        "pairwise_grad_cosines": cosines,
    }


@torch.inference_mode()
def evaluate_s5_cal_val_full(
    model: E29BehaviorModel,
    bank: VideoMotionLocalBank,
    compat_cache: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Comprehensive independent validation strictly on `S5_cal_val` (140 eps, ~2,100 segs).

    Computes:
      - Global Geometry: anisotropy_mean_cos, uniformity_t2, effective_rank, participation_ratio,
        dim_std_mean/min, cov_offdiag_rms, mean_abs_corr, inter_token_cos
      - Local Behavior Geometry (cross-episode pairs inside S5_cal_val):
        xscene_same_beh (raw/centered), samescene_diff_beh (raw/centered),
        within_between_ratio (raw/centered), ratio_xscene_vs_samescene (raw/centered),
        visual_trap_auroc (raw/centered)
      - Behavior Information Preservation:
        calval_action_r2_raw, calval_action_r2_norm, calval_zop_d_act_t1, calval_zop_compat_hit1,
        calval_zop_gp_acc1, calval_zop_ct_acc1, calval_dv_r2, calval_dv_mse
    """
    model.eval()
    va = compat_cache["cal_val"]
    tr = compat_cache["cal_train"]

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    def _encode_pack(pack: Dict[str, torch.Tensor], compute_dv: bool = False):
        ep_np = pack["seg_ep_ids"].numpy()
        fr_np = pack["seg_frames"].numpy()
        n = len(ep_np)
        b_list = []
        dv_sse = dv_sst = 0.0
        dv_cnt = 0
        for s in range(0, n, 512):
            e = min(s + 512, n)
            rich = bank.gather_rich_batch(ep_np[s:e], fr_np[s:e], include_actions=False)
            with amp_ctx:
                b = model.encode_local_behavior(rich["clip_rgb"], rich["clip_pad_mask"])
            b_list.append(b.float())
            if compute_dv:
                tgts = compute_clip_state_change_targets(rich["clip_rgb"], rich["clip_pad_mask"])
                pred_dv, _ = model.predict_state_change_from_b(tgts["v0"], b)
                w = tgts["seg_valid"][:, :, None, None]
                dv_sse += float(((pred_dv - tgts["delta_v_seg"]).square() * w).sum().item())
                dv_sst += float((tgts["delta_v_seg"].square() * w).sum().item())
                dv_cnt += int(w.sum().item())
        b_all = torch.cat(b_list, dim=0)
        dv_metrics = {}
        if compute_dv:
            dv_metrics = {
                "calval_dv_mse": round(float(dv_sse / max(dv_cnt * 2 * 768, 1)), 6),
                "calval_dv_r2": round(float(1.0 - dv_sse / max(dv_sst, 1e-8)), 5),
            }
        return b_all, dv_metrics

    b_va, dv_m = _encode_pack(va, compute_dv=True)
    b_tr, _ = _encode_pack(tr, compute_dv=False)

    N_va = b_va.shape[0]
    z_op_va = b_va[:, :, :OP_DIM].reshape(N_va, -1)  # (N_va, 1536)
    z_op_tr = b_tr[:, :, :OP_DIM].reshape(b_tr.shape[0], -1)

    # 1. Global Geometry & Spectral Stats on S5_cal_val
    zt = z_op_va.double()
    zc = zt - zt.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(float(N_va - 1), 1.0)
    eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
    tot = eigvals.sum().clamp_min(1e-12)
    p = (eigvals / tot).clamp_min(1e-12)
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    pr = float((tot * tot / (eigvals * eigvals).sum().clamp_min(1e-12)).item())
    stds = zc.std(dim=0)
    D = zt.shape[1]
    off_d = ~torch.eye(D, device=device, dtype=torch.bool)
    cov_off_rms = float(cov[off_d].square().mean().sqrt().item())
    corr = cov / (stds[:, None] * stds[None, :]).clamp_min(1e-8)
    mean_abs_corr = float(corr[off_d].abs().mean().item())

    # Inter-token cosine on z_op (N_va, 4, 384)
    tok = F.normalize(b_va[:, :, :OP_DIM], dim=-1, eps=1e-6)
    inter = torch.bmm(tok, tok.transpose(1, 2))
    inter_cos = float(inter[:, ~torch.eye(4, device=device, dtype=torch.bool)].mean().item())

    # Normalized & Centered representations
    zu = F.normalize(z_op_va, dim=-1, eps=1e-6)
    zc_u = F.normalize(z_op_va - z_op_va.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)

    # Exact cross-episode pairwise matrices on S5_cal_val (N_va ~ 2100 -> 2100x2100 is tiny on GPU!)
    ep = va["seg_ep_ids"].to(device)
    phi = va["phi"].to(device=device, dtype=torch.float32)
    gp = va["grip_phase"].to(device)
    ct = va["contact_state"].to(device)
    vag = va["v0_agent"].to(device=device, dtype=torch.float32)
    mdir = va["move_dir"].to(device=device, dtype=torch.float32)
    mag = va["move_mag"].to(device=device, dtype=torch.float32)

    diff_ep = ep[:, None] != ep[None, :]
    triu = torch.triu(torch.ones((N_va, N_va), device=device, dtype=torch.bool), diagonal=1)
    valid = diff_ep & triu

    sim_raw = zu @ zu.T
    sim_cent = zc_u @ zc_u.T
    d_raw = (1.0 - sim_raw).clamp_min(0.0)
    d_cent = (1.0 - sim_cent).clamp_min(0.0)

    # Global anisotropy & uniformity on all valid cross-episode pairs
    d_rand_raw = d_raw[valid]
    d_rand_cent = d_cent[valid]
    aniso_raw = float((1.0 - d_rand_raw).mean().item())
    aniso_cent = float((1.0 - d_rand_cent).mean().item())
    v_unif = -2.0 * (2.0 * d_rand_raw.double())
    unif_raw = float((torch.logsumexp(v_unif, dim=0) - math.log(int(v_unif.numel()))).item())
    v_unif_c = -2.0 * (2.0 * d_rand_cent.double())
    unif_cent = float((torch.logsumexp(v_unif_c, dim=0) - math.log(int(v_unif_c.numel()))).item())

    # 2. Local Behavior Geometry on S5_cal_val
    d_act = torch.cdist(phi, phi, p=2)
    ag_c = vag @ vag.T
    dir_c = mdir @ mdir.T
    both_mov = (mag[:, None] > 0.08) & (mag[None, :] > 0.08)
    same_gp = gp[:, None] == gp[None, :]
    same_ct = ct[:, None] == ct[None, :]

    same_beh = valid & same_gp & same_ct & (d_act <= 0.48) & ((~both_mov) | (dir_c >= 0.50))
    diff_beh = valid & ((d_act >= 0.80) | (~same_gp))

    # Cross-scene same-behavior vs Same-scene diff-behavior (visual trap)
    xscene_same = same_beh & (ag_c <= 0.72)
    samescene_diff = diff_beh & (ag_c >= 0.85)

    def _m(mat: torch.Tensor, mask: torch.Tensor) -> float:
        return round(float(mat[mask].mean().item()), 5) if mask.any() else float("nan")

    def _auroc(mat: torch.Tensor, pos_m: torch.Tensor, neg_m: torch.Tensor) -> float:
        if not (pos_m.any() and neg_m.any()):
            return float("nan")
        dp = mat[pos_m].cpu().numpy()
        dn = mat[neg_m].cpu().numpy()
        # Cap at 50k each deterministically if huge
        if len(dp) > 50000:
            dp = dp[:: max(1, len(dp) // 50000)]
        if len(dn) > 50000:
            dn = dn[:: max(1, len(dn) // 50000)]
        y = np.concatenate([np.ones(len(dp), dtype=np.int64), np.zeros(len(dn), dtype=np.int64)])
        s = np.concatenate([-dp, -dn])
        return round(fast_roc_auc(y, s), 5)

    d_xs_raw = _m(d_raw, xscene_same)
    d_xs_cent = _m(d_cent, xscene_same)
    d_sd_raw = _m(d_raw, samescene_diff)
    d_sd_cent = _m(d_cent, samescene_diff)
    d_sb_raw = _m(d_raw, same_beh)
    d_db_raw = _m(d_raw, diff_beh)
    d_sb_cent = _m(d_cent, same_beh)
    d_db_cent = _m(d_cent, diff_beh)

    # 3. Behavior Preservation (S5_cal_train -> S5_cal_val retrieval + Ridge Action R^2 on both raw & norm z_op)
    cal_compat = evaluate_s5_cal_val_compat(model, bank, compat_cache, device)

    # Also compute Ridge Action R^2 on raw (unnormalized) z_op (matches E32 linear probe protocol!)
    a_tr = tr["a7"].to(device=device, dtype=torch.float32).reshape(len(z_op_tr), -1)
    a_va = va["a7"].to(device=device, dtype=torch.float32).reshape(N_va, -1)
    mu_x = z_op_tr.mean(0, keepdim=True)
    mu_a = a_tr.mean(0, keepdim=True)
    Xc = z_op_tr - mu_x
    Ac = a_tr - mu_a
    gram = Xc.T @ Xc
    eye = torch.eye(gram.shape[0], device=device, dtype=torch.float32)
    W = torch.linalg.solve(gram + 10.0 * eye, Xc.T @ Ac)
    pred = (z_op_va - mu_x) @ W + mu_a
    var_a = (a_va - a_va.mean(0, keepdim=True)).square().mean().clamp_min(1e-8)
    r2_raw = float((1.0 - (pred - a_va).square().mean() / var_a).item())

    return {
        "n_calval_segs": int(N_va),
        "n_xscene_same_pairs": int(xscene_same.sum().item()),
        "n_samescene_diff_pairs": int(samescene_diff.sum().item()),
        "global_geometry": {
            "anisotropy_mean_cos_raw": round(aniso_raw, 5),
            "anisotropy_mean_cos_cent": round(aniso_cent, 5),
            "uniformity_t2_raw": round(unif_raw, 5),
            "uniformity_t2_cent": round(unif_cent, 5),
            "effective_rank": round(erank, 3),
            "participation_ratio": round(pr, 3),
            "dim_std_mean": round(float(stds.mean().item()), 5),
            "dim_std_min": round(float(stds.min().item()), 5),
            "cov_offdiag_rms": round(cov_off_rms, 5),
            "mean_abs_corr": round(mean_abs_corr, 5),
            "inter_token_cos": round(inter_cos, 5),
        },
        "local_geometry": {
            "xscene_same_beh_raw_dcos": d_xs_raw,
            "xscene_same_beh_cent_dcos": d_xs_cent,
            "samescene_diff_beh_raw_dcos": d_sd_raw,
            "samescene_diff_beh_cent_dcos": d_sd_cent,
            "within_between_ratio_raw": round(d_sb_raw / max(d_db_raw, 1e-8), 5),
            "within_between_ratio_cent": round(d_sb_cent / max(d_db_cent, 1e-8), 5),
            "ratio_xscene_vs_samescene_raw": round(d_xs_raw / max(d_sd_raw, 1e-8), 5),
            "ratio_xscene_vs_samescene_cent": round(d_xs_cent / max(d_sd_cent, 1e-8), 5),
            "visual_trap_auroc_raw": _auroc(d_raw, xscene_same, samescene_diff),
            "visual_trap_auroc_cent": _auroc(d_cent, xscene_same, samescene_diff),
        },
        "behavior_preservation": {
            "calval_action_r2_raw_zop": round(r2_raw, 5),
            **cal_compat,
            **dv_m,
        },
    }


def run_grad_audit(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    bank = VideoMotionLocalBank(
        e5_cache_dir=E5_CACHE_DIR,
        dense_cache_dir=DEFAULT_DENSE_CACHE_DIR,
        motion_cache_dir=MOTION_CACHE_DIR,
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        seed=args.seed,
        train_episode_fraction=1.0,
        subset_seed=args.seed,
    )
    cv_pl = torch.load(CV_GEO_CCA_CKPT, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for par in cv_geo_enc.parameters():
        par.requires_grad_(False)

    model = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=args.seed,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, betas=(0.95, 0.999), weight_decay=1e-5)
    unlabeled_sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=args.seed, include_actions=False)

    def _inf():
        ep = 1
        while True:
            yield from unlabeled_sampler.iter_batches(ep, 256)
            ep += 1

    it = _inf()
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    audit_steps = {600, args.steps}
    snapshots: Dict[str, Any] = {}
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        model.train()
        batch = next(it)
        assert batch["actions_10d"] is None
        warm = min(1.0, step / 500.0)
        lr = 2.0e-4 * min(1.0, step / 150.0)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if step in audit_steps:
            # Average gradient norms across 3 consecutive batches for low-variance estimate
            snaps = []
            b_cur = batch
            for bi in range(3):
                if bi > 0:
                    b_cur = next(it)
                snaps.append(
                    measure_e33_gradient_diagnostics(
                        model,
                        cv_geo_enc,
                        b_cur,
                        lambda_vid=0.25,
                        lambda_reuse=0.25,
                        unif_t=args.unif_t,
                        vic_std_target=args.vic_std_target,
                        vic_cov_weight=args.vic_cov_weight,
                    )
                )
            # Store detailed first snapshot + 3-batch mean norms & suggested lambdas
            mean_norms = {
                k: round(float(np.mean([s["encoder_grad_norms"][k] for s in snaps])), 5)
                for k in snaps[0]["encoder_grad_norms"]
            }
            mean_losses = {
                k: round(float(np.mean([s["loss_values"][k] for s in snaps])), 5)
                for k in snaps[0]["loss_values"]
            }
            mean_cos = {
                k: round(float(np.mean([s["pairwise_grad_cosines"][k] for s in snaps])), 5)
                for k in snaps[0]["pairwise_grad_cosines"]
            }
            sug = {}
            for rk in ("mean_raw", "unif_raw", "vicreg_raw", "vic_var_raw", "vic_cov_raw"):
                gn = max(mean_norms[rk], 1e-12)
                sug[rk] = {
                    f"pct_{p}_of_base": round((p / 100.0) * mean_norms["base_sum"] / gn, 5)
                    for p in (5, 10, 20, 40)
                }
                sug[rk]["pct_25_of_reuse"] = round(0.25 * mean_norms["reuse_w"] / gn, 5)
                sug[rk]["pct_50_of_reuse"] = round(0.50 * mean_norms["reuse_w"] / gn, 5)
            snapshots[f"step_{step}"] = {
                "loss_values_3b_mean": mean_losses,
                "encoder_grad_norms_3b_mean": mean_norms,
                "pairwise_grad_cosines_3b_mean": mean_cos,
                "suggested_lambdas_3b_mean": sug,
            }
            print(
                f"[E33 GradAudit step={step}] norms: base={mean_norms['base_sum']:.4f} "
                f"(lam={mean_norms['lam']:.4f}, geo={mean_norms['cvgeo_w']:.4f}, reu={mean_norms['reuse_w']:.4f}) | "
                f"raw reg norms: mean={mean_norms['mean_raw']:.4f}, unif={mean_norms['unif_raw']:.4f}, "
                f"vic={mean_norms['vicreg_raw']:.4f} (var={mean_norms['vic_var_raw']:.4f}, cov={mean_norms['vic_cov_raw']:.4f})",
                flush=True,
            )
            print(f"  Suggested lambdas (10%/20%/40% of base): {json.dumps(sug)}", flush=True)

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            b_u = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])
        lam_loss, _ = model.urbe.compute_lam_loss(b_u, batch["clip_rgb"], batch["clip_pad_mask"], None)
        with torch.no_grad():
            u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])
            pw = torch.sigmoid((agree - 0.15) / 0.20)
        vid_loss, _ = compute_weighted_displacement_loss(b_u[:, :, :OP_DIM], u_cv, pair_weights=pw)
        do_ce = step > 500
        zr = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, _ = model.reuse_module.forward_loss(
            zr, zr, batch["clip_rgb"], batch["clip_pad_mask"], batch["ep_ids"],
            task_ids=None, clip_motion=None,
            encoder_fn=model.encode_local_behavior if do_ce else None,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=do_ce, use_equiv=do_ce,
        )
        tot = lam_loss + (0.25 * warm) * vid_loss + (0.25 * warm) * reu_loss
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

    out_path = E33_AUDIT_DIR / "grad_scale_audit.json"
    atomic_write_json(
        {
            "seed": args.seed,
            "steps": args.steps,
            "unif_t": args.unif_t,
            "vic_std_target": args.vic_std_target,
            "vic_cov_weight": args.vic_cov_weight,
            "wall_sec": round(time.monotonic() - t0, 1),
            "snapshots": snapshots,
        },
        out_path,
    )
    print(f"[E33 GradAudit] Saved -> {out_path}", flush=True)
    return out_path


def run_short_sweep_one(
    *,
    tag: str,
    reg_type: str,
    lambda_geo_reg: float,
    unif_t: float,
    vic_std_target: float,
    vic_cov_weight: float,
    steps: int,
    bank: VideoMotionLocalBank,
    cv_geo_enc: LinearCVCCAEncoder,
    compat_cache: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    out_path = E33_AUDIT_DIR / f"sweep_{tag}.json"
    if out_path.is_file():
        print(f"[E33 Sweep] Skip existing {tag}", flush=True)
        return json.loads(out_path.read_text())

    t0 = time.monotonic()
    model = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=seed,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, betas=(0.95, 0.999), weight_decay=1e-5)
    unlabeled_sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=seed, include_actions=False)

    def _inf():
        ep = 1
        while True:
            yield from unlabeled_sampler.iter_batches(ep, 256)
            ep += 1

    it = _inf()
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    acc = {"lam": 0.0, "vid": 0.0, "reu": 0.0, "geo_reg": 0.0}
    cnt = 0
    for step in range(1, steps + 1):
        model.train()
        batch = next(it)
        assert batch["actions_10d"] is None
        warm = min(1.0, step / 500.0)
        lr = 2.0e-4 * min(1.0, step / 150.0)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            b_u = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])

        lam_loss, _ = model.urbe.compute_lam_loss(b_u, batch["clip_rgb"], batch["clip_pad_mask"], None)
        with torch.no_grad():
            u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])
            pw = torch.sigmoid((agree - 0.15) / 0.20)
        z_op_u = b_u[:, :, :OP_DIM]
        vid_loss, _ = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)

        do_ce = step > 500
        zr = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, _ = model.reuse_module.forward_loss(
            zr, zr, batch["clip_rgb"], batch["clip_pad_mask"], batch["ep_ids"],
            task_ids=None, clip_motion=None,
            encoder_fn=model.encode_local_behavior if do_ce else None,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=do_ce, use_equiv=do_ce,
        )

        geo_reg_loss = b_u.new_zeros(())
        if reg_type != "none" and lambda_geo_reg > 0.0:
            geo_reg_loss, _ = compute_e33_geo_reg_loss(
                reg_type,
                z_op_u,
                unif_t=unif_t,
                vic_std_target=vic_std_target,
                vic_cov_weight=vic_cov_weight,
            )

        tot = (
            lam_loss
            + (0.25 * warm) * vid_loss
            + (0.25 * warm) * reu_loss
            + (lambda_geo_reg * warm) * geo_reg_loss
        )
        tot.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        if step > steps - 200:
            acc["lam"] += float(lam_loss.item())
            acc["vid"] += float(vid_loss.item())
            acc["reu"] += float(reu_loss.item())
            acc["geo_reg"] += float(geo_reg_loss.item())
            cnt += 1

    # Measure final gradient ratio at step=steps for reporting
    last_batch = next(it)
    grad_check: Dict[str, float] = {}
    if reg_type != "none" and lambda_geo_reg > 0.0:
        model.train()
        with amp_ctx:
            b_g = model.encode_local_behavior(last_batch["clip_rgb"], last_batch["clip_pad_mask"])
        lam_g, _ = model.urbe.compute_lam_loss(b_g, last_batch["clip_rgb"], last_batch["clip_pad_mask"], None)
        with torch.no_grad():
            ucv_g, ag_g = cv_geo_enc.encode_canonical(last_batch["clip_motion"], last_batch["clip_pad_mask"])
            pw_g = torch.sigmoid((ag_g - 0.15) / 0.20)
        vid_g, _ = compute_weighted_displacement_loss(b_g[:, :, :OP_DIM], ucv_g, pair_weights=pw_g)
        zr_g = b_g[:, :, : model.urbe.reuse_dim]
        reu_g, _ = model.reuse_module.forward_loss(
            zr_g, zr_g, last_batch["clip_rgb"], last_batch["clip_pad_mask"], last_batch["ep_ids"],
            task_ids=None, clip_motion=None,
            encoder_fn=model.encode_local_behavior,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=True, use_equiv=True,
        )
        reg_g, _ = compute_e33_geo_reg_loss(
            reg_type, b_g[:, :, :OP_DIM], unif_t=unif_t, vic_std_target=vic_std_target, vic_cov_weight=vic_cov_weight
        )
        gb = _flat_encoder_grad(model, lam_g + 0.25 * vid_g + 0.25 * reu_g)
        gr = _flat_encoder_grad(model, lambda_geo_reg * reg_g)
        nb = float(gb.norm().item())
        nr = float(gr.norm().item())
        grad_check = {
            "base_grad_norm": round(nb, 5),
            "weighted_reg_grad_norm": round(nr, 5),
            "reg_to_base_grad_ratio": round(nr / max(nb, 1e-12), 5),
            "reg_vs_base_grad_cos": round(float(torch.dot(gb, gr).item() / max(nb * nr, 1e-12)), 5),
        }

    cal_val = evaluate_s5_cal_val_full(model, bank, compat_cache, device)
    res = {
        "tag": tag,
        "reg_type": reg_type,
        "lambda_geo_reg": float(lambda_geo_reg),
        "unif_t": float(unif_t),
        "vic_std_target": float(vic_std_target),
        "vic_cov_weight": float(vic_cov_weight),
        "steps": int(steps),
        "seed": int(seed),
        "wall_sec": round(time.monotonic() - t0, 1),
        "last200_losses": {k: round(v / max(cnt, 1), 5) for k, v in acc.items()},
        "grad_check": grad_check,
        "s5_cal_val": cal_val,
    }
    atomic_write_json(res, out_path)
    gg = cal_val["global_geometry"]
    lg = cal_val["local_geometry"]
    bp = cal_val["behavior_preservation"]
    print(
        f"[E33 Sweep:{tag}] {res['wall_sec']}s | aniso={gg['anisotropy_mean_cos_raw']:.4f} "
        f"unif={gg['uniformity_t2_raw']:.3f} erank={gg['effective_rank']:.1f} tok_cos={gg['inter_token_cos']:.3f} | "
        f"xs_cent={lg['xscene_same_beh_cent_dcos']:.4f} wb_r={lg['within_between_ratio_raw']:.4f} "
        f"xs/sd_r={lg['ratio_xscene_vs_samescene_raw']:.4f} trap_auc={lg['visual_trap_auroc_raw']:.4f} | "
        f"act_r2={bp['calval_action_r2_raw_zop']:.4f} dv_r2={bp['calval_dv_r2']:.4f} d1={bp['calval_zop_d_act_t1']:.4f}",
        flush=True,
    )
    return res


def run_sweep(args: argparse.Namespace) -> None:
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bank = VideoMotionLocalBank(
        e5_cache_dir=E5_CACHE_DIR,
        dense_cache_dir=DEFAULT_DENSE_CACHE_DIR,
        motion_cache_dir=MOTION_CACHE_DIR,
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        seed=args.seed,
        train_episode_fraction=1.0,
        subset_seed=args.seed,
    )
    cv_pl = torch.load(CV_GEO_CCA_CKPT, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for par in cv_geo_enc.parameters():
        par.requires_grad_(False)
    compat_cache = build_or_load_e29_s5_compat_cache(device=device, force=False)

    # Parse sweep grid from JSON file or CLI specs
    if args.grid_json is not None:
        configs = json.loads(Path(args.grid_json).read_text())
    else:
        raise ValueError("Please provide --grid-json for --mode sweep")

    my_configs = [c for i, c in enumerate(configs) if (i % args.num_shards) == args.shard_idx]
    for cfg in my_configs:
        run_short_sweep_one(
            tag=cfg["tag"],
            reg_type=cfg["reg_type"],
            lambda_geo_reg=float(cfg["lambda_geo_reg"]),
            unif_t=float(cfg.get("unif_t", 2.0)),
            vic_std_target=float(cfg.get("vic_std_target", 1.0)),
            vic_cov_weight=float(cfg.get("vic_cov_weight", 0.04)),
            steps=int(args.steps),
            bank=bank,
            cv_geo_enc=cv_geo_enc,
            compat_cache=compat_cache,
            device=device,
            seed=int(args.seed),
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", type=str, required=True, choices=("grad_audit", "sweep"))
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--unif-t", type=float, default=2.0)
    p.add_argument("--vic-std-target", type=float, default=1.0)
    p.add_argument("--vic-cov-weight", type=float, default=0.04)
    p.add_argument("--grid-json", type=Path, default=None)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "grad_audit":
        run_grad_audit(args)
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
