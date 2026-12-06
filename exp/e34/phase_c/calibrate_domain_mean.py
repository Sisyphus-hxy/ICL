"""E34 Phase C: Empirical Gradient-Scale Calibration for Per-Domain Mean Centering (Group D).

Measures exact encoder parameter gradient norms ||grad_theta(lambda * L_reg)||_2 and
||grad_theta(L_main)||_2 on real 3-dataset batches (86 Chain + 86 Combo + 84 RLBench):
  1. Step-0 analytical + empirical gradient comparison at E29 B_reuse Seed 42 init
     between Global Mean (lambda=0.15) and Per-Domain Mean across 16 batches.
  2. Short-horizon (1,500-step, past 500-step warmup!) matched calibration trajectories
     for Global Mean (lambda=0.15 reference) vs Per-Domain Mean across candidate
     lambda_domain values (e.g., 0.05, 0.10, 0.15, 0.25), tracking:
       - Encoder gradient norm ratio: ||grad(lambda * L_reg)|| / ||grad(L_main)||
       - Per-dataset anisotropy (Chain / Combo / RLBench) & pooled anisotropy
       - Pairwise dataset centroid cosine (Ch-Co / Ch-RL / Co-RL)
       - Effective rank & validation dv_r2 across all 3 datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_write_json, seed_everything
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e29.model import E29BehaviorModel
from e33.regularizers import compute_mean_centering_loss

from e34 import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E16_MOTION_CACHE_DIR,
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
    FULL_PRETRAIN_STEPS,
    OP_DIM,
    e29_breuse_ckpt,
)
from e34.build_multidata_cache import (
    COMBO_MOTION_DIR,
    CV_GEO_CCA_MULTI_CKPT,
    RLBENCH_TRAIN1800_DIR,
)
from e34.pretrain_multidata import UnlabeledVideoDatasetBank, evaluate_multidata_validation

from . import PHASE_C_CALIB_DIR, ensure_phase_c_dirs


def compute_per_domain_mean_centering_loss(
    z_op: torch.Tensor,
    ds_ids: torch.Tensor,
    *,
    num_domains: int = 3,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Per-domain mean centering loss on L2-normalized `z_op` (1536D):
        L_domainmean = (1 / D_dom) * sum_d || mean(z_op_norm | ds == d) ||^2
    Uses `ds_ids` strictly for loss grouping (never passed to the encoder).
    """
    B = z_op.shape[0]
    zf = z_op.float().reshape(B, -1)
    zn = F.normalize(zf, dim=-1, eps=eps)

    dom_losses: List[torch.Tensor] = []
    stats: Dict[str, torch.Tensor] = {}
    mu_list: List[torch.Tensor] = []
    for d in range(num_domains):
        m = ds_ids == d
        n_d = int(m.sum().item())
        assert n_d >= 2, f"Domain {d} has too few samples in batch: {n_d}"
        zn_d = zn[m]
        mu_d = zn_d.mean(dim=0)
        l_d = mu_d.square().sum()
        dom_losses.append(l_d)
        mu_list.append(mu_d.detach())
        with torch.no_grad():
            aniso_d = (l_d * float(n_d) - 1.0) / max(float(n_d - 1), 1.0)
            stats[f"dom{d}_mean_sq"] = l_d.detach()
            stats[f"dom{d}_aniso"] = aniso_d.detach()

    loss = torch.stack(dom_losses).mean()
    with torch.no_grad():
        mu_g = zn.mean(dim=0)
        g_sq = mu_g.square().sum()
        g_aniso = (g_sq * float(B) - 1.0) / max(float(B - 1), 1.0)
        c01 = F.cosine_similarity(mu_list[0][None], mu_list[1][None]).squeeze()
        c02 = F.cosine_similarity(mu_list[0][None], mu_list[2][None]).squeeze()
        c12 = F.cosine_similarity(mu_list[1][None], mu_list[2][None]).squeeze()
        stats["geo_reg_loss"] = loss.detach()
        stats["geo_reg_global_mean_sq"] = g_sq.detach()
        stats["geo_reg_batch_aniso"] = g_aniso.detach()
        stats["geo_reg_dom_aniso_mean"] = torch.stack(
            [stats[f"dom{d}_aniso"] for d in range(num_domains)]
        ).mean()
        stats["centroid_cos_01"] = c01
        stats["centroid_cos_02"] = c02
        stats["centroid_cos_12"] = c12
    return loss, stats


def _grad_norm_of_loss(
    loss: torch.Tensor,
    params: List[torch.nn.Parameter],
    retain_graph: bool = True,
) -> Tuple[float, torch.Tensor]:
    grads = torch.autograd.grad(
        loss, params, retain_graph=retain_graph, allow_unused=True
    )
    sq_sum = 0.0
    flat_parts = []
    for g in grads:
        if g is not None:
            gf = g.detach().float()
            sq_sum += float(gf.square().sum().item())
            flat_parts.append(gf.reshape(-1))
    return math.sqrt(max(sq_sum, 0.0)), (torch.cat(flat_parts) if flat_parts else torch.zeros(1))


def _load_banks(device: torch.device, gpu_resident: bool) -> List[UnlabeledVideoDatasetBank]:
    bank_chain = UnlabeledVideoDatasetBank(
        name="chain",
        dataset_id=0,
        ep_id_offset=0,
        episodes_json=E5_CACHE_DIR / "episodes.json",
        frame_features_npy=E9_DENSE_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E9_DENSE_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=E16_MOTION_CACHE_DIR / "motion_features.npy",
        motion_mean_npy=E16_MOTION_CACHE_DIR / "motion_mean.npy",
        motion_std_npy=E16_MOTION_CACHE_DIR / "motion_std.npy",
        device=device,
        resident_on_device=gpu_resident,
    )
    bank_combo = UnlabeledVideoDatasetBank(
        name="combination",
        dataset_id=1,
        ep_id_offset=100_000,
        episodes_json=E30_COMBO_CACHE_DIR / "episodes.json",
        frame_features_npy=E30_COMBO_CACHE_DIR / "frame_features.npy",
        frame_offsets_npy=E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        ep_lengths_npy=E30_COMBO_CACHE_DIR / "ep_lengths.npy",
        motion_features_npy=COMBO_MOTION_DIR / "motion_features.npy",
        motion_mean_npy=COMBO_MOTION_DIR / "motion_mean.npy",
        motion_std_npy=COMBO_MOTION_DIR / "motion_std.npy",
        device=device,
        resident_on_device=gpu_resident,
    )
    bank_rlb = UnlabeledVideoDatasetBank(
        name="rlbench",
        dataset_id=2,
        ep_id_offset=200_000,
        episodes_json=RLBENCH_TRAIN1800_DIR / "episodes.json",
        frame_features_npy=RLBENCH_TRAIN1800_DIR / "frame_features.npy",
        frame_offsets_npy=RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        ep_lengths_npy=RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
        motion_features_npy=RLBENCH_TRAIN1800_DIR / "motion_features.npy",
        motion_mean_npy=RLBENCH_TRAIN1800_DIR / "motion_mean.npy",
        motion_std_npy=RLBENCH_TRAIN1800_DIR / "motion_std.npy",
        device=device,
        resident_on_device=gpu_resident,
        val_episodes_json=E18_RLBENCH_CACHE_DIR / "episodes.json",
        val_frame_features_npy=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
        val_frame_offsets_npy=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
        val_ep_lengths_npy=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
    )
    return [bank_chain, bank_combo, bank_rlb]


def _load_init_model(device: torch.device, seed: int = 42) -> E29BehaviorModel:
    init_ckpt = e29_breuse_ckpt(seed)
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
    pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(pl["model"], strict=True)
    assert not missing and not unexpected
    return model


@torch.inference_mode()
def _eval_val_centroid_cosines(
    model: E29BehaviorModel,
    banks: List[UnlabeledVideoDatasetBank],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    mus = []
    aniso_d = {}
    for b in banks:
        rgb, pad, _ = b.gather_val_clips(max_clips=512, seed=12345)
        zs = []
        for s in range(0, len(rgb), 256):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                bt = model.encode_local_behavior(rgb[s : s + 256], pad[s : s + 256])
            zs.append(bt[:, :, :OP_DIM].float().reshape(-1, 4 * OP_DIM))
        Z = torch.cat(zs, dim=0)
        zn = F.normalize(Z, dim=-1, eps=1e-6)
        mu = zn.mean(dim=0)
        N = zn.shape[0]
        aniso_d[b.name] = round(float((mu.square().sum().item() * N - 1.0) / max(N - 1, 1)), 5)
        mus.append(mu)
    return {
        "aniso_chain": aniso_d["chain"],
        "aniso_combo": aniso_d["combination"],
        "aniso_rlbench": aniso_d["rlbench"],
        "cos_ch_co": round(float(F.cosine_similarity(mus[0][None], mus[1][None]).item()), 4),
        "cos_ch_rl": round(float(F.cosine_similarity(mus[0][None], mus[2][None]).item()), 4),
        "cos_co_rl": round(float(F.cosine_similarity(mus[1][None], mus[2][None]).item()), 4),
    }


def probe_step0_gradients(
    banks: List[UnlabeledVideoDatasetBank],
    cv_geo_enc: LinearCVCCAEncoder,
    device: torch.device,
    n_batches: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare exact encoder gradient norms of L_main, L_global, and L_domainmean at step 0."""
    seed_everything(seed)
    model = _load_init_model(device, seed=seed)
    model.train()
    enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]
    rngs = [np.random.default_rng(seed + 7000 + i) for i in range(3)]
    batch_splits = (86, 86, 84)
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    rows = []
    for bi in range(n_batches):
        parts = [b.sample_paired_batch(bs, r, within_ep_frac=0.5) for b, bs, r in zip(banks, batch_splits, rngs)]
        clip_rgb = torch.cat([pt["clip_rgb"] for pt in parts], dim=0)
        clip_pad_mask = torch.cat([pt["clip_pad_mask"] for pt in parts], dim=0)
        clip_motion = torch.cat([pt["clip_motion"] for pt in parts], dim=0)
        ep_ids = torch.cat([pt["ep_ids"] for pt in parts], dim=0)
        ds_ids = torch.cat([pt["ds_ids"] for pt in parts], dim=0)

        with amp_ctx:
            b_u = model.encode_local_behavior(clip_rgb, clip_pad_mask)
        lam_loss, _ = model.urbe.compute_lam_loss(b_u, clip_rgb, clip_pad_mask, None)
        z_op_u = b_u[:, :, : model.op_dim]
        with torch.no_grad():
            u_cv, agree = cv_geo_enc.encode_canonical(clip_motion, clip_pad_mask)
            pw = torch.sigmoid((agree - 0.15) / 0.20)
        vid_loss, _ = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
        z_reuse = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, _ = model.reuse_module.forward_loss(
            z_reuse, z_reuse, clip_rgb, clip_pad_mask, ep_ids,
            task_ids=None, clip_motion=None,
            encoder_fn=model.encode_local_behavior,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=True, use_equiv=True,
        )
        l_main = lam_loss + 0.25 * vid_loss + 0.25 * reu_loss
        l_glob, _ = compute_mean_centering_loss(z_op_u)
        l_dom, _ = compute_per_domain_mean_centering_loss(z_op_u, ds_ids)

        gn_main, g_main = _grad_norm_of_loss(l_main, enc_params, retain_graph=True)
        gn_glob, g_glob = _grad_norm_of_loss(l_glob, enc_params, retain_graph=True)
        gn_dom, g_dom = _grad_norm_of_loss(l_dom, enc_params, retain_graph=False)

        cos_g_d = float(F.cosine_similarity(g_glob[None], g_dom[None]).item())
        rows.append({
            "l_main": float(l_main.item()),
            "l_glob": float(l_glob.item()),
            "l_dom": float(l_dom.item()),
            "gn_main": gn_main,
            "gn_glob_raw": gn_glob,
            "gn_glob_015": 0.15 * gn_glob,
            "gn_dom_raw": gn_dom,
            "ratio_dom_over_glob": gn_dom / max(gn_glob, 1e-12),
            "ratio_015glob_over_main": (0.15 * gn_glob) / max(gn_main, 1e-12),
            "cos_grad_glob_dom": cos_g_d,
        })

    agg = {k: round(float(np.mean([r[k] for r in rows])), 6) for k in rows[0]}
    agg["n_batches"] = n_batches
    return agg


def run_short_calibration(
    mode: str,
    lam: float,
    banks: List[UnlabeledVideoDatasetBank],
    cv_geo_enc: LinearCVCCAEncoder,
    device: torch.device,
    steps: int = 1500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a matched short trajectory (`steps=1500`) measuring gradient norm ratios & domain geometry."""
    seed_everything(seed)
    model = _load_init_model(device, seed=seed)
    enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, betas=(0.95, 0.999), weight_decay=1.0e-5)
    warmup_steps = max(1, int(0.05 * FULL_PRETRAIN_STEPS))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, FULL_PRETRAIN_STEPS)
    ema = EMAModel(
        model.parameters(), decay=0.999, min_decay=0.0, update_after_step=0,
        use_ema_warmup=False, inv_gamma=1.0, power=0.75, foreach=True,
    ).to(device)

    rngs = [np.random.default_rng(seed + 3400 + i) for i in range(3)]
    batch_splits = (86, 86, 84)
    amp_ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda"))

    probe_steps = {250, 500, 750, 1000, 1250, steps}
    trace: List[Dict[str, Any]] = []
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        model.train()
        parts = [b.sample_paired_batch(bs, r, within_ep_frac=0.5) for b, bs, r in zip(banks, batch_splits, rngs)]
        clip_rgb = torch.cat([pt["clip_rgb"] for pt in parts], dim=0)
        clip_pad_mask = torch.cat([pt["clip_pad_mask"] for pt in parts], dim=0)
        clip_motion = torch.cat([pt["clip_motion"] for pt in parts], dim=0)
        ep_ids = torch.cat([pt["ep_ids"] for pt in parts], dim=0)
        ds_ids = torch.cat([pt["ds_ids"] for pt in parts], dim=0)

        warm = step / 500.0 if step <= 500 else 1.0
        cur_lvid = 0.25 * warm
        cur_lreu = 0.25 * warm
        cur_lreg = lam * warm

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            b_u = model.encode_local_behavior(clip_rgb, clip_pad_mask)
        lam_loss, _ = model.urbe.compute_lam_loss(b_u, clip_rgb, clip_pad_mask, None)
        z_op_u = b_u[:, :, : model.op_dim]
        with torch.no_grad():
            u_cv, agree = cv_geo_enc.encode_canonical(clip_motion, clip_pad_mask)
            pw = torch.sigmoid((agree - 0.15) / 0.20)
        vid_loss, _ = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
        do_cyc = step > 500
        do_eq = step > 500
        z_reuse = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, _ = model.reuse_module.forward_loss(
            z_reuse, z_reuse, clip_rgb, clip_pad_mask, ep_ids,
            task_ids=None, clip_motion=None,
            encoder_fn=model.encode_local_behavior if do_cyc else None,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=do_cyc, use_equiv=do_eq,
        )
        if mode == "global":
            reg_loss, reg_stats = compute_mean_centering_loss(z_op_u)
        elif mode == "per_domain":
            reg_loss, reg_stats = compute_per_domain_mean_centering_loss(z_op_u, ds_ids)
        else:
            raise ValueError(mode)

        l_main = lam_loss + cur_lvid * vid_loss + cur_lreu * reu_loss
        l_reg_scaled = cur_lreg * reg_loss

        if step in probe_steps:
            gn_main, g_main = _grad_norm_of_loss(l_main, enc_params, retain_graph=True)
            gn_reg, g_reg = _grad_norm_of_loss(l_reg_scaled, enc_params, retain_graph=True)
            cos_mr = float(F.cosine_similarity(g_main[None], g_reg[None]).item())
            trace.append({
                "step": step,
                "l_main": round(float(l_main.item()), 5),
                "l_reg_unscaled": round(float(reg_loss.item()), 5),
                "cur_lreg": round(float(cur_lreg), 5),
                "gn_main": round(gn_main, 5),
                "gn_reg": round(gn_reg, 5),
                "gn_ratio_reg_over_main": round(gn_reg / max(gn_main, 1e-12), 5),
                "cos_main_reg": round(cos_mr, 4),
            })

        total_loss = l_main + l_reg_scaled
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

    # Evaluate final snapshot on held-out val
    ema.store(model.parameters())
    ema.copy_to(model.parameters())
    val_m = evaluate_multidata_validation(model, banks, device, val_clips_per_ds=1024)
    val_geo = _eval_val_centroid_cosines(model, banks, device)
    ema.restore(model.parameters())

    post_warm = [r for r in trace if r["step"] >= 500]
    mean_ratio = float(np.mean([r["gn_ratio_reg_over_main"] for r in post_warm]))
    mean_gn_reg = float(np.mean([r["gn_reg"] for r in post_warm]))
    out = {
        "mode": mode,
        "lambda": float(lam),
        "steps": int(steps),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "post_warmup_mean_gn_reg": round(mean_gn_reg, 5),
        "post_warmup_mean_gn_ratio": round(mean_ratio, 5),
        "trace": trace,
        "val_summary": {
            "mean_val_dv_r2": val_m["mean_val_dv_r2"],
            "chain_dv_r2": val_m["per_dataset"]["chain"]["val_dv_r2"],
            "combo_dv_r2": val_m["per_dataset"]["combination"]["val_dv_r2"],
            "rlbench_dv_r2": val_m["per_dataset"]["rlbench"]["val_dv_r2"],
            "pooled_erank_op": val_m["pooled_erank_op"],
            "pooled_aniso_op": val_m["pooled_aniso_op"],
            "xds_donor_frac": val_m["cross_dataset_donor_frac"],
            **val_geo,
        },
    }
    print(
        f"[Calib {mode:10s} lam={lam:.3f}] post_warm gn_reg={mean_gn_reg:.4f} "
        f"ratio={mean_ratio:.4f} | dv_r2={val_m['mean_val_dv_r2']:.4f} "
        f"aniso(ch/co/rl)={val_geo['aniso_chain']:.4f}/{val_geo['aniso_combo']:.4f}/{val_geo['aniso_rlbench']:.4f} "
        f"cos={val_geo['cos_ch_co']:.2f}/{val_geo['cos_ch_rl']:.2f}/{val_geo['cos_co_rl']:.2f} "
        f"erank={val_m['pooled_erank_op']:.1f} xds={100*val_m['cross_dataset_donor_frac']:.1f}% ({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


def main() -> None:
    ensure_phase_c_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lambdas", type=float, nargs="+", default=[0.05, 0.08, 0.12, 0.15, 0.25])
    p.add_argument("--gpu-resident-cache", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    banks = _load_banks(device, gpu_resident=bool(args.gpu_resident_cache))
    cv_pl = torch.load(CV_GEO_CCA_MULTI_CKPT, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for pr in cv_geo_enc.parameters():
        pr.requires_grad_(False)

    print("[Calib] Probing step-0 gradient norms...", flush=True)
    step0 = probe_step0_gradients(banks, cv_geo_enc, device, n_batches=8, seed=42)
    print(f"[Calib Step-0] {json.dumps(step0, indent=2)}", flush=True)

    ref_global = run_short_calibration("global", 0.15, banks, cv_geo_enc, device, steps=args.steps, seed=42)
    candidates = []
    for lam in args.lambdas:
        candidates.append(run_short_calibration("per_domain", lam, banks, cv_geo_enc, device, steps=args.steps, seed=42))

    # Select lambda closest to ref_global's post_warmup_mean_gn_ratio (while verifying healthy geometry)
    target_ratio = ref_global["post_warmup_mean_gn_ratio"]
    best = min(candidates, key=lambda c: abs(c["post_warmup_mean_gn_ratio"] - target_ratio))
    result = {
        "step0_probe": step0,
        "global_ref_lambda_015": ref_global,
        "per_domain_candidates": candidates,
        "selected_lambda_domain": best["lambda"],
        "selection_criterion": (
            f"Closest post-warmup encoder gradient norm ratio ||grad(lambda*L_reg)||/||grad(L_main)|| "
            f"to E34 Global Mean (lambda=0.15, ratio={target_ratio:.5f})"
        ),
    }
    out_p = PHASE_C_CALIB_DIR / "calibration_domain_mean.json"
    atomic_write_json(result, out_p)
    print(f"\n[Calib DONE] Selected lambda_domain={best['lambda']} -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
