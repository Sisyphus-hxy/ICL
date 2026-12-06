"""E34 Phase C: Unified Multi-Dataset Pretrainer for Groups A, B, C, D.

Strict Experimental Discipline (matching E34 Phase B bit-for-bit):
  - Data: 21,885 unique train trajectories (13,995 Chain + 6,090 Combination + 1,800 RLBench).
  - Batch: 256 = 86 Chain + 86 Combination + 84 RLBench (50% within-ep + 50% cross-ep pairs).
  - Encoder: Unmodified 42.55M `LocalBehaviorEncoder` (4x768 tokens, op_dim=384), Frozen CLIP ViT-B/16, RGB-only.
  - Init: All 4 groups start from identical E29 `B_reuse` Seed 42 (`last_ema.pt`).
  - Budget: 32,184 steps, AdamW (lr=2e-4, wd=1e-5, betas=(0.95, 0.999)), 5% warmup cosine LR,
    rel_warmup=500, grad_clip=0.5, EMA=0.999, CV-Geo CCA (`cv_geo_cca_multi.pt`, lambda_vid=0.25).
  - Dataset ID (`ds_ids`) is used STRICTLY for Donor Mask (Group B) and Per-Domain Mean grouping (Group D),
    NEVER passed to the encoder. Zero GT actions / Task IDs / Layout IDs / Depth.

Four Groups:
  - A (`A_multi_reuse`):      L_LAM + 0.25 L_CVGeo + 0.25 L_reuse (full cross-dataset donors), no mean loss
  - B (`B_multi_within`):     L_LAM + 0.25 L_CVGeo + 0.25 L_reuse (within-dataset donors ONLY), no mean loss
  - C (`C_multi_noreuse`):    L_LAM + 0.25 L_CVGeo (reuse OFF during multi-dataset pretraining), no mean loss
  - D (`D_multi_domainmean`): L_LAM + 0.25 L_CVGeo + 0.25 L_reuse (full cross-dataset) + lambda_domain L_domainmean
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e16.video_relations import compute_clip_state_change_targets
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
from e34.pretrain_multidata import UnlabeledVideoDatasetBank

from . import (
    PHASE_C_GROUPS,
    ensure_phase_c_dirs,
    phase_c_encoder_dir,
)
from .calibrate_domain_mean import compute_per_domain_mean_centering_loss


GROUP_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "A_multi_reuse": {
        "reuse_mode": "cross",
        "lambda_reuse": 0.25,
        "mean_mode": "none",
        "lambda_mean": 0.0,
    },
    "B_multi_within": {
        "reuse_mode": "within",
        "lambda_reuse": 0.25,
        "mean_mode": "none",
        "lambda_mean": 0.0,
    },
    "C_multi_noreuse": {
        "reuse_mode": "off",
        "lambda_reuse": 0.0,
        "mean_mode": "none",
        "lambda_mean": 0.0,
    },
    "D_multi_domainmean": {
        "reuse_mode": "cross",
        "lambda_reuse": 0.25,
        "mean_mode": "per_domain",
        "lambda_mean": 0.15,  # overridden by calibrated --lambda-mean
    },
}


@torch.inference_mode()
def evaluate_phase_c_validation(
    model: E29BehaviorModel,
    banks: List[UnlabeledVideoDatasetBank],
    device: torch.device,
    val_clips_per_ds: int = 1536,
) -> Dict[str, Any]:
    """Read-only held-out validation across all 3 datasets + centroid cosines + 3x3 donor routing."""
    model.eval()
    per_ds: Dict[str, Any] = {}
    all_zop = []
    all_ep = []
    all_ds = []
    ds_mus = []

    def _erank(x: torch.Tensor) -> float:
        xc = x.float() - x.float().mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(xc)
        p = (s * s) / (s * s).sum().clamp_min(1e-12)
        return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item())

    for bank in banks:
        rgb, pad, ep_ids = bank.gather_val_clips(max_clips=val_clips_per_ds, seed=12345)
        N = rgb.shape[0]
        bs_l = []
        sq_err = 0.0
        dv_sum = 0.0
        dv_sq = 0.0
        n_elem = 0.0
        for s in range(0, N, 256):
            e = min(s + 256, N)
            r_b, p_b = rgb[s:e], pad[s:e]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = model.encode_local_behavior(r_b, p_b)
                tg = compute_clip_state_change_targets(r_b, p_b, None)
                pdv, _ = model.predict_state_change_from_b(tg["v0"], b_t)
            bs_l.append(b_t.float())
            w = tg["seg_valid"].float()[:, :, None, None]
            diff = (pdv.float() - tg["delta_v_seg"].float()) * w
            sq_err += float(diff.square().sum().item())
            dv_w = tg["delta_v_seg"].float() * w
            dv_sum += float(dv_w.sum().item())
            dv_sq += float(dv_w.square().sum().item())
            n_elem += float(w.sum().item()) * 2.0 * 768.0

        B_all = torch.cat(bs_l, dim=0)
        z_full = B_all.reshape(N, -1)
        z_op = B_all[:, :, :OP_DIM].reshape(N, -1)
        z_res = B_all[:, :, OP_DIM:].reshape(N, -1)

        zn = F.normalize(z_op, dim=-1, eps=1e-6)
        mu = zn.mean(dim=0)
        ds_mus.append(mu)
        aniso = float((mu.square().sum().item() * N - 1.0) / max(N - 1, 1))
        mse = sq_err / max(n_elem, 1.0)
        mean_dv = dv_sum / max(n_elem, 1.0)
        var_dv = max(dv_sq / max(n_elem, 1.0) - mean_dv * mean_dv, 1e-12)
        r2 = 1.0 - mse / var_dv

        per_ds[bank.name] = {
            "val_dv_mse": round(mse, 6),
            "val_dv_r2": round(r2, 4),
            "erank_full": round(_erank(z_full), 2),
            "erank_op": round(_erank(z_op), 2),
            "erank_res": round(_erank(z_res), 2),
            "aniso_op": round(aniso, 5),
        }
        all_zop.append(z_op[:128])
        all_ep.append(ep_ids[:128])
        all_ds.append(torch.full((min(128, N),), bank.dataset_id, dtype=torch.long, device=device))

    # Pairwise dataset centroid cosines (computed on full val_clips_per_ds per dataset!)
    centroid_cos = {
        "ch_co": round(float(F.cosine_similarity(ds_mus[0][None], ds_mus[1][None]).item()), 4),
        "ch_rl": round(float(F.cosine_similarity(ds_mus[0][None], ds_mus[2][None]).item()), 4),
        "co_rl": round(float(F.cosine_similarity(ds_mus[1][None], ds_mus[2][None]).item()), 4),
    }

    # Pooled geometry & 3x3 donor routing diagnostics (384 balanced val clips)
    z_pool = torch.cat(all_zop, dim=0)
    ep_pool = torch.cat(all_ep, dim=0)
    ds_pool = torch.cat(all_ds, dim=0)
    Np = z_pool.shape[0]
    zpn = F.normalize(z_pool, dim=-1, eps=1e-6)
    pooled_aniso = float((zpn.mean(dim=0).square().sum().item() * Np - 1.0) / max(Np - 1, 1))
    pooled_erank_op = _erank(z_pool)

    valid_mask = ep_pool[:, None] != ep_pool[None, :]
    donor_matrix = np.zeros((3, 3), dtype=np.float64)
    if model.reuse_module is not None:
        W, _, _ = model.reuse_module.compute_relation_weights(z_pool, valid_mask)
        for qd in range(3):
            qm = ds_pool == qd
            for dd in range(3):
                dm = ds_pool == dd
                donor_matrix[qd, dd] = float(W[qm][:, dm].sum(dim=-1).mean().item())
    cross_ds_frac = float(1.0 - np.trace(donor_matrix) / 3.0)

    # Also raw z_op cosine top-16 routing (encoder-native, valid for Group C too!)
    sim_raw = zpn @ zpn.T
    sim_raw = sim_raw.masked_fill(~valid_mask, -1e4)
    tk_v, _ = torch.topk(sim_raw, k=16, dim=-1)
    sim_tk = sim_raw.masked_fill(sim_raw < tk_v[:, -1:], -1e4)
    W_cos = torch.softmax(sim_tk / 0.07, dim=-1)
    cos_donor_matrix = np.zeros((3, 3), dtype=np.float64)
    for qd in range(3):
        qm = ds_pool == qd
        for dd in range(3):
            dm = ds_pool == dd
            cos_donor_matrix[qd, dd] = float(W_cos[qm][:, dm].sum(dim=-1).mean().item())
    cos_xds_frac = float(1.0 - np.trace(cos_donor_matrix) / 3.0)

    mean_dv_mse = float(np.mean([per_ds[b.name]["val_dv_mse"] for b in banks]))
    mean_dv_r2 = float(np.mean([per_ds[b.name]["val_dv_r2"] for b in banks]))

    return {
        "per_dataset": per_ds,
        "mean_val_dv_mse": round(mean_dv_mse, 6),
        "mean_val_dv_r2": round(mean_dv_r2, 4),
        "pooled_erank_op": round(pooled_erank_op, 2),
        "pooled_aniso_op": round(pooled_aniso, 5),
        "centroid_cos": centroid_cos,
        "cross_dataset_donor_matrix": [[round(float(x), 4) for x in row] for row in donor_matrix.tolist()],
        "cross_dataset_donor_frac": round(cross_ds_frac, 4),
        "raw_cosine_donor_matrix": [[round(float(x), 4) for x in row] for row in cos_donor_matrix.tolist()],
        "raw_cosine_xds_frac": round(cos_xds_frac, 4),
    }


def _save_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e34_phase_c_{config['group']}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    if model.reuse_module is not None:
        payload["reuse_module"] = {
            k: v.detach().cpu()
            for k, v in model.reuse_module.state_dict().items()
            if not k.startswith("queue_")
        }
    atomic_torch_save(payload, out_path)


def run_phase_c_pretraining(args: argparse.Namespace) -> Path:
    ensure_phase_c_dirs()
    group = str(args.group)
    assert group in GROUP_DEFAULTS, f"Unknown group: {group}"
    gdef = GROUP_DEFAULTS[group]
    reuse_mode = str(gdef["reuse_mode"])
    mean_mode = str(gdef["mean_mode"])
    lambda_reuse = float(gdef["lambda_reuse"]) if args.lambda_reuse is None else float(args.lambda_reuse)
    lambda_mean = float(gdef["lambda_mean"]) if args.lambda_mean is None else float(args.lambda_mean)

    if reuse_mode == "off":
        assert lambda_reuse == 0.0, "Group C must have lambda_reuse == 0.0"
    if mean_mode == "none":
        assert lambda_mean == 0.0, f"Group {group} must have lambda_mean == 0.0"
    if mean_mode == "per_domain":
        assert lambda_mean > 0.0, "Group D must have lambda_mean > 0.0"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir) if args.output_dir is not None else phase_c_encoder_dir(group, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[PhaseC Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

    # Load all 3 unlabeled train-only dataset banks (identical to E34 Phase B)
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
        resident_on_device=bool(args.gpu_resident_cache),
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
        resident_on_device=bool(args.gpu_resident_cache),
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
        resident_on_device=bool(args.gpu_resident_cache),
        val_episodes_json=E18_RLBENCH_CACHE_DIR / "episodes.json",
        val_frame_features_npy=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
        val_frame_offsets_npy=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
        val_ep_lengths_npy=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
    )
    banks = [bank_chain, bank_combo, bank_rlb]
    batch_splits = (86, 86, 84)
    assert sum(batch_splits) == args.batch_size

    # Shared 3-dataset LinearCVCCAEncoder
    cv_ckpt = Path(args.cv_geo_ckpt)
    assert cv_ckpt.is_file(), f"Missing CV-Geo CCA checkpoint: {cv_ckpt}"
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    # Identical E29 B_reuse Seed 42 initialization across ALL 4 groups!
    init_ckpt = Path(args.init_ckpt)
    assert init_ckpt.is_file(), f"Missing E29 B_reuse init checkpoint: {init_ckpt}"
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
    init_pl = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(init_pl["model"], strict=True)
    assert not missing and not unexpected
    assert model.compat_head is None
    assert model.reuse_module is not None

    # Configure donor mask mode (Group B) or freeze unused reuse_module (Group C)
    if reuse_mode == "within":
        # Strictly restricts donor selection (soft, top-1, and cycle) to ds_i == ds_j & ep_i != ep_j
        model.reuse_module.coverage_mode = "same_task_only"
    elif reuse_mode == "cross":
        model.reuse_module.coverage_mode = "cross_demo_unmasked"
    elif reuse_mode == "off":
        for p in model.reuse_module.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        trainable_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    print(
        f"[PhaseC {group}] Loaded 3 banks in {time.monotonic()-t0:.1f}s | "
        f"reuse={reuse_mode} (lam={lambda_reuse}) mean={mean_mode} (lam={lambda_mean}) | "
        f"enc={sum(p.numel() for p in model.local_encoder.parameters())/1e6:.2f}M "
        f"trainable={sum(p.numel() for p in trainable_params)/1e6:.2f}M | "
        f"dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
    )

    config: Dict[str, Any] = {
        "experiment": "e34_phase_c_ablation",
        "group": group,
        "reuse_mode": reuse_mode,
        "mean_mode": mean_mode,
        "init_ckpt": str(init_ckpt.resolve()),
        "cv_geo_ckpt": str(cv_ckpt.resolve()),
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": float(lambda_reuse),
        "lambda_mean": float(lambda_mean),
        "allow_cross_dataset_donors": (reuse_mode == "cross"),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "uses_depth": False,
        "uses_manual_pairs": False,
        "dataset_id_usage": (
            "donor_mask_only" if reuse_mode == "within"
            else ("per_domain_mean_loss_only" if mean_mode == "per_domain" else "logging_only")
        ),
        "dataset_balanced_sampling": True,
        "batch_size": int(args.batch_size),
        "batch_splits": {"chain": batch_splits[0], "combination": batch_splits[1], "rlbench": batch_splits[2]},
        "train_episodes": {
            "chain": bank_chain.num_train_episodes,
            "combination": bank_combo.num_train_episodes,
            "rlbench": bank_rlb.num_train_episodes,
            "total": sum(b.num_train_episodes for b in banks),
        },
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_warmup_proportion": float(args.lr_warmup_proportion),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "trainable_params": sum(p.numel() for p in trainable_params),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    init_val = evaluate_phase_c_validation(model, banks, device)
    print(
        f"[PhaseC {group} step     0/{total_steps}] INIT dv_r2="
        f"{init_val['per_dataset']['chain']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['combination']['val_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['rlbench']['val_dv_r2']:.4f} | "
        f"cos={init_val['centroid_cos']['ch_co']:.2f}/{init_val['centroid_cos']['ch_rl']:.2f}/{init_val['centroid_cos']['co_rl']:.2f} "
        f"xds={100*init_val['cross_dataset_donor_frac']:.1f}%",
        flush=True,
    )

    rngs = [np.random.default_rng(args.seed + 3400 + i) for i in range(3)]
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, "train": None, "val": init_val}]
    wt0 = time.monotonic()
    t_train_start = time.monotonic()

    acc = {
        "lam": 0.0, "vid": 0.0, "reu": 0.0, "mean": 0.0, "tot": 0.0,
        "aniso_g": 0.0, "aniso_0": 0.0, "aniso_1": 0.0, "aniso_2": 0.0,
        "cos_01": 0.0, "cos_02": 0.0, "cos_12": 0.0,
    }
    acc_n = 0

    for step in range(1, total_steps + 1):
        model.train()
        if reuse_mode == "off":
            model.reuse_module.eval()

        parts = [
            b.sample_paired_batch(bs, r, within_ep_frac=0.5)
            for b, bs, r in zip(banks, batch_splits, rngs)
        ]
        for pt in parts:
            assert pt["actions_10d"] is None, "Action leaked into unlabeled multi-dataset stream!"

        clip_rgb = torch.cat([pt["clip_rgb"] for pt in parts], dim=0)
        clip_pad_mask = torch.cat([pt["clip_pad_mask"] for pt in parts], dim=0)
        clip_motion = torch.cat([pt["clip_motion"] for pt in parts], dim=0)
        ep_ids = torch.cat([pt["ep_ids"] for pt in parts], dim=0)
        ds_ids = torch.cat([pt["ds_ids"] for pt in parts], dim=0)

        warm = (
            step / float(args.rel_warmup_steps)
            if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps)
            else 1.0
        )
        cur_lvid = float(args.lambda_vid) * warm
        cur_lreu = float(lambda_reuse) * warm
        cur_lmean = float(lambda_mean) * warm

        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            b_u = model.encode_local_behavior(clip_rgb, clip_pad_mask)

        lam_loss, stats = model.urbe.compute_lam_loss(b_u, clip_rgb, clip_pad_mask, None)

        z_op_u = b_u[:, :, : model.op_dim]
        vid_loss = b_u.new_zeros(())
        if cur_lvid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(clip_motion, clip_pad_mask)
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            vid_loss, vs = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
            stats.update({f"geo_{k}": v for k, v in vs.items()})

        reu_loss = b_u.new_zeros(())
        if reuse_mode != "off" and cur_lreu > 0.0:
            do_cyc = step > args.rel_warmup_steps
            do_eq = step > args.rel_warmup_steps
            z_reuse = b_u[:, :, : model.urbe.reuse_dim]
            # Group B strictly passes ds_ids as donor grouping mask (same_task_only);
            # Group A & D pass task_ids=None (cross_demo_unmasked, exact match to E34 Phase B).
            donor_group_ids = ds_ids if reuse_mode == "within" else None
            reu_loss, rs = model.reuse_module.forward_loss(
                z_reuse,
                z_reuse,
                clip_rgb,
                clip_pad_mask,
                ep_ids,
                task_ids=donor_group_ids,
                clip_motion=None,
                encoder_fn=model.encode_local_behavior if do_cyc else None,
                extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
                use_cycle=do_cyc,
                use_equiv=do_eq,
            )
            stats.update(rs)

            # One-time runtime sanity verification on step 1 for Group B within-dataset mask
            if step == 1 and reuse_mode == "within":
                with torch.no_grad():
                    vm_chk, _ = model.reuse_module._build_candidate_mask(
                        clip_rgb[:, 0], ep_ids, ep_ids, task_ids=ds_ids, donor_task_ids=ds_ids
                    )
                    xds_allowed = int((vm_chk & (ds_ids[:, None] != ds_ids[None, :])).sum().item())
                    assert xds_allowed == 0, f"Group B leaked {xds_allowed} cross-dataset donors!"
                    print("[PhaseC B_multi_within] Verified 0 cross-dataset donors allowed in mask!", flush=True)

        # Always compute per-domain & global geometry stats (detached when mean_mode == 'none')
        if mean_mode == "per_domain":
            mean_loss, geo_stats = compute_per_domain_mean_centering_loss(z_op_u, ds_ids)
        elif mean_mode == "global":
            mean_loss, _ = compute_mean_centering_loss(z_op_u)
            with torch.no_grad():
                _, geo_stats = compute_per_domain_mean_centering_loss(z_op_u.detach(), ds_ids)
        else:
            mean_loss = b_u.new_zeros(())
            with torch.no_grad():
                _, geo_stats = compute_per_domain_mean_centering_loss(z_op_u.detach(), ds_ids)

        total_loss = (
            lam_loss
            + cur_lvid * vid_loss
            + cur_lreu * reu_loss
            + cur_lmean * mean_loss
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)

        acc["lam"] += float(lam_loss.item())
        acc["vid"] += float(vid_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["mean"] += float(mean_loss.item())
        acc["tot"] += float(total_loss.item())
        acc["aniso_g"] += float(geo_stats["geo_reg_batch_aniso"].item())
        acc["aniso_0"] += float(geo_stats["dom0_aniso"].item())
        acc["aniso_1"] += float(geo_stats["dom1_aniso"].item())
        acc["aniso_2"] += float(geo_stats["dom2_aniso"].item())
        acc["cos_01"] += float(geo_stats["centroid_cos_01"].item())
        acc["cos_02"] += float(geo_stats["centroid_cos_02"].item())
        acc["cos_12"] += float(geo_stats["centroid_cos_12"].item())
        acc_n += 1

        need_eval = (step % args.eval_every == 0) or (step == total_steps)
        if need_eval:
            dt = time.monotonic() - wt0
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_phase_c_validation(model, banks, device)
            if val_m["mean_val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["mean_val_dv_mse"]
                best_step = step
                _save_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(trainable_params)

            denom = max(acc_n, 1)
            rec = {
                "step": step,
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                "train": {
                    "lam_loss": round(acc["lam"] / denom, 6),
                    "vid_loss": round(acc["vid"] / denom, 6),
                    "reuse_loss": round(acc["reu"] / denom, 6),
                    "mean_loss": round(acc["mean"] / denom, 6),
                    "total_loss": round(acc["tot"] / denom, 6),
                    "batch_aniso": round(acc["aniso_g"] / denom, 5),
                    "batch_aniso_chain": round(acc["aniso_0"] / denom, 5),
                    "batch_aniso_combo": round(acc["aniso_1"] / denom, 5),
                    "batch_aniso_rlbench": round(acc["aniso_2"] / denom, 5),
                    "batch_centroid_cos_ch_co": round(acc["cos_01"] / denom, 4),
                    "batch_centroid_cos_ch_rl": round(acc["cos_02"] / denom, 4),
                    "batch_centroid_cos_co_rl": round(acc["cos_12"] / denom, 4),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {
                    "config": config,
                    "best_step": best_step,
                    "best_mean_dv_mse": best_dv_mse,
                    "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "history": history,
                },
                run_dir / "metrics.json",
            )
            p_ch = val_m["per_dataset"]["chain"]
            p_co = val_m["per_dataset"]["combination"]
            p_rl = val_m["per_dataset"]["rlbench"]
            cc = val_m["centroid_cos"]
            print(
                f"[PhaseC {group} {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} "
                f"reu={rec['train']['reuse_loss']:.4f} mean={rec['train']['mean_loss']:.4f} | "
                f"dv_r2={p_ch['val_dv_r2']:.4f}/{p_co['val_dv_r2']:.4f}/{p_rl['val_dv_r2']:.4f} "
                f"erank={val_m['pooled_erank_op']:.1f} aniso={val_m['pooled_aniso_op']:.4f} "
                f"cos={cc['ch_co']:.2f}/{cc['ch_rl']:.2f}/{cc['co_rl']:.2f} "
                f"xds={100*val_m['cross_dataset_donor_frac']:.1f}% | "
                f"{rec['train']['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(
        f"[PhaseC {group} DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", type=str, required=True, choices=PHASE_C_GROUPS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--init-ckpt", type=Path, default=e29_breuse_ckpt(42))
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_MULTI_CKPT)
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-reuse", type=float, default=None)
    p.add_argument("--lambda-mean", type=float, default=None)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=4023)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_phase_c_pretraining(parse_args())
