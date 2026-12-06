"""E36 Pretrainer: LAM Warm-start -> Reuse-Dominant (3-Stage Continuous Training).

Strict Experimental Controls (matching E34 Phase C & E35):
  1. Init: Random initialization (Seed 42), ZERO weights loaded from E29/E34/E35.
  2. Data: Chain (13,995) + Combination (6,090) + RLBench (1,800) = 21,885 RGB-only videos.
     Batch=256 (86/86/84 balanced), bit-identical minibatch stream to E35.
     ZERO Action, Task ID, Language, Depth, or Global Mean Centering.
  3. Three Continuous Stages (32,184 steps, continuous AdamW/Cosine/EMA, NO optimizer reset):
       - Stage 1 (0 - 4,000):      LAM Bootstrap: L = L_LAM + 0.25 * L_CVGeo
                                   (Reuse, Donor Routing, Cycle, Equiv completely OFF)
       - Stage 2 (4,000 - 6,000):  Transition: w_lam: 1.0 -> 0.0, w_reuse: 0.25 -> 1.0,
                                   w_cvgeo = 0.25 (full L_reuse w/ self=0.50, Cycle, Equiv)
       - Stage 3 (6,000 - 32,184): Reuse-Dominant: L = 0.25 * L_CVGeo + 1.0 * L_reuse
                                   (LAM completely OFF, reuse_self_weight=0.0,
                                    ZERO single-video future prediction supervision)
  4. Monitoring every 500 steps:
       - Encoder grad norms, projection shares, pairwise cosines (incl. Cycle/Equiv vs CV-Geo)
       - Pooled Effective Rank, Anisotropy, 3-dataset dv_R^2, cross-dataset donor routing %
       - Full stage checkpoints at 4K, 6K, and 32,184 (EMA, Optimizer, Scheduler, RNG, Config).
"""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e29.model import E29BehaviorModel
from e34 import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E16_MOTION_CACHE_DIR,
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
)
from e34.build_multidata_cache import (
    COMBO_MOTION_DIR,
    CV_GEO_CCA_MULTI_CKPT,
    RLBENCH_TRAIN1800_DIR,
)
from e34.pretrain_multidata import UnlabeledVideoDatasetBank
from e35.pretrain import (
    _flat_encoder_grad,
    _module_sha256,
    compute_reuse_loss_decomposed,
    evaluate_e35_validation,
)

from . import (
    EMBED_DIM,
    FULL_PRETRAIN_STEPS,
    OP_DIM,
    RUN_NAME,
    STAGE1_END,
    STAGE2_END,
    encoder_dir,
    ensure_dirs,
)


@dataclass(frozen=True)
class StageSchedule:
    step: int
    stage: str
    w_lam: float
    w_cvgeo: float
    w_reuse: float
    reuse_active: bool
    reuse_self_weight: float
    w_compact_reg: float


def get_stage_schedule(
    step: int,
    *,
    rel_warmup_steps: int = 500,
    stage1_end: int = STAGE1_END,
    stage2_end: int = STAGE2_END,
) -> StageSchedule:
    """Compute exact 3-stage loss weights for a given 1-indexed training step."""
    if step <= stage1_end:
        warm = (
            step / float(rel_warmup_steps)
            if (rel_warmup_steps > 0 and step <= rel_warmup_steps)
            else 1.0
        )
        return StageSchedule(
            step=step,
            stage="stage1_lam_bootstrap",
            w_lam=1.0,
            w_cvgeo=0.25 * warm,
            w_reuse=0.0,
            reuse_active=False,
            reuse_self_weight=0.0,
            w_compact_reg=0.0,
        )
    if step <= stage2_end:
        t = (step - stage1_end) / float(max(stage2_end - stage1_end, 1))
        w_lam = max(0.0, 1.0 - t)
        w_reuse = 0.25 + 0.75 * t
        return StageSchedule(
            step=step,
            stage="stage2_transition",
            w_lam=w_lam,
            w_cvgeo=0.25,
            w_reuse=w_reuse,
            reuse_active=True,
            reuse_self_weight=0.50,
            w_compact_reg=1.0 - w_lam,
        )
    return StageSchedule(
        step=step,
        stage="stage3_reuse_dominant",
        w_lam=0.0,
        w_cvgeo=0.25,
        w_reuse=1.0,
        reuse_active=True,
        reuse_self_weight=0.0,
        w_compact_reg=1.0,
    )


def measure_e36_gradient_audit(
    model: E29BehaviorModel,
    b_u: torch.Tensor,
    *,
    lam_term: torch.Tensor,
    cvgeo_term: torch.Tensor,
    reuse_term: torch.Tensor,
    compact_reg_term: torch.Tensor,
    reuse_subterms: Optional[Dict[str, torch.Tensor]],
    cur_lreu: float,
) -> Dict[str, Any]:
    """Measure exact gradient norms, projection shares, and cosines on `LocalBehaviorEncoder` and heads."""
    enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]

    g_lam = _flat_encoder_grad(enc_params, lam_term)
    g_cvgeo = _flat_encoder_grad(enc_params, cvgeo_term)
    g_reuse = _flat_encoder_grad(enc_params, reuse_term)
    g_creg = _flat_encoder_grad(enc_params, compact_reg_term)
    g_tot = g_lam + g_cvgeo + g_reuse + g_creg

    if reuse_subterms is not None and cur_lreu > 0.0:
        g_r_pred = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_pred"])
        g_r_cyceq = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_cyceq"])
        g_r_balvic = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_balvic"])
        g_r_self = _flat_encoder_grad(enc_params, cur_lreu * reuse_subterms["reuse_self"])
    else:
        zeros = torch.zeros_like(g_tot)
        g_r_pred = zeros
        g_r_cyceq = zeros
        g_r_balvic = zeros
        g_r_self = zeros

    total_loss_for_bu = lam_term + cvgeo_term + reuse_term + compact_reg_term
    g_bu = torch.autograd.grad(total_loss_for_bu, b_u, retain_graph=True)[0].detach().float()
    g_zop_norm = float(g_bu[:, :, :OP_DIM].norm().item())
    g_zres_norm = float(g_bu[:, :, OP_DIM:].norm().item())

    # Also verify head gradients (reuse_module in Stage 1, LAM heads in Stage 3)
    reuse_mod_params = (
        [p for p in model.reuse_module.parameters() if p.requires_grad]
        if model.reuse_module is not None
        else []
    )
    lam_head_params = [
        p
        for name, p in model.urbe.named_parameters()
        if p.requires_grad and name.startswith(("lam_bottleneck", "lam_predictor", "lam_dyn_proj", "lam_dyn_pred"))
    ]
    g_reuse_mod = _flat_encoder_grad(reuse_mod_params, total_loss_for_bu) if reuse_mod_params else torch.zeros(1)
    g_lam_head = _flat_encoder_grad(lam_head_params, total_loss_for_bu) if lam_head_params else torch.zeros(1)

    vecs = {
        "lam": g_lam,
        "cvgeo": g_cvgeo,
        "reuse": g_reuse,
        "compact_reg": g_creg,
        "total": g_tot,
        "reuse_pred": g_r_pred,
        "reuse_cyceq": g_r_cyceq,
        "reuse_balvic": g_r_balvic,
        "reuse_self": g_r_self,
    }
    norms = {k: float(v.norm().item()) for k, v in vecs.items()}
    tot_sq = max(norms["total"] ** 2, 1e-12)
    sum_main = max(norms["lam"] + norms["cvgeo"] + norms["reuse"] + norms["compact_reg"], 1e-12)

    norm_shares = {
        k: round(100.0 * norms[k] / sum_main, 2)
        for k in ("lam", "cvgeo", "reuse", "compact_reg")
    }
    proj_shares = {
        k: round(100.0 * float(torch.dot(vecs[k], g_tot).item()) / tot_sq, 2)
        for k in ("lam", "cvgeo", "reuse", "compact_reg")
    }
    reuse_sub_proj_shares = {
        k: round(100.0 * float(torch.dot(vecs[k], g_tot).item()) / tot_sq, 2)
        for k in ("reuse_pred", "reuse_cyceq", "reuse_balvic", "reuse_self")
    }

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = float(a.norm().item()), float(b.norm().item())
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return round(float(torch.dot(a, b).item() / (na * nb)), 4)

    return {
        "encoder_grad_norms": {k: round(v, 5) for k, v in norms.items()},
        "head_grad_norms": {
            "reuse_module": round(float(g_reuse_mod.norm().item()), 6),
            "lam_heads": round(float(g_lam_head.norm().item()), 6),
        },
        "norm_share_pct": norm_shares,
        "proj_share_pct": proj_shares,
        "reuse_subterm_proj_share_pct": reuse_sub_proj_shares,
        "reuse_vs_cvgeo_norm_ratio": round(norms["reuse"] / max(norms["cvgeo"], 1e-12), 3),
        "pairwise_cosines": {
            "reuse_vs_cvgeo": _cos(g_reuse, g_cvgeo),
            "lam_vs_reuse": _cos(g_lam, g_reuse),
            "lam_vs_cvgeo": _cos(g_lam, g_cvgeo),
            "reuse_pred_vs_cvgeo": _cos(g_r_pred, g_cvgeo),
            "reuse_cyceq_vs_cvgeo": _cos(g_r_cyceq, g_cvgeo),
            "reuse_balvic_vs_cvgeo": _cos(g_r_balvic, g_cvgeo),
            "reuse_self_vs_cvgeo": _cos(g_r_self, g_cvgeo),
            "reuse_pred_vs_cyceq": _cos(g_r_pred, g_r_cyceq),
        },
        "latent_grad_norms": {
            "z_op": round(g_zop_norm, 6),
            "z_res": round(g_zres_norm, 6),
            "z_res_to_z_op_ratio": round(g_zres_norm / max(g_zop_norm, 1e-12), 4),
        },
    }


def _collect_rng_state(data_rngs: List[np.random.Generator]) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "data_rngs": [r.bit_generator.state for r in data_rngs],
    }


def _save_e36_ema_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    stage: str,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e36_{stage}_s{config['seed']}",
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


def _save_e36_full_checkpoint(
    model: E29BehaviorModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    data_rngs: List[np.random.Generator],
    config: Dict[str, Any],
    step: int,
    stage: str,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": stage,
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "local_encoder": {k: v.detach().cpu() for k, v in model.local_encoder.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "rng_state": _collect_rng_state(data_rngs),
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


def run_e36_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir) if args.output_dir is not None else encoder_dir(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E36 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()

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

    cv_ckpt = Path(args.cv_geo_ckpt)
    assert cv_ckpt.is_file(), f"Missing CV-Geo CCA checkpoint: {cv_ckpt}"
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    # Bit-identical RANDOM initialization to E35 Group A & B!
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
    assert model.compat_head is None
    assert model.reuse_module is not None
    enc_init_sha = _module_sha256(model.local_encoder)
    reuse_init_sha = _module_sha256(model.reuse_module)

    seed_everything(args.seed + 35000)

    print(
        f"[E36:{RUN_NAME}/s{args.seed}] Loaded 3 banks in {time.monotonic()-t0:.1f}s | "
        f"Chain={bank_chain.num_train_episodes:,}, Combo={bank_combo.num_train_episodes:,}, "
        f"RLB={bank_rlb.num_train_episodes:,} | RANDOM INIT sha(enc={enc_init_sha}, reuse={reuse_init_sha}) | "
        f"stage1_end={args.stage1_end}, stage2_end={args.stage2_end}, total={args.total_steps} | "
        f"dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        model.parameters(),
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e36_lam_warm_start_reuse_dominant",
        "group": RUN_NAME,
        "init_mode": "random_from_scratch",
        "init_seed": int(args.seed),
        "enc_init_sha256": enc_init_sha,
        "reuse_init_sha256": reuse_init_sha,
        "stage1_end": int(args.stage1_end),
        "stage2_end": int(args.stage2_end),
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "use_global_mean_centering": False,
        "compact_manifold": True,
        "op_dim": int(OP_DIM),
        "cv_geo_ckpt": str(cv_ckpt.resolve()),
        "uses_actions": False,
        "uses_task_or_layout_ids": False,
        "uses_language": False,
        "uses_depth": False,
        "batch_size": int(args.batch_size),
        "batch_splits": {"chain": batch_splits[0], "combination": batch_splits[1], "rlbench": batch_splits[2]},
        "allow_cross_dataset_donors": True,
        "train_episodes": {
            "chain": bank_chain.num_train_episodes,
            "combination": bank_combo.num_train_episodes,
            "rlbench": bank_rlb.num_train_episodes,
            "total": sum(b.num_train_episodes for b in banks),
        },
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_warmup_proportion": float(args.lr_warmup_proportion),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "total_pretrain_params": sum(p.numel() for p in model.parameters()),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    init_val = evaluate_e35_validation(model, banks, device)
    print(
        f"[E36/s{args.seed} step     0/{total_steps}] INIT "
        f"don_r2(ch/co/rl)={init_val['per_dataset']['chain']['reuse_donor_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['combination']['reuse_donor_dv_r2']:.4f}/"
        f"{init_val['per_dataset']['rlbench']['reuse_donor_dv_r2']:.4f} | "
        f"erank_op={init_val['pooled_erank_op']:.1f} xds={100*init_val['cross_dataset_donor_frac']:.1f}%",
        flush=True,
    )

    rngs = [np.random.default_rng(args.seed + 3500 + i) for i in range(3)]
    eval_steps = {100, args.stage1_end, args.stage2_end, total_steps}
    for st in range(args.eval_every, total_steps + 1, args.eval_every):
        eval_steps.add(st)

    best_don_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = [{"step": 0, "stage": "init", "train": None, "val": init_val}]
    grad_history: List[Dict[str, Any]] = []

    wt0 = time.monotonic()
    t_train_start = time.monotonic()
    acc = {
        "lam": 0.0,
        "vid": 0.0,
        "reu": 0.0,
        "reu_soft": 0.0,
        "reu_top1": 0.0,
        "reu_self_diag": 0.0,
        "reu_cyc": 0.0,
        "reu_eq": 0.0,
        "creg": 0.0,
        "tot": 0.0,
    }
    acc_n = 0

    for step in range(1, total_steps + 1):
        model.train()
        sched = get_stage_schedule(
            step,
            rel_warmup_steps=args.rel_warmup_steps,
            stage1_end=args.stage1_end,
            stage2_end=args.stage2_end,
        )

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

        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            b_u = model.encode_local_behavior(clip_rgb, clip_pad_mask)

        z_op_u = b_u[:, :, : model.op_dim]
        z_res_u = b_u[:, :, model.op_dim :]

        # 1. LAM loss (Stage 1: 1.0, Stage 2: 1.0 -> 0.0, Stage 3: 0.0)
        stats: Dict[str, Any] = {}
        if sched.w_lam > 0.0:
            raw_lam_loss, lam_stats = model.urbe.compute_lam_loss(b_u, clip_rgb, clip_pad_mask, None)
            stats.update(lam_stats)
            weighted_lam = sched.w_lam * raw_lam_loss
        else:
            raw_lam_loss = b_u.new_zeros(())
            weighted_lam = b_u.new_zeros(())

        # Non-predictive Op/Res scale regularization (keeps total reg at 1.0x across stages)
        if sched.w_compact_reg > 0.0:
            l_res_reg = 0.015 * z_res_u.float().square().mean() if model.op_dim < EMBED_DIM else b_u.new_zeros(())
            l_op_l2 = 0.003 * z_op_u.float().square().mean()
            compact_reg_loss = sched.w_compact_reg * (l_res_reg + l_op_l2)
        else:
            compact_reg_loss = b_u.new_zeros(())

        # 2. CV-Geo canonical motion geometry loss (0.25 across all stages, 500-step warmup in Stage 1)
        vid_loss = b_u.new_zeros(())
        if sched.w_cvgeo > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(clip_motion, clip_pad_mask)
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            vid_loss, vs = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
            stats.update({f"geo_{k}": v for k, v in vs.items()})
        weighted_vid = sched.w_cvgeo * vid_loss

        # 3. Cross-Demonstration Reuse loss (OFF in Stage 1, 0.25->1.0 in Stage 2, 1.0 w/ self=0.0 in Stage 3)
        reu_terms: Optional[Dict[str, torch.Tensor]] = None
        if sched.reuse_active and sched.w_reuse > 0.0:
            z_reuse = b_u[:, :, : model.urbe.reuse_dim]
            reu_loss, rs, reu_terms = compute_reuse_loss_decomposed(
                model.reuse_module,
                z_reuse,
                z_reuse,
                clip_rgb,
                clip_pad_mask,
                ep_ids,
                encoder_fn=model.encode_local_behavior,
                extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
                use_cycle=True,
                use_equiv=True,
                self_weight=sched.reuse_self_weight,
            )
            stats.update(rs)
            weighted_reu = sched.w_reuse * reu_loss
        else:
            reu_loss = b_u.new_zeros(())
            weighted_reu = b_u.new_zeros(())
            rs = {
                "reuse_soft": b_u.new_zeros(()),
                "reuse_top1": b_u.new_zeros(()),
                "fwd_self": b_u.new_zeros(()),
                "cycle_loss": b_u.new_zeros(()),
                "equiv_loss": b_u.new_zeros(()),
            }

        total_loss = weighted_lam + weighted_vid + weighted_reu + compact_reg_loss

        if step in eval_steps:
            g_diag = measure_e36_gradient_audit(
                model,
                b_u,
                lam_term=weighted_lam,
                cvgeo_term=weighted_vid,
                reuse_term=weighted_reu,
                compact_reg_term=compact_reg_loss,
                reuse_subterms=reu_terms,
                cur_lreu=sched.w_reuse,
            )
            g_entry = {
                "step": step,
                "stage": sched.stage,
                "w_lam": round(sched.w_lam, 4),
                "w_cvgeo": round(sched.w_cvgeo, 4),
                "w_reuse": round(sched.w_reuse, 4),
                "reuse_self_weight": round(sched.reuse_self_weight, 4),
                "grad_audit": g_diag,
            }
            grad_history.append(g_entry)
            ps = g_diag["proj_share_pct"]
            cs = g_diag["pairwise_cosines"]
            print(
                f"  [GradAudit {sched.stage} step {step:5d}] "
                f"w(lam/cvg/reu)={sched.w_lam:.2f}/{sched.w_cvgeo:.2f}/{sched.w_reuse:.2f} | "
                f"norm(lam/cvg/reu/creg)={g_diag['encoder_grad_norms']['lam']:.3f}/"
                f"{g_diag['encoder_grad_norms']['cvgeo']:.3f}/"
                f"{g_diag['encoder_grad_norms']['reuse']:.3f}/"
                f"{g_diag['encoder_grad_norms']['compact_reg']:.3f} | "
                f"proj%(lam/cvg/reu)={ps['lam']:.1f}/{ps['cvgeo']:.1f}/{ps['reuse']:.1f} | "
                f"cos(reu,cvg)={cs['reuse_vs_cvgeo']:+.3f} cos(cyceq,cvg)={cs['reuse_cyceq_vs_cvgeo']:+.3f}",
                flush=True,
            )
            atomic_write_json(
                {"group": RUN_NAME, "seed": int(args.seed), "audits": grad_history},
                run_dir / "grad_audit.json",
            )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

        acc["lam"] += float(raw_lam_loss.item())
        acc["vid"] += float(vid_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["reu_soft"] += float(rs["reuse_soft"].item())
        acc["reu_top1"] += float(rs["reuse_top1"].item())
        acc["reu_self_diag"] += float(rs["fwd_self"].item())
        acc["reu_cyc"] += float(rs["cycle_loss"].item())
        acc["reu_eq"] += float(rs["equiv_loss"].item())
        acc["creg"] += float(compact_reg_loss.item())
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step in eval_steps:
            dt = time.monotonic() - wt0
            ema.store(model.parameters())
            ema.copy_to(model.parameters())
            val_m = evaluate_e35_validation(model, banks, device)

            # Save best.pt (prefer Stage 2/3 where reuse_module is trained, or fallback if short run)
            if (step > args.stage1_end or total_steps <= args.stage1_end) and (
                val_m["mean_reuse_donor_dv_mse"] < best_don_mse or best_step == 0
            ):
                best_don_mse = val_m["mean_reuse_donor_dv_mse"]
                best_step = step
                _save_e36_ema_snapshot(model, config, step, sched.stage, val_m, run_dir / "best.pt")

            if step == total_steps:
                _save_e36_ema_snapshot(model, config, step, sched.stage, val_m, run_dir / "last_ema.pt")

            ema.restore(model.parameters())

            # Save full stage checkpoints (raw model + EMA + Optimizer + Scheduler + RNG)
            if step == args.stage1_end:
                _save_e36_full_checkpoint(
                    model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                    run_dir / f"stage1_{args.stage1_end}.pt",
                )
            if step == args.stage2_end:
                _save_e36_full_checkpoint(
                    model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                    run_dir / f"stage2_{args.stage2_end}.pt",
                )
            if step == total_steps:
                _save_e36_full_checkpoint(
                    model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                    run_dir / "last_full.pt",
                )

            rec = {
                "step": step,
                "stage": sched.stage,
                "weights": {
                    "w_lam": round(sched.w_lam, 4),
                    "w_cvgeo": round(sched.w_cvgeo, 4),
                    "w_reuse": round(sched.w_reuse, 4),
                    "reuse_self_weight": round(sched.reuse_self_weight, 4),
                },
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                "train": {
                    "lam_loss": round(acc["lam"] / max(acc_n, 1), 6),
                    "vid_loss": round(acc["vid"] / max(acc_n, 1), 6),
                    "reuse_loss": round(acc["reu"] / max(acc_n, 1), 6),
                    "reuse_soft": round(acc["reu_soft"] / max(acc_n, 1), 6),
                    "reuse_top1": round(acc["reu_top1"] / max(acc_n, 1), 6),
                    "reuse_self_diag": round(acc["reu_self_diag"] / max(acc_n, 1), 6),
                    "reuse_cycle": round(acc["reu_cyc"] / max(acc_n, 1), 6),
                    "reuse_equiv": round(acc["reu_eq"] / max(acc_n, 1), 6),
                    "compact_reg_loss": round(acc["creg"] / max(acc_n, 1), 6),
                    "total_loss": round(acc["tot"] / max(acc_n, 1), 6),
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
                    "best_mean_reuse_donor_dv_mse": best_don_mse,
                    "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "history": history,
                    "grad_audit_history": grad_history,
                },
                run_dir / "metrics.json",
            )
            p_ch = val_m["per_dataset"]["chain"]
            p_co = val_m["per_dataset"]["combination"]
            p_rl = val_m["per_dataset"]["rlbench"]
            print(
                f"[E36/s{args.seed} {step:5d}/{total_steps} {sched.stage}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} "
                f"reu={rec['train']['reuse_loss']:.4f}(sft={rec['train']['reuse_soft']:.4f}) | "
                f"don_r2(ch/co/rl)={p_ch['reuse_donor_dv_r2']:.4f}/{p_co['reuse_donor_dv_r2']:.4f}/{p_rl['reuse_donor_dv_r2']:.4f} "
                f"erank={val_m['pooled_erank_op']:.1f} aniso={val_m['pooled_aniso_op']:.4f} "
                f"xds={100*val_m['cross_dataset_donor_frac']:.1f}% | {rec['train']['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(
        f"[E36/s{args.seed} DONE] -> {run_dir / 'last_ema.pt'} in {time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_MULTI_CKPT)
    p.add_argument("--stage1-end", type=int, default=STAGE1_END)
    p.add_argument("--stage2-end", type=int, default=STAGE2_END)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e36_pretraining(parse_args())
