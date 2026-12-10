#!/usr/bin/env python3
"""E41 Task-Constrained Cross-Demo Reuse Pretrainer (3-Dataset: Chain + Combination + RLBench-18).

Supports:
  1. `--variant stage1`: Shared 3-dataset Base LAM bootstrap (`steps 1 -> 4,000`), freezing
     `E0_3ds` at step 4,000, calibrating `delta_z0_rms` and `target_y_rms`, and saving
     `exp/e41/outputs/encoders/stage1_shared/seed_42/stage1_4000.pt`.
  2. All 5 controlled ablation arms branching from the bit-identical `stage1_4000.pt`
     (ZERO optimizer reset, bit-identical `E0_3ds`, bit-identical task-grouped data stream
     `B=256`, matched effective donor count `K=8`, matched loss weights, Metric Loss OFF):
       - `no_reuse`      : Cross-demo Reuse OFF (continuous Base LAM)
       - `global_router` : 3-dataset E38-B (full-batch cross-episode Router Top-K)
       - `group_random`  : Same-task cross-episode uniform Random K + random Top-1
       - `group_router`  : Same-task cross-episode E38-B Router Top-K (Core Method)
       - `group_cos`     : Same-task cross-episode Cosine Top-K (lightweight control)

Supports 8K diagnostic checkpointing (`--stop-after-step 8000`) and seamless continuation
(`8000 -> 24000`) via `--resume-from .../step_8000_full.pt`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.model import module_sha256
from e37.pretrain import (
    _collect_rng_state,
    _compute_geom_torch,
    _eval_dataset_identity_probe,
    _restore_rng_state,
    get_e37_schedule,
    measure_e37_gradient_audit,
)
from e38.model import make_static_twin

from e41 import (
    CLIPS_PER_TASK,
    DATASET_NAMES,
    FULL_PRETRAIN_STEPS,
    GLOBAL_BATCH_SIZE,
    STAGE1_END,
    STAGE2_END,
    STATIC_ALPHA,
    TASKS_PER_BATCH,
    TOP_K_DONORS,
    VARIANT_SPECS,
    encoder_dir,
    ensure_dirs,
    stage1_ckpt,
    stage1_dir,
)
from e41.data import E41ThreeDatasetDataBank
from e41.model import E41BehaviorModel


@torch.inference_mode()
def calibrate_3ds_anchor_rms(
    raw_model: E41BehaviorModel,
    bank: E41ThreeDatasetDataBank,
    device: torch.device,
    seed: int = 41000,
) -> Tuple[float, float]:
    """Calibrate fixed scalar `delta_z0_rms` and `target_y_rms` on the 3-dataset train bank."""
    rngs = [np.random.default_rng(seed + i) for i in range(3)]
    sq_dz, n_dz = 0.0, 0.0
    sq_y, n_y = 0.0, 0.0
    enc = raw_model.anchor_encoder
    enc.eval()
    for _ in range(12):
        batch = bank.sample_batch(TASKS_PER_BATCH, CLIPS_PER_TASK, rngs, device)
        cc = batch["clip_curr"].float()
        pc = batch["pad_curr"]
        cf = batch["clip_fut"].float()
        pf = batch["pad_fut"]
        sf = make_static_twin(cf, pf)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            zc = raw_model.extract_z_op(enc(cc, clip_pad_mask=pc)).float()
            zf = raw_model.extract_z_op(enc(cf, clip_pad_mask=pf)).float()
            csf = raw_model.extract_z_op(enc(sf, clip_pad_mask=pf)).float()
        dz = zf - zc
        y_raw = zf - raw_model.static_alpha * csf
        sq_dz += float(dz.double().square().sum().item())
        n_dz += float(dz.numel())
        sq_y += float(y_raw.double().square().sum().item())
        n_y += float(y_raw.numel())
    dz_rms = max(math.sqrt(sq_dz / max(n_dz, 1.0)), 1e-3)
    y_rms = max(math.sqrt(sq_y / max(n_y, 1.0)), 1e-3)
    raw_model.delta_z0_rms.fill_(dz_rms)
    raw_model.target_y_rms.fill_(y_rms)
    return dz_rms, y_rms


@torch.inference_mode()
def evaluate_e41_validation(
    raw_model: E41BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Read-only held-out validation across all 3 datasets (Global + Within-Task Reuse & Geometry)."""
    raw_model.eval()
    per_ds: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_ep: List[torch.Tensor] = []
    all_ds: List[torch.Tensor] = []
    all_task: List[torch.Tensor] = []

    eval_mode = raw_model.reuse_mode if raw_model.reuse_mode != "none" else "global_router"

    for ds_name in DATASET_NAMES:
        pack = val_packs[ds_name]
        cc = pack["clip_curr"].to(device).float()
        pc = pack["pad_curr"].to(device)
        cf = pack["clip_fut"].to(device).float()
        pf = pack["pad_fut"].to(device)
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        ds = pack["ds_ids"].to(device)
        N = cc.shape[0]

        zop_l, ctx_l, tgt_l = [], [], []
        for s in range(0, N, 256):
            e = min(s + 256, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = raw_model.encode_local_behavior(cc[s:e], pc[s:e])
            z_b = raw_model.extract_z_op(b_t).float()
            anc_b = raw_model.encode_e38_anchor_signals(cc[s:e], pc[s:e], cf[s:e], pf[s:e])
            zop_l.append(z_b)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        gm_raw = _compute_geom_torch(Z_op)
        rm = raw_model.reuse_module
        var_t = (TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)

        pred_null = rm.forward_pred(CTX, torch.zeros_like(Z_op))
        pred_self = rm.forward_pred(CTX, Z_op)
        null_r2 = float(1.0 - (pred_null - TGT).square().mean().item() / var_t.item())
        self_r2 = float(1.0 - (pred_self - TGT).square().mean().item() / var_t.item())
        l_null = float(rm.per_sample_pred_loss(pred_null, TGT).mean().item())

        # Native mode reuse evaluation (global or group)
        W_nat, _, _, _, top1_nat = raw_model.compute_e41_relation_weights(
            Z_op, Z_op, ep, ep, tid, tid, mode_override=eval_mode, strict_min_donors=False
        )
        pred_soft = rm.forward_pred(CTX, W_nat @ Z_op)
        pred_top1 = rm.forward_pred(CTX, Z_op[top1_nat])
        soft_r2 = float(1.0 - (pred_soft - TGT).square().mean().item() / var_t.item())
        top1_r2 = float(1.0 - (pred_top1 - TGT).square().mean().item() / var_t.item())
        l_soft = float(rm.per_sample_pred_loss(pred_soft, TGT).mean().item())

        # Also evaluate task-free Global Router on the same val set (for cross-arm comparability)
        W_glb, _, _, _, top1_glb = raw_model.compute_e41_relation_weights(
            Z_op, Z_op, ep, ep, tid, tid, mode_override="global_router", strict_min_donors=False
        )
        pred_glb = rm.forward_pred(CTX, W_glb @ Z_op)
        glb_r2 = float(1.0 - (pred_glb - TGT).square().mean().item() / var_t.item())
        l_glb = float(rm.per_sample_pred_loss(pred_glb, TGT).mean().item())
        glb_same_task_top1 = float((tid == tid[top1_glb]).float().mean().item()) * 100.0

        # And evaluate within-task Router / Cos / Random on the exact same val set
        W_grp, _, _, _, _ = raw_model.compute_e41_relation_weights(
            Z_op, Z_op, ep, ep, tid, tid, mode_override="group_router", strict_min_donors=False
        )
        pred_grp = rm.forward_pred(CTX, W_grp @ Z_op)
        grp_r2 = float(1.0 - (pred_grp - TGT).square().mean().item() / var_t.item())
        l_grp = float(rm.per_sample_pred_loss(pred_grp, TGT).mean().item())

        per_ds[ds_name] = {
            **gm_raw,
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(top1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
            "global_router_r2": round(glb_r2, 4),
            "global_router_gain": round(l_null - l_glb, 5),
            "global_router_same_task_top1_pct": round(glb_same_task_top1, 2),
            "group_router_r2": round(grp_r2, 4),
            "group_router_gain": round(l_null - l_grp, 5),
        }

        k_sub = min(256, N)
        all_zop.append(Z_op[:k_sub])
        all_ep.append(ep[:k_sub])
        all_ds.append(ds[:k_sub])
        all_task.append(tid[:k_sub])

    Z_pool = torch.cat(all_zop, dim=0)
    ep_pool = torch.cat(all_ep, dim=0)
    ds_pool = torch.cat(all_ds, dim=0)
    tid_pool = torch.cat(all_task, dim=0)

    pooled_raw = _compute_geom_torch(Z_pool)
    ds_id_raw = _eval_dataset_identity_probe(Z_pool, ds_pool, ep_pool)

    zn = F.normalize(Z_pool, dim=-1, eps=1e-6)
    sim = (zn @ zn.T).masked_fill(ep_pool[:, None] == ep_pool[None, :], -1e9)
    nn1 = sim.argmax(dim=-1)
    xds_knn1 = round(float((ds_pool[nn1] != ds_pool).float().mean().item()) * 100.0, 2)
    same_task_knn1 = round(float((tid_pool[nn1] == tid_pool).float().mean().item()) * 100.0, 2)

    return {
        "per_dataset": per_ds,
        "pooled_erank_raw": pooled_raw["erank"],
        "pooled_aniso_raw": pooled_raw["aniso"],
        "pooled_unif_raw": pooled_raw["unif_raw"],
        "dataset_identity_raw_pct": ds_id_raw,
        "pooled_xds_knn1_raw_pct": xds_knn1,
        "pooled_same_task_knn1_raw_pct": same_task_knn1,
        "mean_reuse_soft_loss": round(float(np.mean([per_ds[d]["reuse_soft_loss"] for d in DATASET_NAMES])), 6),
        "mean_reuse_null_loss": round(float(np.mean([per_ds[d]["reuse_null_loss"] for d in DATASET_NAMES])), 6),
        "mean_reuse_gain_over_null": round(float(np.mean([per_ds[d]["reuse_gain_over_null"] for d in DATASET_NAMES])), 6),
        "mean_reuse_soft_r2": round(float(np.mean([per_ds[d]["reuse_soft_r2"] for d in DATASET_NAMES])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_ds[d]["reuse_null_r2"] for d in DATASET_NAMES])), 4),
        "mean_global_router_r2": round(float(np.mean([per_ds[d]["global_router_r2"] for d in DATASET_NAMES])), 4),
        "mean_group_router_r2": round(float(np.mean([per_ds[d]["group_router_r2"] for d in DATASET_NAMES])), 4),
    }


def _save_ema_snapshot(
    raw_model: E41BehaviorModel,
    config: Dict[str, Any],
    step: int,
    stage: str,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e41_{config['variant']}_{stage}_step{step}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "reuse_module": {k: v.detach().cpu() for k, v in raw_model.reuse_module.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def _save_full_checkpoint(
    raw_model: E41BehaviorModel,
    ema: EMAModel,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    data_rngs: List[np.random.Generator],
    config: Dict[str, Any],
    step: int,
    stage: str,
    val_m: Dict[str, Any],
    extra_state: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": stage,
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "reuse_module": {k: v.detach().cpu() for k, v in raw_model.reuse_module.state_dict().items()},
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "rng_state": _collect_rng_state(data_rngs),
        "extra_state": extra_state,
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def run_e41_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    variant = str(args.variant)
    is_stage1 = variant == "stage1"

    if is_stage1:
        run_dir = Path(args.output_dir) if args.output_dir is not None else stage1_dir(args.seed)
        reuse_mode = "none"
        label = "Shared 3DS Stage-1 LAM"
        stop_step = int(STAGE1_END)
        target_ckpt = run_dir / f"stage1_{STAGE1_END}.pt"
    else:
        spec = VARIANT_SPECS[variant]
        reuse_mode = str(spec["reuse_mode"])
        label = str(spec["label"])
        run_dir = Path(args.output_dir) if args.output_dir is not None else encoder_dir(variant, args.seed)
        stop_step = int(args.stop_after_step) if args.stop_after_step is not None else int(args.total_steps)
        target_ckpt = run_dir / ("last_ema.pt" if stop_step == int(args.total_steps) else f"step_{stop_step}_ema.pt")

    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and target_ckpt.is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E41:{variant}] Skipping completed target {target_ckpt}", flush=True)
        return target_ckpt

    t0 = time.monotonic()
    gpu_res_dev = device if (bool(args.gpu_resident) and device.type == "cuda") else None
    bank = E41ThreeDatasetDataBank(
        warm_page_cache=bool(args.warm_page_cache),
        gpu_resident_device=gpu_res_dev,
    )
    val_packs = {
        b.name: b.gather_val_clips(max_clips=args.val_clips_per_ds, seed=41123, device=torch.device("cpu"))
        for b in bank.banks
    }

    raw_model = E41BehaviorModel(
        reuse_mode=reuse_mode,
        init_seed=args.seed,
        state_dim=256,
        top_k_donors=int(TOP_K_DONORS),
        top1_reuse_weight=0.40,
        init_temp=0.07,
        dropout=0.10,
    ).to(device)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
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

    seed_everything(args.seed + 41000)
    rngs = [np.random.default_rng(args.seed + 41500 + i) for i in range(3)]

    start_step = 0
    expected_e0_sha: Optional[str] = None
    lambda_anchor_calib = float(args.lambda_anchor_init)
    resume_path: Optional[Path] = None

    if not is_stage1:
        resume_path = Path(args.resume_from) if args.resume_from is not None else stage1_ckpt(args.seed)
        assert resume_path.is_file(), f"Missing resume checkpoint: {resume_path}"
        pl = torch.load(resume_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(pl["model"], strict=True)
        ema.load_state_dict(pl["ema"])
        ema.to(device)
        optimizer.load_state_dict(pl["optimizer"])
        lr_scheduler.load_state_dict(pl["lr_scheduler"])
        start_step = int(pl["step"])
        ext = pl.get("extra_state", {})
        expected_e0_sha = str(ext["anchor_e0_sha256"])
        cur_sha = module_sha256(raw_model.anchor_encoder)
        assert cur_sha == expected_e0_sha, f"Anchor E0 SHA mismatch: {cur_sha} != {expected_e0_sha}"
        assert bool(raw_model.anchor_frozen_ready.item()), "Anchor E0 must be frozen ready!"
        lambda_anchor_calib = float(ext.get("lambda_anchor_calib", args.lambda_anchor_init))
        if "rng_state" in pl:
            _restore_rng_state(pl["rng_state"], rngs)
        for p in raw_model.anchor_encoder.parameters():
            p.requires_grad_(False)
        raw_model.anchor_encoder.eval()

    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_step = 0
    if (not is_stage1) and start_step > STAGE1_END and (run_dir / "metrics.json").is_file():
        old_m = json.loads((run_dir / "metrics.json").read_text())
        history = [h for h in old_m.get("history", []) if int(h["step"]) <= start_step]
        grad_history = [g for g in old_m.get("grad_audit_history", []) if int(g["step"]) <= start_step]
        best_val_loss = float(old_m.get("best_mean_reuse_soft_loss", float("inf")))
        best_step = int(old_m.get("best_step", 0))

    config: Dict[str, Any] = {
        "experiment": "e41_task_constrained_cross_demo_reuse",
        "variant": variant,
        "label": label,
        "reuse_mode": reuse_mode,
        "base_method": "e38_b",
        "dynamic_input": False,
        "dynamic_target": True,
        "static_alpha": float(STATIC_ALPHA),
        "datasets": list(DATASET_NAMES),
        "droid_excluded": True,
        "seed": int(args.seed),
        "resume_from": str(resume_path) if resume_path is not None else None,
        "anchor_e0_sha256": expected_e0_sha,
        "delta_z0_rms": round(float(raw_model.delta_z0_rms.item()), 6),
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "total_steps": total_steps,
        "stop_after_step": stop_step,
        "eval_every": int(args.eval_every),
        "batch_size_global": int(GLOBAL_BATCH_SIZE),
        "tasks_per_batch": {DATASET_NAMES[i]: int(TASKS_PER_BATCH[i]) for i in range(3)},
        "clips_per_task": int(CLIPS_PER_TASK),
        "top_k_donors": int(TOP_K_DONORS),
        "metric_loss_enabled": False,
        "anchor_grad_ratio_target": float(args.anchor_grad_ratio),
        "lambda_reg": float(args.lambda_reg),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[E41:{variant}/s{args.seed}] Ready in {time.monotonic()-t0:.1f}s | {config['device_name']} | "
        f"mode={reuse_mode} K={TOP_K_DONORS} B={GLOBAL_BATCH_SIZE} | "
        f"E0={expected_e0_sha} dz0_rms={config['delta_z0_rms']:.4f} y_rms={config['target_y_rms']:.4f} | "
        f"steps {start_step}->{stop_step} (sched={total_steps})",
        flush=True,
    )

    eval_steps = {stop_step}
    if not is_stage1:
        eval_steps.add(STAGE2_END)
        if stop_step == total_steps:
            eval_steps.add(total_steps)
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)

    calib_steps = set(eval_steps)
    if not is_stage1 and variant != "no_reuse":
        for st in range(STAGE1_END + 250, min(STAGE2_END, stop_step) + 1, 250):
            if st > start_step:
                calib_steps.add(st)

    acc_keys = (
        "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2",
        "same_task_w", "same_task_t1", "eff_k", "anc", "reg", "tot",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    wt0 = time.monotonic()
    t_train_start = time.monotonic()

    use_gpu_res = gpu_res_dev is not None
    if not use_gpu_res:
        def _fetch_cpu_batch() -> Dict[str, torch.Tensor]:
            return bank.sample_batch(TASKS_PER_BATCH, CLIPS_PER_TASK, rngs, torch.device("cpu"))

        prefetch_pool = ThreadPoolExecutor(max_workers=1)
        next_batch_fut = prefetch_pool.submit(_fetch_cpu_batch)
    else:
        prefetch_pool = None
        next_batch_fut = None

    sched_mode = "lam_only" if (is_stage1 or variant == "no_reuse") else "lam_reuse"

    for step in range(start_step + 1, stop_step + 1):
        raw_model.train()
        raw_model.state_encoder_ema.eval()
        raw_model.local_encoder_ema.eval()
        raw_model.anchor_encoder.eval()

        sched = get_e37_schedule(
            step,
            mode=sched_mode,
            stage1_end=STAGE1_END,
            stage2_end=STAGE2_END,
            lambda_anchor=lambda_anchor_calib,
            lambda_reg=args.lambda_reg,
            lambda_metric=0.0,
        )
        assert (not sched.metric_active) and sched.w_metric == 0.0

        if use_gpu_res:
            batch = bank.sample_batch(TASKS_PER_BATCH, CLIPS_PER_TASK, rngs, device)
        else:
            assert next_batch_fut is not None and prefetch_pool is not None
            cpu_batch = next_batch_fut.result()
            if step < stop_step:
                next_batch_fut = prefetch_pool.submit(_fetch_cpu_batch)
            batch = {k: v.to(device, non_blocking=True) for k, v in cpu_batch.items()}

        optimizer.zero_grad(set_to_none=True)
        out = raw_model(
            clip_curr=batch["clip_curr"].float(),
            pad_curr=batch["pad_curr"],
            clip_fut=batch["clip_fut"].float(),
            pad_fut=batch["pad_fut"],
            clip_neg=batch["clip_neg"].float(),
            pad_neg=batch["pad_neg"],
            ep_local=batch["ep_ids"],
            task_local=batch["task_ids"],
            ds_local=batch["ds_ids"],
            w_lam=sched.w_lam,
            w_reuse=sched.w_reuse,
            reuse_active=sched.reuse_active,
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=sched.w_anchor,
            w_reg=sched.w_reg,
            w_metric=0.0,
            metric_active=False,
            use_fixed_anchor=True,
        )
        total_loss = out["total_loss"]

        if (not is_stage1) and (variant != "no_reuse") and (step in calib_steps):
            g_diag = measure_e37_gradient_audit(
                raw_model,
                out["b_curr"],
                lam_term=out["weighted_lam"],
                reuse_term=out["weighted_reu"],
                anchor_term=out["weighted_anc"],
                raw_anchor_loss=out["raw_anc"],
                reg_term=out["weighted_reg"],
                metric_term=out["weighted_met"],
            )
            if sched.reuse_active and sched.w_anchor > 0.0:
                gn_reu = g_diag["encoder_grad_norms"]["reuse"]
                gn_anc_raw = g_diag["encoder_grad_norms"]["anchor_raw"]
                if gn_reu > 1e-6 and gn_anc_raw > 1e-6:
                    target_la = float(np.clip(float(args.anchor_grad_ratio) * gn_reu / gn_anc_raw, 0.01, 2.0))
                    lambda_anchor_calib = 0.5 * lambda_anchor_calib + 0.5 * target_la

            if step in eval_steps:
                grad_history.append({
                    "step": step,
                    "stage": sched.stage,
                    "weights": {
                        "w_lam": round(sched.w_lam, 4),
                        "w_reuse": round(sched.w_reuse, 4),
                        "w_anchor": round(sched.w_anchor, 4),
                        "lambda_anchor_calib": round(lambda_anchor_calib, 4),
                        "w_reg": round(sched.w_reg, 4),
                    },
                    "grad_audit": g_diag,
                })
                ps = g_diag["proj_share_pct"]
                cs = g_diag["pairwise_cosines"]
                print(
                    f"  [GradAudit:{variant} step {step:5d}] "
                    f"proj%(lam/reu/anc)={ps['lam']:.1f}/{ps['reuse']:.1f}/{ps['anchor']:.1f} | "
                    f"cos(reu,lam)={cs['reuse_vs_lam']:+.3f} cos(reu,anc)={cs['reuse_vs_anchor']:+.3f} | "
                    f"la={lambda_anchor_calib:.3f}",
                    flush=True,
                )
                atomic_write_json({"variant": variant, "audits": grad_history}, run_dir / "grad_audit.json")

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)
        raw_model.update_internal_ema(decay=0.996)

        acc["lam"] += float(out["raw_lam"].item())
        acc["reu"] += float(out["raw_reu"].item())
        acc["reu_soft"] += float(out["reu_stats"]["reuse_soft"].item())
        acc["reu_null"] += float(out["reu_stats"]["reuse_null"].item())
        acc["reu_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
        acc["reu_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
        acc["same_task_w"] += float(out["reu_stats"]["same_task_w_frac"].item())
        acc["same_task_t1"] += float(out["reu_stats"]["same_task_top1_frac"].item())
        acc["eff_k"] += float(out["reu_stats"]["eff_donors_k"].item())
        acc["anc"] += float(out["raw_anc"].item())
        acc["reg"] += float(out["raw_reg"].item())
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step in eval_steps:
            # Freeze Anchor E0 at the exact end of Stage 1!
            if is_stage1 and step == STAGE1_END:
                ema.store(trainable_params)
                ema.copy_to(trainable_params)
                ema_enc_sd = {k: v.detach().clone() for k, v in raw_model.local_encoder.state_dict().items()}
                ema.restore(trainable_params)
                expected_e0_sha = raw_model.freeze_anchor_from_encoder(ema_enc_sd)
                dz_rms, y_rms = calibrate_3ds_anchor_rms(raw_model, bank, device, seed=41000)
                config["anchor_e0_sha256"] = expected_e0_sha
                config["delta_z0_rms"] = round(dz_rms, 6)
                config["target_y_rms"] = round(y_rms, 6)
                atomic_write_json(config, run_dir / "config.json")
                print(
                    f"[E41:stage1] Froze 3DS Anchor E0 sha={expected_e0_sha} | "
                    f"dz0_rms={dz_rms:.4f} target_y_rms={y_rms:.4f}",
                    flush=True,
                )

            if expected_e0_sha is not None:
                cur_sha = module_sha256(raw_model.anchor_encoder)
                assert cur_sha == expected_e0_sha, f"FIXED ANCHOR E0 MUTATED! {cur_sha} != {expected_e0_sha}"

            dt = time.monotonic() - wt0
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_e41_validation(raw_model, val_packs, device)

            if is_stage1 and step == STAGE1_END:
                _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / f"stage1_{STAGE1_END}_ema.pt")
            elif not is_stage1:
                if val_m["mean_reuse_soft_loss"] < best_val_loss or best_step == 0:
                    best_val_loss = val_m["mean_reuse_soft_loss"]
                    best_step = step
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / "best.pt")
                if step == stop_step and stop_step != total_steps:
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / f"step_{step}_ema.pt")
                if step == total_steps:
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / "last_ema.pt")
            ema.restore(trainable_params)

            extra_state = {
                "anchor_e0_sha256": expected_e0_sha,
                "lambda_anchor_calib": float(lambda_anchor_calib),
                "delta_z0_rms": float(raw_model.delta_z0_rms.item()),
                "target_y_rms": float(raw_model.target_y_rms.item()),
            }
            if is_stage1 and step == STAGE1_END:
                _save_full_checkpoint(
                    raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                    extra_state, run_dir / f"stage1_{STAGE1_END}.pt",
                )
            elif not is_stage1:
                if step == STAGE2_END:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / f"stage2_{STAGE2_END}.pt",
                    )
                if step == stop_step and stop_step != total_steps:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / f"step_{step}_full.pt",
                    )
                if step == total_steps:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / "last_full.pt",
                    )

            rec = {
                "step": step,
                "stage": sched.stage,
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                "train": {
                    "lam_loss": round(acc["lam"] / max(acc_n, 1), 5),
                    "reuse_loss": round(acc["reu"] / max(acc_n, 1), 5),
                    "reuse_soft": round(acc["reu_soft"] / max(acc_n, 1), 5),
                    "reuse_null": round(acc["reu_null"] / max(acc_n, 1), 5),
                    "reuse_gain_over_null": round(acc["reu_gain"] / max(acc_n, 1), 5),
                    "reuse_soft_r2": round(acc["reu_r2"] / max(acc_n, 1), 4),
                    "same_task_w_pct": round(100.0 * acc["same_task_w"] / max(acc_n, 1), 2),
                    "same_task_top1_pct": round(100.0 * acc["same_task_t1"] / max(acc_n, 1), 2),
                    "eff_donors_k": round(acc["eff_k"] / max(acc_n, 1), 2),
                    "anchor_loss": round(acc["anc"] / max(acc_n, 1), 5),
                    "reg_loss": round(acc["reg"] / max(acc_n, 1), 5),
                    "total_loss": round(acc["tot"] / max(acc_n, 1), 5),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {
                    "config": config,
                    "anchor_e0_sha256": expected_e0_sha,
                    "best_step": best_step,
                    "best_mean_reuse_soft_loss": best_val_loss,
                    "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "sampling_summary": bank.sampling_summary(),
                    "history": history,
                    "grad_audit_history": grad_history,
                },
                run_dir / "metrics.json",
            )
            tr = rec["train"]
            print(
                f"[E41:{variant} {step:5d}/{total_steps}] "
                f"lam={tr['lam_loss']:.3f} reu={tr['reuse_soft']:.3f}(+{tr['reuse_gain_over_null']:.3f},K={tr['eff_donors_k']:.1f},sT={tr['same_task_w_pct']:.0f}%) "
                f"anc={tr['anchor_loss']:.3f} | "
                f"valR2(nat/glb/grp)={val_m['mean_reuse_soft_r2']:.3f}/{val_m['mean_global_router_r2']:.3f}/{val_m['mean_group_router_r2']:.3f}(null={val_m['mean_reuse_null_r2']:.3f}) "
                f"eRank={val_m['pooled_erank_raw']:.1f} aniso={val_m['pooled_aniso_raw']:.3f} sTkNN={val_m['pooled_same_task_knn1_raw_pct']:.1f}% | "
                f"{tr['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            for k in acc:
                acc[k] = 0.0
            acc_n = 0
            wt0 = time.monotonic()

    if prefetch_pool is not None:
        prefetch_pool.shutdown(wait=False)
    print(f"[E41:{variant}/s{args.seed} DONE] -> {target_ckpt} in {time.monotonic()-t_train_start:.1f}s", flush=True)
    return target_ckpt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=("stage1",) + tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-after-step", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--val-clips-per-ds", type=int, default=512)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--lambda-anchor-init", type=float, default=0.25)
    p.add_argument("--anchor-grad-ratio", type=float, default=0.25)
    p.add_argument("--lambda-reg", type=float, default=0.05)
    p.add_argument("--warm-page-cache", action="store_true")
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e41_pretraining(parse_args())
