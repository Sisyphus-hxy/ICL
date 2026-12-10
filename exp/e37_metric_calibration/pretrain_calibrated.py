"""E37-Metric Calibration: Dynamic Gradient-Calibrated Pretrainer with 500-Step Offline Monitoring.

Preserves EVERY architectural, dataset, sampling, loss, optimizer, LR, batch=256, and 24K-step
invariant of E37:
  - Resumes cleanly from shared E37 `stage1_4000.pt` (Fixed Anchor E0, ZERO optimizer reset)
  - Independent branches (E37-M10 / E37-M15 / E37-M20) never inherit optimizer states from each other
  - Controls ACTUAL encoder gradient norm ratio `||g_metric|| / ||g_reuse||` via dynamic calibration
    (calibrated every 100 steps during Stage 3 warmup 6001..7000 and every 250 steps thereafter)
  - ZERO CLIP Δv, ZERO external teacher, ZERO action/behavior labels in training, ZERO Cycle/Equiv
  - Every 500 steps records:
      * Encoder grad norms, projection shares, pairwise cosines (Metric/Reuse/LAM/Anchor)
      * Pooled & Per-Domain Effective Rank, Anisotropy, Uniformity (raw & centered)
      * Cross-Dataset kNN@1 (4-source pooled)
      * Read-only offline Chain `val_v100` diagnostics on frozen EMA encoder:
        Raw 1536D Cosine Retrieval (Overall / Cross-Scene / Cross-Object mAP & R@1),
        Same-Scene Hard-Negative AUROC (raw & centered), Action Probe R^2, 3D Obj Motion R^2
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR
from e12.eval_suite import _ridge_fit_predict
from e25.phase_a_retrieval import load_shared_segment_context
from e29.eval_representation import encode_all_segments
from e32 import E32_CACHE_DIR, E32_PAIRS_DIR
from e32.run_diagnostics import (
    compute_geometry_and_controls,
    evaluate_retrieval_and_multiscale,
    extract_repr_array,
)
from e37 import (
    FULL_PRETRAIN_STEPS,
    OP_DIM,
    STAGE1_END,
    STAGE2_END,
    Z_OP_DIM,
)
from e37.data import (
    DATASET_NAMES,
    DEFAULT_PER_RANK_SPLITS,
    E37MultiSourceDataBank,
)
from e37.model import (
    E37BehaviorMetricModel,
    module_sha256,
)
from e37.pretrain import (
    _restore_rng_state,
    _save_ema_snapshot,
    _save_full_checkpoint,
    _setup_ddp,
    evaluate_e37_validation,
    get_e37_schedule,
    measure_e37_gradient_audit,
)

from . import (
    CALIBRATION_RUNS,
    E37_STAGE1_E0_CKPT,
    cal_encoder_dir,
    ensure_dirs,
)


class OnlineValV100Monitor:
    """Strictly read-only offline representation monitor on LIBERO Goal Chain `val_v100`.

    Physical labels are NEVER used for training, gradients, or early stopping — ONLY for
    read-only 500-step diagnostic logging on the frozen EMA encoder.
    """

    def __init__(self) -> None:
        self.ctx = load_shared_segment_context()
        self.v100_ff = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", mmap_mode="r")
        self.v100_fo = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
        self.v100_kin = torch.load(E32_CACHE_DIR / "val_v100_kinematics.pt", map_location="cpu", weights_only=False)
        self.v100_pairs = torch.load(E32_PAIRS_DIR / "val_v100_pairs.pt", map_location="cpu", weights_only=False)
        self.tr_mask = self.v100_kin["probe_is_train"]
        self.te_mask = ~self.tr_mask
        self.a10_flat = self.v100_kin["a10"].reshape(len(self.tr_mask), -1).astype(np.float32)
        self.om_12d = self.v100_kin["obj_motion_12d"].astype(np.float32)

    @staticmethod
    def _r2(pred: np.ndarray, gt: np.ndarray) -> float:
        var = float(((gt - gt.mean(0, keepdims=True)) ** 2).mean())
        return float(1.0 - np.mean((pred - gt) ** 2) / max(var, 1e-12))

    @torch.inference_mode()
    def evaluate(self, local_encoder: nn.Module, device: torch.device) -> Dict[str, Any]:
        t0 = time.monotonic()
        was_training = local_encoder.training
        local_encoder.eval()
        b_val = encode_all_segments(
            local_encoder,
            self.v100_ff,
            self.v100_fo,
            self.ctx["ep_lengths"],
            self.ctx["seg_ep_ids"],
            self.ctx["anchor_steps"],
            self.ctx["val_global_seg_idx"],
            device,
            batch_size=2048,
        )
        Z_op = extract_repr_array(b_val, "z_op")

        geom, _ = compute_geometry_and_controls(Z_op, self.v100_kin, self.v100_pairs, device)
        ret, _ = evaluate_retrieval_and_multiscale(Z_op, self.v100_kin, self.v100_pairs, device, save_top10=False)

        # Episode-disjoint Ridge Action Probe R^2 & 3D Obj Motion Probe R^2 (exact E32 protocol)
        Z_tr, Z_te = Z_op[self.tr_mask], Z_op[self.te_mask]
        p_act, _ = _ridge_fit_predict(Z_tr, self.a10_flat[self.tr_mask], Z_te, device=device)
        p_om, _ = _ridge_fit_predict(Z_tr, self.om_12d[self.tr_mask], Z_te, device=device)
        act_r2 = self._r2(p_act, self.a10_flat[self.te_mask])
        om_r2 = self._r2(p_om, self.om_12d[self.te_mask])

        p16 = p_act.reshape(-1, 16, 10)
        g16 = self.a10_flat[self.te_mask].reshape(-1, 16, 10)
        act_r2_pos = self._r2(p16[:, :, :3].reshape(-1, 48), g16[:, :, :3].reshape(-1, 48))
        act_r2_grip = self._r2(p16[:, :, 9], g16[:, :, 9])

        if was_training:
            local_encoder.train()

        ra = geom["ratios_and_aurocs"]
        au = geom["alignment_uniformity"]
        rr = ret["retrieval"]
        return {
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "overall_mAP_pct": rr["overall"]["mAP_pct"],
            "overall_r1_pct": rr["overall"]["recall_at_1_pct"],
            "cross_scene_mAP_pct": rr["cross_scene"]["mAP_pct"],
            "cross_scene_r1_pct": rr["cross_scene"]["recall_at_1_pct"],
            "cross_scene_r5_pct": rr["cross_scene"]["recall_at_5_pct"],
            "cross_object_mAP_pct": rr["cross_object"]["mAP_pct"],
            "cross_object_r1_pct": rr["cross_object"]["recall_at_1_pct"],
            "cross_task_mAP_pct": rr["cross_task"]["mAP_pct"],
            "hn_auroc_raw": ra["auroc_xscene_vs_samescene_raw"],
            "hn_auroc_centered": ra["auroc_xscene_vs_samescene_centered"],
            "xobj_hn_auroc_raw": ra["auroc_xobj_vs_samescene_raw"],
            "beh_over_vis_2x2_auroc_raw": ra["auroc_beh_over_vis_2x2_raw"],
            "anisotropy_raw": au["anisotropy_mean_cos_raw"],
            "uniformity_t2_raw": au["uniformity_t2_raw"],
            "uniformity_t2_centered": au["uniformity_t2_centered"],
            "action_probe_r2_all": round(act_r2, 5),
            "action_probe_r2_pos": round(act_r2_pos, 5),
            "action_probe_r2_grip": round(act_r2_grip, 5),
            "obj_motion_12d_r2": round(om_r2, 5),
        }


def run_calibrated_pretraining(args: argparse.Namespace) -> Path:
    torch.set_num_threads(min(4, max(1, int(os.environ.get("OMP_NUM_THREADS", "4")))))
    rank, world_size, local_rank, device = _setup_ddp()
    is_main = rank == 0
    ensure_dirs()

    run_name = str(args.run_name)
    run_dir = Path(args.output_dir) if args.output_dir is not None else cal_encoder_dir(run_name, args.seed)
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        if is_main:
            print(f"[E37-Cal] Skipping completed run: {run_dir}", flush=True)
        if world_size > 1:
            dist.destroy_process_group()
        return run_dir / "last_ema.pt"

    t0 = time.monotonic()
    if is_main:
        bank = E37MultiSourceDataBank(warm_page_cache=bool(args.warm_page_cache))
    if world_size > 1:
        dist.barrier()
    if not is_main:
        bank = E37MultiSourceDataBank(warm_page_cache=False)

    # Exact global batch splits matching E37: (212, 24, 12, 8) -> B=256
    if world_size == 2 and args.batch_size == 256:
        per_rank_splits = DEFAULT_PER_RANK_SPLITS
    elif world_size == 1 and args.batch_size == 256:
        per_rank_splits = (212, 24, 12, 8)
    else:
        local_bs = args.batch_size // world_size
        assert local_bs * world_size == args.batch_size
        n_rl = max(2, int(round(local_bs * 1800 / 60000)))
        n_co = max(2, int(round(local_bs * 2486 / 60000)))
        n_ch = max(2, int(round(local_bs * 5714 / 60000)))
        n_dr = local_bs - n_rl - n_co - n_ch
        per_rank_splits = (n_dr, n_ch, n_co, n_rl)

    val_packs: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
    v100_monitor: Optional[OnlineValV100Monitor] = None
    if is_main:
        val_packs = {
            b.name: b.gather_val_clips(max_clips=args.val_clips_per_ds, seed=37123, device=torch.device("cpu"))
            for b in bank.banks
        }
        if not args.disable_v100_monitor:
            v100_monitor = OnlineValV100Monitor()

    raw_model = E37BehaviorMetricModel(
        init_seed=args.seed,
        state_dim=256,
        top_k_donors=16,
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

    seed_everything(args.seed + 37000 + rank * 1009)
    rngs = [np.random.default_rng(args.seed + 37500 + rank * 100 + i) for i in range(4)]

    # Resume strictly from shared E37 Stage 1 E0 checkpoint (ZERO optimizer reset!)
    ckpt_path = Path(args.resume_from).resolve()
    assert ckpt_path.is_file(), f"Missing Stage 1 E0 checkpoint: {ckpt_path}"
    pl = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_model.load_state_dict(pl["model"], strict=True)
    ema.load_state_dict(pl["ema"])
    ema.to(device)
    optimizer.load_state_dict(pl["optimizer"])
    lr_scheduler.load_state_dict(pl["lr_scheduler"])
    start_step = int(pl["step"])
    assert start_step == int(args.stage1_end), f"Expected step {args.stage1_end}, got {start_step}"

    ext = pl.get("extra_state", {})
    anchor_sha = ext.get("anchor_e0_sha256")
    if anchor_sha is None and bool(raw_model.anchor_frozen_ready.item()):
        anchor_sha = module_sha256(raw_model.anchor_encoder)
    assert anchor_sha is not None and bool(raw_model.anchor_frozen_ready.item()), "Fixed Anchor E0 must be frozen!"

    lambda_anchor_calib = float(ext.get("lambda_anchor_calib", args.lambda_anchor_init))
    # Initialize lambda_metric proportionally to target ratio (e.g., 0.08 * ratio / 0.50) to avoid early overshoot
    init_lm = (
        float(args.lambda_metric)
        if args.lambda_metric is not None
        else float(0.08 * (float(args.metric_grad_ratio) / 0.50))
    )
    lambda_metric_calib = init_lm

    if rank == 0 and "rng_state" in pl:
        _restore_rng_state(pl["rng_state"], rngs)

    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()

    if world_size > 1:
        ddp_model: nn.Module = DDP(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
    else:
        ddp_model = raw_model

    config: Dict[str, Any] = {
        "experiment": "e37_metric_calibration",
        "mode": "full",
        "run_name": run_name,
        "seed": int(args.seed),
        "world_size": int(world_size),
        "init_mode": "resume_stage1_e0",
        "resume_from": str(ckpt_path),
        "anchor_e0_sha256": anchor_sha,
        "delta_z0_rms": round(float(raw_model.delta_z0_rms.item()), 6),
        "stage1_end": int(args.stage1_end),
        "stage2_end": int(args.stage2_end),
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "batch_size_global": int(args.batch_size),
        "per_rank_splits": {DATASET_NAMES[i]: int(per_rank_splits[i]) for i in range(4)},
        "global_batch_splits": {DATASET_NAMES[i]: int(per_rank_splits[i] * world_size) for i in range(4)},
        "train_samples": {b.name: b.num_train_samples for b in bank.banks},
        "total_train_samples": bank.total_train_samples,
        "op_dim": int(OP_DIM),
        "z_op_dim": int(Z_OP_DIM),
        "uses_clip_dv_target": False,
        "uses_external_teacher": False,
        "uses_actions_or_labels": False,
        "uses_cvgeo": False,
        "uses_cycle_or_equiv": False,
        "use_fixed_anchor": True,
        "anchor_grad_ratio_target": float(args.anchor_grad_ratio),
        "lambda_reg": float(args.lambda_reg),
        "metric_grad_ratio_target": float(args.metric_grad_ratio),
        "lambda_metric_init": round(init_lm, 6),
        "metric_calib_every_stage3": int(args.metric_calib_every),
        "metric_warmup_steps": int(args.metric_warmup_steps),
        "metric_subpool_size": int(args.metric_subpool),
        "metric_pos_quantile": float(args.metric_pos_q),
        "metric_neg_quantile": float(args.metric_neg_q),
        "metric_margin": float(args.metric_margin),
        "metric_beta": float(args.metric_beta),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "lr_warmup_proportion": float(args.lr_warmup_proportion),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "encoder_params": sum(p.numel() for p in raw_model.local_encoder.parameters()),
        "total_trainable_params": sum(p.numel() for p in trainable_params),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }

    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, Any]] = []
    online_repr_history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_step = 0

    if is_main:
        atomic_write_json(config, run_dir / "config.json")
        print(
            f"[E37-Cal:{run_name}] Ready in {time.monotonic()-t0:.1f}s | dev={config['device_name']} | "
            f"ratio_target={args.metric_grad_ratio:.2f}x (init_lm={init_lm:.4f}) | "
            f"E0 sha={anchor_sha} dz0_rms={config['delta_z0_rms']:.4f} | steps={start_step}->{total_steps}",
            flush=True,
        )

    # Record baseline E0 point at step 4000 for clean continuous curves
    if is_main and val_packs is not None:
        ema.store(trainable_params)
        ema.copy_to(trainable_params)
        val0 = evaluate_e37_validation(raw_model, val_packs, device, use_fixed_anchor=True)
        v100_0 = v100_monitor.evaluate(raw_model.local_encoder, device) if v100_monitor is not None else None
        ema.restore(trainable_params)
        rec0: Dict[str, Any] = {
            "step": start_step,
            "stage": "stage1_e0_init",
            "weights": {
                "w_lam": 1.0,
                "w_reuse": 0.0,
                "w_anchor": 0.0,
                "lambda_anchor_calib": round(lambda_anchor_calib, 4),
                "w_reg": 0.0,
                "w_metric": 0.0,
                "lambda_metric_calib": round(lambda_metric_calib, 5),
            },
            "elapsed_sec": 0.0,
            "train": None,
            "val": val0,
            "val_v100": v100_0,
        }
        history.append(rec0)
        if v100_0 is not None:
            online_repr_history.append({
                "step": start_step,
                "stage": "stage1_e0_init",
                "pooled_erank_op": val0["pooled_erank_op"],
                "pooled_aniso_op": val0["pooled_aniso_op"],
                "pooled_unif_raw": val0["pooled_unif_raw"],
                "pooled_unif_cent": val0["pooled_unif_cent"],
                "pooled_xds_knn1_pct": val0["pooled_xds_knn1_pct"],
                "per_domain_erank": {d: val0["per_dataset"][d]["erank"] for d in DATASET_NAMES},
                "per_domain_aniso": {d: val0["per_dataset"][d]["aniso"] for d in DATASET_NAMES},
                **v100_0,
            })
            print(
                f"  [E37-Cal:{run_name} E0@4000] eRank={val0['pooled_erank_op']:.1f} "
                f"aniso={val0['pooled_aniso_op']:.4f} xDS-kNN1={val0['pooled_xds_knn1_pct']:.2f}% | "
                f"Chain xSc-mAP={v100_0['cross_scene_mAP_pct']:.2f}% xObj-mAP={v100_0['cross_object_mAP_pct']:.2f}% "
                f"HN-AUC={v100_0['hn_auroc_raw']:.4f} ActR2={v100_0['action_probe_r2_all']:.4f}",
                flush=True,
            )

    eval_steps = {args.stage2_end, total_steps}
    for st in range(start_step + args.eval_every, total_steps + 1, args.eval_every):
        eval_steps.add(st)

    # Dynamic gradient calibration schedule:
    #   - Stage 2 (4001..6000): every 250 steps (exact match to E37)
    #   - Stage 3 warmup (6001..7000): every 100 steps (locks lambda_metric immediately!)
    #   - Stage 3 steady (7001..24000): every `metric_calib_every` (default 250) steps
    calib_steps = set(eval_steps)
    for st in range(args.stage1_end + 250, min(args.stage2_end, total_steps) + 1, 250):
        calib_steps.add(st)
    for st in range(args.stage2_end + 100, min(args.stage2_end + args.metric_warmup_steps, total_steps) + 1, 100):
        calib_steps.add(st)
    for st in range(args.stage2_end + args.metric_calib_every, total_steps + 1, args.metric_calib_every):
        calib_steps.add(st)

    acc_keys = (
        "lam", "lam_tcn", "lam_nce", "lam_fut",
        "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2",
        "anc", "reg",
        "met", "met_acc", "met_pos", "met_neg", "met_asym", "tot",
    )
    acc: Dict[str, float] = {k: 0.0 for k in acc_keys}
    acc_n = 0
    wt0 = time.monotonic()
    t_train_start = time.monotonic()

    def _fetch_cpu_batch() -> Dict[str, torch.Tensor]:
        return bank.sample_batch(per_rank_splits, rngs, torch.device("cpu"))

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    stop_step = int(args.stop_after_step) if args.stop_after_step is not None else total_steps
    prefetch_q: deque = deque()
    for _ in range(min(3, max(0, stop_step - start_step))):
        prefetch_q.append(prefetch_pool.submit(_fetch_cpu_batch))
    submitted_steps = start_step + len(prefetch_q)

    for step in range(start_step + 1, stop_step + 1):
        ddp_model.train()
        raw_model.state_encoder_ema.eval()
        raw_model.local_encoder_ema.eval()
        raw_model.anchor_encoder.eval()

        sched = get_e37_schedule(
            step,
            mode="full",
            stage1_end=args.stage1_end,
            stage2_end=args.stage2_end,
            lambda_anchor=lambda_anchor_calib,
            lambda_reg=args.lambda_reg,
            lambda_metric=lambda_metric_calib,
            metric_warmup_steps=args.metric_warmup_steps,
        )

        cpu_batch = prefetch_q.popleft().result()
        if submitted_steps < stop_step:
            prefetch_q.append(prefetch_pool.submit(_fetch_cpu_batch))
            submitted_steps += 1
        batch = {k: v.to(device, non_blocking=True) for k, v in cpu_batch.items()}

        optimizer.zero_grad(set_to_none=True)
        out = ddp_model(
            clip_curr=batch["clip_curr"].float(),
            pad_curr=batch["pad_curr"],
            clip_fut=batch["clip_fut"].float(),
            pad_fut=batch["pad_fut"],
            clip_neg=batch["clip_neg"].float(),
            pad_neg=batch["pad_neg"],
            ep_local=batch["ep_ids"],
            ds_local=batch["ds_ids"],
            w_lam=sched.w_lam,
            w_reuse=sched.w_reuse,
            reuse_active=sched.reuse_active,
            reuse_self_weight=sched.reuse_self_weight,
            w_anchor=sched.w_anchor,
            w_reg=sched.w_reg,
            w_metric=sched.w_metric,
            metric_active=sched.metric_active,
            use_fixed_anchor=True,
            metric_subpool=args.metric_subpool,
            metric_pos_q=args.metric_pos_q,
            metric_neg_q=args.metric_neg_q,
            metric_margin=args.metric_margin,
            metric_beta=args.metric_beta,
        )

        total_loss = out["total_loss"]
        b_curr = out["b_curr"]

        # Dynamic encoder gradient norm calibration & 500-step audit
        if step in calib_steps:
            g_diag = measure_e37_gradient_audit(
                raw_model,
                b_curr,
                lam_term=out["weighted_lam"],
                reuse_term=out["weighted_reu"],
                anchor_term=out["weighted_anc"],
                raw_anchor_loss=out["raw_anc"],
                reg_term=out["weighted_reg"],
                metric_term=out["weighted_met"],
            )
            gn = g_diag["encoder_grad_norms"]
            # 1. Calibrate lambda_anchor so ||g_anchor|| / ||g_reuse|| tracks anchor_grad_ratio (0.25x)
            if sched.reuse_active and sched.w_anchor > 0.0:
                gn_reu = gn["reuse"]
                gn_anc_raw = gn["anchor_raw"]
                if gn_reu > 1e-6 and gn_anc_raw > 1e-6:
                    target_la = float(np.clip(float(args.anchor_grad_ratio) * gn_reu / gn_anc_raw, 0.01, 2.0))
                    new_la = 0.5 * lambda_anchor_calib + 0.5 * target_la
                else:
                    new_la = lambda_anchor_calib
                la_t = torch.tensor([new_la], device=device, dtype=torch.float32)
                if world_size > 1:
                    dist.broadcast(la_t, src=0)
                lambda_anchor_calib = float(la_t.item())

            # 2. Dynamically calibrate lambda_metric so ||g_metric|| / ||g_reuse|| tracks target ratio!
            if sched.metric_active and sched.w_metric > 0.0:
                gn_reu = gn["reuse"]
                gn_met_w = gn["metric"]
                if gn_reu > 1e-6 and gn_met_w > 1e-6:
                    gn_met_raw = gn_met_w / max(sched.w_metric, 1e-6)
                    target_lm = float(np.clip(float(args.metric_grad_ratio) * gn_reu / gn_met_raw, 0.001, 0.50))
                    new_lm = 0.5 * lambda_metric_calib + 0.5 * target_lm
                else:
                    new_lm = lambda_metric_calib
                lm_t = torch.tensor([new_lm], device=device, dtype=torch.float32)
                if world_size > 1:
                    dist.broadcast(lm_t, src=0)
                lambda_metric_calib = float(lm_t.item())

            if step in eval_steps and is_main:
                meas_ratio = round(gn["metric"] / max(gn["reuse"], 1e-8), 4) if gn["reuse"] > 1e-8 else 0.0
                g_diag["metric_to_reuse_grad_ratio"] = meas_ratio
                g_entry = {
                    "step": step,
                    "stage": sched.stage,
                    "weights": {
                        "w_lam": round(sched.w_lam, 4),
                        "w_reuse": round(sched.w_reuse, 4),
                        "w_anchor": round(sched.w_anchor, 4),
                        "lambda_anchor_calib": round(lambda_anchor_calib, 4),
                        "w_reg": round(sched.w_reg, 4),
                        "w_metric": round(sched.w_metric, 5),
                        "lambda_metric_calib": round(lambda_metric_calib, 5),
                    },
                    "metric_to_reuse_grad_ratio": meas_ratio,
                    "grad_audit": g_diag,
                }
                grad_history.append(g_entry)
                ps = g_diag["proj_share_pct"]
                cs = g_diag["pairwise_cosines"]
                print(
                    f"  [GradAudit:{run_name} step {step:5d}] "
                    f"w_met={sched.w_metric:.4f}(lm={lambda_metric_calib:.4f}) "
                    f"||g||(lam/reu/anc/met)={gn['lam']:.3f}/{gn['reuse']:.3f}/{gn['anchor']:.3f}/{gn['metric']:.3f} "
                    f"(met/reu={meas_ratio:.3f}x) | "
                    f"proj%={ps['lam']:.1f}/{ps['reuse']:.1f}/{ps['anchor']:.1f}/{ps['metric']:.1f} | "
                    f"cos(r,l)={cs['reuse_vs_lam']:+.3f} cos(r,m)={cs['reuse_vs_metric']:+.3f} cos(r,a)={cs['reuse_vs_anchor']:+.3f}",
                    flush=True,
                )
                atomic_write_json(
                    {
                        "run_name": run_name,
                        "metric_grad_ratio_target": float(args.metric_grad_ratio),
                        "seed": int(args.seed),
                        "audits": grad_history,
                    },
                    run_dir / "grad_audit.json",
                )

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(trainable_params)
        raw_model.update_internal_ema(decay=0.996)

        acc["lam"] += float(out["raw_lam"].item())
        acc["lam_tcn"] += float(out["lam_stats"]["lam_state_tcn"].item())
        acc["lam_nce"] += float(out["lam_stats"]["lam_end_nce"].item())
        acc["lam_fut"] += float(out["lam_stats"]["lam_future"].item())
        acc["reu"] += float(out["raw_reu"].item())
        acc["reu_soft"] += float(out["reu_stats"]["reuse_soft"].item())
        acc["reu_null"] += float(out["reu_stats"]["reuse_null"].item())
        acc["reu_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
        acc["reu_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
        acc["anc"] += float(out["raw_anc"].item())
        acc["reg"] += float(out["raw_reg"].item())
        acc["met"] += float(out["raw_met"].item())
        acc["met_acc"] += float(out["met_stats"]["metric_rank_acc"].item())
        acc["met_pos"] += float(out["met_stats"]["metric_pos_frac"].item())
        acc["met_neg"] += float(out["met_stats"]["metric_neg_frac"].item())
        acc["met_asym"] += float(out["met_stats"]["metric_asym_masked_frac"].item())
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step in eval_steps:
            # Strict assertion: Fixed Anchor E0 has ZERO mutation!
            cur_sha = module_sha256(raw_model.anchor_encoder)
            assert cur_sha == anchor_sha, f"FIXED ANCHOR E0 MUTATED! {cur_sha} != {anchor_sha}"

            if world_size > 1:
                dist.barrier()
            if is_main and val_packs is not None:
                dt = time.monotonic() - wt0
                ema.store(trainable_params)
                ema.copy_to(trainable_params)
                val_m = evaluate_e37_validation(raw_model, val_packs, device, use_fixed_anchor=True)
                v100_m = v100_monitor.evaluate(raw_model.local_encoder, device) if v100_monitor is not None else None

                if val_m["mean_reuse_soft_loss"] < best_val_loss or best_step == 0:
                    best_val_loss = val_m["mean_reuse_soft_loss"]
                    best_step = step
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / "best.pt")

                if step == total_steps:
                    _save_ema_snapshot(raw_model, config, step, sched.stage, val_m, run_dir / "last_ema.pt")
                ema.restore(trainable_params)

                extra_state = {
                    "anchor_e0_sha256": anchor_sha,
                    "lambda_anchor_calib": float(lambda_anchor_calib),
                    "lambda_metric_calib": float(lambda_metric_calib),
                    "delta_z0_rms": float(raw_model.delta_z0_rms.item()),
                }
                if step == args.stage2_end:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / f"stage2_{args.stage2_end}.pt",
                    )
                if step == total_steps:
                    _save_full_checkpoint(
                        raw_model, ema, optimizer, lr_scheduler, rngs, config, step, sched.stage, val_m,
                        extra_state, run_dir / "last_full.pt",
                    )

                rec = {
                    "step": step,
                    "stage": sched.stage,
                    "weights": {
                        "w_lam": round(sched.w_lam, 4),
                        "w_reuse": round(sched.w_reuse, 4),
                        "w_anchor": round(sched.w_anchor, 4),
                        "lambda_anchor_calib": round(lambda_anchor_calib, 4),
                        "w_reg": round(sched.w_reg, 4),
                        "w_metric": round(sched.w_metric, 5),
                        "lambda_metric_calib": round(lambda_metric_calib, 5),
                    },
                    "elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "train": {
                        "lam_loss": round(acc["lam"] / max(acc_n, 1), 5),
                        "lam_tcn": round(acc["lam_tcn"] / max(acc_n, 1), 5),
                        "lam_nce": round(acc["lam_nce"] / max(acc_n, 1), 5),
                        "lam_future": round(acc["lam_fut"] / max(acc_n, 1), 5),
                        "reuse_loss": round(acc["reu"] / max(acc_n, 1), 5),
                        "reuse_soft": round(acc["reu_soft"] / max(acc_n, 1), 5),
                        "reuse_null": round(acc["reu_null"] / max(acc_n, 1), 5),
                        "reuse_gain_over_null": round(acc["reu_gain"] / max(acc_n, 1), 5),
                        "reuse_soft_r2": round(acc["reu_r2"] / max(acc_n, 1), 4),
                        "anchor_loss": round(acc["anc"] / max(acc_n, 1), 5),
                        "reg_loss": round(acc["reg"] / max(acc_n, 1), 5),
                        "metric_loss": round(acc["met"] / max(acc_n, 1), 5),
                        "metric_rank_acc": round(acc["met_acc"] / max(acc_n, 1), 4),
                        "metric_pos_frac": round(acc["met_pos"] / max(acc_n, 1), 4),
                        "metric_neg_frac": round(acc["met_neg"] / max(acc_n, 1), 4),
                        "metric_asym_masked_frac": round(acc["met_asym"] / max(acc_n, 1), 4),
                        "total_loss": round(acc["tot"] / max(acc_n, 1), 5),
                        "lr": float(lr_scheduler.get_last_lr()[0]),
                        "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                    },
                    "sampling_rank0": bank.sampling_summary(),
                    "val": val_m,
                    "val_v100": v100_m,
                }
                history.append(rec)
                if v100_m is not None:
                    online_repr_history.append({
                        "step": step,
                        "stage": sched.stage,
                        "pooled_erank_op": val_m["pooled_erank_op"],
                        "pooled_aniso_op": val_m["pooled_aniso_op"],
                        "pooled_unif_raw": val_m["pooled_unif_raw"],
                        "pooled_unif_cent": val_m["pooled_unif_cent"],
                        "pooled_xds_knn1_pct": val_m["pooled_xds_knn1_pct"],
                        "per_domain_erank": {d: val_m["per_dataset"][d]["erank"] for d in DATASET_NAMES},
                        "per_domain_aniso": {d: val_m["per_dataset"][d]["aniso"] for d in DATASET_NAMES},
                        **v100_m,
                    })
                    atomic_write_json(
                        {
                            "run_name": run_name,
                            "metric_grad_ratio_target": float(args.metric_grad_ratio),
                            "seed": int(args.seed),
                            "trajectory": online_repr_history,
                        },
                        run_dir / "online_repr_trajectory.json",
                    )

                atomic_write_json(
                    {
                        "config": config,
                        "anchor_e0_sha256": anchor_sha,
                        "best_step": best_step,
                        "best_mean_reuse_soft_loss": best_val_loss,
                        "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                        "history": history,
                        "grad_audit_history": grad_history,
                    },
                    run_dir / "metrics.json",
                )
                v100_str = ""
                if v100_m is not None:
                    v100_str = (
                        f" | xSc={v100_m['cross_scene_mAP_pct']:.2f}% xObj={v100_m['cross_object_mAP_pct']:.2f}% "
                        f"HN={v100_m['hn_auroc_raw']:.4f} ActR2={v100_m['action_probe_r2_all']:.4f}"
                    )
                print(
                    f"[E37-Cal:{run_name} {step:5d}/{total_steps}] "
                    f"valR2={val_m['mean_reuse_soft_r2']:.3f} eRank={val_m['pooled_erank_op']:.1f} "
                    f"aniso={val_m['pooled_aniso_op']:.4f} xDS-kNN1={val_m['pooled_xds_knn1_pct']:.2f}%"
                    f"{v100_str} | {rec['train']['steps_per_sec']:.2f}it/s",
                    flush=True,
                )
                wt0 = time.monotonic()

            for k in acc:
                acc[k] = 0.0
            acc_n = 0
            if world_size > 1:
                dist.barrier()

    prefetch_pool.shutdown(wait=False)
    if is_main:
        print(
            f"[E37-Cal:{run_name}/s{args.seed} DONE] -> {run_dir / 'last_ema.pt'} "
            f"in {time.monotonic()-t_train_start:.1f}s",
            flush=True,
        )
    if world_size > 1:
        dist.destroy_process_group()
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--metric-grad-ratio", type=float, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=E37_STAGE1_E0_CKPT)
    p.add_argument("--stage1-end", type=int, default=STAGE1_END)
    p.add_argument("--stage2-end", type=int, default=STAGE2_END)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-after-step", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--metric-calib-every", type=int, default=250)
    p.add_argument("--val-clips-per-ds", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--lambda-anchor-init", type=float, default=0.25)
    p.add_argument("--anchor-grad-ratio", type=float, default=0.25)
    p.add_argument("--lambda-reg", type=float, default=0.05)
    p.add_argument("--lambda-metric", type=float, default=None)
    p.add_argument("--metric-warmup-steps", type=int, default=1000)
    p.add_argument("--metric-subpool", type=int, default=96)
    p.add_argument("--metric-pos-q", type=float, default=0.80)
    p.add_argument("--metric-neg-q", type=float, default=0.35)
    p.add_argument("--metric-margin", type=float, default=0.25)
    p.add_argument("--metric-beta", type=float, default=6.0)
    p.add_argument("--warm-page-cache", action="store_true")
    p.add_argument("--disable-v100-monitor", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_calibrated_pretraining(parse_args())
