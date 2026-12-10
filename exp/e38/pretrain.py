#!/usr/bin/env python3
"""E38 2x2 Context-Conditioned Dynamic Reuse Pretrainer.

Supports all 4 controlled variants branching from the exact same E37 Stage-1 4K
checkpoint (`stage1_4000.pt`, Anchor E0 `sha=e0f56fbaf623d537`, ZERO optimizer reset):
  - `e37_0x` : Dynamic Input = False, Dynamic Target = False (exact E37 0x baseline)
  - `e38_a`  : Dynamic Input = True,  Dynamic Target = False
  - `e38_b`  : Dynamic Input = False, Dynamic Target = True
  - `e38_c`  : Dynamic Input = True,  Dynamic Target = True

Phase 1 strictly keeps Metric Loss OFF (`w_metric=0.0`), zero Camera Dropout, zero Multi-Head,
global Batch=256 (DROID 212 / Chain 24 / Combo 12 / RLBench 8), AdamW lr=2e-4, 24K cosine schedule.
Supports stopping at 8K (`--stop-after-step 8000`) with full resumable checkpoint (`step_8000_full.pt`)
and seamless continuation (`8000 -> 24000`) via `--resume-from <step_8000_full.pt>`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37 import OP_DIM, Z_OP_DIM
from e37.data import DATASET_NAMES, DEFAULT_PER_RANK_SPLITS, E37MultiSourceDataBank
from e37.model import module_sha256
from e37.pretrain import (
    _collect_rng_state,
    _compute_geom_torch,
    _eval_dataset_identity_probe,
    _restore_rng_state,
    get_e37_schedule,
    measure_e37_gradient_audit,
)

from e38 import (
    E37_STAGE1_CKPT,
    EXPECTED_E0_SHA256,
    FULL_PRETRAIN_STEPS,
    STAGE1_END,
    STAGE2_END,
    STATIC_ALPHA,
    VARIANT_SPECS,
    encoder_dir,
    ensure_dirs,
)
from e38.model import E38BehaviorModel, make_static_twin


@torch.inference_mode()
def calibrate_target_y_rms(
    raw_model: E38BehaviorModel,
    bank: E37MultiSourceDataBank,
    device: torch.device,
    seed: int = 38000,
) -> float:
    """Calibrate fixed scalar RMS of y_t = E_0(V_{t+16}) - 0.5 * E_0(S(V_{t+16})) on 60K train bank."""
    rngs = [np.random.default_rng(seed + i) for i in range(4)]
    splits = tuple(2 * x for x in DEFAULT_PER_RANK_SPLITS)  # global B=256
    sq_sum = 0.0
    n_el = 0.0
    enc = raw_model.anchor_encoder
    enc.eval()
    for _ in range(8):
        batch = bank.sample_batch(splits, rngs, device)
        cf = batch["clip_fut"].float()
        pf = batch["pad_fut"]
        sf = make_static_twin(cf, pf)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            zf = raw_model.extract_z_op(enc(cf, clip_pad_mask=pf)).float()
            csf = raw_model.extract_z_op(enc(sf, clip_pad_mask=pf)).float()
        y_raw = zf - raw_model.static_alpha * csf
        sq_sum += float(y_raw.double().square().sum().item())
        n_el += float(y_raw.numel())
    rms = max(math.sqrt(sq_sum / max(n_el, 1.0)), 1e-3)
    raw_model.target_y_rms.fill_(rms)
    return rms


@torch.inference_mode()
def evaluate_e38_validation(
    raw_model: E38BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Read-only held-out validation across all 4 sources for E38 (both Raw z_op and Dynamic input)."""
    raw_model.eval()
    per_ds: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_dyn: List[torch.Tensor] = []
    all_ep: List[torch.Tensor] = []
    all_ds: List[torch.Tensor] = []

    for ds_name in DATASET_NAMES:
        pack = val_packs[ds_name]
        cc = pack["clip_curr"].to(device).float()
        pc = pack["pad_curr"].to(device)
        cf = pack["clip_fut"].to(device).float()
        pf = pack["pad_fut"].to(device)
        ep = pack["ep_ids"].to(device)
        ds = pack["ds_ids"].to(device)
        N = cc.shape[0]

        zop_l, dyn_l, ctx_l, tgt_l = [], [], [], []
        for s in range(0, N, 256):
            e = min(s + 256, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_t = raw_model.encode_local_behavior(cc[s:e], pc[s:e])
            z_b = raw_model.extract_z_op(b_t).float()
            anc_b = raw_model.encode_e38_anchor_signals(cc[s:e], pc[s:e], cf[s:e], pf[s:e])
            d_b = raw_model.compute_dynamic_input(z_b, anc_b.get("c0_curr"))
            zop_l.append(z_b)
            dyn_l.append(d_b)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_op = torch.cat(zop_l, dim=0)
        D_in = torch.cat(dyn_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        gm_raw = _compute_geom_torch(Z_op)
        gm_dyn = _compute_geom_torch(D_in) if raw_model.dynamic_input else gm_raw

        W, _, _ = raw_model.reuse_module.compute_relation_weights(D_in, D_in, ep, ep)
        d_soft = W @ D_in
        top1_i = torch.argmax(W, dim=-1)
        d_top1 = D_in[top1_i]
        pred_soft = raw_model.reuse_module.forward_pred(CTX, d_soft)
        pred_top1 = raw_model.reuse_module.forward_pred(CTX, d_top1)
        pred_null = raw_model.reuse_module.forward_pred(CTX, torch.zeros_like(D_in))
        pred_self = raw_model.reuse_module.forward_pred(CTX, D_in)

        var_t = (TGT - TGT.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        soft_r2 = float(1.0 - (pred_soft - TGT).square().mean().item() / var_t.item())
        top1_r2 = float(1.0 - (pred_top1 - TGT).square().mean().item() / var_t.item())
        null_r2 = float(1.0 - (pred_null - TGT).square().mean().item() / var_t.item())
        self_r2 = float(1.0 - (pred_self - TGT).square().mean().item() / var_t.item())
        l_soft = float(raw_model.reuse_module.per_sample_pred_loss(pred_soft, TGT).mean().item())
        l_null = float(raw_model.reuse_module.per_sample_pred_loss(pred_null, TGT).mean().item())

        per_ds[ds_name] = {
            **gm_raw,
            "dyn_erank": gm_dyn["erank"],
            "dyn_aniso": gm_dyn["aniso"],
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(top1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
        }

        k_sub = min(256, N)
        all_zop.append(Z_op[:k_sub])
        all_dyn.append(D_in[:k_sub])
        all_ep.append(ep[:k_sub])
        all_ds.append(ds[:k_sub])

    Z_pool = torch.cat(all_zop, dim=0)
    D_pool = torch.cat(all_dyn, dim=0)
    ep_pool = torch.cat(all_ep, dim=0)
    ds_pool = torch.cat(all_ds, dim=0)

    pooled_raw = _compute_geom_torch(Z_pool)
    pooled_dyn = _compute_geom_torch(D_pool) if raw_model.dynamic_input else pooled_raw
    ds_id_raw = _eval_dataset_identity_probe(Z_pool, ds_pool, ep_pool)
    ds_id_dyn = _eval_dataset_identity_probe(D_pool, ds_pool, ep_pool) if raw_model.dynamic_input else ds_id_raw

    W_pool, _, _ = raw_model.reuse_module.compute_relation_weights(D_pool, D_pool, ep_pool, ep_pool)
    routing_mat = np.zeros((4, 4), dtype=np.float64)
    for qi in range(4):
        qm = ds_pool == qi
        for dj in range(4):
            dm = ds_pool == dj
            routing_mat[qi, dj] = float(W_pool[qm][:, dm].sum(dim=-1).mean().item())
    xds_donor_frac = float(1.0 - np.trace(routing_mat) / 4.0)

    def _xds_knn(X: torch.Tensor) -> float:
        xn = F.normalize(X, dim=-1, eps=1e-6)
        sim = (xn @ xn.T).masked_fill(ep_pool[:, None] == ep_pool[None, :], -1e9)
        nn1 = sim.argmax(dim=-1)
        return round(float((ds_pool[nn1] != ds_pool).float().mean().item()) * 100.0, 2)

    return {
        "per_dataset": per_ds,
        "pooled_erank_raw": pooled_raw["erank"],
        "pooled_aniso_raw": pooled_raw["aniso"],
        "pooled_unif_raw": pooled_raw["unif_raw"],
        "pooled_erank_dyn": pooled_dyn["erank"],
        "pooled_aniso_dyn": pooled_dyn["aniso"],
        "pooled_unif_dyn": pooled_dyn["unif_raw"],
        "dataset_identity_raw_pct": ds_id_raw,
        "dataset_identity_dyn_pct": ds_id_dyn,
        "pooled_xds_knn1_raw_pct": _xds_knn(Z_pool),
        "pooled_xds_knn1_dyn_pct": _xds_knn(D_pool) if raw_model.dynamic_input else _xds_knn(Z_pool),
        "cross_dataset_donor_frac": round(xds_donor_frac, 4),
        "mean_reuse_soft_loss": round(float(np.mean([per_ds[d]["reuse_soft_loss"] for d in DATASET_NAMES])), 6),
        "mean_reuse_null_loss": round(float(np.mean([per_ds[d]["reuse_null_loss"] for d in DATASET_NAMES])), 6),
        "mean_reuse_gain_over_null": round(float(np.mean([per_ds[d]["reuse_gain_over_null"] for d in DATASET_NAMES])), 6),
        "mean_reuse_soft_r2": round(float(np.mean([per_ds[d]["reuse_soft_r2"] for d in DATASET_NAMES])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_ds[d]["reuse_null_r2"] for d in DATASET_NAMES])), 4),
    }


def _save_ema_snapshot(
    raw_model: E38BehaviorModel,
    config: Dict[str, Any],
    step: int,
    stage: str,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e38_{config['variant']}_{stage}_step{step}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in raw_model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "reuse_module": {k: v.detach().cpu() for k, v in raw_model.reuse_module.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    atomic_torch_save(payload, out_path)


def _save_full_checkpoint(
    raw_model: E38BehaviorModel,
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


def run_e38_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    variant = str(args.variant)
    spec = VARIANT_SPECS[variant]
    run_dir = Path(args.output_dir) if args.output_dir is not None else encoder_dir(variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    stop_step = int(args.stop_after_step) if args.stop_after_step is not None else int(args.total_steps)
    target_ema = run_dir / ("last_ema.pt" if stop_step == int(args.total_steps) else f"step_{stop_step}_ema.pt")
    if args.skip_if_done and target_ema.is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E38:{variant}] Skipping completed target {target_ema}", flush=True)
        return target_ema

    t0 = time.monotonic()
    bank = E37MultiSourceDataBank(warm_page_cache=bool(args.warm_page_cache))
    assert args.batch_size == 256, "E38 requires exact E37 global Batch=256!"
    per_rank_splits = tuple(2 * x for x in DEFAULT_PER_RANK_SPLITS)  # (212, 24, 12, 8)

    val_packs = {
        b.name: b.gather_val_clips(max_clips=args.val_clips_per_ds, seed=37123, device=torch.device("cpu"))
        for b in bank.banks
    }

    raw_model = E38BehaviorModel(
        dynamic_input=bool(spec["dynamic_input"]),
        dynamic_target=bool(spec["dynamic_target"]),
        static_alpha=float(STATIC_ALPHA),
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

    seed_everything(args.seed + 37000)
    rngs = [np.random.default_rng(args.seed + 37500 + i) for i in range(4)]

    # Load either Stage-1 4K checkpoint (fresh branch) or E38 step_8000_full.pt (continuation)
    resume_path = Path(args.resume_from) if args.resume_from is not None else E37_STAGE1_CKPT
    assert resume_path.is_file(), f"Missing resume checkpoint: {resume_path}"
    pl = torch.load(resume_path, map_location="cpu", weights_only=False)
    is_e38_resume = "target_y_rms" in pl["model"]
    if is_e38_resume:
        raw_model.load_state_dict(pl["model"], strict=True)
    else:
        raw_model.load_e37_stage1_weights(pl["model"])

    ema.load_state_dict(pl["ema"])
    ema.to(device)
    optimizer.load_state_dict(pl["optimizer"])
    lr_scheduler.load_state_dict(pl["lr_scheduler"])
    start_step = int(pl["step"])
    ext = pl.get("extra_state", {})
    anchor_sha = module_sha256(raw_model.anchor_encoder)
    assert anchor_sha == EXPECTED_E0_SHA256, f"Anchor E0 SHA mismatch: {anchor_sha} != {EXPECTED_E0_SHA256}"
    assert bool(raw_model.anchor_frozen_ready.item()), "Anchor E0 must be frozen ready!"

    lambda_anchor_calib = float(ext.get("lambda_anchor_calib", args.lambda_anchor_init))
    if "rng_state" in pl:
        _restore_rng_state(pl["rng_state"], rngs)
    for p in raw_model.anchor_encoder.parameters():
        p.requires_grad_(False)
    raw_model.anchor_encoder.eval()

    if not is_e38_resume:
        y_rms = calibrate_target_y_rms(raw_model, bank, device, seed=38000)
    else:
        y_rms = float(raw_model.target_y_rms.item())

    # Restore prior history when continuing 8K -> 24K
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, Any]] = []
    best_val_loss = float("inf")
    best_step = 0
    if is_e38_resume and (run_dir / "metrics.json").is_file():
        old_m = json.loads((run_dir / "metrics.json").read_text())
        history = [h for h in old_m.get("history", []) if int(h["step"]) <= start_step]
        grad_history = [g for g in old_m.get("grad_audit_history", []) if int(g["step"]) <= start_step]
        best_val_loss = float(old_m.get("best_mean_reuse_soft_loss", float("inf")))
        best_step = int(old_m.get("best_step", 0))

    config: Dict[str, Any] = {
        "experiment": "e38_context_conditioned_dynamic_reuse",
        "variant": variant,
        "label": str(spec["label"]),
        "dynamic_input": bool(spec["dynamic_input"]),
        "dynamic_target": bool(spec["dynamic_target"]),
        "static_alpha": float(STATIC_ALPHA),
        "seed": int(args.seed),
        "resume_from": str(resume_path),
        "anchor_e0_sha256": anchor_sha,
        "delta_z0_rms": round(float(raw_model.delta_z0_rms.item()), 6),
        "target_y_rms": round(float(y_rms), 6),
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "total_steps": total_steps,
        "stop_after_step": stop_step,
        "eval_every": int(args.eval_every),
        "batch_size_global": 256,
        "global_batch_splits": {DATASET_NAMES[i]: int(per_rank_splits[i]) for i in range(4)},
        "metric_loss_enabled": False,
        "camera_dropout_enabled": False,
        "multi_head_enabled": False,
        "uses_external_teacher": False,
        "uses_actions_or_labels": False,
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
        f"[E38:{variant}/s{args.seed}] Ready in {time.monotonic()-t0:.1f}s | {config['device_name']} | "
        f"dyn_in={config['dynamic_input']} dyn_tgt={config['dynamic_target']} alpha={STATIC_ALPHA} | "
        f"E0={anchor_sha} dz0_rms={config['delta_z0_rms']:.4f} y_rms={config['target_y_rms']:.4f} | "
        f"steps {start_step}->{stop_step} (total_sched={total_steps})",
        flush=True,
    )

    eval_steps = {STAGE2_END, stop_step, total_steps}
    for st in range(args.eval_every, total_steps + 1, args.eval_every):
        if st > start_step and st <= stop_step:
            eval_steps.add(st)
    calib_steps = set(eval_steps)
    for st in range(STAGE1_END + 250, min(STAGE2_END, stop_step) + 1, 250):
        if st > start_step:
            calib_steps.add(st)

    acc_keys = ("lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "anc", "reg", "tot")
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    wt0 = time.monotonic()
    t_train_start = time.monotonic()

    def _fetch_cpu_batch() -> Dict[str, torch.Tensor]:
        return bank.sample_batch(per_rank_splits, rngs, torch.device("cpu"))

    prefetch_pool = ThreadPoolExecutor(max_workers=1)
    next_batch_fut = prefetch_pool.submit(_fetch_cpu_batch)

    for step in range(start_step + 1, stop_step + 1):
        raw_model.train()
        raw_model.state_encoder_ema.eval()
        raw_model.local_encoder_ema.eval()
        raw_model.anchor_encoder.eval()

        # Exact E37 `lam_reuse` (0x) schedule: Metric Loss strictly OFF!
        sched = get_e37_schedule(
            step,
            mode="lam_reuse",
            stage1_end=STAGE1_END,
            stage2_end=STAGE2_END,
            lambda_anchor=lambda_anchor_calib,
            lambda_reg=args.lambda_reg,
            lambda_metric=0.0,
        )
        assert (not sched.metric_active) and sched.w_metric == 0.0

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

        if step in calib_steps:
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
        acc["anc"] += float(out["raw_anc"].item())
        acc["reg"] += float(out["raw_reg"].item())
        acc["tot"] += float(total_loss.item())
        acc_n += 1

        if step in eval_steps:
            # Hard assertion: Fixed Anchor E0 NEVER drifts!
            cur_sha = module_sha256(raw_model.anchor_encoder)
            assert cur_sha == EXPECTED_E0_SHA256, f"FIXED ANCHOR E0 MUTATED! {cur_sha}"

            dt = time.monotonic() - wt0
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_e38_validation(raw_model, val_packs, device)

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
                "anchor_e0_sha256": anchor_sha,
                "lambda_anchor_calib": float(lambda_anchor_calib),
                "delta_z0_rms": float(raw_model.delta_z0_rms.item()),
                "target_y_rms": float(raw_model.target_y_rms.item()),
            }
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
                    "anchor_e0_sha256": anchor_sha,
                    "best_step": best_step,
                    "best_mean_reuse_soft_loss": best_val_loss,
                    "total_elapsed_sec": round(time.monotonic() - t_train_start, 1),
                    "history": history,
                    "grad_audit_history": grad_history,
                },
                run_dir / "metrics.json",
            )
            print(
                f"[E38:{variant} {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.3f} reu={rec['train']['reuse_soft']:.3f}(+{rec['train']['reuse_gain_over_null']:.3f}) "
                f"anc={rec['train']['anchor_loss']:.3f} | "
                f"valR2={val_m['mean_reuse_soft_r2']:.3f}(null={val_m['mean_reuse_null_r2']:.3f},dL={val_m['mean_reuse_gain_over_null']:+.3f}) "
                f"eRank(r/d)={val_m['pooled_erank_raw']:.1f}/{val_m['pooled_erank_dyn']:.1f} "
                f"aniso(r/d)={val_m['pooled_aniso_raw']:.3f}/{val_m['pooled_aniso_dyn']:.3f} "
                f"xDS={100*val_m['cross_dataset_donor_frac']:.1f}% | {rec['train']['steps_per_sec']:.2f}it/s",
                flush=True,
            )
            for k in acc:
                acc[k] = 0.0
            acc_n = 0
            wt0 = time.monotonic()

    prefetch_pool.shutdown(wait=False)
    print(f"[E38:{variant}/s{args.seed} DONE] -> {target_ema} in {time.monotonic()-t_train_start:.1f}s", flush=True)
    return target_ema


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-after-step", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=500)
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
    p.add_argument("--warm-page-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e38_pretraining(parse_args())
