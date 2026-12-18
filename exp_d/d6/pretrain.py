#!/usr/bin/env python3
"""D6 Pretrainer: Selective Behavior Reuse branching from shared D2 Stage-1 4K Bootstrap.

Strictly locked to `D3-CellReuse` (`4K -> 16K` steps, `B=256`, random sampling, Global Cell Router
`K=16`, `K_act=8`, `bg_floor=0.05`, Fixed Anchor `E0`, `W=0`, 1.25Hz, 32x768):
  - `d6_proj` (Arm A): Conflict-Projected Reuse on donor payload wrt same-predictor `g_self_pred`
  - `d6_norm` (Arm B): Norm-Matched Reuse (scales donor payload grad to match Arm A norm, original dir)

Historical `d3_cell_reuse` (16K) serves as the unmodified baseline control.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import module_sha256
from exp_d.d2.pretrain import _compute_token_geom
from exp_d.d3.model import compute_self_supervised_saliency, load_frozen_d3_encoder
from exp_d.d3.pretrain import (
    _calibrate_anchor_grad_ratio,
    _load_d2_stage1_into_d3,
    _save_d3_encoder_ema,
    _save_full_ckpt,
    export_frozen_chunk_cache,
)

from exp_d.d6 import (
    BG_SALIENCY_FLOOR,
    CELL_TOP_K_DONORS,
    D2_STAGE1_CKPT,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_REG,
    OP_DIM,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_pretrain_dir,
)
from exp_d.d6.model import D6BehaviorModel


@torch.inference_mode()
def evaluate_d6_validation(
    raw_model: D6BehaviorModel,
    val_packs: Dict[str, Dict[str, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate val geometry, Reuse Soft/Top1/Null/Self R², Gain > Null, and Donor Shuffle."""
    raw_model.eval()
    per_bm: Dict[str, Any] = {}
    all_zop: List[torch.Tensor] = []
    all_zctx: List[torch.Tensor] = []
    shuf_rng = torch.Generator(device=device)
    shuf_rng.manual_seed(6042)

    for bm, pack in val_packs.items():
        cc = pack["clip_curr"].to(device).float()
        cf = pack["clip_fut"].to(device).float()
        ep = pack["ep_ids"].to(device)
        tid = pack["task_ids"].to(device)
        N = cc.shape[0]

        zctx_l, zop_l, ctx_l, tgt_l = [], [], [], []
        for s in range(0, N, 128):
            e = min(s + 128, N)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                b_raw = raw_model.encode_local_behavior(cc[s:e])
            zctx_l.append(raw_model.extract_z_ctx(b_raw).float())
            zop_l.append(raw_model.extract_z_op(b_raw).float())
            anc_b = raw_model.encode_e38b_anchor_signals(cc[s:e], None, cf[s:e], None)
            ctx_l.append(anc_b["ctx_reuse"])
            tgt_l.append(anc_b["tgt_reuse"])

        Z_ctx = torch.cat(zctx_l, dim=0)
        Z_op = torch.cat(zop_l, dim=0)
        CTX = torch.cat(ctx_l, dim=0)
        TGT = torch.cat(tgt_l, dim=0)

        gate, top_idx, _, _ = compute_self_supervised_saliency(
            TGT, top_k=raw_model.top_k_active_cells, bg_floor=BG_SALIENCY_FLOOR
        )
        K_act = top_idx.shape[1]
        zr = (Z_op * gate.unsqueeze(-1)).gather(
            1, top_idx[..., None].expand(N, K_act, OP_DIM)
        ).reshape(N * K_act, OP_DIM)
        ctx_c = CTX.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        tgt_c = TGT.gather(1, top_idx[..., None].expand(N, K_act, OP_DIM)).reshape(N * K_act, OP_DIM)
        cell_id = top_idx.reshape(N * K_act)
        ep_c = ep[:, None].expand(N, K_act).reshape(N * K_act)
        tid_c = tid[:, None].expand(N, K_act).reshape(N * K_act)

        W, _, _, _, top1_idx = raw_model.reuse_module.compute_relation_weights(
            zr, zr, cell_id, cell_id, ep_c, ep_c
        )
        z_soft = W @ zr
        z_t1 = zr[top1_idx]
        # Donor Shuffle: random permutation of donor payload `zr`
        perm = torch.randperm(zr.shape[0], generator=shuf_rng, device=device)
        z_shuf = W @ zr[perm]

        pred_soft = raw_model.reuse_module.forward_pred(ctx_c, z_soft, cell_id, None)
        pred_t1 = raw_model.reuse_module.forward_pred(ctx_c, z_t1, cell_id, None)
        pred_null = raw_model.reuse_module.forward_pred(ctx_c, torch.zeros_like(zr), cell_id, None)
        pred_self = raw_model.reuse_module.forward_pred(ctx_c, zr, cell_id, None)
        pred_shuf = raw_model.reuse_module.forward_pred(ctx_c, z_shuf, cell_id, None)

        var_t = (tgt_c - tgt_c.mean(dim=0, keepdim=True)).square().mean().clamp_min(1e-8)
        soft_r2 = float(1.0 - (pred_soft - tgt_c).square().mean().item() / var_t.item())
        t1_r2 = float(1.0 - (pred_t1 - tgt_c).square().mean().item() / var_t.item())
        null_r2 = float(1.0 - (pred_null - tgt_c).square().mean().item() / var_t.item())
        self_r2 = float(1.0 - (pred_self - tgt_c).square().mean().item() / var_t.item())
        shuf_r2 = float(1.0 - (pred_shuf - tgt_c).square().mean().item() / var_t.item())

        l_soft = float(raw_model.reuse_module.per_cell_pred_loss(pred_soft, tgt_c).mean().item())
        l_null = float(raw_model.reuse_module.per_cell_pred_loss(pred_null, tgt_c).mean().item())
        l_shuf = float(raw_model.reuse_module.per_cell_pred_loss(pred_shuf, tgt_c).mean().item())
        st_mat = (tid_c[:, None] == tid_c[None, :]).float()
        same_task_w = float((W * st_mat).sum(dim=-1).mean().item())
        cross_pos_t1 = float(((cell_id % 16) != (cell_id[top1_idx] % 16)).float().mean().item())
        same_cam_t1 = float(((cell_id // 16) == (cell_id[top1_idx] // 16)).float().mean().item())

        per_bm[bm] = {
            "z_op": _compute_token_geom(Z_op),
            "z_ctx": _compute_token_geom(Z_ctx),
            "reuse_soft_r2": round(soft_r2, 4),
            "reuse_top1_r2": round(t1_r2, 4),
            "reuse_null_r2": round(null_r2, 4),
            "reuse_self_r2": round(self_r2, 4),
            "reuse_shuf_r2": round(shuf_r2, 4),
            "reuse_soft_loss": round(l_soft, 5),
            "reuse_null_loss": round(l_null, 5),
            "reuse_shuf_loss": round(l_shuf, 5),
            "reuse_gain_over_null": round(l_null - l_soft, 5),
            "donor_shuffle_drop_r2": round(soft_r2 - shuf_r2, 4),
            "donor_shuffle_gain_over_null": round(l_null - l_shuf, 5),
            "val_same_task_w_frac": round(same_task_w, 4),
            "cross_pos_top1_frac": round(cross_pos_t1, 4),
            "same_cam_top1_frac": round(same_cam_t1, 4),
        }
        all_zop.append(Z_op)
        all_zctx.append(Z_ctx)

    bms = list(val_packs.keys())
    return {
        "per_benchmark": per_bm,
        "pooled_z_op": _compute_token_geom(torch.cat(all_zop, dim=0)),
        "pooled_z_ctx": _compute_token_geom(torch.cat(all_zctx, dim=0)),
        "mean_reuse_soft_r2": round(float(np.mean([per_bm[b]["reuse_soft_r2"] for b in bms])), 4),
        "mean_reuse_null_r2": round(float(np.mean([per_bm[b]["reuse_null_r2"] for b in bms])), 4),
        "mean_reuse_self_r2": round(float(np.mean([per_bm[b]["reuse_self_r2"] for b in bms])), 4),
        "mean_reuse_shuf_r2": round(float(np.mean([per_bm[b]["reuse_shuf_r2"] for b in bms])), 4),
        "mean_reuse_gain_over_null": round(
            float(np.mean([per_bm[b]["reuse_gain_over_null"] for b in bms])), 5
        ),
        "mean_donor_shuffle_drop_r2": round(
            float(np.mean([per_bm[b]["donor_shuffle_drop_r2"] for b in bms])), 4
        ),
    }


def train_variant(args: argparse.Namespace) -> None:
    ensure_dirs()
    spec = VARIANT_SPECS[args.variant]
    grad_mode = str(spec["grad_mode"])
    top_k_donors = int(spec["top_k_donors"])
    top_k_active_cells = int(spec["top_k_active_cells"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=storage_dev,
    )

    run_dir = variant_pretrain_dir(args.variant, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    raw_model = D6BehaviorModel(
        grad_mode=grad_mode,
        grad_eps=1e-12,
        top_k_active_cells=top_k_active_cells,
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=top_k_donors,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(PRETRAIN_WARMUP_PROPORTION * total_steps))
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

    start_step, lambda_anchor_calib, anchor_sha = _load_d2_stage1_into_d3(
        raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
    )
    stop_step = min(int(args.stop_step), total_steps)

    # Exact same data stream & RNG as D3-CellReuse!
    seed_everything(args.seed + 2000)
    data_rng = np.random.default_rng(args.seed + 20000)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d6_selective_behavior_reuse",
        "variant": str(args.variant),
        "label": spec["label"],
        "grad_mode": grad_mode,
        "grad_ref": "same_predictor_self_pred",
        "active_cell_reuse": True,
        "struct_code": False,
        "top_k_active_cells": top_k_active_cells,
        "bg_floor": float(BG_SALIENCY_FLOOR),
        "sampling": "random",
        "top_k_donors": top_k_donors,
        "global_router_only": True,
        "hard_task_mask": False,
        "metric_loss_enabled": False,
        "dynamic_input_enabled": False,
        "uses_clip_e0": False,
        "seed": int(args.seed),
        "start_step": start_step,
        "stop_step": stop_step,
        "total_steps": total_steps,
        "stage1_end": int(STAGE1_END),
        "stage2_end": int(STAGE2_END),
        "batch_size_global": int(PRETRAIN_BATCH_SIZE),
        "encoder_params": int(enc_params_n),
        "total_trainable_params": int(tot_train_n),
        "anchor_e0_sha256": anchor_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D6:{args.variant}/s{args.seed}] mode={grad_mode} enc={enc_params_n/1e6:.2f}M tot={tot_train_n/1e6:.2f}M | "
        f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | y_rms={config['target_y_rms']:.4f} | "
        f"{config['device_name']}",
        flush=True,
    )

    is_gpu_pool = pool.storage_device.type == "cuda"

    def _prefetch_batch() -> Dict[str, torch.Tensor]:
        b = pool.gather_rank_batch("random", data_rng, rank=0, world_size=1)
        if device.type == "cuda" and (not is_gpu_pool):
            return {k: v.pin_memory() for k, v in b.items()}
        return b

    prefetch_ex = None if is_gpu_pool else ThreadPoolExecutor(max_workers=1)
    next_fut = None if is_gpu_pool else prefetch_ex.submit(_prefetch_batch)

    eval_steps = {stop_step}
    for st in range(args.eval_every, stop_step + 1, args.eval_every):
        if st > start_step:
            eval_steps.add(st)
    calib_steps = {start_step + 250, start_step + 1000, STAGE2_END + 500}

    acc_keys = (
        "tot", "lam", "reu", "reu_soft", "reu_null", "reu_gain", "reu_r2", "st_w", "anc", "reg",
        "g_cos", "g_conf", "g_ret", "g_ret_conf", "g_mod_ratio",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = []
    grad_history: List[Dict[str, float]] = []
    t_start = time.monotonic()
    t_win = t_start

    sdp_backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    try:
        with sdpa_kernel(sdp_backends):
            for step in range(start_step + 1, stop_step + 1):
                sched = get_e37_schedule(
                    step,
                    mode="lam_reuse",
                    stage1_end=STAGE1_END,
                    stage2_end=STAGE2_END,
                    lambda_anchor=lambda_anchor_calib,
                    lambda_reg=LAMBDA_REG,
                    lambda_metric=0.0,
                )

                if is_gpu_pool:
                    batch_gpu = {
                        k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                        for k, v in pool.gather_rank_batch("random", data_rng, rank=0, world_size=1).items()
                    }
                else:
                    batch_cpu = next_fut.result()
                    if step < stop_step:
                        next_fut = prefetch_ex.submit(_prefetch_batch)
                    batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

                if step in calib_steps and sched.reuse_active:
                    lam_new, ginfo = _calibrate_anchor_grad_ratio(raw_model, batch_gpu, sched)
                    ginfo["step"] = step
                    grad_history.append(ginfo)
                    print(
                        f"[D6:{args.variant}] GradCalib @step={step}: reuse_g={ginfo['grad_norm_reuse']:.4f} "
                        f"anc_g={ginfo['grad_norm_anchor_raw']:.4f} -> lambda_anchor={lam_new:.4f}",
                        flush=True,
                    )
                    lambda_anchor_calib = lam_new
                    sched = get_e37_schedule(
                        step,
                        mode="lam_reuse",
                        stage1_end=STAGE1_END,
                        stage2_end=STAGE2_END,
                        lambda_anchor=lambda_anchor_calib,
                        lambda_reg=LAMBDA_REG,
                        lambda_metric=0.0,
                    )

                raw_model.train()
                raw_model.state_encoder_ema.eval()
                raw_model.local_encoder_ema.eval()
                raw_model.anchor_encoder.eval()

                optimizer.zero_grad(set_to_none=True)
                out = raw_model(
                    clip_curr=batch_gpu["clip_curr"],
                    pad_curr=None,
                    clip_fut=batch_gpu["clip_fut"],
                    pad_fut=None,
                    clip_neg=batch_gpu["clip_neg"],
                    pad_neg=None,
                    ep_local=batch_gpu["ep_ids"],
                    task_local_diag=batch_gpu["task_ids_diag"],
                    w_lam=sched.w_lam,
                    w_reuse=sched.w_reuse,
                    reuse_active=sched.reuse_active,
                    reuse_self_weight=sched.reuse_self_weight,
                    w_anchor=sched.w_anchor,
                    w_reg=sched.w_reg,
                    use_ddp_gather=False,
                )
                loss = out["total_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                optimizer.step()
                lr_scheduler.step()
                ema.step(trainable_params)
                raw_model.update_internal_ema(decay=0.996)

                gs = raw_model.reuse_module.last_grad_stats
                acc["tot"] += float(loss.detach().item())
                acc["lam"] += float(out["raw_lam"].detach().item())
                acc["reu"] += float(out["raw_reu"].detach().item())
                acc["reu_soft"] += float(out["reu_stats"]["reuse_soft"].item())
                acc["reu_null"] += float(out["reu_stats"]["reuse_null"].item())
                acc["reu_gain"] += float(out["reu_stats"]["reuse_gain_over_null"].item())
                acc["reu_r2"] += float(out["reu_stats"]["reuse_soft_r2"].item())
                acc["st_w"] += float(out["reu_stats"]["same_task_w_frac"].item())
                acc["anc"] += float(out["raw_anc"].detach().item())
                acc["reg"] += float(out["raw_reg"].detach().item())
                acc["g_cos"] += float(gs.get("grad_cos_mean", 0.0))
                acc["g_conf"] += float(gs.get("grad_conflict_frac", 0.0))
                acc["g_ret"] += float(gs.get("grad_proj_retain", 1.0))
                acc["g_ret_conf"] += float(gs.get("grad_proj_retain_conf", 1.0))
                acc["g_mod_ratio"] += float(gs.get("grad_mod_norm_ratio", 1.0))
                acc_n += 1

                if (step % args.log_every == 0) and (step not in eval_steps):
                    dt = max(time.monotonic() - t_win, 1e-6)
                    ips = acc_n / dt
                    print(
                        f"[D6:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"tot={acc['tot']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
                        f"reu={acc['reu']/acc_n:.4f} gain={acc['reu_gain']/acc_n:+.4f} "
                        f"r2={acc['reu_r2']/acc_n:.3f} anc={acc['anc']/acc_n:.4f} | "
                        f"g_cos={acc['g_cos']/acc_n:+.3f} conf={100*acc['g_conf']/acc_n:.1f}% "
                        f"ret={acc['g_ret']/acc_n:.4f} modR={acc['g_mod_ratio']/acc_n:.4f} "
                        f"lr={lr_scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_start:.0f}s)",
                        flush=True,
                    )

                if step in eval_steps:
                    train_sec = time.monotonic() - t_win
                    ips = acc_n / max(train_sec, 1e-6)
                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)

                    val_m = evaluate_d6_validation(raw_model, pool.val_packs, device)
                    peak_gb = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    )
                    rec_h = {
                        "step": step,
                        "stage": sched.stage,
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "it_per_sec": round(ips, 2),
                        "peak_vram_gib": round(peak_gb, 2),
                        "train_avg": {k: round(acc[k] / max(acc_n, 1), 5) for k in acc_keys},
                        "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                        "val": val_m,
                    }
                    history.append(rec_h)

                    gop = val_m["pooled_z_op"]
                    gctx = val_m["pooled_z_ctx"]
                    print(
                        f"[D6 Val:{args.variant}] step={step}/{stop_step} ({ips:.2f} it/s) "
                        f"z_op(eRank={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                        f"z_ctx(eRank={gctx['erank_tok']}) | "
                        f"val_r2={val_m['mean_reuse_soft_r2']:.3f} (self={val_m['mean_reuse_self_r2']:.3f}, "
                        f"null={val_m['mean_reuse_null_r2']:.3f}, shuf={val_m['mean_reuse_shuf_r2']:.3f}, "
                        f"gain={val_m['mean_reuse_gain_over_null']:+.4f}, shufDrop={val_m['mean_donor_shuffle_drop_r2']:+.3f}) | "
                        f"conf={100*acc['g_conf']/max(acc_n,1):.1f}% ret={acc['g_ret']/max(acc_n,1):.4f} "
                        f"VRAM={peak_gb:.1f}GiB",
                        flush=True,
                    )

                    if step == stop_step:
                        _save_d3_encoder_ema(raw_model, config, step, val_m, run_dir / "encoder_ema.pt")

                    for p, b in zip(trainable_params, backup):
                        p.data.copy_(b)

                    _save_full_ckpt(
                        raw_model,
                        ema,
                        optimizer,
                        lr_scheduler,
                        config,
                        step,
                        val_m,
                        {"lambda_anchor_calib": lambda_anchor_calib},
                        run_dir / "latest_full.pt",
                    )
                    cur_sha = module_sha256(raw_model.anchor_encoder)
                    assert cur_sha == anchor_sha, f"Anchor E0 drifted! {cur_sha} != {anchor_sha}"

                    atomic_write_json(
                        {
                            "config": config,
                            "peak_vram_gib": round(peak_gb, 2),
                            "elapsed_sec": round(time.monotonic() - t_start, 1),
                            "grad_calib_history": grad_history,
                            "history": history,
                        },
                        run_dir / "metrics.json",
                    )
                    acc = {k: 0.0 for k in acc_keys}
                    acc_n = 0
                    t_win = time.monotonic()

            if not args.skip_export:
                enc_eval, _ = load_frozen_d3_encoder(run_dir / "encoder_ema.pt", device=device)
                exp_info = export_frozen_chunk_cache(
                    enc_eval,
                    run_dir / "chunk_cache_32x768.pt",
                    device,
                    p4x4_cache_dir=args.p4x4_cache_dir,
                    s4_cache_dir=args.s4_cache_dir,
                )
                m_path = run_dir / "metrics.json"
                m_data = json.loads(m_path.read_text())
                m_data["export_info"] = exp_info
                atomic_write_json(m_data, m_path)
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D6 Pretrainer (4K->16K from D2 Stage-1 Bootstrap)")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-ckpt", type=Path, default=D2_STAGE1_CKPT)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-step", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--lr", type=float, default=PRETRAIN_LR)
    p.add_argument("--weight-decay", type=float, default=PRETRAIN_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=PRETRAIN_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=PRETRAIN_EMA_DECAY)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--gpu-resident", action="store_true")
    p.add_argument("--skip-export", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_variant(parse_args())
