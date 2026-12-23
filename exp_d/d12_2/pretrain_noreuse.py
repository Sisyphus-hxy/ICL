#!/usr/bin/env python3
"""D12.2 Phase 1 — Minimal NoReuse Pretrainer (4K -> 16K from shared stage1_4000.pt).

Exact clone of `exp_d/d3/pretrain.py` (`d3_cell_reuse`, `seed=42`, `B=256`, `lr=2e-4`,
`wd=0.01`, `ema_decay=0.999`, `internal_ema=0.996`, `grad_clip=1.0`, `data_rng=seed+20000`)
with ONLY the complete `L_reuse` branch disabled (`w_reuse=0.0`, `reuse_active=False`,
`reuse_self_weight=0.0`) and exact D3 recorded `lambda_anchor` schedule replayed verbatim:
  - 4001..4249 : 0.25 (from `stage1_4000.pt` `extra_state['lambda_anchor_calib']`)
  - 4250..4999 : 0.05
  - 5000..8499 : 0.08844
  - 8500..16000: 0.4517

Strictly verifies at every eval step that:
  1. `anchor_encoder` SHA256 stays identical (`7da3f4dfc0de06bb`).
  2. ALL `reuse_module.*` parameters receive ZERO gradients (`grad is None`) and remain
     bit-identical to initialization (zero cross-demo reuse / predictor leakage).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_write_json, seed_everything
from e37.pretrain import get_e37_schedule

from exp_d.d2.data import D2P4x4DataPool
from exp_d.d2.model import module_sha256
from exp_d.d3.model import D3BehaviorModel
from exp_d.d3.pretrain import (
    _load_d2_stage1_into_d3,
    _save_d3_encoder_ema,
    _save_full_ckpt,
    evaluate_d3_validation,
)

from exp_d.d12_2 import (
    D12_2_PRETRAIN_DIR,
    D2_STAGE1_CKPT,
    D3_METRICS_JSON,
    D3_RECORDED_ANCHOR_EVENTS,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    ENC_DROPOUT,
    ENC_NUM_ST_LAYERS,
    FULL_PRETRAIN_STEPS,
    LAMBDA_REG,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_EMA_DECAY,
    PRETRAIN_GRAD_CLIP,
    PRETRAIN_LR,
    PRETRAIN_WARMUP_PROPORTION,
    PRETRAIN_WEIGHT_DECAY,
    SEED,
    STAGE1_END,
    STAGE2_END,
    STATE_DIM,
    STATIC_ALPHA,
    TOP_K_ACTIVE_CELLS,
    ensure_dirs,
    get_recorded_d3_lambda_anchor,
)

SDP_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


def _grad_norm(params: List[torch.nn.Parameter]) -> float:
    return math.sqrt(
        sum(float(p.grad.detach().float().square().sum().item()) for p in params if p.grad is not None)
    )


def _decompose_encoder_grads(
    raw_model: D3BehaviorModel,
    batch_gpu: Dict[str, torch.Tensor],
    sched: Any,
    enc_params: List[torch.nn.Parameter],
) -> Dict[str, float]:
    """Measure exact encoder gradient norms for each active term without mutating optimizer state."""
    raw_model.eval()
    raw_model.zero_grad(set_to_none=True)
    with sdpa_kernel(SDP_BACKENDS):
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
            w_reuse=0.0,
            reuse_active=False,
            reuse_self_weight=0.0,
            w_anchor=sched.w_anchor,
            w_reg=sched.w_reg,
            use_ddp_gather=False,
        )

    def _gn(tensor: torch.Tensor, retain: bool) -> float:
        gs = torch.autograd.grad(tensor, enc_params, retain_graph=retain, allow_unused=True)
        return math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in gs if g is not None))

    g_tot = _gn(out["total_loss"], retain=True)
    g_lam = _gn(out["weighted_lam"], retain=True) if sched.w_lam > 0 else 0.0
    g_anc = _gn(out["weighted_anc"], retain=True) if sched.w_anchor > 0 else 0.0
    g_reg = _gn(out["weighted_reg"], retain=False) if sched.w_reg > 0 else 0.0
    raw_model.zero_grad(set_to_none=True)
    return {
        "grad_norm_total": round(g_tot, 5),
        "grad_norm_lam": round(g_lam, 5),
        "grad_norm_anchor": round(g_anc, 5),
        "grad_norm_reg": round(g_reg, 5),
        "grad_norm_reuse": 0.0,
    }


def train(args: argparse.Namespace) -> None:
    ensure_dirs()
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    enc_out = run_dir / "encoder_ema.pt"
    if enc_out.is_file() and (run_dir / "metrics.json").is_file() and not args.overwrite:
        print(f"[D12.2 NoReuse] Already completed ({enc_out}); skipping.", flush=True)
        return

    # Verify recorded D3 anchor calibration events against disk
    d3_metrics = json.loads(D3_METRICS_JSON.read_text())
    rec_events = [
        (int(x["step"]), float(x["calibrated_lambda_anchor"]))
        for x in d3_metrics["grad_calib_history"]
    ]
    assert rec_events == D3_RECORDED_ANCHOR_EVENTS, (
        f"Recorded D3 anchor events mismatch: {rec_events} != {D3_RECORDED_ANCHOR_EVENTS}"
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    storage_dev = "cuda:0" if (args.gpu_resident and device.type == "cuda") else "cpu"
    pool = D2P4x4DataPool(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=False,
        storage_device=storage_dev,
    )

    seed_everything(args.seed)
    raw_model = D3BehaviorModel(
        active_cell_reuse=True,  # Keep exact D3 state_dict/slot alignment; L_reuse is strictly disabled in forward
        struct_code=False,
        top_k_active_cells=TOP_K_ACTIVE_CELLS,
        init_seed=args.seed,
        num_st_layers=ENC_NUM_ST_LAYERS,
        state_dim=STATE_DIM,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        static_alpha=STATIC_ALPHA,
        dropout=ENC_DROPOUT,
    ).to(device)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    enc_params = [p for p in raw_model.local_encoder.parameters() if p.requires_grad]
    reuse_params = [p for p in raw_model.reuse_module.parameters() if p.requires_grad]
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

    start_step, s1_lambda_anchor, anchor_sha = _load_d2_stage1_into_d3(
        raw_model, trainable_params, ema, optimizer, lr_scheduler, Path(args.stage1_ckpt), device
    )
    reuse_init_sha = module_sha256(raw_model.reuse_module)
    stop_step = min(int(args.stop_step), total_steps)

    # Identical RNG reset & data sampling sequence as exp_d/d3/pretrain.py
    seed_everything(args.seed + 2000)
    data_rng = np.random.default_rng(args.seed + 20000)

    enc_params_n = sum(p.numel() for p in raw_model.local_encoder.parameters())
    reuse_params_n = sum(p.numel() for p in raw_model.reuse_module.parameters())
    tot_train_n = sum(p.numel() for p in trainable_params)

    config: Dict[str, Any] = {
        "experiment": "d12_2_minimal_noreuse_ablation",
        "variant": "d12_2_noreuse",
        "label": "D12.2-NoReuse",
        "active_cell_reuse": True,  # Keeps frozen D3 E0 gate slot for export compatibility
        "l_reuse_enabled": False,
        "l_anchor_enabled": True,
        "l_reg_enabled": True,
        "struct_code": False,
        "top_k_active_cells": TOP_K_ACTIVE_CELLS,
        "sampling": "random",
        "top_k_donors": 16,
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
        "reuse_module_params_inactive": int(reuse_params_n),
        "total_trainable_params": int(tot_train_n),
        "active_trainable_params": int(tot_train_n - reuse_params_n),
        "anchor_e0_sha256": anchor_sha,
        "reuse_init_sha256": reuse_init_sha,
        "target_y_rms": round(float(raw_model.target_y_rms.item()), 6),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "ema_decay": float(args.ema_decay),
        "lambda_anchor_init": float(s1_lambda_anchor),
        "recorded_d3_anchor_events": rec_events,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[D12.2 NoReuse/s{args.seed}] enc={enc_params_n/1e6:.2f}M active_tot={(tot_train_n-reuse_params_n)/1e6:.2f}M | "
        f"L_reuse=OFF L_anchor=ON(D3-recorded) L_reg=ON | "
        f"steps {start_step}->{stop_step}/{total_steps} | E0={anchor_sha} | y_rms={config['target_y_rms']:.4f} | "
        f"{config['device_name']} ({torch.__version__})",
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

    acc_keys = (
        "tot", "lam", "lam_tcn", "lam_dyn_full", "lam_dyn_op", "lam_rev", "lam_future", "lam_vic",
        "reu", "anc", "reg", "w_lam", "w_anc", "w_reg", "enc_gn", "tot_gn",
    )
    acc = {k: 0.0 for k in acc_keys}
    acc_n = 0
    history: List[Dict[str, Any]] = []
    grad_decomp_history: List[Dict[str, Any]] = []
    step_log_path = run_dir / "step_log.jsonl"
    if step_log_path.exists():
        step_log_path.unlink()

    t_start = time.monotonic()
    t_win = t_start
    t_log = t_start
    log_n = 0

    try:
        for step in range(start_step + 1, stop_step + 1):
            lambda_anchor_calib = get_recorded_d3_lambda_anchor(
                step, init_val=s1_lambda_anchor, events=rec_events
            )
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

            if step in (start_step + 1, 4250, 5000, 8000, 8500, 12000, 16000) and step <= stop_step:
                gd = _decompose_encoder_grads(raw_model, batch_gpu, sched, enc_params)
                gd["step"] = step
                gd["lambda_anchor_calib"] = round(lambda_anchor_calib, 5)
                gd["w_lam"] = round(sched.w_lam, 5)
                gd["w_anchor"] = round(sched.w_anchor, 5)
                gd["w_reg"] = round(sched.w_reg, 5)
                grad_decomp_history.append(gd)
                print(
                    f"[D12.2 GradDecomp] step={step} w=({sched.w_lam:.3f},{sched.w_anchor:.4f},{sched.w_reg:.4f}) "
                    f"tot={gd['grad_norm_total']:.4f} lam={gd['grad_norm_lam']:.4f} "
                    f"anc={gd['grad_norm_anchor']:.4f} reg={gd['grad_norm_reg']:.4f} reu=0.0",
                    flush=True,
                )

            raw_model.train()
            raw_model.state_encoder_ema.eval()
            raw_model.local_encoder_ema.eval()
            raw_model.anchor_encoder.eval()

            optimizer.zero_grad(set_to_none=True)
            with sdpa_kernel(SDP_BACKENDS):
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
                    w_reuse=0.0,
                    reuse_active=False,
                    reuse_self_weight=0.0,
                    w_anchor=sched.w_anchor,
                    w_reg=sched.w_reg,
                    use_ddp_gather=False,
                )
            loss = out["total_loss"]
            loss.backward()

            # Strict leakage assertion on first step and every eval step
            if step == start_step + 1 or step in eval_steps:
                assert all(p.grad is None for p in reuse_params), f"reuse_module got grad at step {step}!"
                assert float(out["raw_reu"].item()) == 0.0
                assert float(out["weighted_reu"].item()) == 0.0

            enc_gn = _grad_norm(enc_params)
            tot_gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
            optimizer.step()
            lr_scheduler.step()
            ema.step(trainable_params)
            raw_model.update_internal_ema(decay=0.996)

            ls = out["lam_stats"]
            acc["tot"] += float(loss.detach().item())
            acc["lam"] += float(out["raw_lam"].detach().item())
            acc["lam_tcn"] += float(ls["lam_state_tcn"].item())
            acc["lam_dyn_full"] += float(ls["lam_dyn_full"].item())
            acc["lam_dyn_op"] += float(ls["lam_dyn_op"].item())
            acc["lam_rev"] += float(ls["lam_rev"].item())
            acc["lam_future"] += float(ls["lam_future"].item())
            acc["lam_vic"] += float(ls["lam_vic"].item())
            acc["reu"] += 0.0
            acc["anc"] += float(out["raw_anc"].detach().item())
            acc["reg"] += float(out["raw_reg"].detach().item())
            acc["w_lam"] += float(sched.w_lam)
            acc["w_anc"] += float(sched.w_anchor)
            acc["w_reg"] += float(sched.w_reg)
            acc["enc_gn"] += enc_gn
            acc["tot_gn"] += tot_gn
            acc_n += 1
            log_n += 1

            if step % args.log_every == 0:
                dt = max(time.monotonic() - t_log, 1e-6)
                ips_log = log_n / dt
                cur_lr = float(lr_scheduler.get_last_lr()[0])
                rec_s = {
                    "step": step,
                    "stage": sched.stage,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "it_per_sec": round(ips_log, 2),
                    "lr": cur_lr,
                    "lambda_anchor_calib": round(lambda_anchor_calib, 5),
                    "w_lam": round(sched.w_lam, 5),
                    "w_anchor": round(sched.w_anchor, 5),
                    "w_reg": round(sched.w_reg, 5),
                    "tot": round(acc["tot"] / acc_n, 5),
                    "lam": round(acc["lam"] / acc_n, 5),
                    "anc": round(acc["anc"] / acc_n, 5),
                    "reg": round(acc["reg"] / acc_n, 5),
                    "reu": 0.0,
                    "enc_grad_norm": round(acc["enc_gn"] / acc_n, 5),
                    "tot_grad_norm": round(acc["tot_gn"] / acc_n, 5),
                }
                with open(step_log_path, "a") as f:
                    f.write(json.dumps(rec_s) + "\n")
                t_log = time.monotonic()
                log_n = 0

                if step not in eval_steps:
                    print(
                        f"[D12.2 NoReuse] step={step}/{stop_step} ({ips_log:.2f} it/s) "
                        f"tot={rec_s['tot']:.4f} lam={rec_s['lam']:.4f} anc={rec_s['anc']:.4f} "
                        f"reg={rec_s['reg']:.4f} reu=0.0 enc_g={rec_s['enc_grad_norm']:.3f} "
                        f"w_a={sched.w_anchor:.4f} lr={cur_lr:.2e} ({rec_s['elapsed_sec']:.0f}s)",
                        flush=True,
                    )

            if step in eval_steps:
                train_sec = time.monotonic() - t_win
                ips = acc_n / max(train_sec, 1e-6)
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)

                val_m = evaluate_d3_validation(raw_model, pool.val_packs, device)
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
                    f"[D12.2 Val:NoReuse] step={step}/{stop_step} ({ips:.2f} it/s) "
                    f"z_op(eRank_tok={gop['erank_tok']}, std={gop['std_mean']}, aniso={gop['aniso']}) "
                    f"z_ctx(eRank_tok={gctx['erank_tok']}, std={gctx['std_mean']}) | "
                    f"enc_g={acc['enc_gn']/acc_n:.3f} anc={acc['anc']/acc_n:.4f} lam={acc['lam']/acc_n:.4f} "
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
                cur_reu_sha = module_sha256(raw_model.reuse_module)
                assert cur_reu_sha == reuse_init_sha, (
                    f"reuse_module drifted under NoReuse! {cur_reu_sha} != {reuse_init_sha}"
                )

                atomic_write_json(
                    {
                        "config": config,
                        "peak_vram_gib": round(peak_gb, 2),
                        "elapsed_sec": round(time.monotonic() - t_start, 1),
                        "grad_calib_history": [],
                        "recorded_d3_anchor_events": rec_events,
                        "grad_decomp_history": grad_decomp_history,
                        "reuse_module_unchanged_verified": True,
                        "history": history,
                    },
                    run_dir / "metrics.json",
                )
                acc = {k: 0.0 for k in acc_keys}
                acc_n = 0
                t_win = time.monotonic()

        print(
            f"[D12.2 NoReuse] DONE! Saved {run_dir / 'encoder_ema.pt'} "
            f"in {time.monotonic() - t_start:.1f}s",
            flush=True,
        )
    finally:
        if prefetch_ex is not None:
            prefetch_ex.shutdown(wait=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--stage1-ckpt", type=Path, default=D2_STAGE1_CKPT)
    p.add_argument("--output-dir", type=Path, default=D12_2_PRETRAIN_DIR)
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
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
