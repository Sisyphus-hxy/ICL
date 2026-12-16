#!/usr/bin/env python3
"""Step 2 Policy Trainer for D0 Arm 1 (`d0_bpp_e2e_s5`) & Arm 2 (`d0_bpp_singlevid_s5`).

Protocol:
  - Single seed (`seed=42`), strictly 5% S5 splits (369 Combination eps / 700 Chain eps).
  - Effective batch size 256 (with optional micro-batching + gradient accumulation to keep
    peak VRAM well under 35 GiB even on RTX A6000).
  - Exact S5 step budget & schedule: 20,000 steps (val every 2,000) on Combination;
    32,178 steps (val every 2,681) on Goal Chain.
  - AdamW (lr=1.5e-4, min_lr=1e-5, warmup=500, betas=(0.9, 0.95), wd=0.01, grad_clip=1.0),
    EMA (decay=0.999), BF16 autocast + FP32 master weights / diffusion loss.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e20.train import _compute_action_metrics

from exp_d.d0 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    D0_OUTPUT_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINOV2_CACHE_DIR,
)
from exp_d.d0.bpp_dinov2_policy import D0BPPDINOv2Policy
from exp_d.d0.data_bank import D0S5PolicyBank


def _batch_to_p_mem(
    policy: D0BPPDINOv2Policy,
    batch: Dict[str, Any],
    *,
    use_checkpoint: bool,
    checkpoint_group_size: int,
) -> torch.Tensor:
    """Compute `(B, M_max, 8, 384)` prompt chunk latents from pre-cached latents, indexed store, or chunks."""
    if "p_mem" in batch:
        return batch["p_mem"]
    if "patch_store" in batch:
        uniq_p = policy.chunk_encoder.encode_indexed(
            batch["patch_store"],
            batch["uniq_frame_idx"],
            batch["uniq_chunk_frame_pad"],
            use_checkpoint=use_checkpoint,
            checkpoint_group_size=checkpoint_group_size,
        )  # (U_chunks, 8, 384)
    else:
        uniq_p = policy.chunk_encoder(
            batch["uniq_chunk_patches"],
            batch["uniq_chunk_frame_pad"],
            use_checkpoint=use_checkpoint,
            checkpoint_group_size=checkpoint_group_size,
        )  # (U_chunks, 8, 384)
    p_mem = uniq_p[batch["gather_idx"]]  # (B, M_max, 8, 384)
    p_mem = p_mem.masked_fill(batch["chunk_pad_mask"][:, :, None, None], 0.0)
    return p_mem


@torch.inference_mode()
def evaluate_d0_offline_validation(
    policy: D0BPPDINOv2Policy,
    bank: D0S5PolicyBank,
    *,
    batch_size: int = 64,
    val_seed: int = 12345,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Unified offline validation across cross, self, wrong_demo, and no_demo."""
    policy.eval()
    device = bank.device
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    n_val = bank.num_val_samples
    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_pertub = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_t = torch.randint(0, policy.num_train_timesteps, (n_val,), generator=gen, dtype=torch.long)

    preds: Dict[str, List[np.ndarray]] = {"cross": [], "self": [], "wrong_demo": [], "no_demo": []}
    gts: List[np.ndarray] = []
    acc = {
        "cross_diff_loss": 0.0,
        "wrong_diff_loss": 0.0,
        "mean_max_w": 0.0,
        "sink_mass": 0.0,
    }
    count = 0

    it_c = bank.iter_val_batches("cross", batch_size=batch_size)
    it_s = bank.iter_val_batches("self", batch_size=batch_size)
    it_w = bank.iter_val_batches("wrong_demo", batch_size=batch_size)

    cur = 0
    for bc, bs, bw in zip(it_c, it_s, it_w):
        B = int(bc["obs_patches"].shape[0])
        z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
        dn = all_diff_noise[cur : cur + B].to(device, non_blocking=True)
        dp = all_diff_pertub[cur : cur + B].to(device, non_blocking=True)
        dt = all_diff_t[cur : cur + B].to(device, non_blocking=True)
        cur += B

        with amp_ctx:
            p_c = _batch_to_p_mem(policy, bc, use_checkpoint=False, checkpoint_group_size=128)
            p_s = _batch_to_p_mem(policy, bs, use_checkpoint=False, checkpoint_group_size=128)
            p_w = _batch_to_p_mem(policy, bw, use_checkpoint=False, checkpoint_group_size=128)

            out_c = policy.predict_action(
                bc["obs_patches"],
                p_mem=p_c,
                chunk_pad_mask=bc["chunk_pad_mask"],
                init_noise=z0,
                need_weights=True,
            )
            c_loss = policy.diffusion_loss(
                out_c["cond"], bc["actions_10d"], noise=dn, pertub=dp, timesteps=dt
            ).mean()

            out_s = policy.predict_action(
                bs["obs_patches"],
                p_mem=p_s,
                chunk_pad_mask=bs["chunk_pad_mask"],
                init_noise=z0,
                need_weights=False,
            )
            out_w = policy.predict_action(
                bw["obs_patches"],
                p_mem=p_w,
                chunk_pad_mask=bw["chunk_pad_mask"],
                init_noise=z0,
                need_weights=False,
            )
            w_loss = policy.diffusion_loss(
                out_w["cond"], bw["actions_10d"], noise=dn, pertub=dp, timesteps=dt
            ).mean()

            out_nd = policy.predict_action(
                bc["obs_patches"],
                no_demo=True,
                init_noise=z0,
                need_weights=False,
            )

        max_w = out_c["chunk_weights"].float().max(dim=-1).values
        acc["cross_diff_loss"] += float(c_loss.item()) * B
        acc["wrong_diff_loss"] += float(w_loss.item()) * B
        acc["mean_max_w"] += float(max_w.mean().item()) * B
        acc["sink_mass"] += float(out_c["sink_mass"].float().mean().item()) * B
        count += B

        preds["cross"].append(out_c["action_10d"].float().cpu().numpy())
        preds["self"].append(out_s["action_10d"].float().cpu().numpy())
        preds["wrong_demo"].append(out_w["action_10d"].float().cpu().numpy())
        preds["no_demo"].append(out_nd["action_10d"].float().cpu().numpy())
        gts.append(bc["actions_10d"].float().cpu().numpy())

    gt_arr = np.concatenate(gts, axis=0)
    ddim_metrics = {
        k: _compute_action_metrics(np.concatenate(v, axis=0), gt_arr) for k, v in preds.items()
    }
    avg = {k: v / max(count, 1) for k, v in acc.items()}
    c_mse = float(ddim_metrics["cross"]["action10_mse"])
    w_mse = float(ddim_metrics["wrong_demo"]["action10_mse"])
    nd_mse = float(ddim_metrics["no_demo"]["action10_mse"])

    return {
        "num_samples": int(count),
        "losses": avg,
        "ddim": ddim_metrics,
        "wrong_demo_ratio": float(w_mse / max(c_mse, 1e-9)),
        "wrong_demo_delta_mse10": float(w_mse - c_mse),
        "no_demo_ratio": float(nd_mse / max(c_mse, 1e-9)),
        "no_demo_delta_mse10": float(nd_mse - c_mse),
    }


def _allreduce_grads(params: List[torch.nn.Parameter]) -> None:
    """Single-call fused NCCL SUM all-reduce across all trainable parameter gradients."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    flat = _flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
        g.copy_(synced)


def train_d0_policy(args: argparse.Namespace) -> Path:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        assert torch.cuda.is_available(), "DDP requires CUDA"
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600))
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    if (
        args.skip_if_done
        and (out_dir / "best.pt").is_file()
        and (out_dir / "last_ema.pt").is_file()
        and (out_dir / "metrics.json").is_file()
    ):
        if is_main:
            print(f"[D0Policy] Skipping completed run: {out_dir}", flush=True)
        if is_ddp:
            dist.destroy_process_group()
        return out_dir / "best.pt"

    seed_everything(args.seed)
    if args.rank_batch_sizes is not None:
        assert len(args.rank_batch_sizes) == world_size, (
            f"--rank-batch-sizes len={len(args.rank_batch_sizes)} must equal world_size={world_size}"
        )
        assert sum(args.rank_batch_sizes) == args.batch_size, (
            f"sum(--rank-batch-sizes)={sum(args.rank_batch_sizes)} must equal batch_size={args.batch_size}"
        )
        local_batch_size = int(args.rank_batch_sizes[rank])
    else:
        assert args.batch_size % world_size == 0, (
            f"batch_size={args.batch_size} must be divisible by world_size={world_size} (or pass --rank-batch-sizes)"
        )
        local_batch_size = args.batch_size // world_size
    assert local_batch_size % args.micro_batch_size == 0, (
        f"local_batch_size={local_batch_size} (rank={rank}) must be divisible by micro_batch_size={args.micro_batch_size}"
    )
    grad_accum = local_batch_size // args.micro_batch_size
    rank_weight = float(local_batch_size) / float(args.batch_size)

    is_arm2 = args.arm in ("d0_bpp_singlevid_s5", "d0_bpp_singlevid_v2_s5")
    if is_arm2:
        assert args.chunk_encoder_ckpt is not None and Path(args.chunk_encoder_ckpt).is_file(), (
            f"Arm 2 requires --chunk-encoder-ckpt: {args.chunk_encoder_ckpt}"
        )
        assert args.precomputed_latents is not None and Path(args.precomputed_latents).is_file(), (
            f"Arm 2 requires --precomputed-latents: {args.precomputed_latents}"
        )

    # Stagger data load in DDP: rank 0 populates OS page cache & CPU-RAM val first, then ranks 1..N-1 read hot cache
    if is_ddp:
        if is_main:
            bank = D0S5PolicyBank(
                benchmark=args.benchmark,
                device=device,
                cache_dir=args.cache_dir,
                precomputed_latents_path=args.precomputed_latents if is_arm2 else None,
                train_gpu_resident=not args.train_cpu_ram,
                val_ram_resident=not args.val_stream_mmap,
                val_max_samples=args.val_max_samples,
            )
        dist.barrier()
        if not is_main:
            bank = D0S5PolicyBank(
                benchmark=args.benchmark,
                device=device,
                cache_dir=args.cache_dir,
                precomputed_latents_path=args.precomputed_latents if is_arm2 else None,
                train_gpu_resident=not args.train_cpu_ram,
                val_ram_resident=False,
                val_max_samples=args.val_max_samples,
            )
        dist.barrier()
    else:
        bank = D0S5PolicyBank(
            benchmark=args.benchmark,
            device=device,
            cache_dir=args.cache_dir,
            precomputed_latents_path=args.precomputed_latents if is_arm2 else None,
            train_gpu_resident=not args.train_cpu_ram,
            val_ram_resident=not args.val_stream_mmap,
            val_max_samples=args.val_max_samples,
        )

    policy = D0BPPDINOv2Policy(
        action_normalizer=bank.action_normalizer,
        freeze_chunk_encoder=is_arm2,
        dropout=args.dropout,
    ).to(device)

    if is_arm2:
        enc_pl = torch.load(Path(args.chunk_encoder_ckpt), map_location="cpu", weights_only=False)
        enc_sd = enc_pl["chunk_encoder"] if "chunk_encoder" in enc_pl else enc_pl
        policy.chunk_encoder.load_state_dict(enc_sd, strict=True)
        policy.set_chunk_encoder_frozen(True)
        if is_main:
            print(f"[D0Policy:{args.arm}] Loaded & froze pretrained ChunkEncoder from {args.chunk_encoder_ckpt}", flush=True)

    param_summary = policy.parameter_summary()
    total_steps = (
        int(args.total_steps)
        if args.total_steps is not None
        else (COMBO_TOTAL_STEPS if args.benchmark == "combination" else CHAIN_TOTAL_STEPS)
    )
    val_every = (
        int(args.val_every_steps)
        if args.val_every_steps is not None
        else (COMBO_VAL_EVERY if args.benchmark == "combination" else CHAIN_VAL_EVERY)
    )

    opt_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        opt_params,
        lr=args.lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=args.weight_decay,
    )
    lr_scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=float(args.min_lr) / max(float(args.lr), 1e-12),
    )
    ema = EMAModel(
        opt_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "d0_dinov2_bpp",
        "arm": args.arm,
        "benchmark": args.benchmark,
        "seed": int(args.seed),
        "freeze_chunk_encoder": bool(is_arm2),
        "chunk_encoder_ckpt": str(Path(args.chunk_encoder_ckpt).resolve()) if args.chunk_encoder_ckpt else None,
        "precomputed_latents": str(Path(args.precomputed_latents).resolve()) if args.precomputed_latents else None,
        "s5_episodes": len(bank.s5_local_eps),
        "s5_train_starts": int(len(bank.s5_train_eps)),
        "val_samples": int(bank.num_val_samples),
        "total_steps": int(total_steps),
        "val_every_steps": int(val_every),
        "batch_size": int(args.batch_size),
        "micro_batch_size": int(args.micro_batch_size),
        "grad_accum": int(grad_accum),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(args.warmup_steps),
        "weight_decay": float(args.weight_decay),
        "grad_clip_norm": float(args.grad_clip_norm),
        "ema_decay": float(args.ema_decay),
        "dropout": float(args.dropout),
        "checkpoint_group_size": int(args.checkpoint_group_size),
        "use_bf16": bool((not args.no_bf16) and (device.type == "cuda")),
        "world_size": int(world_size),
        "parameter_summary": param_summary,
    }
    if is_main:
        atomic_write_json(config, out_dir / "config.json")

    def _save(tag: str, step: int, best_m: float, val_dict: Dict[str, Any], *, include_train_state: bool = False) -> None:
        pl: Dict[str, Any] = {
            "arm": args.arm,
            "benchmark": args.benchmark,
            "seed": int(args.seed),
            "step": int(step),
            "best_step": int(best_step),
            "best_val_mse10": float(best_m),
            "val_metrics": val_dict,
            "action_normalizer": bank.action_normalizer.state_dict(),
            "config": config,
            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        }
        if include_train_state:
            pl["optimizer"] = optimizer.state_dict()
            pl["lr_scheduler"] = lr_scheduler.state_dict()
            pl["ema"] = ema.state_dict()
        atomic_torch_save(pl, out_dir / f"{tag}.pt")

    start_step = 0
    best_val = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = []
    prior_wall_sec = 0.0

    resume_path: Optional[Path] = Path(args.resume_from) if args.resume_from else None
    if resume_path is None and args.auto_resume:
        cand = out_dir / "resume_last.pt"
        if cand.is_file():
            resume_path = cand
    if resume_path is not None and resume_path.is_file():
        rpl = torch.load(resume_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(rpl["policy_state_dict"], strict=True)
        start_step = int(rpl.get("step", 0))
        best_val = float(rpl.get("best_val_mse10", float("inf")))
        best_step = int(rpl.get("best_step", start_step))
        if "optimizer" in rpl and "lr_scheduler" in rpl and "ema" in rpl:
            optimizer.load_state_dict(rpl["optimizer"])
            lr_scheduler.load_state_dict(rpl["lr_scheduler"])
            ema.load_state_dict(rpl["ema"])
            ema.to(device)
        else:
            # Resuming from EMA-only `best.pt`: re-init EMA shadow from loaded weights & fast-forward LR schedule
            ema = EMAModel(
                opt_params,
                decay=args.ema_decay,
                min_decay=0.0,
                update_after_step=0,
                use_ema_warmup=False,
                inv_gamma=1.0,
                power=0.75,
                foreach=True,
            ).to(device)
            ema.optimization_step = start_step
            for _ in range(start_step):
                lr_scheduler.step()
        m_prev_p = out_dir / "metrics.json"
        if m_prev_p.is_file():
            try:
                mp = json.loads(m_prev_p.read_text())
                history = [h for h in mp.get("history", []) if int(h.get("step", 0)) <= start_step]
                prior_wall_sec = float(history[-1]["elapsed_sec"]) if history else 0.0
                if mp.get("best_val_mse10") is not None:
                    best_val = min(best_val, float(mp["best_val_mse10"]))
                    best_step = int(mp.get("best_step", best_step))
            except Exception:
                pass
        if is_main:
            print(
                f"[D0Policy RESUME] Loaded {resume_path} @step={start_step}/{total_steps} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} best_val={best_val:.5f} (@{best_step})",
                flush=True,
            )

    if is_ddp:
        for p in policy.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()

    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )
    rng = np.random.default_rng(
        args.seed + (5100 if args.benchmark == "combination" else 6100) + start_step * 97 + rank * 100003
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    t_w = time.monotonic()
    running_loss = 0.0
    running_n = 0

    if is_main:
        print(
            f"[D0Policy START] arm={args.arm} bm={args.benchmark} S5={len(bank.s5_local_eps)} eps | "
            f"params={param_summary['total_params_M']:.3f}M (trainable={param_summary['trainable_params_M']:.3f}M) | "
            f"steps={start_step}->{total_steps} B={args.batch_size} "
            f"(world={world_size}, rank_bs={args.rank_batch_sizes or [local_batch_size]*world_size}, mb={args.micro_batch_size})",
            flush=True,
        )

    for step in range(start_step + 1, total_steps + 1):
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            batch = bank.sample_s5_batch(args.micro_batch_size, rng)
            with amp_ctx:
                p_mem = _batch_to_p_mem(
                    policy,
                    batch,
                    use_checkpoint=(not is_arm2),
                    checkpoint_group_size=args.checkpoint_group_size,
                )
                out = policy.compute_cond(
                    batch["obs_patches"],
                    p_mem=p_mem,
                    chunk_pad_mask=batch["chunk_pad_mask"],
                    need_weights=False,
                )
                loss = policy.diffusion_loss(out["cond"], batch["actions_10d"]).mean()
                scaled_loss = loss * (rank_weight / float(grad_accum))
            scaled_loss.backward()
            step_loss += float(loss.detach().item()) * (rank_weight / float(grad_accum))

        if is_ddp:
            _allreduce_grads(opt_params)
            loss_t = torch.tensor(step_loss, device=device, dtype=torch.float32)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            step_loss = float(loss_t.item())

        torch.nn.utils.clip_grad_norm_(opt_params, args.grad_clip_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(opt_params)
        running_loss += step_loss
        running_n += 1

        if step % args.log_every == 0:
            if is_main:
                dt = max(time.monotonic() - t_w, 1e-6)
                its = running_n / dt
                vram_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                )
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"[D0 {args.arm}/{args.benchmark} step {step:5d}/{total_steps}] "
                    f"loss={running_loss/max(running_n,1):.5f} lr={lr_now:.2e} "
                    f"speed={its:.2f} it/s peak_vram={vram_gb:.2f}GiB",
                    flush=True,
                )
            running_loss = 0.0
            running_n = 0
            t_w = time.monotonic()

        if (step % 1000 == 0) and (step % val_every != 0) and (step < total_steps):
            if is_main:
                _save("resume_last", step, best_val, {}, include_train_state=True)
            if is_ddp:
                dist.barrier()

        if step % val_every == 0 or step == total_steps:
            if is_main:
                t_v = time.monotonic()
                ema.store(opt_params)
                ema.copy_to(opt_params)
                vm = evaluate_d0_offline_validation(
                    policy,
                    bank,
                    batch_size=args.val_batch_size,
                    val_seed=12345,
                    use_bf16=use_bf16,
                )
                c_mse = float(vm["ddim"]["cross"]["action10_mse"])
                w_rat = float(vm["wrong_demo_ratio"])
                nd_rat = float(vm["no_demo_ratio"])
                grip_acc = float(vm["ddim"]["cross"]["grip_sign_acc"])
                mw = float(vm["losses"]["mean_max_w"])
                sm = float(vm["losses"]["sink_mass"])
                is_best = c_mse < best_val
                if is_best:
                    best_val = c_mse
                    best_step = step
                    _save("best", step, best_val, vm)
                if step == total_steps:
                    _save("last_ema", step, best_val, vm)
                ema.restore(opt_params)
                _save("resume_last", step, best_val, vm, include_train_state=True)
                val_s = time.monotonic() - t_v
                peak_vram_gib = (
                    round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                    if device.type == "cuda"
                    else 0.0
                )
                elapsed_tot = prior_wall_sec + (time.monotonic() - t_start)
                rec = {
                    "step": step,
                    "elapsed_sec": round(elapsed_tot, 1),
                    "peak_vram_gib": peak_vram_gib,
                    "val": vm,
                }
                history.append(rec)
                atomic_write_json(
                    {
                        "config": config,
                        "best_step": best_step,
                        "best_val_mse10": best_val,
                        "wall_seconds": round(elapsed_tot, 1),
                        "peak_vram_gib": peak_vram_gib,
                        "history": history,
                    },
                    out_dir / "metrics.json",
                )
                print(
                    f"[D0 VAL {args.arm}/{args.benchmark} step {step:5d}/{total_steps}] "
                    f"cross_mse10={c_mse:.5f} (wrong={w_rat:.2f}x, nodemo={nd_rat:.2f}x) "
                    f"grip={100*grip_acc:.2f}% max_w={mw:.4f} sink={sm:.4f} "
                    f"{'*BEST*' if is_best else ''} (val={val_s:.1f}s, peak={peak_vram_gib:.1f}GiB)",
                    flush=True,
                )
            if is_ddp:
                dist.barrier()
            t_w = time.monotonic()
            running_loss = 0.0
            running_n = 0

    total_wall = prior_wall_sec + (time.monotonic() - t_start)
    if is_main:
        print(
            f"[D0Policy DONE] {args.arm}/{args.benchmark} best_val_mse10={best_val:.5f} "
            f"@step={best_step} wall={total_wall/60:.1f}min",
            flush=True,
        )
    if is_ddp:
        dist.destroy_process_group()
    return out_dir / "best.pt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=str, required=True, choices=("d0_bpp_e2e_s5", "d0_bpp_singlevid_s5", "d0_bpp_singlevid_v2_s5"))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--cache-dir", type=Path, default=DINOV2_CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--chunk-encoder-ckpt", type=Path, default=None)
    p.add_argument("--precomputed-latents", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--micro-batch-size", type=int, default=64)
    p.add_argument("--rank-batch-sizes", nargs="+", type=int, default=None)
    p.add_argument("--val-batch-size", type=int, default=64)
    p.add_argument("--val-max-samples", type=int, default=1024)
    p.add_argument("--checkpoint-group-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--grad-clip-norm", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--train-cpu-ram", action="store_true")
    p.add_argument("--val-stream-mmap", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--resume-from", type=Path, default=None)
    args = p.parse_args()

    if args.output_dir is None:
        args.output_dir = D0_OUTPUT_DIR / "policies" / args.arm / args.benchmark / f"seed{args.seed}"
    train_d0_policy(args)


if __name__ == "__main__":
    main()
