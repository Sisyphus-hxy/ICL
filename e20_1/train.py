"""E20_1 2-GPU DDP Trainer for BPP-Aligned E19 G2 Closed-Loop ICL Policy.

Launch on physical GPUs 0 & 1 (2x RTX A6000) via torchrun:
  CUDA_VISIBLE_DEVICES=GPU-e0914423-1b44-589b-fdb3-0360e8f79b43,GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272 \\
  bpp/env/bpp/bin/torchrun --standalone --nproc_per_node=2 -m e20_1.train \\
      --output-dir e20_1/outputs/policies/e19_g2_aligned
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from e5.actions import action_10d_to_7d
from e5.bpp_compat import load_bpp_pretrained_weights
from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.model import compute_attention_stats
from e20.data import E20TransferBank
from e20.encoders import load_frozen_encoder

from . import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    BPP_CKPT,
    DEFAULT_MODEL_KEY,
    E20_1_OUTPUT_DIR,
    EXEC_HORIZON,
    MODEL_REGISTRY,
)
from .policy import E20_1AlignedPolicy


def _is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def _rank() -> int:
    return dist.get_rank() if _is_dist() else 0


def _world() -> int:
    return dist.get_world_size() if _is_dist() else 1


def _all_reduce_sum(vec: torch.Tensor) -> torch.Tensor:
    if _is_dist():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    return vec


def _compute_action_metrics(pred_10d: np.ndarray, gt_10d: np.ndarray) -> Dict[str, float]:
    diff10 = pred_10d - gt_10d
    mse10 = float(np.mean(diff10 * diff10))
    pred_7d = action_10d_to_7d(pred_10d)
    gt_7d = action_10d_to_7d(gt_10d)
    mae7 = float(np.mean(np.abs(pred_7d - gt_7d)))
    mae7_exec = float(np.mean(np.abs(pred_7d[:, :EXEC_HORIZON] - gt_7d[:, :EXEC_HORIZON])))
    grip_acc = float(np.mean((pred_7d[:, :, -1] >= 0.0) == (gt_7d[:, :, -1] >= 0.0)))
    return {
        "action10_mse": mse10,
        "action7_mae": mae7,
        "action7_mae_exec12": mae7_exec,
        "grip_sign_acc": grip_acc,
    }


@torch.inference_mode()
def evaluate_offline_validation(
    policy: E20_1AlignedPolicy,
    encoder: torch.nn.Module,
    bank: E20TransferBank,
    *,
    batch_size: int = 256,
    ddim_max_samples: int = 1024,
    val_seed: int = 12345,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Unified offline validation across Cross, Self, Wrong-Demo, No-Demo, and Reader-Only."""
    policy.eval()
    encoder.eval()
    device = bank.device
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    n_val = min(int(ddim_max_samples), bank.num_val_cross_samples())
    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_pertub = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_t = torch.randint(
        0, policy.num_train_timesteps, (n_val,), generator=gen, dtype=torch.long
    )

    preds: Dict[str, List[np.ndarray]] = {
        "cross": [],
        "cross_no_adapter": [],
        "self": [],
        "wrong_demo": [],
        "no_demo": [],
    }
    gts: List[np.ndarray] = []

    loss_acc = {
        "action_loss": 0.0,
        "align_loss": 0.0,
        "align_mse": 0.0,
        "align_cos_sim": 0.0,
        "delta_rms": 0.0,
        "max_w": 0.0,
        "norm_entropy": 0.0,
        "eff_pos": 0.0,
        "wrong_action_loss": 0.0,
    }
    count = 0

    it_c = bank.iter_val_batches("cross_a", batch_size, max_samples=n_val, include_query_clip=True)
    it_s = bank.iter_val_batches("self", batch_size, max_samples=n_val, include_query_clip=False)
    it_w = bank.iter_val_batches(
        "wrong_demo", batch_size, max_samples=n_val, include_query_clip=False
    )

    cur = 0
    for bc, bs, bw in zip(it_c, it_s, it_w):
        B = len(bc["h_q"])
        z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
        dn = all_diff_noise[cur : cur + B].to(device, non_blocking=True)
        dp = all_diff_pertub[cur : cur + B].to(device, non_blocking=True)
        dt = all_diff_t[cur : cur + B].to(device, non_blocking=True)
        cur += B

        with amp_ctx:
            z_self = encoder(bc["clip_rgb_q"], clip_pad_mask=bc["clip_pad_mask_q"])
            c_loss = policy.compute_loss(
                h_q=bc["h_q"],
                h_mem=bc["h_mem"],
                b_mem=bc["b_mem"],
                mem_pad_mask=bc["mem_pad_mask"],
                actions_10d=bc["actions_10d"],
                z_self=z_self,
                noise=dn,
                pertub=dp,
                timesteps=dt,
            )
            w_lat = policy.predict_latent(
                bw["h_q"], bw["h_mem"], bw["b_mem"], bw["mem_pad_mask"]
            )
            w_act_loss = policy.diffusion_loss(
                bw["h_q"], w_lat["z_hat_norm"], bw["actions_10d"], noise=dn, pertub=dp, timesteps=dt
            ).mean()

            out_c = policy.predict_action(
                bc["h_q"], bc["h_mem"], bc["b_mem"], bc["mem_pad_mask"], init_noise=z0
            )
            out_na = policy.predict_action(
                bc["h_q"],
                bc["h_mem"],
                bc["b_mem"],
                bc["mem_pad_mask"],
                init_noise=z0,
                apply_adapter=False,
            )
            out_s = policy.predict_action(
                bs["h_q"], bs["h_mem"], bs["b_mem"], bs["mem_pad_mask"], init_noise=z0
            )
            out_w = policy.predict_action(
                bw["h_q"], bw["h_mem"], bw["b_mem"], bw["mem_pad_mask"], init_noise=z0
            )
            out_nd = policy.predict_action(
                bc["h_q"],
                bc["h_mem"],
                bc["b_mem"],
                bc["mem_pad_mask"],
                init_noise=z0,
                no_demo=True,
            )

        attn = compute_attention_stats(c_loss["weights"], bc["mem_pad_mask"])
        loss_acc["action_loss"] += float(c_loss["action_loss"].item()) * B
        loss_acc["align_loss"] += float(c_loss["align_loss"].item()) * B
        loss_acc["align_mse"] += float(c_loss["align_mse"].item()) * B
        loss_acc["align_cos_sim"] += float(c_loss["align_cos_sim"].item()) * B
        loss_acc["delta_rms"] += float(c_loss["delta_rms"].item()) * B
        loss_acc["max_w"] += float(attn["max_weight"].mean().item()) * B
        loss_acc["norm_entropy"] += float(attn["norm_entropy"].mean().item()) * B
        loss_acc["eff_pos"] += float(attn["eff_pos_exp"].mean().item()) * B
        loss_acc["wrong_action_loss"] += float(w_act_loss.item()) * B
        count += B

        preds["cross"].append(out_c["action_10d"].float().cpu().numpy())
        preds["cross_no_adapter"].append(out_na["action_10d"].float().cpu().numpy())
        preds["self"].append(out_s["action_10d"].float().cpu().numpy())
        preds["wrong_demo"].append(out_w["action_10d"].float().cpu().numpy())
        preds["no_demo"].append(out_nd["action_10d"].float().cpu().numpy())
        gts.append(bc["actions_10d"].float().cpu().numpy())

    gt_arr = np.concatenate(gts, axis=0)
    ddim_metrics = {
        k: _compute_action_metrics(np.concatenate(v, axis=0), gt_arr)
        for k, v in preds.items()
    }
    avg = {k: v / max(count, 1) for k, v in loss_acc.items()}

    c_mse = ddim_metrics["cross"]["action10_mse"]
    w_mse = ddim_metrics["wrong_demo"]["action10_mse"]
    nd_mse = ddim_metrics["no_demo"]["action10_mse"]
    return {
        "num_samples": int(count),
        "losses": avg,
        "ddim": ddim_metrics,
        "wrong_demo_ratio": float(w_mse / max(c_mse, 1e-9)),
        "wrong_demo_delta_mse10": float(w_mse - c_mse),
        "no_demo_ratio": float(nd_mse / max(c_mse, 1e-9)),
        "no_demo_delta_mse10": float(nd_mse - c_mse),
    }


def _save_policy_checkpoint(
    path: Path,
    *,
    model_key: str,
    policy: E20_1AlignedPolicy,
    epoch: int,
    global_step: int,
    config: Dict[str, Any],
    latent_stats: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload: Dict[str, Any] = {
        "stage": "e20_1_aligned_policy",
        "model_key": model_key,
        "train_mode": "joint_action_align_bpp_aligned",
        "epoch": int(epoch),
        "global_step": int(global_step),
        "z_mean": policy.z_mean.detach().cpu(),
        "latent_std_s_c": float(policy.latent_std_s_c.item()),
        "action_normalizer": {
            "scale": policy.action_normalizer.scale.detach().cpu(),
            "offset": policy.action_normalizer.offset.detach().cpu(),
        },
        "reader": {k: v.detach().cpu() for k, v in policy.reader.state_dict().items()},
        "spatial_adapter": {
            k: v.detach().cpu() for k, v in policy.spatial_adapter.state_dict().items()
        },
        "action_decoder": {
            k: v.detach().cpu() for k, v in policy.action_decoder.state_dict().items()
        },
        "config": config,
        "latent_stats": latent_stats,
        "val_metrics": val_metrics,
    }
    atomic_torch_save(payload, path)


def iter_sharded_train_batches(
    bank: E20TransferBank,
    epoch: int,
    *,
    global_batch: int,
    rank: int,
    world_size: int,
    include_query_clip: bool = True,
):
    """Exact deterministic sharding of `E20TransferBank.sample_epoch_schedule(epoch)` across DDP ranks."""
    if global_batch % world_size != 0:
        raise ValueError(f"global_batch={global_batch} must be divisible by world_size={world_size}")
    per_rank = global_batch // world_size
    order, demos, _ = bank.sample_epoch_schedule(epoch)
    n_steps = len(order) // global_batch
    for s in range(n_steps):
        g_lo = s * global_batch
        lo = g_lo + rank * per_rank
        hi = lo + per_rank
        idx = order[lo:hi]
        yield bank._gather_batch(
            bank.train_episodes[idx],
            bank.train_frames[idx],
            demos[lo:hi],
            include_query_clip=include_query_clip,
        )


def run_training(args: argparse.Namespace) -> None:
    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rank, world = _rank(), _world()
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if use_ddp:
        dist.barrier()

    # Keep identical model init seed across all ranks before DDP wrap!
    seed_everything(args.seed)
    spec = MODEL_REGISTRY[args.model_key]
    t_start = time.monotonic()

    if rank == 0:
        print(
            f"[E20_1 Train] model={args.model_key} ({spec.display_name}) world={world} "
            f"global_batch={args.global_batch} (per_rank={args.global_batch // world}) "
            f"epochs={args.epochs} lr={args.lr:.2e} wd={args.weight_decay:.1e} "
            f"ema={args.ema_decay} lambda_align={args.lambda_align} "
            f"pretrained_reader={not args.no_pretrained_reader} "
            f"dev0={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'}",
            flush=True,
        )

    # 1. Load strictly frozen Behavior Encoder (E19 G2)
    encoder = load_frozen_encoder(args.model_key, device=device)
    enc_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    if enc_trainable != 0:
        raise RuntimeError(f"Encoder must be strictly frozen, got {enc_trainable} trainable params")

    # 2. Build GPU-resident Transfer Bank on each rank (~14 GB VRAM/GPU)
    bank = E20TransferBank(
        encoder=encoder,
        device=device,
        self_ratio=args.self_ratio,
        seed=args.seed,
        use_bf16=not args.no_bf16,
    )
    if rank == 0:
        print(
            f"[E20_1 Train] Bank ready in {time.monotonic() - t_start:.1f}s | "
            f"train_starts={bank.num_train_samples():,} val_cross={bank.num_val_cross_samples():,} | "
            f"s_c={bank.latent_std_s_c:.5f} raw_rms={bank.latent_stats['raw_rms']:.5f}",
            flush=True,
        )

    # 3. Extract / load BPP pretrained bundle (rank 0 first to avoid lock contention)
    if not args.no_pretrained_reader:
        if rank == 0:
            _ = load_bpp_pretrained_weights(ckpt_path=BPP_CKPT)
        if use_ddp:
            dist.barrier()
        bundle = load_bpp_pretrained_weights(ckpt_path=BPP_CKPT)
    else:
        bundle = None

    seed_everything(args.seed + 100)
    policy = E20_1AlignedPolicy(
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=args.lambda_align,
        reader_layers=args.reader_layers,
        adapter_layers=args.adapter_layers,
        dropout=args.dropout,
        load_pretrained_reader=not args.no_pretrained_reader,
        pretrained_bundle=bundle,
    ).to(device)

    param_summary = policy.parameter_summary()
    trainable_params = [p for p in policy.parameters() if p.requires_grad]

    steps_per_epoch = bank.num_train_samples() // args.global_batch
    if args.max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, int(args.max_steps_per_epoch))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.lr_warmup_proportion * total_steps)

    optimizer = torch.optim.AdamW(
        policy.get_optim_groups(lr=args.lr, weight_decay=args.weight_decay),
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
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

    config: Dict[str, Any] = {
        "experiment": "e20_1_bpp_aligned",
        "model_key": args.model_key,
        "display_name": f"{spec.display_name} (E20_1 BPP-Aligned)",
        "encoder_ckpt": spec.encoder_ckpt,
        "train_mode": "joint_action_align_bpp_aligned",
        "direct_hq_in_unet": True,
        "load_pretrained_reader": not args.no_pretrained_reader,
        "lambda_align": float(args.lambda_align),
        "epochs": int(args.epochs),
        "world_size": int(world),
        "global_batch": int(args.global_batch),
        "per_rank_batch": int(args.global_batch // world),
        "steps_per_epoch": int(steps_per_epoch),
        "total_steps": int(total_steps),
        "lr": float(args.lr),
        "lr_scheduler": "cosine",
        "lr_warmup_proportion": float(args.lr_warmup_proportion),
        "warmup_steps": int(warmup_steps),
        "betas": [0.95, 0.999],
        "weight_decay": float(args.weight_decay),
        "clip_grad_norm": float(args.grad_clip),
        "ema_decay": float(args.ema_decay),
        "self_ratio": float(args.self_ratio),
        "reader_layers": int(args.reader_layers),
        "adapter_layers": int(args.adapter_layers),
        "dropout": float(args.dropout),
        "seed": int(args.seed),
        "parameter_summary": param_summary,
        "weight_compat_report": policy.weight_compat_report,
    }

    best_mse = float("inf")
    best_epoch = 0
    start_epoch = 1
    global_step = 0
    history: List[Dict[str, Any]] = []
    resume_ckpt = out_dir / "last_train_state.pt"

    if args.resume and resume_ckpt.is_file():
        ck = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        ema.load_state_dict(ck["ema"])
        best_mse = float(ck["best_mse"])
        best_epoch = int(ck["best_epoch"])
        start_epoch = int(ck["epoch"]) + 1
        global_step = int(ck["global_step"])
        history = list(ck["history"])
        if rank == 0:
            print(
                f"[E20_1 Train] Resumed from epoch {ck['epoch']} "
                f"(best_epoch={best_epoch}, best_mse={best_mse:.5f})",
                flush=True,
            )

    if rank == 0:
        atomic_write_json(config, out_dir / "config.json")
        print(
            f"[E20_1 Train] Policy ready: trainable={param_summary['policy_trainable']:,} "
            f"| steps_per_ep={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}",
            flush=True,
        )
        print(f"[E20_1 Train] Weight compat: {policy.weight_compat_report}", flush=True)

    ddp_model: torch.nn.Module = (
        DistributedDataParallel(policy, device_ids=[local_rank], find_unused_parameters=False)
        if use_ddp
        else policy
    )
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (not args.no_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t_ep = time.monotonic()
            ddp_model.train()
            # [steps, loss, act, aln, cos, gnorm]
            tr_acc = torch.zeros(6, device=device, dtype=torch.float64)
            ep_steps = 0

            # Use distinct noise seed per rank so diffusion timesteps/noise are i.i.d. across GPUs
            seed_everything(args.seed + epoch * 1000 + rank)

            for batch in iter_sharded_train_batches(
                bank,
                epoch,
                global_batch=args.global_batch,
                rank=rank,
                world_size=world,
                include_query_clip=policy.use_align_loss,
            ):
                if args.max_steps_per_epoch is not None and ep_steps >= args.max_steps_per_epoch:
                    break

                optimizer.zero_grad(set_to_none=True)
                with amp_ctx:
                    if policy.use_align_loss:
                        with torch.no_grad():
                            z_self = encoder(
                                batch["clip_rgb_q"], clip_pad_mask=batch["clip_pad_mask_q"]
                            )
                    else:
                        z_self = None
                    out = ddp_model(
                        batch["h_q"],
                        batch["h_mem"],
                        batch["b_mem"],
                        batch["mem_pad_mask"],
                        batch["actions_10d"],
                        z_self,
                    )
                    loss = out["loss"]

                loss.backward()
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.grad_clip).item()
                )
                optimizer.step()
                scheduler.step()
                ema.step(trainable_params)

                global_step += 1
                ep_steps += 1
                tr_acc[0] += 1.0
                tr_acc[1] += float(loss.item())
                tr_acc[2] += float(out["action_loss"].item())
                tr_acc[3] += float(out["align_loss"].item())
                tr_acc[4] += float(out["align_cos_sim"].item())
                tr_acc[5] += grad_norm

                if rank == 0 and (ep_steps % args.log_every == 0 or ep_steps == steps_per_epoch):
                    n_s = max(float(tr_acc[0].item()), 1.0)
                    print(
                        f"[E20_1 ep {epoch}/{args.epochs} step {ep_steps}/{steps_per_epoch}] "
                        f"loss={tr_acc[1].item()/n_s:.5f} act={tr_acc[2].item()/n_s:.5f} "
                        f"aln={tr_acc[3].item()/n_s:.4f} cos={tr_acc[4].item()/n_s:.4f} "
                        f"gn={tr_acc[5].item()/n_s:.3f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"ema={ema.cur_decay_value:.5f} ({time.monotonic()-t_ep:.1f}s)",
                        flush=True,
                    )

            tr_acc = _all_reduce_sum(tr_acc)
            train_sec = time.monotonic() - t_ep
            n_all = max(float(tr_acc[0].item()), 1.0)

            if rank == 0:
                t_val = time.monotonic()
                backup = [p.detach().clone() for p in trainable_params]
                ema.copy_to(trainable_params)
                val_metrics = evaluate_offline_validation(
                    policy,
                    encoder,
                    bank,
                    batch_size=args.val_batch_size,
                    ddim_max_samples=args.val_ddim_samples,
                    val_seed=args.val_seed,
                    use_bf16=not args.no_bf16,
                )
                val_sec = time.monotonic() - t_val

                cross_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
                is_best = cross_mse < best_mse
                if is_best:
                    best_mse = cross_mse
                    best_epoch = epoch
                    _save_policy_checkpoint(
                        out_dir / "best.pt",
                        model_key=args.model_key,
                        policy=policy,
                        epoch=epoch,
                        global_step=global_step,
                        config=config,
                        latent_stats=bank.latent_stats,
                        val_metrics=val_metrics,
                    )

                if epoch == args.epochs:
                    _save_policy_checkpoint(
                        out_dir / "last_ema.pt",
                        model_key=args.model_key,
                        policy=policy,
                        epoch=epoch,
                        global_step=global_step,
                        config=config,
                        latent_stats=bank.latent_stats,
                        val_metrics=val_metrics,
                    )

                for p, b in zip(trainable_params, backup):
                    p.data.copy_(b)

                rec = {
                    "epoch": int(epoch),
                    "global_step": int(global_step),
                    "train_loss": float(tr_acc[1].item() / n_all),
                    "train_action_loss": float(tr_acc[2].item() / n_all),
                    "train_align_loss": float(tr_acc[3].item() / n_all),
                    "train_align_cos": float(tr_acc[4].item() / n_all),
                    "train_grad_norm": float(tr_acc[5].item() / n_all),
                    "lr_end": float(scheduler.get_last_lr()[0]),
                    "ema_decay": float(ema.cur_decay_value or 0.0),
                    "train_sec": round(train_sec, 1),
                    "val_sec": round(val_sec, 1),
                    "is_best": bool(is_best),
                    "val": val_metrics,
                }
                history.append(rec)
                atomic_write_json(
                    {
                        "experiment": "e20_1_bpp_aligned",
                        "model_key": args.model_key,
                        "best_epoch": best_epoch,
                        "best_val_cross_ddim_mse10": best_mse,
                        "latent_stats": bank.latent_stats,
                        "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                        "history": history,
                    },
                    out_dir / "metrics.json",
                )
                # Save resumable training state after each epoch
                atomic_torch_save(
                    {
                        "epoch": int(epoch),
                        "global_step": int(global_step),
                        "best_epoch": int(best_epoch),
                        "best_mse": float(best_mse),
                        "model": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "ema": ema.state_dict(),
                        "history": history,
                    },
                    resume_ckpt,
                )
                print(
                    f"[E20_1 Val ep {epoch}/{args.epochs}] "
                    f"cross_mse10={cross_mse:.5f} "
                    f"(no_adp={val_metrics['ddim']['cross_no_adapter']['action10_mse']:.5f}, "
                    f"self={val_metrics['ddim']['self']['action10_mse']:.5f}, "
                    f"wrong={val_metrics['ddim']['wrong_demo']['action10_mse']:.5f} [{val_metrics['wrong_demo_ratio']:.2f}x], "
                    f"nodemo={val_metrics['ddim']['no_demo']['action10_mse']:.5f} [{val_metrics['no_demo_ratio']:.2f}x]) "
                    f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                    f"aln_cos={val_metrics['losses']['align_cos_sim']:.4f} "
                    f"max_w={val_metrics['losses']['max_w']:.3f} Hn={val_metrics['losses']['norm_entropy']:.3f} "
                    f"{'*BEST*' if is_best else ''} (train {train_sec:.0f}s, val {val_sec:.0f}s)",
                    flush=True,
                )

            if use_ddp:
                dist.barrier()
    finally:
        if use_ddp:
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-key", type=str, default=DEFAULT_MODEL_KEY, choices=list(MODEL_REGISTRY.keys()))
    p.add_argument(
        "--output-dir",
        type=Path,
        default=E20_1_OUTPUT_DIR / "policies" / "e19_g2_aligned",
    )
    p.add_argument("--lambda-align", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--global-batch", type=int, default=256)
    p.add_argument("--val-batch-size", type=int, default=256)
    p.add_argument("--val-ddim-samples", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--grad-clip", type=float, default=0.3)
    p.add_argument("--ema-decay", type=float, default=0.9998)
    p.add_argument("--self-ratio", type=float, default=0.025)
    p.add_argument("--reader-layers", type=int, default=6)
    p.add_argument("--adapter-layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-pretrained-reader", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-seed", type=int, default=12345)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--max-steps-per-epoch", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
