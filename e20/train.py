"""E20 Unified Downstream ICL Policy Trainer (all 11 frozen encoders, all 4 supervision modes).

Trains the identical `E20ICLPolicy` (ContextualTemporalReader + SpatialAdapter + ActionDecoder)
on top of any strictly frozen Behavior Encoder from `e20.MODEL_REGISTRY`, using full LIBERO-Gen
Goal Chain training data (311 tasks / 13,995 episodes / 1,373,035 starts, exact E7/E9 schedule).

Supports all 4 supervision & freezing modes:
  - `joint_action_align`  (Main Method): joint Reader+Adapter+Decoder, `L_action + λ_align * L_align`
  - `joint_action_only`   (Ablation):    joint Reader+Adapter+Decoder, `L_action` only
  - `frozen_align_only`   (Ablation):    frozen `dec100`, Reader+Adapter, `L_align` only
  - `frozen_action_align` (Ablation):    frozen `dec100`, Reader+Adapter, `L_action + λ_align * L_align`
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from e5.actions import action_10d_to_7d
from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.model import compute_attention_stats
from e7.train import get_cosine_schedule_with_min_ratio

from . import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    E20_OUTPUT_DIR,
    EXEC_HORIZON,
    MODEL_REGISTRY,
)
from .data import E20TransferBank
from .encoders import load_frozen_dec100_action_decoder, load_frozen_encoder
from .policy import E20ICLPolicy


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
    policy: E20ICLPolicy,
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
    all_diff_t = torch.randint(0, policy.num_train_timesteps, (n_val,), generator=gen, dtype=torch.long)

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
    it_w = bank.iter_val_batches("wrong_demo", batch_size, max_samples=n_val, include_query_clip=False)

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
                w_lat["z_hat_norm"], bw["actions_10d"], noise=dn, pertub=dp, timesteps=dt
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
    train_mode: str,
    policy: E20ICLPolicy,
    epoch: int,
    global_step: int,
    config: Dict[str, Any],
    latent_stats: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload: Dict[str, Any] = {
        "stage": "e20_icl_policy",
        "model_key": model_key,
        "train_mode": train_mode,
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
        "freeze_decoder": bool(policy.freeze_decoder),
        "config": config,
        "latent_stats": latent_stats,
        "val_metrics": val_metrics,
    }
    if not policy.freeze_decoder:
        payload["action_decoder"] = {
            k: v.detach().cpu() for k, v in policy.action_decoder.state_dict().items()
        }
    atomic_torch_save(payload, path)


def run_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    spec = MODEL_REGISTRY[args.model_key]
    t_start = time.monotonic()
    print(
        f"[E20 Train] model={args.model_key} ({spec.display_name}) mode={args.train_mode} "
        f"lambda_align={args.lambda_align} epochs={args.epochs} bs={args.batch_size} "
        f"lr={args.lr} device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})",
        flush=True,
    )

    # 1. Load strictly frozen encoder
    encoder = load_frozen_encoder(args.model_key, device=device)
    enc_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    if enc_trainable != 0:
        raise RuntimeError(f"Encoder must be strictly frozen, got {enc_trainable} trainable params")

    # 2. Build GPU-resident bank + stride-16 `mem_b` + exact train `(z_mean, s_c)`
    bank = E20TransferBank(
        encoder=encoder,
        device=device,
        self_ratio=args.self_ratio,
        seed=args.seed,
        use_bf16=not args.no_bf16,
    )
    print(
        f"[E20 Train:{args.model_key}] Bank ready in {time.monotonic() - t_start:.1f}s | "
        f"train_starts={bank.num_train_samples():,} val_cross={bank.num_val_cross_samples():,} | "
        f"s_c={bank.latent_std_s_c:.5f} raw_rms={bank.latent_stats['raw_rms']:.5f} "
        f"var_frac={bank.latent_stats['variance_fraction']:.3f}",
        flush=True,
    )

    # 3. Build unified E20ICLPolicy (optionally with frozen dec100)
    seed_everything(args.seed + 100)
    dec_module = (
        load_frozen_dec100_action_decoder(args.model_key, device=device)
        if args.train_mode in ("frozen_align_only", "frozen_action_align")
        else None
    )
    policy = E20ICLPolicy(
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        train_mode=args.train_mode,
        lambda_align=args.lambda_align,
        action_decoder=dec_module,
        reader_context_layers=args.reader_context_layers,
        adapter_layers=args.adapter_layers,
        adapter_hidden_dim=args.adapter_hidden_dim,
        adapter_ffn_dim=args.adapter_ffn_dim,
        dropout=args.dropout,
    ).to(device)

    param_summary = policy.parameter_summary()
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_frozen_dec = sum(p.numel() for p in policy.action_decoder.parameters() if not p.requires_grad)
    print(
        f"[E20 Train:{args.model_key}] Policy ready: trainable={n_trainable:,} "
        f"(icl_head={param_summary['icl_head_trainable']:,}: "
        f"reader={param_summary['modules']['reader']['trainable']:,}, "
        f"adapter={param_summary['modules']['spatial_adapter']['trainable']:,}; "
        f"decoder={param_summary['modules']['action_decoder']['trainable']:,}, "
        f"freeze_decoder={policy.freeze_decoder}, frozen_dec_params={n_frozen_dec:,})",
        flush=True,
    )

    steps_per_epoch = bank.num_train_samples() // args.batch_size
    if args.max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, int(args.max_steps_per_epoch))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = (
        int(args.warmup_proportion * total_steps)
        if args.warmup_proportion is not None
        else min(args.warmup_steps, max(1, total_steps // 10))
    )

    optim_params = (
        policy.get_optim_groups(lr=args.lr, weight_decay=args.weight_decay)
        if args.bpp_wd_groups
        else trainable_params
    )
    optimizer = torch.optim.AdamW(
        optim_params,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    if args.cosine_to_zero:
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    else:
        scheduler = get_cosine_schedule_with_min_ratio(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
            min_lr_ratio=args.min_lr / args.lr,
        )
    ema = EMAModel(
        trainable_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "model_key": args.model_key,
        "display_name": spec.display_name,
        "encoder_ckpt": spec.encoder_ckpt,
        "dec100_ckpt": spec.dec100_ckpt,
        "is_postvq_lapa": spec.is_postvq_lapa,
        "train_mode": args.train_mode,
        "lambda_align": float(args.lambda_align),
        "epochs": int(args.epochs),
        "steps_per_epoch": int(steps_per_epoch),
        "total_steps": int(total_steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "min_lr": 0.0 if args.cosine_to_zero else float(args.min_lr),
        "cosine_to_zero": bool(args.cosine_to_zero),
        "warmup_steps": int(warmup_steps),
        "betas": [float(args.beta1), float(args.beta2)],
        "weight_decay": float(args.weight_decay),
        "bpp_wd_groups": bool(args.bpp_wd_groups),
        "grad_clip": float(args.grad_clip),
        "ema_decay": float(args.ema_decay),
        "self_ratio": float(args.self_ratio),
        "reader_context_layers": int(args.reader_context_layers),
        "adapter_layers": int(args.adapter_layers),
        "adapter_hidden_dim": int(policy.adapter_hidden_dim),
        "adapter_ffn_dim": int(policy.adapter_ffn_dim),
        "dropout": float(args.dropout),
        "seed": int(args.seed),
        "trainable_params": int(n_trainable),
        "parameter_summary": param_summary,
    }
    atomic_write_json(config, out_dir / "config.json")

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (not args.no_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )

    best_mse = float("inf")
    best_epoch = 0
    history: List[Dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        policy.train()
        ep_loss = 0.0
        ep_act = 0.0
        ep_aln = 0.0
        ep_cos = 0.0
        ep_steps = 0

        for batch in bank.iter_train_batches(
            epoch,
            args.batch_size,
            include_query_clip=policy.use_align_loss,
            drop_last=True,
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
                out = policy.compute_loss(
                    h_q=batch["h_q"],
                    h_mem=batch["h_mem"],
                    b_mem=batch["b_mem"],
                    mem_pad_mask=batch["mem_pad_mask"],
                    actions_10d=batch["actions_10d"],
                    z_self=z_self,
                )
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            ema.step(trainable_params)

            global_step += 1
            ep_steps += 1
            ep_loss += float(loss.item())
            ep_act += float(out["action_loss"].item())
            ep_aln += float(out["align_loss"].item())
            ep_cos += float(out["align_cos_sim"].item())

            if ep_steps % args.log_every == 0 or ep_steps == steps_per_epoch:
                print(
                    f"[E20:{args.model_key}/{args.train_mode} ep {epoch}/{args.epochs} "
                    f"step {ep_steps}/{steps_per_epoch}] "
                    f"loss={ep_loss/ep_steps:.5f} act={ep_act/ep_steps:.5f} "
                    f"aln={ep_aln/ep_steps:.4f} cos={ep_cos/ep_steps:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_ep:.1f}s)",
                    flush=True,
                )

        train_sec = time.monotonic() - t_ep

        # Evaluate EMA weights on unified offline validation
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
                train_mode=args.train_mode,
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
                train_mode=args.train_mode,
                policy=policy,
                epoch=epoch,
                global_step=global_step,
                config=config,
                latent_stats=bank.latent_stats,
                val_metrics=val_metrics,
            )

        # Restore non-EMA weights to continue training
        for p, b in zip(trainable_params, backup):
            p.data.copy_(b)

        rec = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "train_loss": ep_loss / max(ep_steps, 1),
            "train_action_loss": ep_act / max(ep_steps, 1),
            "train_align_loss": ep_aln / max(ep_steps, 1),
            "train_align_cos": ep_cos / max(ep_steps, 1),
            "train_sec": round(train_sec, 1),
            "val_sec": round(val_sec, 1),
            "is_best": bool(is_best),
            "val": val_metrics,
        }
        history.append(rec)
        atomic_write_json(
            {
                "model_key": args.model_key,
                "train_mode": args.train_mode,
                "best_epoch": best_epoch,
                "best_val_cross_ddim_mse10": best_mse,
                "latent_stats": bank.latent_stats,
                "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                "history": history,
            },
            out_dir / "metrics.json",
        )
        print(
            f"[E20 Val:{args.model_key}/{args.train_mode} ep {epoch}] "
            f"cross_mse10={cross_mse:.5f} (no_adp={val_metrics['ddim']['cross_no_adapter']['action10_mse']:.5f}, "
            f"self={val_metrics['ddim']['self']['action10_mse']:.5f}, "
            f"wrong={val_metrics['ddim']['wrong_demo']['action10_mse']:.5f} [{val_metrics['wrong_demo_ratio']:.2f}x], "
            f"nodemo={val_metrics['ddim']['no_demo']['action10_mse']:.5f} [{val_metrics['no_demo_ratio']:.2f}x]) "
            f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
            f"aln_cos={val_metrics['losses']['align_cos_sim']:.4f} "
            f"max_w={val_metrics['losses']['max_w']:.3f} Hn={val_metrics['losses']['norm_entropy']:.3f} "
            f"{'*BEST*' if is_best else ''} (train {train_sec:.0f}s, val {val_sec:.0f}s)",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-key", type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    p.add_argument(
        "--train-mode",
        type=str,
        default="joint_action_align",
        choices=("joint_action_align", "joint_action_only", "frozen_align_only", "frozen_action_align"),
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--lambda-align", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--val-batch-size", type=int, default=256)
    p.add_argument("--val-ddim-samples", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--cosine-to-zero", action="store_true")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--warmup-proportion", type=float, default=None)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--bpp-wd-groups", action="store_true")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--self-ratio", type=float, default=0.025)
    p.add_argument("--reader-context-layers", type=int, default=2)
    p.add_argument("--adapter-layers", type=int, default=3)
    p.add_argument("--adapter-hidden-dim", type=int, default=768)
    p.add_argument("--adapter-ffn-dim", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-seed", type=int, default=12345)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--max-steps-per-epoch", type=int, default=None)
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
