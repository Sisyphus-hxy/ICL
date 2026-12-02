"""E22 Unified Downstream ICL Policy Trainer (Exp 1 & Exp 2).

Strict Fairness & Anti-Leakage Guarantees:
  - Frozen behavior encoders (`e19_g2`, `g2_no_reuse`, `g2_min_nocycle`, `a0_compact_lam`,
    `e16_d1_pure_lam`, `random_init`) all use the EXACT E21 `X_Res_Vis` architecture
    (156.1M trainable params, `lambda_align=0.1`).
  - `bpp_scratch` uses the EXACT E21 `BPP_Scratch` architecture (154.3M trainable params,
    end-to-end from scratch, `lambda_align=0.0`).
  - Fixed optimization budget (`total_steps=32,178`, `bs=256`, `AdamW lr=1.5e-4 -> 1e-5`,
    `warmup=500`, `EMA=0.999`) across EVERY action-label budget `5%, 10%, 25%, 50%, 100%`.
  - Clearly distinguishes `encoder_seed` vs `policy_seed` in config & checkpoints.
  - Selects `best.pt` strictly on held-out validation `cross_mse10` evaluated every 2,681 steps
    (12 checkpoints across 32,178 steps) to avoid penalizing low-budget runs with late overfitting.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e21 import ARCH_REGISTRY
from e21.policy import E21Policy, build_e21_policy
from e21.train import evaluate_offline_validation

from . import (
    ACTION_BUDGETS_PCT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_POLICY_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    E22_METHODS,
    FIXED_TOTAL_STEPS,
    VAL_EVERY_STEPS,
    policy_dir_for,
)
from .data import E22TransferBank
from .encoders import load_e22_frozen_encoder


def _save_e22_checkpoint(
    path: Path,
    *,
    method_key: str,
    arch_key: str,
    action_budget_pct: int,
    policy: E21Policy,
    eval_idx: int,
    global_step: int,
    pass_idx: int,
    config: Dict[str, Any],
    latent_stats: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload: Dict[str, Any] = {
        "stage": "e22_icl_policy",
        "method_key": method_key,
        "arch_key": arch_key,
        "model_key": method_key,
        "action_budget_pct": int(action_budget_pct),
        "epoch": int(eval_idx),
        "pass_idx": int(pass_idx),
        "global_step": int(global_step),
        "z_mean": policy.z_mean.detach().cpu(),
        "latent_std_s_c": float(policy.latent_std_s_c.item()),
        "action_normalizer": {
            "scale": policy.action_normalizer.scale.detach().cpu(),
            "offset": policy.action_normalizer.offset.detach().cpu(),
        },
        "reader": {k: v.detach().cpu() for k, v in policy.reader.state_dict().items()},
        "spatial_adapter": (
            {k: v.detach().cpu() for k, v in policy.spatial_adapter.state_dict().items()}
            if policy.spatial_adapter is not None
            else None
        ),
        "visual_skip_cond": (
            {k: v.detach().cpu() for k, v in policy.visual_skip_cond.state_dict().items()}
            if policy.visual_skip_cond is not None
            else None
        ),
        "action_decoder": {
            k: v.detach().cpu() for k, v in policy.action_decoder.state_dict().items()
        },
        "config": config,
        "latent_stats": latent_stats,
        "val_metrics": val_metrics,
    }
    atomic_torch_save(payload, path)


def run_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = E22_METHODS[args.method_key]
    arch_key = spec.arch_key
    arch_spec = ARCH_REGISTRY[arch_key]

    out_dir = Path(args.output_dir) if args.output_dir is not None else policy_dir_for(
        args.method_key, args.action_budget_pct, args.seed
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[E22 Train] Skipping already completed run in {out_dir}", flush=True)
        return

    seed_everything(args.seed)
    resolved_lam = (
        float(arch_spec.default_lambda_align)
        if args.lambda_align is None
        else float(args.lambda_align)
    )
    if arch_spec.adapter_type == "none" or not arch_spec.uses_behavior_encoder:
        resolved_lam = 0.0

    t_start = time.monotonic()
    print(
        f"[E22 Train] method={args.method_key} ({spec.display_name}) arch={arch_key} "
        f"pct={args.action_budget_pct}% policy_seed={args.seed} enc_seed={spec.encoder_seed} "
        f"lam={resolved_lam} total_steps={args.total_steps} bs={args.batch_size} lr={args.lr} "
        f"device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})",
        flush=True,
    )

    encoder = load_e22_frozen_encoder(args.method_key, device=device)
    if encoder is not None:
        enc_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        if enc_trainable != 0:
            raise RuntimeError(f"Encoder must be strictly frozen, got {enc_trainable} trainable params")

    need_z_self_cache = (
        (resolved_lam > 0.0)
        and arch_spec.uses_behavior_encoder
        and (encoder is not None)
        and (not args.no_z_self_cache)
    )
    bank = E22TransferBank(
        encoder=encoder,
        method_key=args.method_key,
        action_budget_pct=args.action_budget_pct,
        device=device,
        self_ratio=args.self_ratio,
        seed=args.seed,
        use_bf16=not args.no_bf16,
        cache_train_z_self=need_z_self_cache,
    )
    print(
        f"[E22 Train:{args.method_key}/pct{args.action_budget_pct:03d}/s{args.seed}] "
        f"Bank ready in {time.monotonic()-t_start:.1f}s | "
        f"kept_eps={len(bank.kept_train_episode_ids):,} train_starts={bank.num_train_samples():,} "
        f"val_cross={bank.num_val_cross_samples():,} | s_c={bank.latent_std_s_c:.5f} "
        f"z_self_cached={bank.train_z_self is not None}",
        flush=True,
    )

    # Identical policy init seed offset as E21
    seed_everything(args.seed + 100)
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=resolved_lam,
        dropout=args.dropout,
    ).to(device)

    param_summary = policy.parameter_summary()
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    total_steps = int(args.total_steps)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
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
        "method_key": args.method_key,
        "method_display_name": spec.display_name,
        "arch_key": arch_key,
        "encoder_ckpt": spec.encoder_ckpt,
        "encoder_seed": spec.encoder_seed,
        "policy_seed": int(args.seed),
        "uses_behavior_encoder": bool(arch_spec.uses_behavior_encoder),
        "action_budget_pct": int(args.action_budget_pct),
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts": int(bank.num_train_samples()),
        "lambda_align": float(policy.lambda_align),
        "total_steps": int(total_steps),
        "val_every_steps": int(args.val_every_steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(warmup_steps),
        "betas": [float(args.beta1), float(args.beta2)],
        "weight_decay": float(args.weight_decay),
        "grad_clip": float(args.grad_clip),
        "ema_decay": float(args.ema_decay),
        "self_ratio": float(args.self_ratio),
        "dropout": float(args.dropout),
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
    best_step = 0
    best_eval_idx = 0
    eval_idx = 0
    history: List[Dict[str, Any]] = []

    win_loss = win_act = win_aln = win_cos = 0.0
    win_steps = 0
    t_win = time.monotonic()

    policy.train()
    for global_step, pass_idx, batch in bank.iter_fixed_step_batches(
        total_steps=total_steps,
        batch_size=args.batch_size,
        include_query_clip=policy.use_align_loss,
    ):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            if policy.use_align_loss:
                if "z_self" in batch:
                    z_self = batch["z_self"]
                else:
                    assert encoder is not None
                    with torch.no_grad():
                        z_self = encoder(
                            batch["clip_rgb_q"], clip_pad_mask=batch["clip_pad_mask_q"]
                        )
            else:
                z_self = None

            out = policy.compute_loss(
                h_q=batch["h_q"],
                h_mem=batch["h_mem"],
                b_mem=batch["b_mem"] if policy.uses_behavior_encoder else None,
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

        win_steps += 1
        win_loss += float(loss.item())
        win_act += float(out["action_loss"].item())
        win_aln += float(out["align_loss"].item())
        win_cos += float(out["align_cos_sim"].item())

        if global_step % args.log_every == 0 or global_step == total_steps:
            print(
                f"[E22:{args.method_key}/pct{args.action_budget_pct:03d}/s{args.seed} "
                f"step {global_step}/{total_steps} (pass {pass_idx})] "
                f"loss={win_loss/win_steps:.5f} act={win_act/win_steps:.5f} "
                f"aln={win_aln/win_steps:.4f} cos={win_cos/win_steps:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} ({time.monotonic()-t_win:.1f}s)",
                flush=True,
            )

        need_val = (global_step % args.val_every_steps == 0) or (global_step == total_steps)
        if need_val:
            eval_idx += 1
            train_sec = time.monotonic() - t_win
            t_val = time.monotonic()

            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)
            val_metrics = evaluate_offline_validation(
                policy,
                encoder if policy.uses_behavior_encoder else None,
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
                best_step = global_step
                best_eval_idx = eval_idx
                _save_e22_checkpoint(
                    out_dir / "best.pt",
                    method_key=args.method_key,
                    arch_key=arch_key,
                    action_budget_pct=args.action_budget_pct,
                    policy=policy,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    latent_stats=bank.latent_stats,
                    val_metrics=val_metrics,
                )
            if global_step == total_steps:
                _save_e22_checkpoint(
                    out_dir / "last_ema.pt",
                    method_key=args.method_key,
                    arch_key=arch_key,
                    action_budget_pct=args.action_budget_pct,
                    policy=policy,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    latent_stats=bank.latent_stats,
                    val_metrics=val_metrics,
                )
            for p, b in zip(trainable_params, backup):
                p.data.copy_(b)
            policy.train()

            rec = {
                "eval_idx": int(eval_idx),
                "epoch": int(eval_idx),
                "global_step": int(global_step),
                "pass_idx": int(pass_idx),
                "train_loss": win_loss / max(win_steps, 1),
                "train_action_loss": win_act / max(win_steps, 1),
                "train_align_loss": win_aln / max(win_steps, 1),
                "train_align_cos": win_cos / max(win_steps, 1),
                "train_sec": round(train_sec, 1),
                "val_sec": round(val_sec, 1),
                "is_best": bool(is_best),
                "val": val_metrics,
            }
            history.append(rec)
            atomic_write_json(
                {
                    "method_key": args.method_key,
                    "arch_key": arch_key,
                    "action_budget_pct": int(args.action_budget_pct),
                    "encoder_seed": spec.encoder_seed,
                    "policy_seed": int(args.seed),
                    "best_eval_idx": best_eval_idx,
                    "best_step": best_step,
                    "best_val_cross_ddim_mse10": best_mse,
                    "latent_stats": bank.latent_stats,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E22 Val:{args.method_key}/pct{args.action_budget_pct:03d}/s{args.seed} "
                f"step {global_step}] cross_mse10={cross_mse:.5f} "
                f"(self={val_metrics['ddim']['self']['action10_mse']:.5f}, "
                f"wrong={val_metrics['ddim']['wrong_demo']['action10_mse']:.5f} [{val_metrics['wrong_demo_ratio']:.2f}x], "
                f"nodemo={val_metrics['ddim']['no_demo']['action10_mse']:.5f} [{val_metrics['no_demo_ratio']:.2f}x]) "
                f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"aln_cos={val_metrics['losses']['align_cos_sim']:.4f} "
                f"{'*BEST*' if is_best else ''} (train {train_sec:.0f}s, val {val_sec:.0f}s)",
                flush=True,
            )
            win_loss = win_act = win_aln = win_cos = 0.0
            win_steps = 0
            t_win = time.monotonic()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method-key", type=str, required=True, choices=list(E22_METHODS.keys()))
    p.add_argument("--action-budget-pct", type=int, required=True, choices=list(ACTION_BUDGETS_PCT))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--lambda-align", type=float, default=None)
    p.add_argument("--total-steps", type=int, default=FIXED_TOTAL_STEPS)
    p.add_argument("--val-every-steps", type=int, default=VAL_EVERY_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--val-batch-size", type=int, default=256)
    p.add_argument("--val-ddim-samples", type=int, default=1024)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--beta1", type=float, default=DEFAULT_BETA1)
    p.add_argument("--beta2", type=float, default=DEFAULT_BETA2)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--self-ratio", type=float, default=DEFAULT_SELF_RATIO)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--seed", type=int, default=DEFAULT_POLICY_SEED)
    p.add_argument("--val-seed", type=int, default=12345)
    p.add_argument("--log-every", type=int, default=1500)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-z-self-cache", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
