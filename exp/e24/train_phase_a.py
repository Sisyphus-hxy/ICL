"""E24 Phase A Controlled Policy Trainer (2x2 Causal Factorial + Matched-U Controls).

Holds EVERY downstream architectural, optimization, validation, and data-budget detail
BIT-IDENTICAL across all conditions:
  - Policy: E21 `X_Res_Vis` (156,095,370 trainable params, `lambda_align=0.1`).
  - Frozen Encoder: E22 `g2_no_reuse` or `e19_g2` (0 trainable params, verified by assert).
  - Action Labels: strictly the 700 S_5% training queries (68,648 starts); ZERO U_95% actions.
  - Optimization: 32,178 steps, bs=256, AdamW(lr=1.5e-4->1e-5, warmup=500, betas=(0.9,0.95),
    wd=0.01, grad_clip=1.0, EMA=0.999, self_ratio=0.025, dropout=0.1).
  - Validation & Selection: unified held-out val fold (1,555 eps), evaluated every 2,681 steps;
    `best.pt` selected strictly by `val cross_mse10`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from e5.diffusion import EMAModel
from e5.train import atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e21 import ARCH_REGISTRY
from e21.policy import build_e21_policy
from e21.train import evaluate_offline_validation
from e22 import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SELF_RATIO,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    E22_METHODS,
    FIXED_TOTAL_STEPS,
    VAL_EVERY_STEPS,
)
from e22.encoders import load_e22_frozen_encoder
from e22.train import _save_e22_checkpoint

from . import (
    ACTION_BUDGET_PCT,
    DEFAULT_SEED,
    E24_TABLES_DIR,
    PHASE_A_CONDITIONS,
    phase_a_policy_dir,
)
from .data import E24PhaseATransferBank


def run_phase_a_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = PHASE_A_CONDITIONS[args.condition]
    method_key = cond.encoder_key
    spec = E22_METHODS[method_key]
    arch_key = spec.arch_key
    arch_spec = ARCH_REGISTRY[arch_key]

    donor_table_path = (
        Path(args.donor_table)
        if args.donor_table is not None
        else (E24_TABLES_DIR / cond.table_filename)
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else phase_a_policy_dir(args.condition, args.seed)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[E24 PhaseA] Skipping completed run in {out_dir}", flush=True)
        return

    seed_everything(args.seed)
    resolved_lam = float(arch_spec.default_lambda_align)
    t_start = time.monotonic()

    print(
        f"[E24 PhaseA] cond={cond.key} ({cond.display_name}) | "
        f"encoder={method_key} pool={cond.pool_key} seed={args.seed} steps={args.total_steps} "
        f"device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})",
        flush=True,
    )

    encoder = load_e22_frozen_encoder(method_key, device=device)
    assert encoder is not None
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0, "Encoder must be frozen!"

    bank = E24PhaseATransferBank(
        encoder=encoder,
        method_key=method_key,
        donor_table_path=donor_table_path,
        allow_diagnostic_oracle=bool(args.allow_diagnostic_oracle),
        device=device,
        self_ratio=args.self_ratio,
        seed=args.seed,
        use_bf16=not args.no_bf16,
        cache_train_z_self=True,
    )
    rep = bank.donor_audit_stats["repetition_stats"]
    print(
        f"[E24 PhaseA:{cond.key}/s{args.seed}] Bank ready in {time.monotonic() - t_start:.1f}s | "
        f"pool={bank.pool_name} K={bank.fixed_slot_k} u/Q={rep['unique_donors_per_query_mean']:.4f} "
        f"rep={rep['slot_repetition_rate_mean_pct']:.2f}% starts={bank.num_train_samples():,}",
        flush=True,
    )

    seed_everything(args.seed + 100)
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=resolved_lam,
        dropout=args.dropout,
    ).to(device)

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
        "experiment": "e24_phase_a_unlabeled_video_2x2",
        "condition": cond.key,
        "cell_label": cond.cell_label,
        "condition_display_name": cond.display_name,
        "encoder_label": cond.encoder_label,
        "pool_key": cond.pool_key,
        "pool_label": cond.pool_label,
        "is_primary_2x2": cond.is_primary_2x2,
        "method_key": method_key,
        "arch_key": arch_key,
        "encoder_ckpt": spec.encoder_ckpt,
        "encoder_seed": spec.encoder_seed,
        "policy_seed": int(args.seed),
        "uses_task_id": bool(bank.uses_task_id),
        "diagnostic_oracle": bool(bank.diagnostic_oracle),
        "uses_u95_actions": False,
        "action_budget_pct": ACTION_BUDGET_PCT,
        "num_train_episodes_s5": len(bank.kept_train_episode_ids),
        "num_train_starts_effective": int(bank.num_train_samples()),
        "donor_audit_stats": bank.donor_audit_stats,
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
            z_self = batch["z_self"] if "z_self" in batch else None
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

        win_steps += 1
        win_loss += float(loss.item())
        win_act += float(out["action_loss"].item())
        win_aln += float(out["align_loss"].item())
        win_cos += float(out["align_cos_sim"].item())

        if global_step % args.log_every == 0 or global_step == total_steps:
            print(
                f"[E24:{cond.cell_label}/{cond.key}/s{args.seed} step {global_step}/{total_steps} (pass {pass_idx})] "
                f"loss={win_loss / win_steps:.5f} act={win_act / win_steps:.5f} "
                f"aln={win_aln / win_steps:.4f} cos={win_cos / win_steps:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} ({time.monotonic() - t_win:.1f}s)",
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
                best_step = global_step
                best_eval_idx = eval_idx
                _save_e22_checkpoint(
                    out_dir / "best.pt",
                    method_key=method_key,
                    arch_key=arch_key,
                    action_budget_pct=ACTION_BUDGET_PCT,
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
                    method_key=method_key,
                    arch_key=arch_key,
                    action_budget_pct=ACTION_BUDGET_PCT,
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
                    "condition": cond.key,
                    "cell_label": cond.cell_label,
                    "method_key": method_key,
                    "arch_key": arch_key,
                    "pool_key": cond.pool_key,
                    "action_budget_pct": ACTION_BUDGET_PCT,
                    "policy_seed": int(args.seed),
                    "uses_task_id": bool(bank.uses_task_id),
                    "diagnostic_oracle": bool(bank.diagnostic_oracle),
                    "uses_u95_actions": False,
                    "best_eval_idx": best_eval_idx,
                    "best_step": best_step,
                    "best_val_cross_ddim_mse10": best_mse,
                    "donor_audit_stats": bank.donor_audit_stats,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E24 Val:{cond.cell_label}/{cond.key}/s{args.seed} step {global_step}] "
                f"cross_mse10={cross_mse:.5f} "
                f"(self={val_metrics['ddim']['self']['action10_mse']:.5f}, "
                f"wrong={val_metrics['ddim']['wrong_demo']['action10_mse']:.5f} [{val_metrics['wrong_demo_ratio']:.2f}x], "
                f"nodemo={val_metrics['ddim']['no_demo']['action10_mse']:.5f} [{val_metrics['no_demo_ratio']:.2f}x]) "
                f"grip={100 * val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"aln_cos={val_metrics['losses']['align_cos_sim']:.4f} "
                f"{'*BEST*' if is_best else ''} (train {train_sec:.0f}s, val {val_sec:.0f}s)",
                flush=True,
            )
            win_loss = win_act = win_aln = win_cos = 0.0
            win_steps = 0
            t_win = time.monotonic()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", type=str, required=True, choices=list(PHASE_A_CONDITIONS.keys()))
    p.add_argument("--donor-table", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--allow-diagnostic-oracle", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--total-steps", type=int, default=FIXED_TOTAL_STEPS)
    p.add_argument("--val-every-steps", type=int, default=VAL_EVERY_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--val-batch-size", type=int, default=256)
    p.add_argument("--val-ddim-samples", type=int, default=1024)
    p.add_argument("--val-seed", type=int, default=12345)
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
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_phase_a_training(parse_args())
