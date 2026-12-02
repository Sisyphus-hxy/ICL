"""E23 Phase 2: Low-Label (5%) Closed-Loop ICL Policy Trainer (Conditions B, C, D).

Strictly identical to E22 (`e22/train.py`) on EVERY training hyperparameter:
  - Architecture   : E21 `X_Res_Vis` (156.1M trainable params, `lambda_align=0.1`)
  - Frozen Encoder : `e19_g2` (Conditions B, C) or `g2_no_reuse` (Condition D)
  - Action Budget  : Strictly 5% (`S_5%` = 700 episodes, 68,648 query starts — IDENTICAL to Condition A!)
  - Donor Pool     : Full 13,995 video pool `V_100%` paired via ZERO-task-id retrieved donors
  - Optimization   : 32,178 steps, bs=256, AdamW lr=1.5e-4 -> 1e-5, warmup=500, EMA=0.999
  - Model Selection: Best held-out validation `cross_mse10` across 12 checkpoints (every 2,681 steps)
  - Seed           : Single seed=42 (matched to E22 Condition A)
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

from . import ACTION_BUDGET_PCT, DEFAULT_SEED, E23_POLICIES_DIR, E23_RETRIEVAL_DIR
from .data_phase2 import E23TransferBank

# Phase 2 condition registry (Condition A is reused directly from E22!)
PHASE2_CONDITIONS: Dict[str, Dict[str, Any]] = {
    "B_raw_g2_reuse_qk": {
        "display_name": "B: Full Pool + Raw G2 (Reuse Q/K)",
        "method_key": "e19_g2",
        "matcher_key": "raw_g2_reuse_qk",
    },
    "B_raw_g2_cosine": {
        "display_name": "B: Full Pool + Raw G2 (Latent Cosine)",
        "method_key": "e19_g2",
        "matcher_key": "raw_g2_cosine",
    },
    "C_full_anchor": {
        "display_name": "C: Full Pool + G2 Full Action-Anchored",
        "method_key": "e19_g2",
        "matcher_key": "full_anchor",
    },
    "D_noreuse_anchor": {
        "display_name": "D: Full Pool + G2-NoReuse Action-Anchored",
        "method_key": "g2_no_reuse",
        "matcher_key": "noreuse_anchor",
    },
}


def run_phase2_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = PHASE2_CONDITIONS[args.condition]
    method_key = str(cond["method_key"])
    matcher_key = str(cond["matcher_key"])
    spec = E22_METHODS[method_key]
    arch_key = spec.arch_key
    arch_spec = ARCH_REGISTRY[arch_key]

    donor_table_path = (
        Path(args.donor_table)
        if args.donor_table is not None
        else (E23_RETRIEVAL_DIR / f"s5_to_v100_{matcher_key}_s{args.seed}.pt")
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else (E23_POLICIES_DIR / args.condition / f"seed{args.seed}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[E23 Train] Skipping already completed run in {out_dir}", flush=True)
        return

    seed_everything(args.seed)
    resolved_lam = float(arch_spec.default_lambda_align)
    t_start = time.monotonic()

    print(
        f"[E23 Phase2 Train] cond={args.condition} ({cond['display_name']}) | "
        f"encoder={method_key} matcher={matcher_key} top_k={args.top_k_donors} "
        f"nomatch_gate={not args.no_nomatch_gate} seed={args.seed} steps={args.total_steps} "
        f"device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'})",
        flush=True,
    )

    encoder = load_e22_frozen_encoder(method_key, device=device)
    assert encoder is not None
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    bank = E23TransferBank(
        encoder=encoder,
        method_key=method_key,
        donor_table_path=donor_table_path,
        top_k_donors=args.top_k_donors,
        use_nomatch_gate=not args.no_nomatch_gate,
        device=device,
        self_ratio=args.self_ratio,
        seed=args.seed,
        use_bf16=not args.no_bf16,
        cache_train_z_self=True,
    )
    print(
        f"[E23 Phase2:{args.condition}] Bank ready in {time.monotonic()-t_start:.1f}s | "
        f"queries={len(bank.kept_train_episode_ids)} eps ({bank.num_train_samples():,} starts) | "
        f"donors={bank.donor_retrieval_stats}",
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
        "experiment": "e23_phase2_low_label_icl",
        "condition": args.condition,
        "condition_display_name": cond["display_name"],
        "method_key": method_key,
        "matcher_key": matcher_key,
        "arch_key": arch_key,
        "encoder_ckpt": spec.encoder_ckpt,
        "encoder_seed": spec.encoder_seed,
        "policy_seed": int(args.seed),
        "uses_task_id": False,
        "uses_u95_actions": False,
        "action_budget_pct": ACTION_BUDGET_PCT,
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts": int(bank.num_train_samples()),
        "donor_retrieval_stats": bank.donor_retrieval_stats,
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
                f"[E23:{args.condition}/s{args.seed} step {global_step}/{total_steps} (pass {pass_idx})] "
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
                    "condition": args.condition,
                    "method_key": method_key,
                    "matcher_key": matcher_key,
                    "arch_key": arch_key,
                    "action_budget_pct": ACTION_BUDGET_PCT,
                    "policy_seed": int(args.seed),
                    "best_eval_idx": best_eval_idx,
                    "best_step": best_step,
                    "best_val_cross_ddim_mse10": best_mse,
                    "donor_retrieval_stats": bank.donor_retrieval_stats,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E23 Val:{args.condition}/s{args.seed} step {global_step}] cross_mse10={cross_mse:.5f} "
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
    p.add_argument("--condition", type=str, required=True, choices=list(PHASE2_CONDITIONS.keys()))
    p.add_argument("--donor-table", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--top-k-donors", type=int, default=8)
    p.add_argument("--no-nomatch-gate", action="store_true")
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
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--val-seed", type=int, default=12345)
    p.add_argument("--log-every", type=int, default=1500)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_phase2_training(parse_args())
