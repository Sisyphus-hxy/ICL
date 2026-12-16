#!/usr/bin/env python3
"""Train DINOv2-CLS (No-Patch) 1-Shot ICL Policy (`BPP_Scratch`, 154.3M) on 5% LIBERO-Gen.

100% aligned with CLIP 5% `BPP_Scratch` baselines:
  - Combination (`exp/e31` `C_e2e_scratch`, s42): 369 S5 eps, 20,000 steps, val_every=2,000
  - Chain       (`exp/e22` `bpp_scratch`,   s42): 700 S5 eps, 32,178 steps, val_every=2,681
  - Exact unmodified `E21Policy(arch_key="BPP_Scratch")` (`154,336,650` trainable params)
  - Exact `AdamW(lr=1.5e-4, betas=(0.9,0.95), wd=0.01)`, cosine -> `1e-5`, warmup `500`,
    `grad_clip=1.0`, `EMA=0.999`, `bs=256`, `bf16`, `dropout=0.1`, `self_ratio=0.025`, `seed=42`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel
from e5.train import atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e21.policy import build_e21_policy
from e21.train import evaluate_offline_validation
from e22.train import _save_e22_checkpoint

from exp_d.d0_1 import (
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    D01_CACHE_DIR,
    D01_OUTPUT_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_VAL_DDIM_SAMPLES,
    DEFAULT_VAL_SEED,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
)
from exp_d.d0_1.data_bank import D01DINOv2CLSBank


def train_d0_1_policy(args: argparse.Namespace) -> Path:
    benchmark = str(args.benchmark)
    seed = int(args.seed)
    total_steps = (
        int(args.total_steps)
        if args.total_steps is not None
        else (COMBO_TOTAL_STEPS if benchmark == "combination" else CHAIN_TOTAL_STEPS)
    )
    val_every = (
        int(args.val_every_steps)
        if args.val_every_steps is not None
        else (COMBO_VAL_EVERY if benchmark == "combination" else CHAIN_VAL_EVERY)
    )

    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else (D01_OUTPUT_DIR / "policies" / benchmark / f"seed{seed}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[D0_1 Train:{benchmark}] Skipping completed run in {out_dir}", flush=True)
        return out_dir / "best.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seed_everything(seed)
    t_start = time.monotonic()
    arch_key = "BPP_Scratch"
    method_key = f"d0_1_dinov2_cls_bpp_s5_{benchmark}_s{seed}"
    print(
        f"[D0_1 Train:{benchmark}] arch={arch_key} visual=DINOv2-reg-B/14-CLS(no-patch) "
        f"seed={seed} steps={total_steps} val_every={val_every} bs={args.batch_size} "
        f"lr={args.lr} dev={dev_name}",
        flush=True,
    )

    bank = D01DINOv2CLSBank(
        benchmark=benchmark,
        device=device,
        cache_root=args.cache_root,
        self_ratio=args.self_ratio,
        seed=seed,
    )

    # Exact same policy initialization seed offset (+100) as E21/E22/E31
    seed_everything(seed + 100)
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=0.0,
        dropout=args.dropout,
    ).to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    assert n_trainable == 154_336_650, f"Unexpected param count {n_trainable} != 154,336,650"

    warmup_steps = min(int(args.warmup_steps), max(1, total_steps // 10))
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
        "experiment": "d0_1_dinov2_cls_bpp_scratch_s5",
        "benchmark": benchmark,
        "visual_encoder": "dinov2-with-registers-base (CLS only, no patch)",
        "method_key": method_key,
        "arch_key": arch_key,
        "uses_behavior_encoder": False,
        "policy_seed": seed,
        "action_budget_pct": 5,
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts": int(bank.num_train_samples()),
        "num_val_episodes": len(bank.val_episode_ids),
        "num_val_starts": int(bank.num_val_cross_samples()),
        "lambda_align": 0.0,
        "total_steps": total_steps,
        "val_every_steps": val_every,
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
        "parameter_summary": policy.parameter_summary(),
        "cache_parity_gate": bank.cache_meta.get("parity_gate"),
        "device_name": dev_name,
    }
    atomic_write_json(config, out_dir / "config.json")

    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )

    history: List[Dict[str, Any]] = []
    best_val_mse = float("inf")
    best_step = 0
    best_eval_idx = 0
    best_val_snapshot: Dict[str, Any] = {}
    eval_idx = 0

    acc_loss = acc_act = 0.0
    acc_n = 0
    t_win = time.monotonic()

    policy.train()
    for global_step, pass_idx, batch in bank.iter_fixed_step_batches(
        total_steps=total_steps,
        batch_size=args.batch_size,
    ):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy.compute_loss(
                h_q=batch["h_q"],
                h_mem=batch["h_mem"],
                b_mem=None,
                mem_pad_mask=batch["mem_pad_mask"],
                actions_10d=batch["actions_10d"],
                z_self=None,
                compute_align_diag=False,
            )
            loss = out["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        scheduler.step()
        ema.step(trainable_params)

        acc_loss += float(loss.item())
        acc_act += float(out["action_loss"].item())
        acc_n += 1

        if (global_step % args.log_every == 0) and (global_step % val_every != 0) and (global_step != total_steps):
            dt = max(time.monotonic() - t_win, 1e-6)
            print(
                f"[D0_1:{benchmark}] step={global_step}/{total_steps} (pass {pass_idx}) "
                f"act_loss={acc_act/acc_n:.5f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"({acc_n/dt:.2f} it/s, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )

        if (global_step % val_every == 0) or (global_step == total_steps):
            eval_idx += 1
            train_sec = time.monotonic() - t_win
            it_per_sec = acc_n / max(train_sec, 1e-6)
            t_val = time.monotonic()

            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)
            val_metrics = evaluate_offline_validation(
                policy,
                None,
                bank,
                batch_size=args.batch_size,
                ddim_max_samples=args.val_ddim_samples,
                val_seed=args.val_seed,
                use_bf16=use_bf16,
            )
            val_sec = time.monotonic() - t_val
            cur_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
            is_best = cur_mse < best_val_mse
            if is_best:
                best_val_mse = cur_mse
                best_step = global_step
                best_eval_idx = eval_idx
                best_val_snapshot = val_metrics
                _save_e22_checkpoint(
                    out_dir / "best.pt",
                    method_key=method_key,
                    arch_key=arch_key,
                    action_budget_pct=5,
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
                    action_budget_pct=5,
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

            peak_vram_gib = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if device.type == "cuda"
                else 0.0
            )
            tr_loss = acc_loss / max(acc_n, 1)
            tr_act = acc_act / max(acc_n, 1)
            acc_loss = acc_act = 0.0
            acc_n = 0

            row = {
                "eval_idx": eval_idx,
                "global_step": global_step,
                "pass_idx": pass_idx,
                "elapsed_sec": round(time.monotonic() - t_start, 1),
                "train_sec": round(train_sec, 1),
                "val_sec": round(val_sec, 1),
                "it_per_sec": round(it_per_sec, 2),
                "peak_vram_gib": round(peak_vram_gib, 2),
                "train_loss": tr_loss,
                "train_action_loss": tr_act,
                "is_best": is_best,
                "val": val_metrics,
            }
            history.append(row)
            atomic_write_json(
                {
                    "config": config,
                    "best_step": best_step,
                    "best_eval_idx": best_eval_idx,
                    "best_val_cross_mse10": best_val_mse,
                    "best_val": best_val_snapshot,
                    "peak_vram_gib": round(peak_vram_gib, 2),
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[D0_1 Val:{benchmark}] step={global_step}/{total_steps} ({it_per_sec:.2f} it/s) "
                f"tr_act={tr_act:.5f} val_cross_mse10={cur_mse:.5f} "
                f"self={val_metrics['ddim']['self']['action10_mse']:.5f} "
                f"wrong_r={val_metrics['wrong_demo_ratio']:.3f}x "
                f"nodemo_r={val_metrics['no_demo_ratio']:.3f}x "
                f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"max_w={val_metrics['losses']['max_w']:.4f} "
                f"{'*BEST*' if is_best else ''} ({time.monotonic()-t_start:.0f}s, {peak_vram_gib:.1f} GiB)",
                flush=True,
            )
            t_win = time.monotonic()

    print(
        f"[D0_1 Train DONE:{benchmark}] best_val_cross_mse10={best_val_mse:.5f} "
        f"@step={best_step} in {time.monotonic()-t_start:.1f}s",
        flush=True,
    )
    return out_dir / "best.pt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--cache-root", type=Path, default=D01_CACHE_DIR)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--beta1", type=float, default=DEFAULT_BETA1)
    p.add_argument("--beta2", type=float, default=DEFAULT_BETA2)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--self-ratio", type=float, default=DEFAULT_SELF_RATIO)
    p.add_argument("--val-ddim-samples", type=int, default=DEFAULT_VAL_DDIM_SAMPLES)
    p.add_argument("--val-seed", type=int, default=DEFAULT_VAL_SEED)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()
    train_d0_1_policy(args)


if __name__ == "__main__":
    main()
