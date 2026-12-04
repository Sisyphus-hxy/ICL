"""Unified E30 Downstream Policy Trainer (`X_Res_Vis`, 156.1M params, trained from scratch).

Trains completely independent downstream policies for Benchmark A (`combination`) and
Benchmark B (`rlbench`) on top of strictly frozen E29 `A_base` vs `B_reuse` encoders:
  - ZERO BPP Chain / Combination policy weights loaded (pure random initialization).
  - ZERO Reranker (E26/E27) or Memory Adapter (E28).
  - ZERO encoder modifications or fine-tuning (`requires_grad=False`, verified by assert).
  - Strictly 5% stratified action-labeled training episodes (`S5`).
  - Bit-identical policy architecture, init RNG, batch ordering, donor schedule, and
    optimization budget for `A_base` vs `B_reuse` under each paired `(encoder_seed, policy_seed)`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
)
from e22.train import _save_e22_checkpoint
from e29.train_downstream import load_frozen_e29_local_encoder

from . import (
    CELLS,
    combo_policy_dir,
    e29_encoder_ckpt,
    rlbench_policy_dir,
)
from .bank import E30TransferBank


def default_steps_for_benchmark(benchmark: str) -> tuple[int, int]:
    """Return `(total_steps, val_every_steps)` calibrated to each benchmark's S5 start count."""
    if benchmark == "combination":
        # 369 S5 eps (~58k starts -> ~226 batches/pass -> 20,000 steps ~ 88 passes, peak ~16-20k)
        return 20000, 2000
    if benchmark == "rlbench":
        # 90 S5 eps (~16.5k starts -> ~64 batches/pass -> 12,000 steps ~ 187 passes, peak ~6-10k)
        return 12000, 1500
    raise ValueError(f"Unknown benchmark={benchmark!r}")


def train_e30_downstream(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cell = str(args.cell)
    enc_seed = int(args.encoder_seed)
    pol_seed = int(args.policy_seed)
    benchmark = str(args.benchmark)

    enc_ckpt = e29_encoder_ckpt(cell, enc_seed)
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif benchmark == "combination":
        out_dir = combo_policy_dir(cell, pol_seed)
    else:
        out_dir = rlbench_policy_dir(cell, pol_seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
        print(f"[E30 Train] Skipping completed run in {out_dir}", flush=True)
        return out_dir / "best.pt"

    def_total, def_val_every = default_steps_for_benchmark(benchmark)
    total_steps = int(args.total_steps) if args.total_steps is not None else def_total
    val_every = int(args.val_every_steps) if args.val_every_steps is not None else def_val_every

    arch_key = "X_Res_Vis"
    arch_spec = ARCH_REGISTRY[arch_key]
    method_key = f"e30_{benchmark}_{cell}_es{enc_seed}"

    seed_everything(pol_seed)
    t_start = time.monotonic()
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"[E30 Train] bench={benchmark} cell={cell} enc_seed={enc_seed} pol_seed={pol_seed} "
        f"steps={total_steps} val_every={val_every} bs={args.batch_size} dev={dev_name}",
        flush=True,
    )

    encoder = load_frozen_e29_local_encoder(enc_ckpt, device=device)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0, "Encoder MUST be frozen!"

    train_tasks_allow = args.train_tasks if args.train_tasks else None
    val_tasks_allow = args.val_tasks if args.val_tasks else None

    bank = E30TransferBank(
        benchmark=benchmark,
        encoder=encoder,
        device=device,
        self_ratio=args.self_ratio,
        seed=pol_seed,
        use_bf16=not args.no_bf16,
        cache_train_z_self=True,
        train_tasks_allowlist=train_tasks_allow,
        val_tasks_allowlist=val_tasks_allow,
        val_fold=args.val_fold,
    )

    # Pure random init from scratch (ZERO BPP Chain / Combination policy weights!)
    seed_everything(pol_seed + 100)
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=float(arch_spec.default_lambda_align),
        dropout=args.dropout,
    ).to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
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
        "experiment": "e30_cross_benchmark_transfer",
        "benchmark": benchmark,
        "cell_key": cell,
        "use_reuse": cell == "B_reuse",
        "use_compat": False,
        "method_key": method_key,
        "arch_key": arch_key,
        "encoder_ckpt": str(enc_ckpt.resolve()),
        "encoder_seed": enc_seed,
        "policy_seed": pol_seed,
        "uses_bpp_policy_weights": False,
        "uses_reranker": False,
        "uses_memory_adapter": False,
        "uses_u95_actions": False,
        "num_train_episodes_s5": len(bank.kept_train_episode_ids),
        "num_train_starts_effective": int(bank.num_train_samples()),
        "num_val_starts": int(bank.num_val_cross_samples()),
        "val_fold": args.val_fold,
        "train_tasks_allowlist": list(train_tasks_allow) if train_tasks_allow else None,
        "val_tasks_allowlist": list(val_tasks_allow) if val_tasks_allow else None,
        "lambda_align": float(policy.lambda_align),
        "total_steps": total_steps,
        "val_every_steps": val_every,
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(warmup_steps),
        "dropout": float(args.dropout),
        "trainable_params": sum(p.numel() for p in trainable_params),
        "encoder_trainable_params": 0,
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

    acc_loss = 0.0
    acc_act = 0.0
    acc_aln = 0.0
    acc_cos = 0.0
    acc_n = 0

    policy.train()
    for global_step, pass_idx, batch in bank.iter_fixed_step_batches(
        total_steps, args.batch_size, include_query_clip=False
    ):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy.compute_loss(
                h_q=batch["h_q"],
                h_mem=batch["h_mem"],
                b_mem=batch["b_mem"],
                mem_pad_mask=batch["mem_pad_mask"],
                actions_10d=batch["actions_10d"],
                z_self=batch.get("z_self"),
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
        acc_aln += float(out["align_loss"].item())
        acc_cos += float(out["align_cos_sim"].item())
        acc_n += 1

        if (global_step % val_every == 0) or (global_step == total_steps):
            eval_idx += 1
            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)
            val_metrics = evaluate_offline_validation(
                policy,
                encoder,
                bank,
                batch_size=args.batch_size,
                ddim_max_samples=args.val_ddim_samples,
                val_seed=12345,
                use_bf16=use_bf16,
            )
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

            tr_loss = acc_loss / max(acc_n, 1)
            tr_act = acc_act / max(acc_n, 1)
            tr_aln = acc_aln / max(acc_n, 1)
            tr_cos = acc_cos / max(acc_n, 1)
            acc_loss = acc_act = acc_aln = acc_cos = 0.0
            acc_n = 0

            row = {
                "eval_idx": eval_idx,
                "global_step": global_step,
                "pass_idx": pass_idx,
                "elapsed_sec": round(time.monotonic() - t_start, 1),
                "train_loss": tr_loss,
                "train_action_loss": tr_act,
                "train_align_loss": tr_aln,
                "train_align_cos": tr_cos,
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
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E30 {benchmark}/{cell}/s{pol_seed}] step={global_step}/{total_steps} "
                f"tr_act={tr_act:.4f} val_cross_mse10={cur_mse:.5f} "
                f"wrong_r={val_metrics['wrong_demo_ratio']:.3f} "
                f"nodemo_r={val_metrics['no_demo_ratio']:.3f} "
                f"best={best_val_mse:.5f}@{best_step} ({time.monotonic()-t_start:.0f}s)",
                flush=True,
            )

    print(
        f"[E30 Train DONE] {benchmark}/{cell}/s{pol_seed} best_val_mse10={best_val_mse:.5f} "
        f"@step={best_step} in {time.monotonic()-t_start:.1f}s",
        flush=True,
    )
    return out_dir / "best.pt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "rlbench"))
    p.add_argument("--cell", type=str, required=True, choices=list(CELLS))
    p.add_argument("--encoder-seed", type=int, default=42)
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--beta1", type=float, default=DEFAULT_BETA1)
    p.add_argument("--beta2", type=float, default=DEFAULT_BETA2)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--self-ratio", type=float, default=DEFAULT_SELF_RATIO)
    p.add_argument("--val-ddim-samples", type=int, default=1024)
    p.add_argument("--val-fold", type=str, default="val")
    p.add_argument("--train-tasks", nargs="*", default=None)
    p.add_argument("--val-tasks", nargs="*", default=None)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()
    train_e30_downstream(args)


if __name__ == "__main__":
    main()
