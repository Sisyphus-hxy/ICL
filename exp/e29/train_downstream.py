"""E29 Downstream Validation — Unmodified Existing E21/E24 `X_Res_Vis` Policy Trainer (5% S5 Action Labels).

Strictly isolates the effect of the upstream frozen Behavior Encoder (`A_base`, `B_reuse`,
`C_compat`, `D_joint`) on downstream robot learning:
  - ZERO modifications to the E21/E24 `X_Res_Vis` Policy architecture (156,095,370 trainable params).
  - NO E26/E27 Reranker.
  - NO E28 Independent Memory Adapter.
  - Strictly frozen `LocalBehaviorEncoder` (`requires_grad=False`, verified by assert).
  - Action supervision strictly 5% (`S5` = 700 eps, `68,648` starts); ZERO `U95` GT actions.
  - Unified donor table (`s5_oracle_task_k8.pt`, bit-identical donor IDs & RNG schedule across A/B/C/D).
  - Unified optimization budget (`32,178` steps, bs=256, AdamW lr=1.5e-4->1e-5, warmup=500, EMA=0.999,
    `val_every_steps=2681`, `best.pt` selected strictly on held-out Val `cross_mse10`).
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
from e9.stage1_local_model import LocalBehaviorEncoder
from e20.encoders import _extract_local_encoder_sd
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
    FIXED_TOTAL_STEPS,
    VAL_EVERY_STEPS,
)
from e22.train import _save_e22_checkpoint
from e24 import ACTION_BUDGET_PCT, E24_TABLES_DIR
from e24.data import E24PhaseATransferBank

from . import (
    CELL_SPECS,
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    NUM_BEHAVIOR_TOKENS,
    NUM_HEADS,
    downstream_policy_dir,
    encoder_run_dir,
)


def load_frozen_e29_local_encoder(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> LocalBehaviorEncoder:
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"E29 encoder checkpoint not found: {p}")
    enc = LocalBehaviorEncoder(
        embed_dim=EMBED_DIM,
        num_layers=6,
        num_heads=NUM_HEADS,
        ffn_dim=4 * EMBED_DIM,
        max_window_len=LOCAL_WINDOW_LEN,
        num_cameras=2,
        num_behavior_tokens=NUM_BEHAVIOR_TOKENS,
        dropout=0.1,
    )
    pl = torch.load(p, map_location="cpu", weights_only=False)
    sd = _extract_local_encoder_sd(pl)
    enc.load_state_dict(sd, strict=True)
    for par in enc.parameters():
        par.requires_grad_(False)
    enc.eval()
    return enc.to(torch.device(device))


def run_e29_downstream_training(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cell = CELL_SPECS[args.cell]
    enc_ckpt = (
        Path(args.encoder_ckpt)
        if args.encoder_ckpt is not None
        else (encoder_run_dir(cell.key, args.encoder_seed, pilot=False) / "last_ema.pt")
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else downstream_policy_dir(cell.key, args.policy_seed, pool_tag=args.pool_tag)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[E29 Downstream] Skipping completed run in {out_dir}", flush=True)
        return out_dir / "best.pt"

    donor_table_path = (
        Path(args.donor_table)
        if args.donor_table is not None
        else (E24_TABLES_DIR / "s5_oracle_task_k8.pt")
    )
    arch_key = "X_Res_Vis"
    arch_spec = ARCH_REGISTRY[arch_key]
    method_key = f"e29_{cell.key}_es{args.encoder_seed}"

    seed_everything(args.policy_seed)
    t_start = time.monotonic()
    print(
        f"[E29 Downstream] cell={cell.key} enc_seed={args.encoder_seed} pol_seed={args.policy_seed} "
        f"table={donor_table_path.name} steps={args.total_steps} dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
    )

    encoder = load_frozen_e29_local_encoder(enc_ckpt, device=device)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0, "Encoder must be strictly frozen!"

    bank = E24PhaseATransferBank(
        encoder=encoder,
        method_key=method_key,
        donor_table_path=donor_table_path,
        allow_diagnostic_oracle=True,
        device=device,
        self_ratio=args.self_ratio,
        seed=args.policy_seed,
        use_bf16=not args.no_bf16,
        cache_train_z_self=True,
    )

    seed_everything(args.policy_seed + 100)
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=float(arch_spec.default_lambda_align),
        dropout=args.dropout,
    ).to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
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
        "experiment": "e29_downstream_policy_validation",
        "cell_key": cell.key,
        "cell_label": cell.short_label,
        "use_reuse": cell.use_reuse,
        "use_compat": cell.use_compat,
        "method_key": method_key,
        "arch_key": arch_key,
        "encoder_ckpt": str(enc_ckpt.resolve()),
        "encoder_seed": int(args.encoder_seed),
        "policy_seed": int(args.policy_seed),
        "pool_tag": args.pool_tag,
        "donor_table": str(donor_table_path),
        "uses_u95_actions": False,
        "action_budget_pct": ACTION_BUDGET_PCT,
        "num_train_episodes_s5": len(bank.kept_train_episode_ids),
        "num_train_starts_effective": int(bank.num_train_samples()),
        "lambda_align": float(policy.lambda_align),
        "total_steps": total_steps,
        "val_every_steps": int(args.val_every_steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(warmup_steps),
        "dropout": float(args.dropout),
        "trainable_params": sum(p.numel() for p in trainable_params),
        "encoder_trainable_params": 0,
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
            out = policy.compute_loss(
                h_q=batch["h_q"],
                h_mem=batch["h_mem"],
                b_mem=batch["b_mem"],
                mem_pad_mask=batch["mem_pad_mask"],
                actions_10d=batch["actions_10d"],
                z_self=batch.get("z_self", None),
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

            history.append({
                "eval_idx": eval_idx,
                "global_step": global_step,
                "pass_idx": pass_idx,
                "train_loss": win_loss / max(win_steps, 1),
                "train_action_loss": win_act / max(win_steps, 1),
                "train_align_loss": win_aln / max(win_steps, 1),
                "train_align_cos": win_cos / max(win_steps, 1),
                "is_best": bool(is_best),
                "val": val_metrics,
            })
            atomic_write_json(
                {
                    "config": config,
                    "best_eval_idx": best_eval_idx,
                    "best_step": best_step,
                    "best_val_cross_ddim_mse10": best_mse,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E29 Pol:{cell.key}/es{args.encoder_seed}/ps{args.policy_seed} step {global_step}] "
                f"cross_mse10={cross_mse:.5f} (wrong={val_metrics['wrong_demo_ratio']:.2f}x, "
                f"nodemo={val_metrics['no_demo_ratio']:.2f}x) grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"{'*BEST*' if is_best else ''} ({train_sec:.0f}s+{val_sec:.0f}s)",
                flush=True,
            )
            win_loss = win_act = win_aln = win_cos = 0.0
            win_steps = 0
            t_win = time.monotonic()

    return out_dir / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell", type=str, required=True, choices=list(CELL_SPECS.keys()))
    p.add_argument("--encoder-seed", type=int, default=42)
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--donor-table", type=Path, default=None)
    p.add_argument("--pool-tag", type=str, default="s5")
    p.add_argument("--output-dir", type=Path, default=None)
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
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e29_downstream_training(parse_args())
