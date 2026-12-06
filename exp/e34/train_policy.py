"""E34 Unified 5% Downstream Policy Trainer (Chain, Combination, RLBench).

100% matched to E29 (`train_downstream.py`) for Goal Chain and E30 (`train_policy.py`)
for Spatial Combination & RLBench-18:
  - Unmodified `X_Res_Vis` (156.1M) for all frozen-encoder runs (E33 `B_mean` & E34 `E34_multi_B_mean`).
  - Matched `BPP_Scratch` (~154M, no frozen behavior encoder) for RLBench 5% Scratch Baseline.
  - Strictly frozen `LocalBehaviorEncoder` (`requires_grad=False`, verified by assert).
  - Strictly fixed 5% action supervision:
      * Chain: 700 eps (`S5`, `s5_oracle_task_k8.pt`, 32,178 steps, val_every=2,681)
      * Combination: 369 eps (`S5`, 20,000 steps, val_every=2,000)
      * RLBench-18: 90 eps (`S5`, 12,000 steps, val_every=1,500)
  - ZERO Reranker, ZERO Memory Adapter, ZERO new modules, ZERO policy architecture changes.
"""

from __future__ import annotations

import argparse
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
    FIXED_TOTAL_STEPS,
    VAL_EVERY_STEPS,
)
from e22.train import _save_e22_checkpoint
from e24 import ACTION_BUDGET_PCT, E24_TABLES_DIR
from e24.data import E24PhaseATransferBank
from e29.train_downstream import load_frozen_e29_local_encoder
from e30.bank import E30TransferBank


def default_schedule(benchmark: str) -> tuple[int, int]:
    if benchmark == "chain":
        return int(FIXED_TOTAL_STEPS), int(VAL_EVERY_STEPS)  # 32178, 2681
    if benchmark == "combination":
        return 20000, 2000
    if benchmark == "rlbench":
        return 12000, 1500
    raise ValueError(f"Unknown benchmark: {benchmark!r}")


class _DummyZeroEncoder(torch.nn.Module):
    """Zero-output dummy encoder used only when building E30TransferBank for BPP_Scratch
    (BPP_Scratch sets uses_behavior_encoder=False and never reads b_mem or z_self)."""

    def forward(self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return torch.zeros((clip_rgb.shape[0], 4, 768), device=clip_rgb.device, dtype=torch.float32)


def train_e34_policy(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    benchmark = str(args.benchmark)
    arch_key = str(args.arch_key)
    arch_spec = ARCH_REGISTRY[arch_key]
    uses_enc = bool(arch_spec.uses_behavior_encoder)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
        print(f"[E34 Policy] Skipping completed run: {out_dir}", flush=True)
        return out_dir / "best.pt"

    def_total, def_val_every = default_schedule(benchmark)
    total_steps = int(args.total_steps) if args.total_steps is not None else def_total
    val_every = int(args.val_every_steps) if args.val_every_steps is not None else def_val_every

    pol_seed = int(args.policy_seed)
    enc_seed = int(args.encoder_seed)
    run_tag = str(args.run_tag)
    method_key = f"e34_{benchmark}_{run_tag}_es{enc_seed}"

    seed_everything(pol_seed)
    t_start = time.monotonic()
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"[E34 Policy] bench={benchmark} tag={run_tag} arch={arch_key} "
        f"enc_seed={enc_seed} pol_seed={pol_seed} steps={total_steps} val_every={val_every} dev={dev_name}",
        flush=True,
    )

    enc_ckpt: Optional[Path] = Path(args.encoder_ckpt).resolve() if args.encoder_ckpt is not None else None
    if uses_enc:
        assert enc_ckpt is not None and enc_ckpt.is_file(), f"Missing encoder ckpt: {enc_ckpt}"
        encoder: Optional[torch.nn.Module] = load_frozen_e29_local_encoder(enc_ckpt, device=device)
        assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0, "Encoder MUST be frozen!"
        bank_encoder: torch.nn.Module = encoder
    else:
        encoder = None
        bank_encoder = _DummyZeroEncoder().to(device).eval()

    if benchmark == "chain":
        assert uses_enc, "Chain E34 runs use X_Res_Vis with frozen encoder"
        donor_table_path = E24_TABLES_DIR / "s5_oracle_task_k8.pt"
        bank: Any = E24PhaseATransferBank(
            encoder=bank_encoder,
            method_key=method_key,
            donor_table_path=donor_table_path,
            allow_diagnostic_oracle=True,
            device=device,
            self_ratio=args.self_ratio,
            seed=pol_seed,
            use_bf16=not args.no_bf16,
            cache_train_z_self=True,
        )
        include_q_clip_train = True
    else:
        train_tasks_allow = args.train_tasks if args.train_tasks else None
        val_tasks_allow = args.val_tasks if args.val_tasks else None
        bank = E30TransferBank(
            benchmark=benchmark,
            encoder=bank_encoder,
            device=device,
            self_ratio=args.self_ratio,
            seed=pol_seed,
            use_bf16=not args.no_bf16,
            cache_train_z_self=uses_enc,
            train_tasks_allowlist=train_tasks_allow,
            val_tasks_allowlist=val_tasks_allow,
            val_fold=args.val_fold,
        )
        include_q_clip_train = False

    # Bit-identical policy initialization RNG as E29/E30!
    seed_everything(pol_seed + 100)
    z_mean = bank.z_mean if uses_enc else torch.zeros(4, 768)
    latent_std = float(bank.latent_std_s_c) if uses_enc else 1.0
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=z_mean,
        latent_std_s_c=latent_std,
        action_normalizer=bank.action_normalizer,
        lambda_align=float(arch_spec.default_lambda_align),
        dropout=args.dropout,
    ).to(device)

    # RLBench has episodes up to 802 frames (51 stride-16 anchors vs default 50 in ReferenceReader).
    if arch_key == "BPP_Scratch" and hasattr(policy.reader, "reference_reader"):
        rr = policy.reader.reference_reader
        req_len = int(bank.mem_lengths_np.max())
        if req_len > rr.max_prompt_tokens:
            new_max = max(64, req_len)
            old_emb = rr.prompt_pos_emb.data
            new_emb = torch.empty((1, new_max, old_emb.shape[-1]), device=old_emb.device, dtype=old_emb.dtype)
            torch.nn.init.normal_(new_emb, mean=0.0, std=0.02)
            new_emb[:, : old_emb.shape[1], :] = old_emb
            rr.prompt_pos_emb = torch.nn.Parameter(new_emb)
            rr.max_prompt_tokens = int(new_max)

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
        "experiment": "e34_multi_dataset_policy_transfer",
        "benchmark": benchmark,
        "run_tag": run_tag,
        "method_key": method_key,
        "arch_key": arch_key,
        "uses_behavior_encoder": uses_enc,
        "encoder_ckpt": str(enc_ckpt) if enc_ckpt is not None else None,
        "encoder_seed": enc_seed,
        "policy_seed": pol_seed,
        "action_budget_pct": int(ACTION_BUDGET_PCT),
        "uses_u95_actions": False,
        "num_train_episodes_s5": len(bank.kept_train_episode_ids),
        "num_train_starts_effective": int(bank.num_train_samples()),
        "num_val_starts": int(bank.num_val_cross_samples()),
        "val_fold": str(args.val_fold),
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

    best_mse = float("inf")
    best_step = 0
    best_eval_idx = 0
    best_val_snapshot: Dict[str, Any] = {}
    eval_idx = 0
    history: List[Dict[str, Any]] = []
    win_loss = win_act = win_aln = win_cos = 0.0
    win_steps = 0
    t_win = time.monotonic()

    policy.train()
    for global_step, pass_idx, batch in bank.iter_fixed_step_batches(
        total_steps=total_steps,
        batch_size=args.batch_size,
        include_query_clip=(include_q_clip_train and policy.use_align_loss),
    ):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy.compute_loss(
                h_q=batch["h_q"],
                h_mem=batch["h_mem"],
                b_mem=batch["b_mem"] if uses_enc else None,
                mem_pad_mask=batch["mem_pad_mask"],
                actions_10d=batch["actions_10d"],
                z_self=batch.get("z_self", None) if uses_enc else None,
                compute_align_diag=False,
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

        need_val = (global_step % val_every == 0) or (global_step == total_steps)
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
                use_bf16=use_bf16,
            )
            val_sec = time.monotonic() - t_val
            cross_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
            is_best = cross_mse < best_mse
            if is_best:
                best_mse = cross_mse
                best_step = global_step
                best_eval_idx = eval_idx
                best_val_snapshot = val_metrics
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
                    "best_val_cross_mse10": best_mse,
                    "best_val_cross_ddim_mse10": best_mse,
                    "best_val": best_val_snapshot,
                    "total_elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E34 {benchmark}/{run_tag}/s{pol_seed} step {global_step}/{total_steps}] "
                f"cross_mse10={cross_mse:.5f} (wrong={val_metrics['wrong_demo_ratio']:.2f}x, "
                f"nodemo={val_metrics['no_demo_ratio']:.2f}x) grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"{'*BEST*' if is_best else ''} ({train_sec:.0f}s+{val_sec:.0f}s)",
                flush=True,
            )
            win_loss = win_act = win_aln = win_cos = 0.0
            win_steps = 0
            t_win = time.monotonic()

    print(
        f"[E34 Policy DONE] {benchmark}/{run_tag}/s{pol_seed} best_val_mse10={best_mse:.5f} "
        f"@step={best_step} in {time.monotonic()-t_start:.1f}s",
        flush=True,
    )
    return out_dir / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("chain", "combination", "rlbench"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--arch-key", type=str, default="X_Res_Vis")
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--encoder-seed", type=int, default=42)
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--val-batch-size", type=int, default=256)
    p.add_argument("--val-ddim-samples", type=int, default=1024)
    p.add_argument("--val-seed", type=int, default=12345)
    p.add_argument("--val-fold", type=str, default="val")
    p.add_argument("--train-tasks", nargs="*", default=None)
    p.add_argument("--val-tasks", nargs="*", default=None)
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
    train_e34_policy(parse_args())
