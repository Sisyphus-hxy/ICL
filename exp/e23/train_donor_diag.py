"""E23 Donor Pairing Quality Causal Diagnosis — Controlled Policy Trainer.

Holds EVERY training hyperparameter, frozen encoder (`e19_g2` G2 Full), policy architecture
(`X_Res_Vis`), action-label budget (`S_5%` = 700 episodes), optimization budget (`32,178`
steps), and held-out validation protocol (`1,555` episodes) BIT-IDENTICAL to E23 Phase 2
(`e23/train_phase2.py`), varying ONLY the training-time cross-demo donor map.

Strict Anti-Leakage Discipline:
  - Diagnostic Oracle tables (`O_proc_top8`, `O_task_top8`) are explicitly gated behind
    `--allow-diagnostic-oracle` and flagged in `config.json` & `metrics.json` so they can
    NEVER be mistaken for zero-task-id formal methods.
  - Zero U_95% actions are ever loaded or supervised.
  - Explicit `nomatch_policy` (`drop` vs `self_fallback`) is audited and logged to prevent
    silent self-demo inflation or sample-count confounds.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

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
from e22.data import E22TransferBank
from e22.encoders import load_e22_frozen_encoder
from e22.subsets import SUBSET_MANIFEST_PATH
from e22.train import _save_e22_checkpoint

from . import ACTION_BUDGET_PCT, DEFAULT_SEED
from .donor_diagnosis import (
    DIAG_CONDITIONS,
    E23_DIAG_POLICIES_DIR,
    E23_DIAG_TABLES_DIR,
)


class E23DonorDiagBank(E22TransferBank):
    """Controlled S_5% transfer bank loading a pre-audited diagnostic donor table."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        method_key: str,
        donor_table_path: Path,
        allow_diagnostic_oracle: bool = False,
        subset_manifest_path: Path = SUBSET_MANIFEST_PATH,
        device: torch.device = torch.device("cuda"),
        self_ratio: float = DEFAULT_SELF_RATIO,
        seed: int = DEFAULT_SEED,
        use_bf16: bool = True,
        cache_train_z_self: bool = True,
    ):
        super().__init__(
            encoder=encoder,
            method_key=method_key,
            action_budget_pct=ACTION_BUDGET_PCT,
            subset_manifest_path=subset_manifest_path,
            device=device,
            self_ratio=self_ratio,
            seed=seed,
            use_bf16=use_bf16,
            cache_train_z_self=cache_train_z_self,
        )
        self.donor_table_path = Path(donor_table_path)
        table = torch.load(self.donor_table_path, map_location="cpu", weights_only=False)

        if table.get("uses_u95_actions", True):
            raise PermissionError(f"ANTI-LEAKAGE VIOLATION: {donor_table_path} used U_95% actions!")

        is_oracle = bool(table.get("uses_task_id", False) or table.get("diagnostic_oracle", False))
        if is_oracle and not allow_diagnostic_oracle:
            raise PermissionError(
                f"Donor table {donor_table_path} is a DIAGNOSTIC ORACLE (uses_task_id=True). "
                f"Pass --allow-diagnostic-oracle explicitly for causal diagnosis runs only!"
            )

        q_eps = np.asarray(table["query_ep_ids"], dtype=np.int64)
        kept_set = set(int(x) for x in self.kept_train_episode_ids)
        if set(int(x) for x in q_eps.tolist()) != kept_set:
            raise RuntimeError("Donor table query episodes do not match S_5% kept episodes!")

        raw_donor_map: Dict[int, np.ndarray] = table["donor_map"]
        nomatch_policy = str(table.get("nomatch_policy", "drop"))
        if nomatch_policy not in ("drop", "self_fallback"):
            raise ValueError(f"Unknown nomatch_policy={nomatch_policy!r}")

        new_donors: Dict[int, np.ndarray] = {}
        for q_raw in q_eps:
            q = int(q_raw)
            donors = np.asarray(raw_donor_map.get(q, np.array([], dtype=np.int32)), dtype=np.int32)
            donors = donors[donors != q]
            if len(donors) == 0:
                continue
            for d_ep in donors:
                if self.episodes[int(d_ep)]["fold"] != "train":
                    raise RuntimeError(f"Non-train donor episode {int(d_ep)} leaked into donor table!")
            new_donors[q] = donors

        self.train_cross_donors = new_donors
        self.nomatch_policy = nomatch_policy
        self.uses_task_id = bool(table.get("uses_task_id", False))
        self.diagnostic_oracle = bool(table.get("diagnostic_oracle", False))
        self.table_audit_metrics = dict(table.get("audit_metrics", {}))

        # Apply explicit No-Match policy (drop unmatched queries cleanly so self_ratio stays exact!)
        self.num_train_starts_before_nomatch = int(len(self.train_episodes))
        if self.nomatch_policy == "drop":
            matched_set = set(new_donors.keys())
            keep_mask = np.array([int(ep) in matched_set for ep in self.train_episodes], dtype=bool)
            if not np.any(keep_mask):
                raise RuntimeError(f"No matched training starts remain after No-Match drop for {donor_table_path}!")
            if not bool(np.all(keep_mask)):
                self.train_episodes = self.train_episodes[keep_mask]
                self.train_frames = self.train_frames[keep_mask]
                if self.train_z_self is not None:
                    idx_t = torch.from_numpy(np.flatnonzero(keep_mask).astype(np.int64)).to(self.train_z_self.device)
                    self.train_z_self = self.train_z_self[idx_t].contiguous()

        self.donor_retrieval_stats = {
            "condition_key": str(table["condition_key"]),
            "donor_table_path": str(self.donor_table_path),
            "uses_task_id": self.uses_task_id,
            "diagnostic_oracle": self.diagnostic_oracle,
            "nomatch_policy": self.nomatch_policy,
            "nomatch_ep_tau": float(table.get("nomatch_ep_tau", -1e9)),
            "num_queries_total": len(q_eps),
            "num_queries_matched": len(new_donors),
            "num_queries_nomatch": len(q_eps) - len(new_donors),
            "num_train_starts_before_nomatch": self.num_train_starts_before_nomatch,
            "effective_train_starts": int(len(self.train_episodes)),
            "audit_metrics": self.table_audit_metrics,
        }


def run_diag_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cond = DIAG_CONDITIONS[args.condition]
    method_key = str(cond["method_key"])
    spec = E22_METHODS[method_key]
    arch_key = spec.arch_key
    arch_spec = ARCH_REGISTRY[arch_key]

    donor_table_path = (
        Path(args.donor_table)
        if args.donor_table is not None
        else (E23_DIAG_TABLES_DIR / f"{args.condition}.pt")
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else (E23_DIAG_POLICIES_DIR / args.condition / f"seed{args.seed}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "last_ema.pt").is_file():
        print(f"[E23 DiagTrain] Skipping completed run in {out_dir}", flush=True)
        return

    seed_everything(args.seed)
    resolved_lam = float(arch_spec.default_lambda_align)
    t_start = time.monotonic()

    print(
        f"[E23 DiagTrain] cond={args.condition} ({cond['display_name']}) | "
        f"oracle={cond['diagnostic_oracle']} nomatch={cond['nomatch_policy']} "
        f"seed={args.seed} steps={args.total_steps} "
        f"device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})",
        flush=True,
    )

    encoder = load_e22_frozen_encoder(method_key, device=device)
    assert encoder is not None
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    bank = E23DonorDiagBank(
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
    print(
        f"[E23 DiagTrain:{args.condition}/s{args.seed}] Bank ready in {time.monotonic() - t_start:.1f}s | "
        f"matched_queries={bank.donor_retrieval_stats['num_queries_matched']}/700 | "
        f"effective_starts={bank.num_train_samples():,}/{bank.num_train_starts_before_nomatch:,} | "
        f"nomatch_policy={bank.nomatch_policy}",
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
        "experiment": "e23_donor_pairing_causal_diagnosis",
        "condition": args.condition,
        "condition_display_name": cond["display_name"],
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
                f"[E23Diag:{args.condition}/s{args.seed} step {global_step}/{total_steps} (pass {pass_idx})] "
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
                    "condition": args.condition,
                    "method_key": method_key,
                    "arch_key": arch_key,
                    "action_budget_pct": ACTION_BUDGET_PCT,
                    "policy_seed": int(args.seed),
                    "uses_task_id": bool(bank.uses_task_id),
                    "diagnostic_oracle": bool(bank.diagnostic_oracle),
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
                f"[E23Diag Val:{args.condition}/s{args.seed} step {global_step}] cross_mse10={cross_mse:.5f} "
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
    p.add_argument("--condition", type=str, required=True, choices=list(DIAG_CONDITIONS.keys()))
    p.add_argument("--donor-table", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--allow-diagnostic-oracle", action="store_true")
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
    run_diag_training(parse_args())
