"""E37 1% Low-Data Downstream Policy Trainer (Combination, RLBench, Chain).

Uses the exact unmodified `X_Res_Vis` architecture + strictly frozen E37 `LocalBehaviorEncoder`
(matching `e34.train_policy` for 5% BC), restricted strictly to a deterministic stratified 1%
subset of training episodes (inside S5, ZERO val/test/U95 action leakage!):
  - Combination: ~72 episodes (2 per task across 36 train tasks = 1.18% of 6,090, 1/5 of S5=369)
  - RLBench-18:   18 episodes (1 per task across 18 tasks = 1.00% of 1,800; cross-task donors
                  drawn strictly inside the 18 episodes or self_ratio=0.50 so every task has
                  strictly 1 demo!)
  - Chain:       140 episodes (1.00% of 13,995, stratified across tasks inside S5=700)
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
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
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
)
from e22.train import _save_e22_checkpoint
from e24 import E24_TABLES_DIR
from e24.data import E24PhaseATransferBank
from e24.donor_tables import cyclic_pad_to_k
from e29.train_downstream import load_frozen_e29_local_encoder
from e30 import FIXED_DONOR_K
from e30.bank import E30TransferBank


def _subsample_bank_to_1pct(bank: Any, benchmark: str, seed: int = 37001) -> Dict[str, Any]:
    """Deterministically restrict a transfer bank's training episodes & donors strictly to 1%."""
    rng = np.random.default_rng(seed)
    all_s5 = list(bank.kept_train_episode_ids)
    by_task: Dict[str, List[int]] = defaultdict(list)
    for ep in all_s5:
        by_task[str(bank.episodes[ep]["task"])].append(int(ep))

    kept: List[int] = []
    if benchmark == "rlbench":
        # Strictly 1% of 1,800 = 18 episodes (1 per task across all 18 PerAct tasks)
        for t in sorted(by_task.keys()):
            eps_t = sorted(by_task[t])
            kept.append(int(eps_t[int(rng.integers(0, len(eps_t)))]))
        target_pct = 1.0
    elif benchmark == "combination":
        # Strictly 1% of 6,090 = 62 episodes (31 stratified tasks x 2 eps/task = 1.02%)
        tasks_sorted = sorted(by_task.keys())
        rng.shuffle(tasks_sorted)
        for t in tasks_sorted:
            if len(kept) >= 62:
                break
            eps_t = sorted(by_task[t])
            take = min(2, len(eps_t), 62 - len(kept))
            perm = rng.permutation(len(eps_t))
            kept.extend(int(eps_t[i]) for i in perm[:take])
        target_pct = round(100.0 * len(kept) / 6090.0, 2)
    elif benchmark == "chain":
        # Strictly 1% of 13,995 = 140 episodes (stratified across tasks inside S5=700, >=2 per selected task)
        tasks_sorted = sorted(by_task.keys())
        rng.shuffle(tasks_sorted)
        for t in tasks_sorted:
            if len(kept) >= 140:
                break
            eps_t = sorted(by_task[t])
            take = min(2, len(eps_t), 140 - len(kept))
            perm = rng.permutation(len(eps_t))
            kept.extend(int(eps_t[i]) for i in perm[:take])
        target_pct = round(100.0 * len(kept) / 13995.0, 2)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    kept = sorted(set(kept))
    kept_set = set(kept)
    bank.kept_train_episode_ids = kept

    # Rebuild train_cross_donors strictly inside `kept` (ZERO leakage from dropped episodes!)
    by_task_k: Dict[str, List[int]] = defaultdict(list)
    for ep in kept:
        by_task_k[str(bank.episodes[ep]["task"])].append(ep)

    new_donors: Dict[int, np.ndarray] = {}
    for q in kept:
        same_t = [e for e in by_task_k[str(bank.episodes[q]["task"])] if e != q]
        if same_t:
            pool = np.array(same_t, dtype=np.int32)
        else:
            # RLBench 1% has 1 ep/task -> cross-task donors strictly inside the 18 eps
            pool = np.array([e for e in kept if e != q], dtype=np.int32)
        new_donors[q] = cyclic_pad_to_k(pool, FIXED_DONOR_K)
    bank.train_cross_donors = new_donors

    # Filter train_episodes / train_frames (and cached train_z_self if present!)
    mask = np.array([int(ep) in kept_set for ep in bank.train_episodes], dtype=bool)
    bank.train_episodes = bank.train_episodes[mask]
    bank.train_frames = bank.train_frames[mask]
    if getattr(bank, "train_z_self", None) is not None:
        bank.train_z_self = bank.train_z_self[torch.from_numpy(mask).to(bank.train_z_self.device)]
    if benchmark == "rlbench":
        # With 1 demo/task, raise self_ratio slightly so policy learns task-consistent demo conditioning
        bank.self_ratio = 0.50

    return {
        "budget_pct": target_pct,
        "num_train_episodes_1pct": len(kept),
        "num_train_starts_1pct": int(len(bank.train_episodes)),
    }


def default_1pct_schedule(benchmark: str) -> tuple[int, int]:
    if benchmark == "chain":
        return 8000, 2000
    if benchmark == "combination":
        return 8000, 2000
    if benchmark == "rlbench":
        return 4500, 1500
    raise ValueError(f"Unknown benchmark: {benchmark!r}")


def train_1pct_policy(args: argparse.Namespace) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    benchmark = str(args.benchmark)
    arch_key = "X_Res_Vis"
    arch_spec = ARCH_REGISTRY[arch_key]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "metrics.json").is_file():
        print(f"[E37 1% Policy] Skipping completed run: {out_dir}", flush=True)
        return out_dir / "best.pt"

    def_total, def_val = default_1pct_schedule(benchmark)
    total_steps = int(args.total_steps) if args.total_steps is not None else def_total
    val_every = int(args.val_every_steps) if args.val_every_steps is not None else def_val

    pol_seed = int(args.policy_seed)
    enc_seed = int(args.encoder_seed)
    run_tag = str(args.run_tag)
    method_key = f"e37_1pct_{benchmark}_{run_tag}_es{enc_seed}"

    seed_everything(pol_seed)
    t0 = time.monotonic()
    enc_ckpt = Path(args.encoder_ckpt).resolve()
    assert enc_ckpt.is_file(), f"Missing encoder ckpt: {enc_ckpt}"
    encoder = load_frozen_e29_local_encoder(enc_ckpt, device=device)
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 0

    if benchmark == "chain":
        bank: Any = E24PhaseATransferBank(
            encoder=encoder,
            method_key=method_key,
            donor_table_path=E24_TABLES_DIR / "s5_oracle_task_k8.pt",
            allow_diagnostic_oracle=True,
            device=device,
            self_ratio=0.025,
            seed=pol_seed,
            use_bf16=True,
            cache_train_z_self=True,
        )
        include_q_clip_train = True
    else:
        bank = E30TransferBank(
            benchmark=benchmark,
            encoder=encoder,
            device=device,
            self_ratio=0.025,
            seed=pol_seed,
            use_bf16=True,
            cache_train_z_self=True,
            val_fold="val",
        )
        include_q_clip_train = False

    sub_info = _subsample_bank_to_1pct(bank, benchmark, seed=37001)
    print(
        f"[E37 1% Policy] bench={benchmark} tag={run_tag} eps={sub_info['num_train_episodes_1pct']} "
        f"({sub_info['budget_pct']}%) starts={sub_info['num_train_starts_1pct']:,} steps={total_steps}",
        flush=True,
    )

    seed_everything(pol_seed + 100)
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=bank.z_mean,
        latent_std_s_c=float(bank.latent_std_s_c),
        action_normalizer=bank.action_normalizer,
        lambda_align=float(arch_spec.default_lambda_align),
        dropout=DEFAULT_DROPOUT,
    ).to(device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    warmup_steps = min(DEFAULT_WARMUP_STEPS, max(1, total_steps // 10))
    optimizer = torch.optim.AdamW(
        trainable_params, lr=DEFAULT_LR, betas=(DEFAULT_BETA1, DEFAULT_BETA2), weight_decay=DEFAULT_WEIGHT_DECAY
    )
    scheduler = get_cosine_schedule_with_min_ratio(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps, min_lr_ratio=DEFAULT_MIN_LR / DEFAULT_LR
    )
    ema = EMAModel(trainable_params, decay=DEFAULT_EMA_DECAY, min_decay=0.0, update_after_step=0, foreach=True).to(device)

    config = {
        "experiment": "e37_1pct_low_data_policy",
        "benchmark": benchmark,
        "run_tag": run_tag,
        "arch_key": arch_key,
        "encoder_ckpt": str(enc_ckpt),
        "encoder_seed": enc_seed,
        "policy_seed": pol_seed,
        "action_budget_pct": 1,
        **sub_info,
        "total_steps": total_steps,
        "val_every_steps": val_every,
        "batch_size": DEFAULT_BATCH_SIZE,
    }
    atomic_write_json(config, out_dir / "config.json")

    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    best_mse = float("inf")
    best_step = 0
    best_val_snapshot: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    eval_idx = 0

    policy.train()
    for global_step, pass_idx, batch in bank.iter_fixed_step_batches(
        total_steps=total_steps,
        batch_size=DEFAULT_BATCH_SIZE,
        include_query_clip=(include_q_clip_train and policy.use_align_loss),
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
                compute_align_diag=False,
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
        optimizer.step()
        scheduler.step()
        ema.step(trainable_params)

        if (global_step % val_every == 0) or (global_step == total_steps):
            eval_idx += 1
            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)
            val_metrics = evaluate_offline_validation(
                policy, encoder, bank, batch_size=256, ddim_max_samples=1024, val_seed=42, use_bf16=True
            )
            cross_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
            grip_acc = float(val_metrics["ddim"]["cross"]["grip_sign_acc"])
            if cross_mse < best_mse:
                best_mse = cross_mse
                best_step = global_step
                best_val_snapshot = val_metrics
                _save_e22_checkpoint(
                    out_dir / "best.pt",
                    method_key=method_key,
                    arch_key=arch_key,
                    action_budget_pct=1,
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

            history.append({"step": global_step, "val": val_metrics})
            print(
                f"[E37 1% {benchmark}/{run_tag} step {global_step:5d}/{total_steps}] "
                f"cross_mse10={cross_mse:.5f} grip={100*grip_acc:.2f}% best={best_mse:.5f}@{best_step}",
                flush=True,
            )

    atomic_write_json(
        {
            "config": config,
            "best_step": best_step,
            "best_cross_mse10": best_mse,
            "best_val": best_val_snapshot,
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "history": history,
        },
        out_dir / "metrics.json",
    )
    print(f"[E37 1% Policy DONE] {out_dir / 'best.pt'} best_mse10={best_mse:.5f} in {time.monotonic()-t0:.1f}s", flush=True)
    return out_dir / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("chain", "combination", "rlbench"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--encoder-ckpt", type=Path, required=True)
    p.add_argument("--encoder-seed", type=int, default=42)
    p.add_argument("--policy-seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_1pct_policy(parse_args())
