#!/usr/bin/env python3
"""D14 Phase 1b — Multi-Task RLBench-18 Downstream Policy Trainer (`DroidCompactPolicy`, 38.47M, seed=42).

Trains one single multi-task policy covering all 18 RLBench tasks per frozen Behavior Encoder:
  - Identical `DroidCompactPolicy` (38,472,425 params = D2CompactPolicy core + 8D proprio MLP + 8D UNet).
  - Strictly shared training data (`train_10`: 180 eps), normalizers, initialization seed (`42`),
    batch sampling RNG (`42 + 777`), optimizer schedule (`20,000` steps, `B=256`, `lr=1e-4 -> 1e-6`,
    500 warmup, `EMA=0.999`), and held-out validation pairing (`val_seed=12345`).
  - Uses PyTorch 2.8 cuDNN FlashAttention (`SDPBackend.CUDNN_ATTENTION` prioritized).
  - Selects `best.pt` strictly by held-out validation `cross_mse8` (NEVER test SR).
  - Supports automatic breakpoint resume via `latest_resume.pt`.
"""

from __future__ import annotations

import argparse
import fcntl
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn.attention import SDPBackend

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Prioritize PyTorch 2.8 built-in cuDNN FlashAttention in QKNormCrossAttention
import exp_d.d0_2_fix.policy as _d02_pol
_d02_pol._FLASH_SDPA_PRIORITY = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d2 import (
    DEFAULT_ALPHA_M_INIT,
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
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
)
from exp_d.d13.robolab.policy import DroidCompactPolicy
from exp_d.d13.robolab.train_policy import evaluate_validation_droid

from exp_d.d14 import (
    DEFAULT_SEED,
    EXPECTED_DROID_POLICY_PARAMS,
    RLBENCH_ACTION_DIM,
    RLBENCH_ACTION_HORIZON,
    RLBENCH_POLICY_STEPS,
    RLBENCH_PROPRIO_DIM,
    RLBENCH_VAL_EVERY,
    SIX_MODELS,
    chunk_cache_path,
    ensure_dirs,
    p4x4_bank_path,
    policy_dir,
    resolve_d14_model,
)
from exp_d.d14.dataset_bank import RLBenchFrozenChunkBank


def train_rlbench_policy(
    model_key: str,
    *,
    seed: int = DEFAULT_SEED,
    total_steps: int = RLBENCH_POLICY_STEPS,
    val_every: int = RLBENCH_VAL_EVERY,
    val_max_samples: int = 512,
    log_every: int = 500,
    batch_size: int = 256,
    lr: float = DEFAULT_LR,
    overwrite: bool = False,
) -> Path:
    ensure_dirs()
    out_dir = policy_dir(model_key, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not overwrite:
        print(f"[D14 Policy] Skipping completed {model_key}/s{seed} ({out_dir})", flush=True)
        return out_dir / "best.pt"

    lock_f = open(out_dir / ".train.lock", "w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[D14 Policy] Skipping {model_key}/s{seed}: already training in another process ({out_dir})", flush=True)
        lock_f.close()
        return out_dir / "best.pt"

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(True)

    seed_everything(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    bp = p4x4_bank_path()
    cc = chunk_cache_path(model_key, seed)
    assert bp.is_file(), f"Missing Phase 0 bank: {bp}"
    assert cc.is_file(), f"Missing frozen chunk cache: {cc}"

    bank = RLBenchFrozenChunkBank(
        p4x4_bank_path=bp,
        chunk_cache_path=cc,
        device=device,
        seed=seed,
        self_ratio=DEFAULT_SELF_RATIO,
    )

    seed_everything(seed + 100)
    policy = DroidCompactPolicy(
        action_normalizer=bank.action_normalizer,
        proprio_normalizer=bank.proprio_normalizer,
        action_dim=RLBENCH_ACTION_DIM,
        proprio_dim=RLBENCH_PROPRIO_DIM,
        dropout=DEFAULT_DROPOUT,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
    ).to(device)
    n_params = policy.total_trainable_params()
    assert n_params == EXPECTED_DROID_POLICY_PARAMS, (
        f"DroidCompactPolicy param count mismatch: {n_params:,} != {EXPECTED_DROID_POLICY_PARAMS:,}"
    )

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    ema = EMAModel(
        trainable_params,
        decay=DEFAULT_EMA_DECAY,
        min_decay=0.0,
        update_after_step=0,
        foreach=True,
    )
    opt = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    sched = get_cosine_schedule_with_min_ratio(
        opt,
        num_warmup_steps=DEFAULT_WARMUP_STEPS,
        num_training_steps=total_steps,
        min_lr_ratio=DEFAULT_MIN_LR / lr,
    )

    art = resolve_d14_model(model_key, seed=seed)
    config: Dict[str, Any] = {
        "experiment": "d14_rlbench_transfer",
        "model": model_key,
        "label": art["display_label"],
        "seed": int(seed),
        "total_steps": int(total_steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "trainable_params": int(n_params),
        "action_space": "absolute_joint_7d_plus_binary_gripper_open",
        "action_dim": RLBENCH_ACTION_DIM,
        "proprio_dim": RLBENCH_PROPRIO_DIM,
        "action_horizon": RLBENCH_ACTION_HORIZON,
        "tasks": bank.tasks,
        "p4x4_bank": str(bp),
        "chunk_cache": str(cc),
        "encoder_ckpt": str(art.get("encoder_ckpt") or ""),
    }
    atomic_write_json(config, out_dir / "config.json")

    rng = np.random.default_rng(seed + 777)
    start_step = 0
    best_mse = float("inf")
    best_step = 0
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []

    resume_path = out_dir / "latest_resume.pt"
    if resume_path.is_file() and not overwrite:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy_state_dict"], strict=True)
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        ema.load_state_dict(ck["ema_state_dict"])
        rng.bit_generator.state = ck["rng_state"]
        start_step = int(ck["step"])
        best_mse = float(ck["best_mse"])
        best_step = int(ck["best_step"])
        best_val = dict(ck["best_val"])
        history = list(ck["history"])
        print(
            f"[D14 Policy:{model_key}] Resuming from step {start_step}/{total_steps} "
            f"(best_mse={best_mse:.6f} @{best_step})",
            flush=True,
        )

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(
        f"[D14 Policy:{model_key}] trainable={n_params/1e6:.2f}M ({n_params:,}) "
        f"steps={start_step}->{total_steps} bs={batch_size} lr={lr} dev={dev_name}",
        flush=True,
    )

    t_start = time.monotonic()
    t_win = t_start
    loss_acc = 0.0
    n_acc = 0
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for step in range(start_step + 1, total_steps + 1):
        policy.train()
        batch = bank.sample_train_batch(batch_size, rng)
        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            out = policy.compute_loss_droid(
                obs_4x4=batch["obs_4x4"],
                proprio_8d=batch["proprio_8d"],
                actions_8d=batch["actions_8d"],
                precomputed_demo_768=batch["precomputed_demo_768"],
                chunk_pad_mask=batch["chunk_pad_mask"],
            )
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, DEFAULT_GRAD_CLIP)
        opt.step()
        sched.step()
        ema.step(trainable_params)

        loss_acc += float(loss.item())
        n_acc += 1

        if step % log_every == 0 or step == start_step + 1:
            dt = max(time.monotonic() - t_win, 1e-6)
            its = n_acc / dt
            alpha_val = float(policy.alpha_m.item()) if policy.alpha_m is not None else 1.0
            print(
                f"[D14 Policy:{model_key}] step={step}/{total_steps} "
                f"loss={loss_acc/n_acc:.5f} lr={sched.get_last_lr()[0]:.2e} "
                f"alpha_m={alpha_val:.4f} ({its:.2f} it/s, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )
            loss_acc = 0.0
            n_acc = 0
            t_win = time.monotonic()

        if step % val_every == 0 or step == total_steps:
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_validation_droid(
                policy,
                bank,
                batch_size=min(128, val_max_samples),
                ddim_max_samples=val_max_samples,
            )
            history.append({"step": step, **val_m})
            print(
                f"  [VAL:{model_key} @{step}] cross_mse8={val_m['cross_mse8']:.5f} "
                f"joint_mae={val_m['cross_joint_mae_rad']:.4f}rad grip={100*val_m['cross_grip_acc']:.1f}% "
                f"W/C={val_m['wrong_over_cross']:.3f}x ND/C={val_m['nodemo_over_cross']:.3f}x "
                f"sink={val_m['val_sink_mass']:.4f}",
                flush=True,
            )
            if val_m["cross_mse8"] < best_mse:
                best_mse = val_m["cross_mse8"]
                best_step = step
                best_val = dict(val_m)
                atomic_torch_save(
                    {
                        "policy_state_dict": {k: v.cpu() for k, v in policy.state_dict().items()},
                        "action_normalizer": policy.action_normalizer.state_payload(),
                        "proprio_normalizer": policy.proprio_normalizer.state_payload(),
                        "config": config,
                        "step": step,
                        "val_metrics": best_val,
                    },
                    out_dir / "best.pt",
                )
            ema.restore(trainable_params)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_val": best_val, "history": history},
                out_dir / "metrics.json",
            )
            if step < total_steps:
                atomic_torch_save(
                    {
                        "step": step,
                        "policy_state_dict": {k: v.cpu() for k, v in policy.state_dict().items()},
                        "optimizer_state_dict": opt.state_dict(),
                        "scheduler_state_dict": sched.state_dict(),
                        "ema_state_dict": ema.state_dict(),
                        "rng_state": rng.bit_generator.state,
                        "best_mse": best_mse,
                        "best_step": best_step,
                        "best_val": best_val,
                        "history": history,
                    },
                    resume_path,
                )

    # Remove intermediate resume checkpoint once completed cleanly to save disk space
    if resume_path.is_file():
        try:
            resume_path.unlink()
        except OSError:
            pass

    passed = (
        best_val.get("val_sink_mass", 1.0) <= GATE_DOWNSTREAM_VAL_SINK_MAX
        and best_val.get("wrong_over_cross", 0.0) >= GATE_DOWNSTREAM_WRONG_CROSS_MIN
    )
    gate = {
        "model": model_key,
        "seed": int(seed),
        "passed": bool(passed),
        "best_step": int(best_step),
        "best_cross_mse8": best_val.get("cross_mse8"),
        "cross_joint_mae_rad": best_val.get("cross_joint_mae_rad"),
        "cross_grip_acc": best_val.get("cross_grip_acc"),
        "val_sink_mass": best_val.get("val_sink_mass"),
        "wrong_over_cross": best_val.get("wrong_over_cross"),
        "nodemo_over_cross": best_val.get("nodemo_over_cross"),
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
    }
    atomic_write_json(gate, out_dir / "val_gate.json")
    print(
        f"[D14 Gate 2 | {model_key}] PASS={passed} | Sink={gate['val_sink_mass']} | "
        f"W/C={gate['wrong_over_cross']}x | BestMSE8={gate['best_cross_mse8']} @{best_step} ({gate['elapsed_min']}m)",
        flush=True,
    )
    return out_dir / "best.pt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=SIX_MODELS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--total-steps", type=int, default=RLBENCH_POLICY_STEPS)
    p.add_argument("--val-every", type=int, default=RLBENCH_VAL_EVERY)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    train_rlbench_policy(
        args.model,
        seed=args.seed,
        total_steps=args.total_steps,
        val_every=args.val_every,
        batch_size=args.batch_size,
        lr=args.lr,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
