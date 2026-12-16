#!/usr/bin/env python3
"""Train Stage 1 (`D1`) Downstream 5% S5 Policy on Frozen `(4, 768)` Parity Chunk Caches.

Strictly locks Stage 0's gated `44.7M` downstream architecture (`FixedSlimSpatialBPPPolicy` with
`frozen_demo_encoder=True`, `demo_in_norm (LN)`, learnable `alpha_m=0.1`, per-head `QK-RMSNorm`,
and unbound query-side positional embeddings) and pure diffusion loss `L_diff` (NO `L_align`).
Enforces Mandatory Gate 2 (`Val Sink <= 0.55`, `Wrong/Cross >= 1.25x`) before closed-loop eval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d0_2_fix.policy import FixedSlimSpatialBPPPolicy, verify_p4x4_parity
from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d1_4x4_parity import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ARM1_NAME,
    ARM2_NAME,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    D1_OUTPUT_DIR,
    DEFAULT_ALPHA_M_INIT,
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
    DEMO_LATENT_SLOTS,
    DINOV2_P4X4_CACHE_DIR,
    GATE_DOWNSTREAM_VAL_SINK_MAX,
    GATE_DOWNSTREAM_WRONG_CROSS_MIN,
    MAX_PARAMS_LIMIT,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DOWN_DIMS,
)
from exp_d.d1_4x4_parity.downstream_bank import D1FrozenChunkS5Bank


@torch.inference_mode()
def evaluate_validation_frozen(
    policy: FixedSlimSpatialBPPPolicy,
    bank: D1FrozenChunkS5Bank,
    *,
    batch_size: int = 256,
    ddim_max_samples: int = 1024,
    val_seed: int = 12345,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    policy.eval()
    device = bank.device
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    n_val = min(int(ddim_max_samples), bank.num_val_cross_samples())
    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_noise = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_pertub = torch.randn((n_val, ACTION_HORIZON, ACTION_DIM_10D), generator=gen)
    all_diff_t = torch.randint(0, policy.num_train_timesteps, (n_val,), generator=gen, dtype=torch.long)

    preds: Dict[str, List[np.ndarray]] = {"cross": [], "self": [], "wrong_demo": [], "no_demo": []}
    gts: List[np.ndarray] = []
    act_loss_sum = 0.0
    max_w_sum = 0.0
    sink_sum = 0.0
    count = 0

    it_c = bank.iter_val_batches("cross_a", batch_size, max_samples=n_val)
    it_s = bank.iter_val_batches("self", batch_size, max_samples=n_val)
    it_w = bank.iter_val_batches("wrong_demo", batch_size, max_samples=n_val)

    cur = 0
    for bc, bs, bw in zip(it_c, it_s, it_w):
        B = len(bc["obs_4x4"])
        z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
        dn = all_diff_noise[cur : cur + B].to(device, non_blocking=True)
        dp = all_diff_pertub[cur : cur + B].to(device, non_blocking=True)
        dt = all_diff_t[cur : cur + B].to(device, non_blocking=True)
        cur += B

        with amp_ctx:
            cl = policy.compute_loss(
                obs_4x4=bc["obs_4x4"],
                precomputed_demo_768=bc["precomputed_demo_768"],
                chunk_pad_mask=bc["chunk_pad_mask"],
                actions_10d=bc["actions_10d"],
                noise=dn,
                pertub=dp,
                timesteps=dt,
                need_weights=True,
            )
            oc = policy.predict_action(
                bc["obs_4x4"],
                precomputed_demo_768=bc["precomputed_demo_768"],
                chunk_pad_mask=bc["chunk_pad_mask"],
                init_noise=z0,
            )
            os_ = policy.predict_action(
                bs["obs_4x4"],
                precomputed_demo_768=bs["precomputed_demo_768"],
                chunk_pad_mask=bs["chunk_pad_mask"],
                init_noise=z0,
            )
            ow = policy.predict_action(
                bw["obs_4x4"],
                precomputed_demo_768=bw["precomputed_demo_768"],
                chunk_pad_mask=bw["chunk_pad_mask"],
                init_noise=z0,
            )
            ond = policy.predict_action(
                bc["obs_4x4"],
                chunk_pad_mask=bc["chunk_pad_mask"],
                init_noise=z0,
                no_demo=True,
            )

        act_loss_sum += float(cl["action_loss"].item()) * B
        max_w_sum += float(cl["weights"].max(dim=-1).values.sum().item())
        sink_sum += float(cl["sink_mass"].sum().item())
        count += B

        gts.append(bc["actions_10d"].float().cpu().numpy())
        preds["cross"].append(oc["action_10d"].float().cpu().numpy())
        preds["self"].append(os_["action_10d"].float().cpu().numpy())
        preds["wrong_demo"].append(ow["action_10d"].float().cpu().numpy())
        preds["no_demo"].append(ond["action_10d"].float().cpu().numpy())

    gt_cat = np.concatenate(gts, axis=0)
    ddim = {k: _action_metrics(np.concatenate(v, axis=0), gt_cat) for k, v in preds.items()}
    c_mse = max(ddim["cross"]["action10_mse"], 1e-9)
    alpha_val = float(policy.alpha_m.detach().item()) if policy.alpha_m is not None else None
    return {
        "n_samples": count,
        "alpha_m": round(alpha_val, 5) if alpha_val is not None else None,
        "losses": {
            "action_loss": act_loss_sum / max(count, 1),
            "max_w": max_w_sum / max(count, 1),
            "sink_mass": sink_sum / max(count, 1),
        },
        "ddim": ddim,
        "wrong_demo_ratio": ddim["wrong_demo"]["action10_mse"] / c_mse,
        "no_demo_ratio": ddim["no_demo"]["action10_mse"] / c_mse,
    }


def _save_ckpt(
    path: Path,
    *,
    policy: FixedSlimSpatialBPPPolicy,
    arm_name: str,
    eval_idx: int,
    global_step: int,
    pass_idx: int,
    config: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload = {
        "stage": f"d1_downstream_{arm_name}",
        "arch_key": f"D1_FrozenParity_{arm_name}",
        "action_budget_pct": 5,
        "eval_idx": int(eval_idx),
        "global_step": int(global_step),
        "pass_idx": int(pass_idx),
        "action_normalizer": {
            "scale": policy.action_normalizer.scale.detach().cpu(),
            "offset": policy.action_normalizer.offset.detach().cpu(),
        },
        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        "config": config,
        "val_metrics": val_metrics,
    }
    atomic_torch_save(payload, path)


def _train_worker(rank: int, world_size: int, init_file: str, args: argparse.Namespace) -> None:
    is_ddp = world_size > 1
    is_main = rank == 0
    if is_ddp:
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend="nccl",
            init_method=f"file://{init_file}",
            world_size=world_size,
            rank=rank,
        )
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    arm_name = ARM2_NAME if args.arm == "cross" else ARM1_NAME
    pre_dir = D1_OUTPUT_DIR / "pretrain" / arm_name / f"seed{args.seed}"
    chunk_cache_path = Path(args.chunk_cache) if args.chunk_cache else (pre_dir / "chunk_cache_4x768.pt")
    encoder_ckpt_path = Path(args.encoder_ckpt) if args.encoder_ckpt else (pre_dir / "encoder_ema.pt")

    try:
        out_dir = (
            Path(args.output_dir)
            if args.output_dir is not None
            else (D1_OUTPUT_DIR / "policies" / arm_name / args.benchmark / f"seed{args.seed}")
        )
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
        if is_ddp:
            dist.barrier()

        dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        t_start = time.monotonic()

        parity: Dict[str, Any] = {"skipped": True}
        if not args.skip_parity and is_main:
            parity = verify_p4x4_parity(
                args.benchmark,
                p4x4_cache_dir=args.p4x4_cache_dir,
                n_episodes=5,
                device=str(device),
            )
            print(
                f"[D1 Parity PASS:{arm_name}/{args.benchmark}] mean_cos={parity['mean_patch_cos']:.6f}",
                flush=True,
            )
        if is_ddp:
            dist.barrier()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        seed_everything(args.seed)
        if is_ddp:
            for r_load in range(world_size):
                if rank == r_load:
                    bank = D1FrozenChunkS5Bank(
                        benchmark=args.benchmark,
                        chunk_cache_path=chunk_cache_path,
                        device=device,
                        p4x4_cache_dir=args.p4x4_cache_dir,
                        self_ratio=args.self_ratio,
                        seed=args.seed,
                    )
                dist.barrier()
        else:
            bank = D1FrozenChunkS5Bank(
                benchmark=args.benchmark,
                chunk_cache_path=chunk_cache_path,
                device=device,
                p4x4_cache_dir=args.p4x4_cache_dir,
                self_ratio=args.self_ratio,
                seed=args.seed,
            )

        # Locked Stage 0 `d0_2_fix_qknorm` downstream architecture (`frozen_demo_encoder=True`)
        seed_everything(args.seed + 100)
        raw_policy = FixedSlimSpatialBPPPolicy(
            action_normalizer=bank.action_normalizer,
            latent_slots=DEMO_LATENT_SLOTS,
            reader_dim=READER_DIM,
            reader_heads=READER_HEADS,
            reader_layers=READER_LAYERS,
            cond_proj_dim=COND_PROJ_DIM,
            unet_down_dims=UNET_DOWN_DIMS,
            dropout=args.dropout,
            use_query_in_norm=True,
            use_demo_in_norm=True,
            demo_alpha_init=DEFAULT_ALPHA_M_INIT,
            use_qk_rmsnorm=True,
            frozen_demo_encoder=True,
            max_params_limit=MAX_PARAMS_LIMIT,
        ).to(device)
        param_summary = raw_policy.parameter_summary()
        if is_main:
            print(raw_policy.format_parameter_table(), flush=True)

        seed_everything(args.seed + 1000 + 97 * rank)

        policy_mod: torch.nn.Module = (
            DDP(raw_policy, device_ids=[rank], output_device=rank, find_unused_parameters=False)
            if is_ddp
            else raw_policy
        )
        trainable_params = [p for p in raw_policy.parameters() if p.requires_grad]

        total_steps = int(args.total_steps)
        val_every = int(args.val_every_steps)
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
            "experiment": f"d1_{arm_name}",
            "arm": str(args.arm),
            "arm_name": arm_name,
            "benchmark": str(args.benchmark),
            "chunk_cache_path": str(chunk_cache_path.resolve()),
            "encoder_ckpt_path": str(encoder_ckpt_path.resolve()),
            "visual_encoder": "dinov2-with-registers-base (4x4 adaptive_avg_pool2d patches, stride=4)",
            "arch_key": f"D1_FrozenParity_{arm_name}",
            "latent_slots": DEMO_LATENT_SLOTS,
            "reader_dim": READER_DIM,
            "reader_heads": READER_HEADS,
            "reader_layers": READER_LAYERS,
            "reader_ffn_dim": 4 * READER_DIM,
            "cond_proj_dim": COND_PROJ_DIM,
            "global_cond_dim": int(raw_policy.global_cond_dim),
            "use_query_in_norm": True,
            "use_demo_in_norm": True,
            "demo_alpha_init": DEFAULT_ALPHA_M_INIT,
            "use_qk_rmsnorm": True,
            "frozen_demo_encoder": True,
            "unbound_query_pos_emb": True,
            "pure_diff_loss_only": True,
            "unet_down_dims": list(UNET_DOWN_DIMS),
            "policy_seed": int(args.seed),
            "action_budget_pct": 5,
            "temporal_stride": 4,
            "world_size": int(world_size),
            "num_train_episodes": len(bank.kept_train_episode_ids),
            "num_train_starts_s4": int(bank.num_train_samples()),
            "num_val_episodes": len(bank.val_episode_ids),
            "num_val_starts": int(bank.num_val_cross_samples()),
            "total_steps": total_steps,
            "val_every_steps": val_every,
            "batch_size": int(args.batch_size),
            "per_gpu_batch_size": int(args.batch_size // world_size),
            "lr": float(args.lr),
            "min_lr": float(args.min_lr),
            "warmup_steps": int(warmup_steps),
            "betas": [float(args.beta1), float(args.beta2)],
            "weight_decay": float(args.weight_decay),
            "grad_clip": float(args.grad_clip),
            "ema_decay": float(args.ema_decay),
            "self_ratio": float(args.self_ratio),
            "dropout": float(args.dropout),
            "trainable_params": int(param_summary["total_trainable"]),
            "parameter_summary": param_summary,
            "parity_gate": parity,
            "device_name": f"{world_size}x {dev_name}",
        }
        if is_main:
            atomic_write_json(config, out_dir / "config.json")
            print(
                f"[D1 Policy:{arm_name}/{args.benchmark}] trainable={param_summary['total_trainable']/1e6:.2f}M "
                f"steps={total_steps} global_bs={args.batch_size} ({world_size}x{args.batch_size//world_size}) "
                f"dev={world_size}x {dev_name}",
                flush=True,
            )

        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )

        history: List[Dict[str, Any]] = []
        best_val_mse = float("inf")
        best_step = 0
        best_eval_idx = 0
        best_val_snapshot: Dict[str, Any] = {}
        eval_idx = 0
        acc_loss = 0.0
        acc_n = 0
        t_win = time.monotonic()

        policy_mod.train()
        for global_step, pass_idx, batch in bank.iter_fixed_step_batches(
            total_steps, args.batch_size, rank=rank, world_size=world_size
        ):
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                out = policy_mod(
                    obs_4x4=batch["obs_4x4"],
                    precomputed_demo_768=batch["precomputed_demo_768"],
                    chunk_pad_mask=batch["chunk_pad_mask"],
                    actions_10d=batch["actions_10d"],
                    need_weights=False,
                )
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()
            scheduler.step()
            ema.step(trainable_params)

            acc_loss += float(loss.item())
            acc_n += 1

            if (
                is_main
                and (global_step % args.log_every == 0)
                and (global_step % val_every != 0)
                and (global_step != total_steps)
            ):
                dt = max(time.monotonic() - t_win, 1e-6)
                am_s = f" alpha_m={raw_policy.alpha_m.item():.4f}" if raw_policy.alpha_m is not None else ""
                print(
                    f"[D1:{arm_name}/{args.benchmark}] step={global_step}/{total_steps} (pass {pass_idx}) "
                    f"act_loss={acc_loss/acc_n:.5f} lr={scheduler.get_last_lr()[0]:.2e}{am_s} "
                    f"({acc_n/dt:.2f} it/s, elapsed={time.monotonic()-t_start:.0f}s)",
                    flush=True,
                )

            if (global_step % val_every == 0) or (global_step == total_steps):
                eval_idx += 1
                train_sec = time.monotonic() - t_win
                it_per_sec = acc_n / max(train_sec, 1e-6)
                if is_ddp:
                    dist.barrier()

                if is_main:
                    t_val = time.monotonic()
                    backup = [p.detach().clone() for p in trainable_params]
                    ema.copy_to(trainable_params)
                    val_metrics = evaluate_validation_frozen(
                        raw_policy,
                        bank,
                        batch_size=args.batch_size,
                        ddim_max_samples=args.val_ddim_samples,
                        val_seed=args.val_seed,
                        use_bf16=True,
                    )
                    val_sec = time.monotonic() - t_val
                    cur_mse = float(val_metrics["ddim"]["cross"]["action10_mse"])
                    is_best = cur_mse < best_val_mse
                    if is_best:
                        best_val_mse = cur_mse
                        best_step = global_step
                        best_eval_idx = eval_idx
                        best_val_snapshot = val_metrics
                        _save_ckpt(
                            out_dir / "best.pt",
                            policy=raw_policy,
                            arm_name=arm_name,
                            eval_idx=eval_idx,
                            global_step=global_step,
                            pass_idx=pass_idx,
                            config=config,
                            val_metrics=val_metrics,
                        )
                    if global_step == total_steps:
                        _save_ckpt(
                            out_dir / "last_ema.pt",
                            policy=raw_policy,
                            arm_name=arm_name,
                            eval_idx=eval_idx,
                            global_step=global_step,
                            pass_idx=pass_idx,
                            config=config,
                            val_metrics=val_metrics,
                        )
                    for p, b in zip(trainable_params, backup):
                        p.data.copy_(b)
                    raw_policy.train()

                    peak_vram_gib = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    tr_act = acc_loss / max(acc_n, 1)

                    history.append(
                        {
                            "eval_idx": eval_idx,
                            "global_step": global_step,
                            "pass_idx": pass_idx,
                            "elapsed_sec": round(time.monotonic() - t_start, 1),
                            "train_sec": round(train_sec, 1),
                            "val_sec": round(val_sec, 1),
                            "it_per_sec": round(it_per_sec, 2),
                            "peak_vram_gib": round(peak_vram_gib, 2),
                            "train_action_loss": tr_act,
                            "is_best": is_best,
                            "val": val_metrics,
                        }
                    )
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
                        f"[D1 Val:{arm_name}/{args.benchmark}] step={global_step}/{total_steps} ({it_per_sec:.2f} it/s) "
                        f"tr_act={tr_act:.5f} val_cross_mse10={cur_mse:.5f} "
                        f"self={val_metrics['ddim']['self']['action10_mse']:.5f} "
                        f"wrong_r={val_metrics['wrong_demo_ratio']:.3f}x "
                        f"nodemo_r={val_metrics['no_demo_ratio']:.3f}x "
                        f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                        f"max_w={val_metrics['losses']['max_w']:.4f} "
                        f"sink={val_metrics['losses']['sink_mass']:.4f} alpha_m={val_metrics['alpha_m']:.4f} "
                        f"{'*BEST*' if is_best else ''} ({time.monotonic()-t_start:.0f}s, {peak_vram_gib:.1f} GiB)",
                        flush=True,
                    )

                if is_ddp:
                    dist.barrier()
                acc_loss = 0.0
                acc_n = 0
                t_win = time.monotonic()

        if is_main:
            # Gate 2 check + reader diagnostics on best.pt
            best_pl = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
            raw_policy.load_state_dict(best_pl["policy_state_dict"], strict=True)
            bc = next(bank.iter_val_batches("cross_a", 64, max_samples=64))
            diag = raw_policy.diagnose_reader(
                obs_4x4=bc["obs_4x4"],
                precomputed_demo_768=bc["precomputed_demo_768"],
                chunk_pad_mask=bc["chunk_pad_mask"],
                actions_10d=bc["actions_10d"],
            )
            atomic_write_json(diag, out_dir / "reader_diagnostics.json")

            best_sink = float(best_val_snapshot["losses"]["sink_mass"])
            best_wr = float(best_val_snapshot["wrong_demo_ratio"])
            gate2 = {
                "arm_name": arm_name,
                "benchmark": args.benchmark,
                "best_step": best_step,
                "best_val_cross_mse10": round(best_val_mse, 5),
                "val_sink_mass": round(best_sink, 4),
                "wrong_demo_ratio": round(best_wr, 4),
                "val_sink_ok": best_sink <= GATE_DOWNSTREAM_VAL_SINK_MAX,
                "wrong_cross_ok": best_wr >= GATE_DOWNSTREAM_WRONG_CROSS_MIN,
                "passed": (best_sink <= GATE_DOWNSTREAM_VAL_SINK_MAX)
                and (best_wr >= GATE_DOWNSTREAM_WRONG_CROSS_MIN),
            }
            atomic_write_json(gate2, out_dir / "val_gate.json")
            print(
                f"[D1 Gate 2 | {arm_name}/{args.benchmark}] PASS={gate2['passed']} | "
                f"Val Sink={best_sink:.4f} (<= {GATE_DOWNSTREAM_VAL_SINK_MAX}) | "
                f"Wrong/Cross={best_wr:.3f}x (>= {GATE_DOWNSTREAM_WRONG_CROSS_MIN}x) | "
                f"Best Val Cross MSE10={best_val_mse:.5f} @step={best_step} "
                f"in {(time.monotonic()-t_start)/60:.1f}m",
                flush=True,
            )
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=str, required=True, choices=("single", "cross"))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--nproc", type=int, default=1)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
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
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()

    if args.total_steps is None:
        args.total_steps = COMBO_TOTAL_STEPS if args.benchmark == "combination" else CHAIN_TOTAL_STEPS
    if args.val_every_steps is None:
        args.val_every_steps = COMBO_VAL_EVERY if args.benchmark == "combination" else CHAIN_VAL_EVERY

    arm_name = ARM2_NAME if args.arm == "cross" else ARM1_NAME
    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else (D1_OUTPUT_DIR / "policies" / arm_name / args.benchmark / f"seed{args.seed}")
    )
    if args.skip_if_done and (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file():
        print(f"[D1 Policy] Skipping completed run in {out_dir}", flush=True)
        return

    world_size = int(args.nproc)
    if world_size <= 1:
        _train_worker(0, 1, "", args)
    else:
        init_file = f"/tmp/d1_{arm_name}_{args.benchmark}_ddp_{os.getpid()}"
        if os.path.exists(init_file):
            os.unlink(init_file)
        try:
            mp.spawn(_train_worker, args=(world_size, init_file, args), nprocs=world_size, join=True)
        finally:
            if os.path.exists(init_file):
                try:
                    os.unlink(init_file)
                except OSError:
                    pass


if __name__ == "__main__":
    main()
