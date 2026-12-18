#!/usr/bin/env python3
"""Train D5.1 Downstream 5% S5 Dual-Scale Query Policy (Arm A, Arm B, Arm C).

Strictly matches D3-CellReuse / D5-CellReuse downstream training protocol:
  - Fixed frozen D3-CellReuse Demo Encoder (`chunk_cache_32x768.pt`).
  - Shared D5 `16x16` Query DINO cache (`Q4` derived by exact original 4x4 avg pooling).
  - Pure diffusion loss `L_diff`, unmodified 27.34M `ConditionalUnet1D([128,256,512])`,
    `seed=42`, `batch_size=256`, `lr=1e-4`, `min_lr=1e-6`, `warmup=500`, `betas=(0.95,0.999)`,
    `wd=1e-4`, `grad_clip=1.0`, `ema_decay=0.995`, `self_ratio=0.025`, `dropout=0.1`.
  - Combination: `20,000` steps (`val_every=2,000`); Goal Chain: `32,178` steps (`val_every=2,681`).
  - Checkpoint selection strictly by lowest held-out `val_cross_mse10` (`best.pt`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio

from exp_d.d0_2_slim4x4.train import _action_metrics
from exp_d.d5.data_bank import D5AsymmetricS5Bank

from exp_d.d5_1 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ARM_SPECS,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    D3_CELL_REUSE_CHUNK_CACHE,
    D3_CELL_REUSE_ENCODER_CKPT,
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
    DINOV2_P4X4_CACHE_DIR,
    LOCAL_DETAIL_DIM,
    LOCAL_DETAIL_GATE_INIT,
    LOCAL_DETAIL_HEADS,
    MAX_PARAMS_LIMIT,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DOWN_DIMS,
    arm_policy_dir,
    ensure_dirs,
)
from exp_d.d5_1.policy import D51DualScalePolicy


def _default_micro_batch_size(arm: str, benchmark: str) -> int:
    if arm == "arm_a" and benchmark == "chain":
        return 128
    return 256


@torch.inference_mode()
def evaluate_validation_d51(
    policy: D51DualScalePolicy,
    bank: D5AsymmetricS5Bank,
    *,
    batch_size: int = 64,
    ddim_max_samples: int = DEFAULT_VAL_DDIM_SAMPLES,
    val_seed: int = DEFAULT_VAL_SEED,
    use_bf16: bool = True,
    disable_local_detail: bool = False,
    shuffle_local_query: Optional[str] = None,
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
    z_std_sum = 0.0
    h_std_sum = 0.0
    hz_ratio_sum = 0.0
    local_acc: Dict[str, float] = {}
    local_n = 0
    count = 0

    it_c = bank.iter_val_batches("cross_a", batch_size, max_samples=n_val)
    it_s = bank.iter_val_batches("self", batch_size, max_samples=n_val)
    it_w = bank.iter_val_batches("wrong_demo", batch_size, max_samples=n_val)

    cur = 0
    for bc, bs, bw in zip(it_c, it_s, it_w):
        B = len(bc["obs_16x16"])
        z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
        dn = all_diff_noise[cur : cur + B].to(device, non_blocking=True)
        dp = all_diff_pertub[cur : cur + B].to(device, non_blocking=True)
        dt = all_diff_t[cur : cur + B].to(device, non_blocking=True)
        cur += B

        with amp_ctx:
            cl = policy.compute_loss(
                obs_16x16=bc["obs_16x16"],
                precomputed_demo_768=bc["precomputed_demo_768"],
                demo_pad_mask=bc["demo_pad_mask"],
                actions_10d=bc["actions_10d"],
                noise=dn,
                pertub=dp,
                timesteps=dt,
                need_weights=True,
                disable_local_detail=disable_local_detail,
                shuffle_local_query=shuffle_local_query,
            )
            oc = policy.predict_action(
                bc["obs_16x16"],
                precomputed_demo_768=bc["precomputed_demo_768"],
                demo_pad_mask=bc["demo_pad_mask"],
                init_noise=z0,
                disable_local_detail=disable_local_detail,
                shuffle_local_query=shuffle_local_query,
                return_aux=True,
            )
            os_ = policy.predict_action(
                bs["obs_16x16"],
                precomputed_demo_768=bs["precomputed_demo_768"],
                demo_pad_mask=bs["demo_pad_mask"],
                init_noise=z0,
                disable_local_detail=disable_local_detail,
                shuffle_local_query=shuffle_local_query,
            )
            ow = policy.predict_action(
                bw["obs_16x16"],
                precomputed_demo_768=bw["precomputed_demo_768"],
                demo_pad_mask=bw["demo_pad_mask"],
                init_noise=z0,
                disable_local_detail=disable_local_detail,
                shuffle_local_query=shuffle_local_query,
            )
            ond = policy.predict_action(
                bc["obs_16x16"],
                demo_pad_mask=bc["demo_pad_mask"],
                init_noise=z0,
                no_demo=True,
                disable_local_detail=disable_local_detail,
            )

        act_loss_sum += float(cl["action_loss"].item()) * B
        max_w_sum += float(cl["weights"].max(dim=-1).values.sum().item())
        sink_sum += float(cl["sink_mass"].sum().item())
        aux = oc["aux"]
        z_std_sum += float(aux["z_part_std"]) * B
        h_std_sum += float(aux["h_part_std"]) * B
        hz_ratio_sum += float(aux["h_to_z_std_ratio"]) * B
        if aux.get("local_detail_stats") is not None:
            for k, v in aux["local_detail_stats"].items():
                local_acc[k] = local_acc.get(k, 0.0) + float(v) * B
            local_n += B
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
    local_mean = (
        {k: round(v / max(local_n, 1), 5) for k, v in local_acc.items()} if local_n > 0 else None
    )
    return {
        "n_samples": count,
        "alpha_m": round(alpha_val, 5) if alpha_val is not None else None,
        "z_part_std": round(z_std_sum / max(count, 1), 5),
        "h_part_std": round(h_std_sum / max(count, 1), 5),
        "h_to_z_std_ratio": round(hz_ratio_sum / max(count, 1), 5),
        "local_detail_stats": local_mean,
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
    policy: D51DualScalePolicy,
    arm: str,
    eval_idx: int,
    global_step: int,
    pass_idx: int,
    config: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> None:
    payload = {
        "stage": f"d5_1_downstream_{arm}",
        "arch_key": f"D51_{arm}",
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


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=str, required=True, choices=tuple(ARM_SPECS.keys()))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--val-batch-size", type=int, default=64)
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
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    spec = ARM_SPECS[args.arm]
    if args.total_steps is None:
        args.total_steps = COMBO_TOTAL_STEPS if args.benchmark == "combination" else CHAIN_TOTAL_STEPS
    if args.val_every_steps is None:
        args.val_every_steps = COMBO_VAL_EVERY if args.benchmark == "combination" else CHAIN_VAL_EVERY
    if args.micro_batch_size is None:
        args.micro_batch_size = _default_micro_batch_size(args.arm, args.benchmark)

    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else arm_policy_dir(args.arm, args.benchmark, args.seed)
    )
    if (out_dir / "best.pt").is_file() and (out_dir / "reader_diagnostics.json").is_file() and not args.overwrite:
        print(f"[D5.1 Train] Skipping already completed {args.arm}/{args.benchmark} -> {out_dir}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_start = time.monotonic()
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    seed_everything(args.seed)
    bank = D5AsymmetricS5Bank(
        benchmark=args.benchmark,
        demo_mode="chunk_32",
        chunk_cache_path=D3_CELL_REUSE_CHUNK_CACHE,
        device=device,
        p4x4_cache_dir=args.p4x4_cache_dir,
        self_ratio=args.self_ratio,
        seed=args.seed,
    )

    seed_everything(args.seed + 100)
    policy = D51DualScalePolicy(
        action_normalizer=bank.action_normalizer,
        arch_mode=spec["arch_mode"],
        latent_slots=NUM_SPATIAL_TOKENS,
        reader_dim=READER_DIM,
        reader_heads=READER_HEADS,
        reader_layers=READER_LAYERS,
        cond_proj_dim=COND_PROJ_DIM,
        local_detail_dim=LOCAL_DETAIL_DIM,
        local_detail_heads=LOCAL_DETAIL_HEADS,
        local_detail_gate_init=LOCAL_DETAIL_GATE_INIT,
        unet_down_dims=UNET_DOWN_DIMS,
        dropout=args.dropout,
        use_query_in_norm=True,
        use_demo_in_norm=True,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm=True,
        max_params_limit=MAX_PARAMS_LIMIT,
    ).to(device)
    param_summary = policy.parameter_summary()
    print(policy.format_parameter_table(), flush=True)

    seed_everything(args.seed + 1000)
    trainable_params = [param for param in policy.parameters() if param.requires_grad]

    total_steps = int(args.total_steps)
    val_every = int(args.val_every_steps)
    warmup_steps = min(int(args.warmup_steps), max(1, total_steps // 10))
    n_accum = args.batch_size // args.micro_batch_size
    assert args.batch_size % args.micro_batch_size == 0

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
        "experiment": f"d5_1_{args.arm}",
        "arm": str(args.arm),
        "arch_mode": str(spec["arch_mode"]),
        "label": str(spec["label"]),
        "benchmark": str(args.benchmark),
        "demo_mode": "chunk_32",
        "chunk_cache_path": str(D3_CELL_REUSE_CHUNK_CACHE.resolve()),
        "encoder_ckpt_path": str(D3_CELL_REUSE_ENCODER_CKPT.resolve()),
        "reader_grid": int(policy.reader_grid),
        "skip_grid": int(policy.skip_grid),
        "use_local_detail": bool(policy.use_local_detail),
        "local_detail_dim": int(LOCAL_DETAIL_DIM),
        "local_detail_heads": int(LOCAL_DETAIL_HEADS),
        "local_detail_gate_init": float(LOCAL_DETAIL_GATE_INIT),
        "latent_slots": NUM_SPATIAL_TOKENS,
        "reader_dim": READER_DIM,
        "reader_heads": READER_HEADS,
        "reader_layers": READER_LAYERS,
        "cond_proj_dim": COND_PROJ_DIM,
        "global_cond_dim": int(policy.global_cond_dim),
        "use_query_in_norm": True,
        "use_demo_in_norm": True,
        "demo_alpha_init": DEFAULT_ALPHA_M_INIT,
        "use_qk_rmsnorm": True,
        "pure_diff_loss_only": True,
        "unet_down_dims": list(UNET_DOWN_DIMS),
        "policy_seed": int(args.seed),
        "action_budget_pct": 5,
        "temporal_stride": 4,
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts_s4": int(bank.num_train_samples()),
        "num_val_episodes": len(bank.val_episode_ids),
        "num_val_starts": int(bank.num_val_cross_samples()),
        "total_steps": total_steps,
        "val_every_steps": val_every,
        "batch_size": int(args.batch_size),
        "micro_batch_size": int(args.micro_batch_size),
        "grad_accum_steps": int(n_accum),
        "val_batch_size": int(args.val_batch_size),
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
        "device_name": dev_name,
    }
    atomic_write_json(config, out_dir / "config.json")
    print(
        f"[D5.1 Policy:{args.arm}/{args.benchmark}] trainable={param_summary['total_trainable']/1e6:.3f}M "
        f"steps={total_steps} bs={args.batch_size} (micro={args.micro_batch_size}x{n_accum}) "
        f"reader={policy.reader_grid}x{policy.reader_grid} skip={policy.skip_grid}x{policy.skip_grid} "
        f"local_detail={policy.use_local_detail} dev={dev_name}",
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

    policy.train()
    for global_step, pass_idx, micro_batches in bank.iter_fixed_step_microbatches(
        total_steps, args.batch_size, micro_batch_size=args.micro_batch_size
    ):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb in micro_batches:
            with amp_ctx:
                out = policy(
                    obs_16x16=mb["obs_16x16"],
                    precomputed_demo_768=mb["precomputed_demo_768"],
                    demo_pad_mask=mb["demo_pad_mask"],
                    actions_10d=mb["actions_10d"],
                    need_weights=False,
                )
                loss = out["loss"] / float(n_accum)
            loss.backward()
            step_loss += float(out["loss"].detach().item()) / float(n_accum)

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        scheduler.step()
        ema.step(trainable_params)

        acc_loss += step_loss
        acc_n += 1

        if (global_step % args.log_every == 0) and (global_step % val_every != 0) and (global_step != total_steps):
            dt = max(time.monotonic() - t_win, 1e-6)
            am_s = f" alpha_m={policy.alpha_m.item():.4f}" if policy.alpha_m is not None else ""
            g_s = (
                f" d_gate={policy.local_detail_reader.detail_gate.item():.4f}"
                if policy.local_detail_reader is not None
                else ""
            )
            peak_now = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            print(
                f"[D5.1:{args.arm}/{args.benchmark}] step={global_step}/{total_steps} (pass {pass_idx}) "
                f"act_loss={acc_loss/acc_n:.5f} lr={scheduler.get_last_lr()[0]:.2e}{am_s}{g_s} "
                f"({acc_n/dt:.2f} it/s, peak={peak_now:.1f} GiB, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )

        if (global_step % val_every == 0) or (global_step == total_steps):
            eval_idx += 1
            train_sec = time.monotonic() - t_win
            it_per_sec = acc_n / max(train_sec, 1e-6)
            t_val = time.monotonic()
            backup = [param.detach().clone() for param in trainable_params]
            ema.copy_to(trainable_params)
            val_metrics = evaluate_validation_d51(
                policy,
                bank,
                batch_size=args.val_batch_size,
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
                    policy=policy,
                    arm=args.arm,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    val_metrics=val_metrics,
                )
            if global_step == total_steps:
                _save_ckpt(
                    out_dir / "last_ema.pt",
                    policy=policy,
                    arm=args.arm,
                    eval_idx=eval_idx,
                    global_step=global_step,
                    pass_idx=pass_idx,
                    config=config,
                    val_metrics=val_metrics,
                )
            for p_param, b_param in zip(trainable_params, backup):
                p_param.data.copy_(b_param)
            policy.train()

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
                    "mean_it_per_sec": round(float(np.mean([h["it_per_sec"] for h in history])), 2),
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            ld_str = ""
            if val_metrics.get("local_detail_stats") is not None:
                lds = val_metrics["local_detail_stats"]
                ld_str = f" d_gate={lds['detail_gate']:.4f} d/z={lds['delta_to_z_std_ratio']:.3f} locH={lds['local_attn_entropy']:.2f}"
            print(
                f"[D5.1 Val:{args.arm}/{args.benchmark}] step={global_step}/{total_steps} ({it_per_sec:.2f} it/s) "
                f"tr_act={tr_act:.5f} val_cross_mse10={cur_mse:.5f} "
                f"self={val_metrics['ddim']['self']['action10_mse']:.5f} "
                f"wrong_r={val_metrics['wrong_demo_ratio']:.3f}x "
                f"nodemo_r={val_metrics['no_demo_ratio']:.3f}x "
                f"h/z={val_metrics['h_to_z_std_ratio']:.3f} "
                f"grip={100*val_metrics['ddim']['cross']['grip_sign_acc']:.2f}% "
                f"max_w={val_metrics['losses']['max_w']:.4f} "
                f"sink={val_metrics['losses']['sink_mass']:.4f} alpha_m={val_metrics['alpha_m']:.4f}"
                f"{ld_str} {'*BEST*' if is_best else ''} ({time.monotonic()-t_start:.0f}s, {peak_vram_gib:.1f} GiB)",
                flush=True,
            )
            acc_loss = 0.0
            acc_n = 0
            t_win = time.monotonic()

    # Final reader diagnostics (averaged across 4 val batches = 128 samples) + Arm C offline ablations on best.pt
    best_pl = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    policy.load_state_dict(best_pl["policy_state_dict"], strict=True)
    bc = next(bank.iter_val_batches("cross_a", 32, max_samples=32))
    diag = policy.diagnose_reader(
        obs_16x16=bc["obs_16x16"],
        precomputed_demo_768=bc["precomputed_demo_768"],
        demo_pad_mask=bc["demo_pad_mask"],
        actions_10d=bc["actions_10d"],
    )
    atomic_write_json(diag, out_dir / "reader_diagnostics.json")

    if policy.use_local_detail:
        abl = {
            "baseline": best_val_snapshot,
            "disable_local_detail": evaluate_validation_d51(
                policy,
                bank,
                batch_size=args.val_batch_size,
                ddim_max_samples=args.val_ddim_samples,
                val_seed=args.val_seed,
                use_bf16=True,
                disable_local_detail=True,
            ),
            "shuffle_query_cell": evaluate_validation_d51(
                policy,
                bank,
                batch_size=args.val_batch_size,
                ddim_max_samples=args.val_ddim_samples,
                val_seed=args.val_seed,
                use_bf16=True,
                shuffle_local_query="cell",
            ),
            "shuffle_query_batch": evaluate_validation_d51(
                policy,
                bank,
                batch_size=args.val_batch_size,
                ddim_max_samples=args.val_ddim_samples,
                val_seed=args.val_seed,
                use_bf16=True,
                shuffle_local_query="batch",
            ),
        }
        atomic_write_json(abl, out_dir / "arm_c_offline_ablations.json")
        print(
            f"[D5.1 Arm C Offline Ablations | {args.benchmark}] "
            f"base_mse={abl['baseline']['ddim']['cross']['action10_mse']:.5f} "
            f"no_detail_mse={abl['disable_local_detail']['ddim']['cross']['action10_mse']:.5f} "
            f"shuf_cell_mse={abl['shuffle_query_cell']['ddim']['cross']['action10_mse']:.5f} "
            f"shuf_batch_mse={abl['shuffle_query_batch']['ddim']['cross']['action10_mse']:.5f}",
            flush=True,
        )

    print(
        f"[D5.1 DONE | {args.arm}/{args.benchmark}] best_val_cross_mse10={best_val_mse:.5f} @step={best_step} "
        f"wrong_r={best_val_snapshot['wrong_demo_ratio']:.3f}x nodemo_r={best_val_snapshot['no_demo_ratio']:.3f}x "
        f"h/z={best_val_snapshot['h_to_z_std_ratio']:.3f} ent={diag['mean_attn_entropy']:.3f} "
        f"sink={best_val_snapshot['losses']['sink_mass']:.4f} in {(time.monotonic()-t_start)/60:.1f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
