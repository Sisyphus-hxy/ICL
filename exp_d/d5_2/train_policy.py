#!/usr/bin/env python3
"""Unified Downstream 5% S5 Policy Trainer for D5.2 (`exp_d/d5_2/train_policy.py`).

Supports ALL 7 models under strictly matched hyperparameters (imported directly from `exp_d.d2`):
  - `base_q4`       (`Q4RawS4Policy`, Q4x4 query + raw 4x4 stride-4 demo, NO Behavior Encoder)
  - `lam_base`      (`D2CompactPolicy`, Q4x4 query + frozen DINO-32 Base 32x768 chunks)
  - `d2_e38b`       (`D2CompactPolicy`, Q4x4 query + frozen D2 E38-B 32x768 chunks)
  - `d3_cell_reuse` (`D2CompactPolicy`, Q4x4 query + frozen D3-CellReuse 32x768 chunks)
  - `d43_unified`   (`D2CompactPolicy`, Q4x4 query + frozen D4.3-Unified 32x768 chunks)
  - `d44_arm_a`     (`D2CompactPolicy`, Q4x4 query + frozen D4.4 Arm A 32x768 chunks)
  - `d51_c`         (`D51DualScalePolicy(arm_c)`, Q4+64D LocalDetail + frozen D3-CellReuse chunks)

Sampling modes:
  - `--sampling uniform`        : Original uniform random sampling (used to complete `base_q4` baseline).
  - `--sampling event_balanced` : D5.2-B 50% uniform / 25% grasp-near / 25% release-near sampling
                                  preserving exact episode & task sampling distributions.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
from exp_d.d2.downstream_bank import D2FrozenChunkS5Bank
from exp_d.d2.policy import D2CompactPolicy
from exp_d.d5.data_bank import D5AsymmetricS5Bank
from exp_d.d5_1.policy import D51DualScalePolicy

from exp_d.d5_2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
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
    MODEL_SPECS,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DOWN_DIMS,
    ensure_dirs,
    policy_dir,
)
from exp_d.d5_2.event_bank import EventBalancedBatchIterator, Q4RawS4S5Bank
from exp_d.d5_2.policy import Q4RawS4Policy


def _slice_batch(batch: Dict[str, torch.Tensor], lo: int, hi: int) -> Dict[str, torch.Tensor]:
    return {k: v[lo:hi] for k, v in batch.items()}


@torch.inference_mode()
def evaluate_validation(
    policy: torch.nn.Module,
    bank: Any,
    *,
    policy_kind: str,
    batch_size: int = 64,
    ddim_max_samples: int = DEFAULT_VAL_DDIM_SAMPLES,
    val_seed: int = DEFAULT_VAL_SEED,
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

    is_d51 = (policy_kind == "d51_arm_c")
    obs_key = "obs_16x16" if is_d51 else "obs_4x4"
    mask_key = "demo_pad_mask" if is_d51 else "chunk_pad_mask"

    cur = 0
    for bc, bs, bw in zip(it_c, it_s, it_w):
        B = len(bc[obs_key])
        z0 = all_init_noise[cur : cur + B].to(device, non_blocking=True)
        dn = all_diff_noise[cur : cur + B].to(device, non_blocking=True)
        dp = all_diff_pertub[cur : cur + B].to(device, non_blocking=True)
        dt = all_diff_t[cur : cur + B].to(device, non_blocking=True)
        cur += B

        with amp_ctx:
            if is_d51:
                cl = policy.compute_loss(
                    obs_16x16=bc["obs_16x16"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    demo_pad_mask=bc["demo_pad_mask"],
                    actions_10d=bc["actions_10d"],
                    noise=dn,
                    pertub=dp,
                    timesteps=dt,
                    need_weights=True,
                )
                oc = policy.predict_action(
                    bc["obs_16x16"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    demo_pad_mask=bc["demo_pad_mask"],
                    init_noise=z0,
                )
                os_ = policy.predict_action(
                    bs["obs_16x16"],
                    precomputed_demo_768=bs["precomputed_demo_768"],
                    demo_pad_mask=bs["demo_pad_mask"],
                    init_noise=z0,
                )
                ow = policy.predict_action(
                    bw["obs_16x16"],
                    precomputed_demo_768=bw["precomputed_demo_768"],
                    demo_pad_mask=bw["demo_pad_mask"],
                    init_noise=z0,
                )
                on = policy.predict_action(
                    bc["obs_16x16"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    demo_pad_mask=bc["demo_pad_mask"],
                    init_noise=z0,
                    no_demo=True,
                )
            else:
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
                on = policy.predict_action(
                    bc["obs_4x4"],
                    precomputed_demo_768=bc["precomputed_demo_768"],
                    chunk_pad_mask=bc["chunk_pad_mask"],
                    init_noise=z0,
                    no_demo=True,
                )

        act_loss_sum += float(cl["action_loss"].item()) * B
        w = cl["weights"].float()
        max_w_sum += float(w.max(dim=-1).values.sum().item())
        sink_sum += float(cl["sink_mass"].float().sum().item())
        count += B

        preds["cross"].append(oc["action_10d"].float().cpu().numpy())
        preds["self"].append(os_["action_10d"].float().cpu().numpy())
        preds["wrong_demo"].append(ow["action_10d"].float().cpu().numpy())
        preds["no_demo"].append(on["action_10d"].float().cpu().numpy())
        gts.append(bc["actions_10d"].float().cpu().numpy())

    gt_all = np.concatenate(gts, axis=0)
    m_cross = _action_metrics(np.concatenate(preds["cross"], axis=0), gt_all)
    m_self = _action_metrics(np.concatenate(preds["self"], axis=0), gt_all)
    m_wrong = _action_metrics(np.concatenate(preds["wrong_demo"], axis=0), gt_all)
    m_no = _action_metrics(np.concatenate(preds["no_demo"], axis=0), gt_all)

    eps = 1e-12
    alpha_val = float(policy.alpha_m.detach().item()) if policy.alpha_m is not None else 1.0
    out: Dict[str, Any] = {
        "n_val": int(count),
        "val_action_loss": round(act_loss_sum / max(1, count), 6),
        "val_cross_mse10": round(m_cross["action10_mse"], 6),
        "val_cross_pos_l2": round(m_cross["pos_l2"], 6),
        "val_cross_grip_acc": round(m_cross["grip_sign_acc"], 6),
        "val_self_mse10": round(m_self["action10_mse"], 6),
        "val_wrong_mse10": round(m_wrong["action10_mse"], 6),
        "val_no_demo_mse10": round(m_no["action10_mse"], 6),
        "wrong_over_cross": round(m_wrong["action10_mse"] / max(m_cross["action10_mse"], eps), 4),
        "no_demo_over_cross": round(m_no["action10_mse"] / max(m_cross["action10_mse"], eps), 4),
        "val_mean_max_w": round(max_w_sum / max(1, count), 5),
        "val_sink_mass": round(sink_sum / max(1, count), 5),
        "alpha_m": round(alpha_val, 5),
    }
    if is_d51 and getattr(policy, "detail_gate", None) is not None:
        out["detail_gate"] = round(float(policy.detail_gate.detach().item()), 5)
    return out


def _default_micro_batch_size(model_key: str, benchmark: str) -> int:
    if model_key == "base_q4" and benchmark == "chain":
        return 128
    return 256


def build_bank_and_policy(
    model_key: str,
    benchmark: str,
    device: torch.device,
    seed: int,
    self_ratio: float,
    dropout: float,
):
    spec = MODEL_SPECS[model_key]
    kind = spec["policy_kind"]

    if kind == "q4_raw_s4":
        bank = Q4RawS4S5Bank(
            benchmark=benchmark,
            device=device,
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            self_ratio=self_ratio,
            seed=seed,
        )
        policy = Q4RawS4Policy(
            action_normalizer=bank.action_normalizer,
            latent_slots=NUM_SPATIAL_TOKENS,
            reader_dim=READER_DIM,
            reader_heads=READER_HEADS,
            reader_layers=READER_LAYERS,
            cond_proj_dim=COND_PROJ_DIM,
            unet_down_dims=UNET_DOWN_DIMS,
            dropout=dropout,
            use_query_in_norm=True,
            use_demo_in_norm=True,
            demo_alpha_init=DEFAULT_ALPHA_M_INIT,
            use_qk_rmsnorm=True,
            max_params_limit=MAX_PARAMS_LIMIT,
        ).to(device)
    elif kind == "d2_q4":
        bank = D2FrozenChunkS5Bank(
            benchmark=benchmark,
            chunk_cache_path=spec["chunk_cache"],
            device=device,
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            self_ratio=self_ratio,
            seed=seed,
        )
        policy = D2CompactPolicy(
            action_normalizer=bank.action_normalizer,
            latent_slots=NUM_SPATIAL_TOKENS,
            reader_dim=READER_DIM,
            reader_heads=READER_HEADS,
            reader_layers=READER_LAYERS,
            cond_proj_dim=COND_PROJ_DIM,
            unet_down_dims=UNET_DOWN_DIMS,
            dropout=dropout,
            use_query_in_norm=True,
            use_demo_in_norm=True,
            demo_alpha_init=DEFAULT_ALPHA_M_INIT,
            use_qk_rmsnorm=True,
            max_params_limit=MAX_PARAMS_LIMIT,
        ).to(device)
    elif kind == "d51_arm_c":
        bank = D5AsymmetricS5Bank(
            benchmark=benchmark,
            demo_mode="chunk_32",
            chunk_cache_path=spec["chunk_cache"],
            device=device,
            p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
            self_ratio=self_ratio,
            seed=seed,
        )
        policy = D51DualScalePolicy(
            action_normalizer=bank.action_normalizer,
            arch_mode="arm_c",
            latent_slots=NUM_SPATIAL_TOKENS,
            reader_dim=READER_DIM,
            reader_heads=READER_HEADS,
            reader_layers=READER_LAYERS,
            cond_proj_dim=COND_PROJ_DIM,
            unet_down_dims=UNET_DOWN_DIMS,
            dropout=dropout,
            use_query_in_norm=True,
            use_demo_in_norm=True,
            demo_alpha_init=DEFAULT_ALPHA_M_INIT,
            use_qk_rmsnorm=True,
            local_detail_dim=LOCAL_DETAIL_DIM,
            local_detail_heads=LOCAL_DETAIL_HEADS,
            local_detail_gate_init=LOCAL_DETAIL_GATE_INIT,
            max_params_limit=MAX_PARAMS_LIMIT,
        ).to(device)
    else:
        raise ValueError(f"Unsupported policy_kind={kind!r}")

    return bank, policy, kind


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_SPECS.keys()))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--sampling", type=str, required=True, choices=("uniform", "event_balanced"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--self-ratio", type=float, default=DEFAULT_SELF_RATIO)
    p.add_argument("--val-batch-size", type=int, default=64)
    p.add_argument("--val-ddim-samples", type=int, default=DEFAULT_VAL_DDIM_SAMPLES)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    ensure_dirs()
    out_dir = args.out_dir if args.out_dir is not None else policy_dir(args.model, args.benchmark, args.sampling, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "train_summary.json"
    best_path = out_dir / "best.pt"
    if summary_path.is_file() and best_path.is_file() and not args.overwrite:
        print(f"[D5.2 Train] Skipping completed {args.model}/{args.benchmark}/{args.sampling} ({out_dir})", flush=True)
        return

    total_steps = (
        int(args.total_steps)
        if args.total_steps is not None
        else (COMBO_TOTAL_STEPS if args.benchmark == "combination" else CHAIN_TOTAL_STEPS)
    )
    val_every = (
        int(args.val_every)
        if args.val_every is not None
        else (COMBO_VAL_EVERY if args.benchmark == "combination" else CHAIN_VAL_EVERY)
    )
    micro_bs = (
        int(args.micro_batch_size)
        if args.micro_batch_size is not None
        else _default_micro_batch_size(args.model, args.benchmark)
    )
    assert args.batch_size % micro_bs == 0, f"batch_size {args.batch_size} not divisible by micro_bs {micro_bs}"
    grad_accum = args.batch_size // micro_bs

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed_everything(args.seed)
    t_start = time.monotonic()

    bank, policy, policy_kind = build_bank_and_policy(
        model_key=args.model,
        benchmark=args.benchmark,
        device=device,
        seed=args.seed,
        self_ratio=args.self_ratio,
        dropout=args.dropout,
    )
    ps = policy.parameter_summary()
    print(
        f"[D5.2 Train:{args.model}/{args.benchmark}/{args.sampling}] "
        f"kind={policy_kind} trainable={ps['total_trainable']:,} "
        f"steps={total_steps} bs={args.batch_size} (micro={micro_bs}x{grad_accum}) "
        f"lr={args.lr} ema={args.ema_decay} dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
    )

    eb_iter: EventBalancedBatchIterator | None = None
    if args.sampling == "event_balanced":
        eb_iter = EventBalancedBatchIterator(bank)
        init_audit = eb_iter.get_sampling_audit()
        print(
            f"[D5.2 EventBalanced] uniform={init_audit['uniform_phase_frac']} -> "
            f"expected_eb={init_audit['expected_eb_phase_frac']} "
            f"(grasps={init_audit['dataset_events']['total_grasps']}, "
            f"releases={init_audit['dataset_events']['total_releases']})",
            flush=True,
        )
        batch_stream = eb_iter.iter_fixed_step_batches(total_steps=total_steps, batch_size=args.batch_size)
    else:
        batch_stream = bank.iter_fixed_step_batches(total_steps=total_steps, batch_size=args.batch_size)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    ema = EMAModel(
        trainable_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        foreach=True,
    ).to(device)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=args.min_lr / args.lr,
    )

    spec = MODEL_SPECS[args.model]
    cfg: Dict[str, Any] = {
        "exp": "d5_2",
        "model_key": args.model,
        "label": spec["label"],
        "arch_group": spec["arch_group"],
        "policy_kind": policy_kind,
        "demo_mode": spec["demo_mode"],
        "sampling": args.sampling,
        "benchmark": args.benchmark,
        "seed": args.seed,
        "total_steps": total_steps,
        "val_every": val_every,
        "batch_size": args.batch_size,
        "micro_batch_size": micro_bs,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "ema_decay": args.ema_decay,
        "dropout": args.dropout,
        "self_ratio": args.self_ratio,
        "latent_slots": NUM_SPATIAL_TOKENS,
        "reader_dim": READER_DIM,
        "reader_heads": READER_HEADS,
        "reader_layers": READER_LAYERS,
        "cond_proj_dim": COND_PROJ_DIM,
        "unet_down_dims": list(UNET_DOWN_DIMS),
        "use_query_in_norm": True,
        "use_demo_in_norm": True,
        "demo_alpha_init": DEFAULT_ALPHA_M_INIT,
        "use_qk_rmsnorm": True,
        "encoder_ckpt": str(spec["encoder_ckpt"]) if spec["encoder_ckpt"] else None,
        "chunk_cache": str(spec["chunk_cache"]) if spec["chunk_cache"] else None,
        "trainable_params": int(ps["total_trainable"]),
    }
    if policy_kind == "d51_arm_c":
        cfg.update(
            {
                "arch_mode": "arm_c",
                "local_detail_dim": LOCAL_DETAIL_DIM,
                "local_detail_heads": LOCAL_DETAIL_HEADS,
                "local_detail_gate_init": LOCAL_DETAIL_GATE_INIT,
            }
        )

    is_d51 = (policy_kind == "d51_arm_c")
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    def _save_ckpt(path: Path, step: int, best_mse: float, last_val: Dict[str, Any]) -> None:
        # Caller must already have EMA weights copied onto `policy`!
        payload = {
            "step": int(step),
            "best_val_cross_mse10": float(best_mse),
            "last_val": last_val,
            "config": cfg,
            "action_normalizer": {
                "scale": bank.action_normalizer.scale.detach().cpu(),
                "offset": bank.action_normalizer.offset.detach().cpu(),
            },
            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
        }
        atomic_torch_save(payload, path)

    eval_history: List[Dict[str, Any]] = []
    best_mse = float("inf")
    best_step = 0
    best_val: Dict[str, Any] = {}
    loss_acc = 0.0
    loss_n = 0
    t_log = time.monotonic()

    policy.train()
    for step, pass_idx, batch in batch_stream:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc_i in range(grad_accum):
            mb = batch if grad_accum == 1 else _slice_batch(batch, acc_i * micro_bs, (acc_i + 1) * micro_bs)
            with amp_ctx:
                if is_d51:
                    out = policy.compute_loss(
                        obs_16x16=mb["obs_16x16"],
                        precomputed_demo_768=mb["precomputed_demo_768"],
                        demo_pad_mask=mb["demo_pad_mask"],
                        actions_10d=mb["actions_10d"],
                    )
                else:
                    out = policy.compute_loss(
                        obs_4x4=mb["obs_4x4"],
                        precomputed_demo_768=mb["precomputed_demo_768"],
                        chunk_pad_mask=mb["chunk_pad_mask"],
                        actions_10d=mb["actions_10d"],
                    )
                loss = out["loss"] / grad_accum
            loss.backward()
            step_loss += float(out["loss"].item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()
        scheduler.step()
        ema.step(trainable_params)

        loss_acc += step_loss
        loss_n += 1

        if step % args.log_every == 0 or step == 1:
            dt = max(1e-6, time.monotonic() - t_log)
            its = loss_n / dt
            lr_now = optimizer.param_groups[0]["lr"]
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"  step {step:5d}/{total_steps} (pass {pass_idx:2d}) | "
                f"loss={loss_acc/loss_n:.5f} | lr={lr_now:.2e} | {its:.2f} it/s | peak={vram_gb:.2f} GiB",
                flush=True,
            )
            loss_acc = 0.0
            loss_n = 0
            t_log = time.monotonic()

        if step % val_every == 0 or step == total_steps:
            t_v = time.monotonic()
            backup = [p.detach().clone() for p in trainable_params]
            ema.copy_to(trainable_params)
            vm = evaluate_validation(
                policy,
                bank,
                policy_kind=policy_kind,
                batch_size=args.val_batch_size,
                ddim_max_samples=args.val_ddim_samples,
                val_seed=DEFAULT_VAL_SEED,
            )
            vm["step"] = int(step)
            vm["pass_idx"] = int(pass_idx)
            vm["val_sec"] = round(time.monotonic() - t_v, 1)
            eval_history.append(vm)
            is_best = vm["val_cross_mse10"] < best_mse
            if is_best:
                best_mse = float(vm["val_cross_mse10"])
                best_step = int(step)
                best_val = dict(vm)
                _save_ckpt(best_path, step, best_mse, vm)
            if step == total_steps:
                _save_ckpt(out_dir / "last.pt", total_steps, best_mse, vm)
            for p_param, b_param in zip(trainable_params, backup):
                p_param.data.copy_(b_param)
            del backup
            print(
                f"  [VAL @{step:5d}] cross={vm['val_cross_mse10']:.5f} (best={best_mse:.5f}@{best_step}) "
                f"W/C={vm['wrong_over_cross']:.3f}x ND/C={vm['no_demo_over_cross']:.3f}x "
                f"grip={vm['val_cross_grip_acc']*100:.2f}% max_w={vm['val_mean_max_w']:.4f} "
                f"sink={vm['val_sink_mass']:.4f} ({vm['val_sec']}s){' *BEST*' if is_best else ''}",
                flush=True,
            )
            atomic_write_json(eval_history, out_dir / "eval_history.json")
            policy.train()
            t_log = time.monotonic()

    wall_sec = time.monotonic() - t_start
    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 2) if device.type == "cuda" else 0.0
    )

    sampling_audit = eb_iter.get_sampling_audit() if eb_iter is not None else {"sampling": "uniform"}
    atomic_write_json(sampling_audit, out_dir / "sampling_audit.json")

    summary = {
        "config": cfg,
        "best_step": best_step,
        "best_val": best_val,
        "final_val": eval_history[-1] if eval_history else {},
        "wall_seconds": round(wall_sec, 1),
        "avg_it_per_sec": round(total_steps / max(wall_sec, 1e-6), 2),
        "peak_vram_gib": peak_vram_gib,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "sampling_audit": sampling_audit,
        "demo_stats": getattr(bank, "demo_stats", None),
    }
    atomic_write_json(summary, summary_path)
    print(
        f"[D5.2 Train DONE] {args.model}/{args.benchmark}/{args.sampling}: "
        f"best_mse10={best_mse:.5f}@{best_step}, wall={wall_sec/60:.1f}m, peak={peak_vram_gib:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
