#!/usr/bin/env python3
"""Train D13-RoboLab Downstream 8D DROID Policy (`DroidCompactPolicy`, ~37.6M, seed=42).

Trains an identical downstream policy across all 5 frozen Behavior Encoders:
  - `raw_125hz`     (Pure DINO 1.25Hz)
  - `lam_base`      (LIBERO-only LAM_Base)
  - `d3_cell_reuse` (LIBERO-only D3-CellReuse)
  - `d13_lam`       (LIBERO + DROID 30K D13-LAM)
  - `d13_reuse`     (LIBERO + DROID 30K D13-Reuse)

Strictly inherits D2/D3/D12/D13 downstream hyperparameters:
  - `seed=42`, `batch_size=256`, `lr=1e-4 -> 1e-6` cosine w/ 500-step warmup,
    `weight_decay=1e-6`, `grad_clip=1.0`, `EMA=0.999`, pure diffusion loss `L_diff`.
  - Gate 2 check on held-out validation split (`Val Sink <= 0.55`, `Wrong/Cross >= 1.25x`).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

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

from exp_d.d13.robolab import (
    ALL_FIVE_MODELS,
    DEFAULT_SEED,
    ROBOLAB_ACTION_DIM,
    ROBOLAB_ACTION_HORIZON,
    ROBOLAB_CACHE_DIR,
    ROBOLAB_PROPRIO_DIM,
    ensure_robolab_dirs,
    robolab_chunk_cache_path,
    robolab_policy_dir,
)
from exp_d.d13.robolab.dataset_bank import RoboLabFrozenChunkBank
from exp_d.d13.robolab.policy import DroidCompactPolicy


def _droid_action_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    mse_all = float(np.mean((pred - gt) ** 2))
    joint_mae = float(np.mean(np.abs(pred[..., :7] - gt[..., :7])))
    grip_acc = float(np.mean((pred[..., 7] > 0.5) == (gt[..., 7] > 0.5)))
    return {"action8_mse": mse_all, "joint_mae_rad": joint_mae, "grip_acc": grip_acc}


@torch.inference_mode()
def evaluate_validation_droid(
    policy: DroidCompactPolicy,
    bank: RoboLabFrozenChunkBank,
    *,
    batch_size: int = 128,
    ddim_max_samples: int = 512,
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
    n_val = min(int(ddim_max_samples), bank.num_val_samples())
    gen = torch.Generator(device="cpu").manual_seed(val_seed)
    all_init_noise = torch.randn((n_val, ROBOLAB_ACTION_HORIZON, ROBOLAB_ACTION_DIM), generator=gen)
    all_diff_noise = torch.randn((n_val, ROBOLAB_ACTION_HORIZON, ROBOLAB_ACTION_DIM), generator=gen)
    all_diff_pertub = torch.randn((n_val, ROBOLAB_ACTION_HORIZON, ROBOLAB_ACTION_DIM), generator=gen)
    all_diff_t = torch.randint(0, policy.num_train_timesteps, (n_val,), generator=gen, dtype=torch.long)

    preds: Dict[str, List[np.ndarray]] = {"cross": [], "self": [], "wrong_demo": [], "no_demo": []}
    gts: List[np.ndarray] = []
    act_loss_sum = 0.0
    max_w_sum = 0.0
    sink_sum = 0.0
    count = 0

    it_c = bank.iter_val_batches("cross", batch_size, max_samples=n_val)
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
            cl = policy.compute_loss_droid(
                obs_4x4=bc["obs_4x4"],
                proprio_8d=bc["proprio_8d"],
                actions_8d=bc["actions_8d"],
                precomputed_demo_768=bc["precomputed_demo_768"],
                chunk_pad_mask=bc["chunk_pad_mask"],
                noise=dn,
                pertub=dp,
                timesteps=dt,
                need_weights=True,
            )
            pc = policy.predict_action_droid(
                obs_4x4=bc["obs_4x4"],
                proprio_8d=bc["proprio_8d"],
                precomputed_demo_768=bc["precomputed_demo_768"],
                chunk_pad_mask=bc["chunk_pad_mask"],
                init_noise=z0,
                need_weights=True,
            )
            ps = policy.predict_action_droid(
                obs_4x4=bs["obs_4x4"],
                proprio_8d=bs["proprio_8d"],
                precomputed_demo_768=bs["precomputed_demo_768"],
                chunk_pad_mask=bs["chunk_pad_mask"],
                init_noise=z0,
            )
            pw = policy.predict_action_droid(
                obs_4x4=bw["obs_4x4"],
                proprio_8d=bw["proprio_8d"],
                precomputed_demo_768=bw["precomputed_demo_768"],
                chunk_pad_mask=bw["chunk_pad_mask"],
                init_noise=z0,
            )
            pn = policy.predict_action_droid(
                obs_4x4=bc["obs_4x4"],
                proprio_8d=bc["proprio_8d"],
                no_demo=True,
                init_noise=z0,
            )

        act_loss_sum += float(cl["act_loss"].item()) * B
        max_w_sum += float(pc["weights"].max(dim=-1).values.mean().item()) * B
        sink_sum += float(pc["sink_mass"].mean().item()) * B
        count += B

        gts.append(bc["actions_8d"].float().cpu().numpy())
        preds["cross"].append(pc["action_8d"].float().cpu().numpy())
        preds["self"].append(ps["action_8d"].float().cpu().numpy())
        preds["wrong_demo"].append(pw["action_8d"].float().cpu().numpy())
        preds["no_demo"].append(pn["action_8d"].float().cpu().numpy())

    gt_np = np.concatenate(gts, axis=0)
    m_c = _droid_action_metrics(np.concatenate(preds["cross"], axis=0), gt_np)
    m_s = _droid_action_metrics(np.concatenate(preds["self"], axis=0), gt_np)
    m_w = _droid_action_metrics(np.concatenate(preds["wrong_demo"], axis=0), gt_np)
    m_n = _droid_action_metrics(np.concatenate(preds["no_demo"], axis=0), gt_np)

    wc_ratio = m_w["action8_mse"] / max(m_c["action8_mse"], 1e-8)
    nc_ratio = m_n["action8_mse"] / max(m_c["action8_mse"], 1e-8)
    return {
        "n_val": int(count),
        "val_act_loss": round(act_loss_sum / max(count, 1), 6),
        "val_sink_mass": round(sink_sum / max(count, 1), 5),
        "val_max_w": round(max_w_sum / max(count, 1), 5),
        "cross_mse8": round(m_c["action8_mse"], 6),
        "self_mse8": round(m_s["action8_mse"], 6),
        "wrong_mse8": round(m_w["action8_mse"], 6),
        "no_demo_mse8": round(m_n["action8_mse"], 6),
        "cross_joint_mae_rad": round(m_c["joint_mae_rad"], 5),
        "cross_grip_acc": round(m_c["grip_acc"], 4),
        "wrong_over_cross": round(wc_ratio, 4),
        "nodemo_over_cross": round(nc_ratio, 4),
    }


def main() -> None:
    ensure_robolab_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, required=True, choices=ALL_FIVE_MODELS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--total-steps", type=int, default=20000)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-max-samples", type=int, default=512)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--p4x4-bank", type=Path, default=ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt")
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = args.output_dir or robolab_policy_dir(args.model, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[RoboLabPolicy] Skipping completed {args.model}/s{args.seed} ({out_dir})", flush=True)
        return

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cc_path = args.chunk_cache or robolab_chunk_cache_path(args.model, args.seed)
    assert args.p4x4_bank.is_file(), f"Missing p4x4 bank: {args.p4x4_bank}"
    assert cc_path.is_file(), f"Missing chunk cache: {cc_path}"

    bank = RoboLabFrozenChunkBank(
        p4x4_bank_path=args.p4x4_bank,
        chunk_cache_path=cc_path,
        device=device,
        seed=args.seed,
        self_ratio=DEFAULT_SELF_RATIO,
    )

    policy = DroidCompactPolicy(
        action_normalizer=bank.action_normalizer,
        proprio_normalizer=bank.proprio_normalizer,
        dropout=DEFAULT_DROPOUT,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
    ).to(device)
    n_params = policy.total_trainable_params()
    print(
        f"[RoboLabPolicy:{args.model}] trainable={n_params/1e6:.2f}M ({n_params:,}) "
        f"steps={args.total_steps} bs={args.batch_size} lr={args.lr} dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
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
        lr=args.lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=DEFAULT_WEIGHT_DECAY,
    )
    sched = get_cosine_schedule_with_min_ratio(
        opt,
        num_warmup_steps=DEFAULT_WARMUP_STEPS,
        num_training_steps=args.total_steps,
        min_lr_ratio=DEFAULT_MIN_LR / args.lr,
    )

    config = {
        "model": args.model,
        "seed": int(args.seed),
        "total_steps": int(args.total_steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "trainable_params": int(n_params),
        "action_dim": ROBOLAB_ACTION_DIM,
        "proprio_dim": ROBOLAB_PROPRIO_DIM,
        "action_horizon": ROBOLAB_ACTION_HORIZON,
        "tasks": bank.tasks,
        "p4x4_bank": str(args.p4x4_bank),
        "chunk_cache": str(cc_path),
    }
    atomic_write_json(config, out_dir / "config.json")

    rng = np.random.default_rng(args.seed + 777)
    t_start = time.monotonic()
    t_win = t_start
    loss_acc = 0.0
    n_acc = 0
    best_mse = float("inf")
    best_step = 0
    best_val: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    for step in range(1, args.total_steps + 1):
        policy.train()
        batch = bank.sample_train_batch(args.batch_size, rng)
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

        if step % args.log_every == 0 or step == 1:
            dt = max(time.monotonic() - t_win, 1e-6)
            its = n_acc / dt
            alpha_val = float(policy.alpha_m.item()) if policy.alpha_m is not None else 1.0
            print(
                f"[RLPolicy:{args.model}] step={step}/{args.total_steps} "
                f"loss={loss_acc/n_acc:.5f} lr={sched.get_last_lr()[0]:.2e} "
                f"alpha_m={alpha_val:.4f} ({its:.2f} it/s, elapsed={time.monotonic()-t_start:.0f}s)",
                flush=True,
            )
            loss_acc = 0.0
            n_acc = 0
            t_win = time.monotonic()

        if step % args.val_every == 0 or step == args.total_steps:
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            val_m = evaluate_validation_droid(policy, bank, batch_size=min(128, args.val_max_samples), ddim_max_samples=args.val_max_samples)
            history.append({"step": step, **val_m})
            print(
                f"  [VAL:{args.model} @{step}] cross_mse8={val_m['cross_mse8']:.5f} "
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
            atomic_write_json({"config": config, "best_step": best_step, "best_val": best_val, "history": history}, out_dir / "metrics.json")

    passed = (
        best_val.get("val_sink_mass", 1.0) <= GATE_DOWNSTREAM_VAL_SINK_MAX
        and best_val.get("wrong_over_cross", 0.0) >= GATE_DOWNSTREAM_WRONG_CROSS_MIN
    )
    gate = {
        "model": args.model,
        "seed": int(args.seed),
        "passed": bool(passed),
        "best_step": int(best_step),
        "best_cross_mse8": best_val.get("cross_mse8"),
        "val_sink_mass": best_val.get("val_sink_mass"),
        "wrong_over_cross": best_val.get("wrong_over_cross"),
        "nodemo_over_cross": best_val.get("nodemo_over_cross"),
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
    }
    atomic_write_json(gate, out_dir / "val_gate.json")
    print(
        f"[RoboLab Gate 2 | {args.model}] PASS={passed} | Sink={gate['val_sink_mass']} | "
        f"W/C={gate['wrong_over_cross']}x | BestMSE8={gate['best_cross_mse8']} @{best_step} ({gate['elapsed_min']}m)",
        flush=True,
    )


if __name__ == "__main__":
    main()
