"""E33 Pretraining Engine — Exact E29 `B_reuse` + Single Global Geometric Regularizer on `z_op`.

Strict Experimental Controls (100% matched to E29 `B_reuse`):
  1. Bit-identical `LocalBehaviorEncoder` (42.55M) & `URBEModel` initialization per seed.
  2. Bit-identical unlabeled 13,995-video minibatch stream (`RichPairedBatchSampler`,
     `within_ep_frac=0.5`, `assert batch["actions_10d"] is None` every single step!).
  3. Identical Cross-Demo Reuse (`lambda_reuse=0.25`), CV-Geo (`lambda_vid=0.25`),
     Op/Res split (`op_dim=384`), CLIP cache, training budget (`total_steps=32184`),
     optimizer (`AdamW lr=2e-4, betas=(0.95,0.999), wd=1e-5`), cosine LR + 5% warmup,
     grad clip `0.5`, EMA decay `0.999`, and `rel_warmup_steps=500`.
  4. ZERO action supervision, ZERO compatibility head, ZERO visual augmentation,
     ZERO new datasets, ZERO architecture changes.
  5. Adds strictly ONE geometric regularizer on `z_op` (1536D):
       - `B_mean`   : `L_mean = || mean(z_op_normalized) ||^2`
       - `C_unif`   : `L_uni = log E_{i != j}[exp(-t * ||z_i - z_j||^2)]`
       - `D_vicreg` : Full-1536D VICReg Variance + Covariance regularization.
  6. Always evaluates the final `last_ema.pt` (identical to E29/E32 — zero test-set selection!).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e16.video_relations import RichPairedBatchSampler, VideoMotionLocalBank
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e18.pretrain_e18 import evaluate_e18_video_validation
from e29.model import E29BehaviorModel

from . import (
    CV_GEO_CCA_CKPT,
    DEFAULT_DENSE_CACHE_DIR,
    E5_CACHE_DIR,
    FULL_PRETRAIN_STEPS,
    GROUP_SPECS,
    MOTION_CACHE_DIR,
    OP_DIM,
    TRAIN_GROUPS,
    encoder_run_dir,
    ensure_dirs,
)
from .regularizers import compute_e33_geo_reg_loss


def _save_e33_snapshot(
    model: E29BehaviorModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e33_{config['group_key']}_s{config['seed']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in model.local_encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": config,
        "val_metrics": val_m,
    }
    if model.reuse_module is not None:
        payload["reuse_module"] = {
            k: v.detach().cpu()
            for k, v in model.reuse_module.state_dict().items()
            if not k.startswith("queue_")
        }
    atomic_torch_save(payload, out_path)


def run_e33_pretraining(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = GROUP_SPECS[args.group]
    assert not spec.is_e29_ref, f"Group {args.group} is a pre-existing E29 reference; only train {TRAIN_GROUPS}"

    run_dir = Path(args.output_dir) if args.output_dir is not None else encoder_run_dir(spec.key, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E33 Pretrain] Skipping completed run: {run_dir}", flush=True)
        return run_dir / "last_ema.pt"

    seed_everything(args.seed)
    t0 = time.monotonic()
    bank = VideoMotionLocalBank(
        e5_cache_dir=args.e5_cache_dir,
        dense_cache_dir=args.dense_cache_dir,
        motion_cache_dir=args.motion_cache_dir,
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        seed=args.seed,
        train_episode_fraction=1.0,
        subset_seed=args.seed,
    )
    print(
        f"[E33:{spec.key}/s{args.seed}] V100 bank ready: eps={len(bank.kept_train_episode_ids):,}, "
        f"starts={bank.num_train_samples():,}, dev={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    cv_ckpt = Path(args.cv_geo_ckpt)
    if not cv_ckpt.is_file():
        raise FileNotFoundError(f"LinearCVCCA checkpoint not found: {cv_ckpt}")
    cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
    cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
    cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
    for p in cv_geo_enc.parameters():
        p.requires_grad_(False)

    # Bit-identical E29 B_reuse initialization per seed!
    model = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=args.seed,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)
    assert model.compat_head is None
    assert model.reuse_module is not None

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.95, 0.999),
        weight_decay=args.weight_decay,
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        model.parameters(),
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    # Bit-identical unlabeled V100 video stream matching E29 B_reuse!
    unlabeled_sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=args.seed, include_actions=False)

    config: Dict[str, Any] = {
        "experiment": "e33_behavioral_latent_geometry_regularization",
        "group_key": spec.key,
        "group_label": spec.short_label,
        "display_name": spec.display_name,
        "reg_type": spec.reg_type,
        "lambda_geo_reg": float(args.lambda_geo_reg),
        "unif_t": float(args.unif_t),
        "vic_std_target": float(args.vic_std_target),
        "vic_cov_weight": float(args.vic_cov_weight),
        "use_reuse": True,
        "use_compat": False,
        "uses_u95_actions": False,
        "uses_u95_task_or_layout": False,
        "s5_split": "none",
        "s5_action_supervision": False,
        "cv_geo_ckpt": str(cv_ckpt),
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": float(args.lambda_reuse),
        "lambda_compat": 0.0,
        "lambda_reg": 0.0,
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts": bank.num_train_samples(),
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "rel_warmup_steps": int(args.rel_warmup_steps),
        "clip_grad_norm": float(args.clip_grad_norm),
        "ema_decay": float(args.ema_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "total_pretrain_params": sum(p.numel() for p in model.parameters()),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[E33:{spec.key}/s{args.seed}] Params: enc={config['encoder_params']/1e6:.2f}M, "
        f"total={config['total_pretrain_params']/1e6:.2f}M | reg={spec.reg_type} "
        f"lambda_geo_reg={args.lambda_geo_reg} (t={args.unif_t}, std={args.vic_std_target}, cov={args.vic_cov_weight}) | "
        f"steps={total_steps}",
        flush=True,
    )

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type=device.type, enabled=False)
    )

    def _inf_batches() -> Iterator[Dict[str, Optional[torch.Tensor]]]:
        ep = 1
        while True:
            yield from unlabeled_sampler.iter_batches(ep, args.batch_size)
            ep += 1

    batch_iter = _inf_batches()
    step = 0
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = []
    wt0 = time.monotonic()
    acc = {"lam": 0.0, "vid": 0.0, "reu": 0.0, "geo_reg": 0.0, "tot": 0.0, "aniso": 0.0}
    acc_n = 0

    while step < total_steps:
        model.train()
        batch = next(batch_iter)
        assert batch["actions_10d"] is None, "Action tensor leaked into unlabeled video stream!"
        step += 1

        warm = (
            step / float(args.rel_warmup_steps)
            if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps)
            else 1.0
        )
        cur_lvid = float(args.lambda_vid) * warm
        cur_lreu = float(args.lambda_reuse) * warm
        cur_lgeo = float(args.lambda_geo_reg) * warm

        optimizer.zero_grad(set_to_none=True)

        with amp_ctx:
            b_u = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])

        lam_loss, stats = model.urbe.compute_lam_loss(
            b_u, batch["clip_rgb"], batch["clip_pad_mask"], None
        )

        vid_loss = b_u.new_zeros(())
        if cur_lvid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            z_op_u = b_u[:, :, : model.op_dim]
            vid_loss, vs = compute_weighted_displacement_loss(z_op_u, u_cv, pair_weights=pw)
            stats.update({f"geo_{k}": v for k, v in vs.items()})
        else:
            z_op_u = b_u[:, :, : model.op_dim]

        do_cyc = step > args.rel_warmup_steps
        do_eq = step > args.rel_warmup_steps
        z_reuse = b_u[:, :, : model.urbe.reuse_dim]
        reu_loss, rs = model.reuse_module.forward_loss(
            z_reuse,
            z_reuse,
            batch["clip_rgb"],
            batch["clip_pad_mask"],
            batch["ep_ids"],
            task_ids=None,
            clip_motion=None,
            encoder_fn=model.encode_local_behavior if do_cyc else None,
            extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
            use_cycle=do_cyc,
            use_equiv=do_eq,
        )
        stats.update(rs)

        # Single E33 global geometric regularizer acting strictly on z_op (1536D)
        geo_reg_loss, gr_stats = compute_e33_geo_reg_loss(
            spec.reg_type,
            z_op_u,
            unif_t=args.unif_t,
            vic_std_target=args.vic_std_target,
            vic_cov_weight=args.vic_cov_weight,
        )
        stats.update(gr_stats)

        total_loss = (
            lam_loss
            + cur_lvid * vid_loss
            + cur_lreu * reu_loss
            + cur_lgeo * geo_reg_loss
        )
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

        acc["lam"] += float(lam_loss.item())
        acc["vid"] += float(vid_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["geo_reg"] += float(geo_reg_loss.item())
        acc["tot"] += float(total_loss.item())
        if "geo_reg_batch_aniso" in gr_stats:
            acc["aniso"] += float(gr_stats["geo_reg_batch_aniso"].item())
        acc_n += 1

        need_eval = (step % args.eval_every == 0) or (step == total_steps)
        if need_eval:
            dt = time.monotonic() - wt0
            ema.store(model.parameters())
            ema.copy_to(model.parameters())
            val_m = evaluate_e18_video_validation(model.urbe, bank, device)
            if val_m["val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["val_dv_mse"]
                best_step = step
                _save_e33_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_e33_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(model.parameters())

            rec = {
                "step": step,
                "train": {
                    "lam_loss": acc["lam"] / max(acc_n, 1),
                    "vid_loss": acc["vid"] / max(acc_n, 1),
                    "reuse_loss": acc["reu"] / max(acc_n, 1),
                    "geo_reg_loss": acc["geo_reg"] / max(acc_n, 1),
                    "batch_aniso": acc["aniso"] / max(acc_n, 1),
                    "total_loss": acc["tot"] / max(acc_n, 1),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                    "stats": {k: float(v.item()) for k, v in stats.items()},
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_dv_mse": best_dv_mse, "history": history},
                run_dir / "metrics.json",
            )
            print(
                f"[E33:{spec.key}/s{args.seed} {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} "
                f"reu={rec['train']['reuse_loss']:.4f} reg={rec['train']['geo_reg_loss']:.4f} "
                f"aniso={rec['train']['batch_aniso']:.4f} | dv_r2={val_m['val_dv_r2']:.4f} "
                f"erank(f/op/rs)={val_m['erank_full']:.1f}/{val_m['erank_op']:.1f}/{val_m['erank_res']:.1f} "
                f"| {rec['train']['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            for k in acc:
                acc[k] = 0.0
            acc_n = 0

    print(f"[E33:{spec.key}/s{args.seed}] Done -> {run_dir / 'last_ema.pt'}", flush=True)
    return run_dir / "last_ema.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", type=str, required=True, choices=list(TRAIN_GROUPS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--lambda-geo-reg", type=float, required=True)
    p.add_argument("--unif-t", type=float, default=2.0)
    p.add_argument("--vic-std-target", type=float, default=1.0)
    p.add_argument("--vic-cov-weight", type=float, default=0.04)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_CCA_CKPT)
    p.add_argument("--e5-cache-dir", type=Path, default=E5_CACHE_DIR)
    p.add_argument("--dense-cache-dir", type=Path, default=DEFAULT_DENSE_CACHE_DIR)
    p.add_argument("--motion-cache-dir", type=Path, default=MOTION_CACHE_DIR)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--eval-every", type=int, default=4023)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_e33_pretraining(parse_args())
