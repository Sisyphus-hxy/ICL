"""E22 Exp 2 Strict Single-Variable Causal Pretraining: G2-NoCrossDemoReuse + Random-Init.

Strict single-variable causal control against E19 G2 Full (`e18/outputs/p2_g2_crossview_geo`):
  - IDENTICAL 42.55M `LocalBehaviorEncoder` architecture & seed=42 initialization.
  - IDENTICAL 13,995 unlabeled LIBERO training videos (ZERO GT actions, ZERO task metadata,
    ZERO test tasks, hard `assert batch["actions_10d"] is None` every step).
  - IDENTICAL `RichPairedBatchSampler(within_ep_frac=0.5, seed=42)`.
  - IDENTICAL Compact Manifold `URBEModel(compact_manifold=True, op_dim=384, use_reuse=False,
    match_params_no_reuse=True)` (86.09M pretrain params, matching A0 CompactLAM & >= G2 79.00M).
  - IDENTICAL Cross-View Geometry supervision (`LinearCVCCA` from `e18/outputs/cv_geo_encoder/cv_geo_cca.pt`,
    `lambda_vid=0.25`, `pw = sigmoid((agree - 0.15) / 0.20)`, `compute_weighted_displacement_loss`).
  - IDENTICAL optimization budget: 32,184 steps, bs=256, AdamW lr=2e-4, betas=(0.95, 0.999),
    wd=1e-5, warmup=5%, grad_clip=0.5, EMA=0.999, rel_warmup_steps=500.
  - SOLE REMOVED VARIABLE: Cross-Demonstration Reuse (`use_reuse=False`, `lambda_reuse=0.0`,
    removing `UnifiedReuseModule` — zero cross-demo reuse, zero cross-demo cycle, zero equiv).

Also provides `--create-random-init` to save a strictly frozen, randomly initialized
42.55M `LocalBehaviorEncoder` (`seed=42`, 0 pretraining steps) for Exp 1 & Exp 3.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, NUM_HEADS
from e9.stage1_local_model import LocalBehaviorEncoder
from e16 import MOTION_CACHE_DIR
from e16.video_relations import RichPairedBatchSampler, VideoMotionLocalBank
from e18 import CV_GEO_DIR
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e18.models import URBEModel
from e18.pretrain_e18 import _save_snapshot, evaluate_e18_video_validation

from . import E22_ENCODERS_DIR


def create_random_init_encoder(
    *,
    output_dir: Path = E22_ENCODERS_DIR / "random_init_s42",
    seed: int = 42,
) -> Path:
    """Create and save a randomly initialized 42.55M LocalBehaviorEncoder (0 pretraining steps)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "last_ema.pt"
    seed_everything(int(seed))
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
    enc.eval()
    n_params = sum(p.numel() for p in enc.parameters())
    config = {
        "regime": "random_init_zero_pretraining",
        "uses_task_metadata": False,
        "action_supervision": False,
        "init_mode": "random_init_no_video_pretraining",
        "run_name": f"random_init_s{seed}",
        "variant": "random_init",
        "lambda_vid": 0.0,
        "lambda_reuse": 0.0,
        "num_train_episodes": 0,
        "num_train_starts": 0,
        "total_steps": 0,
        "seed": int(seed),
        "encoder_params": int(n_params),
        "total_pretrain_params": int(n_params),
    }
    atomic_write_json(config, output_dir / "config.json")
    payload = {
        "stage": f"e22_random_init_s{seed}",
        "step": 0,
        "local_encoder": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
        "config": config,
        "val_metrics": {},
    }
    atomic_torch_save(payload, out_path)
    print(f"[E22 RandomInit] Saved {n_params/1e6:.2f}M encoder (seed={seed}) -> {out_path}", flush=True)
    return out_path


def run_pretrain_g2_no_reuse(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_if_done and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[E22 Pretrain] Skipping already completed run: {run_dir}", flush=True)
        return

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
        f"[E22 Pretrain:{args.run_name}] ZERO-ACTION bank ready: "
        f"eps={len(bank.kept_train_episode_ids):,}, starts={bank.num_train_samples():,}, "
        f"device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}) "
        f"in {time.monotonic()-t0:.1f}s",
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

    # Exact same URBEModel as CompactLAM / G2 with ONLY use_reuse=False!
    seed_everything(args.seed)
    model = URBEModel(
        compact_manifold=True,
        op_dim=384,
        use_reuse=False,
        predict_motion=False,
        match_params_no_reuse=True,
    ).to(device)
    assert model.reuse_module is None, "G2-NoCrossDemoReuse must have ZERO reuse_module!"

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=args.weight_decay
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

    sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=args.seed, include_actions=False)

    config: Dict[str, Any] = {
        "regime": "pure_video_only_pretraining_zero_actions_zero_task_meta",
        "uses_task_metadata": False,
        "action_supervision": False,
        "init_mode": "from_scratch_zero_action_init",
        "run_name": args.run_name,
        "variant": "g2_no_cross_demo_reuse",
        "cv_geo_ckpt": str(cv_ckpt),
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": 0.0,
        "use_reuse": False,
        "use_cycle": False,
        "use_equiv": False,
        "compact_manifold": True,
        "op_dim": 384,
        "num_train_episodes": len(bank.kept_train_episode_ids),
        "num_train_starts": bank.num_train_samples(),
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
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
        f"[E22 Pretrain:{args.run_name}] Params: encoder={config['encoder_params']/1e6:.2f}M, "
        f"total={config['total_pretrain_params']/1e6:.2f}M | lambda_vid={args.lambda_vid}, "
        f"lambda_reuse=0.0 | seed={args.seed}",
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
            yield from sampler.iter_batches(ep, args.batch_size)
            ep += 1

    batch_iter = _inf_batches()
    step = 0
    best_dv_mse = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = []
    wt0 = time.monotonic()
    acc_lam = acc_vid = acc_tot = 0.0
    acc_n = 0

    while step < total_steps:
        model.train()
        batch = next(batch_iter)
        assert batch["actions_10d"] is None, "Action tensor leaked into Pure Video-Only Pretraining!"
        step += 1

        warm = (
            step / float(args.rel_warmup_steps)
            if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps)
            else 1.0
        )
        cur_lvid = float(args.lambda_vid) * warm

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            b_t = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])

        lam_loss, rel_stats = model.compute_lam_loss(
            b_t, batch["clip_rgb"], batch["clip_pad_mask"], None
        )

        # EXACT same LinearCVCCA cross-view geometric supervision as E19 G2 Full!
        vid_loss = b_t.new_zeros(())
        if cur_lvid > 0.0:
            with torch.no_grad():
                u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])
                pw = torch.sigmoid((agree - 0.15) / 0.20)
            z_op = b_t[:, :, : model.op_dim]
            vid_loss, vs = compute_weighted_displacement_loss(z_op, u_cv, pair_weights=pw)
            rel_stats.update({f"geo_{k}": v for k, v in vs.items()})

        total_loss = lam_loss + cur_lvid * vid_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(model.parameters())

        acc_lam += float(lam_loss.item())
        acc_vid += float(vid_loss.item())
        acc_tot += float(total_loss.item())
        acc_n += 1

        if (step % args.eval_every == 0) or (step == total_steps):
            dt = time.monotonic() - wt0
            ema.store(model.parameters())
            ema.copy_to(model.parameters())
            val_m = evaluate_e18_video_validation(model, bank, device)
            if val_m["val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["val_dv_mse"]
                best_step = step
                _save_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(model.parameters())

            rec = {
                "step": step,
                "train": {
                    "lam_loss": acc_lam / max(acc_n, 1),
                    "vid_loss": acc_vid / max(acc_n, 1),
                    "reuse_loss": 0.0,
                    "total_loss": acc_tot / max(acc_n, 1),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                    "rel_stats": {k: float(v.item()) for k, v in rel_stats.items()},
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_dv_mse": best_dv_mse, "history": history},
                run_dir / "metrics.json",
            )
            print(
                f"[E22:{args.run_name} step {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} | "
                f"dv_r2={val_m['val_dv_r2']:.4f} erank(f/op/rs)="
                f"{val_m['erank_full']:.1f}/{val_m['erank_op']:.1f}/{val_m['erank_res']:.1f} | "
                f"{rec['train']['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            acc_lam = acc_vid = acc_tot = 0.0
            acc_n = 0

    print(f"[E22:{args.run_name}] Done -> {run_dir / 'last_ema.pt'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create-random-init", action="store_true")
    p.add_argument("--run-name", type=str, default="g2_no_reuse_s42")
    p.add_argument("--output-dir", type=Path, default=E22_ENCODERS_DIR / "g2_no_reuse_s42")
    p.add_argument("--lambda-vid", type=float, default=0.25)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--cv-geo-ckpt", type=Path, default=CV_GEO_DIR / "cv_geo_cca.pt")
    p.add_argument("--e5-cache-dir", type=Path, default=E5_CACHE_DIR)
    p.add_argument("--dense-cache-dir", type=Path, default=DEFAULT_DENSE_CACHE_DIR)
    p.add_argument("--motion-cache-dir", type=Path, default=MOTION_CACHE_DIR)
    p.add_argument("--gpu-resident-cache", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=32184)
    p.add_argument("--eval-every", type=int, default=4023)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--lr-warmup-proportion", type=float, default=0.05)
    p.add_argument("--clip-grad-norm", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-if-done", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.create_random_init:
        create_random_init_encoder(
            output_dir=E22_ENCODERS_DIR / f"random_init_s{args.seed}",
            seed=args.seed,
        )
    else:
        run_pretrain_g2_no_reuse(args)
