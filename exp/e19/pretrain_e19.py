"""E19 Unified Pure-Video Pretraining Engine (ZERO GT Actions, Strictly Parameter & Budget Controlled).

Supports all 5 Pillars of E19:
  - Pillar 1: 3-seed replication of A1 PureReuse-Min & G2 CV-Geo URBE, plus LAPA-NSVQ & CycleMimic-InfoNCE
  - Pillar 2: G2-Min (no cycle/equiv), A1-SG-Cycle (predictor-only stop-grad cycle), A1-V0Drop, A1-LightNCECycle
  - Pillar 3: Clean PureReuse-Min pool scaling (M=8..255), match-density decoupling (M=32 high-match vs M=223 pruned),
              diversity decoupling (T=4 vs T=311 vs anti-scene vs pro-scene at M=64), compute control (M=32->256 padded)
  - Pillar 4: Large-scale relation learning (M=1024 FIFO vs Online-RT vs MoCo vs ConfFilter, M=4096 MoCo, URBE-MoCo-1024)
              with live key/value staleness drift telemetry
  - Pillar 5: Preserve-Res-Rank controlled OOD ablation (compact z_op + full-rank z_res)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from e5.diffusion import EMAModel, get_cosine_schedule_with_warmup
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e9 import DEFAULT_DENSE_CACHE_DIR, E5_CACHE_DIR
from e12.eval_suite import _effective_rank_stats
from e16 import MOTION_CACHE_DIR
from e16.video_relations import RichPairedBatchSampler, VideoMotionLocalBank, compute_clip_state_change_targets
from e18 import CV_GEO_DIR
from e18.geometry_relations import LinearCVCCAEncoder, compute_weighted_displacement_loss
from e18.pretrain_e18 import TaskGroupedBalancedSampler

from .models_e19 import CycleMimicInfoNCEModel, E19URBEModel, LAPANSVQModel


@torch.inference_mode()
def evaluate_e19_video_validation(
    model: nn.Module,
    bank: VideoMotionLocalBank,
    device: torch.device,
    batch_size: int = 256,
    max_samples: int = 2048,
) -> Dict[str, Any]:
    model.eval()
    n = min(max_samples, bank.num_val_samples())
    latents = []
    dv_sse = dv_sst = 0.0
    dv_cnt = 0
    vq_perps = []
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        batch = bank.gather_rich_batch(bank.val_episodes[s:e], bank.val_frames[s:e], include_actions=False)
        assert batch["actions_10d"] is None
        b_t = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])
        tgts = compute_clip_state_change_targets(batch["clip_rgb"], batch["clip_pad_mask"])
        if isinstance(model, LAPANSVQModel):
            b_q, vqs = model.quantize_b(b_t)
            pred_dv, _ = model.fdm(tgts["v0"], b_q.reshape(b_t.shape[0], -1))
            vq_perps.append(float(vqs["vq_perplexity"].item()))
        else:
            pred_dv, _ = model.predict_state_change_from_b(tgts["v0"], b_t)
        w = tgts["seg_valid"][:, :, None, None]
        dv_sse += float(((pred_dv - tgts["delta_v_seg"]).square() * w).sum().item())
        dv_sst += float((tgts["delta_v_seg"].square() * w).sum().item())
        dv_cnt += int(w.sum().item())
        latents.append(b_t.float().cpu().numpy())

    Z = np.concatenate(latents, axis=0)
    op_d = min(getattr(model, "op_dim", 384), 384)
    er_full = _effective_rank_stats(Z.reshape(len(Z), -1), device=device)
    er_op = _effective_rank_stats(Z[:, :, :op_d].reshape(len(Z), -1), device=device)
    er_res = _effective_rank_stats(Z[:, :, op_d:].reshape(len(Z), -1), device=device)
    out: Dict[str, Any] = {
        "val_samples": int(n),
        "val_dv_mse": float(dv_sse / max(dv_cnt * 2 * 768, 1)),
        "val_dv_r2": float(1.0 - dv_sse / max(dv_sst, 1e-8)),
        "val_b_rms": float(np.sqrt(np.mean(Z ** 2))),
        "val_op_rms": float(np.sqrt(np.mean(Z[:, :, :op_d] ** 2))),
        "val_res_rms": float(np.sqrt(np.mean(Z[:, :, op_d:] ** 2))),
        "erank_full": float(er_full["erank_energy"]),
        "erank_op": float(er_op["erank_energy"]),
        "erank_res": float(er_res["erank_energy"]),
    }
    if vq_perps:
        out["val_vq_perplexity"] = float(np.mean(vq_perps))
    return out


def _save_snapshot(model: nn.Module, config: Dict[str, Any], step: int, val_m: Dict[str, Any], out_path: Path) -> None:
    payload: Dict[str, Any] = {
        "stage": f"e19_{config['run_name']}",
        "step": int(step),
        "local_encoder": {k: v.detach().cpu() for k, v in model.local_encoder.state_dict().items()},
        "model": {
            k: v.detach().cpu()
            for k, v in model.state_dict().items()
            if (not k.startswith("moco_")) and (".queue_" not in k)
        },
        "config": config,
        "val_metrics": val_m,
    }
    if hasattr(model, "reuse_module") and model.reuse_module is not None:
        payload["reuse_module"] = {
            k: v.detach().cpu()
            for k, v in model.reuse_module.state_dict().items()
            if not k.startswith("queue_")
        }
    atomic_torch_save(payload, out_path)


def build_e19_model(args: argparse.Namespace) -> nn.Module:
    if args.variant == "lapa_nsvq":
        return LAPANSVQModel(codebook_size=args.vq_codebook_size, code_dim=args.vq_code_dim, fdm_hidden=1920)
    if args.variant == "cyclemimic_nce":
        return CycleMimicInfoNCEModel(op_dim=384, fdm_hidden=1408)
    if args.variant in ("urbe", "pure_reuse_min", "g2_cvgeo"):
        return E19URBEModel(
            compact_manifold=not args.no_compact,
            preserve_res_rank=bool(args.preserve_res_rank),
            op_dim=384,
            use_reuse=True,
            top_k_donors=args.top_k_donors,
            top1_reuse_weight=args.top1_reuse_weight,
            init_temp=0.07,
            coverage_mode=args.coverage_mode,
            donor_pool_size=args.donor_pool_size,
            pool_selection_mode=args.pool_selection_mode,
            prune_top_k=args.prune_top_k,
            compute_pad_size=args.compute_pad_size,
            queue_mode=args.queue_mode,
            memory_queue_size=args.memory_queue_size,
            moco_momentum=args.moco_momentum,
            confidence_filter_mode=args.confidence_filter_mode,
            pred_v0_dropout=args.pred_v0_dropout,
            cycle_mode=args.cycle_mode,
            cycle_stop_grad_encoder=bool(args.cycle_stop_grad_encoder),
            cycle_weight=args.cycle_weight,
            equiv_weight=args.equiv_weight,
        )
    raise ValueError(f"Unknown E19 variant: {args.variant}")


@torch.no_grad()
def _measure_staleness_probe(
    model: E19URBEModel,
    probe_batch: Dict[str, Optional[torch.Tensor]],
    prev_k: Optional[torch.Tensor],
    prev_z: Optional[torch.Tensor],
) -> Tuple[Dict[str, float], torch.Tensor, torch.Tensor]:
    """Measure key/value staleness drift between current online encoder and previous probe snapshot or MoCo encoder."""
    model.eval()
    assert model.reuse_module is not None
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if probe_batch["clip_rgb"].is_cuda else torch.autocast("cpu", enabled=False):
        b_cur = model.encode_local_behavior(probe_batch["clip_rgb"], probe_batch["clip_pad_mask"])
    z_cur = b_cur[:, :, : model.reuse_dim].float().reshape(b_cur.shape[0], -1)
    k_cur = F.normalize(model.reuse_module.k_proj(z_cur), dim=-1)
    stats: Dict[str, float] = {}
    if prev_k is not None and prev_z is not None:
        stats["online_k_cos_lag"] = float((k_cur * prev_k).sum(dim=-1).mean().item())
        stats["online_z_cos_lag"] = float(F.cosine_similarity(z_cur, prev_z, dim=-1).mean().item())
        stats["online_z_rel_l2_lag"] = float(
            (z_cur - prev_z).norm(dim=-1).mean().item() / z_cur.norm(dim=-1).mean().clamp_min(1e-6).item()
        )
    if model.moco_encoder is not None:
        k_m, z_m = model.encode_moco_keys_and_z(probe_batch["clip_rgb"], probe_batch["clip_pad_mask"])
        stats["moco_vs_online_k_cos"] = float((k_cur * k_m).sum(dim=-1).mean().item())
        stats["moco_vs_online_z_cos"] = float(F.cosine_similarity(z_cur, z_m, dim=-1).mean().item())
    model.train()
    return stats, k_cur.detach(), z_cur.detach()


def run_e19_pretraining(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    need_cca = (args.lambda_vid > 0.0) or (args.pool_selection_mode in ("video_high_match", "video_low_match_pruned"))
    t0 = time.monotonic()
    bank = VideoMotionLocalBank(
        e5_cache_dir=args.e5_cache_dir,
        dense_cache_dir=args.dense_cache_dir,
        motion_cache_dir=args.motion_cache_dir if need_cca else None,
        device=device,
        resident_on_device=bool(args.gpu_resident_cache),
        seed=args.seed,
        train_episode_fraction=1.0,
        subset_seed=args.seed,
    )
    print(
        f"[E19 Pretrain:{args.run_name}] ZERO-ACTION bank ready (variant={args.variant}, "
        f"eps={len(bank.kept_train_episode_ids):,}, starts={bank.num_train_samples():,}, "
        f"pool={args.donor_pool_size}, sel={args.pool_selection_mode}, qmode={args.queue_mode}, q={args.memory_queue_size}) "
        f"in {time.monotonic()-t0:.1f}s",
        flush=True,
    )

    cv_geo_enc: Optional[LinearCVCCAEncoder] = None
    if need_cca:
        cv_ckpt = Path(args.cv_geo_ckpt)
        if not cv_ckpt.is_file():
            raise FileNotFoundError(f"LinearCVCCA checkpoint not found: {cv_ckpt}")
        cv_pl = torch.load(cv_ckpt, map_location="cpu", weights_only=False)
        cv_geo_enc = LinearCVCCAEncoder(**cv_pl["config"]).to(device).eval()
        cv_geo_enc.load_state_dict(cv_pl["state_dict"], strict=True)
        for p in cv_geo_enc.parameters():
            p.requires_grad_(False)

    seed_everything(args.seed)
    model = build_e19_model(args).to(device)
    # Exclude frozen MoCo parameters from optimizer & EMA
    train_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        train_params, lr=args.lr, betas=(0.95, 0.999), weight_decay=args.weight_decay
    )
    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(args.lr_warmup_proportion * total_steps))
    lr_scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    ema = EMAModel(
        train_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    if args.tasks_per_batch is not None and args.tasks_per_batch > 0:
        sampler: Any = TaskGroupedBalancedSampler(bank, tasks_per_batch=args.tasks_per_batch, seed=args.seed, include_actions=False)
    else:
        sampler = RichPairedBatchSampler(bank, within_ep_frac=0.5, seed=args.seed, include_actions=False)

    extra_rng = np.random.default_rng(args.seed + 19001)
    n_train_samples = bank.num_train_samples()
    # Fixed validation probe batch for staleness drift telemetry (256 clips, ZERO actions)
    probe_batch = bank.gather_rich_batch(bank.val_episodes[:256], bank.val_frames[:256], include_actions=False)
    assert probe_batch["actions_10d"] is None

    config = {
        "regime": "pure_video_only_pretraining_zero_actions_e19",
        "action_supervision": False,
        "init_mode": "from_scratch_zero_action_init",
        "run_name": args.run_name,
        "variant": args.variant,
        "lambda_vid": float(args.lambda_vid),
        "lambda_reuse": float(args.lambda_reuse),
        "use_cycle": bool(args.use_cycle),
        "use_equiv": bool(args.use_equiv),
        "cycle_mode": args.cycle_mode,
        "cycle_stop_grad_encoder": bool(args.cycle_stop_grad_encoder),
        "cycle_weight": float(args.cycle_weight),
        "equiv_weight": float(args.equiv_weight),
        "pred_v0_dropout": float(args.pred_v0_dropout),
        "preserve_res_rank": bool(args.preserve_res_rank),
        "no_compact": bool(args.no_compact),
        "coverage_mode": args.coverage_mode,
        "top_k_donors": args.top_k_donors,
        "donor_pool_size": args.donor_pool_size,
        "pool_selection_mode": args.pool_selection_mode,
        "prune_top_k": int(args.prune_top_k),
        "compute_pad_size": int(args.compute_pad_size),
        "tasks_per_batch": args.tasks_per_batch,
        "queue_mode": args.queue_mode,
        "memory_queue_size": int(args.memory_queue_size),
        "moco_momentum": float(args.moco_momentum),
        "confidence_filter_mode": args.confidence_filter_mode,
        "vq_codebook_size": int(args.vq_codebook_size),
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.local_encoder.parameters()),
        "trainable_pretrain_params": sum(p.numel() for p in train_params),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[E19 Pretrain:{args.run_name}] Params: encoder={config['encoder_params']/1e6:.2f}M, "
        f"trainable={config['trainable_pretrain_params']/1e6:.2f}M | seed={args.seed} | "
        f"cycle={args.use_cycle}({args.cycle_mode},sg={args.cycle_stop_grad_encoder}) equiv={args.use_equiv} v0drop={args.pred_v0_dropout}",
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
    acc_lam = acc_vid = acc_reu = acc_tot = 0.0
    acc_n = 0
    prev_probe_k: Optional[torch.Tensor] = None
    prev_probe_z: Optional[torch.Tensor] = None

    while step < total_steps:
        model.train()
        batch = next(batch_iter)
        assert batch["actions_10d"] is None, "Action tensor leaked into Pure Video-Only Pretraining!"
        step += 1

        warm = (step / float(args.rel_warmup_steps)) if (args.rel_warmup_steps > 0 and step <= args.rel_warmup_steps) else 1.0
        cur_lvid = float(args.lambda_vid) * warm
        cur_lreu = float(args.lambda_reuse) * warm

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            b_t = model.encode_local_behavior(batch["clip_rgb"], batch["clip_pad_mask"])

        vid_loss = b_t.new_zeros(())
        reu_loss = b_t.new_zeros(())
        rel_stats: Dict[str, torch.Tensor] = {}

        if isinstance(model, LAPANSVQModel):
            lam_loss, rel_stats = model.compute_loss(b_t, batch["clip_rgb"], batch["clip_pad_mask"])
            total_loss = lam_loss
        elif isinstance(model, CycleMimicInfoNCEModel):
            lam_loss, rel_stats = model.compute_loss(
                b_t, batch["clip_rgb"], batch["clip_pad_mask"], batch["ep_ids"], do_cycle=(step > 500)
            )
            total_loss = lam_loss
        else:
            assert isinstance(model, E19URBEModel)
            lam_loss, lam_stats = model.compute_lam_loss(b_t, batch["clip_rgb"], batch["clip_pad_mask"])
            rel_stats.update(lam_stats)

            u_cv: Optional[torch.Tensor] = None
            agree: Optional[torch.Tensor] = None
            if need_cca and cv_geo_enc is not None:
                with torch.no_grad():
                    u_cv, agree = cv_geo_enc.encode_canonical(batch["clip_motion"], batch["clip_pad_mask"])

            if cur_lvid > 0.0 and u_cv is not None and agree is not None:
                pw = torch.sigmoid((agree - 0.15) / 0.20)
                z_op = b_t[:, :, : model.op_dim]
                vid_loss, vs = compute_weighted_displacement_loss(z_op, u_cv, pair_weights=pw)
                rel_stats.update({f"geo_{k}": v for k, v in vs.items()})

            if model.reuse_module is not None and cur_lreu > 0.0:
                do_cyc = bool(args.use_cycle) and (step > 500)
                do_eq = bool(args.use_equiv) and (step > 500)
                z_reuse = b_t[:, :, : model.reuse_dim]

                # Real-time online extra donor encoding (Pillar 4: ZERO staleness!)
                extra_donors = None
                if args.queue_mode == "online_rt" and args.memory_queue_size > 0:
                    ex_idx = extra_rng.integers(0, n_train_samples, size=args.memory_queue_size)
                    ex_b = bank.gather_rich_batch(
                        bank.train_episodes[ex_idx], bank.train_frames[ex_idx], include_actions=False
                    )
                    assert ex_b["actions_10d"] is None
                    with torch.no_grad():
                        with amp_ctx:
                            b_ex = model.encode_local_behavior(ex_b["clip_rgb"], ex_b["clip_pad_mask"])
                        z_ex = b_ex[:, :, : model.reuse_dim].float().reshape(args.memory_queue_size, -1)
                        k_ex = F.normalize(model.reuse_module.k_proj(z_ex), dim=-1)
                    extra_donors = (k_ex, z_ex, ex_b["ep_ids"], ex_b["task_ids"])

                # MoCo momentum keys & values for enqueuing (Pillar 4!)
                moco_enq = None
                if args.queue_mode == "moco" and model.moco_encoder is not None:
                    moco_enq = model.encode_moco_keys_and_z(batch["clip_rgb"], batch["clip_pad_mask"])

                reu_loss, rs = model.reuse_module.forward_loss(
                    z_reuse,
                    z_reuse,
                    batch["clip_rgb"],
                    batch["clip_pad_mask"],
                    batch["ep_ids"],
                    task_ids=batch["task_ids"] if args.coverage_mode != "cross_demo_unmasked" else None,
                    video_match_desc=u_cv,
                    extra_donors=extra_donors,
                    moco_enqueue_data=moco_enq,
                    encoder_module=model.local_encoder if do_cyc else None,
                    extract_pred_fn=(lambda b: b[:, :, : model.reuse_dim]),
                    use_cycle=do_cyc,
                    use_equiv=do_eq,
                    step=step,
                )
                rel_stats.update(rs)

            total_loss = lam_loss + cur_lvid * vid_loss + cur_lreu * reu_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, args.clip_grad_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(train_params)
        if isinstance(model, E19URBEModel) and args.queue_mode == "moco":
            model.update_moco()

        acc_lam += float(lam_loss.item())
        acc_vid += float(vid_loss.item())
        acc_reu += float(reu_loss.item())
        acc_tot += float(total_loss.item())
        acc_n += 1

        # Staleness probe 3 steps before eval to measure exact 3-step lag drift (same lag as 1024 FIFO!)
        if isinstance(model, E19URBEModel) and model.reuse_module is not None and ((step + 3) % args.eval_every == 0):
            _, prev_probe_k, prev_probe_z = _measure_staleness_probe(model, probe_batch, None, None)

        if (step % args.eval_every == 0) or (step == total_steps):
            dt = time.monotonic() - wt0
            stale_stats: Dict[str, float] = {}
            if isinstance(model, E19URBEModel) and model.reuse_module is not None:
                stale_stats, prev_probe_k, prev_probe_z = _measure_staleness_probe(
                    model, probe_batch, prev_probe_k, prev_probe_z
                )

            ema.store(train_params)
            ema.copy_to(train_params)
            val_m = evaluate_e19_video_validation(model, bank, device)
            if val_m["val_dv_mse"] < best_dv_mse or best_step == 0:
                best_dv_mse = val_m["val_dv_mse"]
                best_step = step
                _save_snapshot(model, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                _save_snapshot(model, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(train_params)

            rec = {
                "step": step,
                "train": {
                    "lam_loss": acc_lam / max(acc_n, 1),
                    "vid_loss": acc_vid / max(acc_n, 1),
                    "reuse_loss": acc_reu / max(acc_n, 1),
                    "total_loss": acc_tot / max(acc_n, 1),
                    "lr": float(lr_scheduler.get_last_lr()[0]),
                    "steps_per_sec": round(acc_n / max(dt, 1e-6), 2),
                    "rel_stats": {k: float(v.item()) for k, v in rel_stats.items()},
                    "staleness": stale_stats,
                },
                "val": val_m,
            }
            history.append(rec)
            atomic_write_json(
                {"config": config, "best_step": best_step, "best_dv_mse": best_dv_mse, "history": history},
                run_dir / "metrics.json",
            )
            extra = f" perp={val_m['val_vq_perplexity']:.1f}" if "val_vq_perplexity" in val_m else ""
            st_s = f" lagK={stale_stats['online_k_cos_lag']:.3f}" if "online_k_cos_lag" in stale_stats else ""
            print(
                f"[E19:{args.run_name} step {step:5d}/{total_steps}] "
                f"lam={rec['train']['lam_loss']:.4f} vid={rec['train']['vid_loss']:.4f} reu={rec['train']['reuse_loss']:.4f} | "
                f"dv_r2={val_m['val_dv_r2']:.4f} erank(f/op/rs)={val_m['erank_full']:.1f}/{val_m['erank_op']:.1f}/{val_m['erank_res']:.1f}{extra}{st_s} | "
                f"{rec['train']['steps_per_sec']:.1f}it/s",
                flush=True,
            )
            wt0 = time.monotonic()
            acc_lam = acc_vid = acc_reu = acc_tot = 0.0
            acc_n = 0

    print(f"[E19:{args.run_name}] Done. Saved to {run_dir / 'last_ema.pt'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--variant", type=str, required=True, choices=["pure_reuse_min", "g2_cvgeo", "urbe", "lapa_nsvq", "cyclemimic_nce"])
    p.add_argument("--lambda-vid", type=float, default=0.0)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--rel-warmup-steps", type=int, default=500)
    p.add_argument("--use-cycle", action="store_true")
    p.add_argument("--use-equiv", action="store_true")
    p.add_argument("--cycle-mode", type=str, default="cosine", choices=["cosine", "infonce"])
    p.add_argument("--cycle-stop-grad-encoder", action="store_true")
    p.add_argument("--cycle-weight", type=float, default=0.15)
    p.add_argument("--equiv-weight", type=float, default=0.35)
    p.add_argument("--pred-v0-dropout", type=float, default=0.0)
    p.add_argument("--preserve-res-rank", action="store_true")
    p.add_argument("--no-compact", action="store_true")
    p.add_argument("--coverage-mode", type=str, default="cross_demo_unmasked")
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--top1-reuse-weight", type=float, default=0.40)
    p.add_argument("--donor-pool-size", type=int, default=None)
    p.add_argument("--pool-selection-mode", type=str, default="random",
                   choices=["random", "video_high_match", "video_low_match_pruned", "anti_scene", "pro_scene", "compute_padded"])
    p.add_argument("--prune-top-k", type=int, default=32)
    p.add_argument("--compute-pad-size", type=int, default=256)
    p.add_argument("--tasks-per-batch", type=int, default=None)
    p.add_argument("--queue-mode", type=str, default="none", choices=["none", "fifo", "online_rt", "moco"])
    p.add_argument("--memory-queue-size", type=int, default=0)
    p.add_argument("--moco-momentum", type=float, default=0.995)
    p.add_argument("--confidence-filter-mode", type=str, default="none", choices=["none", "soft_median", "hard_top50"])
    p.add_argument("--vq-codebook-size", type=int, default=16)
    p.add_argument("--vq-code-dim", type=int, default=128)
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
    return p.parse_args()


if __name__ == "__main__":
    run_e19_pretraining(parse_args())
