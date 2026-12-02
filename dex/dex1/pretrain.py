#!/usr/bin/env python3
"""DEX1 Self-Supervised Pure-RGB Multi-View Pretraining Engine.

STRICT SCIENTIFIC DISCIPLINE:
  - ZERO action labels, ZERO state labels, ZERO task labels, ZERO manual pairs!
  - All 5 ablations share IDENTICAL frozen DINOv3 ViT-B/16 features, training split,
    batch size, optimizer, LR schedule, and step budget.
  - Supports running all 3 independent seeds (`42, 123, 777`) cleanly with EMA,
    effective rank telemetry, and atomic checkpoint saving.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path("/data2/huangxiangyun/project/icl")
sys.path.insert(0, str(REPO_ROOT))

from dex.dex1 import OUTPUT_DIR, VISUAL_CACHE_DIR
from dex.dex1.data import DEXPairedBatchSampler, PureVisualClipBank
from dex.dex1.models import DEXPretrainModel, compute_dex_state_change_targets


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".pt.tmp")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def compute_effective_rank(Z: np.ndarray) -> float:
    """Roy & Vetterli (2007) entropy-based effective rank on centered features (N, D)."""
    x = torch.from_numpy(Z.astype(np.float64))
    x = x - x.mean(dim=0, keepdim=True)
    # Use Gram / covariance eigenvalues for speed
    N, D = x.shape
    if N >= D:
        cov = (x.T @ x) / max(N - 1, 1)
    else:
        cov = (x @ x.T) / max(N - 1, 1)
    evals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
    s = evals.sum().item()
    if s <= 1e-12:
        return 0.0
    p = (evals / s).clamp_min(1e-12)
    h = -(p * torch.log(p)).sum().item()
    return float(math.exp(h))


class SimpleEMA:
    """Clean exponential moving average over trainable model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow = [p.detach().clone().float() for p in model.parameters() if p.requires_grad]
        self.step_count = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step_count += 1
        # Warmup decay early in training
        d = min(self.decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        for s, p in zip(self.shadow, (p for p in model.parameters() if p.requires_grad)):
            s.mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def copy_to(self, model: nn.Module) -> List[torch.Tensor]:
        backup = []
        for s, p in zip(self.shadow, (p for p in model.parameters() if p.requires_grad)):
            backup.append(p.detach().clone())
            p.data.copy_(s.to(dtype=p.dtype, device=p.device))
        return backup

    def restore(self, model: nn.Module, backup: List[torch.Tensor]) -> None:
        for b, p in zip(backup, (p for p in model.parameters() if p.requires_grad)):
            p.data.copy_(b)


def get_cosine_lr(step: int, warmup_steps: int, total_steps: int, base_lr: float, min_lr: float = 1e-6) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.inference_mode()
def evaluate_validation(
    model: DEXPretrainModel,
    bank: PureVisualClipBank,
    batch_size: int = 128,
    max_samples: int = 2048,
) -> Dict[str, Any]:
    model.eval()
    n = min(max_samples, bank.num_val_samples())
    latents = []
    dv_sse = 0.0
    dv_sst = 0.0
    dv_cnt = 0
    cv_accs = []

    use_amp = next(model.parameters()).is_cuda
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        batch = bank.gather_clips(bank.val_episodes[s:e], bank.val_frames[s:e])
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                b_t, v_sum = model.encode(
                    batch["clip_cls"],
                    batch["clip_spatial"],
                    batch["clip_pad_mask"],
                    return_view_summaries=True,
                )
        else:
            b_t, v_sum = model.encode(
                batch["clip_cls"],
                batch["clip_spatial"],
                batch["clip_pad_mask"],
                return_view_summaries=True,
            )

        cls_in = batch["clip_cls"][:, :, : model.num_views]
        sp_in = batch["clip_spatial"][:, :, : model.num_views]
        tgts = compute_dex_state_change_targets(cls_in, sp_in, batch["clip_pad_mask"])
        pred_dv = model.predict_state_change_from_b(tgts["v0"], b_t)
        w = tgts["seg_valid"][:, :, None, None, None]
        dv_sse += float(((pred_dv - tgts["delta_v_seg"]).square() * w).sum().item())
        dv_sst += float((tgts["delta_v_seg"].square() * w).sum().item())
        dv_cnt += int(w.sum().item())

        if model.use_cv_sync:
            _, cv_st = model.compute_cv_sync_loss(v_sum)
            cv_accs.append(float(cv_st["cv_acc"].item()))

        latents.append(b_t.float().cpu().numpy())

    Z = np.concatenate(latents, axis=0)  # (N, 4, 512)
    op_d = model.op_dim
    z_op = Z[:, :, :op_d].reshape(len(Z), -1)
    z_res = Z[:, :, op_d:].reshape(len(Z), -1)
    z_full = Z.reshape(len(Z), -1)

    op_rms = float(np.sqrt(np.mean(z_op ** 2)))
    res_rms = float(np.sqrt(np.mean(z_res ** 2)))

    return {
        "val_samples": int(n),
        "val_dv_mse": float(dv_sse / max(dv_cnt * model.num_views * 5 * 768, 1)),
        "val_dv_r2": float(1.0 - dv_sse / max(dv_sst, 1e-8)),
        "val_cv_acc": float(np.mean(cv_accs)) if cv_accs else 0.0,
        "val_b_rms": float(np.sqrt(np.mean(z_full ** 2))),
        "val_op_rms": op_rms,
        "val_res_rms": res_rms,
        "val_res_over_op_rms": float(res_rms / max(op_rms, 1e-6)),
        "erank_full": compute_effective_rank(z_full),
        "erank_op": compute_effective_rank(z_op),
        "erank_res": compute_effective_rank(z_res),
    }


def save_checkpoint(
    model: DEXPretrainModel,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload = {
        "step": int(step),
        "config": config,
        "val_metrics": val_m,
        "encoder": {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()},
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    atomic_torch_save(payload, out_path)


def run_pretrain(args: argparse.Namespace, shared_bank: Optional[PureVisualClipBank] = None) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU!"

    run_dir = Path(args.output_dir) / args.variant / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_existing and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[DEX1:{args.variant}/seed{args.seed}] Already complete, skipping.", flush=True)
        return json.loads((run_dir / "metrics.json").read_text())

    seed_everything(args.seed)
    t_start = time.monotonic()

    if shared_bank is None:
        bank = PureVisualClipBank(
            visual_cache_dir=Path(args.visual_cache_dir),
            splits_to_load=(0, 1),  # STRICTLY train + val ONLY!
            device=device,
            gpu_resident=bool(args.gpu_resident),
        )
    else:
        bank = shared_bank

    model = DEXPretrainModel(
        variant=args.variant,
        top_k_donors=args.top_k_donors,
        dropout=args.dropout,
    ).to(device)

    train_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        train_params, lr=args.lr, betas=(0.95, 0.999), weight_decay=args.weight_decay
    )
    ema = SimpleEMA(model, decay=args.ema_decay)
    sampler = DEXPairedBatchSampler(bank, within_ep_frac=0.5, seed=args.seed)

    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    rel_warmup_steps = int(args.rel_warmup_steps)

    lambda_reuse = float(args.lambda_reuse) if model.use_reuse else 0.0
    lambda_cv = float(args.lambda_cv) if model.use_cv_sync else 0.0

    config = {
        "regime": "dex1_pure_rgb_multiview_zero_action_zero_task_label",
        "action_supervision": False,
        "task_label_supervision": False,
        "variant": args.variant,
        "fusion_mode": model.fusion_mode,
        "num_views": model.num_views,
        "preserve_res_rank": model.preserve_res_rank,
        "use_reuse": model.use_reuse,
        "use_cv_sync": model.use_cv_sync,
        "lambda_reuse": lambda_reuse,
        "lambda_cv": lambda_cv,
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "top_k_donors": int(args.top_k_donors),
        "seed": int(args.seed),
        "encoder_params": sum(p.numel() for p in model.encoder.parameters()),
        "trainable_total_params": sum(p.numel() for p in train_params),
        "train_samples": bank.num_train_samples(),
        "val_samples": bank.num_val_samples(),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[DEX1:{args.variant}/s{args.seed}] encoder={config['encoder_params']/1e6:.2f}M, "
        f"total={config['trainable_total_params']/1e6:.2f}M | steps={total_steps} B={args.batch_size} "
        f"| reuse={lambda_reuse} cv={lambda_cv} preserve_res={model.preserve_res_rank}",
        flush=True,
    )

    def _inf_batches() -> Iterator[Dict[str, torch.Tensor]]:
        ep = 1
        while True:
            yield from sampler.iter_batches(ep, args.batch_size)
            ep += 1

    batch_iter = _inf_batches()
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    history: List[Dict[str, Any]] = []
    best_val_mse = float("inf")
    best_step = 0
    acc = {"tot": 0.0, "lam": 0.0, "reu": 0.0, "cv": 0.0, "n": 0}
    wt0 = time.monotonic()

    for step in range(1, total_steps + 1):
        model.train()
        batch = next(batch_iter)
        # Hard anti-leakage assertion on batch keys
        assert set(batch.keys()) == {"clip_cls", "clip_spatial", "clip_pad_mask", "ep_ids"}

        lr_now = get_cosine_lr(step - 1, warmup_steps, total_steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        warm = min(1.0, float(step) / float(max(rel_warmup_steps, 1)))
        cur_lreu = lambda_reuse * warm
        cur_lcv = lambda_cv * warm

        cls_in = batch["clip_cls"][:, :, : model.num_views]
        sp_in = batch["clip_spatial"][:, :, : model.num_views]
        tgts = compute_dex_state_change_targets(cls_in, sp_in, batch["clip_pad_mask"])

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            if model.use_cv_sync:
                b_t, v_sum = model.encode(
                    batch["clip_cls"],
                    batch["clip_spatial"],
                    batch["clip_pad_mask"],
                    return_view_summaries=True,
                )
            else:
                b_t = model.encode(
                    batch["clip_cls"],
                    batch["clip_spatial"],
                    batch["clip_pad_mask"],
                    return_view_summaries=False,
                )
                v_sum = None

        lam_loss, lam_st = model.compute_lam_loss(b_t, tgts)
        reu_loss = b_t.new_zeros(())
        reu_st: Dict[str, torch.Tensor] = {}
        if model.reuse_module is not None and cur_lreu > 0.0:
            z_op = b_t[:, :, : model.op_dim]
            reu_loss, reu_st = model.reuse_module.forward_loss(z_op, tgts, batch["ep_ids"])

        cv_loss = b_t.new_zeros(())
        cv_st: Dict[str, torch.Tensor] = {}
        if model.use_cv_sync and cur_lcv > 0.0:
            cv_loss, cv_st = model.compute_cv_sync_loss(v_sum)

        total_loss = lam_loss + cur_lreu * reu_loss + cur_lcv * cv_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
        optimizer.step()
        ema.update(model)

        acc["tot"] += float(total_loss.item())
        acc["lam"] += float(lam_loss.item())
        acc["reu"] += float(reu_loss.item())
        acc["cv"] += float(cv_loss.item())
        acc["n"] += 1

        if step % args.log_every == 0 or step == total_steps:
            dt = time.monotonic() - wt0
            n_a = max(acc["n"], 1)
            msg = (
                f"[{args.variant}/s{args.seed}] step {step:5d}/{total_steps} | "
                f"tot={acc['tot']/n_a:.4f} lam={acc['lam']/n_a:.4f} "
                f"reu={acc['reu']/n_a:.4f} cv={acc['cv']/n_a:.4f} | "
                f"lr={lr_now:.2e} | {step/max(dt,1e-3):.1f} it/s"
            )
            if "w_entropy" in reu_st:
                msg += f" | w_ent={reu_st['w_entropy'].item():.2f}"
            if "cv_acc" in cv_st:
                msg += f" | cv_acc={cv_st['cv_acc'].item():.3f}"
            print(msg, flush=True)
            acc = {"tot": 0.0, "lam": 0.0, "reu": 0.0, "cv": 0.0, "n": 0}

        if step % args.eval_every == 0 or step == total_steps:
            backup = ema.copy_to(model)
            val_m = evaluate_validation(model, bank, batch_size=args.batch_size)
            val_m["step"] = int(step)
            val_m["elapsed_s"] = round(time.monotonic() - t_start, 1)
            history.append(val_m)

            print(
                f"  >>> VAL step {step}: dv_mse={val_m['val_dv_mse']:.5f} dv_r2={val_m['val_dv_r2']:.4f} "
                f"cv_acc={val_m['val_cv_acc']:.3f} | erank(full/op/res)="
                f"{val_m['erank_full']:.1f}/{val_m['erank_op']:.1f}/{val_m['erank_res']:.1f} | "
                f"res/op_rms={val_m['val_res_over_op_rms']:.2f}",
                flush=True,
            )

            if val_m["val_dv_mse"] < best_val_mse:
                best_val_mse = val_m["val_dv_mse"]
                best_step = int(step)
                save_checkpoint(model, config, step, val_m, run_dir / "best.pt")

            if step == total_steps:
                save_checkpoint(model, config, step, val_m, run_dir / "last_ema.pt")

            ema.restore(model, backup)
            metrics_out = {
                "config": config,
                "best_step": best_step,
                "best_val_dv_mse": best_val_mse,
                "final_val": history[-1],
                "history": history,
                "total_wall_s": round(time.monotonic() - t_start, 2),
            }
            atomic_write_json(metrics_out, run_dir / "metrics.json")

    print(
        f"[DEX1:{args.variant}/s{args.seed}] FINISHED in {(time.monotonic()-t_start)/60:.2f}m | "
        f"best_step={best_step} best_dv_mse={best_val_mse:.5f}",
        flush=True,
    )
    return json.loads((run_dir / "metrics.json").read_text())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--variant",
        type=str,
        default="xattn_preserve_res",
        choices=["main_only", "late_fusion", "xattn_compact", "xattn_noreuse", "xattn_preserve_res"],
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--visual-cache-dir", type=str, default=str(VISUAL_CACHE_DIR))
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR / "checkpoints"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--total-steps", type=int, default=8000)
    p.add_argument("--rel-warmup-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--lambda-reuse", type=float, default=0.25)
    p.add_argument("--lambda-cv", type=float, default=0.10)
    p.add_argument("--top-k-donors", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--gpu-resident", action="store_true", default=True)
    p.add_argument("--no-gpu-resident", dest="gpu_resident", action="store_false")
    p.add_argument("--skip-existing", action="store_true", default=False)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pretrain(args)
