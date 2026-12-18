#!/usr/bin/env python3
"""Meta-Training Engine for DEX2-1 Demo-Conditioned Dexterous Policy.

Trains `DemoConditionedPolicy` via Conditional Flow Matching over 30 Hz SO(3)-continuous
EEF52 action chunks, keeping the DEX1 Behavior Encoder 100% FROZEN (`eval()`, zero grads,
no extra pretraining loss). Supports:
  - Single-task Smoke Test (`--smoke-task <source_task>`) to verify Demo conditioning enters Policy
  - Full 46-task Meta-Training across all 5 ablations:
      1. `xattn_preserve_res` (Main)
      2. `xattn_noreuse`
      3. `xattn_compact`
      4. `random_init`
      5. `no_demo`
  - Validation metrics: FM loss, 10-step ODE Action Prediction Error (pos/rot/hand),
    Demo Sensitivity, and Wrong-Demo Degradation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex2 import ACTION_HORIZON, OUTPUT_DIR, STRIDE_10HZ
from dex.dex2.data import DEX2DataBank, MetaEpisodePairSampler
from dex.dex2.models import DemoConditionedPolicy
from dex.dex2.transforms import rotvec_to_rotmat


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


class SimpleEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.shadow = [p.detach().clone().float() for p in model.parameters() if p.requires_grad]
        self.step_count = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step_count += 1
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


def compute_eef52_action_metrics(pred52: torch.Tensor, gt52: torch.Tensor) -> Dict[str, float]:
    """Compute physical 52D action prediction errors across palm xyz, palm rot, and 40D fingers."""
    p = pred52.float()
    g = gt52.float()
    pos_err = torch.cat([p[..., 0:3] - g[..., 0:3], p[..., 26:29] - g[..., 26:29]], dim=-1)
    hand_err = torch.cat([p[..., 6:26] - g[..., 6:26], p[..., 32:52] - g[..., 32:52]], dim=-1)

    pos_l2_mm = float(torch.linalg.norm(pos_err.reshape(-1, 2, 3), dim=-1).mean().item() * 1000.0)
    hand_mae_rad = float(hand_err.abs().mean().item())
    all_mse = float((p - g).square().mean().item())

    # Geodesic rotation error in degrees
    r_p = rotvec_to_rotmat(torch.cat([p[..., 3:6], p[..., 29:32]], dim=-2).reshape(-1, 3))
    r_g = rotvec_to_rotmat(torch.cat([g[..., 3:6], g[..., 29:32]], dim=-2).reshape(-1, 3))
    trace = torch.einsum("nij,nij->n", r_p, r_g)
    cos_a = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    rot_deg = float((torch.acos(cos_a) * (180.0 / math.pi)).mean().item())

    return {
        "mse_52d": all_mse,
        "pos_l2_mm": pos_l2_mm,
        "rot_deg": rot_deg,
        "hand_mae_rad": hand_mae_rad,
    }


def build_fixed_val_pairs(
    bank: DEX2DataBank,
    *,
    smoke_task: Optional[str] = None,
    num_samples: int = 256,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """Build deterministic `(query, correct_demo, wrong_demo)` validation tuples.

    Query comes strictly from `val` split.
    `correct_demo` comes from `train` (or other `val` eps) of the SAME `source_task` != query_ep.
    `wrong_demo` comes from a DIFFERENT `source_task` (preferably different `behavior_family`).
    """
    rng = np.random.default_rng(seed)
    val_eps = [
        e["dex1_ep_id"]
        for e in bank.episodes
        if e["dex1_split"] == "val" and (smoke_task is None or e["source_task"] == smoke_task)
    ]
    assert len(val_eps) > 0, "No validation episodes found!"

    # Demo candidate pools from `train` (unseen by query val episodes)
    train_by_task = bank.split_task_eps["train"]
    all_train_tasks = sorted(train_by_task.keys())

    q_eps, q_frs, d_cor, d_wrg = [], [], [], []
    per_ep = max(1, math.ceil(num_samples / len(val_eps)))
    for eid in val_eps:
        ep = bank.episodes[eid]
        task = ep["source_task"]
        fam = ep["behavior_family"]
        L10 = int(bank.vis_lengths_full[eid])
        frs = np.linspace(0, max(1, L10 - 2), min(per_ep, max(1, L10 - 1)), dtype=np.int64)
        cor_pool = [d for d in train_by_task.get(task, []) if d != eid]
        if not cor_pool:
            cor_pool = [d for d in bank.split_task_eps["val"][task] if d != eid]
        if not cor_pool:
            continue
        wrg_tasks = [t for t in all_train_tasks if t != task and bank.episodes[train_by_task[t][0]]["behavior_family"] != fam]
        if not wrg_tasks:
            wrg_tasks = [t for t in all_train_tasks if t != task]

        for fr in frs:
            q_eps.append(eid)
            q_frs.append(int(fr))
            d_cor.append(int(cor_pool[int(rng.integers(len(cor_pool)))]))
            wt = wrg_tasks[int(rng.integers(len(wrg_tasks)))]
            wpool = train_by_task[wt]
            d_wrg.append(int(wpool[int(rng.integers(len(wpool)))]))

    idx = np.arange(len(q_eps))
    if len(idx) > num_samples:
        idx = rng.choice(len(idx), size=num_samples, replace=False)
        idx.sort()
    return {
        "q_eps": np.asarray(q_eps, dtype=np.int64)[idx],
        "q_frs": np.asarray(q_frs, dtype=np.int64)[idx],
        "d_cor": np.asarray(d_cor, dtype=np.int64)[idx],
        "d_wrg": np.asarray(d_wrg, dtype=np.int64)[idx],
    }


@torch.inference_mode()
def evaluate_validation(
    policy: DemoConditionedPolicy,
    bank: DEX2DataBank,
    val_pairs: Dict[str, np.ndarray],
    *,
    batch_size: int = 64,
    ode_steps: int = 10,
) -> Dict[str, float]:
    policy.eval()
    N = len(val_pairs["q_eps"])
    pred_cor_list, pred_wrg_list, gt_list = [], [], []
    fm_losses = []
    use_amp = next(policy.parameters()).is_cuda

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        b_cor = bank.gather_batch(
            val_pairs["q_eps"][s:e], val_pairs["q_frs"][s:e], val_pairs["d_cor"][s:e], demo_mode="real"
        )
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss_c, _ = policy.compute_loss(b_cor)
        else:
            loss_c, _ = policy.compute_loss(b_cor)
        fm_losses.append(float(loss_c.item()))

        # Sample ODE action chunks with identical noise seed for paired Demo Sensitivity!
        g1 = torch.Generator(device=policy.st_mean.device).manual_seed(1000 + s)
        a_cor = policy.sample_actions(
            b_cor["obs_cls"], b_cor["obs_spatial"], b_cor["state52"],
            b_cor["demo_z"], b_cor["demo_pad"], num_steps=ode_steps, generator=g1,
        )
        pred_cor_list.append(a_cor)
        gt_list.append(b_cor["actions52"])

        if policy.use_demo:
            b_wrg = bank.gather_batch(
                val_pairs["q_eps"][s:e], val_pairs["q_frs"][s:e], val_pairs["d_wrg"][s:e], demo_mode="real"
            )
            g2 = torch.Generator(device=policy.st_mean.device).manual_seed(1000 + s)
            a_wrg = policy.sample_actions(
                b_wrg["obs_cls"], b_wrg["obs_spatial"], b_wrg["state52"],
                b_wrg["demo_z"], b_wrg["demo_pad"], num_steps=ode_steps, generator=g2,
            )
            pred_wrg_list.append(a_wrg)

    pred_cor = torch.cat(pred_cor_list, dim=0)
    gt = torch.cat(gt_list, dim=0)
    m_cor = compute_eef52_action_metrics(pred_cor, gt)

    out = {
        "val_samples": int(N),
        "val_fm_loss": float(np.mean(fm_losses)),
        "val_mse_52d": m_cor["mse_52d"],
        "val_pos_l2_mm": m_cor["pos_l2_mm"],
        "val_rot_deg": m_cor["rot_deg"],
        "val_hand_mae_rad": m_cor["hand_mae_rad"],
    }
    if policy.use_demo:
        pred_wrg = torch.cat(pred_wrg_list, dim=0)
        m_wrg = compute_eef52_action_metrics(pred_wrg, gt)
        demo_sens_l2 = float(torch.linalg.norm((pred_cor - pred_wrg).reshape(-1, 52), dim=-1).mean().item())
        demo_sens_pos_mm = float(
            torch.linalg.norm((pred_cor[..., 0:3] - pred_wrg[..., 0:3]).reshape(-1, 3), dim=-1).mean().item() * 1000.0
        )
        out["val_wrg_mse_52d"] = m_wrg["mse_52d"]
        out["val_wrg_pos_l2_mm"] = m_wrg["pos_l2_mm"]
        out["val_wrong_demo_degrad_mse"] = m_wrg["mse_52d"] - m_cor["mse_52d"]
        out["val_wrong_demo_degrad_mm"] = m_wrg["pos_l2_mm"] - m_cor["pos_l2_mm"]
        out["val_demo_sensitivity_l2"] = demo_sens_l2
        out["val_demo_sensitivity_mm"] = demo_sens_pos_mm
    return out


def save_checkpoint(
    policy: DemoConditionedPolicy,
    config: Dict[str, Any],
    step: int,
    val_m: Dict[str, Any],
    out_path: Path,
) -> None:
    payload = {
        "step": int(step),
        "config": config,
        "val_metrics": val_m,
        "policy": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
    }
    atomic_torch_save(payload, out_path)


def run_training(args: argparse.Namespace, shared_bank: Optional[DEX2DataBank] = None) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required!"

    run_name = f"smoke_{args.smoke_task}" if args.smoke_task else args.encoder
    run_dir = Path(args.output_dir) / run_name / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_existing and (run_dir / "last_ema.pt").is_file() and (run_dir / "metrics.json").is_file():
        print(f"[DEX2:{run_name}/s{args.seed}] Already complete, skipping.", flush=True)
        return json.loads((run_dir / "metrics.json").read_text())

    seed_everything(args.seed)
    t0 = time.monotonic()

    if shared_bank is None:
        bank = DEX2DataBank(
            encoder_name=args.encoder,
            splits_to_load=("train", "val"),
            device=device,
            gpu_resident_visual=bool(args.gpu_resident),
            action_horizon=args.action_horizon,
        )
    else:
        bank = shared_bank
        if bank.encoder_name != args.encoder:
            bank.switch_encoder(args.encoder)
    task_filter = [args.smoke_task] if args.smoke_task else None
    sampler = MetaEpisodePairSampler(bank, split="train", task_filter=task_filter, seed=args.seed)
    val_pairs = build_fixed_val_pairs(bank, smoke_task=args.smoke_task, num_samples=args.val_samples, seed=2026)

    use_demo = (args.encoder != "no_demo")
    policy = DemoConditionedPolicy(
        norm_stats=bank.norm_stats,
        d_model=args.d_model,
        num_heads=args.num_heads,
        action_horizon=args.action_horizon,
        num_read_queries=args.num_read_queries,
        num_decoder_layers=args.num_decoder_layers,
        dropout=args.dropout,
        use_demo=use_demo,
        obs_dropout=args.obs_dropout,
    ).to(device)

    train_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        train_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay
    )
    ema = SimpleEMA(policy, decay=args.ema_decay)

    total_steps = int(args.total_steps)
    warmup_steps = max(1, int(0.05 * total_steps))
    config = {
        "encoder": args.encoder,
        "use_demo": use_demo,
        "smoke_task": args.smoke_task,
        "d_model": int(args.d_model),
        "num_heads": int(args.num_heads),
        "action_horizon": int(args.action_horizon),
        "num_read_queries": int(args.num_read_queries),
        "num_decoder_layers": int(args.num_decoder_layers),
        "obs_dropout": float(args.obs_dropout),
        "batch_size": int(args.batch_size),
        "total_steps": total_steps,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "seed": int(args.seed),
        "policy_params": sum(p.numel() for p in train_params),
        "train_tasks": len(sampler.tasks),
    }
    atomic_write_json(config, run_dir / "config.json")
    print(
        f"[DEX2:{run_name}/s{args.seed}] params={config['policy_params']/1e6:.2f}M | "
        f"tasks={config['train_tasks']} | steps={total_steps} B={args.batch_size} | "
        f"gpu_vis={args.gpu_resident} | use_demo={use_demo}",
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
    running_fm = 0.0
    running_mae = 0.0
    n_log = 0

    for step in range(1, total_steps + 1):
        policy.train()
        batch = next(batch_iter)

        lr_cur = get_cosine_lr(step - 1, warmup_steps, total_steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            loss, m_step = policy.compute_loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        optimizer.step()
        ema.update(policy)

        running_fm += float(m_step["fm_loss"].item())
        running_mae += float(m_step["raw_mae"].item())
        n_log += 1

        if step % args.log_every == 0 or step == 1:
            print(
                f"  step {step:5d}/{total_steps} | lr={lr_cur:.2e} | "
                f"fm={running_fm/n_log:.4f} raw_mae={running_mae/n_log:.4f} | "
                f"elapsed={time.monotonic()-t0:.1f}s",
                flush=True,
            )
            running_fm = 0.0
            running_mae = 0.0
            n_log = 0

        if step % args.eval_every == 0 or step == total_steps:
            backup = ema.copy_to(policy)
            val_m = evaluate_validation(policy, bank, val_pairs, ode_steps=10)
            val_m["step"] = step
            val_m["elapsed_s"] = round(time.monotonic() - t0, 1)
            history.append(val_m)

            extra = ""
            if use_demo:
                extra = (
                    f" | sens_mm={val_m['val_demo_sensitivity_mm']:.1f}"
                    f" wrg_degrad_mm={val_m['val_wrong_demo_degrad_mm']:+.1f}"
                )
            print(
                f"  [VAL step={step:5d}] fm={val_m['val_fm_loss']:.4f} | "
                f"pos={val_m['val_pos_l2_mm']:.1f}mm rot={val_m['val_rot_deg']:.2f}deg "
                f"hand={val_m['val_hand_mae_rad']:.4f}rad mse={val_m['val_mse_52d']:.5f}{extra}",
                flush=True,
            )
            if val_m["val_mse_52d"] < best_val_mse:
                best_val_mse = val_m["val_mse_52d"]
                best_step = step
                save_checkpoint(policy, config, step, val_m, run_dir / "best.pt")
            if step == total_steps:
                save_checkpoint(policy, config, step, val_m, run_dir / "last_ema.pt")
            ema.restore(policy, backup)

    summary = {
        "run_name": run_name,
        "encoder": args.encoder,
        "seed": int(args.seed),
        "policy_params": config["policy_params"],
        "best_step": int(best_step),
        "best_val_mse_52d": float(best_val_mse),
        "final_val": history[-1],
        "history": history,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    atomic_write_json(summary, run_dir / "metrics.json")
    print(
        f"[DEX2:{run_name}/s{args.seed}] DONE in {summary['wall_s']/60:.2f}m | "
        f"best_mse={best_val_mse:.5f} @ step {best_step}",
        flush=True,
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--encoder",
        type=str,
        default="xattn_preserve_res",
        choices=["xattn_preserve_res", "xattn_noreuse", "xattn_compact", "random_init", "no_demo"],
    )
    p.add_argument("--smoke-task", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total-steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--action-horizon", type=int, default=ACTION_HORIZON)
    p.add_argument("--num-read-queries", type=int, default=8)
    p.add_argument("--num-decoder-layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--obs-dropout", type=float, default=0.15)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--val-samples", type=int, default=256)
    p.add_argument("--gpu-resident", action="store_true", default=True)
    p.add_argument("--no-gpu-resident", dest="gpu_resident", action="store_false")
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR / "checkpoints"))
    p.add_argument("--skip-existing", action="store_true", default=False)
    args = p.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
