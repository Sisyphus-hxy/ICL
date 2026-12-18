#!/usr/bin/env python3
"""Run the complete DEX1 Phase 3 controlled 5-way ablation × 3 independent seeds.

Loads the pure-RGB `PureVisualClipBank` (train + val ONLY, ZERO test splits, ZERO actions/labels)
into GPU VRAM ONCE and runs all requested (variant, seed) pairs sequentially with full
isolation (fresh RNG seed, fresh random-init model, fresh optimizer & EMA).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex1 import OUTPUT_DIR, VISUAL_CACHE_DIR
from dex.dex1.data import PureVisualClipBank
from dex.dex1.pretrain import atomic_write_json, run_pretrain

ALL_VARIANTS = [
    "xattn_preserve_res",  # Main method (first so we verify it early!)
    "xattn_noreuse",
    "xattn_compact",
    "late_fusion",
    "main_only",
]
ALL_SEEDS = [42, 123, 777]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=ALL_VARIANTS)
    p.add_argument("--seeds", nargs="+", type=int, default=ALL_SEEDS)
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
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR / "checkpoints"))
    p.add_argument("--gpu-resident", action="store_true", default=True)
    p.add_argument("--no-gpu-resident", dest="gpu_resident", action="store_false")
    p.add_argument("--skip-existing", action="store_true", default=True)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU!"
    print(
        f"[DEX1-Suite] Loading PureVisualClipBank (train+val ONLY, gpu_resident={args.gpu_resident}) on "
        f"{torch.cuda.get_device_name(0)}...",
        flush=True,
    )
    shared_bank = PureVisualClipBank(
        visual_cache_dir=VISUAL_CACHE_DIR,
        splits_to_load=(0, 1),
        device=device,
        gpu_resident=args.gpu_resident,
    )
    print(
        f"[DEX1-Suite] Bank ready in {time.monotonic()-t0:.1f}s | "
        f"train={shared_bank.num_train_samples():,}, val={shared_bank.num_val_samples():,} | "
        f"GPU alloc={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    summary_rows = []
    # Run seed-major or variant-major: seed-major completes all 5 variants for seed 42 first!
    for seed in args.seeds:
        for variant in args.variants:
            run_ns = SimpleNamespace(
                variant=variant,
                seed=seed,
                visual_cache_dir=str(VISUAL_CACHE_DIR),
                output_dir=args.output_dir,
                batch_size=args.batch_size,
                total_steps=args.total_steps,
                rel_warmup_steps=args.rel_warmup_steps,
                lr=args.lr,
                weight_decay=args.weight_decay,
                ema_decay=args.ema_decay,
                lambda_reuse=args.lambda_reuse,
                lambda_cv=args.lambda_cv,
                top_k_donors=args.top_k_donors,
                dropout=args.dropout,
                log_every=args.log_every,
                eval_every=args.eval_every,
                gpu_resident=args.gpu_resident,
                skip_existing=args.skip_existing,
            )
            m = run_pretrain(run_ns, shared_bank=shared_bank)
            fv = m["final_val"]
            summary_rows.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "encoder_params": m["config"]["encoder_params"],
                    "best_step": m["best_step"],
                    "best_val_dv_mse": m["best_val_dv_mse"],
                    "final_val_dv_mse": fv["val_dv_mse"],
                    "final_val_dv_r2": fv["val_dv_r2"],
                    "final_val_cv_acc": fv["val_cv_acc"],
                    "erank_full": fv["erank_full"],
                    "erank_op": fv["erank_op"],
                    "erank_res": fv["erank_res"],
                    "res_over_op_rms": fv["val_res_over_op_rms"],
                    "wall_s": m["total_wall_s"],
                }
            )
            gc.collect()
            torch.cuda.empty_cache()

    out_path = Path(args.output_dir).parent / "pretrain_suite_summary.json"
    atomic_write_json({"runs": summary_rows, "total_wall_s": round(time.monotonic() - t0, 1)}, out_path)
    print(f"[DEX1-Suite] ALL {len(summary_rows)} RUNS COMPLETE in {(time.monotonic()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
