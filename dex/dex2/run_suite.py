#!/usr/bin/env python3
"""Unified DEX2-1 Ablation & Multi-Seed Training Suite.

Shares the 26 GB train+val visual cache in GPU memory across ALL encoders and seeds
(zero redundant disk reloads!), guaranteeing identical training data, policy capacity,
optimizer, LR schedule, and step budget across every ablation and seed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from dex.dex2 import ACTION_HORIZON, OUTPUT_DIR
from dex.dex2.data import DEX2DataBank
from dex.dex2.train import atomic_write_json, run_training


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--encoders",
        nargs="+",
        default=["xattn_preserve_res", "xattn_noreuse", "xattn_compact", "random_init", "no_demo"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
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
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--val-samples", type=int, default=256)
    p.add_argument("--gpu-resident", action="store_true", default=True)
    p.add_argument("--no-gpu-resident", dest="gpu_resident", action="store_false")
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR / "checkpoints"))
    p.add_argument("--skip-existing", action="store_true", default=True)
    args = p.parse_args()

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required!"

    # Load shared train+val visual + 30Hz kinematics bank ONCE
    init_enc = next((e for e in args.encoders if e != "no_demo"), args.encoders[0])
    shared_bank = DEX2DataBank(
        encoder_name=init_enc,
        splits_to_load=("train", "val"),
        device=device,
        gpu_resident_visual=bool(args.gpu_resident),
        action_horizon=args.action_horizon,
    )

    summaries: List[Dict[str, Any]] = []
    for enc in args.encoders:
        shared_bank.switch_encoder(enc)
        for seed in args.seeds:
            run_args = argparse.Namespace(
                encoder=enc,
                smoke_task=None,
                seed=seed,
                total_steps=args.total_steps,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                ema_decay=args.ema_decay,
                d_model=args.d_model,
                num_heads=args.num_heads,
                action_horizon=args.action_horizon,
                num_read_queries=args.num_read_queries,
                num_decoder_layers=args.num_decoder_layers,
                dropout=args.dropout,
                obs_dropout=args.obs_dropout,
                log_every=args.log_every,
                eval_every=args.eval_every,
                val_samples=args.val_samples,
                gpu_resident=args.gpu_resident,
                output_dir=args.output_dir,
                skip_existing=args.skip_existing,
            )
            res = run_training(run_args, shared_bank=shared_bank)
            summaries.append(
                {
                    "encoder": enc,
                    "seed": seed,
                    "best_step": res["best_step"],
                    "best_val_mse_52d": res["best_val_mse_52d"],
                    "final_val": res["final_val"],
                    "wall_s": res["wall_s"],
                }
            )

    out_summary = Path(args.output_dir).parent / "train_suite_summary.json"
    atomic_write_json({"runs": summaries, "total_wall_s": round(time.monotonic() - t0, 2)}, out_summary)
    print(f"[DEX2-Suite] ALL {len(summaries)} RUNS FINISHED in {(time.monotonic()-t0)/60:.2f}m!", flush=True)


if __name__ == "__main__":
    main()
