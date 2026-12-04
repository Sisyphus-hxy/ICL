"""RLBench-18 Held-Out Task Generalization (12 Train Tasks -> 6 Unseen Tasks) 5% BC Evaluator.

Trains compact paired `X_Res_Vis` policies on ONLY 12 RLBench training tasks (5% S5 = 60 eps)
and evaluates offline DDIM action prediction MSE (Cross-Demo, Self, Wrong-Demo, No-Demo)
on the 6 strictly HELD-OUT unseen RLBench tasks (`val` + `test` demos), across all 3 paired
`(encoder_seed, policy_seed)` splits!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch

from e5.train import atomic_write_json
from e21.train import evaluate_offline_validation
from e29.policy_server import load_e29_policy_from_ckpt

from . import CELLS, E30_RLBENCH_DIR, SEEDS
from .bank import E30TransferBank
from .cache_rlbench import RLBENCH_CACHE_DIR
from .train_policy import train_e30_downstream


def run_heldout_one(cell: str, seed: int, steps: int = 4000, skip_if_done: bool = True) -> Dict[str, Any]:
    splits = json.loads((RLBENCH_CACHE_DIR / "heldout_task_splits.json").read_text())
    sp = splits[str(seed)]
    out_dir = E30_RLBENCH_DIR / "heldout_12to6" / cell / f"seed_{seed}"
    res_path = out_dir / "heldout_eval.json"
    if skip_if_done and res_path.is_file():
        print(f"[E30 RLB Heldout] Skipping completed {res_path}", flush=True)
        return json.loads(res_path.read_text())

    tr_args = argparse.Namespace(
        benchmark="rlbench",
        cell=cell,
        encoder_seed=seed,
        policy_seed=seed,
        output_dir=out_dir,
        total_steps=steps,
        val_every_steps=max(500, steps // 4),
        batch_size=256,
        lr=1.5e-4,
        min_lr=1e-5,
        beta1=0.9,
        beta2=0.95,
        weight_decay=0.01,
        warmup_steps=300,
        grad_clip=1.0,
        ema_decay=0.999,
        dropout=0.1,
        self_ratio=0.025,
        val_ddim_samples=1024,
        val_fold="val",
        train_tasks=sp["train_tasks"],
        val_tasks=sp["train_tasks"],  # Select best.pt strictly on seen-12 val (ZERO heldout leakage!)
        no_bf16=False,
        skip_if_done=skip_if_done,
    )
    ckpt = train_e30_downstream(tr_args)

    # Now evaluate `best.pt` strictly on the 6 HELD-OUT unseen tasks (test fold)!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, encoder, _ = load_e29_policy_from_ckpt(ckpt, device=device)
    ho_bank = E30TransferBank(
        benchmark="rlbench",
        encoder=encoder,
        device=device,
        seed=seed,
        use_bf16=device.type == "cuda",
        cache_train_z_self=False,
        train_tasks_allowlist=sp["train_tasks"],
        val_tasks_allowlist=sp["heldout_tasks"],
        val_fold="test",
    )
    ho_val = evaluate_offline_validation(
        policy,
        encoder,
        ho_bank,
        batch_size=256,
        ddim_max_samples=1024,
        val_seed=12345,
        use_bf16=device.type == "cuda",
    )
    payload = {
        "cell": cell,
        "seed": int(seed),
        "train_tasks_12": sp["train_tasks"],
        "heldout_tasks_6": sp["heldout_tasks"],
        "checkpoint": str(ckpt),
        "heldout_test_eval": ho_val,
    }
    atomic_write_json(payload, res_path)
    print(
        f"[E30 RLB Heldout DONE] {cell}/s{seed}: "
        f"unseen6_cross_mse10={ho_val['ddim']['cross']['action10_mse']:.5f} "
        f"wrong_r={ho_val['wrong_demo_ratio']:.3f} nodemo_r={ho_val['no_demo_ratio']:.3f}",
        flush=True,
    )
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", nargs="+", default=list(CELLS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--skip-if-done", action="store_true")
    args = p.parse_args()
    for cell in args.cells:
        for seed in args.seeds:
            run_heldout_one(cell, seed, steps=args.steps, skip_if_done=args.skip_if_done)


if __name__ == "__main__":
    main()
