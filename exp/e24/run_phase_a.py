"""E24 Phase A Queue Runner — Train + 5-Protocol Closed-Loop Evaluation on a Single Physical GPU.

Strictly pins:
  - Policy training & policy server: `CUDA_VISIBLE_DEVICES=<GPU_UUID>`
  - MuJoCo EGL closed-loop workers: `CUDA_VISIBLE_DEVICES=""`, `MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID=<egl_id>`
Reuses `e22.policy_server` and `e21.eval_closed_loop` for 100% bit-exact evaluation parity
with E21/E22/E23 (`seed_base=1000`, all 5 protocols: default/shifted/oracle_gt/counterfactual/no_demo).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import List

from e22 import REPO_ROOT
from e23.eval_phase2_closed_loop import run_one_protocol

from . import (
    ALL_PROTOCOLS,
    DEFAULT_SEED,
    GPU_UUIDS,
    PHASE_A_CONDITIONS,
    PRIMARY_2X2_KEYS,
    CONTROL_MATCHU_KEYS,
    phase_a_eval_dir,
    phase_a_policy_dir,
)


def run_phase_a_job(
    *,
    condition: str,
    seed: int,
    gpu_id: int,
    protocols: List[str],
    workers: int = 20,
    shard_size: int = 25,
    max_batch: int = 24,
) -> None:
    cond = PHASE_A_CONDITIONS[condition]
    pol_dir = phase_a_policy_dir(condition, seed)
    eval_root = phase_a_eval_dir(condition, seed)
    gpu_uuid = GPU_UUIDS[gpu_id]

    t0 = time.monotonic()
    # 1. Train policy if not already completed
    if not ((pol_dir / "best.pt").is_file() and (pol_dir / "last_ema.pt").is_file()):
        train_env = os.environ.copy()
        train_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        train_env["OMP_NUM_THREADS"] = "4"
        train_env["OPENBLAS_NUM_THREADS"] = "1"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "e24.train_phase_a",
            "--condition",
            condition,
            "--seed",
            str(seed),
            "--allow-diagnostic-oracle",
            "--skip-if-done",
        ]
        print(f"\n=== [E24 GPU {gpu_id}] TRAIN {cond.cell_label} ({condition}) seed={seed} ===", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=train_env, check=True)
    else:
        print(f"=== [E24 GPU {gpu_id}] TRAIN {cond.cell_label} ({condition}) seed={seed} already complete; skipping ===", flush=True)

    # 2. Closed-loop 5-protocol evaluation on best.pt
    ckpt = pol_dir / "best.pt"
    assert ckpt.is_file(), f"Missing trained checkpoint {ckpt}"
    for proto in protocols:
        nq = 20 if proto == "no_demo" else 50
        print(
            f"=== [E24 GPU {gpu_id}] EVAL {cond.cell_label} ({condition}) seed={seed} -> {proto} (nq={nq}) ===",
            flush=True,
        )
        run_one_protocol(
            checkpoint=ckpt,
            eval_root=eval_root,
            prompt_mode=proto,
            method_key=cond.encoder_key,
            seed=seed,
            gpu_id=gpu_id,
            n_queries=nq,
            workers=workers,
            shard_size=shard_size,
            max_batch=max_batch,
            seed_base=1000,
        )
    print(
        f"=== [E24 GPU {gpu_id}] FINISHED {cond.cell_label} ({condition}) seed={seed} in {(time.monotonic() - t0) / 60.0:.1f} min ===",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True, choices=sorted(GPU_UUIDS.keys()))
    p.add_argument(
        "--conditions",
        nargs="+",
        default=list(PRIMARY_2X2_KEYS),
        choices=list(PHASE_A_CONDITIONS.keys()) + ["primary_2x2", "controls", "all"],
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--protocols", nargs="+", default=list(ALL_PROTOCOLS))
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    args = p.parse_args()

    resolved: List[str] = []
    for item in args.conditions:
        if item == "primary_2x2":
            resolved.extend(PRIMARY_2X2_KEYS)
        elif item == "controls":
            resolved.extend(CONTROL_MATCHU_KEYS)
        elif item == "all":
            resolved.extend(list(PRIMARY_2X2_KEYS) + list(CONTROL_MATCHU_KEYS))
        else:
            resolved.append(item)
    # Deduplicate preserving order
    ordered = list(dict.fromkeys(resolved))

    for cond_key in ordered:
        run_phase_a_job(
            condition=cond_key,
            seed=args.seed,
            gpu_id=args.gpu,
            protocols=args.protocols,
            workers=args.workers,
            shard_size=args.shard_size,
            max_batch=args.max_batch,
        )


if __name__ == "__main__":
    main()
