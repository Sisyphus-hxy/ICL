"""E23 Donor Pairing Causal Diagnosis — GPU Queue Runner (Train + 5-Protocol Closed-Loop Eval).

Runs a sequence of `(condition, seed)` jobs on a single physical GPU (0 or 1), reusing
strict E23/E22 GPU UUID & MuJoCo EGL isolation (`e23/eval_phase2_closed_loop.py`).

For `C_baseline_top8` with `seed=42`, automatically links/reuses the existing identical E23-C
artifacts (`e23/outputs/phase2_closed_loop/{policies,eval}/C_full_anchor/seed42`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

from e22 import REPO_ROOT

from . import E23_EVAL_DIR, E23_POLICIES_DIR, GPU_UUIDS
from .donor_diagnosis import (
    DIAG_CONDITIONS,
    E23_DIAG_EVAL_DIR,
    E23_DIAG_POLICIES_DIR,
)
from .eval_phase2_closed_loop import run_one_protocol

ALL_PROTOCOLS: Tuple[str, ...] = ("default", "shifted", "oracle_gt", "counterfactual", "no_demo")


def ensure_baseline_seed42_symlink() -> None:
    """Reuse existing E23-C seed42 policy & 5-protocol eval via symlinks to avoid duplicate compute."""
    src_pol = E23_POLICIES_DIR / "C_full_anchor" / "seed42"
    dst_pol = E23_DIAG_POLICIES_DIR / "C_baseline_top8" / "seed42"
    src_ev = E23_EVAL_DIR / "C_full_anchor" / "seed42"
    dst_ev = E23_DIAG_EVAL_DIR / "C_baseline_top8" / "seed42"

    for src, dst in ((src_pol, dst_pol), (src_ev, dst_ev)):
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src, dst)
            print(f"[DiagRunner] Linked {dst} -> {src}", flush=True)


def run_job(
    *,
    condition: str,
    seed: int,
    gpu_id: int,
    protocols: List[str],
    workers: int = 16,
    max_batch: int = 24,
) -> None:
    if condition == "C_baseline_top8" and seed == 42:
        ensure_baseline_seed42_symlink()

    spec = DIAG_CONDITIONS[condition]
    pol_dir = E23_DIAG_POLICIES_DIR / condition / f"seed{seed}"
    eval_root = E23_DIAG_EVAL_DIR / condition / f"seed{seed}"
    gpu_uuid = GPU_UUIDS[gpu_id]

    t0 = time.monotonic()
    # 1. Train policy if not already finished
    if not ((pol_dir / "best.pt").is_file() and (pol_dir / "last_ema.pt").is_file()):
        train_env = os.environ.copy()
        train_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        train_env["OMP_NUM_THREADS"] = "4"
        train_env["OPENBLAS_NUM_THREADS"] = "1"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "e23.train_donor_diag",
            "--condition",
            condition,
            "--seed",
            str(seed),
            "--skip-if-done",
        ]
        if spec["diagnostic_oracle"]:
            cmd.append("--allow-diagnostic-oracle")
        print(f"\n=== [GPU {gpu_id}] TRAIN {condition}/seed{seed} ===", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=train_env, check=True)
    else:
        print(f"=== [GPU {gpu_id}] TRAIN {condition}/seed{seed} already complete; skipping ===", flush=True)

    # 2. Closed-loop 5-protocol evaluation on best.pt
    ckpt = pol_dir / "best.pt"
    assert ckpt.is_file(), f"Missing trained checkpoint {ckpt}"
    for proto in protocols:
        nq = 20 if proto == "no_demo" else 50
        print(f"=== [GPU {gpu_id}] EVAL {condition}/seed{seed} -> {proto} (nq={nq}) ===", flush=True)
        run_one_protocol(
            checkpoint=ckpt,
            eval_root=eval_root,
            prompt_mode=proto,
            method_key=str(spec["method_key"]),
            seed=seed,
            gpu_id=gpu_id,
            n_queries=nq,
            workers=workers,
            shard_size=25,
            max_batch=max_batch,
            seed_base=1000,
        )
    print(
        f"=== [GPU {gpu_id}] FINISHED {condition}/seed{seed} in {(time.monotonic() - t0) / 60.0:.1f} min ===",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True, choices=sorted(GPU_UUIDS.keys()))
    p.add_argument(
        "--jobs",
        nargs="+",
        required=True,
        help="List of jobs formatted as `<condition>:<seed>`, e.g. O_task_top8:42 F_xs_top1:42",
    )
    p.add_argument("--protocols", nargs="+", default=list(ALL_PROTOCOLS))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-batch", type=int, default=24)
    args = p.parse_args()

    ensure_baseline_seed42_symlink()
    for item in args.jobs:
        cond, seed_s = item.split(":")
        if cond not in DIAG_CONDITIONS:
            raise ValueError(f"Unknown condition {cond!r}; valid: {list(DIAG_CONDITIONS.keys())}")
        run_job(
            condition=cond,
            seed=int(seed_s),
            gpu_id=args.gpu,
            protocols=args.protocols,
            workers=args.workers,
            max_batch=args.max_batch,
        )


if __name__ == "__main__":
    main()
