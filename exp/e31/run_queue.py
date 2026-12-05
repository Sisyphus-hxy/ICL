"""E31 2-GPU Queue Orchestrator (Physical GPU 2 & GPU 3, RTX 6000D).

Runs training (`e31.train`) followed immediately by full 4-protocol Combination closed-loop
evaluation (`e30.eval_combination_cl`: default 500, shifted 500, counterfactual 200, no_demo 200)
on physical GPU 2 (UUID + EGL 2) and GPU 3 (UUID + EGL 3).

Supports resumable execution (`--skip-if-done` + per-layout `result.json` resume in E30 eval)
and wave-based scheduling:
  - `wave1`: 5% C (seeds 42/101/202) + Seed 42 full scaling curve (10/25/50/100% x A/B/C)
             + Seed 42 matched random-init D_rand_xres (5% & 100%)
  - `wave2`: Seeds 101 & 202 full scaling curve (10/25/50/100% x A/B/C)
  - `wave3`: Matched random-init D_rand_xres controls (5% & 100% x seeds 101/202, plus 10/25/50% s42)
  - `all`  : wave1 + wave2 + wave3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import List, Tuple

from . import (
    E31_LOGS_DIR,
    GPU_SPECS,
    REPO_ROOT,
    TRAIN_PYTHON,
    budget_tag,
    eval_dir_for,
    is_e30_reused,
    policy_dir_for,
)

Job = Tuple[str, int, int]  # (group, pct, seed)


def build_wave_jobs(wave: str) -> List[Job]:
    wave1: List[Job] = [
        # 5% C across all 3 seeds (completes 3-seed 5% comparison with reused E30 5% A/B)
        ("C_e2e_scratch", 5, 42),
        ("C_e2e_scratch", 5, 101),
        ("C_e2e_scratch", 5, 202),
        # Matched random-init control at 5% & 100% seed 42
        ("D_rand_xres", 5, 42),
        ("D_rand_xres", 100, 42),
        # Seed 42 full scaling curve (10%, 25%, 50%, 100% x A, B, C)
        ("C_e2e_scratch", 10, 42),
        ("A_base", 10, 42),
        ("B_reuse", 10, 42),
        ("C_e2e_scratch", 25, 42),
        ("A_base", 25, 42),
        ("B_reuse", 25, 42),
        ("C_e2e_scratch", 50, 42),
        ("A_base", 50, 42),
        ("B_reuse", 50, 42),
        ("C_e2e_scratch", 100, 42),
        ("A_base", 100, 42),
        ("B_reuse", 100, 42),
    ]
    wave2: List[Job] = []
    for seed in (101, 202):
        for pct in (10, 25, 50, 100):
            for group in ("C_e2e_scratch", "A_base", "B_reuse"):
                wave2.append((group, pct, seed))

    wave3: List[Job] = [
        # Multi-seed matched random-init controls at both ends (5% & 100% x seeds 101, 202)
        ("D_rand_xres", 5, 101),
        ("D_rand_xres", 5, 202),
        ("D_rand_xres", 100, 101),
        ("D_rand_xres", 100, 202),
    ]

    if wave == "wave1":
        return wave1
    if wave == "wave2":
        return wave2
    if wave == "wave3":
        return wave3
    if wave == "all":
        return wave1 + wave2 + wave3
    raise ValueError(f"Unknown wave={wave!r}")


def _is_eval_complete(edir: Path, protocols: Tuple[str, ...]) -> bool:
    return all((edir / p / "test_summary.json").is_file() for p in protocols)


def run_single_job(
    job: Job,
    *,
    gpu_id: int,
    protocols: Tuple[str, ...],
    eval_workers: int = 20,
    total_steps: int = 20000,
    val_every_steps: int = 2000,
    train_only: bool = False,
    eval_only: bool = False,
) -> None:
    group, pct, seed = job
    if is_e30_reused(group, pct):
        print(f"[GPU {gpu_id}] Reusing verified E30 5% run: {group}/pct005/s{seed}", flush=True)
        return

    spec = GPU_SPECS[gpu_id]
    uuid = str(spec["uuid"])
    egl_id = int(spec["egl_id"])
    pdir = policy_dir_for(group, pct, seed)
    edir = eval_dir_for(group, pct, seed)
    tag = f"{group}_{budget_tag(pct)}_s{seed}"

    E31_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    mpl_dir = REPO_ROOT / "e31" / "outputs" / ".tmp" / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = uuid
    env["MPLCONFIGDIR"] = str(mpl_dir)
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "1"

    t0 = time.monotonic()

    # 1. Train
    if not eval_only:
        if (pdir / "best.pt").is_file() and (pdir / "metrics.json").is_file():
            print(f"[GPU {gpu_id}] Train already done: {tag}", flush=True)
        else:
            log_path = E31_LOGS_DIR / f"train_{tag}.log"
            cmd = [
                str(TRAIN_PYTHON),
                "-u",
                "-m",
                "e31.train",
                "--group",
                group,
                "--action-budget-pct",
                str(pct),
                "--seed",
                str(seed),
                "--total-steps",
                str(total_steps),
                "--val-every-steps",
                str(val_every_steps),
                "--skip-if-done",
            ]
            print(f"[GPU {gpu_id}] START TRAIN {tag} -> {log_path}", flush=True)
            with open(log_path, "w") as f:
                subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            print(f"[GPU {gpu_id}] DONE  TRAIN {tag} ({time.monotonic()-t0:.0f}s)", flush=True)

    if train_only:
        return

    # 2. Closed-loop eval (exact unmodified E30 Combination protocol)
    if _is_eval_complete(edir, protocols):
        print(f"[GPU {gpu_id}] Eval already done: {tag}", flush=True)
        return

    ckpt = pdir / "best.pt"
    assert ckpt.is_file(), f"Missing trained checkpoint for eval: {ckpt}"
    eval_log = E31_LOGS_DIR / f"eval_{tag}.log"
    t1 = time.monotonic()
    cmd = [
        str(TRAIN_PYTHON),
        "-u",
        "-m",
        "e30.eval_combination_cl",
        "--role",
        "driver",
        "--cell",
        f"{group}_{budget_tag(pct)}",
        "--seed",
        str(seed),
        "--checkpoint",
        str(ckpt),
        "--output",
        str(edir),
        "--egl-id",
        str(egl_id),
        "--workers",
        str(eval_workers),
        "--protocols",
        *protocols,
    ]
    print(f"[GPU {gpu_id}] START EVAL  {tag} ({','.join(protocols)}) -> {eval_log}", flush=True)
    with open(eval_log, "w") as f:
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f"[GPU {gpu_id}] DONE  EVAL  {tag} ({time.monotonic()-t1:.0f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wave", type=str, required=True, choices=("wave1", "wave2", "wave3", "all"))
    p.add_argument("--gpu", type=int, required=True, choices=(2, 3))
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=2)
    p.add_argument("--eval-workers", type=int, default=20)
    p.add_argument("--total-steps", type=int, default=20000)
    p.add_argument("--val-every-steps", type=int, default=2000)
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"])
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    all_jobs = build_wave_jobs(args.wave)
    my_jobs = [j for i, j in enumerate(all_jobs) if i % args.num_shards == args.shard_idx]
    print(
        f"[E31 Queue] wave={args.wave} gpu={args.gpu} shard={args.shard_idx}/{args.num_shards} "
        f"jobs={len(my_jobs)}/{len(all_jobs)}: {my_jobs}",
        flush=True,
    )
    t_all = time.monotonic()
    for idx, job in enumerate(my_jobs, 1):
        print(f"[E31 Queue GPU {args.gpu}] ({idx}/{len(my_jobs)}) {job}", flush=True)
        run_single_job(
            job,
            gpu_id=args.gpu,
            protocols=tuple(args.protocols),
            eval_workers=args.eval_workers,
            total_steps=args.total_steps,
            val_every_steps=args.val_every_steps,
            train_only=args.train_only,
            eval_only=args.eval_only,
        )
    print(f"[E31 Queue GPU {args.gpu}] ALL {len(my_jobs)} JOBS DONE in {(time.monotonic()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
