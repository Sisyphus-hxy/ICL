#!/usr/bin/env python3
"""Memory-Safe Shared-RAM Parallel Pretrain Launcher for D7.B.

Loads the 53.7 GB FP16 LIBERO-Gen training feature pool ONCE into CPU shared memory (`share_memory_()`)
and spawns parallel worker processes (`d7b_24`, `d7b_32`, `d7b_48`) on the assigned GPU so all
concurrent workers share ONE physical RAM copy (zero RAM duplication, zero page-cache eviction).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d7_b import (
    D2_STAGE1_CKPT,
    D7B_LOG_DIR,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    FULL_PRETRAIN_STEPS,
    PRIORITY_VARIANTS,
    VARIANT_SPECS,
    ensure_dirs,
)
from exp_d.d7_b.data import load_shared_train_store
from exp_d.d7_b.pretrain import parse_args as parse_pretrain_args, train_variant_core


def _worker_main(
    variant: str,
    worker_argv: List[str],
    log_path_str: str,
    shared_feats: torch.Tensor,
    shared_bm_meta: Dict[str, Dict[str, Any]],
) -> None:
    """Spawned worker: redirects stdout/stderr to per-variant log and runs full pretrain + export."""
    log_path = Path(log_path_str)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", buffering=1) as log_f:
        sys.stdout = log_f
        sys.stderr = log_f
        print(
            f"=== [D7.B Parallel Worker:{variant}] pid={os.getpid()} "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')} ===",
            flush=True,
        )
        args = parse_pretrain_args(worker_argv)
        train_variant_core(args, shared_feats=shared_feats, shared_bm_meta=shared_bm_meta)
        print(f"=== [D7.B Parallel Worker:{variant}] COMPLETED ===", flush=True)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D7.B Shared-RAM Parallel Pretrain Launcher")
    p.add_argument("--variants", nargs="+", default=list(PRIORITY_VARIANTS), choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--stage1-ckpt", type=Path, default=D2_STAGE1_CKPT)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--total-steps", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--stop-step", type=int, default=FULL_PRETRAIN_STEPS)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--skip-export", action="store_true")
    p.add_argument("--log-prefix", type=str, default="pretrain")
    args = p.parse_args()

    t0 = time.monotonic()
    print(
        f"[D7.B Parallel] Loading ONE shared CPU RAM pool for {len(args.variants)} parallel workers: "
        f"{args.variants}",
        flush=True,
    )
    shared_feats, shared_bm_meta = load_shared_train_store(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        share_memory=True,
        storage_device="cpu",
    )
    print(
        f"[D7.B Parallel] Shared pool ready ({shared_feats.nbytes/1e9:.2f} GB, is_shared={shared_feats.is_shared()}) "
        f"in {time.monotonic()-t0:.1f}s. Spawning workers...",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    procs: List[Tuple[str, Any]] = []
    for variant in args.variants:
        w_argv = [
            "--variant", variant,
            "--seed", str(args.seed),
            "--stage1-ckpt", str(args.stage1_ckpt),
            "--p4x4-cache-dir", str(args.p4x4_cache_dir),
            "--s4-cache-dir", str(args.s4_cache_dir),
            "--total-steps", str(args.total_steps),
            "--stop-step", str(args.stop_step),
            "--log-every", str(args.log_every),
            "--eval-every", str(args.eval_every),
        ]
        if args.skip_export:
            w_argv.append("--skip-export")
        log_path = D7B_LOG_DIR / f"{args.log_prefix}_{variant}.log"
        proc = ctx.Process(
            target=_worker_main,
            args=(variant, w_argv, str(log_path), shared_feats, shared_bm_meta),
            name=f"d7b_{variant}",
        )
        proc.start()
        print(f"[D7.B Parallel] Started worker {variant} (pid={proc.pid}) -> {log_path}", flush=True)
        procs.append((variant, proc))
        # Stagger startup by 2s to avoid simultaneous Stage-1 disk read / CUDA context init spike
        time.sleep(2.0)

    failed = []
    for variant, proc in procs:
        proc.join()
        code = proc.exitcode
        print(
            f"[D7.B Parallel] Worker {variant} exited with code={code} (elapsed={time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        if code != 0:
            failed.append((variant, code))

    del shared_feats
    if failed:
        raise RuntimeError(f"D7.B parallel pretrain failed workers: {failed}")
    print(f"[D7.B Parallel] ALL {len(args.variants)} workers completed cleanly in {time.monotonic()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
