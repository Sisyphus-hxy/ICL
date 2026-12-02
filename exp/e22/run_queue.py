"""Multi-GPU Single-Card Queue Orchestrator for E22 (GPUs 0, 1, 2, 6).

Each worker thread owns strictly ONE physical GPU (selected via UUID) and sequentially
executes `(train -> 5-protocol closed-loop eval)` jobs from a shared FIFO queue.
100% resumable: automatically skips any already-completed training or protocol eval,
and automatically links verified bit-identical 100% seed42 E21 runs where applicable.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from e21 import E21_OUTPUT_DIR

from . import (
    DEFAULT_POLICY_SEED,
    E22_METHODS,
    EXP1_METHOD_KEYS,
    GPU_UUIDS,
    REPO_ROOT,
    eval_dir_for,
    policy_dir_for,
)


def _is_train_done(pdir: Path) -> bool:
    return (pdir / "best.pt").is_file() and (pdir / "last_ema.pt").is_file()


def _is_eval_done(edir: Path, protocols: List[str]) -> bool:
    return all((edir / pr / "test_summary.json").is_file() for pr in protocols)


def link_verified_e21_100pct_runs(seed: int = DEFAULT_POLICY_SEED) -> None:
    """Symlink verified bit-identical 100% E21 runs into E22 hierarchy if not already present."""
    for mk, spec in E22_METHODS.items():
        if spec.e21_reuse_100_key is None:
            continue
        e21_arch, e21_enc = spec.e21_reuse_100_key
        src_p = E21_OUTPUT_DIR / "policies" / e21_arch / e21_enc / f"seed{seed}"
        src_e = E21_OUTPUT_DIR / "eval" / e21_arch / e21_enc / f"seed{seed}"
        dst_p = policy_dir_for(mk, 100, seed)
        dst_e = eval_dir_for(mk, 100, seed)
        if src_p.is_dir() and not dst_p.exists():
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src_p, dst_p)
            print(f"[E22Queue] Linked verified 100% E21 policy: {dst_p} -> {src_p}", flush=True)
        if src_e.is_dir() and not dst_e.exists():
            dst_e.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src_e, dst_e)
            print(f"[E22Queue] Linked verified 100% E21 eval  : {dst_e} -> {src_e}", flush=True)


def build_jobs(phase: str, seed: int = DEFAULT_POLICY_SEED) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    if phase == "all_s42":
        # Priority order:
        #   1) 100% missing baselines + causal ablation (g2_no_reuse, random_init, g2_min_nocycle)
        #   2) 5% extreme low-data regime across all 6 Exp 1 methods
        #   3) 10% low-data regime across all 6 Exp 1 methods
        #   4) 25% medium-data regime across all 6 Exp 1 methods
        #   5) 50% high-data regime across all 6 Exp 1 methods
        for mk in ("g2_no_reuse", "random_init", "g2_min_nocycle"):
            jobs.append({"method_key": mk, "pct": 100, "seed": seed})
        for pct in (5, 10, 25, 50):
            for mk in EXP1_METHOD_KEYS:
                jobs.append({"method_key": mk, "pct": pct, "seed": seed})
    elif phase == "exp2_100":
        for mk in ("g2_no_reuse", "random_init", "g2_min_nocycle"):
            jobs.append({"method_key": mk, "pct": 100, "seed": seed})
    elif phase in ("pct005", "pct010", "pct025", "pct050"):
        pct = int(phase[3:])
        for mk in EXP1_METHOD_KEYS:
            jobs.append({"method_key": mk, "pct": pct, "seed": seed})
    else:
        raise ValueError(f"Unknown phase={phase!r}")
    return jobs


def _run_job_on_gpu(
    gpu_id: int,
    job: Dict[str, Any],
    *,
    mode: str,
    protocols: List[str],
    eval_workers: int,
    shard_size: int,
    nodemo_queries: int,
) -> Tuple[bool, str]:
    mk = str(job["method_key"])
    pct = int(job["pct"])
    seed = int(job["seed"])
    pdir = policy_dir_for(mk, pct, seed)
    edir = eval_dir_for(mk, pct, seed)
    tag = f"{mk}/pct{pct:03d}/seed{seed}"
    py_bin = sys.executable

    t0 = time.monotonic()
    try:
        if mode in ("train_only", "train_and_eval"):
            if _is_train_done(pdir):
                print(f"[GPU {gpu_id}] SKIP train (already done): {tag}", flush=True)
            else:
                pdir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = GPU_UUIDS[gpu_id]
                env["OMP_NUM_THREADS"] = "4"
                env["OPENBLAS_NUM_THREADS"] = "1"
                cmd = [
                    py_bin,
                    "-u",
                    "-m",
                    "e22.train",
                    "--method-key",
                    mk,
                    "--action-budget-pct",
                    str(pct),
                    "--seed",
                    str(seed),
                    "--output-dir",
                    str(pdir),
                    "--skip-if-done",
                ]
                print(f"[GPU {gpu_id}] START train: {tag}", flush=True)
                with open(pdir / "train.log", "w") as f_log:
                    subprocess.run(
                        cmd, cwd=str(REPO_ROOT), env=env, stdout=f_log, stderr=subprocess.STDOUT, check=True
                    )
                print(f"[GPU {gpu_id}] DONE  train: {tag} ({time.monotonic()-t0:.0f}s)", flush=True)

        if mode in ("eval_only", "train_and_eval"):
            ckpt = pdir / "best.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing checkpoint for eval: {ckpt}")
            if _is_eval_done(edir, protocols):
                print(f"[GPU {gpu_id}] SKIP eval  (already done): {tag}", flush=True)
            else:
                edir.mkdir(parents=True, exist_ok=True)
                t_ev = time.monotonic()
                cmd = [
                    py_bin,
                    "-u",
                    "-m",
                    "e22.run_eval_suite",
                    "--checkpoint",
                    str(ckpt),
                    "--eval-root",
                    str(edir),
                    "--method-key",
                    mk,
                    "--seed",
                    str(seed),
                    "--gpu",
                    str(gpu_id),
                    "--workers",
                    str(eval_workers),
                    "--shard-size",
                    str(shard_size),
                    "--nodemo-queries",
                    str(nodemo_queries),
                    "--protocols",
                ] + protocols
                print(f"[GPU {gpu_id}] START eval : {tag}", flush=True)
                with open(edir / "eval.log", "w") as f_log:
                    subprocess.run(
                        cmd, cwd=str(REPO_ROOT), stdout=f_log, stderr=subprocess.STDOUT, check=True
                    )
                print(
                    f"[GPU {gpu_id}] DONE  eval : {tag} ({time.monotonic()-t_ev:.0f}s, total {time.monotonic()-t0:.0f}s)",
                    flush=True,
                )
        return True, f"OK {tag} ({time.monotonic()-t0:.0f}s)"
    except Exception as exc:
        print(f"[GPU {gpu_id}] FAIL {tag}: {exc}", flush=True)
        return False, f"FAIL {tag}: {exc}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 6])
    p.add_argument("--phase", type=str, default="all_s42")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_POLICY_SEED)
    p.add_argument(
        "--mode",
        type=str,
        default="train_and_eval",
        choices=("train_only", "eval_only", "train_and_eval"),
    )
    p.add_argument(
        "--protocols",
        nargs="+",
        default=["default", "shifted", "oracle_gt", "counterfactual", "no_demo"],
    )
    p.add_argument("--eval-workers", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--nodemo-queries", type=int, default=20)
    args = p.parse_args()

    link_verified_e21_100pct_runs(seed=args.seed)
    jobs = json.loads(args.manifest.read_text()) if args.manifest else build_jobs(args.phase, seed=args.seed)

    q: queue.Queue[Dict[str, Any]] = queue.Queue()
    for j in jobs:
        q.put(j)

    print(
        f"[E22Queue] Starting {len(jobs)} jobs ({args.mode}) on GPUs {args.gpus} "
        f"(eval_workers={args.eval_workers}, shard_size={args.shard_size}, nodemo_q={args.nodemo_queries})",
        flush=True,
    )
    results: List[Tuple[bool, str]] = []
    res_lock = threading.Lock()

    def _worker(gid: int) -> None:
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            ok, msg = _run_job_on_gpu(
                gid,
                job,
                mode=args.mode,
                protocols=args.protocols,
                eval_workers=args.eval_workers,
                shard_size=args.shard_size,
                nodemo_queries=args.nodemo_queries,
            )
            with res_lock:
                results.append((ok, msg))
            q.task_done()

    t0 = time.monotonic()
    threads = [threading.Thread(target=_worker, args=(g,), daemon=False) for g in args.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    n_ok = sum(1 for ok, _ in results if ok)
    n_fail = len(results) - n_ok
    print(
        f"[E22Queue] Finished {n_ok}/{len(results)} OK, {n_fail} FAIL in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    for ok, msg in results:
        if not ok:
            print(f"  ERROR: {msg}", flush=True)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
