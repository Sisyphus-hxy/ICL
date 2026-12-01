"""Multi-GPU Single-Card Queue Orchestrator for E21 (GPUs 0, 1, 2, 6).

Each worker thread owns exactly ONE physical GPU (selected via UUID) and sequentially
executes `(train -> 5-protocol closed-loop eval)` jobs pulled from a shared FIFO queue,
skipping any already-completed stage automatically so runs are 100% resumable.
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

from . import (
    E21_OUTPUT_DIR,
    EXP1_ARCH_KEYS,
    EXP2_ARCH_KEYS,
    EXP3_ARCH_KEYS,
    GPU_UUIDS,
    REPO_ROOT,
    SEEDS,
)


def _policy_dir(arch_key: str, model_key: str, seed: int) -> Path:
    return E21_OUTPUT_DIR / "policies" / arch_key / model_key / f"seed{seed}"


def _eval_dir(arch_key: str, model_key: str, seed: int) -> Path:
    return E21_OUTPUT_DIR / "eval" / arch_key / model_key / f"seed{seed}"


def _is_train_done(pdir: Path) -> bool:
    return (pdir / "best.pt").is_file() and (pdir / "last_ema.pt").is_file()


def _is_eval_done(edir: Path, protocols: List[str]) -> bool:
    return all((edir / pr / "test_summary.json").is_file() for pr in protocols)


def _build_jobs(phase: str, manifest_path: Path | None) -> List[Dict[str, Any]]:
    if manifest_path is not None:
        return json.loads(manifest_path.read_text())

    all_core = EXP1_ARCH_KEYS + EXP2_ARCH_KEYS + EXP3_ARCH_KEYS
    jobs: List[Dict[str, Any]] = []
    if phase == "wave1_s42":
        for ak in all_core:
            jobs.append({"arch_key": ak, "model_key": "e19_g2", "seed": 42})
    elif phase == "exp1_s42":
        for ak in EXP1_ARCH_KEYS:
            jobs.append({"arch_key": ak, "model_key": "e19_g2", "seed": 42})
    elif phase == "exp23_s42":
        for ak in EXP2_ARCH_KEYS + EXP3_ARCH_KEYS:
            jobs.append({"arch_key": ak, "model_key": "e19_g2", "seed": 42})
    elif phase == "exp1_rest":
        for s in (123, 777):
            for ak in EXP1_ARCH_KEYS:
                jobs.append({"arch_key": ak, "model_key": "e19_g2", "seed": s})
    elif phase == "exp23_rest":
        for s in (123, 777):
            for ak in EXP2_ARCH_KEYS + EXP3_ARCH_KEYS:
                jobs.append({"arch_key": ak, "model_key": "e19_g2", "seed": s})
    elif phase == "all_core":
        for s in SEEDS:
            for ak in all_core:
                jobs.append({"arch_key": ak, "model_key": "e19_g2", "seed": s})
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
    extra_train_args: List[str],
) -> Tuple[bool, str]:
    arch_key = str(job["arch_key"])
    model_key = str(job.get("model_key", "e19_g2"))
    seed = int(job["seed"])
    pdir = _policy_dir(arch_key, model_key, seed)
    edir = _eval_dir(arch_key, model_key, seed)
    tag = f"{arch_key}/{model_key}/seed{seed}"
    py_bin = sys.executable

    t0 = time.monotonic()
    try:
        # 1. Train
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
                    "e21.train",
                    "--arch-key",
                    arch_key,
                    "--model-key",
                    model_key,
                    "--seed",
                    str(seed),
                    "--output-dir",
                    str(pdir),
                    "--skip-if-done",
                ] + extra_train_args
                if "lambda_align" in job and job["lambda_align"] is not None:
                    cmd += ["--lambda-align", str(job["lambda_align"])]
                print(f"[GPU {gpu_id}] START train: {tag}", flush=True)
                with open(pdir / "train.log", "w") as f_log:
                    subprocess.run(
                        cmd, cwd=str(REPO_ROOT), env=env, stdout=f_log, stderr=subprocess.STDOUT, check=True
                    )
                print(
                    f"[GPU {gpu_id}] DONE  train: {tag} ({time.monotonic()-t0:.0f}s)",
                    flush=True,
                )

        # 2. Eval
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
                    "e21.run_eval_suite",
                    "--checkpoint",
                    str(ckpt),
                    "--eval-root",
                    str(edir),
                    "--arch-key",
                    arch_key,
                    "--model-key",
                    model_key,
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
    p.add_argument("--phase", type=str, default="wave1_s42")
    p.add_argument("--manifest", type=Path, default=None)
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
    p.add_argument("--nodemo-queries", type=int, default=50)
    p.add_argument("--no-z-self-cache", action="store_true")
    args = p.parse_args()

    jobs = _build_jobs(args.phase, args.manifest)
    q: queue.Queue[Dict[str, Any]] = queue.Queue()
    for j in jobs:
        q.put(j)

    extra_train_args: List[str] = []
    if args.no_z_self_cache:
        extra_train_args.append("--no-z-self-cache")

    print(
        f"[E21Queue] Starting {len(jobs)} jobs ({args.mode}) on GPUs {args.gpus} "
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
                extra_train_args=extra_train_args,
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
        f"[E21Queue] Finished {n_ok}/{len(results)} OK, {n_fail} FAIL in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    for ok, msg in results:
        if not ok:
            print(f"  ERROR: {msg}", flush=True)
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
