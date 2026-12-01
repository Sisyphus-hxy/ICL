"""E21 Sharded Parallel Closed-Loop LIBERO-Gen Goal Chain Evaluator.

Reuses the exact rollout loop, determinism, init states, DDIM step seeds, physical
subgoal predicates, counterfactual DFR / Wrong-Demo Orig SR tracking, and mutually-
exclusive failure-type taxonomy from `e20.eval_closed_loop._run_shard`, while splitting
each task's 50 layouts into balanced sub-shards (default 25 layouts/shard -> 20 parallel
workers per GPU) to cut evaluation wall-clock time ~2x on our 128-core host.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from e5.eval_libero_chain import (
    CHAIN_SPLIT,
    MAX_STEPS,
    N_QUERIES,
    _atomic_write_json,
    get_chain_tasks,
)
from e7.policy_server import ORACLE_GT_EXPERTS_DIR
from e20.eval_closed_loop import _run_shard


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--prompt-mode",
        type=str,
        required=True,
        choices=("default", "shifted", "oracle_gt", "counterfactual", "no_demo"),
    )
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--arch-key", type=str, default="")
    p.add_argument("--model-key", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-queries", type=int, default=N_QUERIES)
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--egl-id", type=int, default=None)
    args = p.parse_args()

    t_start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = get_chain_tasks()

    jobs = []
    shard_sz = max(1, int(args.shard_size))
    if args.n_queries <= shard_sz and args.workers >= 20:
        shard_sz = max(1, (args.n_queries + 1) // 2)
    for ti, task in enumerate(tasks):
        if args.prompt_mode == "oracle_gt":
            tdir = ORACLE_GT_EXPERTS_DIR / task
            if not tdir.is_dir():
                continue
            layouts = sorted(
                int(qdir.name.split("_")[-1])
                for qdir in tdir.glob("query_*")
                if (qdir / "demo.hdf5").is_file()
            )
            layouts = [qi for qi in layouts if qi < args.n_queries]
            if not layouts:
                continue
        else:
            layouts = list(range(args.n_queries))

        for lo in range(0, len(layouts), shard_sz):
            sub_layouts = layouts[lo : lo + shard_sz]
            jobs.append(
                (
                    ti,
                    task,
                    tasks,
                    sub_layouts,
                    args.prompt_mode,
                    str(args.socket),
                    str(args.output),
                    args.max_steps,
                    args.seed_base,
                    args.egl_id,
                )
            )

    ctx = multiprocessing.get_context("spawn")
    all_rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
        for res in ex.map(_run_shard, jobs):
            all_rows.extend(res)

    all_rows.sort(key=lambda r: (r["task"], r["layout"]))

    csv_path = args.output / "rollout_results.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    n_total = len(all_rows)
    n_dfr = sum(1 for r in all_rows if r["demo_following_success"])
    n_orig = sum(1 for r in all_rows if r["orig_task_success"])
    n_step1_ever = sum(1 for r in all_rows if r["step1_ever"])
    n_step1_final = sum(1 for r in all_rows if r["step1_final"])
    fail_counts = dict(Counter(r["failure_type"] for r in all_rows))

    per_task: Dict[str, Any] = {}
    for task in tasks:
        tr = [r for r in all_rows if r["task"] == task]
        if not tr:
            continue
        per_task[task] = {
            "trials": len(tr),
            "demo_following_successes": sum(1 for r in tr if r["demo_following_success"]),
            "demo_following_rate": sum(1 for r in tr if r["demo_following_success"]) / len(tr),
            "orig_task_successes": sum(1 for r in tr if r["orig_task_success"]),
            "orig_task_rate": sum(1 for r in tr if r["orig_task_success"]) / len(tr),
            "step1_ever_rate": sum(1 for r in tr if r["step1_ever"]) / len(tr),
            "failure_types": dict(Counter(r["failure_type"] for r in tr)),
        }

    summary = {
        "arch_key": args.arch_key,
        "model_key": args.model_key,
        "seed": int(args.seed),
        "checkpoint": args.checkpoint,
        "split": CHAIN_SPLIT,
        "prompt_mode": args.prompt_mode,
        "trials": n_total,
        "successes": n_dfr if args.prompt_mode != "counterfactual" else n_orig,
        "success_rate": (n_dfr if args.prompt_mode != "counterfactual" else n_orig) / max(n_total, 1),
        "demo_following_successes": n_dfr,
        "demo_following_rate": n_dfr / max(n_total, 1),
        "orig_task_successes": n_orig,
        "orig_task_rate": n_orig / max(n_total, 1),
        "step1_ever_rate": n_step1_ever / max(n_total, 1),
        "step1_final_rate": n_step1_final / max(n_total, 1),
        "mean_max_w": float(np.mean([r["mean_max_w"] for r in all_rows])) if all_rows else 0.0,
        "failure_types": fail_counts,
        "wall_seconds": round(time.monotonic() - t_start, 1),
        "per_task": per_task,
    }
    _atomic_write_json(summary, args.output / "test_summary.json")
    print(
        f"[E21Eval DONE] {args.arch_key}/{args.model_key}/s{args.seed} [{args.prompt_mode}]: "
        f"DFR={n_dfr}/{n_total} ({100*summary['demo_following_rate']:.2f}%), "
        f"OrigSR={n_orig}/{n_total} ({100*summary['orig_task_rate']:.2f}%), "
        f"Step1={100*summary['step1_ever_rate']:.1f}%, "
        f"fails={fail_counts}, wall={summary['wall_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
