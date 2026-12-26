#!/usr/bin/env python3
"""D15 Continuous Multi-GPU Orchestrator (Phase 1 -> Phase 2 -> Phase 3).

Dynamically dispatches jobs across idle GPUs with strict priority:
  - Priority order: [3, 4, 0, 1, 2, 5] (user requested GPUs 0,1,3,4 prioritizing 3,4,
    plus opportunistic use of other completely idle GPUs if available).
  - RoboLab Isaac Sim 6.0.1 eval jobs are restricted to RTX 6000D Blackwell GPUs [3, 4, 2, 5]
    for 100% hardware/OptiX renderer parity with D13.2 historical baselines.
  - Checks live `nvidia-smi` before every launch (never touches any GPU with >= 2,500 MiB used
    or >= 15% util occupied by other users).
  - Enforces Phase 1 completion (all 9 trainings + 9 closed-loop evals) before Phase 2, then
    automatically runs Phase 3 (`analyze_and_report.py`) with zero manual intervention.
  - Fully resumable: skips any completed policy training or closed-loop eval protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d15 import (
    D15_LOG_DIR,
    D15_MODELS,
    D15_OUTPUT_DIR,
    DEFAULT_SEED,
    PYTHON_BIN,
    d15_libero_chunk_cache_path,
    ensure_dirs,
    eval_dir,
    policy_dir,
)

# Priority order: 3, 4 first, then other fast RTX 6000D (2, 5) if idle, then A6000 (0, 1)
ALL_GPU_PRIORITY: Tuple[int, ...] = (3, 4, 2, 5, 0, 1)
ROBOLAB_EVAL_GPUS: Tuple[int, ...] = (3, 4, 2, 5)  # RTX 6000D sm_120 parity with D13.2


@dataclass
class JobSpec:
    job_id: str
    phase: int
    kind: str  # "libero_train", "libero_eval", "libero_eval_proto", "robolab_train", "robolab_eval"
    benchmark: str
    budget: str
    model: str
    depends_on: Optional[str] = None
    allowed_gpus: Tuple[int, ...] = ALL_GPU_PRIORITY
    port: int = 18700
    proto: Optional[str] = None


def _query_gpus() -> Dict[int, Dict[str, object]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    info: Dict[int, Dict[str, object]] = {}
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        idx = int(parts[0])
        info[idx] = {
            "uuid": parts[1],
            "mem_used": int(parts[2]),
            "mem_total": int(parts[3]),
            "util": int(parts[4]),
        }
    return info


def _is_csv_complete(csv_path: Path, expected_rows: int) -> bool:
    if not csv_path.is_file():
        return False
    try:
        n = sum(1 for _ in open(csv_path)) - 1
        return n >= expected_rows
    except Exception:
        return False


def is_job_done(job: JobSpec) -> bool:
    if job.kind in ("libero_train", "robolab_train"):
        pdir = policy_dir(job.benchmark, job.budget, job.model, DEFAULT_SEED)
        return (pdir / "best.pt").is_file() and (pdir / "val_gate.json").is_file()
    if job.kind == "libero_eval_proto":
        assert job.proto is not None
        edir = eval_dir(job.benchmark, job.budget, job.model, DEFAULT_SEED)
        return (
            _is_csv_complete(edir / job.proto / "rollout_results.csv", 500)
            and (edir / job.proto / "test_summary.json").is_file()
        )
    if job.kind == "libero_eval":
        edir = eval_dir(job.benchmark, job.budget, job.model, DEFAULT_SEED)
        return (
            _is_csv_complete(edir / "default" / "rollout_results.csv", 500)
            and (edir / "default" / "test_summary.json").is_file()
            and _is_csv_complete(edir / "shifted" / "rollout_results.csv", 500)
            and (edir / "shifted" / "test_summary.json").is_file()
        )
    if job.kind == "robolab_eval":
        edir = eval_dir("robolab", job.budget, job.model, DEFAULT_SEED)
        return (
            _is_csv_complete(edir / "default" / "rollout_results.csv", 240)
            and (edir / "default" / "test_summary.json").is_file()
            and _is_csv_complete(edir / "shifted" / "rollout_results.csv", 240)
            and (edir / "shifted" / "test_summary.json").is_file()
        )
    raise ValueError(job.kind)


def build_phase_jobs(phase: int) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    if phase == 1:
        # Phase 1: RoboLab 10 demos (fastest train, longest eval -> start early!), Combo 10%, Chain 10%
        port_base = 18700
        for i, m in enumerate(D15_MODELS):
            tr_id = f"p1_rl_d10_{m}_tr"
            ev_id = f"p1_rl_d10_{m}_ev"
            jobs.append(JobSpec(tr_id, 1, "robolab_train", "robolab", "d10", m))
            jobs.append(JobSpec(ev_id, 1, "robolab_eval", "robolab", "d10", m, depends_on=tr_id, allowed_gpus=ROBOLAB_EVAL_GPUS, port=port_base + 10 * i))
        for m in D15_MODELS:
            tr_id = f"p1_combo_pct010_{m}_tr"
            ev_id = f"p1_combo_pct010_{m}_ev"
            jobs.append(JobSpec(tr_id, 1, "libero_train", "combination", "pct010", m))
            jobs.append(JobSpec(ev_id, 1, "libero_eval", "combination", "pct010", m, depends_on=tr_id))
        for m in D15_MODELS:
            tr_id = f"p1_chain_pct010_{m}_tr"
            ev_id = f"p1_chain_pct010_{m}_ev"
            jobs.append(JobSpec(tr_id, 1, "libero_train", "chain", "pct010", m))
            jobs.append(JobSpec(ev_id, 1, "libero_eval", "chain", "pct010", m, depends_on=tr_id))
    elif phase == 2:
        # Phase 2: RoboLab 5 demos, Combo 20%, Chain 20%
        port_base = 18800
        for i, m in enumerate(D15_MODELS):
            tr_id = f"p2_rl_d05_{m}_tr"
            ev_id = f"p2_rl_d05_{m}_ev"
            jobs.append(JobSpec(tr_id, 2, "robolab_train", "robolab", "d05", m))
            jobs.append(JobSpec(ev_id, 2, "robolab_eval", "robolab", "d05", m, depends_on=tr_id, allowed_gpus=ROBOLAB_EVAL_GPUS, port=port_base + 10 * i))
        for m in D15_MODELS:
            tr_id = f"p2_combo_pct020_{m}_tr"
            ev_id = f"p2_combo_pct020_{m}_ev"
            jobs.append(JobSpec(tr_id, 2, "libero_train", "combination", "pct020", m))
            jobs.append(JobSpec(ev_id, 2, "libero_eval", "combination", "pct020", m, depends_on=tr_id))
        for m in D15_MODELS:
            tr_id = f"p2_chain_pct020_{m}_tr"
            jobs.append(JobSpec(tr_id, 2, "libero_train", "chain", "pct020", m))
            jobs.append(JobSpec(f"p2_chain_pct020_{m}_ev_def", 2, "libero_eval_proto", "chain", "pct020", m, depends_on=tr_id, proto="default"))
            jobs.append(JobSpec(f"p2_chain_pct020_{m}_ev_shf", 2, "libero_eval_proto", "chain", "pct020", m, depends_on=tr_id, proto="shifted"))
    return jobs


def launch_job(job: JobSpec, phys_gpu: int, gpu_uuid: str, workers: int) -> Tuple[subprocess.Popen, Path]:
    log_path = D15_LOG_DIR / f"{job.job_id}_gpu{phys_gpu}.log"
    pylibs = REPO_ROOT / "exp_d" / "d13_2" / "outputs" / "logs" / ".pylibs"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}:{pylibs}"
    env["MSGPACK_PUREPYTHON"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["E29_LIBERO_PYTHON"] = str(PYTHON_BIN)
    env["MPLCONFIGDIR"] = str(D15_LOG_DIR / "matplotlib")
    for k in ("LD_LIBRARY_PATH", "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)

    if job.kind == "libero_train":
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        cmd = [
            str(PYTHON_BIN), "-u", "-m", "exp_d.d15.train_libero",
            "--model", job.model, "--benchmark", job.benchmark, "--budget", job.budget, "--seed", str(DEFAULT_SEED),
        ]
    elif job.kind == "libero_eval_proto":
        assert job.proto is not None
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        cmd = [
            str(PYTHON_BIN), "-u", "-m", "exp_d.d15.eval_libero",
            "--role", "eval", "--model", job.model, "--benchmark", job.benchmark, "--budget", job.budget,
            "--seed", str(DEFAULT_SEED), "--egl-id", str(phys_gpu), "--workers", str(workers),
            "--shard-size", "10", "--max-batch", "32", "--protocols", job.proto,
        ]
    elif job.kind == "libero_eval":
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        cmd = [
            str(PYTHON_BIN), "-u", "-m", "exp_d.d15.eval_libero",
            "--role", "eval", "--model", job.model, "--benchmark", job.benchmark, "--budget", job.budget,
            "--seed", str(DEFAULT_SEED), "--egl-id", str(phys_gpu), "--workers", str(workers),
            "--shard-size", "10", "--max-batch", "32", "--protocols", "default", "shifted",
        ]
    elif job.kind == "robolab_train":
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        cmd = [
            str(PYTHON_BIN), "-u", "-m", "exp_d.d15.train_robolab",
            "--model", job.model, "--budget", job.budget, "--seed", str(DEFAULT_SEED),
        ]
    elif job.kind == "robolab_eval":
        cmd = [
            str(PYTHON_BIN), "-u", "-m", "exp_d.d15.eval_robolab",
            "--role", "eval", "--model", job.model, "--budget", job.budget, "--seed", str(DEFAULT_SEED),
            "--phys-gpu", str(phys_gpu), "--port", str(job.port), "--protocols", "default", "shifted",
        ]
    else:
        raise ValueError(job.kind)

    f_log = open(log_path, "a")
    f_log.write(f"\n===== LAUNCH {job.job_id} on phys_gpu={phys_gpu} ({gpu_uuid}) @ {time.strftime('%F %T')} =====\n")
    f_log.flush()
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=f_log, stderr=subprocess.STDOUT)
    f_log.close()
    return proc, log_path


def run_phase(
    phase: int,
    *,
    gpu_pool: Tuple[int, ...],
    max_robolab_eval_concurrent: int = 3,
    libero_workers: int = 10,
    poll_sec: float = 8.0,
) -> None:
    jobs = build_phase_jobs(phase)
    running: Dict[int, Tuple[JobSpec, subprocess.Popen, Path, float]] = {}  # phys_gpu -> (job, proc, log, t0)
    failed: Dict[str, int] = {}
    status_path = D15_OUTPUT_DIR / "pipeline_status.json"

    def _write_status() -> None:
        done_ids = [j.job_id for j in jobs if is_job_done(j)]
        run_info = {
            str(g): {"job_id": j.job_id, "pid": p.pid, "elapsed_min": round((time.monotonic() - t0) / 60.0, 1), "log": str(lp)}
            for g, (j, p, lp, t0) in running.items()
        }
        atomic_write_json(
            {
                "updated_at": time.strftime("%F %T"),
                "current_phase": phase,
                "done_count": len(done_ids),
                "total_phase_jobs": len(jobs),
                "running": run_info,
                "done_jobs": done_ids,
                "failed_counts": failed,
            },
            status_path,
        )

    print(f"\n==================== D15 PHASE {phase} START ({len(jobs)} jobs) ====================", flush=True)
    while True:
        # 1. Reap finished jobs
        for g in list(running.keys()):
            job, proc, log_p, t0 = running[g]
            rc = proc.poll()
            if rc is not None:
                dt_m = (time.monotonic() - t0) / 60.0
                del running[g]
                if rc == 0 and is_job_done(job):
                    print(f"[D15 OK] {job.job_id} finished on GPU {g} in {dt_m:.1f}m", flush=True)
                else:
                    failed[job.job_id] = failed.get(job.job_id, 0) + 1
                    print(
                        f"[D15 WARN] {job.job_id} exited rc={rc} on GPU {g} after {dt_m:.1f}m "
                        f"(attempt {failed[job.job_id]}); log={log_p}",
                        flush=True,
                    )
                    if failed[job.job_id] >= 3:
                        raise RuntimeError(f"Job {job.job_id} failed 3 times! Check {log_p}")

        # 2. Check if all jobs in this phase are done
        done_set: Set[str] = {j.job_id for j in jobs if is_job_done(j)}
        if len(done_set) == len(jobs):
            _write_status()
            print(f"==================== D15 PHASE {phase} COMPLETE ({len(jobs)}/{len(jobs)}) ====================", flush=True)
            return

        # 3. Query live GPU status & find idle GPUs in priority order
        gpu_info = _query_gpus()
        running_ids = {j.job_id for j, _, _, _ in running.values()}
        n_rl_eval_running = sum(1 for j, _, _, _ in running.values() if j.kind == "robolab_eval")

        # Prioritize eval jobs (especially RoboLab eval, which is the wall-time bottleneck!) before train jobs
        ready_jobs = [
            j
            for j in jobs
            if j.job_id not in done_set
            and j.job_id not in running_ids
            and (j.depends_on is None or j.depends_on in done_set)
            and (j.kind != "libero_train" or d15_libero_chunk_cache_path(j.model, DEFAULT_SEED).is_file())
        ]
        kind_prio = {"robolab_eval": 0, "robolab_train": 1, "libero_eval_proto": 2, "libero_eval": 2, "libero_train": 3}
        ready_jobs.sort(key=lambda j: kind_prio.get(j.kind, 9))

        for job in ready_jobs:
            if job.kind == "robolab_eval" and n_rl_eval_running >= max_robolab_eval_concurrent:
                continue
            chosen_gpu: Optional[int] = None
            for g in gpu_pool:
                if g in running or g not in job.allowed_gpus or g not in gpu_info:
                    continue
                gi = gpu_info[g]
                if int(gi["mem_used"]) < 2500 and int(gi["util"]) < 15:
                    chosen_gpu = g
                    break
            if chosen_gpu is None:
                continue
            uuid = str(gpu_info[chosen_gpu]["uuid"])
            proc, log_p = launch_job(job, chosen_gpu, uuid, libero_workers)
            running[chosen_gpu] = (job, proc, log_p, time.monotonic())
            if job.kind == "robolab_eval":
                n_rl_eval_running += 1
            print(
                f"[D15 LAUNCH] {job.job_id} -> phys_gpu={chosen_gpu} (pid={proc.pid}, log={log_p.name})",
                flush=True,
            )
            time.sleep(2.0)  # stagger process startup slightly

        _write_status()
        time.sleep(poll_sec)


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", nargs="+", type=int, default=list(ALL_GPU_PRIORITY))
    p.add_argument("--phases", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--max-robolab-eval", type=int, default=3)
    p.add_argument("--libero-workers", type=int, default=10)
    args = p.parse_args()

    gpu_pool = tuple(args.gpus)
    print(f"[D15 Orchestrator] GPU priority pool={gpu_pool} phases={args.phases}", flush=True)

    if 1 in args.phases:
        run_phase(
            1,
            gpu_pool=gpu_pool,
            max_robolab_eval_concurrent=args.max_robolab_eval,
            libero_workers=args.libero_workers,
        )
    if 2 in args.phases:
        run_phase(
            2,
            gpu_pool=gpu_pool,
            max_robolab_eval_concurrent=args.max_robolab_eval,
            libero_workers=args.libero_workers,
        )
    if 3 in args.phases:
        print("\n==================== D15 PHASE 3: ANALYSIS & REPORT ====================", flush=True)
        subprocess.run(
            [str(PYTHON_BIN), "-u", "-m", "exp_d.d15.analyze_and_report"],
            cwd=str(REPO_ROOT),
            check=True,
        )
        print("==================== D15 ALL PHASES COMPLETE ====================", flush=True)


if __name__ == "__main__":
    main()
