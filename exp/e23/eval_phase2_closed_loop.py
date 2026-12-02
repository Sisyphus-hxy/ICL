"""E23 Phase 2 Closed-Loop 5-Protocol LIBERO-Gen Goal Chain Evaluator & Demo Sensitivity Diagnostics.

Strictly matches E22 (`e22/run_eval_suite.py`) on EVERY evaluation detail:
  - Identical 5 closed-loop protocols (`default`, `shifted`, `oracle_gt`, `counterfactual`, `no_demo`)
  - Identical 10 unseen LIBERO-Gen Goal Chain test tasks, 50 queries/task (331 Oracle-GT, 200 No-Demo)
  - Identical initial states (`seed_base=1000`), DDIM sampling seeds, and physical subgoal predicates
  - Strict GPU/EGL isolation per GEMINI.md:
      * Policy server: `CUDA_VISIBLE_DEVICES=<GPU_UUID>`
      * MuJoCo EGL workers: `CUDA_VISIBLE_DEVICES=""`, `MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID=<egl_id>`
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from e20.run_eval_suite import _ensure_libero_cfg
from e22 import E22_METHODS, REPO_ROOT

from . import E23_EVAL_DIR, E23_OUTPUT_DIR, E23_POLICIES_DIR, GPU_EGL_IDS, GPU_UUIDS
from .train_phase2 import PHASE2_CONDITIONS


def run_one_protocol(
    *,
    checkpoint: Path,
    eval_root: Path,
    prompt_mode: str,
    method_key: str,
    seed: int,
    gpu_id: int,
    n_queries: int = 50,
    workers: int = 16,
    shard_size: int = 25,
    max_batch: int = 24,
    seed_base: int = 1000,
) -> None:
    out_dir = eval_root / prompt_mode
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file():
        print(f"[E23Eval] Skipping completed {summary_path}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/e23_g{gpu_id}_{os.getpid()}_{int(time.time()*1000)%100000}.sock")
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = E23_OUTPUT_DIR / ".tmp" / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)

    py_bin = sys.executable
    gpu_uuid = GPU_UUIDS[gpu_id]
    egl_id = GPU_EGL_IDS[gpu_id]
    arch_key = E22_METHODS[method_key].arch_key

    srv_env = os.environ.copy()
    srv_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    srv_env["OMP_NUM_THREADS"] = "4"
    srv_env["OPENBLAS_NUM_THREADS"] = "1"
    srv_env["MPLCONFIGDIR"] = str(mpl_dir)

    srv_cmd = [
        py_bin,
        "-u",
        "-m",
        "e22.policy_server",
        "--checkpoint",
        str(checkpoint),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        prompt_mode,
        "--max-batch",
        str(max_batch),
    ]

    srv_log = out_dir / "server.log"
    with open(srv_log, "w") as f_log:
        srv_proc = subprocess.Popen(
            srv_cmd,
            cwd=str(REPO_ROOT),
            env=srv_env,
            stdout=f_log,
            stderr=subprocess.STDOUT,
        )

    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                log_txt = srv_log.read_text()[-2000:] if srv_log.is_file() else ""
                raise RuntimeError(
                    f"E23 policy server exited prematurely (code={srv_proc.returncode}):\n{log_txt}"
                )
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"E23 policy server did not create {sock_path} within 300s")
            time.sleep(0.5)

        eval_env = os.environ.copy()
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["OMP_NUM_THREADS"] = "1"
        eval_env["OPENBLAS_NUM_THREADS"] = "1"
        eval_env["MPLCONFIGDIR"] = str(mpl_dir)

        eval_cmd = [
            py_bin,
            "-u",
            "-m",
            "e21.eval_closed_loop",
            "--socket",
            str(sock_path),
            "--output",
            str(out_dir),
            "--prompt-mode",
            prompt_mode,
            "--checkpoint",
            str(checkpoint),
            "--arch-key",
            arch_key,
            "--model-key",
            method_key,
            "--seed",
            str(seed),
            "--n-queries",
            str(n_queries),
            "--workers",
            str(workers),
            "--shard-size",
            str(shard_size),
            "--seed-base",
            str(seed_base),
            "--egl-id",
            str(egl_id),
        ]
        subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=eval_env, check=True)
    finally:
        if srv_proc.poll() is None:
            srv_proc.send_signal(signal.SIGTERM)
            try:
                srv_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
                srv_proc.wait()
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", type=str, required=True, choices=list(PHASE2_CONDITIONS.keys()))
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, required=True, choices=sorted(GPU_UUIDS.keys()))
    p.add_argument(
        "--protocols",
        nargs="+",
        default=["default", "shifted", "oracle_gt", "counterfactual", "no_demo"],
    )
    p.add_argument("--n-queries", type=int, default=50)
    p.add_argument("--nodemo-queries", type=int, default=20)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--seed-base", type=int, default=1000)
    args = p.parse_args()

    cond = PHASE2_CONDITIONS[args.condition]
    method_key = str(cond["method_key"])
    ckpt = (
        args.checkpoint
        if args.checkpoint is not None
        else (E23_POLICIES_DIR / args.condition / f"seed{args.seed}" / "best.pt")
    )
    eval_root = (
        args.eval_root
        if args.eval_root is not None
        else (E23_EVAL_DIR / args.condition / f"seed{args.seed}")
    )

    for proto in args.protocols:
        nq = args.nodemo_queries if proto == "no_demo" else args.n_queries
        print(
            f"=== [E23 EvalSuite GPU {args.gpu}] {args.condition}/s{args.seed} -> {proto} (nq={nq}) ===",
            flush=True,
        )
        run_one_protocol(
            checkpoint=ckpt,
            eval_root=eval_root,
            prompt_mode=proto,
            method_key=method_key,
            seed=args.seed,
            gpu_id=args.gpu,
            n_queries=nq,
            workers=args.workers,
            shard_size=args.shard_size,
            max_batch=args.max_batch,
            seed_base=args.seed_base,
        )


if __name__ == "__main__":
    main()
