"""E29 Closed-Loop 5-Protocol LIBERO-Gen Goal Chain Evaluator.

Runs `e29.policy_server` under `TRAIN_PYTHON` (PyTorch 2.8+cu128 on GPU) and
`e21.eval_closed_loop` under `LIBERO_PYTHON` (MuJoCo 3.3 + LIBERO + EGL CPU workers)
with bit-identical initial states (`seed_base=1000`) across all 4 cells A, B, C, D:
  - `default`        (500 trials)
  - `shifted`        (500 trials)
  - `oracle_gt`      (331 trials, Cross-Policy kinematics transfer!)
  - `counterfactual` (500 trials)
  - `no_demo`        (200 trials)
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import List

from e20.run_eval_suite import _ensure_libero_cfg

from . import (
    CELL_SPECS,
    E29_OUTPUT_DIR,
    LIBERO_PYTHON,
    REPO_ROOT,
    TRAIN_PYTHON,
    downstream_eval_dir,
    downstream_policy_dir,
)

ALL_PROTOCOLS = ("default", "shifted", "oracle_gt", "counterfactual", "no_demo")


def run_one_protocol(
    *,
    checkpoint: Path,
    eval_root: Path,
    prompt_mode: str,
    cell_key: str,
    seed: int,
    egl_id: int,
    n_queries: int = 50,
    workers: int = 20,
    shard_size: int = 25,
    max_batch: int = 24,
    seed_base: int = 1000,
) -> None:
    out_dir = eval_root / prompt_mode
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file():
        print(f"[E29 EvalCL] Skipping completed {summary_path}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/e29_{cell_key}_s{seed}_g{egl_id}_{os.getpid()}_{int(time.time()*1000)%100000}.sock")
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = E29_OUTPUT_DIR / ".tmp" / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(REPO_ROOT)
    srv_env["OMP_NUM_THREADS"] = "4"
    srv_env["OPENBLAS_NUM_THREADS"] = "1"
    srv_env["MPLCONFIGDIR"] = str(mpl_dir)

    srv_cmd = [
        str(TRAIN_PYTHON),
        "-u",
        "-m",
        "e29.policy_server",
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
                log_txt = srv_log.read_text()[-2500:] if srv_log.is_file() else ""
                raise RuntimeError(
                    f"E29 policy server exited prematurely (code={srv_proc.returncode}):\n{log_txt}"
                )
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"E29 policy server did not create {sock_path} within 300s")
            time.sleep(0.5)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = str(REPO_ROOT)
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["OMP_NUM_THREADS"] = "1"
        eval_env["OPENBLAS_NUM_THREADS"] = "1"
        eval_env["MPLCONFIGDIR"] = str(mpl_dir)

        eval_cmd = [
            str(LIBERO_PYTHON),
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
            "X_Res_Vis",
            "--model-key",
            f"e29_{cell_key}",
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
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell", type=str, required=True, choices=list(CELL_SPECS.keys()))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pool-tag", type=str, default="s5")
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--protocols", nargs="+", default=list(ALL_PROTOCOLS))
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    args = p.parse_args()

    pol_dir = downstream_policy_dir(args.cell, args.seed, pool_tag=args.pool_tag)
    eval_root = downstream_eval_dir(args.cell, args.seed, pool_tag=args.pool_tag)
    ckpt = pol_dir / "best.pt"
    assert ckpt.is_file(), f"Missing trained policy checkpoint: {ckpt}"

    for proto in args.protocols:
        nq = args.n_queries if args.n_queries is not None else (20 if proto == "no_demo" else 50)
        print(f"=== [E29 EvalCL] {args.cell}/s{args.seed} ({args.pool_tag}) -> {proto} (nq={nq}, egl={args.egl_id}) ===", flush=True)
        run_one_protocol(
            checkpoint=ckpt,
            eval_root=eval_root,
            prompt_mode=proto,
            cell_key=args.cell,
            seed=args.seed,
            egl_id=args.egl_id,
            n_queries=nq,
            workers=args.workers,
            shard_size=args.shard_size,
            max_batch=args.max_batch,
            seed_base=1000,
        )


if __name__ == "__main__":
    main()
