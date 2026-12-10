#!/usr/bin/env python3
"""E42-v2 `Reuse-ACL` Closed-Loop Evaluator Launcher (Bit-Identical Official LIBERO Clients)."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e20.run_eval_suite import _ensure_libero_cfg
from e29 import LIBERO_PYTHON, REPO_ROOT, TRAIN_PYTHON
from e42 import E42_OUTPUT_DIR


def run_protocol(
    *,
    benchmark: str,
    checkpoint: Path,
    eval_root: Path,
    prompt_mode: str,
    run_tag: str,
    seed: int,
    egl_id: int,
    n_queries: int,
    workers: int = 20,
    shard_size: int = 25,
    max_batch: int = 24,
) -> None:
    out_dir = eval_root / prompt_mode
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file():
        print(f"[E42 ACLEval] Skipping completed {summary_path}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    sock_path = Path(
        f"/tmp/e42acl_{benchmark}_{run_tag}_s{seed}_g{egl_id}_{os.getpid()}_{int(time.time()*1000)%100000}.sock"
    )
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = E42_OUTPUT_DIR / ".tmp" / "mpl"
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
        "e42.acl_server",
        "--benchmark",
        benchmark,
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
            srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT
        )

    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                log_txt = srv_log.read_text()[-2500:] if srv_log.is_file() else ""
                raise RuntimeError(f"E42 ACL server exited (code={srv_proc.returncode}):\n{log_txt}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"E42 ACL server timed out creating {sock_path}")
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

        if benchmark == "combination":
            eval_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                "-m",
                "e30.eval_combination_cl",
                "--role",
                "client",
                "--socket",
                str(sock_path),
                "--output",
                str(out_dir),
                "--prompt-mode",
                prompt_mode,
                "--checkpoint",
                str(checkpoint),
                "--cell",
                run_tag,
                "--seed",
                str(seed),
                "--n-queries",
                str(n_queries),
                "--max-steps",
                "550",
                "--workers",
                str(workers),
                "--shard-size",
                str(shard_size),
                "--seed-base",
                "2000",
                "--egl-id",
                str(egl_id),
            ]
        else:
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
                "--arch",
                "ReuseACL_X_Res_Vis",
                "--model-key",
                f"e42_{run_tag}",
                "--seed",
                str(seed),
                "--n-queries",
                str(n_queries),
                "--workers",
                str(workers),
                "--shard-size",
                str(shard_size),
                "--seed-base",
                "1000",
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
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--run-tag", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, required=True)
    p.add_argument("--egl-id", type=int, required=True)
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"])
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    args = p.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
    eval_root = Path(args.eval_root).resolve()
    eval_root.mkdir(parents=True, exist_ok=True)

    for proto in args.protocols:
        if args.benchmark == "combination":
            nq = 20 if proto in ("counterfactual", "no_demo") else 50
        else:
            nq = 20 if proto == "no_demo" else 50
        print(
            f"=== [E42 ACLEval:{args.benchmark}] {args.run_tag}/s{args.seed} -> {proto} (nq={nq}, egl={args.egl_id}) ===",
            flush=True,
        )
        run_protocol(
            benchmark=args.benchmark,
            checkpoint=ckpt,
            eval_root=eval_root,
            prompt_mode=proto,
            run_tag=args.run_tag,
            seed=args.seed,
            egl_id=args.egl_id,
            n_queries=nq,
            workers=args.workers,
            shard_size=args.shard_size,
            max_batch=args.max_batch,
        )


if __name__ == "__main__":
    main()
