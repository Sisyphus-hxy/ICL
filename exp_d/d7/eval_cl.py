#!/usr/bin/env python3
"""D7 MuJoCo Closed-Loop Evaluation Harness (Combination & Goal Chain, N=1,000 + CF + NoDemo, H=12)."""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d3.eval_cl as d3_ecl
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON

from exp_d.d7 import (
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)


def run_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root) / proto
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        print(f"[D7Eval] Skipping completed {args.variant}/{args.benchmark}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".eval.lock"
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fd.close()
        print(f"[D7Eval] Skipping {args.variant}/{args.benchmark}/{proto} (locked by another worker)", flush=True)
        return

    # Re-check completion after acquiring lock in case another worker just finished
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()
        print(f"[D7Eval] Skipping completed {args.variant}/{args.benchmark}/{proto}", flush=True)
        return

    sock_path = Path(f"/tmp/d7_{args.variant}_{args.benchmark}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
        "--variant",
        args.variant,
        "--benchmark",
        args.benchmark,
        "--checkpoint",
        str(args.checkpoint),
        "--encoder-ckpt",
        str(args.encoder_ckpt),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        proto,
        "--max-batch",
        str(args.max_batch),
        "--diag-out",
        str(diag_path),
    ]
    if args.chunk_cache is not None:
        srv_cmd.extend(["--chunk-cache", str(args.chunk_cache)])

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
    srv_env["MPLCONFIGDIR"] = "/tmp/mpl_d7"
    srv_log = out_dir / "server.log"
    try:
        with open(srv_log, "w") as f_log:
            srv_proc = subprocess.Popen(
                srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT
            )
        try:
            t0 = time.monotonic()
            while not sock_path.exists():
                if srv_proc.poll() is not None:
                    raise RuntimeError(f"D7 server exited early (code={srv_proc.returncode}); check {srv_log}")
                if time.monotonic() - t0 > 600:
                    raise TimeoutError(f"D7 server timed out creating socket {sock_path}")
                time.sleep(0.25)

            eval_env = os.environ.copy()
            eval_env["PYTHONPATH"] = str(EXP_ROOT)
            eval_env["CUDA_VISIBLE_DEVICES"] = ""
            eval_env["MUJOCO_GL"] = "egl"
            eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
            eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
            eval_env["PYOPENGL_PLATFORM"] = "egl"
            eval_env["MPLCONFIGDIR"] = "/tmp/mpl_d7"
            eval_env["OMP_NUM_THREADS"] = "1"
            eval_env["OPENBLAS_NUM_THREADS"] = "1"
            eval_env["MKL_NUM_THREADS"] = "1"

            if args.benchmark == "combination":
                nq = args.n_queries if args.n_queries is not None else (50 if proto in ("default", "shifted") else 20)
                eval_cmd = [
                    str(LIBERO_PYTHON), "-u", "-m", "e30.eval_combination_cl",
                    "--role", "client", "--cell", args.variant, "--seed", str(args.seed),
                    "--checkpoint", str(args.checkpoint), "--socket", str(sock_path),
                    "--prompt-mode", proto, "--output", str(out_dir),
                    "--workers", str(args.workers), "--shard-size", str(args.shard_size),
                    "--n-queries", str(nq), "--seed-base", "2000", "--egl-id", str(args.egl_id),
                ]
            else:
                nq = args.n_queries if args.n_queries is not None else (20 if proto == "no_demo" else 50)
                eval_cmd = [
                    str(LIBERO_PYTHON), "-u", "-m", "e21.eval_closed_loop",
                    "--arch-key", f"D7_Compact32_{args.variant}", "--model-key", args.variant,
                    "--seed", str(args.seed), "--checkpoint", str(args.checkpoint),
                    "--socket", str(sock_path), "--prompt-mode", proto,
                    "--output", str(out_dir), "--workers", str(args.workers),
                    "--shard-size", str(args.shard_size), "--n-queries", str(nq),
                    "--seed-base", "1000", "--egl-id", str(args.egl_id),
                ]
            subprocess.run(eval_cmd, cwd=str(EXP_ROOT), env=eval_env, check=True)
        finally:
            if srv_proc.poll() is None:
                srv_proc.send_signal(signal.SIGTERM)
                try:
                    srv_proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    srv_proc.kill()
            if sock_path.exists():
                sock_path.unlink()
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()


def run_server(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    engine = d3_ecl.D3FrozenBatchedEngine(
        benchmark=args.benchmark,
        variant=args.variant,
        checkpoint=Path(args.checkpoint),
        encoder_ckpt=Path(args.encoder_ckpt),
        prompt_mode=args.prompt_mode,
        device=device,
        chunk_cache_path=Path(args.chunk_cache) if args.chunk_cache is not None else None,
        diag_out_path=Path(args.diag_out) if args.diag_out else None,
    )
    server = E21UnixServer(engine, Path(args.socket), max_batch=int(args.max_batch), coalesce_ms=4.0)

    def _handle_term(signum, frame):
        engine.write_diagnostics()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)
    try:
        server.serve_forever()
    finally:
        engine.write_diagnostics()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="D7 MuJoCo Closed-Loop Evaluation Harness")
    p.add_argument("--role", type=str, default="run", choices=("run", "server"))
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"])
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=str, default="")
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--diag-out", type=str, default="")
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--egl-id", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    ensure_dirs()
    args = parse_args()
    if args.checkpoint is None:
        args.checkpoint = variant_policy_dir(args.variant, args.benchmark, args.seed) / "best.pt"
    if args.encoder_ckpt is None:
        args.encoder_ckpt = variant_pretrain_dir(args.variant, args.seed) / "encoder_ema.pt"
    if args.chunk_cache is None:
        cc = variant_pretrain_dir(args.variant, args.seed) / "chunk_cache_32x768.pt"
        if cc.is_file():
            args.chunk_cache = cc
    if args.eval_root is None:
        args.eval_root = variant_eval_dir(args.variant, args.benchmark, args.seed)

    if args.role == "server":
        run_server(args)
        return

    for proto in args.protocols:
        run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
