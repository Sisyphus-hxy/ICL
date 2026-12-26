#!/usr/bin/env python3
"""D13.3 Phase 3 — Official LIBERO MuJoCo Closed-Loop Evaluator (Default 500 + Shifted 500 ONLY)."""

from __future__ import annotations

import argparse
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

import exp_d.d2.eval_cl as d2_ecl
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from exp_d.d3.eval_cl import D3FrozenBatchedEngine
from exp_d.d13_2.model import load_d13_2_frozen_encoder

from exp_d.d13_3 import (
    BENCHMARKS,
    DEFAULT_SEED,
    LIBERO_EVAL_PROTOCOLS,
    PYTHON_BIN,
    VARIANT_KEY,
    d13_3_eval_dir,
    ensure_dirs,
    resolve_model_artifacts,
)


def _load_enc_only(ckpt_path: Path, device: torch.device | str = "cuda"):
    enc, _ = load_d13_2_frozen_encoder(ckpt_path, device=device)
    return enc


d2_ecl.load_frozen_d2_encoder = _load_enc_only


def run_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root).resolve() / proto
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "rollout_results.csv").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        print(f"[D13.3 Eval] Skipping completed {VARIANT_KEY}/{args.benchmark}/s{args.seed}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d13_3_{args.benchmark}_s{args.seed}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--role", "server",
        "--benchmark", args.benchmark,
        "--seed", str(args.seed),
        "--checkpoint", str(args.checkpoint),
        "--encoder-ckpt", str(args.encoder_ckpt),
        "--socket", str(sock_path),
        "--prompt-mode", proto,
        "--max-batch", str(args.max_batch),
        "--diag-out", str(diag_path),
    ]
    if args.chunk_cache is not None:
        srv_cmd.extend(["--chunk-cache", str(args.chunk_cache)])

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
    srv_log = out_dir / "server.log"
    with open(srv_log, "w") as f_log:
        srv_proc = subprocess.Popen(
            srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT
        )
    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                raise RuntimeError(f"D13.3 server exited early (code={srv_proc.returncode}); check {srv_log}")
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D13.3 server timed out creating socket {sock_path}")
            time.sleep(0.25)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = str(EXP_ROOT)
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["PYOPENGL_PLATFORM"] = "egl"
        eval_env["OMP_NUM_THREADS"] = "1"
        eval_env["OPENBLAS_NUM_THREADS"] = "1"
        eval_env["MKL_NUM_THREADS"] = "1"

        nq = args.n_queries if args.n_queries is not None else 50
        if args.benchmark == "combination":
            eval_cmd = [
                str(PYTHON_BIN), "-u", "-m", "e30.eval_combination_cl",
                "--role", "client", "--cell", VARIANT_KEY, "--seed", str(args.seed),
                "--checkpoint", str(args.checkpoint), "--socket", str(sock_path),
                "--prompt-mode", proto, "--output", str(out_dir),
                "--workers", str(args.workers), "--shard-size", str(args.shard_size),
                "--n-queries", str(nq), "--seed-base", "2000", "--egl-id", str(args.egl_id),
            ]
        else:
            eval_cmd = [
                str(PYTHON_BIN), "-u", "-m", "e21.eval_closed_loop",
                "--arch-key", f"D13_3_Compact32_{VARIANT_KEY}", "--model-key", VARIANT_KEY,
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
            try:
                sock_path.unlink()
            except OSError:
                pass


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("eval", "server"))
    p.add_argument("--benchmark", type=str, required=True, choices=BENCHMARKS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default", choices=LIBERO_EVAL_PROTOCOLS)
    p.add_argument("--protocols", nargs="+", default=list(LIBERO_EVAL_PROTOCOLS), choices=LIBERO_EVAL_PROTOCOLS)
    p.add_argument("--egl-id", type=int, default=2)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--shard-size", type=int, default=10)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    art = resolve_model_artifacts(VARIANT_KEY, seed=args.seed)
    if args.checkpoint is None:
        args.checkpoint = Path(art["s42_policy"][args.benchmark])
    if args.encoder_ckpt is None:
        args.encoder_ckpt = Path(art["encoder_ckpt"])
    if args.chunk_cache is None:
        args.chunk_cache = Path(art["chunk_cache"])

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D3FrozenBatchedEngine(
            benchmark=args.benchmark,
            variant=VARIANT_KEY,
            checkpoint=args.checkpoint,
            encoder_ckpt=args.encoder_ckpt,
            prompt_mode=args.prompt_mode,
            device=dev,
            chunk_cache_path=args.chunk_cache,
            diag_out_path=args.diag_out,
        )
        server = E21UnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)

        def _handle_term(signum, frame):
            engine.write_diagnostics()
            sys.exit(0)

        signal.signal(signal.SIGTERM, _handle_term)
        signal.signal(signal.SIGINT, _handle_term)
        try:
            server.serve_forever()
        finally:
            engine.write_diagnostics()
    else:
        args.eval_root = args.eval_root or d13_3_eval_dir(args.benchmark, args.seed)
        for proto in args.protocols:
            print(
                f"=== [D13.3 Eval:{VARIANT_KEY}/{args.benchmark}/s{args.seed}] -> {proto} (EGL={args.egl_id}) ===",
                flush=True,
            )
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
