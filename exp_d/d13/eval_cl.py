#!/usr/bin/env python3
"""D13 Official LIBERO MuJoCo Closed-Loop Evaluation Harness (Combination & Goal Chain, N=1,000 + CF + NoDemo).

Strictly inherits the exact D3 / D12 `H_pred=16, H_exec=12` official evaluation protocols:
  - Combination Unseen-10 (`e30.eval_combination_cl --seed-base 2000`):
      Default (500) + Shifted (500) + Counterfactual (200) + No-Demo (200)
  - Goal Chain (`e21.eval_closed_loop --seed-base 1000`):
      Default (500) + Shifted (500) + Counterfactual (500) + No-Demo (200)

Uses `D3FrozenBatchedEngine` so `d13_reuse` applies exact export `bg_floor=0.05` saliency
gating and `d13_lam` exports ungated `32x768` tokens, with online-vs-cached parity checks.
"""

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

from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from exp_d.d3.eval_cl import D3FrozenBatchedEngine

from exp_d.d13 import (
    ALL_FIVE_MODELS,
    BENCHMARKS,
    D13_VARIANT_SPECS,
    DEFAULT_SEED,
    HISTORICAL_BASELINES,
    ensure_dirs,
    resolve_model_artifacts,
    variant_eval_dir,
)


def run_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root).resolve() / proto
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "rollout_results.csv").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        print(f"[D13Eval] Skipping completed {args.model}/{args.benchmark}/s{args.seed}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d13_{args.model}_{args.benchmark}_s{args.seed}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--role", "server",
        "--model", args.model,
        "--benchmark", args.benchmark,
        "--seed", str(args.seed),
        "--checkpoint", str(args.checkpoint),
        "--encoder-ckpt", str(args.encoder_ckpt),
        "--socket", str(sock_path),
        "--prompt-mode", proto,
        "--max-batch", str(args.max_batch),
        "--diag-out", str(diag_path),
    ]
    if args.milestone:
        srv_cmd.extend(["--milestone", str(args.milestone)])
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
                raise RuntimeError(f"D13 server exited early (code={srv_proc.returncode}); check {srv_log}")
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D13 server timed out creating socket {sock_path}")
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

        if args.benchmark == "combination":
            nq = args.n_queries if args.n_queries is not None else (50 if proto in ("default", "shifted") else 20)
            eval_cmd = [
                str(LIBERO_PYTHON), "-u", "-m", "e30.eval_combination_cl",
                "--role", "client", "--cell", args.model, "--seed", str(args.seed),
                "--checkpoint", str(args.checkpoint), "--socket", str(sock_path),
                "--prompt-mode", proto, "--output", str(out_dir),
                "--workers", str(args.workers), "--shard-size", str(args.shard_size),
                "--n-queries", str(nq), "--seed-base", "2000", "--egl-id", str(args.egl_id),
            ]
        else:
            nq = args.n_queries if args.n_queries is not None else (20 if proto == "no_demo" else 50)
            eval_cmd = [
                str(LIBERO_PYTHON), "-u", "-m", "e21.eval_closed_loop",
                "--arch-key", f"D13_Compact32_{args.model}", "--model-key", args.model,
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
    p.add_argument("--model", type=str, required=True, choices=ALL_FIVE_MODELS)
    p.add_argument("--benchmark", type=str, required=True, choices=BENCHMARKS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--milestone", type=str, default=None, help="Optional pretrain milestone e.g. step_016000")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument(
        "--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"],
        choices=("default", "shifted", "counterfactual", "no_demo"),
    )
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    art = resolve_model_artifacts(
        args.model,
        seed=args.seed,
        milestone=(args.milestone if args.model in D13_VARIANT_SPECS else None),
    )
    if args.checkpoint is None:
        args.checkpoint = Path(art["s42_policy"][args.benchmark])
    if args.encoder_ckpt is None and art.get("encoder_ckpt") is not None:
        args.encoder_ckpt = Path(art["encoder_ckpt"])
    if args.chunk_cache is None and art.get("chunk_cache") is not None:
        args.chunk_cache = Path(art["chunk_cache"])

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D3FrozenBatchedEngine(
            benchmark=args.benchmark,
            variant=args.model,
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
        if args.model in HISTORICAL_BASELINES and args.eval_root is None:
            hist_dir = Path(art["s42_eval"][args.benchmark])
            if (hist_dir / "default" / "rollout_results.csv").is_file() and (
                hist_dir / "shifted" / "rollout_results.csv"
            ).is_file() and not args.overwrite:
                print(f"[D13Eval] Reusing verified historical seed=42 eval: {hist_dir}", flush=True)
                return
        args.eval_root = args.eval_root or variant_eval_dir(
            args.model, args.benchmark, args.seed, milestone=args.milestone
        )
        for proto in args.protocols:
            print(
                f"=== [D13Eval:{args.model}/{args.benchmark}/s{args.seed}] -> {proto} (EGL={args.egl_id}) ===",
                flush=True,
            )
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
