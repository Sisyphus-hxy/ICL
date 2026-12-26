#!/usr/bin/env python3
"""Phase 3 — Train & Evaluate E0 Counterfactual Swap Arms (LIBERO + RoboLab).

Reuses unmodified:
  - LIBERO `37.54M D2CompactPolicy` (`5% S5`, `H_pred=16`, `H_exec=12`, `seed=42`)
  - LIBERO official `N=1,000 + CF + NoDemo` closed-loop evaluation (`D3FrozenBatchedEngine`)
  - RoboLab `38.47M DroidCompactPolicy` (`300` train demos, `20K` steps, `seed=42`)
with `SwappedFrozenBehaviorEncoder` plugged in cleanly without modifying any original file!
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
import exp_d.d2.train_policy as d2_tp
import exp_d.d3.eval_cl as d3_ecl
import exp_d.d2.eval_cl as d2_ecl
import exp_d.d13.robolab.train_policy as rl_tp

from exp_d.d13_1 import (
    DEFAULT_SEED,
    PHASE3_CACHES_DIR,
    PHASE3_EVAL_DIR,
    PHASE3_POLICIES_DIR,
    PHASE3_ROBOLAB_DIR,
    SWAP_ARMS,
    ensure_d13_1_dirs,
)
from exp_d.d13_1.swap_encoder import load_swapped_encoder


def cmd_train_libero(args: argparse.Namespace) -> None:
    arm = args.arm
    bm = args.benchmark
    seed = args.seed
    out_dir = PHASE3_POLICIES_DIR / arm / bm / f"seed{seed}"
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[Phase3 Train] Skip completed {arm}/{bm}/s{seed}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_cache = PHASE3_CACHES_DIR / f"{arm}_libero_chunk_cache_32x768.pt"
    assert chunk_cache.is_file(), f"Missing swap chunk cache: {chunk_cache}"

    # Register arm in d2 trainer without modifying d2 code
    spec = dict(SWAP_ARMS[arm])
    spec["label"] = SWAP_ARMS[arm]["label"]
    d2_tp.VARIANT_SPECS = {arm: spec}
    d2_tp.variant_pretrain_dir = lambda v, s=42: PHASE3_CACHES_DIR
    d2_tp.variant_policy_dir = lambda v, b, s: out_dir

    # Dummy encoder-ckpt path (unused because --skip-parity; actual parity checked in phase3_export_swap.py)
    from exp_d.d13 import resolve_model_artifacts
    beh_ckpt = Path(resolve_model_artifacts(SWAP_ARMS[arm]["behavior_model"], seed=seed)["encoder_ckpt"])

    sys.argv = [
        "train_policy.py",
        "--variant", arm,
        "--benchmark", bm,
        "--seed", str(seed),
        "--chunk-cache", str(chunk_cache),
        "--encoder-ckpt", str(beh_ckpt),
        "--output-dir", str(out_dir),
        "--skip-parity",
    ]
    d2_tp.main()


def _run_libero_server(args: argparse.Namespace) -> None:
    arm = args.arm
    seed = args.seed
    bm = args.benchmark
    chunk_cache = PHASE3_CACHES_DIR / f"{arm}_libero_chunk_cache_32x768.pt"

    # Patch D3 encoder loader to return our exact SwappedFrozenBehaviorEncoder
    def _load_swap(ckpt_path: Any, device: Any = "cuda"):
        return load_swapped_encoder(arm, device=device, seed=seed)

    d3_ecl.load_frozen_d3_encoder = _load_swap
    d2_ecl.load_frozen_d2_encoder = lambda ckpt_path, device="cuda": _load_swap(ckpt_path, device=device)[0]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    diag_out = Path(args.checkpoint).parent / f"server_diag_{args.prompt_mode}.json"
    engine = d3_ecl.D3FrozenBatchedEngine(
        benchmark=bm,
        variant=arm,
        checkpoint=Path(args.checkpoint),
        encoder_ckpt=Path(args.checkpoint),  # unused by _load_swap
        prompt_mode=args.prompt_mode,
        device=dev,
        chunk_cache_path=chunk_cache,
        diag_out_path=diag_out,
    )
    srv = E21UnixServer(engine, Path(args.socket), max_batch=int(args.max_batch), coalesce_ms=4.0)

    def _handle_term(signum, frame):
        engine.write_diagnostics()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)
    print(f"[Phase3 LiberoServer] Ready arm={arm} bm={bm} mode={args.prompt_mode} sock={args.socket}", flush=True)
    try:
        srv.serve_forever()
    finally:
        engine.write_diagnostics()


def _run_one_proto(args: argparse.Namespace, proto: str) -> None:
    arm = args.arm
    bm = args.benchmark
    seed = args.seed
    ckpt = PHASE3_POLICIES_DIR / arm / bm / f"seed{seed}" / "best.pt"
    assert ckpt.is_file(), f"Missing trained policy: {ckpt}"
    out_dir = PHASE3_EVAL_DIR / arm / bm / f"seed{seed}" / proto
    if (out_dir / "test_summary.json").is_file() and (out_dir / "rollout_results.csv").is_file() and not args.overwrite:
        print(f"[Phase3 Eval] Skip completed {arm}/{bm}/s{seed}/{proto}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    libero_cfg_dir = _ensure_libero_cfg()
    sock_path = Path(f"/tmp/d13_1_{arm}_{bm}_s{seed}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    srv_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--cmd", "libero_server",
        "--arm", arm,
        "--benchmark", bm,
        "--seed", str(seed),
        "--checkpoint", str(ckpt),
        "--prompt-mode", proto,
        "--socket", str(sock_path),
        "--max-batch", str(args.max_batch),
    ]
    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
    srv_log = out_dir / "server.log"
    with open(srv_log, "w") as fl:
        srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=fl, stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Server died ({srv_proc.returncode}); check {srv_log}")
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"Server timed out creating {sock_path}")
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

        if bm == "combination":
            nq = 50 if proto in ("default", "shifted") else 20
            eval_cmd = [
                str(LIBERO_PYTHON), "-u", "-m", "e30.eval_combination_cl",
                "--role", "client", "--cell", arm, "--seed", str(seed),
                "--checkpoint", str(ckpt), "--socket", str(sock_path),
                "--prompt-mode", proto, "--output", str(out_dir),
                "--workers", str(args.workers), "--shard-size", str(args.shard_size),
                "--n-queries", str(nq), "--seed-base", "2000", "--egl-id", str(args.egl_id),
            ]
        else:
            nq = 20 if proto == "no_demo" else 50
            eval_cmd = [
                str(LIBERO_PYTHON), "-u", "-m", "e21.eval_closed_loop",
                "--arch-key", f"D13_1_Swap_{arm}", "--model-key", arm,
                "--seed", str(seed), "--checkpoint", str(ckpt),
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


def cmd_eval_libero(args: argparse.Namespace) -> None:
    protos = args.protocols or ["default", "shifted", "counterfactual", "no_demo"]
    for pr in protos:
        _run_one_proto(args, pr)


def cmd_train_robolab(args: argparse.Namespace) -> None:
    arm = args.arm
    seed = args.seed
    out_dir = PHASE3_ROBOLAB_DIR / "policies" / arm / f"seed{seed}"
    if (out_dir / "best.pt").is_file() and (out_dir / "val_gate.json").is_file() and not args.overwrite:
        print(f"[Phase3 RoboLab Train] Skip completed {arm}/s{seed}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_cache = PHASE3_CACHES_DIR / f"{arm}_robolab_chunks_32x768.pt"
    assert chunk_cache.is_file(), f"Missing RoboLab swap chunk cache: {chunk_cache}"

    # Reuse exact D13 RoboLab training loop with swapped chunk cache & output dir
    from exp_d.d13.robolab import ROBOLAB_CACHE_DIR
    rl_tp.robolab_chunk_cache_path = lambda mk, sd=42: chunk_cache
    rl_tp.robolab_policy_dir = lambda mk, sd=42: out_dir
    rl_tp.ALL_FIVE_MODELS = tuple(list(rl_tp.ALL_FIVE_MODELS) + [arm])

    sys.argv = [
        "train_policy.py",
        "--model", arm,
        "--seed", str(seed),
        "--total-steps", str(args.robolab_steps),
    ]
    rl_tp.main()


def main() -> None:
    ensure_d13_1_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cmd", type=str, required=True, choices=("train_libero", "eval_libero", "libero_server", "train_robolab"))
    p.add_argument("--arm", type=str, required=True, choices=list(SWAP_ARMS.keys()))
    p.add_argument("--benchmark", type=str, default="combination", choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--protocols", nargs="+", default=None)
    p.add_argument("--egl-id", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard-size", type=int, default=10)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--robolab-steps", type=int, default=20000)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.cmd == "train_libero":
        cmd_train_libero(args)
    elif args.cmd == "eval_libero":
        cmd_eval_libero(args)
    elif args.cmd == "libero_server":
        _run_libero_server(args)
    elif args.cmd == "train_robolab":
        cmd_train_robolab(args)


if __name__ == "__main__":
    main()
