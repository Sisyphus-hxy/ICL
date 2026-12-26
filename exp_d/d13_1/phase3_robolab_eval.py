#!/usr/bin/env python3
"""Phase 3 — RoboLab Server & 5-Protocol Closed-Loop Eval Wrapper for Swap Arms.

Uses local `robolab_env/run.sh` (Isaac Sim 6.0.1 / Isaac Lab 3.0 beta) to evaluate
swapped arms (and optionally re-run A/B baselines on the exact same simulator build
for strict apples-to-apples comparison!).
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_d.d13.robolab.policy_server as rl_ps
from exp_d.d13.robolab import (
    ROBOLAB_CACHE_DIR,
    ROBOLAB_POLICY_DIR,
    ROBOLAB_REAL_PROMPT_DIR,
    robolab_chunk_cache_path,
)
from exp_d.d13_1 import (
    DEFAULT_SEED,
    PHASE3_CACHES_DIR,
    PHASE3_ROBOLAB_DIR,
    SWAP_ARMS,
    ensure_d13_1_dirs,
)


def _paths_for_arm(arm: str, seed: int = 42):
    spec = SWAP_ARMS[arm]
    if spec["is_baseline"]:
        mk = spec["behavior_model"]
        return (
            ROBOLAB_POLICY_DIR / mk / f"seed{seed}" / "best.pt",
            robolab_chunk_cache_path(mk, seed),
            ROBOLAB_REAL_PROMPT_DIR / f"{mk}_s{seed}_real_prompts_32x768.pt",
        )
    return (
        PHASE3_ROBOLAB_DIR / "policies" / arm / f"seed{seed}" / "best.pt",
        PHASE3_CACHES_DIR / f"{arm}_robolab_chunks_32x768.pt",
        PHASE3_CACHES_DIR / f"{arm}_robolab_real_prompts_32x768.pt",
    )


def run_server(args: argparse.Namespace) -> None:
    ckpt, chunk_c, real_p = _paths_for_arm(args.arm, args.seed)
    assert ckpt.is_file(), f"Missing RoboLab policy: {ckpt}"
    assert chunk_c.is_file(), f"Missing RoboLab chunk cache: {chunk_c}"
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    engine = rl_ps.D13RoboLabEngine(
        model_key=args.arm,
        checkpoint=ckpt,
        chunk_cache=chunk_c,
        p4x4_bank=ROBOLAB_CACHE_DIR / "robolab_p4x4_s3_bank.pt",
        prompt_mode=args.prompt_mode,
        device=device,
        real_prompts_path=real_p if args.prompt_mode == "real_demo" else None,
        seed=args.seed,
        use_bf16=True,
    )
    rl_ps.serve_websocket(engine, args.host, args.port)


def run_eval_5proto(args: argparse.Namespace) -> None:
    protos = args.protocols or ["default", "shifted", "counterfactual", "no_demo", "real_demo"]
    for idx, proto in enumerate(protos):
        out_dir = PHASE3_ROBOLAB_DIR / "eval" / args.arm / f"seed{args.seed}" / proto
        if (out_dir / "test_summary.json").is_file() and (out_dir / "rollout_results.csv").is_file() and not args.overwrite:
            print(f"[Phase3 RoboLabEval] Skip completed {args.arm}/{proto}", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        port = args.base_port + idx
        runs = 2 if proto in ("no_demo", "real_demo") else args.num_runs

        srv_cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--cmd", "server",
            "--arm", args.arm,
            "--prompt-mode", proto,
            "--seed", str(args.seed),
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        srv_log = out_dir / "server.log"
        cli_log = out_dir / "client.log"
        print(f"[Phase3 RoboLabEval] Starting {args.arm}/{proto} on port {port} (gpu={args.gpu}, envs={args.num_envs}, runs={runs})", flush=True)
        with open(srv_log, "w") as fl:
            srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), stdout=fl, stderr=subprocess.STDOUT)
        try:
            ready = False
            for _ in range(240):
                if srv_proc.poll() is not None:
                    raise RuntimeError(f"Server died for {args.arm}/{proto}; see {srv_log}")
                try:
                    s = socket.socket()
                    s.settimeout(0.5)
                    s.connect(("127.0.0.1", port))
                    s.close()
                    ready = True
                    break
                except OSError:
                    time.sleep(0.5)
            if not ready:
                raise TimeoutError(f"Server timed out on port {port}")

            cli_cmd = [
                "bash", str(REPO_ROOT / "robolab_env" / "run.sh"),
                "--gpu", str(args.gpu),
                str(REPO_ROOT / "exp_d" / "d13" / "robolab" / "eval_client.py"),
                "--model", args.arm,
                "--prompt-mode", proto,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--num-envs", str(args.num_envs),
                "--num-runs", str(runs),
                "--init-pose-noise", "0.06",
                "--init-yaw-deg", "30.0",
                "--seed", str(args.seed),
                "--output-dir", str(out_dir),
            ]
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
            with open(cli_log, "w") as fl:
                subprocess.run(cli_cmd, cwd=str(REPO_ROOT), env=env, stdout=fl, stderr=subprocess.STDOUT, check=True)
            print(f"[Phase3 RoboLabEval DONE] {args.arm}/{proto}", flush=True)
        finally:
            if srv_proc.poll() is None:
                srv_proc.send_signal(signal.SIGTERM)
                try:
                    srv_proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    srv_proc.kill()


def main() -> None:
    ensure_d13_1_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cmd", type=str, required=True, choices=("server", "eval"))
    p.add_argument("--arm", type=str, required=True, choices=list(SWAP_ARMS.keys()))
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--protocols", nargs="+", default=None)
    p.add_argument("--gpu", type=str, default="2")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18300)
    p.add_argument("--base-port", type=int, default=18300)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--num-runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.cmd == "server":
        run_server(args)
    else:
        run_eval_5proto(args)


if __name__ == "__main__":
    main()
