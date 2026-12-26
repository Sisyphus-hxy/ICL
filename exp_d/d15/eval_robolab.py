#!/usr/bin/env python3
"""D15 Official RoboLab Sim Closed-Loop Evaluation on Isaac Sim 6.0.1 (Default 240 + Shifted 240).

Evaluates any D15 RoboLab policy checkpoint (`d10`, `d05`) across all 3 models (`raw_125hz`,
`d13_2_lam`, `d13_2_a`) on Isaac Sim 6.0.1 / Isaac Lab 3.0.0b2.post1 (PathTracing `spp=2,
maxBounces=2` + OptiX Denoiser, `num_envs=8, num_runs=3` -> 240 trials per protocol, 480 pooled),
100% matching D13.2's Isaac Sim 6.0.1 historical baselines.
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

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
PYLIBS_DIR = REPO_ROOT / "exp_d" / "d13_2" / "outputs" / "logs" / ".pylibs"
os.environ.setdefault("MSGPACK_PUREPYTHON", "1")
for p in (str(REPO_ROOT), str(EXP_ROOT), str(PYLIBS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d13.robolab.policy_server import D13RoboLabEngine, serve_websocket
from exp_d.d15 import (
    D15_LOG_DIR,
    D15_MODELS,
    DEFAULT_SEED,
    EVAL_PROTOCOLS,
    MODEL_SPECS,
    ROBOLAB_RUN_SH,
    SHARED_ROBOLAB_P4X4_BANK,
    ensure_dirs,
    eval_dir,
    policy_dir,
)


def _is_proto_done(out_dir: Path, expected_n: int = 240) -> bool:
    csv_p = out_dir / "rollout_results.csv"
    sum_p = out_dir / "test_summary.json"
    if not (csv_p.is_file() and sum_p.is_file()):
        return False
    try:
        n_lines = sum(1 for _ in open(csv_p)) - 1
        return n_lines >= expected_n
    except Exception:
        return False


def _wait_port(host: str, port: int, srv_proc: subprocess.Popen, srv_log: Path, timeout_s: int = 180) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if srv_proc.poll() is not None:
            tail = srv_log.read_text()[-2000:] if srv_log.is_file() else ""
            raise RuntimeError(f"RoboLab policy server exited early (rc={srv_proc.returncode}):\n{tail}")
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"RoboLab policy server timed out on {host}:{port}")


def run_eval_protocol(
    *,
    model: str,
    budget: str,
    proto: str,
    phys_gpu: int,
    gpu_uuid: str,
    port: int,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> None:
    out_root = eval_dir("robolab", budget, model, seed)
    out_dir = out_root / proto
    if _is_proto_done(out_dir, expected_n=240) and not overwrite:
        print(f"[D15 RoboLabEval] Skipping completed robolab/{budget}/{model}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = policy_dir("robolab", budget, model, seed) / "best.pt"
    assert ckpt.is_file(), f"Missing RoboLab checkpoint: {ckpt}"

    srv_log = D15_LOG_DIR / f"rl_srv_{budget}_{model}_{proto}_gpu{phys_gpu}.log"
    cli_log = D15_LOG_DIR / f"rl_cli_{budget}_{model}_{proto}_gpu{phys_gpu}.log"

    srv_env = os.environ.copy()
    srv_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    srv_env["MSGPACK_PUREPYTHON"] = "1"
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}:{PYLIBS_DIR}"
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        srv_env.pop(k, None)

    srv_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--role", "server",
        "--model", model,
        "--budget", budget,
        "--prompt-mode", proto,
        "--seed", str(seed),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(
        f"=== [D15 RoboLabEval] robolab/{budget}/{model}/{proto} "
        f"(phys_gpu={phys_gpu}, port={port}) ===",
        flush=True,
    )
    with open(srv_log, "w") as f_srv:
        srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_srv, stderr=subprocess.STDOUT)

    try:
        _wait_port("127.0.0.1", port, srv_proc, srv_log, timeout_s=180)
        cli_env = os.environ.copy()
        cli_env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'robolab_env' / 'src' / 'RoboLab'}:{EXP_ROOT}"
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            cli_env.pop(k, None)

        cli_cmd = [
            "bash", str(ROBOLAB_RUN_SH), "--gpu", str(phys_gpu),
            str(REPO_ROOT / "exp_d" / "d13" / "robolab" / "eval_client.py"),
            "--model", f"{model}_{budget}",
            "--prompt-mode", proto,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--num-envs", "8",
            "--num-runs", "3",
            "--renderer", "pathtracing",
            "--pt-spp", "2",
            "--pt-max-bounces", "2",
            "--init-pose-noise", "0.06",
            "--init-yaw-deg", "30.0",
            "--seed", str(seed),
            "--output-dir", str(out_dir),
        ]
        with open(cli_log, "w") as f_cli:
            rc = subprocess.call(cli_cmd, cwd=str(REPO_ROOT), env=cli_env, stdout=f_cli, stderr=subprocess.STDOUT)
        if rc != 0:
            tail = cli_log.read_text()[-2500:] if cli_log.is_file() else ""
            raise RuntimeError(f"RoboLab Isaac 6.0.1 client failed (rc={rc}) for {budget}/{model}/{proto}:\n{tail}")
        assert _is_proto_done(out_dir, expected_n=240), f"Incomplete RoboLab CSV in {out_dir}"
        print(f"[D15 RoboLabEval DONE] robolab/{budget}/{model}/{proto}", flush=True)
    finally:
        if srv_proc.poll() is None:
            srv_proc.send_signal(signal.SIGTERM)
            try:
                srv_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv_proc.kill()


def _resolve_gpu_uuid(phys_gpu: int) -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    for line in out.strip().splitlines():
        idx_s, uuid = [x.strip() for x in line.split(",")]
        if int(idx_s) == int(phys_gpu):
            return uuid
    raise RuntimeError(f"Cannot resolve UUID for physical GPU {phys_gpu}")


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("eval", "server"))
    p.add_argument("--model", type=str, required=True, choices=D15_MODELS)
    p.add_argument("--budget", type=str, required=True, choices=("d05", "d10"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--prompt-mode", type=str, default="default", choices=EVAL_PROTOCOLS)
    p.add_argument("--protocols", nargs="+", default=list(EVAL_PROTOCOLS), choices=EVAL_PROTOCOLS)
    p.add_argument("--phys-gpu", type=int, default=3)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18700)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        ckpt = policy_dir("robolab", args.budget, args.model, args.seed) / "best.pt"
        cc = Path(MODEL_SPECS[args.model]["robolab_chunk_cache"])
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        engine = D13RoboLabEngine(
            model_key=f"{args.model}_{args.budget}",
            checkpoint=ckpt,
            chunk_cache=cc,
            p4x4_bank=SHARED_ROBOLAB_P4X4_BANK,
            prompt_mode=args.prompt_mode,
            device=dev,
            real_prompts_path=None,
            seed=args.seed,
        )
        serve_websocket(engine, args.host, args.port)
    else:
        gpu_uuid = _resolve_gpu_uuid(args.phys_gpu)
        for idx, proto in enumerate(args.protocols):
            run_eval_protocol(
                model=args.model,
                budget=args.budget,
                proto=proto,
                phys_gpu=args.phys_gpu,
                gpu_uuid=gpu_uuid,
                port=args.port + idx,
                seed=args.seed,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
