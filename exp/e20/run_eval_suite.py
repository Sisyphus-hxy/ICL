"""Single-command E20 closed-loop evaluation orchestrator (GPU Policy Server + EGL MuJoCo Workers).

Handles strict GPU/EGL isolation per AGENTS.md:
  - Policy server: `CUDA_VISIBLE_DEVICES=<GPU_UUID>`
  - EGL MuJoCo workers: `CUDA_VISIBLE_DEVICES=""`, `MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID=<egl_id>`
  - Temporary LIBERO config + Unix socket placed under `e20/outputs/.tmp/` (never filling `/tmp`).
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List

from . import E20_OUTPUT_DIR, GPU_EGL_IDS, GPU_UUIDS, REPO_ROOT


def _ensure_libero_cfg() -> Path:
    cfg_dir = E20_OUTPUT_DIR / ".tmp" / "libero_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    lib_root = (REPO_ROOT.parent / "bpp/src/deps/LIBERO/libero/libero").resolve()
    ds_root = (REPO_ROOT.parent / "bpp/datasets/libero").resolve()
    cfg_path = cfg_dir / "config.yaml"
    if not cfg_path.is_file():
        cfg_path.write_text(
            f"benchmark_root: {lib_root}\n"
            f"bddl_files: {lib_root}/bddl_files\n"
            f"init_states: {lib_root}/init_files\n"
            f"datasets: {ds_root}\n"
            f"assets: {lib_root}/assets\n"
        )
    return cfg_dir


def run_one_protocol(
    *,
    checkpoint: Path,
    eval_root: Path,
    prompt_mode: str,
    model_key: str,
    train_mode: str,
    gpu_id: int,
    n_queries: int = 50,
    workers: int = 10,
    seed_base: int = 1000,
    no_adapter: bool = False,
) -> None:
    out_dir = eval_root / prompt_mode
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file():
        print(f"[RunEvalSuite] Skipping completed {summary_path}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep Unix domain socket path well below Linux 108-byte AF_UNIX limit
    sock_path = Path(f"/tmp/e20_g{gpu_id}_{os.getpid()}_{int(time.time()*1000)%100000}.sock")
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = E20_OUTPUT_DIR / ".tmp" / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)

    py_bin = sys.executable
    gpu_uuid = GPU_UUIDS[gpu_id]
    egl_id = GPU_EGL_IDS[gpu_id]

    srv_env = os.environ.copy()
    srv_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    srv_env["OMP_NUM_THREADS"] = "4"
    srv_env["OPENBLAS_NUM_THREADS"] = "1"
    srv_env["MPLCONFIGDIR"] = str(mpl_dir)

    srv_cmd = [
        py_bin,
        "-u",
        "-m",
        "e20.policy_server",
        "--checkpoint",
        str(checkpoint),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        prompt_mode,
    ]
    if no_adapter:
        srv_cmd.append("--no-adapter")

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
        # Wait up to 240s for server socket to appear (oracle_gt pre-encodes 331 demos!)
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                log_txt = srv_log.read_text()[-2000:] if srv_log.is_file() else ""
                raise RuntimeError(
                    f"Policy server exited prematurely (code={srv_proc.returncode}):\n{log_txt}"
                )
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"Policy server did not create {sock_path} within 300s")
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
            "e20.eval_closed_loop",
            "--socket",
            str(sock_path),
            "--output",
            str(out_dir),
            "--prompt-mode",
            prompt_mode,
            "--checkpoint",
            str(checkpoint),
            "--model-key",
            model_key,
            "--train-mode",
            train_mode,
            "--n-queries",
            str(n_queries),
            "--workers",
            str(workers),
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
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, required=True)
    p.add_argument("--model-key", type=str, required=True)
    p.add_argument("--train-mode", type=str, required=True)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 6))
    p.add_argument(
        "--protocols",
        nargs="+",
        default=["default", "shifted", "oracle_gt", "counterfactual", "no_demo"],
    )
    p.add_argument("--n-queries", type=int, default=50)
    p.add_argument("--nodemo-queries", type=int, default=50)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--no-adapter", action="store_true")
    args = p.parse_args()

    for proto in args.protocols:
        nq = args.nodemo_queries if proto == "no_demo" else args.n_queries
        print(
            f"=== [E20 EvalSuite GPU {args.gpu}] {args.model_key}/{args.train_mode} -> {proto} (nq={nq}) ===",
            flush=True,
        )
        run_one_protocol(
            checkpoint=args.checkpoint,
            eval_root=args.eval_root,
            prompt_mode=proto,
            model_key=args.model_key,
            train_mode=args.train_mode,
            gpu_id=args.gpu,
            n_queries=nq,
            workers=args.workers,
            seed_base=args.seed_base,
            no_adapter=args.no_adapter,
        )


if __name__ == "__main__":
    main()
