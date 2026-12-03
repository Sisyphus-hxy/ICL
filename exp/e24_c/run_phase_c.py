"""E24-C Queue Runner — Train + 4-Protocol Closed-Loop Eval on Physical GPU 0."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List

from e20.run_eval_suite import _ensure_libero_cfg
from e22 import REPO_ROOT

from . import (
    DEFAULT_SEED,
    E24_C_EVAL_DIR,
    E24_C_OUTPUT_DIR,
    E24_C_POLICIES_DIR,
    GPU_EGL_IDS,
    GPU_UUIDS,
)
from .train_phase_c import PHASE_C_CONDITIONS

PHASE_C_PROTOCOLS = ("default", "shifted", "oracle_gt", "counterfactual")


def run_phase_c_protocol(
    *,
    checkpoint: Path,
    eval_root: Path,
    prompt_mode: str,
    aug_mode: str,
    seed: int,
    gpu_id: int,
    n_queries: int = 50,
    workers: int = 20,
    shard_size: int = 25,
    max_batch: int = 24,
    seed_base: int = 1000,
) -> None:
    out_dir = eval_root / prompt_mode
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file():
        print(f"[E24C Eval] Skipping completed {summary_path}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/e24c_g{gpu_id}_{os.getpid()}_{int(time.time()*1000)%100000}.sock")
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = E24_C_OUTPUT_DIR / ".tmp" / "mpl"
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
        "e24_c.phase_c_server",
        "--checkpoint",
        str(checkpoint),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        prompt_mode,
        "--aug-mode",
        aug_mode,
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
                log_txt = srv_log.read_text()[-2000:] if srv_log.is_file() else ""
                raise RuntimeError(
                    f"E24-C server exited prematurely (code={srv_proc.returncode}):\n{log_txt}"
                )
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"E24-C server did not create {sock_path} within 300s")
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
            "X_Res_Vis",
            "--model-key",
            "e19_g2",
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


def run_phase_c_job(
    *,
    condition: str,
    seed: int,
    gpu_id: int,
    protocols: List[str],
    workers: int = 20,
    max_batch: int = 24,
) -> None:
    cond = PHASE_C_CONDITIONS[condition]
    pol_dir = E24_C_POLICIES_DIR / condition / f"seed{seed}"
    eval_root = E24_C_EVAL_DIR / condition / f"seed{seed}"
    gpu_uuid = GPU_UUIDS[gpu_id]

    t0 = time.monotonic()
    if not ((pol_dir / "best.pt").is_file() and (pol_dir / "last_ema.pt").is_file()):
        train_env = os.environ.copy()
        train_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        train_env["OMP_NUM_THREADS"] = "4"
        train_env["OPENBLAS_NUM_THREADS"] = "1"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "e24_c.train_phase_c",
            "--condition",
            condition,
            "--seed",
            str(seed),
            "--skip-if-done",
        ]
        print(f"\n=== [E24-C GPU {gpu_id}] TRAIN {condition} seed={seed} ===", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), env=train_env, check=True)

    ckpt = pol_dir / "best.pt"
    assert ckpt.is_file(), f"Missing trained checkpoint {ckpt}"
    for proto in protocols:
        print(f"=== [E24-C GPU {gpu_id}] EVAL {condition} seed={seed} -> {proto} ===", flush=True)
        run_phase_c_protocol(
            checkpoint=ckpt,
            eval_root=eval_root,
            prompt_mode=proto,
            aug_mode=str(cond["aug_mode"]),
            seed=seed,
            gpu_id=gpu_id,
            workers=workers,
            max_batch=max_batch,
        )
    print(f"=== [E24-C GPU {gpu_id}] FINISHED {condition} seed={seed} in {(time.monotonic()-t0)/60:.1f} min ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0, choices=sorted(GPU_UUIDS.keys()))
    p.add_argument("--conditions", nargs="+", required=True, choices=list(PHASE_C_CONDITIONS.keys()))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--protocols", nargs="+", default=list(PHASE_C_PROTOCOLS))
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--max-batch", type=int, default=24)
    args = p.parse_args()

    for c in args.conditions:
        run_phase_c_job(
            condition=c,
            seed=args.seed,
            gpu_id=args.gpu,
            protocols=args.protocols,
            workers=args.workers,
            max_batch=args.max_batch,
        )


if __name__ == "__main__":
    main()
