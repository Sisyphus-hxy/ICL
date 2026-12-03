"""E28-CL Closed-Loop Runner (Supports GPU 1 A6000/cu118 & GPU 5 RTX 6000D/sm120).

Launches `e28.cl_server` on the selected GPU with the exact matching PyTorch environment
(`bpp/env/bpp` for A6000, `bpp/env/bpp-sm120` for RTX 6000D) and runs `e21.eval_closed_loop`
with isolated CPU/EGL MuJoCo workers (`CUDA_VISIBLE_DEVICES=""`, `MUJOCO_GL=egl`,
`MUJOCO_EGL_DEVICE_ID=<gpu_id>`).

Cleanly supports both Smoke Tests (`--n-queries 5`) and Full Paired Evaluation
(`--n-queries 50` across `default`, `shifted`, `oracle_gt`).
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from e20.run_eval_suite import _ensure_libero_cfg
from e22 import REPO_ROOT

from . import E28_CLOSED_LOOP_DIR, E28_MODELS_DIR

WORKSPACE_ROOT = REPO_ROOT.parent
BPP_PY_CU118 = WORKSPACE_ROOT / "bpp" / "env" / "bpp" / "bin" / "python"
BPP_PY_SM120 = WORKSPACE_ROOT / "bpp" / "env" / "bpp-sm120" / "bin" / "python"

# Verified host GPU UUID & EGL mapping from GEMINI.md
HOST_GPUS: Dict[int, Dict[str, Any]] = {
    0: {"uuid": "GPU-e0914423-1b44-589b-fdb3-0360e8f79b43", "egl": 0, "server_py": BPP_PY_CU118},
    1: {"uuid": "GPU-5e94d3ee-5bff-5f9f-4d70-c0db8b0df272", "egl": 1, "server_py": BPP_PY_CU118},
    2: {"uuid": "GPU-925a799e-d7db-61b5-8d1e-2e97919fba76", "egl": 2, "server_py": BPP_PY_SM120},
    3: {"uuid": "GPU-94ebe998-3475-f4c4-c93f-f942851c0230", "egl": 3, "server_py": BPP_PY_SM120},
    4: {"uuid": "GPU-129d1a29-e94e-1067-e547-41ef6ea6df69", "egl": 4, "server_py": BPP_PY_SM120},
    5: {"uuid": "GPU-fbb87876-0bf5-1011-4937-9ee93578f6f5", "egl": 5, "server_py": BPP_PY_SM120},
}


@dataclass(frozen=True)
class E28CLCondition:
    key: str
    display_name: str
    mask_mode: str        # "none" | "step2_interact" | "grasp_release_win" | "all_interact"
    mem_mode: str         # "none" | "e27_blind" | "e27_direct" | "random" | "wrong_task"
    force_no_demo: bool = False
    top_r: int = 4


def get_condition_specs(mask_mode: str = "step2_interact") -> Dict[str, E28CLCondition]:
    return {
        "A_intact_no_mem": E28CLCondition(
            key="A_intact_no_mem",
            display_name="A: Intact Demo + No Memory (Normal Baseline)",
            mask_mode="none",
            mem_mode="none",
            force_no_demo=False,
        ),
        "B_masked_no_mem": E28CLCondition(
            key="B_masked_no_mem",
            display_name=f"B: Incomplete Demo ({mask_mode}) + No Memory",
            mask_mode=mask_mode,
            mem_mode="none",
            force_no_demo=False,
        ),
        "C_masked_e27_blind": E28CLCondition(
            key="C_masked_e27_blind",
            display_name=f"C: Incomplete Demo ({mask_mode}) + Auto-Retrieved E27 Memory (Zero-Peek)",
            mask_mode=mask_mode,
            mem_mode="e27_blind",
            force_no_demo=False,
        ),
        "C2_masked_e27_direct": E28CLCondition(
            key="C2_masked_e27_direct",
            display_name=f"C2 (Diag): Incomplete Demo ({mask_mode}) + Pre-Mask E27 Memory",
            mask_mode=mask_mode,
            mem_mode="e27_direct",
            force_no_demo=False,
        ),
        "D_masked_rand_mem": E28CLCondition(
            key="D_masked_rand_mem",
            display_name=f"D: Incomplete Demo ({mask_mode}) + Random Memory",
            mask_mode=mask_mode,
            mem_mode="random",
            force_no_demo=False,
        ),
        "E_masked_wrong_task": E28CLCondition(
            key="E_masked_wrong_task",
            display_name=f"E: Incomplete Demo ({mask_mode}) + Wrong-Task Memory",
            mask_mode=mask_mode,
            mem_mode="wrong_task",
            force_no_demo=False,
        ),
        "F_no_demo_mem_only": E28CLCondition(
            key="F_no_demo_mem_only",
            display_name="F: No Demo + Memory-Only (E27 Top-4, Exploratory)",
            mask_mode="none",
            mem_mode="e27_direct",
            force_no_demo=True,
        ),
        "F_blind_no_demo": E28CLCondition(
            key="F_blind_no_demo",
            display_name=f"F_blind (Diag): No Demo + Zero-Peek E27 Blind Memory ({mask_mode})",
            mask_mode=mask_mode,
            mem_mode="e27_blind",
            force_no_demo=True,
        ),
        "F_rand_no_demo": E28CLCondition(
            key="F_rand_no_demo",
            display_name="F_rand (Diag): No Demo + Random V100 Memory",
            mask_mode="none",
            mem_mode="random",
            force_no_demo=True,
        ),
    }


def run_one_cl_eval(
    *,
    cond: E28CLCondition,
    prompt_mode: str,
    out_root: Path,
    gpu_id: int,
    e28_run_key: str = "s1b_e28_b_e27_tokens",
    n_queries: int = 50,
    workers: int = 20,
    shard_size: int = 25,
    max_batch: int = 24,
    seed_base: int = 1000,
) -> None:
    out_dir = out_root / cond.key / prompt_mode
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file():
        print(f"[E28-CL] Skipping completed {summary_path}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/e28cl_g{gpu_id}_{os.getpid()}_{int(time.time()*1000)%100000}.sock")
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = E28_CLOSED_LOOP_DIR / ".tmp" / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)

    gpu_cfg = HOST_GPUS[gpu_id]
    gpu_uuid = gpu_cfg["uuid"]
    egl_id = gpu_cfg["egl"]
    srv_py = str(gpu_cfg["server_py"])
    eval_py = str(BPP_PY_CU118)

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(REPO_ROOT)
    srv_env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    srv_env["OMP_NUM_THREADS"] = "4"
    srv_env["OPENBLAS_NUM_THREADS"] = "1"
    srv_env["MPLCONFIGDIR"] = str(mpl_dir)

    telem_path = out_dir / "server_telemetry.json"
    srv_cmd = [
        srv_py,
        "-u",
        "-m",
        "e28.cl_server",
        "--socket",
        str(sock_path),
        "--e28-run-key",
        e28_run_key,
        "--prompt-mode",
        prompt_mode,
        "--mask-mode",
        cond.mask_mode,
        "--mem-mode",
        cond.mem_mode,
        "--top-r",
        str(cond.top_r),
        "--max-batch",
        str(max_batch),
        "--telemetry-path",
        str(telem_path),
    ]
    if cond.force_no_demo:
        srv_cmd.append("--force-no-demo")

    srv_log = out_dir / "server.log"
    t_start = time.monotonic()
    print(
        f"\n=== [E28-CL GPU {gpu_id}] {cond.key} | {prompt_mode} | mask={cond.mask_mode} mem={cond.mem_mode} n_q={n_queries} ===",
        flush=True,
    )
    with open(srv_log, "w") as f_log:
        srv_proc = subprocess.Popen(
            srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT
        )

    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                log_txt = srv_log.read_text()[-2500:] if srv_log.is_file() else ""
                raise RuntimeError(
                    f"E28-CL server exited prematurely (code={srv_proc.returncode}):\n{log_txt}"
                )
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"E28-CL server did not create {sock_path} within 300s")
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
            eval_py,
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
            str(E28_MODELS_DIR / e28_run_key / "ema_final.pt"),
            "--arch-key",
            f"E28CL_{cond.key}",
            "--model-key",
            "e19_g2",
            "--seed",
            "42",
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
    print(f"=== [E28-CL GPU {gpu_id}] DONE {cond.key}/{prompt_mode} in {time.monotonic()-t_start:.1f}s ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, required=True, choices=sorted(HOST_GPUS.keys()))
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "oracle_gt"])
    p.add_argument("--mask-mode", type=str, default="step2_interact", choices=("step2_interact", "grasp_release_win", "all_interact"))
    p.add_argument("--out-subdir", type=str, default="full_eval")
    p.add_argument("--n-queries", type=int, default=50)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    args = p.parse_args()

    specs = get_condition_specs(mask_mode=args.mask_mode)
    out_root = E28_CLOSED_LOOP_DIR / args.out_subdir
    for ck in args.conditions:
        if ck not in specs:
            raise KeyError(f"Unknown condition={ck!r}; valid={list(specs.keys())}")
        cond = specs[ck]
        for proto in args.protocols:
            run_one_cl_eval(
                cond=cond,
                prompt_mode=proto,
                out_root=out_root,
                gpu_id=args.gpu,
                n_queries=args.n_queries,
                workers=args.workers,
                shard_size=args.shard_size,
                max_batch=args.max_batch,
            )


if __name__ == "__main__":
    main()
