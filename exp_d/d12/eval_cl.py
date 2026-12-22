#!/usr/bin/env python3
"""D12 Official MuJoCo Closed-Loop Evaluation Harness (Combination & Goal Chain, N=1,000 + CF + NoDemo).

Supports all 4 models (`raw_125hz`, `lam_base`, `d3_cell_reuse`, `d11_indep`) under exact
historical `H_exec=12` official harnesses (`e30.eval_combination_cl --seed-base 2000` and
`e21.eval_closed_loop --seed-base 1000`), keeping evaluation episodes, demos, init states,
and DDIM noise seeds 100% identical across policy training seeds 42/43/44.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e7.policy_server import SHIFT_OFFSET as CHAIN_SHIFT_OFFSET
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_cl import D2FrozenBatchedEngine
from exp_d.d2.policy import OnlineDINOv2P4x4Encoder, load_d2_policy_from_ckpt
from exp_d.d3.eval_cl import D3FrozenBatchedEngine
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz

from exp_d.d12 import (
    ALL_MODELS,
    DINOV2_P4X4_CACHE_DIR,
    MODEL_SPECS,
    ensure_dirs,
    phase1_eval_dir,
    phase1_policy_ckpt,
)


class PureDino125HzBatchedEngine(D2FrozenBatchedEngine):
    """D2FrozenBatchedEngine variant for Pure DINO 1.25Hz (4-frame mean-pooled raw DINO)."""

    def __init__(
        self,
        *,
        benchmark: str,
        variant: str,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        diag_out_path: Optional[Path] = None,
        use_bf16: bool = True,
    ):
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        self.benchmark = benchmark
        self.variant = str(variant)
        self.checkpoint = Path(checkpoint)
        self.encoder_ckpt = Path("none_pure_dino_1_25hz")
        self.prompt_mode = prompt_mode
        self.device = device
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.diag_out_path = Path(diag_out_path) if diag_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks() if benchmark == "combination" else get_chain_tasks()
        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        self.behavior_encoder = None
        self.policy, self.payload = load_d2_policy_from_ckpt(self.checkpoint, device=device)

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.cache_parity_max_diff: Optional[float] = 0.0
        self._preencode_raw_125hz_prompts()

        self._diag_batches = 0
        self._diag_requests = 0
        self._diag_max_w_sum = 0.0
        self._diag_sink_mass_sum = 0.0
        self._diag_dinov2_ms_sum = 0.0
        self._diag_policy_ms_sum = 0.0
        self._diag_total_ms_sum = 0.0
        self._diag_b1_latencies_ms: List[float] = []

        lens = [int(v.shape[0]) for v in self.prompt_pre.values()]
        print(
            f"[D12Server:raw_125hz/{benchmark}] Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_pre)} (M={min(lens)}..{max(lens)}) dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _preencode_raw_125hz_prompts(self) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=self.p4x4_cache_dir, benchmark=self.benchmark)
        n_tasks = len(self.tasks)
        shift_off = COMBO_SHIFT_OFFSET if self.benchmark == "combination" else CHAIN_SHIFT_OFFSET
        jobs = []
        for ti in range(n_tasks):
            src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
            src_task = self.tasks[src_ti]
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off if self.prompt_mode == "shifted" else slot
                rec = idx.test_by_task_demo[(src_task, f"demo_{di}")]
                jobs.append((ti, slot, rec))

        jobs.sort(key=lambda x: (x[2]["patches_file"], int(x[2]["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        for ti, slot, rec in jobs:
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
            pooled = pool_s4_episode_to_1_25hz(torch.from_numpy(arr)).float().to(self.device)  # (M, 32, 768)
            with amp_ctx:
                m_d = self.policy.project_demo_tokens(pooled.unsqueeze(0), chunk_pad_mask=None)
            self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
        mm_cache.clear()


def run_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root).resolve() / proto
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        print(f"[D12Eval] Skipping completed {args.model}/{args.benchmark}/s{args.seed}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d12_{args.model}_{args.benchmark}_s{args.seed}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
        "--model",
        args.model,
        "--benchmark",
        args.benchmark,
        "--seed",
        str(args.seed),
        "--checkpoint",
        str(args.checkpoint),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        proto,
        "--max-batch",
        str(args.max_batch),
        "--diag-out",
        str(diag_path),
    ]
    if args.encoder_ckpt is not None:
        srv_cmd.extend(["--encoder-ckpt", str(args.encoder_ckpt)])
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
                raise RuntimeError(
                    f"D12 server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D12 server timed out creating socket {sock_path}")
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
                "--arch-key", f"D12_Compact32_{args.model}", "--model-key", args.model,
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
    p.add_argument("--model", type=str, required=True, choices=ALL_MODELS)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, required=True)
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

    spec = MODEL_SPECS[args.model]
    if args.checkpoint is None:
        args.checkpoint = phase1_policy_ckpt(args.model, args.benchmark, args.seed)
    if args.model != "raw_125hz":
        if args.encoder_ckpt is None:
            args.encoder_ckpt = Path(spec["encoder_ckpt"])
        if args.chunk_cache is None and spec["chunk_cache"] is not None:
            args.chunk_cache = Path(spec["chunk_cache"])

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.model == "raw_125hz":
            engine = PureDino125HzBatchedEngine(
                benchmark=args.benchmark,
                variant=args.model,
                checkpoint=args.checkpoint,
                prompt_mode=args.prompt_mode,
                device=dev,
                diag_out_path=args.diag_out,
            )
        else:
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
        assert int(args.seed) != 42 or args.eval_root is not None, (
            "Refusing to overwrite historical seed=42 eval dir; pass --eval-root if deliberate."
        )
        args.eval_root = args.eval_root or phase1_eval_dir(args.model, args.benchmark, args.seed)
        for proto in args.protocols:
            print(
                f"=== [D12Eval:{args.model}/{args.benchmark}/s{args.seed}] -> {proto} (EGL={args.egl_id}) ===",
                flush=True,
            )
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
