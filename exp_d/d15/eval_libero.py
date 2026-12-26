#!/usr/bin/env python3
"""D15 Official LIBERO MuJoCo Closed-Loop Evaluation Harness (Default 500 + Shifted 500 = N=1,000).

Supports all 3 frozen models (`raw_125hz`, `d13_2_lam`, `d13_2_a`) uniformly using:
  - Combination Unseen-10 (`e30.eval_combination_cl --seed-base 2000`, `H_pred=16, H_exec=12`)
  - Goal Chain (`e21.eval_closed_loop --seed-base 1000`, `H_pred=16, H_exec=12`)
  - NO Counterfactual and NO NoDemo runs.
  - Full skip-if-done / resume support.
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

import exp_d.d2.eval_cl as d2_ecl
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d5_2.dense_5hz_bank import pool_s4_episode_to_1_25hz
from exp_d.d13_2.model import load_d13_2_frozen_encoder

from exp_d.d15 import (
    D15_MODELS,
    DEFAULT_SEED,
    DINOV2_P4X4_CACHE_DIR,
    EVAL_PROTOCOLS,
    LIBERO_BENCHMARKS,
    MODEL_SPECS,
    d15_libero_chunk_cache_path,
    ensure_dirs,
    eval_dir,
    policy_dir,
)


class _PureDINO125HzEncoder:
    """Thin adapter exposing `encode_s4_episode_to_chunks` for `raw_125hz` (4-frame mean-pooled DINO)."""

    def __init__(self, device: torch.device):
        self.device = device

    @torch.inference_mode()
    def encode_s4_episode_to_chunks(
        self, s4_feats: torch.Tensor, *, batch_chunks: int = 128, use_bf16: bool = True
    ) -> torch.Tensor:
        return pool_s4_episode_to_1_25hz(s4_feats).to(self.device)


def _load_d15_encoder(encoder_ckpt: Optional[Path], device: torch.device | str = "cuda"):
    if encoder_ckpt is None or str(encoder_ckpt) in ("", "none", "None"):
        return _PureDINO125HzEncoder(torch.device(device))
    enc, _ = load_d13_2_frozen_encoder(Path(encoder_ckpt), device=device)
    return enc


# Patch d2_ecl loader transparently
d2_ecl.load_frozen_d2_encoder = _load_d15_encoder


class D15LiberoBatchedEngine(d2_ecl.D2FrozenBatchedEngine):
    """Unified batched server supporting `raw_125hz`, `d13_2_lam`, and `d13_2_a` with cache parity check."""

    def __init__(
        self,
        *,
        benchmark: str,
        variant: str,
        checkpoint: Path,
        encoder_ckpt: Optional[Path],
        prompt_mode: str,
        device: torch.device,
        chunk_cache_path: Optional[Path] = None,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        diag_out_path: Optional[Path] = None,
        use_bf16: bool = True,
    ):
        super().__init__(
            benchmark=benchmark,
            variant=variant,
            checkpoint=checkpoint,
            encoder_ckpt=Path(encoder_ckpt) if encoder_ckpt else Path("none"),
            prompt_mode=prompt_mode,
            device=device,
            chunk_cache_path=chunk_cache_path,
            p4x4_cache_dir=p4x4_cache_dir,
            diag_out_path=diag_out_path,
            use_bf16=use_bf16,
        )

    @torch.inference_mode()
    def _preencode_all_prompts(self, chunk_cache_path=None) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=self.p4x4_cache_dir, benchmark=self.benchmark)
        n_tasks = len(self.tasks)
        shift_off = d2_ecl.COMBO_SHIFT_OFFSET if self.benchmark == "combination" else d2_ecl.CHAIN_SHIFT_OFFSET
        jobs = []
        for ti in range(n_tasks):
            src_task = self.tasks[ti]
            for slot in range(d2_ecl.DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off if self.prompt_mode == "shifted" else slot
                rec = idx.test_by_task_demo[(src_task, f"demo_{di}")]
                jobs.append((ti, slot, rec))

        cache_latents = None
        cache_spans = None
        if chunk_cache_path is not None and Path(chunk_cache_path).is_file():
            c_pl = torch.load(Path(chunk_cache_path), map_location="cpu", weights_only=False)
            cache_latents = c_pl["chunk_latents"]
            cache_spans = c_pl["ep_chunk_spans"]

        jobs.sort(key=lambda x: (x[2]["patches_file"], int(x[2]["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        max_mean_diff = 0.0
        checked_cache = 0
        for ti, slot, rec in jobs:
            gid = int(rec["ep_id"])
            if cache_latents is not None and cache_spans is not None and gid in cache_spans:
                c_off, c_ln = cache_spans[gid]
                cached_pm = cache_latents[c_off : c_off + c_ln].float().to(self.device)
                if checked_cache < 10:
                    pf = rec["patches_file"]
                    if pf not in mm_cache:
                        mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                    off, ln = int(rec["offset"]), int(rec["length"])
                    arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                    p_m_online = self.behavior_encoder.encode_s4_episode_to_chunks(
                        torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                    )
                    md = float((p_m_online.half().float() - cached_pm).abs().mean().item())
                    max_mean_diff = max(max_mean_diff, md)
                    assert md < 0.10, f"Online vs cached parity mismatch gid={gid}: {md}"
                    checked_cache += 1
                p_m_768 = cached_pm
            else:
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                p_m_768 = self.behavior_encoder.encode_s4_episode_to_chunks(
                    torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                )

            with amp_ctx:
                m_d = self.policy.project_demo_tokens(p_m_768.unsqueeze(0), chunk_pad_mask=None)
            self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
        mm_cache.clear()
        if checked_cache > 0:
            self.cache_parity_max_diff = round(max_mean_diff, 6)


def _is_proto_done(out_dir: Path, expected_n: int = 500) -> bool:
    csv_p = out_dir / "rollout_results.csv"
    sum_p = out_dir / "test_summary.json"
    if not (csv_p.is_file() and sum_p.is_file()):
        return False
    try:
        n_lines = sum(1 for _ in open(csv_p)) - 1
        return n_lines >= expected_n
    except Exception:
        return False


def run_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root).resolve() / proto
    nq = args.n_queries if args.n_queries is not None else 50
    expected_n = nq * 10
    if _is_proto_done(out_dir, expected_n=expected_n) and not args.overwrite:
        print(f"[D15 LIBERO Eval] Skipping completed {args.benchmark}/{args.budget}/{args.model}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d15_{args.model}_{args.benchmark}_{args.budget}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--role", "server",
        "--model", args.model,
        "--benchmark", args.benchmark,
        "--budget", args.budget,
        "--seed", str(args.seed),
        "--checkpoint", str(args.checkpoint),
        "--socket", str(sock_path),
        "--prompt-mode", proto,
        "--max-batch", str(args.max_batch),
        "--diag-out", str(diag_path),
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
                raise RuntimeError(f"D15 server exited early (rc={srv_proc.returncode}); check {srv_log}")
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D15 server timed out creating socket {sock_path}")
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

        tag = f"{args.model}_{args.budget}"
        if args.benchmark == "combination":
            eval_cmd = [
                str(LIBERO_PYTHON), "-u", "-m", "e30.eval_combination_cl",
                "--role", "client", "--cell", tag, "--seed", str(args.seed),
                "--checkpoint", str(args.checkpoint), "--socket", str(sock_path),
                "--prompt-mode", proto, "--output", str(out_dir),
                "--workers", str(args.workers), "--shard-size", str(args.shard_size),
                "--n-queries", str(nq), "--seed-base", "2000", "--egl-id", str(args.egl_id),
            ]
        else:
            eval_cmd = [
                str(LIBERO_PYTHON), "-u", "-m", "e21.eval_closed_loop",
                "--arch-key", f"D15_Compact32_{tag}", "--model-key", tag,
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
    p.add_argument("--model", type=str, required=True, choices=D15_MODELS)
    p.add_argument("--benchmark", type=str, required=True, choices=LIBERO_BENCHMARKS)
    p.add_argument("--budget", type=str, required=True, choices=("pct010", "pct020"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default", choices=EVAL_PROTOCOLS)
    p.add_argument("--protocols", nargs="+", default=list(EVAL_PROTOCOLS), choices=EVAL_PROTOCOLS)
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--shard-size", type=int, default=10)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    spec = MODEL_SPECS[args.model]
    if args.checkpoint is None:
        args.checkpoint = policy_dir(args.benchmark, args.budget, args.model, args.seed) / "best.pt"
    if args.encoder_ckpt is None and spec["encoder_ckpt"] is not None:
        args.encoder_ckpt = Path(spec["encoder_ckpt"])
    if args.chunk_cache is None:
        args.chunk_cache = d15_libero_chunk_cache_path(args.model, args.seed)

    if args.role == "server":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        engine = D15LiberoBatchedEngine(
            benchmark=args.benchmark,
            variant=f"{args.model}_{args.budget}",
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
        args.eval_root = args.eval_root or eval_dir(args.benchmark, args.budget, args.model, args.seed)
        for proto in args.protocols:
            print(
                f"=== [D15 LIBERO Eval:{args.benchmark}/{args.budget}/{args.model}] -> {proto} (EGL={args.egl_id}) ===",
                flush=True,
            )
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
