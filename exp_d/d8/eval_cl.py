#!/usr/bin/env python3
"""D8 MuJoCo Closed-Loop Evaluation Harness (Combination Unseen-10 & Goal Chain, N=1,000 + CF + NoDemo)."""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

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

from exp_d.d8 import (
    D8_SEG_CACHE_DIR,
    DEFAULT_SEED,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
    variant_pretrain_dir,
)
from exp_d.d8.model import load_frozen_d8_encoder
from exp_d.d8.segmenters import FrozenSegmentLookup


DEFAULT_SEG_CACHE = D8_SEG_CACHE_DIR / "d42_mid_cap12_all.npz"


def _load_d8_enc_only(ckpt_path: Path, device: torch.device | str = "cuda"):
    enc, _ = load_frozen_d8_encoder(ckpt_path, device=device)
    return enc


d2_ecl.load_frozen_d2_encoder = _load_d8_enc_only


class D8FrozenBatchedEngine(d2_ecl.D2FrozenBatchedEngine):
    """Pre-encodes variable-duration test prompt demos into `(N, 32, 768)` and serves MuJoCo rollouts."""

    def __init__(self, *args, seg_cache_path: Path = DEFAULT_SEG_CACHE, **kwargs):
        self.seg_lookup = FrozenSegmentLookup(seg_cache_path)
        super().__init__(*args, **kwargs)

    @torch.inference_mode()
    def _preencode_all_prompts(self, chunk_cache_path=None) -> None:
        from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

        idx = P4x4ShardIndex(p4x4_cache_dir=self.p4x4_cache_dir, benchmark=self.benchmark)
        n_tasks = len(self.tasks)
        shift_off = d2_ecl.COMBO_SHIFT_OFFSET if self.benchmark == "combination" else d2_ecl.CHAIN_SHIFT_OFFSET
        jobs = []
        for ti in range(n_tasks):
            src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
            src_task = self.tasks[src_ti]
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
        mm_cache = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        max_mean_diff = 0.0
        checked_cache = 0
        for ti, slot, rec in jobs:
            gid = int(rec["ep_id"])
            spans = self.seg_lookup.get_spans(gid)
            if cache_latents is not None and cache_spans is not None and gid in cache_spans:
                c_off, c_ln = cache_spans[gid]
                assert int(c_ln) == len(spans), f"Cache segment count mismatch gid={gid}: {c_ln} != {len(spans)}"
                cached_pm = cache_latents[c_off : c_off + c_ln].float().to(self.device)
                if checked_cache < 10:
                    pf = rec["patches_file"]
                    if pf not in mm_cache:
                        mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                    off, ln = int(rec["offset"]), int(rec["length"])
                    arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                    p_m_online = self.behavior_encoder.encode_s4_episode_to_segments(
                        torch.from_numpy(arr), spans, batch_segs=64, use_bf16=True
                    )
                    md = float((p_m_online.half().float() - cached_pm).abs().mean().item())
                    max_mean_diff = max(max_mean_diff, md)
                    assert md < 0.05, f"Online vs cached D8 parity mismatch on gid={gid}: {md}"
                    checked_cache += 1
                p_m_768 = cached_pm
            else:
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                p_m_768 = self.behavior_encoder.encode_s4_episode_to_segments(
                    torch.from_numpy(arr), spans, batch_segs=64, use_bf16=True
                )

            with amp_ctx:
                m_d = self.policy.project_demo_tokens(p_m_768.unsqueeze(0), chunk_pad_mask=None)
            self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
        mm_cache.clear()
        if checked_cache > 0:
            self.cache_parity_max_diff = round(max_mean_diff, 6)


def run_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root) / proto
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        print(f"[D8Eval] Skipping completed {args.variant}/{args.benchmark}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".eval.lock"
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fd.close()
        print(f"[D8Eval] Skipping {args.variant}/{args.benchmark}/{proto} (locked)", flush=True)
        return

    sock_path = Path(f"/tmp/d8_{args.variant}_{args.benchmark}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
        "--variant",
        args.variant,
        "--benchmark",
        args.benchmark,
        "--checkpoint",
        str(args.checkpoint),
        "--encoder-ckpt",
        str(args.encoder_ckpt),
        "--seg-cache",
        str(args.seg_cache),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        proto,
        "--max-batch",
        str(args.max_batch),
        "--diag-out",
        str(diag_path),
    ]
    if args.chunk_cache is not None:
        srv_cmd.extend(["--chunk-cache", str(args.chunk_cache)])

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
    srv_env["MPLCONFIGDIR"] = "/tmp/mpl_d8"
    srv_log = out_dir / "server.log"
    try:
        with open(srv_log, "w") as f_log:
            srv_proc = subprocess.Popen(
                srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT
            )
        try:
            t0 = time.monotonic()
            while not sock_path.exists():
                if srv_proc.poll() is not None:
                    raise RuntimeError(f"D8 server exited early (code={srv_proc.returncode}); check {srv_log}")
                if time.monotonic() - t0 > 600:
                    raise TimeoutError(f"D8 server timed out creating socket {sock_path}")
                time.sleep(0.25)

            eval_env = os.environ.copy()
            eval_env["PYTHONPATH"] = str(EXP_ROOT)
            eval_env["CUDA_VISIBLE_DEVICES"] = ""
            eval_env["MUJOCO_GL"] = "egl"
            eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
            eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
            eval_env["PYOPENGL_PLATFORM"] = "egl"
            eval_env["MPLCONFIGDIR"] = "/tmp/mpl_d8"
            eval_env["OMP_NUM_THREADS"] = "1"
            eval_env["OPENBLAS_NUM_THREADS"] = "1"
            eval_env["MKL_NUM_THREADS"] = "1"

            if args.benchmark == "combination":
                nq = args.n_queries if args.n_queries is not None else (50 if proto in ("default", "shifted") else 20)
                eval_cmd = [
                    str(LIBERO_PYTHON), "-u", "-m", "e30.eval_combination_cl",
                    "--role", "client", "--cell", args.variant, "--seed", str(args.seed),
                    "--checkpoint", str(args.checkpoint), "--socket", str(sock_path),
                    "--prompt-mode", proto, "--output", str(out_dir),
                    "--workers", str(args.workers), "--shard-size", str(args.shard_size),
                    "--n-queries", str(nq), "--seed-base", "2000", "--egl-id", str(args.egl_id),
                ]
            else:
                nq = args.n_queries if args.n_queries is not None else (20 if proto == "no_demo" else 50)
                eval_cmd = [
                    str(LIBERO_PYTHON), "-u", "-m", "e21.eval_closed_loop",
                    "--arch-key", f"D8_Compact32_{args.variant}", "--model-key", args.variant,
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
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="D8 MuJoCo Closed-Loop Evaluation")
    p.add_argument("--role", type=str, required=True, choices=("eval", "run", "server"))
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--seg-cache", type=Path, default=DEFAULT_SEG_CACHE)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument(
        "--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"],
        choices=("default", "shifted", "counterfactual", "no_demo"),
    )
    p.add_argument("--egl-id", type=int, default=5)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    pre_dir = variant_pretrain_dir(args.variant, args.seed)
    pol_dir = variant_policy_dir(args.variant, args.benchmark, args.seed)
    if args.checkpoint is None:
        args.checkpoint = pol_dir / "best.pt"
    if args.encoder_ckpt is None:
        args.encoder_ckpt = pre_dir / "encoder_ema.pt"
    if args.chunk_cache is None and (pre_dir / "chunk_cache_32x768.pt").is_file():
        args.chunk_cache = pre_dir / "chunk_cache_32x768.pt"

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D8FrozenBatchedEngine(
            benchmark=args.benchmark,
            variant=args.variant,
            checkpoint=args.checkpoint,
            encoder_ckpt=args.encoder_ckpt,
            prompt_mode=args.prompt_mode,
            device=dev,
            chunk_cache_path=args.chunk_cache,
            diag_out_path=args.diag_out,
            seg_cache_path=args.seg_cache,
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
        args.eval_root = args.eval_root or variant_eval_dir(args.variant, args.benchmark, args.seed)
        for proto in args.protocols:
            print(f"=== [D8Eval:{args.variant}/{args.benchmark}] -> {proto} (EGL={args.egl_id}) ===", flush=True)
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
