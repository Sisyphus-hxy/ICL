#!/usr/bin/env python3
"""Closed-Loop Batched Policy Server & Official MuJoCo Evaluator for D5 (`exp_d/d5/`).

Online Query path uses `OnlineDINOv2P16x16Encoder` (bit-aligned with D5 16x16 Query cache, NO
average-pooling back to 4x4). Demo prompts come strictly from 4x4 DINOv2 (`d5_base`) or the
existing frozen 32x768 Behavior Encoders (`d5_e38b`, `d5_cell_reuse`, `d5_relation`).

Runs exact unmodified official MuJoCo evaluation harnesses:
  - Combination: `e30.eval_combination_cl --role client --seed-base 2000`
  - Goal Chain : `e21.eval_closed_loop --seed-base 1000`
"""

from __future__ import annotations

import argparse
import json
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

from e5.actions import extract_exec_actions
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e7.policy_server import SHIFT_OFFSET as CHAIN_SHIFT_OFFSET
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d3.model import load_frozen_d3_encoder

from exp_d.d5 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    NUM_PATCHES_16X16,
    NUM_SPATIAL_TOKENS,
    VARIANT_SPECS,
    ensure_dirs,
    variant_eval_dir,
    variant_policy_dir,
)
from exp_d.d5.policy import OnlineDINOv2P16x16Encoder, load_d5_policy_from_ckpt


class D5AsymmetricBatchedEngine:
    """Serves MuJoCo rollouts using online 16x16 Query DINOv2 + pre-encoded 4x4/chunk-32 Demos."""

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
        run_b1_bench: bool = False,
    ):
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        assert variant in VARIANT_SPECS
        self.benchmark = benchmark
        self.variant = str(variant)
        self.spec = VARIANT_SPECS[variant]
        self.demo_mode = str(self.spec["demo_mode"])
        self.encoder_family = str(self.spec["encoder_family"])
        self.checkpoint = Path(checkpoint)
        self.encoder_ckpt = self.spec["encoder_ckpt"]
        self.chunk_cache_path = self.spec["chunk_cache"]
        self.prompt_mode = prompt_mode
        self.device = device
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.diag_out_path = Path(diag_out_path) if diag_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        if device.type == "cuda":
            torch.cuda.init()
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)

        self.tasks = get_combo_test_tasks() if benchmark == "combination" else get_chain_tasks()
        self.visual = OnlineDINOv2P16x16Encoder(device=device)
        if self.encoder_family == "d2":
            self.behavior_encoder = load_frozen_d2_encoder(self.encoder_ckpt, device=device)
        elif self.encoder_family == "d3":
            self.behavior_encoder, _ = load_frozen_d3_encoder(self.encoder_ckpt, device=device)
        else:
            self.behavior_encoder = None

        self.policy, self.payload = load_d5_policy_from_ckpt(self.checkpoint, device=device)
        assert self.policy.demo_mode == self.demo_mode

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.cache_parity_max_diff: Optional[float] = None
        self._preencode_all_prompts()

        # Free behavior encoder VRAM after pre-encoding test prompt demos
        if self.behavior_encoder is not None:
            del self.behavior_encoder
            self.behavior_encoder = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

        self._b1_bench: Optional[Dict[str, float]] = None
        if run_b1_bench:
            self._b1_bench = self._benchmark_b1_latency()

        self._diag_batches = 0
        self._diag_requests = 0
        self._diag_max_w_sum = 0.0
        self._diag_chunk_max_w_sum = 0.0
        self._diag_sink_mass_sum = 0.0
        self._diag_dinov2_ms_sum = 0.0
        self._diag_policy_ms_sum = 0.0
        self._diag_total_ms_sum = 0.0
        self._diag_b1_latencies_ms: List[float] = []

        lens = [int(v.shape[0]) for v in self.prompt_pre.values()]
        self._prompt_step_stats = {
            "min_steps": int(min(lens)),
            "median_steps": int(np.median(lens)),
            "mean_steps": round(float(np.mean(lens)), 2),
            "max_steps": int(max(lens)),
            "median_tokens": int(np.median(lens)) * int(self.policy.latent_slots),
            "max_tokens": int(max(lens)) * int(self.policy.latent_slots),
        }
        print(
            f"[D5Server:{self.variant}/{benchmark}] Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_pre)} (steps={min(lens)}..{max(lens)}, med_tok={self._prompt_step_stats['median_tokens']}, "
            f"Q_tok=1024, d={self.policy.reader_dim}) cache_parity={self.cache_parity_max_diff} "
            f"b1_bench={self._b1_bench} dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _preencode_all_prompts(self) -> None:
        idx = P4x4ShardIndex(p4x4_cache_dir=self.p4x4_cache_dir, benchmark=self.benchmark)
        n_tasks = len(self.tasks)
        shift_off = COMBO_SHIFT_OFFSET if self.benchmark == "combination" else CHAIN_SHIFT_OFFSET
        jobs: List[Tuple[int, int, Dict[str, Any]]] = []
        for ti in range(n_tasks):
            src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
            src_task = self.tasks[src_ti]
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off if self.prompt_mode == "shifted" else slot
                rec = idx.test_by_task_demo[(src_task, f"demo_{di}")]
                jobs.append((ti, slot, rec))

        cache_latents, cache_spans = None, None
        if self.chunk_cache_path is not None and Path(self.chunk_cache_path).is_file():
            c_pl = torch.load(Path(self.chunk_cache_path), map_location="cpu", weights_only=False)
            cache_latents = c_pl["chunk_latents"]
            cache_spans = c_pl["ep_chunk_spans"]

        jobs.sort(key=lambda x: (x[2]["patches_file"], int(x[2]["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        max_diff = 0.0
        checked_cache = 0
        for ti, slot, rec in jobs:
            gid = int(rec["ep_id"])
            if self.demo_mode == "raw_s4":
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                p_768 = (
                    torch.from_numpy(arr)
                    .to(self.device)
                    .float()
                    .reshape(ln, NUM_SPATIAL_TOKENS, DINO_DIM)
                )
            elif self.encoder_family == "d3":
                # Match D3FrozenBatchedEngine (top-8 boundary tie tolerance across sm_86/sm_120)
                assert cache_latents is not None and cache_spans is not None and gid in cache_spans
                c_off, c_ln = cache_spans[gid]
                cached_pm = cache_latents[c_off : c_off + c_ln].float().to(self.device)
                if checked_cache < 10 and self.behavior_encoder is not None:
                    pf = rec["patches_file"]
                    if pf not in mm_cache:
                        mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                    off, ln = int(rec["offset"]), int(rec["length"])
                    arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                    p_online = self.behavior_encoder.encode_s4_episode_to_chunks(
                        torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                    )
                    md = float((p_online.half().float() - cached_pm).abs().mean().item())
                    max_diff = max(max_diff, md)
                    assert md < 0.10, f"Online vs cached D3 mean parity mismatch gid={gid}: {md}"
                    checked_cache += 1
                p_768 = cached_pm
            else:
                # D2 / D4.4 Arm A encoder
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                assert self.behavior_encoder is not None
                p_768 = self.behavior_encoder.encode_s4_episode_to_chunks(
                    torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                )
                if cache_latents is not None and cache_spans is not None and checked_cache < 10:
                    if gid in cache_spans:
                        c_off, c_ln = cache_spans[gid]
                        cached_pm = cache_latents[c_off : c_off + c_ln].float().to(self.device)
                        d = float((p_768.half().float() - cached_pm).abs().max().item())
                        max_diff = max(max_diff, d)
                        assert d < 5e-2, f"Online vs cached D2/D4.4 parity mismatch gid={gid}: {d}"
                        checked_cache += 1

            with amp_ctx:
                m_d = self.policy.project_demo_tokens(p_768.unsqueeze(0), demo_pad_mask=None)
            self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
        mm_cache.clear()
        if checked_cache > 0:
            self.cache_parity_max_diff = round(max_diff, 6)

    @torch.inference_mode()
    def _benchmark_b1_latency(self, n_warmup: int = 5, n_iters: int = 25) -> Dict[str, float]:
        """Dedicated clean B=1 inference latency benchmark using median-length test prompt."""
        sorted_keys = sorted(self.prompt_pre.keys(), key=lambda k: int(self.prompt_pre[k].shape[0]))
        med_key = sorted_keys[len(sorted_keys) // 2]
        mem = self.prompt_pre[med_key].unsqueeze(0)  # (1, T_med, 32, 384)
        mask = torch.zeros((1, mem.shape[1]), device=self.device, dtype=torch.bool)
        dummy_rgb = np.zeros((2, 128, 128, 3), dtype=np.uint8)
        z0 = torch.zeros((1, ACTION_HORIZON, ACTION_DIM_10D), device=self.device, dtype=torch.float32)
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        d_ms, p_ms, t_ms = [], [], []
        for it in range(n_warmup + n_iters):
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.monotonic()
            obs_flat = self.visual.encode_dual_camera_uint8(
                dummy_rgb, dummy_rgb, convention="opengl", batch_size=8, out_dtype=torch.float16
            )
            obs_16 = obs_flat.view(1, 2, 2, NUM_PATCHES_16X16, DINO_DIM).float()
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.monotonic()
            with amp_ctx:
                _ = self.policy.predict_action(
                    obs_16,
                    demo_pad_mask=mask,
                    precomputed_demo=mem,
                    init_noise=z0,
                    no_demo=False,
                    need_weights=False,
                )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.monotonic()
            if it >= n_warmup:
                d_ms.append((t1 - t0) * 1000.0)
                p_ms.append((t2 - t1) * 1000.0)
                t_ms.append((t2 - t0) * 1000.0)
        return {
            "med_demo_steps": int(mem.shape[1]),
            "med_demo_tokens": int(mem.shape[1] * mem.shape[2]),
            "b1_dinov2_median_ms": round(float(np.median(d_ms)), 3),
            "b1_policy_median_ms": round(float(np.median(p_ms)), 3),
            "b1_total_median_ms": round(float(np.median(t_ms)), 3),
        }

    def write_diagnostics(self) -> None:
        if self.diag_out_path is None or self._diag_requests == 0:
            return
        n_req = max(self._diag_requests, 1)
        n_bat = max(self._diag_batches, 1)
        peak_vram = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3), 2)
            if self.device.type == "cuda"
            else 0.0
        )
        data = {
            "benchmark": self.benchmark,
            "variant": self.variant,
            "demo_mode": self.demo_mode,
            "prompt_mode": self.prompt_mode,
            "checkpoint": str(self.checkpoint),
            "encoder_ckpt": str(self.encoder_ckpt) if self.encoder_ckpt else None,
            "cache_parity_max_diff": self.cache_parity_max_diff,
            "prompt_step_stats": self._prompt_step_stats,
            "b1_benchmark": self._b1_bench,
            "server_peak_vram_gib": peak_vram,
            "total_batches": self._diag_batches,
            "total_requests": self._diag_requests,
            "mean_batch_size": round(n_req / n_bat, 2),
            "mean_max_w": round(self._diag_max_w_sum / n_req, 5),
            "mean_chunk_max_w": round(self._diag_chunk_max_w_sum / n_req, 5),
            "mean_sink_mass": round(self._diag_sink_mass_sum / n_req, 5),
            "avg_batch_dinov2_ms": round(self._diag_dinov2_ms_sum / n_bat, 3),
            "avg_batch_policy_ms": round(self._diag_policy_ms_sum / n_bat, 3),
            "avg_batch_total_ms": round(self._diag_total_ms_sum / n_bat, 3),
            "avg_per_req_total_ms": round(self._diag_total_ms_sum / n_req, 3),
            "b1_median_ms": round(float(np.median(self._diag_b1_latencies_ms)), 3)
            if self._diag_b1_latencies_ms
            else (self._b1_bench["b1_total_median_ms"] if self._b1_bench else None),
        }
        self.diag_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.diag_out_path.with_name(f".{self.diag_out_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.diag_out_path)

    @torch.inference_mode()
    def predict_batch(
        self,
        items: List[Tuple[int, int, int, int, np.ndarray]],
    ) -> List[Tuple[np.ndarray, float, float]]:
        t0 = time.monotonic()
        B = len(items)
        rgbs = np.stack([it[4] for it in items], axis=0)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))

        obs_flat = self.visual.encode_dual_camera_uint8(
            av, eh, convention="opengl", batch_size=max(64, 2 * B), out_dtype=torch.float16
        )
        obs_16x16 = obs_flat.view(B, 2, 2, NUM_PATCHES_16X16, DINO_DIM).float()
        t1 = time.monotonic()

        mems = [self.prompt_pre[(it[0], it[1])] for it in items]
        lens = [int(m.shape[0]) for m in mems]
        T_max = max(lens)
        K = self.policy.latent_slots
        D_r = self.policy.reader_dim
        pre_pad = torch.zeros((B, T_max, K, D_r), device=self.device, dtype=torch.float32)
        demo_pad_mask = torch.ones((B, T_max), device=self.device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            pre_pad[i, :ml] = m
            demo_pad_mask[i, :ml] = False

        init_noise = torch.empty((B, ACTION_HORIZON, ACTION_DIM_10D), dtype=torch.float32)
        for i, it in enumerate(items):
            seed_i = (int(it[2]) & 0xFFFFFFFF) if self.benchmark == "combination" else int(it[2])
            g = torch.Generator(device="cpu").manual_seed(seed_i)
            init_noise[i] = torch.randn((ACTION_HORIZON, ACTION_DIM_10D), generator=g)
        init_noise = init_noise.to(self.device)

        is_no_demo = (self.prompt_mode == "no_demo") or all(it[3] == -2 for it in items)
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            out = self.policy.predict_action(
                obs_16x16,
                demo_pad_mask=demo_pad_mask,
                precomputed_demo=pre_pad,
                init_noise=init_noise,
                no_demo=is_no_demo,
                need_weights=True,
            )

        act_7d = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON).cpu().numpy()
        w_np = out["weights"].float().cpu().numpy()
        cw_np = out["chunk_weights"].float().cpu().numpy()
        sm_np = out["sink_mass"].float().cpu().numpy()
        t2 = time.monotonic()

        dinov2_ms = (t1 - t0) * 1000.0
        policy_ms = (t2 - t1) * 1000.0
        total_ms = (t2 - t0) * 1000.0

        results: List[Tuple[np.ndarray, float, float]] = []
        max_w_batch = 0.0
        c_max_w_batch = 0.0
        for i in range(B):
            if is_no_demo:
                arg_slot, max_w, c_max_w = -1.0, 0.0, 0.0
            else:
                ml = lens[i]
                wi = w_np[i, :ml]
                arg_slot = float(np.argmax(wi))
                max_w = float(np.max(wi))
                c_max_w = float(np.max(cw_np[i]))
            max_w_batch += max_w
            c_max_w_batch += c_max_w
            results.append((np.ascontiguousarray(act_7d[i], dtype=np.float32), arg_slot, max_w))

        self._diag_batches += 1
        self._diag_requests += B
        self._diag_max_w_sum += max_w_batch
        self._diag_chunk_max_w_sum += c_max_w_batch
        self._diag_sink_mass_sum += float(sm_np.sum())
        self._diag_dinov2_ms_sum += dinov2_ms
        self._diag_policy_ms_sum += policy_ms
        self._diag_total_ms_sum += total_ms
        if B == 1 and len(self._diag_b1_latencies_ms) < 500:
            self._diag_b1_latencies_ms.append(total_ms)
        if self._diag_batches % 50 == 0:
            self.write_diagnostics()

        return results


def run_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root) / proto
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        print(f"[D5Eval] Skipping completed {args.variant}/{args.benchmark}/{proto}", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d5_{args.variant}_{args.benchmark}_{proto}_{os.getpid()}.sock")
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
        "--socket",
        str(sock_path),
        "--prompt-mode",
        proto,
        "--max-batch",
        str(args.max_batch),
        "--diag-out",
        str(diag_path),
    ]
    if proto == "default":
        srv_cmd.append("--run-b1-bench")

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
                    f"D5 server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D5 server timed out creating socket {sock_path}")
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
            nq = (
                args.n_queries
                if args.n_queries is not None
                else (50 if proto in ("default", "shifted") else 20)
            )
            eval_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                "-m",
                "e30.eval_combination_cl",
                "--role",
                "client",
                "--cell",
                args.variant,
                "--seed",
                str(args.seed),
                "--checkpoint",
                str(args.checkpoint),
                "--socket",
                str(sock_path),
                "--prompt-mode",
                proto,
                "--output",
                str(out_dir),
                "--workers",
                str(args.workers),
                "--shard-size",
                str(args.shard_size),
                "--n-queries",
                str(nq),
                "--seed-base",
                str(args.seed_base),
                "--egl-id",
                str(args.egl_id),
            ]
        else:
            nq = (
                args.n_queries
                if args.n_queries is not None
                else (20 if proto == "no_demo" else 50)
            )
            eval_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                "-m",
                "e21.eval_closed_loop",
                "--arch-key",
                f"D5_Asym16x16_{args.variant}",
                "--model-key",
                args.variant,
                "--seed",
                str(args.seed),
                "--checkpoint",
                str(args.checkpoint),
                "--socket",
                str(sock_path),
                "--prompt-mode",
                proto,
                "--output",
                str(out_dir),
                "--workers",
                str(args.workers),
                "--shard-size",
                str(args.shard_size),
                "--n-queries",
                str(nq),
                "--seed-base",
                str(args.seed_base),
                "--egl-id",
                str(args.egl_id),
            ]
        subprocess.run(eval_cmd, cwd=str(EXP_ROOT), env=eval_env, check=True)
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
    ensure_dirs()
    p = argparse.ArgumentParser(description="D5 Closed-Loop Evaluation (N=1,000 + CF + NoDemo)")
    p.add_argument("--role", choices=("eval", "server"), default="eval")
    p.add_argument("--variant", type=str, required=True, choices=tuple(VARIANT_SPECS.keys()))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"])
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--seed-base", type=int, default=None)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--run-b1-bench", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--diag-out", type=Path, default=None)
    args = p.parse_args()

    if args.checkpoint is None:
        args.checkpoint = variant_policy_dir(args.variant, args.benchmark, args.seed) / "best.pt"
    if args.eval_root is None:
        args.eval_root = variant_eval_dir(args.variant, args.benchmark, args.seed)
    if args.seed_base is None:
        args.seed_base = 2000 if args.benchmark == "combination" else 1000

    if args.role == "server":
        assert args.socket is not None
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        engine = D5AsymmetricBatchedEngine(
            benchmark=args.benchmark,
            variant=args.variant,
            checkpoint=args.checkpoint,
            prompt_mode=args.prompt_mode,
            device=device,
            diag_out_path=args.diag_out,
            run_b1_bench=bool(args.run_b1_bench),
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
        for proto in args.protocols:
            print(f"=== [D5Eval:{args.variant}/{args.benchmark}] -> {proto} (EGL={args.egl_id}) ===", flush=True)
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
