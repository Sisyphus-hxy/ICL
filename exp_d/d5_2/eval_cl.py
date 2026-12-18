#!/usr/bin/env python3
"""Unified Closed-Loop Batched Policy Server & Official Evaluator for D5.2 (`exp_d/d5_2/eval_cl.py`).

Serves all 7 models (`base_q4`, `lam_base`, `d2_e38b`, `d3_cell_reuse`, `d43_unified`,
`d44_arm_a`, `d51_c`) on Combination (`N=1,000 + CF + NoDemo`) and Goal Chain (`N=1,000 + CF + NoDemo`)
with configurable `--exec-horizon {4, 8, 12}` and full latency / inference-frequency diagnostics.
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
from exp_d.d0_2_fix.policy import OnlineDINOv2P4x4Encoder
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d3.model import load_frozen_d3_encoder
from exp_d.d5_1.policy import OnlineDINOv2P16x16Encoder

from exp_d.d5_2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    DEFAULT_SEED,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    MODEL_SPECS,
    NUM_PATCHES_4X4,
    NUM_PATCHES_16X16,
    NUM_SPATIAL_TOKENS,
    ensure_dirs,
    eval_a_dir,
    eval_b_dir,
    policy_dir,
)
from exp_d.d5_2.policy import load_d52_policy_from_ckpt


class D52UnifiedBatchedEngine:
    """Unified online batched inference engine for all 7 D5.2 models."""

    def __init__(
        self,
        *,
        model_key: str,
        benchmark: str,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        exec_horizon: int = EXEC_HORIZON,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        diag_out_path: Optional[Path] = None,
        use_bf16: bool = True,
        run_b1_bench: bool = False,
    ):
        assert model_key in MODEL_SPECS, f"Unknown model_key={model_key!r}"
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        self.model_key = str(model_key)
        self.spec = MODEL_SPECS[model_key]
        self.policy_kind = self.spec["policy_kind"]
        self.benchmark = str(benchmark)
        self.checkpoint = Path(checkpoint)
        self.prompt_mode = str(prompt_mode)
        self.exec_horizon = int(exec_horizon)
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
        self.is_d51 = (self.policy_kind == "d51_arm_c")
        self.visual = (
            OnlineDINOv2P16x16Encoder(device=device)
            if self.is_d51
            else OnlineDINOv2P4x4Encoder(device=device)
        )
        self.policy, self.payload = load_d52_policy_from_ckpt(model_key, self.checkpoint, device=device)

        self.behavior_encoder = None
        enc_kind = self.spec["encoder_kind"]
        if enc_kind == "d2":
            self.behavior_encoder = load_frozen_d2_encoder(self.spec["encoder_ckpt"], device=device)
        elif enc_kind == "d3":
            self.behavior_encoder, _ = load_frozen_d3_encoder(self.spec["encoder_ckpt"], device=device)
        elif enc_kind == "none":
            self.behavior_encoder = None
        else:
            raise ValueError(f"Unknown encoder_kind={enc_kind!r}")

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.cache_parity_max_diff: Optional[float] = None
        self._preencode_all_prompts()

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
        self._diag_sink_mass_sum = 0.0
        self._diag_dinov2_ms_sum = 0.0
        self._diag_policy_ms_sum = 0.0
        self._diag_total_ms_sum = 0.0
        self._diag_b1_latencies_ms: List[float] = []

        lens = [int(v.shape[0]) for v in self.prompt_pre.values()]
        print(
            f"[D5.2 Server:{model_key}/{benchmark} H={self.exec_horizon}] "
            f"Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_pre)} (steps={min(lens)}..{max(lens)}) "
            f"cache_diff={self.cache_parity_max_diff} b1={self._b1_bench} "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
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

        cache_latents = None
        cache_spans = None
        chunk_cache_path = self.spec.get("chunk_cache")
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

        max_diff = 0.0
        checked_cache = 0
        for ti, slot, rec in jobs:
            gid = int(rec["ep_id"])
            if self.spec["demo_mode"] == "raw_s4":
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                p_m = torch.from_numpy(arr).reshape(ln, NUM_SPATIAL_TOKENS, DINO_DIM).float().to(self.device)
            elif cache_latents is not None and cache_spans is not None and gid in cache_spans:
                c_off, c_ln = cache_spans[gid]
                p_m = cache_latents[c_off : c_off + c_ln].float().to(self.device)
                if checked_cache < 5 and self.behavior_encoder is not None:
                    pf = rec["patches_file"]
                    if pf not in mm_cache:
                        mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                    off, ln = int(rec["offset"]), int(rec["length"])
                    arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                    p_m_online = self.behavior_encoder.encode_s4_episode_to_chunks(
                        torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                    )
                    md = float((p_m_online.half().float() - p_m).abs().mean().item())
                    max_diff = max(max_diff, md)
                    assert md < 0.10, f"Online vs cached parity mismatch gid={gid}: mean_abs={md}"
                    checked_cache += 1
            else:
                assert self.behavior_encoder is not None
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
                p_m = self.behavior_encoder.encode_s4_episode_to_chunks(
                    torch.from_numpy(arr), batch_chunks=128, use_bf16=True
                ).half().float()

            with amp_ctx:
                if self.is_d51:
                    pre_d = self.policy.project_demo_tokens(p_m.unsqueeze(0), demo_pad_mask=None).squeeze(0)
                else:
                    pre_d = self.policy.project_demo_tokens(p_m.unsqueeze(0), chunk_pad_mask=None).squeeze(0)
            self.prompt_pre[(ti, slot)] = pre_d.float().contiguous()

        mm_cache.clear()
        if checked_cache > 0:
            self.cache_parity_max_diff = round(max_diff, 6)

    @torch.inference_mode()
    def _benchmark_b1_latency(self, n_warmup: int = 5, n_iters: int = 20) -> Dict[str, float]:
        lens = sorted(int(v.shape[0]) for v in self.prompt_pre.values())
        med_len = lens[len(lens) // 2]
        sample_key = min(self.prompt_pre.keys(), key=lambda k: abs(int(self.prompt_pre[k].shape[0]) - med_len))
        m = self.prompt_pre[sample_key].unsqueeze(0)
        mask = torch.zeros((1, m.shape[1]), device=self.device, dtype=torch.bool)
        z0 = torch.zeros((1, ACTION_HORIZON, ACTION_DIM_10D), device=self.device, dtype=torch.float32)
        dummy_av = np.zeros((2, 128, 128, 3), dtype=np.uint8)
        dummy_eh = np.zeros((2, 128, 128, 3), dtype=np.uint8)
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        dino_ms, pol_ms, tot_ms = [], [], []
        for it in range(n_warmup + n_iters):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.monotonic()
            obs_flat = self.visual.encode_dual_camera_uint8(
                dummy_av, dummy_eh, convention="opengl", batch_size=64, out_dtype=torch.float16
            )
            if self.is_d51:
                obs = obs_flat.view(1, 2, 2, NUM_PATCHES_16X16, DINO_DIM).float()
            else:
                obs = obs_flat.view(1, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t1 = time.monotonic()
            with amp_ctx:
                if self.is_d51:
                    out = self.policy.predict_action(
                        obs,
                        demo_pad_mask=mask,
                        precomputed_demo=m,
                        init_noise=z0,
                        no_demo=False,
                        need_weights=True,
                    )
                else:
                    out = self.policy.predict_action(
                        obs,
                        chunk_pad_mask=mask,
                        precomputed_demo=m,
                        init_noise=z0,
                        no_demo=False,
                        need_weights=True,
                    )
            _ = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t2 = time.monotonic()
            if it >= n_warmup:
                dino_ms.append((t1 - t0) * 1000.0)
                pol_ms.append((t2 - t1) * 1000.0)
                tot_ms.append((t2 - t0) * 1000.0)
        return {
            "med_demo_steps": int(m.shape[1]),
            "b1_dinov2_ms": round(float(np.median(dino_ms)), 3),
            "b1_policy_ms": round(float(np.median(pol_ms)), 3),
            "b1_total_ms": round(float(np.median(tot_ms)), 3),
        }

    def write_diagnostics(self) -> None:
        if self.diag_out_path is None:
            return
        n_req = max(1, self._diag_requests)
        n_bat = max(1, self._diag_batches)
        data = {
            "model_key": self.model_key,
            "benchmark": self.benchmark,
            "prompt_mode": self.prompt_mode,
            "exec_horizon": self.exec_horizon,
            "checkpoint": str(self.checkpoint),
            "cache_parity_max_diff": self.cache_parity_max_diff,
            "b1_bench": self._b1_bench,
            "total_batches": self._diag_batches,
            "total_requests": self._diag_requests,
            "mean_batch_size": round(n_req / n_bat, 2),
            "mean_max_w": round(self._diag_max_w_sum / n_req, 5),
            "mean_sink_mass": round(self._diag_sink_mass_sum / n_req, 5),
            "avg_batch_dinov2_ms": round(self._diag_dinov2_ms_sum / n_bat, 3),
            "avg_batch_policy_ms": round(self._diag_policy_ms_sum / n_bat, 3),
            "avg_batch_total_ms": round(self._diag_total_ms_sum / n_bat, 3),
            "avg_per_req_total_ms": round(self._diag_total_ms_sum / n_req, 3),
            "total_gpu_inference_sec": round(self._diag_total_ms_sum / 1000.0, 2),
            "b1_median_ms": round(float(np.median(self._diag_b1_latencies_ms)), 3)
            if self._diag_b1_latencies_ms
            else None,
            "gpu_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu",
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
        if self.is_d51:
            obs = obs_flat.view(B, 2, 2, NUM_PATCHES_16X16, DINO_DIM).float()
        else:
            obs = obs_flat.view(B, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()
        t1 = time.monotonic()

        mems = [self.prompt_pre[(it[0], it[1])] for it in items]
        lens = [int(m.shape[0]) for m in mems]
        M_max = max(lens)
        K = self.policy.latent_slots
        D_r = self.policy.reader_dim
        pre_pad = torch.zeros((B, M_max, K, D_r), device=self.device, dtype=torch.float32)
        pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            pre_pad[i, :ml] = m
            pad_mask[i, :ml] = False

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
            if self.is_d51:
                out = self.policy.predict_action(
                    obs,
                    demo_pad_mask=pad_mask,
                    precomputed_demo=pre_pad,
                    init_noise=init_noise,
                    no_demo=is_no_demo,
                    need_weights=True,
                )
            else:
                out = self.policy.predict_action(
                    obs,
                    chunk_pad_mask=pad_mask,
                    precomputed_demo=pre_pad,
                    init_noise=init_noise,
                    no_demo=is_no_demo,
                    need_weights=True,
                )

        # Always send full 12-action wire payload for E21UnixServer compatibility;
        # eval_workers slices `chunk[:exec_horizon]`.
        act_7d = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON).cpu().numpy()
        w_np = out["weights"].float().cpu().numpy()
        sm_np = out["sink_mass"].float().cpu().numpy()
        t2 = time.monotonic()

        dinov2_ms = (t1 - t0) * 1000.0
        policy_ms = (t2 - t1) * 1000.0
        total_ms = (t2 - t0) * 1000.0

        results: List[Tuple[np.ndarray, float, float]] = []
        max_w_batch = 0.0
        for i in range(B):
            if is_no_demo:
                arg_slot, max_w = -1.0, 0.0
            else:
                ml = lens[i]
                wi = w_np[i, :ml]
                arg_slot = float(np.argmax(wi))
                max_w = float(np.max(wi))
            max_w_batch += max_w
            results.append((np.ascontiguousarray(act_7d[i], dtype=np.float32), arg_slot, max_w))

        self._diag_batches += 1
        self._diag_requests += B
        self._diag_max_w_sum += max_w_batch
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
        print(
            f"[D5.2 Eval] Skipping completed {args.model}/{args.benchmark} H={args.exec_horizon} [{proto}] ({out_dir})",
            flush=True,
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(
        f"/tmp/d52_{args.model}_{args.benchmark}_h{args.exec_horizon}_{proto}_{os.getpid()}.sock"
    )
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
        "--checkpoint",
        str(args.checkpoint),
        "--exec-horizon",
        str(args.exec_horizon),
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
    srv_env["MPLCONFIGDIR"] = f"/tmp/mpl_d52_g{args.egl_id}"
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
                    f"D5.2 server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D5.2 server timed out creating socket {sock_path}")
            time.sleep(0.25)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["PYOPENGL_PLATFORM"] = "egl"
        eval_env["MPLCONFIGDIR"] = f"/tmp/mpl_d52_g{args.egl_id}"
        eval_env["OMP_NUM_THREADS"] = "1"
        eval_env["OPENBLAS_NUM_THREADS"] = "1"
        eval_env["MKL_NUM_THREADS"] = "1"

        if args.n_queries is not None:
            nq = int(args.n_queries)
        elif args.benchmark == "combination":
            nq = 50 if proto in ("default", "shifted") else 20
        else:
            nq = 50 if proto in ("default", "shifted", "counterfactual") else 20

        seed_base = 2000 if args.benchmark == "combination" else 1000
        tag = f"d52_{args.exp_part}_{args.model}_h{args.exec_horizon}"
        workers_script = Path(__file__).resolve().parent / "eval_workers.py"
        eval_cmd = [
            str(LIBERO_PYTHON),
            "-u",
            str(workers_script),
            "--benchmark",
            args.benchmark,
            "--socket",
            str(sock_path),
            "--output",
            str(out_dir),
            "--prompt-mode",
            proto,
            "--exec-horizon",
            str(args.exec_horizon),
            "--tag",
            tag,
            "--checkpoint",
            str(args.checkpoint),
            "--seed",
            str(args.seed),
            "--n-queries",
            str(nq),
            "--workers",
            str(args.workers),
            "--shard-size",
            str(args.shard_size),
            "--seed-base",
            str(seed_base),
            "--egl-id",
            str(args.egl_id),
        ]
        subprocess.run(eval_cmd, cwd=str(REPO_ROOT), env=eval_env, check=True)
    finally:
        if srv_proc.poll() is None:
            srv_proc.send_signal(signal.SIGTERM)
            try:
                srv_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
                srv_proc.wait(timeout=5)
        if sock_path.exists():
            sock_path.unlink()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("server", "eval"))
    p.add_argument("--model", type=str, required=True, choices=tuple(MODEL_SPECS.keys()))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--exp-part", type=str, default="a", choices=("a", "b"))
    p.add_argument("--exec-horizon", type=int, default=EXEC_HORIZON)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"])
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--run-b1-bench", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    ensure_dirs()
    if args.checkpoint is None:
        sampling = "uniform" if args.exp_part == "a" else "event_balanced"
        args.checkpoint = policy_dir(args.model, args.benchmark, sampling, args.seed) / "best.pt"
    if args.eval_root is None:
        if args.exp_part == "a":
            args.eval_root = eval_a_dir(args.model, args.benchmark, args.exec_horizon, args.seed)
        else:
            args.eval_root = eval_b_dir(args.model, args.benchmark, args.seed)

    if args.role == "server":
        assert args.socket is not None
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        engine = D52UnifiedBatchedEngine(
            model_key=args.model,
            benchmark=args.benchmark,
            checkpoint=args.checkpoint,
            prompt_mode=args.prompt_mode,
            device=device,
            exec_horizon=args.exec_horizon,
            diag_out_path=args.diag_out,
            run_b1_bench=args.run_b1_bench,
        )
        server = E21UnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)

        def _handle_sig(_signum, _frame):
            engine.write_diagnostics()
            sys.exit(0)

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)
        try:
            server.serve_forever()
        finally:
            engine.write_diagnostics()
    else:
        assert args.checkpoint.is_file(), f"Missing checkpoint: {args.checkpoint}"
        for proto in args.protocols:
            print(
                f"=== [D5.2 Eval:{args.exp_part.upper()}] {args.model}/{args.benchmark} "
                f"H={args.exec_horizon} [{proto}] (egl={args.egl_id}, workers={args.workers}) ===",
                flush=True,
            )
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
