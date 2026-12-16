#!/usr/bin/env python3
"""Closed-Loop Batched Policy Server & Official MuJoCo Evaluator for Stage 1 (`D1`) Arms.

Loads frozen `ParityAnchorPromptPooler4x4` from `encoder_ema.pt` (zero auxiliary heads!) and the
locked Stage 0 `FixedSlimSpatialBPPPolicy(..., frozen_demo_encoder=True)` from `best.pt`.
Pre-encodes test prompt demos directly from `caches/dinov2_reg_b14_s4_p4x4_liberogen` through
frozen `ParityAnchorPromptPooler4x4` -> `policy.project_demo_tokens(...)` (verifying parity
against `chunk_cache_4x768.pt`), and runs the exact unmodified official harnesses:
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
from e29 import LIBERO_PYTHON, TRAIN_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d0_2_fix.eval_cl import load_fixed_slim4x4_policy_from_ckpt
from exp_d.d0_2_fix.policy import OnlineDINOv2P4x4Encoder
from exp_d.d1_4x4_parity import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    ARM1_NAME,
    ARM2_NAME,
    D1_OUTPUT_DIR,
    DEFAULT_SEED,
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    NUM_PATCHES_4X4,
    PARITY_HALF_DIM,
    POOLER_HEADS,
)
from exp_d.d1_4x4_parity.parity_encoder import ParityAnchorPromptPooler4x4


def load_frozen_parity_encoder(
    encoder_ckpt: Path | str,
    device: torch.device | str = "cuda",
) -> ParityAnchorPromptPooler4x4:
    pl = torch.load(Path(encoder_ckpt), map_location="cpu", weights_only=False)
    enc = ParityAnchorPromptPooler4x4(
        embed_dim=DINO_DIM,
        half_dim=PARITY_HALF_DIM,
        num_heads=POOLER_HEADS,
        mlp_ratio=4.0,
        latent_len=DEMO_LATENT_SLOTS,
    )
    enc.load_state_dict(pl["encoder_state_dict"], strict=True)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.to(torch.device(device)).eval()


class D1FrozenParityBatchedEngine:
    """Pre-encodes test prompt demos with frozen `ParityAnchorPromptPooler4x4` and serves MuJoCo rollouts."""

    def __init__(
        self,
        *,
        benchmark: str,
        checkpoint: Path,
        encoder_ckpt: Path,
        prompt_mode: str,
        device: torch.device,
        chunk_cache_path: Optional[Path] = None,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        diag_out_path: Optional[Path] = None,
        use_bf16: bool = True,
    ):
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        self.benchmark = benchmark
        self.checkpoint = Path(checkpoint)
        self.encoder_ckpt = Path(encoder_ckpt)
        self.prompt_mode = prompt_mode
        self.device = device
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.diag_out_path = Path(diag_out_path) if diag_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks() if benchmark == "combination" else get_chain_tasks()
        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        self.parity_encoder = load_frozen_parity_encoder(self.encoder_ckpt, device=device)
        self.policy, self.payload = load_fixed_slim4x4_policy_from_ckpt(self.checkpoint, device=device)
        assert self.policy.frozen_demo_encoder, "Expected frozen_demo_encoder=True policy checkpoint for D1!"
        self.arm_name = str(self.payload.get("config", {}).get("arm_name", "d1_parity"))

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.cache_parity_max_diff: Optional[float] = None
        self._preencode_all_prompts(chunk_cache_path=chunk_cache_path)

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
            f"[D1Server:{self.arm_name}/{benchmark}] Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_pre)} (M={min(lens)}..{max(lens)}, d={self.policy.reader_dim}) "
            f"cache_parity_max_diff={self.cache_parity_max_diff} dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _preencode_all_prompts(self, chunk_cache_path: Optional[Path] = None) -> None:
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
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
            p_m_768 = self.parity_encoder.encode_s4_episode_to_chunks(
                torch.from_numpy(arr), use_bf16=False
            )  # (M, 4, 768) float32 on GPU

            if cache_latents is not None and cache_spans is not None and checked_cache < 10:
                gid = int(rec["ep_id"])
                c_off, c_ln = cache_spans[gid]
                cached_pm = cache_latents[c_off : c_off + c_ln].float().to(self.device)
                d = float((p_m_768.half().float() - cached_pm).abs().max().item())
                max_diff = max(max_diff, d)
                assert d < 1e-2, f"Online vs cached D1 parity mismatch on gid={gid}: {d}"
                checked_cache += 1

            with amp_ctx:
                m_d = self.policy.project_demo_tokens(p_m_768.unsqueeze(0), chunk_pad_mask=None)
            self.prompt_pre[(ti, slot)] = m_d.squeeze(0).float().contiguous()
        mm_cache.clear()
        if checked_cache > 0:
            self.cache_parity_max_diff = round(max_diff, 6)

    def write_diagnostics(self) -> None:
        if self.diag_out_path is None or self._diag_requests == 0:
            return
        n_req = max(self._diag_requests, 1)
        n_bat = max(self._diag_batches, 1)
        data = {
            "benchmark": self.benchmark,
            "variant": self.arm_name,
            "prompt_mode": self.prompt_mode,
            "checkpoint": str(self.checkpoint),
            "encoder_ckpt": str(self.encoder_ckpt),
            "cache_parity_max_diff": self.cache_parity_max_diff,
            "total_batches": self._diag_batches,
            "total_requests": self._diag_requests,
            "mean_batch_size": round(n_req / n_bat, 2),
            "mean_max_w": round(self._diag_max_w_sum / n_req, 5),
            "mean_sink_mass": round(self._diag_sink_mass_sum / n_req, 5),
            "avg_batch_dinov2_ms": round(self._diag_dinov2_ms_sum / n_bat, 3),
            "avg_batch_policy_ms": round(self._diag_policy_ms_sum / n_bat, 3),
            "avg_batch_total_ms": round(self._diag_total_ms_sum / n_bat, 3),
            "avg_per_req_total_ms": round(self._diag_total_ms_sum / n_req, 3),
            "b1_median_ms": round(float(np.median(self._diag_b1_latencies_ms)), 3)
            if self._diag_b1_latencies_ms
            else None,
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
        obs_4x4 = obs_flat.view(B, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()
        t1 = time.monotonic()

        mems = [self.prompt_pre[(it[0], it[1])] for it in items]
        lens = [int(m.shape[0]) for m in mems]
        M_max = max(lens)
        K = self.policy.latent_slots
        D_r = self.policy.reader_dim
        pre_pad = torch.zeros((B, M_max, K, D_r), device=self.device, dtype=torch.float32)
        chunk_pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            pre_pad[i, :ml] = m
            chunk_pad_mask[i, :ml] = False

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
                obs_4x4,
                chunk_pad_mask=chunk_pad_mask,
                precomputed_demo=pre_pad,
                init_noise=init_noise,
                no_demo=is_no_demo,
                need_weights=True,
            )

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
        print(f"[D1Eval] Skipping completed {args.arm_name}/{args.benchmark}/{proto}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d1_{args.arm_name}_{args.benchmark}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        str(TRAIN_PYTHON),
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
        "--arm",
        args.arm,
        "--benchmark",
        args.benchmark,
        "--checkpoint",
        str(args.checkpoint),
        "--encoder-ckpt",
        str(args.encoder_ckpt),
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
                    f"D1 server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D1 server timed out creating socket {sock_path}")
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
                args.arm_name,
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
                "2000",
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
                f"D1_FrozenParity_{args.arm_name}",
                "--model-key",
                args.arm_name,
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
                "1000",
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
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("eval", "server"))
    p.add_argument("--arm", type=str, required=True, choices=("single", "cross"))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--chunk-cache", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument(
        "--protocols",
        nargs="+",
        default=["default", "shifted", "counterfactual", "no_demo"],
    )
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    arm_name = ARM2_NAME if args.arm == "cross" else ARM1_NAME
    args.arm_name = arm_name
    pre_dir = D1_OUTPUT_DIR / "pretrain" / arm_name / f"seed{args.seed}"
    pol_dir = D1_OUTPUT_DIR / "policies" / arm_name / args.benchmark / f"seed{args.seed}"

    if args.checkpoint is None:
        args.checkpoint = pol_dir / "best.pt"
    if args.encoder_ckpt is None:
        args.encoder_ckpt = pre_dir / "encoder_ema.pt"
    if args.chunk_cache is None and (pre_dir / "chunk_cache_4x768.pt").is_file():
        args.chunk_cache = pre_dir / "chunk_cache_4x768.pt"

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D1FrozenParityBatchedEngine(
            benchmark=args.benchmark,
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
        eval_root = args.eval_root or (
            D1_OUTPUT_DIR / "eval" / arm_name / args.benchmark / f"seed{args.seed}"
        )
        args.eval_root = eval_root
        for proto in args.protocols:
            print(
                f"=== [D1Eval:{arm_name}/{args.benchmark}] -> {proto} (EGL={args.egl_id}) ===",
                flush=True,
            )
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
