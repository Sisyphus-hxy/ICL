#!/usr/bin/env python3
"""Step 3: D0 Batched GPU Policy Server (Online DINOv2) & Official MuJoCo Closed-Loop Evaluator.

Uses the strictly unmodified official MuJoCo evaluation harnesses:
  - Combination: `python -m e30.eval_combination_cl --seed-base 2000`
  - Goal Chain : `python -m e21.eval_closed_loop --seed-base 1000`

Logs exact `mean_max_w` (excluding attention sinks), `sink_mass`, and online per-step
inference latency (`dinov2_ms`, `policy_ms`, `total_ms`) into `server_diagnostics.json`.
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

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer, extract_exec_actions
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e5.policy_server import CHAIN_HDF5_DIR
from e7.policy_server import SHIFT_OFFSET as CHAIN_SHIFT_OFFSET
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON, TRAIN_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import COMBO_HDF5_DIR, SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    D0_OUTPUT_DIR,
    DEFAULT_EGL_ID,
    DEFAULT_SEED,
    DINOV2_CACHE_DIR,
    EXEC_HORIZON,
    MODEL_DIM,
    NUM_SLOTS,
    TEMPORAL_STRIDE,
)
from exp_d.d0.bpp_dinov2_policy import D0BPPDINOv2Policy
from exp_d.d0.data_bank import DINOv2ShardIndex
from exp_d.d0.online_dinov2 import OnlineDINOv2RegEncoder


def load_d0_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[D0BPPDINOv2Policy, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    an_sd = pl["action_normalizer"]
    norm = ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"])
    policy = D0BPPDINOv2Policy(
        action_normalizer=norm,
        freeze_chunk_encoder=bool(cfg.get("freeze_chunk_encoder", False)),
        dropout=float(cfg.get("dropout", 0.1)),
    )
    policy.load_state_dict(pl["policy_state_dict"], strict=True)
    policy.eval()
    return policy.to(torch.device(device)), pl


class D0BatchedEngine:
    """Pre-encodes test prompt demos with `ChunkEncoder` and serves live MuJoCo rollouts with OnlineDINOv2."""

    def __init__(
        self,
        *,
        benchmark: str,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        cache_dir: Path = DINOV2_CACHE_DIR,
        diag_out_path: Optional[Path] = None,
        use_bf16: bool = True,
    ):
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        self.benchmark = benchmark
        self.checkpoint = Path(checkpoint)
        self.prompt_mode = prompt_mode
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.diag_out_path = Path(diag_out_path) if diag_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks() if benchmark == "combination" else get_chain_tasks()
        self.visual = OnlineDINOv2RegEncoder(device=device)
        self.policy, self.payload = load_d0_policy_from_ckpt(self.checkpoint, device=device)

        self.prompt_p_mem: Dict[Tuple[int, int], torch.Tensor] = {}
        self._preencode_all_prompts()

        # Live server diagnostics (written on flush/exit for sink_mass & latency reporting)
        self._diag_batches = 0
        self._diag_requests = 0
        self._diag_max_w_sum = 0.0
        self._diag_sink_mass_sum = 0.0
        self._diag_dinov2_ms_sum = 0.0
        self._diag_policy_ms_sum = 0.0
        self._diag_total_ms_sum = 0.0
        self._diag_b1_latencies_ms: List[float] = []

        lens = [int(v.shape[0]) for v in self.prompt_p_mem.values()]
        print(
            f"[D0Server:{benchmark}] Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_p_mem)} (M={min(lens)}..{max(lens)}) "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_s4_patches_to_p_mem(self, s4_patches: torch.Tensor) -> torch.Tensor:
        """Convert `(L_s4, 2, 256, 768)` FP16/BF16 patches -> `(M, 8, 384)` float32 chunk latents on GPU."""
        ln = int(s4_patches.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long
        )[None, :]
        fpad = (base >= ln).to(self.device)
        safe = base.clamp_max(ln - 1)
        chunks = s4_patches[safe].to(device=self.device, non_blocking=True)  # (M, 4, 2, 256, 768)
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            p_mem = self.policy.chunk_encoder(chunks, fpad, use_checkpoint=False)  # (M, 8, 384)
        return p_mem.float().contiguous()

    @torch.inference_mode()
    def _preencode_all_prompts(self) -> None:
        # Build fast lookup into completed DINOv2 test shards when available
        shard_index = DINOv2ShardIndex(cache_dir=self.cache_dir)
        test_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for eid, rec in shard_index.shard_records.items():
            if rec["benchmark"] == self.benchmark and rec["split"] == "test":
                t_name = str(rec["task"]).split("/")[-1]
                test_lookup[(t_name, str(rec["demo_key"]))] = rec

        mm_cache: Dict[str, np.ndarray] = {}
        n_tasks = len(self.tasks)
        shift_off = COMBO_SHIFT_OFFSET if self.benchmark == "combination" else CHAIN_SHIFT_OFFSET
        hdf5_dir = COMBO_HDF5_DIR if self.benchmark == "combination" else CHAIN_HDF5_DIR

        # Gather all (ti, slot, src_task, dk) pairs first and read shard-backed demos sorted by (shard_file, offset)
        cached_jobs: List[Tuple[int, int, Dict[str, Any]]] = []
        hdf5_jobs: List[Tuple[int, int, str, str]] = []
        for ti, task in enumerate(self.tasks):
            src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
            src_task = self.tasks[src_ti]
            for slot in range(DEFAULT_PROMPT_SLOTS):
                di = slot + shift_off if self.prompt_mode == "shifted" else slot
                dk = f"demo_{di}"
                key = (src_task, dk)
                if key in test_lookup:
                    cached_jobs.append((ti, slot, test_lookup[key]))
                else:
                    hdf5_jobs.append((ti, slot, src_task, dk))

        cached_jobs.sort(key=lambda x: (x[2]["shard_file"], int(x[2]["offset"])))
        for ti, slot, rec in cached_jobs:
            sf = rec["shard_file"]
            if sf not in mm_cache:
                mm_cache[sf] = np.load(self.cache_dir / sf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm_cache[sf][off : off + ln], dtype=np.float16, copy=True)
            self.prompt_p_mem[(ti, slot)] = self._encode_s4_patches_to_p_mem(torch.from_numpy(arr))
        mm_cache.clear()

        if hdf5_jobs:
            h5_cache: Dict[str, Any] = {}
            try:
                for ti, slot, src_task, dk in hdf5_jobs:
                    if src_task not in h5_cache:
                        h5_cache[src_task] = h5py.File(hdf5_dir / f"{src_task}_demo.hdf5", "r")
                    h5_f = h5_cache[src_task]
                    conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                    d = h5_f[f"data/{dk}"]
                    av = np.ascontiguousarray(d["obs/agentview_rgb"][::TEMPORAL_STRIDE])
                    eh = np.ascontiguousarray(d["obs/eye_in_hand_rgb"][::TEMPORAL_STRIDE])
                    s4_patches = self.visual.encode_dual_camera_uint8(
                        av, eh, convention=conv, batch_size=128, out_dtype=torch.float16
                    ).cpu()
                    self.prompt_p_mem[(ti, slot)] = self._encode_s4_patches_to_p_mem(s4_patches)
            finally:
                for f in h5_cache.values():
                    f.close()

    def write_diagnostics(self) -> None:
        if self.diag_out_path is None or self._diag_requests == 0:
            return
        n_req = max(self._diag_requests, 1)
        n_bat = max(self._diag_batches, 1)
        data = {
            "benchmark": self.benchmark,
            "prompt_mode": self.prompt_mode,
            "checkpoint": str(self.checkpoint),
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
        # items[i][4]: (2, 2, 128, 128, 3) uint8 -> [prev, cur] x [agentview, eye_in_hand]
        rgbs = np.stack([it[4] for it in items], axis=0)  # (B, 2, 2, 128, 128, 3)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))

        obs_flat = self.visual.encode_dual_camera_uint8(
            av, eh, convention="opengl", batch_size=max(64, 2 * B), out_dtype=torch.float16
        )  # (2B, 2, 256, 768)
        obs_patches = obs_flat.view(B, 2, 2, 256, 768)
        t1 = time.monotonic()

        mems = [self.prompt_p_mem[(it[0], it[1])] for it in items]
        lens = [int(m.shape[0]) for m in mems]
        M_max = max(lens)
        p_mem_pad = torch.zeros((B, M_max, NUM_SLOTS, MODEL_DIM), device=self.device, dtype=torch.float32)
        chunk_pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            p_mem_pad[i, :ml] = m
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
                obs_patches,
                p_mem=p_mem_pad,
                chunk_pad_mask=chunk_pad_mask,
                init_noise=init_noise,
                no_demo=is_no_demo,
                need_weights=True,
            )

        act_7d = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON).cpu().numpy()
        w_np = out["chunk_weights"].float().cpu().numpy()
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
    if (out_dir / "test_summary.json").is_file() and (out_dir / "server_diagnostics.json").is_file() and not args.overwrite:
        print(f"[D0Eval] Skipping completed {args.arm}/{args.benchmark}/{proto}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d0_{args.arm}_{args.benchmark}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        str(TRAIN_PYTHON), "-u", str(Path(__file__).resolve()),
        "--role", "server",
        "--benchmark", args.benchmark,
        "--arm", args.arm,
        "--checkpoint", str(args.checkpoint),
        "--socket", str(sock_path),
        "--prompt-mode", proto,
        "--max-batch", str(args.max_batch),
        "--diag-out", str(diag_path),
    ]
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
                    f"D0 server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 900:
                raise TimeoutError(f"D0 server timed out creating socket {sock_path}")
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
                "--role", "client",
                "--cell", args.arm,
                "--seed", str(args.seed),
                "--checkpoint", str(args.checkpoint),
                "--socket", str(sock_path),
                "--prompt-mode", proto,
                "--output", str(out_dir),
                "--workers", str(args.workers),
                "--shard-size", str(args.shard_size),
                "--n-queries", str(nq),
                "--seed-base", "2000",
                "--egl-id", str(args.egl_id),
            ]
        else:
            nq = args.n_queries if args.n_queries is not None else (20 if proto == "no_demo" else 50)
            eval_cmd = [
                str(LIBERO_PYTHON), "-u", "-m", "e21.eval_closed_loop",
                "--arch-key", "D0_DINOv2_BPP",
                "--model-key", args.arm,
                "--seed", str(args.seed),
                "--checkpoint", str(args.checkpoint),
                "--socket", str(sock_path),
                "--prompt-mode", proto,
                "--output", str(out_dir),
                "--workers", str(args.workers),
                "--shard-size", str(args.shard_size),
                "--n-queries", str(nq),
                "--seed-base", "1000",
                "--egl-id", str(args.egl_id),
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
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--arm", type=str, required=True, choices=("d0_bpp_e2e_s5", "d0_bpp_singlevid_s5", "d0_bpp_singlevid_v2_s5"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--protocols", nargs="+", default=["default", "shifted", "counterfactual", "no_demo"])
    p.add_argument("--egl-id", type=int, default=DEFAULT_EGL_ID)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D0BatchedEngine(
            benchmark=args.benchmark,
            checkpoint=args.checkpoint,
            prompt_mode=args.prompt_mode,
            device=dev,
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
        eval_root = args.eval_root or (D0_OUTPUT_DIR / "eval" / args.arm / args.benchmark / f"seed{args.seed}")
        args.eval_root = eval_root
        for proto in args.protocols:
            print(f"=== [D0Eval:{args.benchmark}] {args.arm} -> {proto} ===", flush=True)
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
