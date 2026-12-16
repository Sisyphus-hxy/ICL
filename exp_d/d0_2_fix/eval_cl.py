#!/usr/bin/env python3
"""Closed-Loop Batched Policy Server & Official MuJoCo Evaluator for `d0_2_fix` (Combination & Chain).

Runs the exact unmodified official harnesses:
  - Combination: `e30.eval_combination_cl --role client --seed-base 2000`
                 Protocols: `default` (500), `shifted` (500), `counterfactual` (200), `no_demo` (200)
  - Goal Chain : `e21.eval_closed_loop --seed-base 1000`
                 Protocols: `default` (500), `shifted` (500), `counterfactual` (500), `no_demo` (200)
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

from e5.actions import ActionNormalizer, extract_exec_actions
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e7.policy_server import SHIFT_OFFSET as CHAIN_SHIFT_OFFSET
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON, TRAIN_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d0_2_fix import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHUNK_FRAMES_S4,
    COND_PROJ_DIM,
    D02_FIX_OUTPUT_DIR,
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_SEED,
    DEMO_LATENT_SLOTS,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    NUM_PATCHES_4X4,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DOWN_DIMS,
)
from exp_d.d0_2_fix.policy import FixedSlimSpatialBPPPolicy, OnlineDINOv2P4x4Encoder


def load_fixed_slim4x4_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[FixedSlimSpatialBPPPolicy, Dict[str, Any]]:
    pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = pl.get("config", {})
    an_sd = pl["action_normalizer"]
    norm = ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"])
    policy = FixedSlimSpatialBPPPolicy(
        action_normalizer=norm,
        latent_slots=int(cfg.get("latent_slots", DEMO_LATENT_SLOTS)),
        reader_dim=int(cfg.get("reader_dim", READER_DIM)),
        reader_heads=int(cfg.get("reader_heads", READER_HEADS)),
        reader_layers=int(cfg.get("reader_layers", READER_LAYERS)),
        cond_proj_dim=int(cfg.get("cond_proj_dim", COND_PROJ_DIM)),
        unet_down_dims=tuple(cfg.get("unet_down_dims", UNET_DOWN_DIMS)),
        dropout=float(cfg.get("dropout", 0.1)),
        use_query_in_norm=bool(cfg.get("use_query_in_norm", True)),
        use_demo_in_norm=bool(cfg.get("use_demo_in_norm", True)),
        demo_alpha_init=cfg.get("demo_alpha_init", DEFAULT_ALPHA_M_INIT),
        use_qk_rmsnorm=bool(cfg.get("use_qk_rmsnorm", True)),
        frozen_demo_encoder=bool(cfg.get("frozen_demo_encoder", False)),
        max_params_limit=None,
    )
    policy.load_state_dict(pl["policy_state_dict"], strict=True)
    policy.eval()
    return policy.to(torch.device(device)), pl


class D02FixBatchedEngine:
    """Pre-encodes `4x4` stride-4 test demos once onto GPU and serves live MuJoCo rollouts."""

    def __init__(
        self,
        *,
        benchmark: str,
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
        self.checkpoint = Path(checkpoint)
        self.prompt_mode = prompt_mode
        self.device = device
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.diag_out_path = Path(diag_out_path) if diag_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks() if benchmark == "combination" else get_chain_tasks()
        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        self.policy, self.payload = load_fixed_slim4x4_policy_from_ckpt(self.checkpoint, device=device)
        self.variant_name = str(self.payload.get("config", {}).get("experiment", "d0_2_fix_qknorm"))

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self._preencode_all_prompts()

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
            f"[{self.variant_name}Server:{benchmark}] Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_pre)} (M={min(lens)}..{max(lens)}, d={self.policy.reader_dim}) "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_s4_p4x4_demo(self, s4_feats: torch.Tensor) -> torch.Tensor:
        ln = int(s4_feats.shape[0])
        m = (ln + CHUNK_FRAMES_S4 - 1) // CHUNK_FRAMES_S4
        base = torch.arange(m, dtype=torch.long)[:, None] * CHUNK_FRAMES_S4 + torch.arange(
            CHUNK_FRAMES_S4, dtype=torch.long
        )[None, :]
        fpad = (base >= ln).to(self.device)
        safe = base.clamp_max(ln - 1)
        chunks = s4_feats[safe].to(device=self.device, dtype=torch.float32)
        chunks = chunks.masked_fill(fpad[:, :, None, None, None], 0.0)
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            m_d = self.policy.encode_demo(
                chunks.unsqueeze(0), demo_frame_pad=fpad.unsqueeze(0), chunk_pad_mask=None
            )
        return m_d.squeeze(0).float().contiguous()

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

        jobs.sort(key=lambda x: (x[2]["patches_file"], int(x[2]["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        for ti, slot, rec in jobs:
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
            self.prompt_pre[(ti, slot)] = self._encode_s4_p4x4_demo(torch.from_numpy(arr))
        mm_cache.clear()

    def write_diagnostics(self) -> None:
        if self.diag_out_path is None or self._diag_requests == 0:
            return
        n_req = max(self._diag_requests, 1)
        n_bat = max(self._diag_batches, 1)
        data = {
            "benchmark": self.benchmark,
            "variant": self.variant_name,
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
        print(f"[D0_2FixEval] Skipping completed {args.benchmark}/{proto}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d0_2_fix_{args.variant_tag}_{args.benchmark}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        str(TRAIN_PYTHON),
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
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
                    f"d0_2_fix server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"d0_2_fix server timed out creating socket {sock_path}")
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
                args.variant_tag,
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
                f"FixedSlimSpatialBPP_{args.variant_tag}",
                "--model-key",
                args.variant_tag,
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
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--variant-tag", type=str, default="d0_2_fix_qknorm")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, required=True)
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

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D02FixBatchedEngine(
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
        eval_root = args.eval_root or (
            D02_FIX_OUTPUT_DIR / "eval" / args.variant_tag / args.benchmark / f"seed{args.seed}"
        )
        args.eval_root = eval_root
        for proto in args.protocols:
            print(
                f"=== [{args.variant_tag}Eval:{args.benchmark}] -> {proto} (EGL={args.egl_id}) ===",
                flush=True,
            )
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
