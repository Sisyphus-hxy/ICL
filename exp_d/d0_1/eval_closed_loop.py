#!/usr/bin/env python3
"""Closed-Loop Batched GPU Policy Server (Online DINOv2-CLS) & Official MuJoCo Evaluator for D0_1.

Evaluates `E21Policy(arch_key="BPP_Scratch")` trained on DINOv2 CLS features using the strictly
unmodified official MuJoCo harnesses:
  - Combination: `e30.eval_combination_cl --role client --seed-base 2000`
                 Protocols: `default` (500), `shifted` (500), `counterfactual` (200) [NO `no_demo`]
  - Goal Chain : `e21.eval_closed_loop --seed-base 1000`
                 Protocols: `default` (500), `shifted` (500), `counterfactual` (500) [NO `no_demo`]

Pre-encodes test prompt demos at server startup directly from test HDF5s using ONLY anchor
frames `{max(0, s-1), s}` for `s = 0, 16, 32, ...` (~4s startup) with `OnlineDINOv2CLSEncoder`.
Logs `server_diagnostics.json` (mean_max_w, latency breakdown: dinov2_ms, policy_ms, total_ms).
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
from e21.policy import E21Policy, build_e21_policy
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON, TRAIN_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import COMBO_HDF5_DIR, SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0_1 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    BEHAVIOR_STRIDE,
    D01_OUTPUT_DIR,
    DEFAULT_SEED,
    EMBED_DIM,
    EXEC_HORIZON,
)
from exp_d.d0_1.online_dinov2_cls import OnlineDINOv2CLSEncoder


def load_d0_1_policy_from_ckpt(
    ckpt_path: Path | str,
    device: torch.device | str = "cuda",
) -> Tuple[E21Policy, Dict[str, Any]]:
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    arch_key = str(payload["arch_key"])
    assert arch_key == "BPP_Scratch", f"Expected BPP_Scratch, got {arch_key!r}"
    cfg = payload.get("config", {})
    an_sd = payload["action_normalizer"]
    action_normalizer = ActionNormalizer(scale=an_sd["scale"], offset=an_sd["offset"])
    policy = build_e21_policy(
        arch_key=arch_key,
        z_mean=payload["z_mean"],
        latent_std_s_c=float(payload["latent_std_s_c"]),
        action_normalizer=action_normalizer,
        lambda_align=0.0,
        dropout=float(cfg.get("dropout", 0.1)),
    )
    policy.reader.load_state_dict(payload["reader"], strict=True)
    if policy.visual_skip_cond is not None and payload.get("visual_skip_cond") is not None:
        policy.visual_skip_cond.load_state_dict(payload["visual_skip_cond"], strict=True)
    policy.action_decoder.load_state_dict(payload["action_decoder"], strict=True)
    policy.eval()
    return policy.to(torch.device(device)), payload


class D01BatchedEngine:
    """Pre-encodes test prompt demos with DINOv2-CLS + AnchorPromptPooler and serves live MuJoCo rollouts."""

    def __init__(
        self,
        *,
        benchmark: str,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        diag_out_path: Optional[Path] = None,
        use_bf16: bool = True,
    ):
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        self.benchmark = benchmark
        self.checkpoint = Path(checkpoint)
        self.prompt_mode = prompt_mode
        self.device = device
        self.diag_out_path = Path(diag_out_path) if diag_out_path else None
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

        t0 = time.monotonic()
        self.tasks = get_combo_test_tasks() if benchmark == "combination" else get_chain_tasks()
        self.visual = OnlineDINOv2CLSEncoder(device=device)
        self.policy, self.payload = load_d0_1_policy_from_ckpt(self.checkpoint, device=device)

        self.prompt_memories: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
        self._preencode_all_prompts()

        self._diag_batches = 0
        self._diag_requests = 0
        self._diag_max_w_sum = 0.0
        self._diag_dinov2_ms_sum = 0.0
        self._diag_policy_ms_sum = 0.0
        self._diag_total_ms_sum = 0.0
        self._diag_b1_latencies_ms: List[float] = []

        lens = [int(v["h_mem"].shape[0]) for v in self.prompt_memories.values()]
        print(
            f"[D0_1Server:{benchmark}] Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_memories)} (M={min(lens)}..{max(lens)}) "
            f"dev={device} startup={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    @torch.inference_mode()
    def _encode_demo_anchors_from_hdf5(self, d: h5py.Group, conv: str) -> Dict[str, torch.Tensor]:
        """Extract ONLY `[max(0, s-1), s]` anchor frames (`s=0,16,32,...`) -> `h_mem (M,4,768)` + `pre (M,768)`."""
        av_all = d["obs/agentview_rgb"][:]
        eh_all = d["obs/eye_in_hand_rgb"][:]
        T = int(len(av_all))
        anchor_steps = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int64)
        anchor_prev = np.maximum(anchor_steps - 1, 0)
        M = len(anchor_steps)

        # Deduplicate frame indices for fast encoding, then gather back to (M, 2)
        uniq_idx, inv = np.unique(np.concatenate([anchor_prev, anchor_steps]), return_inverse=True)
        cls_u = self.visual.encode_dual_camera_uint8(
            np.ascontiguousarray(av_all[uniq_idx]),
            np.ascontiguousarray(eh_all[uniq_idx]),
            convention=conv,
            batch_size=256,
            out_dtype=torch.float16,
        ).float()  # (U, 2, 768)

        prev_pos = torch.from_numpy(inv[:M]).to(self.device)
        cur_pos = torch.from_numpy(inv[M:]).to(self.device)
        h_mem = (
            torch.stack([cls_u[prev_pos], cls_u[cur_pos]], dim=1)
            .reshape(M, 4, EMBED_DIM)
            .contiguous()
        )
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            pre = self.policy.precompute_demo(h_mem.unsqueeze(0), None)
        return {
            "h_mem": h_mem,
            "pre": pre.squeeze(0).float().contiguous(),
        }

    @torch.inference_mode()
    def _preencode_all_prompts(self) -> None:
        n_tasks = len(self.tasks)
        shift_off = COMBO_SHIFT_OFFSET if self.benchmark == "combination" else CHAIN_SHIFT_OFFSET
        hdf5_dir = COMBO_HDF5_DIR if self.benchmark == "combination" else CHAIN_HDF5_DIR

        h5_cache: Dict[str, h5py.File] = {}
        try:
            for ti in range(n_tasks):
                src_ti = (ti + 1) % n_tasks if self.prompt_mode == "counterfactual" else ti
                src_task = self.tasks[src_ti]
                if src_task not in h5_cache:
                    h5_cache[src_task] = h5py.File(hdf5_dir / f"{src_task}_demo.hdf5", "r")
                h5_f = h5_cache[src_task]
                conv = str(h5_f["data"].attrs.get("macros_image_convention", "opengl"))
                for slot in range(DEFAULT_PROMPT_SLOTS):
                    di = slot + shift_off if self.prompt_mode == "shifted" else slot
                    self.prompt_memories[(ti, slot)] = self._encode_demo_anchors_from_hdf5(
                        h5_f[f"data/demo_{di}"], conv
                    )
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
        rgbs = np.stack([it[4] for it in items], axis=0)
        av = np.ascontiguousarray(rgbs[:, :, 0].reshape(B * 2, 128, 128, 3))
        eh = np.ascontiguousarray(rgbs[:, :, 1].reshape(B * 2, 128, 128, 3))

        q_cls = self.visual.encode_dual_camera_uint8(
            av, eh, convention="opengl", batch_size=max(64, 2 * B), out_dtype=torch.float16
        )  # (2B, 2, 768)
        h_q = q_cls.view(B, 2, 2, EMBED_DIM).reshape(B, 4, EMBED_DIM).float()
        t1 = time.monotonic()

        mems = [self.prompt_memories[(it[0], it[1])] for it in items]
        lens = [int(m["h_mem"].shape[0]) for m in mems]
        M_max = max(lens)
        h_mem_pad = torch.zeros((B, M_max, 4, EMBED_DIM), device=self.device, dtype=torch.float32)
        pre_pad = torch.zeros((B, M_max, EMBED_DIM), device=self.device, dtype=torch.float32)
        pad_mask = torch.ones((B, M_max), device=self.device, dtype=torch.bool)
        for i, m in enumerate(mems):
            ml = lens[i]
            h_mem_pad[i, :ml] = m["h_mem"]
            pre_pad[i, :ml] = m["pre"]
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
            out = self.policy.predict_action(
                h_q,
                h_mem_pad,
                None,
                mem_pad_mask=pad_mask,
                init_noise=init_noise,
                no_demo=is_no_demo,
                precomputed_demo=pre_pad,
                need_weights=True,
            )

        act_7d = extract_exec_actions(out["action_10d"].float(), exec_horizon=EXEC_HORIZON).cpu().numpy()
        w_np = out["weights"].float().cpu().numpy()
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
        print(f"[D0_1Eval] Skipping completed {args.benchmark}/{proto}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d0_1_{args.benchmark}_{proto}_{os.getpid()}.sock")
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
                    f"D0_1 server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"D0_1 server timed out creating socket {sock_path}")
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
                str(LIBERO_PYTHON),
                "-u",
                "-m",
                "e30.eval_combination_cl",
                "--role",
                "client",
                "--cell",
                "d0_1_dinov2_cls_bpp_s5",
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
            nq = args.n_queries if args.n_queries is not None else (20 if proto == "no_demo" else 50)
            eval_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                "-m",
                "e21.eval_closed_loop",
                "--arch-key",
                "BPP_Scratch",
                "--model-key",
                "d0_1_dinov2_cls_bpp_s5",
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
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument(
        "--protocols",
        nargs="+",
        default=["default", "shifted", "counterfactual"],
    )
    p.add_argument("--egl-id", type=int, required=False, default=0)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        engine = D01BatchedEngine(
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
        eval_root = args.eval_root or (D01_OUTPUT_DIR / "eval" / args.benchmark / f"seed{args.seed}")
        args.eval_root = eval_root
        for proto in args.protocols:
            print(f"=== [D0_1Eval:{args.benchmark}] d0_1_dinov2_cls_bpp_s5 -> {proto} ===", flush=True)
            run_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
