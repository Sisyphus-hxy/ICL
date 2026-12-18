#!/usr/bin/env python3
"""D5.1 Section 2: Zero-Training `h_part` Amplitude Scaling Diagnosis on D5-CellReuse.

Uses the existing frozen D5-CellReuse Combination checkpoint (`exp_d/d5/outputs/policies/d5_cell_reuse/combination/seed42/best.pt`),
multiplies `h_part` (the visual skip half of `global_cond`) by `h_scale` (1.0 vs 0.65) strictly before
fusion with `z_part`, and runs fixed paired small-scale Combination closed-loop rollouts (`N=200`:
10 tasks x 10 layouts x {default, shifted}, `seed_base=2000`) plus offline Val-1024 diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from exp_d.d5.data_bank import D5AsymmetricS5Bank
from exp_d.d5.eval_cl import D5AsymmetricBatchedEngine
from exp_d.d5.policy import load_d5_policy_from_ckpt
from exp_d.d5.train_policy import evaluate_validation_d5

from exp_d.d5_1 import (
    D3_CELL_REUSE_CHUNK_CACHE,
    D5_CELL_REUSE_COMBO_CKPT,
    D51_DIAG_DIR,
    DEFAULT_SEED,
    ensure_dirs,
)


def patch_h_part_scale(policy: Any, h_scale: float) -> None:
    """Wrap `policy.visual_skip_cond.forward` to scale `h_part` by `h_scale` strictly before fusion."""
    vsc = policy.visual_skip_cond
    orig_forward = vsc.forward

    def scaled_forward(z_ref: torch.Tensor, h_q_raw: torch.Tensor) -> torch.Tensor:
        gc = orig_forward(z_ref, h_q_raw)
        if float(h_scale) == 1.0:
            return gc
        half = gc.shape[-1] // 2
        z_part = gc[..., :half]
        h_part = gc[..., half:] * float(h_scale)
        return torch.cat([z_part, h_part], dim=-1)

    vsc.forward = scaled_forward


class D5ScaledBatchedEngine(D5AsymmetricBatchedEngine):
    """Exact `D5AsymmetricBatchedEngine` with pre-fusion `h_part` scaling."""

    def __init__(self, *, h_scale: float = 1.0, **kwargs: Any):
        self.h_scale = float(h_scale)
        super().__init__(**kwargs)
        patch_h_part_scale(self.policy, self.h_scale)
        print(f"[D5.1 HScaleServer] Applied h_part scale={self.h_scale:.3f}", flush=True)


def _is_bib_task(task_name: str) -> bool:
    return "place_it_in_the_black_bowl" in task_name


def summarize_scale_dir(scale_dir: Path, h_scale: float) -> Dict[str, Any]:
    import csv

    rows_all: List[Dict[str, Any]] = []
    proto_sr: Dict[str, Any] = {}
    for proto in ("default", "shifted"):
        p_path = scale_dir / proto / "test_summary.json"
        if p_path.is_file():
            ts = json.loads(p_path.read_text())
            proto_sr[proto] = {
                "sr_pct": round(float(ts.get("success_rate", 0.0) * 100.0), 2),
                "n": int(ts.get("trials", 0)),
                "succ": int(ts.get("successes", 0)),
                "failure_types": ts.get("failure_types", {}),
            }
        csv_p = scale_dir / proto / "rollout_results.csv"
        if csv_p.is_file():
            with open(csv_p) as f:
                for r in csv.DictReader(f):
                    r["protocol"] = proto
                    r["success_bool"] = str(r.get("success", "")).lower() in ("1", "true")
                    rows_all.append(r)

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sub)
        succ = sum(1 for r in sub if r["success_bool"])
        ft = Counter(str(r.get("failure_type", "unknown")) for r in sub)
        wp = int(ft["grasped_wrong_place_or_drop"])
        wb = int(ft["wrong_bowl_grasped"])
        ng = int(ft["never_grasped_approach_fail"])
        grasped = n - ng
        return {
            "n": n,
            "succ": succ,
            "sr_pct": round(100.0 * succ / max(n, 1), 2),
            "grasped": grasped,
            "cond_sr_pct": round(100.0 * succ / max(grasped, 1), 2),
            "wp": wp,
            "wb": wb,
            "ng": ng,
        }

    bib = [r for r in rows_all if _is_bib_task(str(r.get("task", r.get("task_name", ""))))]
    nbib = [r for r in rows_all if not _is_bib_task(str(r.get("task", r.get("task_name", ""))))]
    return {
        "h_scale": h_scale,
        "protocols": proto_sr,
        "pooled": _agg(rows_all),
        "bowl_in_bowl": _agg(bib),
        "non_bowl_in_bowl": _agg(nbib),
        "_rows": rows_all,
    }


def run_offline_scale_diag(scales: List[float], device: torch.device) -> Dict[str, Any]:
    bank = D5AsymmetricS5Bank(
        benchmark="combination",
        demo_mode="chunk_32",
        chunk_cache_path=D3_CELL_REUSE_CHUNK_CACHE,
        device=device,
    )
    out: Dict[str, Any] = {}
    for sc in scales:
        policy, _ = load_d5_policy_from_ckpt(D5_CELL_REUSE_COMBO_CKPT, device=device)
        patch_h_part_scale(policy, sc)
        # Measure h_part / z_part std ratio
        z_stds, h_stds = [], []
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for bc in bank.iter_val_batches("cross_a", batch_size=64, max_samples=256):
                hq_raw, hq_r = policy.encode_query(bc["obs_16x16"])
                zr, _, _ = policy.read_demo(
                    hq_r, demo_pad_mask=bc["demo_pad_mask"], precomputed_demo_768=bc["precomputed_demo_768"]
                )
                gc = policy.visual_skip_cond(zr.to(dtype=hq_raw.dtype), hq_raw)
                z_stds.append(float(gc[:, :768].float().std().item()))
                h_stds.append(float(gc[:, 768:].float().std().item()))
        val = evaluate_validation_d5(policy, bank, batch_size=64, ddim_max_samples=1024)
        out[f"{sc:.2f}"] = {
            "h_scale": sc,
            "z_part_std": round(float(np.mean(z_stds)), 5),
            "h_part_std": round(float(np.mean(h_stds)), 5),
            "h_to_z_std_ratio": round(float(np.mean(h_stds) / max(np.mean(z_stds), 1e-8)), 5),
            "val_cross_mse10": round(float(val["ddim"]["cross"]["action10_mse"]), 5),
            "val_self_mse10": round(float(val["ddim"]["self"]["action10_mse"]), 5),
            "wrong_demo_ratio": round(float(val["wrong_demo_ratio"]), 4),
            "no_demo_ratio": round(float(val["no_demo_ratio"]), 4),
            "grip_sign_acc_pct": round(100.0 * float(val["ddim"]["cross"]["grip_sign_acc"]), 2),
        }
    return out


def run_protocol_scale_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    scale_tag = f"scale_{args.h_scale:.2f}"
    out_dir = Path(args.out_root) / scale_tag / proto
    if (out_dir / "test_summary.json").is_file() and not args.overwrite:
        print(f"[D5.1 HScale] Skipping completed {scale_tag}/{proto}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/d51_hscale_{scale_tag}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
        "--h-scale",
        str(args.h_scale),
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
                raise RuntimeError(f"HScale server exited early; check {srv_log}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"HScale server timed out creating {sock_path}")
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

        eval_cmd = [
            str(LIBERO_PYTHON),
            "-u",
            "-m",
            "e30.eval_combination_cl",
            "--role",
            "client",
            "--cell",
            f"d5_cell_reuse_hs{args.h_scale:.2f}",
            "--seed",
            str(DEFAULT_SEED),
            "--checkpoint",
            str(D5_CELL_REUSE_COMBO_CKPT),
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
            str(args.n_queries),
            "--seed-base",
            "2000",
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=("eval", "server", "offline", "summarize"), default="eval")
    p.add_argument("--h-scale", type=float, default=1.0)
    p.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.65])
    p.add_argument("--out-root", type=Path, default=D51_DIAG_DIR / "h_scale_diag")
    p.add_argument("--protocols", nargs="+", default=["default", "shifted"])
    p.add_argument("--n-queries", type=int, default=10)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=10)
    p.add_argument("--egl-id", type=int, default=4)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--diag-out", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        assert args.socket is not None
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        engine = D5ScaledBatchedEngine(
            h_scale=args.h_scale,
            benchmark="combination",
            variant="d5_cell_reuse",
            checkpoint=D5_CELL_REUSE_COMBO_CKPT,
            prompt_mode=args.prompt_mode,
            device=device,
            diag_out_path=args.diag_out,
            run_b1_bench=False,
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
    elif args.role == "offline":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        res = run_offline_scale_diag(args.scales, device)
        args.out_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(res, args.out_root / "offline_h_scale.json")
        print(json.dumps(res, indent=2))
    elif args.role == "summarize":
        summary: Dict[str, Any] = {"closed_loop": {}}
        off_p = args.out_root / "offline_h_scale.json"
        if off_p.is_file():
            summary["offline"] = json.loads(off_p.read_text())
        rows_by_scale: Dict[str, Dict[Tuple[str, str, str], str]] = {}
        for sc in args.scales:
            sdir = args.out_root / f"scale_{sc:.2f}"
            res = summarize_scale_dir(sdir, sc)
            rows = res.pop("_rows", [])
            rows_by_scale[f"{sc:.2f}"] = {
                (r["protocol"], str(r.get("task", r.get("task_name", ""))), str(r.get("layout", r.get("query_idx", "")))): str(
                    r.get("failure_type", "unknown")
                )
                for r in rows
            }
            summary["closed_loop"][f"{sc:.2f}"] = res
        if "1.00" in rows_by_scale and "0.65" in rows_by_scale:
            m1, m2 = rows_by_scale["1.00"], rows_by_scale["0.65"]
            keys = sorted(set(m1.keys()) & set(m2.keys()))
            trans = Counter((m1[k], m2[k]) for k in keys)
            summary["paired_transitions_1.00_to_0.65"] = {
                f"{a} -> {b}": int(c) for (a, b), c in trans.most_common()
            }
        atomic_write_json(summary, args.out_root / "h_scale_summary.json")
        print(json.dumps(summary, indent=2))
    else:
        for proto in args.protocols:
            print(f"=== [D5.1 HScale] scale={args.h_scale:.2f} proto={proto} (n_q={args.n_queries}) ===", flush=True)
            run_protocol_scale_eval(args, proto)


if __name__ == "__main__":
    main()
