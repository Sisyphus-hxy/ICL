#!/usr/bin/env python3
"""E42 Test-Time Cross-Demo Behavioral Reuse (`TT-Reuse`) & Behavior-Guided Sampling Evaluator.

100% Dataset-Agnostic, Zero Extra Test Inputs, Zero Data Leakage:
  1. `TT-Reuse` (`--tt-reuse-alpha > 0`):
     Builds a frozen `fold == "train"` behavioral anchor bank `{(z_op_i, b_i)}` strictly from
     unlabeled training RGB videos (ZERO val/test videos, ZERO GT actions, ZERO task labels).
     Given the single official test RGB demo `D_test`, projects each anchor `b_mem[m]` onto its
     Top-K (`K=16`) `z_op` behavioral Reuse neighborhood in the training bank:
       `b_reuse[m] = sum_k softmax(cos(z_op(D_test, m), z_op_k) / tau) * b_train[k]`
       `b_mem[m] <- (1 - alpha) * b_mem[m] + alpha * b_reuse[m]`
     Literally applies the exact Cross-Demo Reuse operator at inference time!
  2. `Behavior-Guided Diffusion`:
     - `--behavior-cfg w > 1.0`: Classifier-Free Guidance on demo behavior `z_hat` vs `z_hat=0`:
       `eps = eps(0, h_q) + w * (eps(z_hat, h_q) - eps(0, h_q))`
       Cancels training-set visual shortcuts `h_q` and amplifies demo behavioral steering!
     - `--vis-drop-blend beta > 0.0`: Blends `eps(z_hat, h_q)` with `eps(z_hat, h_q=0)` (directly
       leveraging the `vis_skip_drop` score learned during training).

Works unmodified on ANY `156.1M X_Res_Vis` (`stride=16`) checkpoint for BOTH Combination and Chain,
reusing bit-identical official MuJoCo clients (`e30.eval_combination_cl --role client` &
`e21.eval_closed_loop`, exact `seed_base=2000` / `1000`).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e9 import DEFAULT_DENSE_CACHE_DIR
from e20 import BEHAVIOR_STRIDE
from e20.encoders import compute_mem_b_and_latent_stats
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON, REPO_ROOT, TRAIN_PYTHON
from e29.policy_server import E29BatchedEngine
from e30.cache_combination import COMBO_CACHE_DIR
from e30.eval_combination_cl import E30ComboBatchedEngine

E5_CACHE_DIR = REPO_ROOT / "e5" / "outputs" / "cache"
OP_DIM = 384


class TrainOnlyTTReuseBank:
    """Strictly `fold == "train"` behavioral anchor bank for test-time `b_mem` Reuse denoising."""

    def __init__(
        self,
        benchmark: str,
        encoder: torch.nn.Module,
        device: torch.device,
        *,
        top_k: int = 16,
        tau: float = 0.07,
        use_bf16: bool = True,
    ):
        t0 = time.monotonic()
        self.top_k = int(top_k)
        self.tau = float(tau)
        self.device = device

        if benchmark == "combination":
            episodes = json.loads((COMBO_CACHE_DIR / "episodes.json").read_text())
            ff_np = np.load(COMBO_CACHE_DIR / "frame_features.npy", allow_pickle=False)
            fo_np = np.load(COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
            el_np = np.load(COMBO_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
        else:
            episodes = json.loads((E5_CACHE_DIR / "episodes.json").read_text())
            ff_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_features.npy", allow_pickle=False)
            fo_np = np.load(DEFAULT_DENSE_CACHE_DIR / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
            el_np = np.load(DEFAULT_DENSE_CACHE_DIR / "ep_lengths.npy", allow_pickle=False).astype(np.int32)

        # Strictly `fold == "train"` ONLY — zero val/test anchors!
        train_eps = [i for i, e in enumerate(episodes) if e["fold"] == "train"]
        a_ep_l, a_st_l = [], []
        for ei in train_eps:
            T = int(el_np[ei])
            st = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int32)
            a_ep_l.append(np.full(len(st), ei, dtype=np.int64))
            a_st_l.append(st)
        mem_anchor_eps = np.concatenate(a_ep_l)
        mem_anchor_steps = np.concatenate(a_st_l)
        train_mem_mask = np.ones(len(mem_anchor_eps), dtype=bool)

        ff_t = torch.from_numpy(ff_np).to(device)
        fo_t = torch.from_numpy(fo_np).to(device)
        el_t = torch.from_numpy(el_np.astype(np.int64)).to(device)
        mem_b, _, _, _ = compute_mem_b_and_latent_stats(
            encoder,
            frame_features=ff_t,
            frame_offsets=fo_t,
            ep_lengths=el_t,
            mem_anchor_eps=mem_anchor_eps,
            mem_anchor_steps=mem_anchor_steps,
            train_mem_mask=train_mem_mask,
            device=device,
            batch_size=1024,
            use_bf16=use_bf16,
        )
        del ff_t, fo_t, el_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

        self.b_bank = mem_b.half().contiguous()  # (N_tr, 4, 768) fp16
        N_tr = self.b_bank.shape[0]
        self.z_op_bank = torch.empty((N_tr, 4 * OP_DIM), dtype=torch.float16, device=device)
        for s in range(0, N_tr, 4096):
            e = min(s + 4096, N_tr)
            z = self.b_bank[s:e, :, :OP_DIM].float().reshape(e - s, 4 * OP_DIM)
            self.z_op_bank[s:e] = F.normalize(z, dim=-1, eps=1e-6).half()

        print(
            f"[TT-ReuseBank:{benchmark}] Indexed {N_tr:,} train-only anchors in {time.monotonic()-t0:.1f}s "
            f"(K={self.top_k}, tau={self.tau})",
            flush=True,
        )

    @torch.inference_mode()
    def denoise_b_mem(self, b_mem: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, float]:
        """Blend raw `b_mem` (M, 4, 768) with Top-K `z_op` cross-demo Reuse consensus from train bank."""
        if alpha <= 0.0:
            return b_mem, 0.0
        M = b_mem.shape[0]
        z_q = F.normalize(b_mem[:, :, :OP_DIM].float().reshape(M, 4 * OP_DIM), dim=-1, eps=1e-6).half()
        sims = torch.matmul(z_q, self.z_op_bank.T).float()  # (M, N_tr)
        top_vals, top_idx = torch.topk(sims, k=self.top_k, dim=-1)  # (M, K)
        weights = torch.softmax(top_vals / self.tau, dim=-1)  # (M, K)
        b_neigh = self.b_bank[top_idx].float()  # (M, K, 4, 768)
        b_reuse = torch.einsum("mk,mkcd->mcd", weights, b_neigh)
        out = (1.0 - alpha) * b_mem.float() + alpha * b_reuse
        return out.to(dtype=b_mem.dtype), float(top_vals[:, 0].mean().item())


def patch_policy_guided_ddim(
    policy: torch.nn.Module,
    *,
    behavior_cfg: float = 1.0,
    vis_drop_blend: float = 0.0,
) -> None:
    """Attach clean Behavior-Guided DDIM sampling onto an unmodified `E21Policy`."""
    if abs(behavior_cfg - 1.0) < 1e-6 and abs(vis_drop_blend) < 1e-6:
        return

    @torch.inference_mode()
    def _guided_sample(
        self,
        z_hat_norm: torch.Tensor,
        h_q: torch.Tensor,
        *,
        init_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = z_hat_norm.shape[0]
        device = z_hat_norm.device
        cond_full = self._build_decoder_cond(z_hat_norm, h_q)
        use_cfg = abs(behavior_cfg - 1.0) >= 1e-6
        use_vdrop = abs(vis_drop_blend) >= 1e-6
        cond_uncond = self._build_decoder_cond(torch.zeros_like(z_hat_norm), h_q) if use_cfg else None
        cond_novis = self._build_decoder_cond(z_hat_norm, torch.zeros_like(h_q)) if use_vdrop else None

        x = (
            init_noise.to(device=device, dtype=torch.float32).clone()
            if init_noise is not None
            else torch.randn((B, 16, 10), device=device, dtype=torch.float32)
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps, device=device)
        for t in self.noise_scheduler.timesteps:
            x_in = x.to(dtype=cond_full.dtype)
            # Single batched UNet pass over active conditioning branches
            conds = [cond_full]
            if use_cfg:
                conds.append(cond_uncond)
            if use_vdrop:
                conds.append(cond_novis)
            if len(conds) == 1:
                eps = self.action_decoder(x_in, t, global_cond=cond_full).float()
            else:
                x_rep = x_in.repeat(len(conds), 1, 1)
                c_cat = torch.cat(conds, dim=0)
                eps_all = self.action_decoder(x_rep, t, global_cond=c_cat).float().chunk(len(conds), dim=0)
                eps_full = eps_all[0]
                idx = 1
                eps = eps_full
                if use_vdrop:
                    eps_nv = eps_all[idx + (1 if use_cfg else 0)]
                    eps = (1.0 - vis_drop_blend) * eps + vis_drop_blend * eps_nv
                if use_cfg:
                    eps_unc = eps_all[idx]
                    eps = eps_unc + behavior_cfg * (eps - eps_unc)
            x = self.noise_scheduler.step(eps, t, x).prev_sample
        return self.action_normalizer.unnormalize(x)

    policy.sample_actions_from_latent = types.MethodType(_guided_sample, policy)


def apply_tt_reuse_to_engine(
    engine: Any,
    benchmark: str,
    tt_reuse_alpha: float,
    top_k: int,
    tau: float,
    behavior_cfg: float,
    vis_drop_blend: float,
) -> None:
    """Apply `TT-Reuse` b_mem denoising + Behavior-Guided DDIM cleanly onto a live engine."""
    patch_policy_guided_ddim(
        engine.policy,
        behavior_cfg=behavior_cfg,
        vis_drop_blend=vis_drop_blend,
    )
    if tt_reuse_alpha > 0.0:
        assert engine.encoder is not None, "TT-Reuse requires a behavior encoder!"
        bank = TrainOnlyTTReuseBank(
            benchmark=benchmark,
            encoder=engine.encoder,
            device=engine.device,
            top_k=top_k,
            tau=tau,
            use_bf16=engine.use_bf16,
        )
        cos_vals = []
        amp_ctx = (
            torch.autocast(device_type=engine.device.type, dtype=torch.bfloat16)
            if engine.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with torch.inference_mode():
            for key, mem in engine.prompt_memories.items():
                b_raw = mem["b_mem"]
                if b_raw is None:
                    continue
                b_new, c1 = bank.denoise_b_mem(b_raw, alpha=tt_reuse_alpha)
                cos_vals.append(c1)
                mem["b_mem"] = b_new.contiguous()
                with amp_ctx:
                    pre = engine.policy.precompute_demo(
                        mem["h_mem"].unsqueeze(0),
                        mem["b_mem"].unsqueeze(0),
                    )
                if engine.policy.reader_type == "xattn":
                    k_d, v_d = pre
                    mem["pre"] = (k_d.squeeze(0).float().contiguous(), v_d.squeeze(0).float().contiguous())
                else:
                    mem["pre"] = pre.squeeze(0).float().contiguous()
        del bank
        if engine.device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[TT-Reuse:{benchmark}] Denoised {len(cos_vals)} test prompts "
            f"(alpha={tt_reuse_alpha:.2f}, mean_top1_cos={np.mean(cos_vals):.4f})",
            flush=True,
        )
    print(
        f"[TT-ReuseServer:{benchmark}] Active config: tt_reuse_alpha={tt_reuse_alpha:.2f} "
        f"behavior_cfg={behavior_cfg:.2f} vis_drop_blend={vis_drop_blend:.2f}",
        flush=True,
    )


def run_protocol_with_tt_server(args: argparse.Namespace, proto: str) -> None:
    eval_root = Path(args.eval_root).resolve()
    out_dir = eval_root / proto
    summary_path = out_dir / "test_summary.json"
    if summary_path.is_file() and not args.overwrite:
        print(f"[TT-ReuseEval] Skipping completed {summary_path}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    sock_path = Path(
        f"/tmp/e42_tt_{args.benchmark}_{args.run_tag}_{proto}_g{args.egl_id}_{os.getpid()}_{int(time.time()*1000)%100000}.sock"
    )
    if sock_path.exists():
        sock_path.unlink()

    libero_cfg_dir = _ensure_libero_cfg()
    mpl_dir = Path("/tmp/e42_mpl")
    mpl_dir.mkdir(parents=True, exist_ok=True)

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(REPO_EXP)
    srv_env["OMP_NUM_THREADS"] = "4"
    srv_env["OPENBLAS_NUM_THREADS"] = "1"
    srv_env["MPLCONFIGDIR"] = str(mpl_dir)

    srv_cmd = [
        str(TRAIN_PYTHON),
        "-u",
        str(Path(__file__).resolve()),
        "--role",
        "server",
        "--benchmark",
        args.benchmark,
        "--checkpoint",
        str(Path(args.checkpoint).resolve()),
        "--socket",
        str(sock_path),
        "--prompt-mode",
        proto,
        "--max-batch",
        str(args.max_batch),
        "--tt-reuse-alpha",
        str(args.tt_reuse_alpha),
        "--tt-reuse-k",
        str(args.tt_reuse_k),
        "--tt-reuse-tau",
        str(args.tt_reuse_tau),
        "--behavior-cfg",
        str(args.behavior_cfg),
        "--vis-drop-blend",
        str(args.vis_drop_blend),
    ]
    srv_log = out_dir / "server.log"
    with open(srv_log, "w") as f_log:
        srv_proc = subprocess.Popen(
            srv_cmd,
            cwd=str(REPO_EXP),
            env=srv_env,
            stdout=f_log,
            stderr=subprocess.STDOUT,
        )

    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                log_txt = srv_log.read_text()[-2500:] if srv_log.is_file() else ""
                raise RuntimeError(f"TT-Reuse server exited early ({srv_proc.returncode}):\n{log_txt}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError(f"TT-Reuse server timeout waiting for {sock_path}")
            time.sleep(0.5)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = str(REPO_EXP)
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["OMP_NUM_THREADS"] = "1"
        eval_env["OPENBLAS_NUM_THREADS"] = "1"
        eval_env["MPLCONFIGDIR"] = str(mpl_dir)

        if args.benchmark == "combination":
            nq = args.n_queries if args.n_queries is not None else (20 if proto in ("counterfactual", "no_demo") else 50)
            eval_cmd = [
                str(LIBERO_PYTHON),
                "-u",
                "-m",
                "e30.eval_combination_cl",
                "--role",
                "client",
                "--cell",
                args.run_tag,
                "--seed",
                str(args.seed),
                "--checkpoint",
                str(Path(args.checkpoint).resolve()),
                "--socket",
                str(sock_path),
                "--output",
                str(out_dir),
                "--prompt-mode",
                proto,
                "--n-queries",
                str(nq),
                "--workers",
                str(args.workers),
                "--shard-size",
                str(args.shard_size),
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
                "--socket",
                str(sock_path),
                "--output",
                str(out_dir),
                "--prompt-mode",
                proto,
                "--checkpoint",
                str(Path(args.checkpoint).resolve()),
                "--arch-key",
                "X_Res_Vis",
                "--model-key",
                f"e42_tt_{args.run_tag}",
                "--seed",
                str(args.seed),
                "--n-queries",
                str(nq),
                "--workers",
                str(args.workers),
                "--shard-size",
                str(args.shard_size),
                "--seed-base",
                "1000",
                "--egl-id",
                str(args.egl_id),
            ]
        subprocess.run(eval_cmd, cwd=str(REPO_EXP), env=eval_env, check=True)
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
    p.add_argument("--role", type=str, default="driver", choices=("driver", "server"))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--run-tag", type=str, default="tt_reuse")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--protocols", nargs="+", default=["default", "shifted"])
    p.add_argument("--egl-id", type=int, default=4)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--tt-reuse-alpha", type=float, default=0.0)
    p.add_argument("--tt-reuse-k", type=int, default=16)
    p.add_argument("--tt-reuse-tau", type=float, default=0.07)
    p.add_argument("--behavior-cfg", type=float, default=1.0)
    p.add_argument("--vis-drop-blend", type=float, default=0.0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "server":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.benchmark == "combination":
            engine = E30ComboBatchedEngine(
                checkpoint=args.checkpoint, prompt_mode=args.prompt_mode, device=dev
            )
        else:
            engine = E29BatchedEngine(
                checkpoint=args.checkpoint, prompt_mode=args.prompt_mode, device=dev
            )
        apply_tt_reuse_to_engine(
            engine,
            benchmark=args.benchmark,
            tt_reuse_alpha=args.tt_reuse_alpha,
            top_k=args.tt_reuse_k,
            tau=args.tt_reuse_tau,
            behavior_cfg=args.behavior_cfg,
            vis_drop_blend=args.vis_drop_blend,
        )
        server = E21UnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)
        server.serve_forever()
    else:
        assert args.eval_root is not None
        for proto in args.protocols:
            print(
                f"=== [E42 TT-Reuse:{args.benchmark}] {args.run_tag} -> {proto} "
                f"(alpha={args.tt_reuse_alpha}, cfg={args.behavior_cfg}, vdrop={args.vis_drop_blend}) ===",
                flush=True,
            )
            run_protocol_with_tt_server(args, proto)


if __name__ == "__main__":
    main()
