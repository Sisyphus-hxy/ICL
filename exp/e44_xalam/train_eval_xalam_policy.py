#!/usr/bin/env python3
"""E44 XALAM Downstream 5% S5 Policy Trainer & Official Closed-Loop Evaluator.

Bit-identical downstream protocol to E42/E43:
  - Strictly 5% S5 GT actions (369 Combination eps / 700 Goal Chain eps; ZERO U95 actions, ZERO IDM).
  - Unmodified 156.1M `X_Res_Vis` policy (`stride=16`, `BF16` autocast + `FP32` master/loss, `seed=42`).
  - Official MuJoCo harnesses (`e30.eval_combination_cl seed_base=2000`; `e21.eval_closed_loop seed_base=1000`).
  - At test time, encodes ONLY the single official test RGB demo through frozen `XalamBehaviorEncoder`.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e5.diffusion import EMAModel
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.train import get_cosine_schedule_with_min_ratio
from e20 import BEHAVIOR_STRIDE, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS
from e20.policy import compute_fair_alignment_loss
from e20.run_eval_suite import _ensure_libero_cfg
from e21 import ARCH_REGISTRY
from e21.policy import build_e21_policy
from e21.policy_server import E21UnixServer
from e21.train import evaluate_offline_validation
from e22 import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
)
from e29 import LIBERO_PYTHON, TRAIN_PYTHON
from e29.policy_server import E29BatchedEngine
from e30.eval_combination_cl import E30ComboBatchedEngine
from e42.train_latent_reuse_icl import StrictS5LatentICLBank

from e44_xalam import ensure_dirs
from e44_xalam.xalam_encoder import (
    XalamBehaviorEncoder,
    compute_xalam_mem_b_and_stats,
    load_xalam_encoder,
)


class StrictS5XalamBank(StrictS5LatentICLBank):
    """Exact `StrictS5LatentICLBank` upgraded to XALAM exported `mem_b` and continuous-frame `z_self`."""

    def __init__(
        self,
        benchmark: str,
        xalam_encoder: XalamBehaviorEncoder,
        device: torch.device,
        *,
        splice_prob: float = 0.0,
        task_balanced_s5: bool = False,
        use_bf16: bool = True,
    ):
        import e42.train_latent_reuse_icl as _mod

        orig_fn = _mod.compute_mem_b_and_latent_stats

        def _xalam_mem_b_hook(
            encoder,
            *,
            frame_features,
            frame_offsets,
            ep_lengths,
            mem_anchor_eps,
            mem_anchor_steps,
            train_mem_mask,
            device,
            batch_size=1024,
            use_bf16=True,
        ):
            n_eps = int(len(ep_lengths))
            counts = np.bincount(mem_anchor_eps.astype(np.int64), minlength=n_eps).astype(np.int32)
            offs = np.zeros(n_eps, dtype=np.int64)
            if n_eps > 1:
                offs[1:] = np.cumsum(counts[:-1], dtype=np.int64)
            mem_b, z_mean, s_c = compute_xalam_mem_b_and_stats(
                xalam_encoder,
                frame_features=frame_features,
                frame_offsets=frame_offsets,
                ep_lengths=ep_lengths,
                mem_ep_offsets=offs,
                mem_ep_lengths=counts,
                mem_anchor_eps=mem_anchor_eps,
                mem_anchor_steps=mem_anchor_steps,
                train_mem_mask=train_mem_mask,
                device=device,
                batch_size=batch_size,
                use_bf16=use_bf16,
            )
            return mem_b, z_mean, s_c, {"xalam": 1.0}

        _mod.compute_mem_b_and_latent_stats = _xalam_mem_b_hook
        try:
            super().__init__(
                benchmark=benchmark,
                encoder=xalam_encoder,
                device=device,
                splice_prob=splice_prob,
                task_balanced_s5=task_balanced_s5,
                use_bf16=use_bf16,
            )
        finally:
            _mod.compute_mem_b_and_latent_stats = orig_fn

        self._xalam_enc = xalam_encoder
        self._step_pair_offs = torch.tensor([0, int(BEHAVIOR_STRIDE)], device=device, dtype=torch.long)

    @torch.no_grad()
    def _encode_exact_query_z_self(self, q_eps: np.ndarray, q_frs: np.ndarray) -> torch.Tensor:
        """Compute exact XALAM `z_self` at continuous frame `q_fr` using `(q_fr, q_fr + 16)`."""
        dev = self.device
        B = len(q_eps)
        ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev)
        fr_t = torch.from_numpy(q_frs.astype(np.int64)).to(dev)
        fo = self.frame_offsets[ep_t]
        el = self.ep_lengths[ep_t]

        st_pair = fr_t[:, None] + self._step_pair_offs[None, :]  # (B, 2)
        seg_pad = st_pair >= el[:, None]  # (B, 2)
        seg_pad[:, 0] = False
        st_safe = torch.minimum(st_pair, (el - 1)[:, None])

        fr_idx = st_safe[:, :, None] + self._clip_offs[None, None, :]  # (B, 2, 16)
        clip_pad = fr_idx >= el[:, None, None]
        fr_safe = torch.minimum(fr_idx, (el - 1)[:, None, None])
        clips = self.frame_features[fo[:, None, None] + fr_safe].float()
        clips = clips.masked_fill(clip_pad[:, :, :, None, None], 0.0)

        with torch.autocast(
            device_type=dev.type,
            dtype=torch.bfloat16,
            enabled=(self._use_bf16 and dev.type == "cuda"),
        ):
            b_loc = self._xalam_enc.encode_local(
                clips.reshape(B * 2, LOCAL_WINDOW_LEN, 2, EMBED_DIM),
                clip_pad_mask=clip_pad.reshape(B * 2, LOCAL_WINDOW_LEN),
            ).reshape(B, 2, NUM_BEHAVIOR_TOKENS, EMBED_DIM)
            b_out = self._xalam_enc.apply_xalam(b_loc, pad_mask=seg_pad)[:, 0]
        return b_out.detach().float()

    def sample_s5_action_batch(
        self, batch_size: int, rng: np.random.Generator, *, splice_prob: Optional[float] = None
    ) -> Dict[str, torch.Tensor]:
        if self.task_balanced_s5:
            q_eps = np.empty(batch_size, dtype=np.int32)
            q_frs = np.empty(batch_size, dtype=np.int32)
            ti_arr = rng.integers(0, len(self.s5_tasks), size=batch_size)
            for i, ti in enumerate(ti_arr):
                pool = self.task_to_s5_eps[self.s5_tasks[int(ti)]]
                ep = int(pool[rng.integers(0, len(pool))])
                fs = self.ep_valid_frames[ep]
                q_eps[i] = ep
                q_frs[i] = int(fs[rng.integers(0, len(fs))])
        else:
            idx = rng.integers(0, len(self.s5_train_eps), size=batch_size)
            q_eps = self.s5_train_eps[idx]
            q_frs = self.s5_train_frs[idx]

        sp = self.splice_prob if splice_prob is None else float(splice_prob)
        demo_specs = self._build_demo_specs(q_eps, q_frs, rng, splice_prob=sp)
        batch = self._gather_batch(
            q_eps, q_frs, demo_specs, include_actions=True, include_query_clip=False
        )
        batch["z_self"] = self._encode_exact_query_z_self(q_eps, q_frs)
        return batch


def train_xalam_policy(args: argparse.Namespace) -> Path:
    ensure_dirs()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (
        args.skip_if_done
        and (out_dir / "best.pt").is_file()
        and (out_dir / "last_ema.pt").is_file()
        and (out_dir / "metrics.json").is_file()
    ):
        print(f"[E44 XalamPolicy] Skipping completed run: {out_dir}", flush=True)
        return out_dir / "best.pt"

    seed_everything(args.seed)
    enc_ckpt = Path(args.encoder_ckpt)
    assert enc_ckpt.is_file(), f"Missing XALAM encoder checkpoint: {enc_ckpt}"
    encoder = load_xalam_encoder(enc_ckpt, device=device)

    bank = StrictS5XalamBank(
        args.benchmark,
        encoder,
        device,
        splice_prob=args.s5_splice_prob,
        task_balanced_s5=args.task_balanced,
        use_bf16=not args.no_bf16,
    )

    arch_spec = ARCH_REGISTRY["X_Res_Vis"]
    policy = build_e21_policy(
        arch_key="X_Res_Vis",
        z_mean=bank.z_mean,
        latent_std_s_c=bank.latent_std_s_c,
        action_normalizer=bank.action_normalizer,
        lambda_align=arch_spec.default_lambda_align,
        dropout=args.dropout,
    ).to(device)

    total_steps = (
        int(args.total_steps)
        if args.total_steps is not None
        else (20000 if args.benchmark == "combination" else 32178)
    )
    val_every = (
        int(args.val_every_steps)
        if args.val_every_steps is not None
        else (2000 if args.benchmark == "combination" else 2681)
    )

    opt_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        opt_params,
        lr=args.lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=args.weight_decay,
    )
    lr_scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=float(args.min_lr) / max(float(args.lr), 1e-12),
    )
    ema = EMAModel(
        opt_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        use_ema_warmup=False,
        inv_gamma=1.0,
        power=0.75,
        foreach=True,
    ).to(device)

    config: Dict[str, Any] = {
        "experiment": "e44_xalam_policy_pure5",
        "benchmark": args.benchmark,
        "run_tag": args.run_tag,
        "arch_key": "X_Res_Vis",
        "demo_stride": int(BEHAVIOR_STRIDE),
        "lambda_align": float(arch_spec.default_lambda_align),
        "dropout": float(args.dropout),
        "encoder_ckpt": str(enc_ckpt.resolve()),
        "is_xalam_encoder": True,
        "action_budget_pct": 5,
        "uses_u95_actions": False,
        "uses_idm": False,
        "s5_splice_prob": float(args.s5_splice_prob),
        "vis_skip_drop": float(args.vis_skip_drop),
        "task_balanced": bool(args.task_balanced),
        "total_steps": total_steps,
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "seed": int(args.seed),
        "trainable_params": sum(p.numel() for p in opt_params),
        "encoder_trainable_params": 0,
    }
    atomic_write_json(config, out_dir / "config.json")

    def _save(tag: str, step: int, best_m: float, val_dict: Dict[str, Any]) -> None:
        pl: Dict[str, Any] = {
            "stage": f"e44_xalam_{args.benchmark}_{args.run_tag}_s{args.seed}_{tag}",
            "arch_key": "X_Res_Vis",
            "model_key": f"e44_xalam_{args.benchmark}_{args.run_tag}",
            "step": int(step),
            "best_val_mse10": float(best_m),
            "val_metrics": val_dict,
            "z_mean": bank.z_mean.cpu(),
            "latent_std_s_c": float(bank.latent_std_s_c),
            "action_normalizer": bank.action_normalizer.state_dict(),
            "config": config,
            "reader": {k: v.detach().cpu() for k, v in policy.reader.state_dict().items()},
            "action_decoder": {
                k: v.detach().cpu() for k, v in policy.action_decoder.state_dict().items()
            },
        }
        if policy.spatial_adapter is not None:
            pl["spatial_adapter"] = {
                k: v.detach().cpu() for k, v in policy.spatial_adapter.state_dict().items()
            }
        if policy.visual_skip_cond is not None:
            pl["visual_skip_cond"] = {
                k: v.detach().cpu() for k, v in policy.visual_skip_cond.state_dict().items()
            }
        atomic_torch_save(pl, out_dir / f"{tag}.pt")

    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )
    rng = np.random.default_rng(args.seed + 4600)
    vis_drop = float(args.vis_skip_drop)
    best_val = float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = []
    t_start = time.monotonic()
    t_w = time.monotonic()

    print(
        f"[E44 XalamPolicy:{args.benchmark}/{args.run_tag}] "
        f"S5_eps={len(set(bank.s5_train_eps.tolist()))} ZERO_U95 | "
        f"params={config['trainable_params']/1e6:.2f}M steps={total_steps}",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        policy.train()
        batch = bank.sample_s5_action_batch(
            args.batch_size, rng, splice_prob=args.s5_splice_prob
        )
        h_q = batch["h_q"]
        h_mem = batch["h_mem"]
        b_mem = batch["b_mem"]
        mem_pad = batch["mem_pad_mask"]
        z_self = batch["z_self"]
        actions_10d = batch["actions_10d"]

        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            lat = policy.predict_latent(h_q, h_mem, b_mem, mem_pad, need_weights=False)
            z_hat_norm = lat["z_hat_norm"]
            z_gt_norm = policy.normalize_z(z_self.detach())
            h_q_dec = h_q
            if vis_drop > 0.0:
                drop_m = torch.rand((h_q_dec.shape[0], 1, 1), device=device) < vis_drop
                h_q_dec = h_q_dec.masked_fill(drop_m, 0.0)
            diff_loss = policy.diffusion_loss(z_hat_norm, h_q_dec, actions_10d).mean()
            align_loss = compute_fair_alignment_loss(z_hat_norm, z_gt_norm)["align_loss"]
            total_loss = diff_loss + float(policy.lambda_align) * align_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_params, args.grad_clip_norm)
        optimizer.step()
        lr_scheduler.step()
        ema.step(opt_params)

        if step % val_every == 0 or step == total_steps:
            tr_s = time.monotonic() - t_w
            t_v = time.monotonic()
            ema.store(opt_params)
            ema.copy_to(opt_params)
            vm = evaluate_offline_validation(
                policy,
                encoder.local_encoder,
                bank,
                batch_size=256,
                ddim_max_samples=1024,
                val_seed=12345,
                use_bf16=use_bf16,
            )
            c_mse = float(vm["ddim"]["cross"]["action10_mse"])
            w_rat = float(vm["wrong_demo_ratio"])
            nd_rat = float(vm["no_demo_ratio"])
            grip_acc = float(vm["ddim"]["cross"]["grip_sign_acc"])
            is_best = c_mse < best_val
            if is_best:
                best_val = c_mse
                best_step = step
                _save("best", step, best_val, vm)
            if step == total_steps:
                _save("last_ema", step, best_val, vm)
            ema.restore(opt_params)
            val_s = time.monotonic() - t_v
            rec = {"step": step, "elapsed_sec": round(time.monotonic() - t_start, 1), "val": vm}
            history.append(rec)
            atomic_write_json(
                {
                    "config": config,
                    "best_step": best_step,
                    "best_val_mse10": best_val,
                    "history": history,
                },
                out_dir / "metrics.json",
            )
            print(
                f"[E44 XalamPolicy {args.benchmark}/{args.run_tag} step {step:5d}/{total_steps}] "
                f"cross_mse10={c_mse:.5f} (wrong={w_rat:.2f}x, nodemo={nd_rat:.2f}x) "
                f"grip={100*grip_acc:.2f}% {'*BEST*' if is_best else ''} ({tr_s:.0f}s+{val_s:.0f}s)",
                flush=True,
            )
            t_w = time.monotonic()

    print(
        f"[E44 XalamPolicy DONE] {args.benchmark}/{args.run_tag} "
        f"best_val_mse10={best_val:.5f} @step={best_step}",
        flush=True,
    )
    return out_dir / "best.pt"


def _patch_xalam_loader_for_server() -> None:
    """Hook `load_frozen_e29_local_encoder` so official engines transparently load `XalamBehaviorEncoder`."""
    import e29.policy_server as _e29_ps
    import e29.train_downstream as _e29_td

    orig_loader = _e29_td.load_frozen_e29_local_encoder

    def _smart_loader(ckpt_path: Path | str, device: torch.device | str = "cuda"):
        pl = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        if "xalam" in pl:
            return load_xalam_encoder(ckpt_path, device=device)
        return orig_loader(ckpt_path, device=device)

    _e29_td.load_frozen_e29_local_encoder = _smart_loader
    _e29_ps.load_frozen_e29_local_encoder = _smart_loader


def run_xalam_protocol_eval(args: argparse.Namespace, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = Path(args.eval_root) / proto
    if (out_dir / "test_summary.json").is_file() and not args.overwrite:
        print(f"[E44 XalamEval] Skipping completed {args.run_tag}/{proto}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(f"/tmp/e44_xalam_{args.benchmark}_{args.run_tag}_{proto}_{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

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
    ]
    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(REPO_EXP)
    srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_EXP), env=srv_env)
    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                raise RuntimeError(f"E44 XALAM policy server exited early (code={srv_proc.returncode})")
            if time.monotonic() - t0 > 180:
                raise TimeoutError(f"Server timed out creating socket {sock_path}")
            time.sleep(0.25)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = str(REPO_EXP)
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
                args.run_tag,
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
                "X_Res_Vis",
                "--model-key",
                f"e44_xalam_{args.run_tag}",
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
    p.add_argument("--role", type=str, required=True, choices=("train", "eval", "server"))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--run-tag", type=str, default="e44_xalam")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--encoder-ckpt", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--socket", type=Path, default=None)
    p.add_argument("--prompt-mode", type=str, default="default")
    p.add_argument("--protocols", nargs="+", default=["default", "shifted"])
    p.add_argument("--egl-id", type=int, default=0)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--shard-size", type=int, default=25)
    p.add_argument("--max-batch", type=int, default=24)
    p.add_argument("--n-queries", type=int, default=None)
    p.add_argument("--s5-splice-prob", type=float, default=0.0)
    p.add_argument("--vis-skip-drop", type=float, default=0.0)
    p.add_argument("--task-balanced", action="store_true")
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--grad-clip-norm", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--skip-if-done", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.role == "train":
        train_xalam_policy(args)
    elif args.role == "server":
        _patch_xalam_loader_for_server()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.benchmark == "combination":
            engine = E30ComboBatchedEngine(
                checkpoint=args.checkpoint, prompt_mode=args.prompt_mode, device=dev
            )
        else:
            engine = E29BatchedEngine(
                checkpoint=args.checkpoint, prompt_mode=args.prompt_mode, device=dev
            )
        server = E21UnixServer(engine, args.socket, max_batch=args.max_batch, coalesce_ms=4.0)
        server.serve_forever()
    else:
        assert args.eval_root is not None and args.checkpoint is not None
        for proto in args.protocols:
            print(
                f"=== [E44 XalamEval:{args.benchmark}] {args.run_tag} -> {proto} ===",
                flush=True,
            )
            run_xalam_protocol_eval(args, proto)


if __name__ == "__main__":
    main()
