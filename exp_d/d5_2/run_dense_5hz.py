#!/usr/bin/env python3
"""Equal-5Hz Sliding-Window Reuse Encoder & 1.25Hz Base Controlled Study (`exp_d/d5_2/run_dense_5hz.py`).

Tests the 2x2 `{Base vs Reuse} x {1.25Hz vs 5Hz}` + `[raw_dino_5hz, z_op_5hz]` hypotheses with
ZERO encoder re-pretraining, strictly matched Q4x4 query, `seed=42`, `bs=256`, `lr=1.5e-4 -> 1e-5`,
`EMA=0.999`, `bf16`, pure `L_diff`, and official MuJoCo `H=12` closed-loop evaluation (`N=1,000 + CF + NoDemo`):

  1. `base_1_25hz`    : 4-frame mean-pooled raw 4x4 DINO (1.25Hz, 384 med tok, `D2CompactPolicy` 37.539M)
  2. `d3_5hz`         : Frozen `D3-CellReuse` sliding-window 5Hz `[z_ctx, z_op]` (1,472 med tok, `Q4RawS4Policy` 37.541M)
  3. `d3_5hz_rawctx`  : Frozen `D3-CellReuse` `[raw_dino_5hz, z_op_5hz]` 1152D (1,472 med tok, `Q4RawS4DualStreamPolicy` 37.701M)
  4. `d43_5hz`        : Frozen `D4.3-Unified` sliding-window 5Hz `[z_ctx, z_op]` (1,472 med tok, `Q4RawS4Policy` 37.541M)
  5. `d43_5hz_rawctx` : Frozen `D4.3-Unified` `[raw_dino_5hz, z_op_5hz]` 1152D (1,472 med tok, `Q4RawS4DualStreamPolicy` 37.701M)
  (Plus optional `lam_5hz`, `d44_5hz`, `d44_5hz_rawctx` in the registry.)

Roles:
  - `--role export`         : Export shared 5Hz FP16 cache for `--encoder` before parallel training.
  - `--role train`          : Train downstream policy (20K Combo / 32,178 Chain).
  - `--role server`         : Online MuJoCo batched inference server (`E21UnixServer`).
  - `--role eval`           : Official MuJoCo `H=12` closed-loop evaluation (`default/shifted/counterfactual/no_demo`).
  - `--role train_and_eval` : Run `train` then `eval` end-to-end.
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
from e5.diffusion import EMAModel
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.policy_server import SHIFT_OFFSET as CHAIN_SHIFT_OFFSET
from e7.train import get_cosine_schedule_with_min_ratio
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e29 import LIBERO_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d0_2_fix.policy import OnlineDINOv2P4x4Encoder
from exp_d.d2.eval_cl import load_frozen_d2_encoder
from exp_d.d2.policy import D2CompactPolicy
from exp_d.d3.model import load_frozen_d3_encoder

from exp_d.d5_2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
    D52_OUTPUT_DIR,
    DEFAULT_ALPHA_M_INIT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BETA1,
    DEFAULT_BETA2,
    DEFAULT_DROPOUT,
    DEFAULT_EMA_DECAY,
    DEFAULT_GRAD_CLIP,
    DEFAULT_LR,
    DEFAULT_MIN_LR,
    DEFAULT_SEED,
    DEFAULT_SELF_RATIO,
    DEFAULT_VAL_DDIM_SAMPLES,
    DEFAULT_VAL_SEED,
    DEFAULT_WARMUP_STEPS,
    DEFAULT_WEIGHT_DECAY,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    EXEC_HORIZON,
    MAX_PARAMS_LIMIT,
    MODEL_SPECS,
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    UNET_DOWN_DIMS,
)
from exp_d.d5_2.dense_5hz_bank import (
    Dense5HzS5Bank,
    encode_s4_episode_to_5hz,
    ensure_5hz_cache,
    pool_s4_episode_to_1_25hz,
)
from exp_d.d5_2.dense_5hz_policy import Q4RawS4DualStreamPolicy, load_dense_5hz_policy_from_ckpt
from exp_d.d5_2.policy import Q4RawS4Policy
from exp_d.d5_2.train_policy import evaluate_validation

DENSE_5HZ_ROOT = D52_OUTPUT_DIR / "dense_5hz"

DENSE_5HZ_ARMS: Dict[str, Dict[str, Any]] = {
    "base_1_25hz": {
        "label": "Base (Q4x4, 1.25Hz MeanPool)",
        "arm_mode": "base_1_25hz",
        "encoder_key": None,
        "default_micro_bs": 256,
    },
    "lam_5hz": {
        "label": "LAM_Base (5Hz Sliding)",
        "arm_mode": "enc_5hz",
        "encoder_key": "lam_base",
        "default_micro_bs": 128,
    },
    "d3_5hz": {
        "label": "D3-CellReuse (5Hz Sliding)",
        "arm_mode": "enc_5hz",
        "encoder_key": "d3_cell_reuse",
        "default_micro_bs": 128,
    },
    "d3_5hz_rawctx": {
        "label": "D3-CellReuse (5Hz RawDINO+z_op)",
        "arm_mode": "enc_5hz_rawctx",
        "encoder_key": "d3_cell_reuse",
        "default_micro_bs": 128,
    },
    "d43_5hz": {
        "label": "D4.3-Unified (5Hz Sliding)",
        "arm_mode": "enc_5hz",
        "encoder_key": "d43_unified",
        "default_micro_bs": 128,
    },
    "d43_5hz_rawctx": {
        "label": "D4.3-Unified (5Hz RawDINO+z_op)",
        "arm_mode": "enc_5hz_rawctx",
        "encoder_key": "d43_unified",
        "default_micro_bs": 128,
    },
    "d44_5hz": {
        "label": "D4.4 Arm A (5Hz Sliding)",
        "arm_mode": "enc_5hz",
        "encoder_key": "d44_arm_a",
        "default_micro_bs": 128,
    },
    "d44_5hz_rawctx": {
        "label": "D4.4 Arm A (5Hz RawDINO+z_op)",
        "arm_mode": "enc_5hz_rawctx",
        "encoder_key": "d44_arm_a",
        "default_micro_bs": 128,
    },
}


def dense_policy_dir(arm: str, benchmark: str, seed: int = DEFAULT_SEED) -> Path:
    return DENSE_5HZ_ROOT / "policies" / arm / benchmark / f"seed{seed}"


def dense_eval_dir(arm: str, benchmark: str, exec_horizon: int = EXEC_HORIZON, seed: int = DEFAULT_SEED) -> Path:
    return DENSE_5HZ_ROOT / "eval" / f"h{exec_horizon}" / arm / benchmark / f"seed{seed}"


def _slice_batch(batch: Dict[str, torch.Tensor], lo: int, hi: int) -> Dict[str, torch.Tensor]:
    return {k: v[lo:hi] for k, v in batch.items()}


def build_dense_bank_and_policy(
    arm: str,
    benchmark: str,
    device: torch.device,
    *,
    seed: int = DEFAULT_SEED,
    self_ratio: float = DEFAULT_SELF_RATIO,
    dropout: float = DEFAULT_DROPOUT,
) -> Tuple[Dense5HzS5Bank, torch.nn.Module, Dict[str, Any]]:
    spec = DENSE_5HZ_ARMS[arm]
    arm_mode = spec["arm_mode"]
    encoder_key = spec["encoder_key"]

    bank = Dense5HzS5Bank(
        benchmark=benchmark,
        arm_mode=arm_mode,
        encoder_key=encoder_key,
        device=device,
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        self_ratio=self_ratio,
        seed=seed,
    )

    common_kwargs = dict(
        action_normalizer=bank.action_normalizer,
        latent_slots=NUM_SPATIAL_TOKENS,
        reader_dim=READER_DIM,
        reader_heads=READER_HEADS,
        reader_layers=READER_LAYERS,
        cond_proj_dim=COND_PROJ_DIM,
        unet_down_dims=UNET_DOWN_DIMS,
        dropout=dropout,
        use_query_in_norm=True,
        use_demo_in_norm=True,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm=True,
        max_params_limit=MAX_PARAMS_LIMIT,
    )
    if arm_mode == "base_1_25hz":
        policy: torch.nn.Module = D2CompactPolicy(**common_kwargs).to(device)
    elif arm_mode == "enc_5hz":
        policy = Q4RawS4Policy(**common_kwargs).to(device)
    elif arm_mode == "enc_5hz_rawctx":
        policy = Q4RawS4DualStreamPolicy(**common_kwargs).to(device)
    else:
        raise ValueError(f"Unsupported arm_mode={arm_mode!r}")

    return bank, policy, spec


def run_train(args: argparse.Namespace) -> Path:
    out_dir = args.out_dir if args.out_dir is not None else dense_policy_dir(args.arm, args.benchmark, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "train_summary.json"
    best_path = out_dir / "best.pt"
    if summary_path.is_file() and best_path.is_file() and not args.overwrite:
        print(f"[Dense5Hz Train] Skipping completed {args.arm}/{args.benchmark} ({out_dir})", flush=True)
        return best_path

    spec = DENSE_5HZ_ARMS[args.arm]
    total_steps = (
        int(args.total_steps)
        if args.total_steps is not None
        else (COMBO_TOTAL_STEPS if args.benchmark == "combination" else CHAIN_TOTAL_STEPS)
    )
    val_every = (
        int(args.val_every)
        if args.val_every is not None
        else (COMBO_VAL_EVERY if args.benchmark == "combination" else CHAIN_VAL_EVERY)
    )
    micro_bs = (
        int(args.micro_batch_size)
        if args.micro_batch_size is not None
        else int(spec["default_micro_bs"])
    )
    assert args.batch_size % micro_bs == 0, f"batch_size {args.batch_size} not divisible by micro_bs {micro_bs}"
    grad_accum = args.batch_size // micro_bs

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed_everything(args.seed)
    t_start = time.monotonic()

    bank, policy, _ = build_dense_bank_and_policy(
        args.arm,
        args.benchmark,
        device=device,
        seed=args.seed,
        self_ratio=args.self_ratio,
        dropout=args.dropout,
    )
    ps = policy.parameter_summary()
    print(
        f"[Dense5Hz Train:{args.arm}/{args.benchmark}] "
        f"mode={spec['arm_mode']} enc={spec['encoder_key']} trainable={ps['total_trainable']:,} "
        f"steps={total_steps} bs={args.batch_size} (micro={micro_bs}x{grad_accum}) "
        f"lr={args.lr} ema={args.ema_decay} dev={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'}",
        flush=True,
    )

    batch_stream = bank.iter_fixed_step_batches(total_steps=total_steps, batch_size=args.batch_size)
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    ema = EMAModel(
        trainable_params,
        decay=args.ema_decay,
        min_decay=0.0,
        update_after_step=0,
        foreach=True,
    ).to(device)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(DEFAULT_BETA1, DEFAULT_BETA2),
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_min_ratio(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=args.min_lr / args.lr,
    )

    enc_key = spec["encoder_key"]
    enc_ckpt = str(MODEL_SPECS[enc_key]["encoder_ckpt"]) if enc_key else None
    cfg: Dict[str, Any] = {
        "exp": "d5_2_dense_5hz",
        "arm": args.arm,
        "label": spec["label"],
        "arm_mode": spec["arm_mode"],
        "encoder_key": enc_key,
        "encoder_ckpt": enc_ckpt,
        "benchmark": args.benchmark,
        "seed": args.seed,
        "total_steps": total_steps,
        "val_every": val_every,
        "batch_size": args.batch_size,
        "micro_batch_size": micro_bs,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "ema_decay": args.ema_decay,
        "dropout": args.dropout,
        "self_ratio": args.self_ratio,
        "latent_slots": NUM_SPATIAL_TOKENS,
        "reader_dim": READER_DIM,
        "reader_heads": READER_HEADS,
        "reader_layers": READER_LAYERS,
        "cond_proj_dim": COND_PROJ_DIM,
        "unet_down_dims": list(UNET_DOWN_DIMS),
        "use_query_in_norm": True,
        "use_demo_in_norm": True,
        "demo_alpha_init": DEFAULT_ALPHA_M_INIT,
        "use_qk_rmsnorm": True,
        "trainable_params": int(ps["total_trainable"]),
        "demo_stats": bank.demo_stats,
    }

    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.autocast(device_type="cpu", enabled=False)
    )

    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    best_val_mse = float("inf")
    best_step = 0
    best_val_metrics: Dict[str, Any] = {}
    last_val_metrics: Dict[str, Any] = {}
    val_history: List[Dict[str, Any]] = []

    running_loss = 0.0
    running_n = 0
    t_log = time.monotonic()

    policy.train()
    for step, pass_idx, batch in batch_stream:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for ga in range(grad_accum):
            mb = batch if grad_accum == 1 else _slice_batch(batch, ga * micro_bs, (ga + 1) * micro_bs)
            with amp_ctx:
                out = policy.compute_loss(
                    obs_4x4=mb["obs_4x4"],
                    precomputed_demo_768=mb["precomputed_demo_768"],
                    chunk_pad_mask=mb["chunk_pad_mask"],
                    actions_10d=mb["actions_10d"],
                )
                loss = out["loss"] / float(grad_accum)
            loss.backward()
            step_loss += float(out["loss"].detach().item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.grad_clip)
        optimizer.step()
        scheduler.step()
        ema.step(trainable_params)

        running_loss += step_loss
        running_n += 1

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            dt = max(time.monotonic() - t_log, 1e-6)
            its = running_n / dt
            avg_loss = running_loss / max(1, running_n)
            lr_now = float(scheduler.get_last_lr()[0])
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"  step {step:5d}/{total_steps} (pass {pass_idx:3d}) | "
                f"loss={avg_loss:.5f} | lr={lr_now:.2e} | {its:.2f} it/s | peak={peak_gb:.2f} GiB",
                flush=True,
            )
            running_loss = 0.0
            running_n = 0
            t_log = time.monotonic()

        if step % val_every == 0 or step == total_steps:
            t_v0 = time.monotonic()
            ema.store(trainable_params)
            ema.copy_to(trainable_params)
            try:
                val_m = evaluate_validation(
                    policy,
                    bank,
                    policy_kind=spec["arm_mode"],
                    batch_size=args.val_batch_size,
                    ddim_max_samples=args.val_ddim_samples,
                    val_seed=DEFAULT_VAL_SEED,
                    use_bf16=(device.type == "cuda"),
                )
                is_best = val_m["val_cross_mse10"] < best_val_mse
                if is_best:
                    best_val_mse = float(val_m["val_cross_mse10"])
                    best_step = int(step)
                    best_val_metrics = dict(val_m)
                    ckpt_payload = {
                        "step": int(step),
                        "pass_idx": int(pass_idx),
                        "config": cfg,
                        "action_normalizer": {
                            "scale": bank.action_normalizer.scale.detach().cpu(),
                            "offset": bank.action_normalizer.offset.detach().cpu(),
                        },
                        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        "val_metrics": val_m,
                    }
                    atomic_torch_save(ckpt_payload, best_path)
                if step == total_steps:
                    final_payload = {
                        "step": int(step),
                        "pass_idx": int(pass_idx),
                        "config": cfg,
                        "action_normalizer": {
                            "scale": bank.action_normalizer.scale.detach().cpu(),
                            "offset": bank.action_normalizer.offset.detach().cpu(),
                        },
                        "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                        "val_metrics": val_m,
                    }
                    atomic_torch_save(final_payload, out_dir / "final.pt")
            finally:
                ema.restore(trainable_params)
                policy.train()

            rec = {"step": int(step), "pass_idx": int(pass_idx), **val_m, "is_best": bool(is_best)}
            val_history.append(rec)
            last_val_metrics = dict(val_m)
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

            dt_v = time.monotonic() - t_v0
            print(
                f"  [VAL @{step:5d}] cross={val_m['val_cross_mse10']:.5f} (best={best_val_mse:.5f}@{best_step}) "
                f"W/C={val_m['wrong_over_cross']:.3f}x ND/C={val_m['no_demo_over_cross']:.3f}x "
                f"grip={val_m['val_cross_grip_acc']*100:.2f}% max_w={val_m['val_mean_max_w']:.4f} "
                f"sink={val_m['val_sink_mass']:.4f} ({dt_v:.1f}s){' *BEST*' if is_best else ''}",
                flush=True,
            )

    wall_s = time.monotonic() - t_start
    peak_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "config": cfg,
        "parameter_summary": ps,
        "best_step": best_step,
        "best_val_metrics": best_val_metrics,
        "final_val_metrics": last_val_metrics,
        "val_history": val_history,
        "wall_time_sec": round(wall_s, 1),
        "peak_vram_gib": round(peak_gb, 3),
        "best_ckpt": str(best_path),
    }
    atomic_write_json(summary, summary_path)
    print(
        f"[Dense5Hz Train DONE] {args.arm}/{args.benchmark} "
        f"best_cross={best_val_mse:.5f}@{best_step} W/C={best_val_metrics.get('wrong_over_cross')} "
        f"wall={wall_s/60:.1f}m peak={peak_gb:.2f} GiB -> {best_path}",
        flush=True,
    )
    return best_path


class Dense5HzBatchedEngine:
    """Online batched MuJoCo inference engine for `base_1_25hz`, `enc_5hz`, and `enc_5hz_rawctx`."""

    def __init__(
        self,
        *,
        arm: str,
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
        assert arm in DENSE_5HZ_ARMS, f"Unknown arm={arm!r}"
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        self.arm = str(arm)
        self.spec = DENSE_5HZ_ARMS[arm]
        self.arm_mode = self.spec["arm_mode"]
        self.encoder_key = self.spec["encoder_key"]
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
        self.visual = OnlineDINOv2P4x4Encoder(device=device)
        self.policy, self.payload = load_dense_5hz_policy_from_ckpt(
            self.arm_mode, self.checkpoint, device=device
        )

        self.behavior_encoder = None
        self.encoder_kind: Optional[str] = None
        if self.encoder_key is not None:
            enc_spec = MODEL_SPECS[self.encoder_key]
            self.encoder_kind = enc_spec["encoder_kind"]
            if self.encoder_kind == "d2":
                self.behavior_encoder = load_frozen_d2_encoder(enc_spec["encoder_ckpt"], device=device)
            elif self.encoder_kind == "d3":
                self.behavior_encoder, _ = load_frozen_d3_encoder(enc_spec["encoder_ckpt"], device=device)
            else:
                raise ValueError(f"Unknown encoder_kind={self.encoder_kind!r}")

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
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
            f"[Dense5Hz Server:{arm}/{benchmark} H={self.exec_horizon}] "
            f"Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_pre)} (steps={min(lens)}..{max(lens)}) "
            f"b1={self._b1_bench} dev={device} startup={time.monotonic()-t0:.1f}s",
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

        jobs.sort(key=lambda x: (x[2]["patches_file"], int(x[2]["offset"])))
        mm_cache: Dict[str, np.ndarray] = {}
        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.use_bf16
            else torch.autocast(device_type="cpu", enabled=False)
        )

        for ti, slot, rec in jobs:
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
            s4_t = torch.from_numpy(arr)  # (ln, 2, 16, 768) fp16

            if self.arm_mode == "base_1_25hz":
                p_m = pool_s4_episode_to_1_25hz(s4_t).half().float().to(self.device)
            elif self.arm_mode == "enc_5hz":
                assert self.behavior_encoder is not None and self.encoder_kind is not None
                p_m = (
                    encode_s4_episode_to_5hz(
                        self.behavior_encoder, self.encoder_kind, s4_t, batch_windows=256, use_bf16=True
                    )
                    .half()
                    .float()
                    .to(self.device)
                )
            elif self.arm_mode == "enc_5hz_rawctx":
                assert self.behavior_encoder is not None and self.encoder_kind is not None
                enc_5 = (
                    encode_s4_episode_to_5hz(
                        self.behavior_encoder, self.encoder_kind, s4_t, batch_windows=256, use_bf16=True
                    )
                    .half()
                    .float()
                    .to(self.device)
                )
                raw_d = s4_t.reshape(ln, NUM_SPATIAL_TOKENS, DINO_DIM).float().to(self.device)
                p_m = torch.cat([raw_d, enc_5[:, :, DINO_DIM // 2 :]], dim=-1)
            else:
                raise ValueError(f"Unsupported arm_mode={self.arm_mode!r}")

            with amp_ctx:
                pre_d = self.policy.project_demo_tokens(p_m.unsqueeze(0), chunk_pad_mask=None).squeeze(0)
            self.prompt_pre[(ti, slot)] = pre_d.float().contiguous()

        mm_cache.clear()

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
            obs = obs_flat.view(1, 2, 2, NUM_PATCHES_4X4, DINO_DIM).float()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t1 = time.monotonic()
            with amp_ctx:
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
            "arm": self.arm,
            "arm_mode": self.arm_mode,
            "encoder_key": self.encoder_key,
            "benchmark": self.benchmark,
            "prompt_mode": self.prompt_mode,
            "exec_horizon": self.exec_horizon,
            "checkpoint": str(self.checkpoint),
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
            out = self.policy.predict_action(
                obs,
                chunk_pad_mask=pad_mask,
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


def run_protocol_eval(args: argparse.Namespace, ckpt: Path, eval_root: Path, proto: str) -> None:
    libero_cfg_dir = _ensure_libero_cfg()
    out_dir = eval_root / proto
    if (
        (out_dir / "test_summary.json").is_file()
        and (out_dir / "server_diagnostics.json").is_file()
        and not args.overwrite
    ):
        print(
            f"[Dense5Hz Eval] Skipping completed {args.arm}/{args.benchmark} H={args.exec_horizon} [{proto}] ({out_dir})",
            flush=True,
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(
        f"/tmp/d52_5hz_{args.arm}_{args.benchmark}_h{args.exec_horizon}_{proto}_{os.getpid()}.sock"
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
        "--arm",
        args.arm,
        "--benchmark",
        args.benchmark,
        "--checkpoint",
        str(ckpt),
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
    srv_env["MPLCONFIGDIR"] = f"/tmp/mpl_d52_5hz_g{args.egl_id}"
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
                    f"Dense5Hz server exited early (code={srv_proc.returncode}); check {srv_log}"
                )
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"Dense5Hz server timed out creating socket {sock_path}")
            time.sleep(0.25)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["PYOPENGL_PLATFORM"] = "egl"
        eval_env["MPLCONFIGDIR"] = f"/tmp/mpl_d52_5hz_g{args.egl_id}"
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
        tag = f"d52_5hz_{args.arm}_h{args.exec_horizon}"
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
            str(ckpt),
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
    p.add_argument(
        "--role",
        type=str,
        required=True,
        choices=("export", "train", "server", "eval", "train_and_eval"),
    )
    p.add_argument("--arm", type=str, default=None, choices=tuple(DENSE_5HZ_ARMS.keys()))
    p.add_argument("--encoder", type=str, default=None, choices=tuple(MODEL_SPECS.keys()))
    p.add_argument("--benchmark", type=str, default="combination", choices=("combination", "chain"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--eval-root", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--exec-horizon", type=int, default=EXEC_HORIZON)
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
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--val-every", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--micro-batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--min-lr", type=float, default=DEFAULT_MIN_LR)
    p.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--self-ratio", type=float, default=DEFAULT_SELF_RATIO)
    p.add_argument("--val-batch-size", type=int, default=64)
    p.add_argument("--val-ddim-samples", type=int, default=DEFAULT_VAL_DDIM_SAMPLES)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    DENSE_5HZ_ROOT.mkdir(parents=True, exist_ok=True)

    if args.role == "export":
        assert args.encoder is not None, "--encoder required for --role export"
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.init()
            torch.cuda.set_device(device)
        ensure_5hz_cache(args.encoder, args.benchmark, device=device)
        return

    assert args.arm is not None, f"--arm required for --role {args.role}"

    if args.role == "train":
        run_train(args)
        return

    if args.role == "server":
        assert args.socket is not None
        ckpt = (
            args.checkpoint
            if args.checkpoint is not None
            else dense_policy_dir(args.arm, args.benchmark, args.seed) / "best.pt"
        )
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        engine = Dense5HzBatchedEngine(
            arm=args.arm,
            benchmark=args.benchmark,
            checkpoint=ckpt,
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
        return

    if args.role == "train_and_eval":
        ckpt = run_train(args)
        eval_root = (
            args.eval_root
            if args.eval_root is not None
            else dense_eval_dir(args.arm, args.benchmark, args.exec_horizon, args.seed)
        )
        for proto in args.protocols:
            print(
                f"=== [Dense5Hz Eval] {args.arm}/{args.benchmark} H={args.exec_horizon} [{proto}] "
                f"(egl={args.egl_id}, workers={args.workers}) ===",
                flush=True,
            )
            run_protocol_eval(args, ckpt, eval_root, proto)
        return

    if args.role == "eval":
        ckpt = (
            args.checkpoint
            if args.checkpoint is not None
            else dense_policy_dir(args.arm, args.benchmark, args.seed) / "best.pt"
        )
        assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"
        eval_root = (
            args.eval_root
            if args.eval_root is not None
            else dense_eval_dir(args.arm, args.benchmark, args.exec_horizon, args.seed)
        )
        for proto in args.protocols:
            print(
                f"=== [Dense5Hz Eval] {args.arm}/{args.benchmark} H={args.exec_horizon} [{proto}] "
                f"(egl={args.egl_id}, workers={args.workers}) ===",
                flush=True,
            )
            run_protocol_eval(args, ckpt, eval_root, proto)


if __name__ == "__main__":
    main()
