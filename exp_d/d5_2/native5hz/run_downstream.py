#!/usr/bin/env python3
"""Downstream 5% S5 Policy Training & Official H=12 Closed-Loop Eval for Native-5Hz Encoders.

Strictly reuses the exact 5Hz downstream policy (`Q4RawS4Policy`, 37,540,587 trainable params, Q4x4 query,
5% S5, H=12, pure diffusion loss, uniform sampling, bs=256, lr=1.5e-4->1e-5, EMA=0.999, seed=42)
with ZERO modifications to downstream policy architecture or existing sliding-window runs.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer, extract_exec_actions
from e5.diffusion import EMAModel
from e5.eval_libero_chain import DEFAULT_PROMPT_SLOTS, get_chain_tasks
from e5.train import atomic_torch_save, atomic_write_json, seed_everything
from e7.policy_server import SHIFT_OFFSET as CHAIN_SHIFT_OFFSET
from e7.train import get_cosine_schedule_with_min_ratio
from e20.run_eval_suite import _ensure_libero_cfg
from e21.policy_server import E21UnixServer
from e24.donor_tables import cyclic_pad_to_k
from e29 import LIBERO_PYTHON
from e30 import get_combo_test_tasks
from e30.eval_combination_cl import SHIFT_OFFSET as COMBO_SHIFT_OFFSET

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d0_2_fix.policy import OnlineDINOv2P4x4Encoder

from exp_d.d5_2 import (
    ACTION_DIM_10D,
    ACTION_HORIZON,
    CHAIN_TOTAL_STEPS,
    CHAIN_VAL_EVERY,
    COMBO_CLIP_CACHE_DIR,
    COMBO_TOTAL_STEPS,
    COMBO_VAL_EVERY,
    COND_PROJ_DIM,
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
    NUM_PATCHES_4X4,
    NUM_SPATIAL_TOKENS,
    READER_DIM,
    READER_HEADS,
    READER_LAYERS,
    TEMPORAL_STRIDE_S4,
    UNET_DOWN_DIMS,
)
from exp_d.d5_2.policy import Q4RawS4Policy, load_q4_raw_s4_policy_from_ckpt
from exp_d.d5_2.train_policy import evaluate_validation

from exp_d.d5_2.native5hz import (
    NATIVE5HZ_ARMS,
    arm_5hz_cache_path,
    arm_eval_dir,
    arm_policy_dir,
    arm_pretrain_dir,
    ensure_native5hz_dirs,
)
from exp_d.d5_2.native5hz.model import load_frozen_native5hz_encoder
from exp_d.d5_2.native5hz.pretrain import export_native5hz_cache


class Native5HzS5Bank:
    """GPU-resident 5% S5 bank loading pre-exported non-overlapping Native-5Hz `(L_s4, 32, 768)` features."""

    def __init__(
        self,
        *,
        arm: str,
        benchmark: str,
        seed: int = DEFAULT_SEED,
        device: torch.device = torch.device("cuda:0"),
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        self_ratio: float = DEFAULT_SELF_RATIO,
    ):
        assert arm in NATIVE5HZ_ARMS
        assert benchmark in ("combination", "chain")
        self.arm = str(arm)
        self.benchmark = str(benchmark)
        self.seed = int(seed)
        self.device = device
        self.self_ratio = float(self_ratio)

        t0 = time.monotonic()
        bm_meta = load_benchmark_metadata_and_actions(benchmark)
        self.episodes: List[Dict[str, Any]] = bm_meta["episodes"]
        self.num_episodes = len(self.episodes)
        self.ep_id_base = int(bm_meta["ep_id_base"])
        self.kept_train_episode_ids: List[int] = list(bm_meta["s5_local_eps"])
        self.val_episode_ids: List[int] = list(bm_meta["val_local_eps"])
        self.action_normalizer: ActionNormalizer = bm_meta["action_normalizer"]
        ep_lengths_20hz: np.ndarray = bm_meta["ep_lengths"]
        act_offsets_all: np.ndarray = bm_meta["act_offsets"]
        act_strict_all: np.ndarray = bm_meta["actions_10d_strict"]

        needed_eps = sorted(set(self.kept_train_episode_ids) | set(self.val_episode_ids))

        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, benchmark=benchmark)
        self.s4_feats, loc_gid = idx.load_episodes_to_gpu(
            [self.ep_id_base + e for e in needed_eps], device=device
        )

        cpath = arm_5hz_cache_path(arm, benchmark, seed)
        if not cpath.is_file():
            export_native5hz_cache(arm, benchmark, seed=seed, device=device, p4x4_cache_dir=p4x4_cache_dir)
        pl = torch.load(cpath, map_location="cpu", weights_only=False)
        self.demo_feats = pl["feats_5hz"].to(device)  # (total_s4, 32, 768) fp16
        ep_spans: Dict[int, Tuple[int, int]] = pl["ep_spans"]
        del pl

        s4_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        s4_lens = np.zeros(self.num_episodes, dtype=np.int32)
        demo_offs = np.full(self.num_episodes, -1, dtype=np.int64)
        demo_lens = np.zeros(self.num_episodes, dtype=np.int32)
        ep_lens_20 = np.zeros(self.num_episodes, dtype=np.int32)
        act_offs_compact = np.full(self.num_episodes, -1, dtype=np.int64)

        total_act_frames = sum(int(ep_lengths_20hz[e]) for e in needed_eps)
        compact_actions = np.empty((total_act_frames, 10), dtype=np.float32)

        cur_a = 0
        for ep in needed_eps:
            gid = self.ep_id_base + ep
            off_s4, len_s4 = loc_gid[gid]
            off_e, len_e = ep_spans[gid]
            assert off_s4 == off_e and len_s4 == len_e, f"Span mismatch gid={gid}"
            T20 = int(ep_lengths_20hz[ep])
            s4_offs[ep] = off_s4
            s4_lens[ep] = len_s4
            demo_offs[ep] = off_e
            demo_lens[ep] = len_e
            ep_lens_20[ep] = T20
            a_off = int(act_offsets_all[ep])
            compact_actions[cur_a : cur_a + T20] = act_strict_all[a_off : a_off + T20]
            act_offs_compact[ep] = cur_a
            cur_a += T20

        self.s4_offsets = torch.from_numpy(s4_offs).to(device)
        self.s4_lengths = torch.from_numpy(s4_lens.astype(np.int64)).to(device)
        self.demo_offsets = torch.from_numpy(demo_offs).to(device)
        self.demo_lengths = torch.from_numpy(demo_lens.astype(np.int64)).to(device)
        self.ep_lengths_20hz = torch.from_numpy(ep_lens_20.astype(np.int64)).to(device)
        self.action_offsets = torch.from_numpy(act_offs_compact).to(device)
        self.actions_10d = torch.from_numpy(compact_actions).to(device)
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)

        s5_dlens = [int(demo_lens[e]) for e in self.kept_train_episode_ids]
        self.demo_stats = {
            "arm": arm,
            "s5_min_steps": int(min(s5_dlens)),
            "s5_median_steps": int(np.median(s5_dlens)),
            "s5_max_steps": int(max(s5_dlens)),
            "s5_median_tokens": int(np.median(s5_dlens)) * NUM_SPATIAL_TOKENS,
        }

        kept_set = set(self.kept_train_episode_ids)
        self.train_cross_donors: Dict[int, np.ndarray] = {}
        if benchmark == "combination":
            s5_split = json.loads((COMBO_CLIP_CACHE_DIR / "s5_split.json").read_text())
            for _, ep_list in s5_split["s5_by_task"].items():
                ep_sorted = sorted(int(x) for x in ep_list)
                for q in ep_sorted:
                    others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
                    self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)
        else:
            by_task_s5: Dict[str, List[int]] = defaultdict(list)
            for ep in sorted(kept_set):
                by_task_s5[self.episodes[ep]["task"]].append(ep)
            for _, ep_list in by_task_s5.items():
                ep_sorted = sorted(int(x) for x in ep_list)
                for q in ep_sorted:
                    others = np.array([d for d in ep_sorted if d != q], dtype=np.int32)
                    self.train_cross_donors[q] = cyclic_pad_to_k(others, k=8)

        tr_ep_l, tr_k_l = [], []
        for ep in self.kept_train_episode_ids:
            T20 = int(ep_lengths_20hz[ep])
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            tr_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            tr_k_l.append(ks)
        self.train_episodes = np.concatenate(tr_ep_l)
        self.train_ks = np.concatenate(tr_k_l)

        val_ep_l, val_k_l = [], []
        for ep in self.val_episode_ids:
            T20 = int(ep_lengths_20hz[ep])
            fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
            ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
            val_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
            val_k_l.append(ks)
        self.val_episodes = np.concatenate(val_ep_l)
        self.val_ks = np.concatenate(val_k_l)

        by_task_val: Dict[str, List[int]] = defaultdict(list)
        for ep in self.val_episode_ids:
            by_task_val[self.episodes[ep]["task"]].append(ep)
        val_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_val.values():
            if len(eps_t) < 2:
                continue
            arr = np.array(eps_t, dtype=np.int32)
            for ep in eps_t:
                val_cross_donors[ep] = arr[arr != ep]

        self.val_valid_cross_mask = np.array(
            [int(ep) in val_cross_donors for ep in self.val_episodes], dtype=bool
        )
        n_v = len(self.val_episodes)
        self.val_cross_a = np.full(n_v, -1, dtype=np.int32)
        self.val_wrong_demos = np.full(n_v, -1, dtype=np.int32)
        val_tasks = sorted(by_task_val.keys())
        task_next = {t: val_tasks[(i + 1) % len(val_tasks)] for i, t in enumerate(val_tasks)}
        vrng = np.random.default_rng(12345)
        for i in range(n_v):
            ep = int(self.val_episodes[i])
            pool = val_cross_donors.get(ep)
            if pool is not None and len(pool) > 0:
                self.val_cross_a[i] = int(pool[vrng.integers(0, len(pool))])
            wpool = by_task_val[task_next[self.episodes[ep]["task"]]]
            self.val_wrong_demos[i] = int(wpool[vrng.integers(0, len(wpool))])

        valid_raw = np.flatnonzero(self.val_valid_cross_mask)
        perm_rng = np.random.default_rng(202630)
        self._val_eval_order = valid_raw[perm_rng.permutation(len(valid_raw))]

        vram_gb = (self.s4_feats.nbytes + self.demo_feats.nbytes + self.actions_10d.nbytes) / 1e9
        print(
            f"[Native5HzBank:{arm}/{benchmark}] Ready in {time.monotonic()-t0:.1f}s | "
            f"med_steps={self.demo_stats['s5_median_steps']} (med_tok={self.demo_stats['s5_median_tokens']}) | "
            f"VRAM={vram_gb:.2f} GB",
            flush=True,
        )

    def num_val_cross_samples(self) -> int:
        return len(self._val_eval_order)

    def _gather_batch(self, q_eps: np.ndarray, q_ks: np.ndarray, demo_eps: np.ndarray) -> Dict[str, torch.Tensor]:
        dev = self.device
        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_k_t = torch.from_numpy(q_ks.astype(np.int64)).to(dev, non_blocking=True)
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)

        q_off = self.s4_offsets[q_ep_t]
        k_prev = (q_k_t - 1).clamp_min(0)
        obs_4x4 = torch.stack(
            [self.s4_feats[q_off + k_prev], self.s4_feats[q_off + q_k_t]], dim=1
        ).float()

        d_offs = self.demo_offsets[d_ep_t]
        d_lens = self.demo_lengths[d_ep_t]
        L_max = int(d_lens.max().item())
        s_pos = torch.arange(L_max, device=dev, dtype=torch.long)[None, :]
        chunk_pad_mask = s_pos >= d_lens[:, None]
        safe_s = torch.minimum(s_pos, (d_lens - 1)[:, None])
        gather_idx = d_offs[:, None] + safe_s

        demo_in = self.demo_feats[gather_idx].float()
        demo_in = demo_in.masked_fill(chunk_pad_mask[:, :, None, None], 0.0)

        a_off = self.action_offsets[q_ep_t]
        q_len20 = self.ep_lengths_20hz[q_ep_t]
        t20 = q_k_t * TEMPORAL_STRIDE_S4
        a_steps = torch.minimum(t20[:, None] + self._act_offs[None, :], (q_len20 - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        return {
            "obs_4x4": obs_4x4,
            "precomputed_demo_768": demo_in,
            "chunk_pad_mask": chunk_pad_mask,
            "actions_10d": actions_10d,
        }

    def sample_epoch_schedule(self, pass_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng([self.seed, int(pass_idx), 6262])
        n = len(self.train_episodes)
        order = rng.permutation(n)
        eps = self.train_episodes[order]
        is_self = rng.random(n) < self.self_ratio
        demos = np.empty(n, dtype=np.int32)
        for i in range(n):
            ep = int(eps[i])
            if is_self[i] or (ep not in self.train_cross_donors):
                demos[i] = ep
            else:
                pool = self.train_cross_donors[ep]
                demos[i] = int(pool[rng.integers(0, len(pool))])
        return order, demos, is_self

    def iter_fixed_step_batches(
        self, total_steps: int, batch_size: int
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        step = 0
        pass_idx = 0
        while step < total_steps:
            order, demos, _ = self.sample_epoch_schedule(pass_idx)
            n = len(order)
            n_full = n // batch_size
            for b in range(n_full):
                if step >= total_steps:
                    break
                lo = b * batch_size
                hi = lo + batch_size
                idx = order[lo:hi]
                batch = self._gather_batch(self.train_episodes[idx], self.train_ks[idx], demos[lo:hi])
                step += 1
                yield step, pass_idx, batch
            pass_idx += 1

    def iter_val_batches(
        self, mode: str, batch_size: int, *, max_samples: Optional[int] = None
    ) -> Iterator[Dict[str, torch.Tensor]]:
        valid_idx = self._val_eval_order
        if max_samples is not None:
            valid_idx = valid_idx[: min(int(max_samples), len(valid_idx))]
        if mode == "cross_a":
            demos = self.val_cross_a[valid_idx]
        elif mode == "self":
            demos = self.val_episodes[valid_idx]
        elif mode == "wrong_demo":
            demos = self.val_wrong_demos[valid_idx]
        else:
            raise ValueError(f"Unknown val mode={mode!r}")

        for lo in range(0, len(valid_idx), batch_size):
            hi = min(lo + batch_size, len(valid_idx))
            idx = valid_idx[lo:hi]
            yield self._gather_batch(self.val_episodes[idx], self.val_ks[idx], demos[lo:hi])


def _slice_batch(batch: Dict[str, torch.Tensor], lo: int, hi: int) -> Dict[str, torch.Tensor]:
    return {k: v[lo:hi] for k, v in batch.items()}


def run_train(args: argparse.Namespace) -> Path:
    out_dir = args.out_dir if args.out_dir is not None else arm_policy_dir(args.arm, args.benchmark, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "train_summary.json"
    best_path = out_dir / "best.pt"
    if summary_path.is_file() and best_path.is_file() and not args.overwrite:
        print(f"[Native5Hz Train] Skipping completed {args.arm}/{args.benchmark} ({out_dir})", flush=True)
        return best_path

    lock_f = open(out_dir / ".train.lock", "w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"[Native5Hz Train] Already running on another GPU ({out_dir}), skipping.", flush=True)
        lock_f.close()
        return best_path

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
        else (128 if args.benchmark == "chain" else 256)
    )
    assert args.batch_size % micro_bs == 0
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

    bank = Native5HzS5Bank(
        arm=args.arm,
        benchmark=args.benchmark,
        seed=args.seed,
        device=device,
        p4x4_cache_dir=DINOV2_P4X4_CACHE_DIR,
        self_ratio=args.self_ratio,
    )
    policy = Q4RawS4Policy(
        action_normalizer=bank.action_normalizer,
        latent_slots=NUM_SPATIAL_TOKENS,
        reader_dim=READER_DIM,
        reader_heads=READER_HEADS,
        reader_layers=READER_LAYERS,
        cond_proj_dim=COND_PROJ_DIM,
        unet_down_dims=UNET_DOWN_DIMS,
        dropout=args.dropout,
        use_query_in_norm=True,
        use_demo_in_norm=True,
        demo_alpha_init=DEFAULT_ALPHA_M_INIT,
        use_qk_rmsnorm=True,
        max_params_limit=MAX_PARAMS_LIMIT,
    ).to(device)

    ps = policy.parameter_summary()
    assert ps["total_trainable"] == 37_540_587, f"Expected exact 37,540,587 params, got {ps['total_trainable']}"
    print(
        f"[Native5Hz Train:{args.arm}/{args.benchmark}] trainable={ps['total_trainable']:,} "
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

    cfg: Dict[str, Any] = {
        "exp": "d5_2_native_5hz_downstream",
        "arm": args.arm,
        "label": NATIVE5HZ_ARMS[args.arm]["label"],
        "encoder_ckpt": str(arm_pretrain_dir(args.arm, args.seed) / "encoder_ema.pt"),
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
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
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
                    policy_kind="q4_raw_s4",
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
                    atomic_torch_save(
                        {
                            "step": int(step),
                            "pass_idx": int(pass_idx),
                            "config": cfg,
                            "action_normalizer": {
                                "scale": bank.action_normalizer.scale.detach().cpu(),
                                "offset": bank.action_normalizer.offset.detach().cpu(),
                            },
                            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                            "val_metrics": val_m,
                        },
                        best_path,
                    )
                if step == total_steps:
                    atomic_torch_save(
                        {
                            "step": int(step),
                            "pass_idx": int(pass_idx),
                            "config": cfg,
                            "action_normalizer": {
                                "scale": bank.action_normalizer.scale.detach().cpu(),
                                "offset": bank.action_normalizer.offset.detach().cpu(),
                            },
                            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
                            "val_metrics": val_m,
                        },
                        out_dir / "final.pt",
                    )
            finally:
                ema.restore(trainable_params)
                policy.train()

            rec = {"step": int(step), "pass_idx": int(pass_idx), **val_m, "is_best": bool(is_best)}
            val_history.append(rec)
            last_val_metrics = dict(val_m)
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

            print(
                f"  [VAL @{step:5d}] cross={val_m['val_cross_mse10']:.5f} (best={best_val_mse:.5f}@{best_step}) "
                f"W/C={val_m['wrong_over_cross']:.3f}x ND/C={val_m['no_demo_over_cross']:.3f}x "
                f"grip={val_m['val_cross_grip_acc']*100:.2f}% max_w={val_m['val_mean_max_w']:.4f} "
                f"sink={val_m['val_sink_mass']:.4f} ({time.monotonic()-t_v0:.1f}s){' *BEST*' if is_best else ''}",
                flush=True,
            )

    wall_s = time.monotonic() - t_start
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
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
        f"[Native5Hz Train DONE] {args.arm}/{args.benchmark} "
        f"best_cross={best_val_mse:.5f}@{best_step} W/C={best_val_metrics.get('wrong_over_cross')} "
        f"wall={wall_s/60:.1f}m peak={peak_gb:.2f} GiB -> {best_path}",
        flush=True,
    )
    return best_path


class Native5HzBatchedEngine:
    """Online MuJoCo batched inference engine for Native-5Hz frozen encoders + Q4RawS4Policy."""

    def __init__(
        self,
        *,
        arm: str,
        benchmark: str,
        checkpoint: Path,
        prompt_mode: str,
        device: torch.device,
        seed: int = DEFAULT_SEED,
        exec_horizon: int = EXEC_HORIZON,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        diag_out_path: Optional[Path] = None,
        use_bf16: bool = True,
        run_b1_bench: bool = False,
    ):
        assert arm in NATIVE5HZ_ARMS
        assert benchmark in ("combination", "chain")
        assert prompt_mode in ("default", "shifted", "counterfactual", "no_demo")
        self.arm = str(arm)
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
        self.policy, self.payload = load_q4_raw_s4_policy_from_ckpt(self.checkpoint, device=device)

        enc_ckpt = Path(self.payload["config"]["encoder_ckpt"])
        if not enc_ckpt.is_file():
            enc_ckpt = arm_pretrain_dir(arm, seed) / "encoder_ema.pt"
        self.behavior_encoder, _ = load_frozen_native5hz_encoder(enc_ckpt, device=device)

        self.prompt_pre: Dict[Tuple[int, int], torch.Tensor] = {}
        self.prompt_encode_ms_per_ep: float = 0.0
        self._preencode_all_prompts()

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
            f"[Native5Hz Server:{arm}/{benchmark} H={self.exec_horizon}] "
            f"Ready ckpt={self.checkpoint.name} mode={prompt_mode} "
            f"prompts={len(self.prompt_pre)} (steps={min(lens)}..{max(lens)}, {self.prompt_encode_ms_per_ep:.2f} ms/ep) "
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

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_enc = time.monotonic()
        for ti, slot, rec in jobs:
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr = np.array(mm_cache[pf][off : off + ln], dtype=np.float16, copy=True)
            s4_t = torch.from_numpy(arr)
            p_m = self.behavior_encoder.encode_s4_episode_to_5hz(s4_t, batch_chunks=128, use_bf16=True).half().float().to(self.device)
            with amp_ctx:
                pre_d = self.policy.project_demo_tokens(p_m.unsqueeze(0), chunk_pad_mask=None).squeeze(0)
            self.prompt_pre[(ti, slot)] = pre_d.float().contiguous()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.prompt_encode_ms_per_ep = (time.monotonic() - t_enc) / max(len(jobs), 1) * 1000.0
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
                    obs, chunk_pad_mask=mask, precomputed_demo=m, init_noise=z0, no_demo=False, need_weights=True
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
            "benchmark": self.benchmark,
            "prompt_mode": self.prompt_mode,
            "exec_horizon": self.exec_horizon,
            "checkpoint": str(self.checkpoint),
            "prompt_encode_ms_per_ep": round(self.prompt_encode_ms_per_ep, 3),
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
            "gpu_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu",
        }
        self.diag_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.diag_out_path.with_name(f".{self.diag_out_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.diag_out_path)

    @torch.inference_mode()
    def predict_batch(self, items: List[Tuple[int, int, int, int, np.ndarray]]) -> List[Tuple[np.ndarray, float, float]]:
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
        self._diag_dinov2_ms_sum += (t1 - t0) * 1000.0
        self._diag_policy_ms_sum += (t2 - t1) * 1000.0
        self._diag_total_ms_sum += (t2 - t0) * 1000.0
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
        print(f"[Native5Hz Eval] Skipping completed {args.arm}/{args.benchmark} [{proto}] ({out_dir})", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sock_path = Path(
        f"/tmp/d52_n5hz_{args.arm}_{args.benchmark}_h{args.exec_horizon}_{proto}_{os.getpid()}.sock"
    )
    if sock_path.exists():
        sock_path.unlink()

    diag_path = out_dir / "server_diagnostics.json"
    srv_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--role", "server",
        "--arm", args.arm,
        "--benchmark", args.benchmark,
        "--checkpoint", str(ckpt),
        "--seed", str(args.seed),
        "--exec-horizon", str(args.exec_horizon),
        "--socket", str(sock_path),
        "--prompt-mode", proto,
        "--max-batch", str(args.max_batch),
        "--diag-out", str(diag_path),
    ]
    if proto == "default":
        srv_cmd.append("--run-b1-bench")

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
    srv_env["MPLCONFIGDIR"] = f"/tmp/mpl_n5hz_g{args.egl_id}"
    srv_log = out_dir / "server.log"
    with open(srv_log, "w") as f_log:
        srv_proc = subprocess.Popen(srv_cmd, cwd=str(REPO_ROOT), env=srv_env, stdout=f_log, stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        while not sock_path.exists():
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Native5Hz server exited early (code={srv_proc.returncode}); check {srv_log}")
            if time.monotonic() - t0 > 600:
                raise TimeoutError(f"Native5Hz server timed out creating socket {sock_path}")
            time.sleep(0.25)

        eval_env = os.environ.copy()
        eval_env["PYTHONPATH"] = f"{REPO_ROOT}:{EXP_ROOT}"
        eval_env["CUDA_VISIBLE_DEVICES"] = ""
        eval_env["MUJOCO_GL"] = "egl"
        eval_env["MUJOCO_EGL_DEVICE_ID"] = str(args.egl_id)
        eval_env["LIBERO_CONFIG_PATH"] = str(libero_cfg_dir)
        eval_env["PYOPENGL_PLATFORM"] = "egl"
        eval_env["MPLCONFIGDIR"] = f"/tmp/mpl_n5hz_g{args.egl_id}"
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
        tag = f"d52_n5hz_{args.arm}_h{args.exec_horizon}"
        workers_script = Path(__file__).resolve().parent.parent / "eval_workers.py"
        eval_cmd = [
            str(LIBERO_PYTHON), "-u", str(workers_script),
            "--benchmark", args.benchmark,
            "--socket", str(sock_path),
            "--output", str(out_dir),
            "--prompt-mode", proto,
            "--exec-horizon", str(args.exec_horizon),
            "--tag", tag,
            "--checkpoint", str(ckpt),
            "--seed", str(args.seed),
            "--n-queries", str(nq),
            "--workers", str(args.workers),
            "--shard-size", str(args.shard_size),
            "--seed-base", str(seed_base),
            "--egl-id", str(args.egl_id),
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
    p.add_argument("--role", type=str, required=True, choices=("train", "server", "eval", "train_and_eval"))
    p.add_argument("--arm", type=str, required=True, choices=tuple(NATIVE5HZ_ARMS.keys()))
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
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

    ensure_native5hz_dirs()

    if args.role == "train":
        run_train(args)
        return

    if args.role == "server":
        assert args.socket is not None
        ckpt = args.checkpoint if args.checkpoint is not None else (arm_policy_dir(args.arm, args.benchmark, args.seed) / "best.pt")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        engine = Native5HzBatchedEngine(
            arm=args.arm,
            benchmark=args.benchmark,
            checkpoint=ckpt,
            prompt_mode=args.prompt_mode,
            device=device,
            seed=args.seed,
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
        if not (ckpt.parent / "train_summary.json").is_file():
            print(f"[Native5Hz] Training owned by another GPU ({ckpt.parent}); exiting cleanly.", flush=True)
            return
    else:
        ckpt = args.checkpoint if args.checkpoint is not None else (arm_policy_dir(args.arm, args.benchmark, args.seed) / "best.pt")
        assert ckpt.is_file(), f"Missing checkpoint: {ckpt}"

    eval_root = args.eval_root if args.eval_root is not None else arm_eval_dir(args.arm, args.benchmark, args.exec_horizon, args.seed)
    for proto in args.protocols:
        print(
            f"=== [Native5Hz Eval] {args.arm}/{args.benchmark} H={args.exec_horizon} [{proto}] "
            f"(egl={args.egl_id}, workers={args.workers}) ===",
            flush=True,
        )
        run_protocol_eval(args, ckpt, eval_root, proto)


if __name__ == "__main__":
    main()
