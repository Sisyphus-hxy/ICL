"""Unified GPU-Resident Transfer Bank for E30 Cross-Benchmark Downstream Policies.

Supports both Benchmark A (`combination`) and Benchmark B (`rlbench`), plus optional
`train_tasks_allowlist` / `val_tasks_allowlist` for RLBench 12->6 Held-Out Task BC!

Strict Scientific & Anti-Leakage Invariants:
  1. Frozen encoder stats `(z_mean, latent_std_s_c)` are computed strictly on unlabeled
     training-fold videos (zero val/test, zero actions).
  2. Downstream action supervision is strictly restricted to the stratified 5% `S5` subset
     (zero U95 actions, zero val/test episodes).
  3. Under the same `policy_seed`, `A_base` and `B_reuse` receive 100% BIT-IDENTICAL query
     starts, donor IDs, Cross/Self flags (97.5% Cross / 2.5% Self), and pass schedule.
  4. `h_q` uses strictly `[max(0, t-1), t]` (ZERO future frames); `clip_rgb_q` is used ONLY
     during training alignment loss / offline diagnostics, never at inference.
  5. Validation indices are deterministically stratified/shuffled across ALL val tasks so
     `ddim_max_samples=1024` uniformly evaluates every task (bit-identical for A vs B).
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from e5.actions import ActionNormalizer
from e20.encoders import compute_mem_b_and_latent_stats
from e24.donor_tables import cyclic_pad_to_k

from . import (
    ACTION_HORIZON,
    BEHAVIOR_STRIDE,
    EMBED_DIM,
    FIXED_DONOR_K,
    LOCAL_WINDOW_LEN,
    NUM_BEHAVIOR_TOKENS,
    NUM_QUERY_TOKENS,
)
from .cache_combination import COMBO_CACHE_DIR
from .cache_rlbench import RLBENCH_CACHE_DIR


def resolve_benchmark_cache(benchmark: str) -> Path:
    if benchmark == "combination":
        return COMBO_CACHE_DIR
    if benchmark == "rlbench":
        return RLBENCH_CACHE_DIR
    raise ValueError(f"Unknown benchmark={benchmark!r}; expected 'combination' or 'rlbench'")


class E30TransferBank:
    """GPU-resident data bank compatible with `e21.policy.E21Policy` and `e21.train.evaluate_offline_validation`."""

    def __init__(
        self,
        *,
        benchmark: str,
        encoder: nn.Module,
        device: torch.device = torch.device("cuda"),
        self_ratio: float = 0.025,
        seed: int = 42,
        use_bf16: bool = True,
        cache_train_z_self: bool = True,
        train_tasks_allowlist: Optional[Sequence[str]] = None,
        val_tasks_allowlist: Optional[Sequence[str]] = None,
        val_fold: str = "val",
        stride_starts: int = 1,
    ):
        self.benchmark = str(benchmark)
        self.cache_dir = resolve_benchmark_cache(benchmark)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)
        self.val_fold = str(val_fold)

        t0 = time.monotonic()
        self.episodes: List[Dict[str, Any]] = json.loads((self.cache_dir / "episodes.json").read_text())
        self.num_episodes = len(self.episodes)

        norm_state = torch.load(self.cache_dir / "action_normalizer.pt", map_location="cpu", weights_only=True)
        self.action_normalizer = ActionNormalizer(scale=norm_state["scale"], offset=norm_state["offset"])

        frame_feats_np = np.load(self.cache_dir / "frame_features.npy", allow_pickle=False)
        frame_offsets_np = np.load(self.cache_dir / "frame_offsets.npy", allow_pickle=False).astype(np.int64)
        ep_lengths_np = np.load(self.cache_dir / "ep_lengths.npy", allow_pickle=False).astype(np.int32)
        actions_10d_np = np.load(self.cache_dir / "actions_10d.npy", allow_pickle=False).astype(np.float32)

        self.ep_lengths_np = ep_lengths_np
        self.frame_offsets_np = frame_offsets_np
        self.action_offsets_np = frame_offsets_np  # 1-to-1 aligned per frame

        # Build stride-16 memory anchors `mem_h` across all episodes
        mem_anchor_eps_l: List[np.ndarray] = []
        mem_anchor_steps_l: List[np.ndarray] = []
        mem_lengths_np = np.empty(self.num_episodes, dtype=np.int32)
        for ei in range(self.num_episodes):
            T = int(ep_lengths_np[ei])
            steps = np.arange(0, T, int(BEHAVIOR_STRIDE), dtype=np.int32)
            mem_lengths_np[ei] = len(steps)
            mem_anchor_eps_l.append(np.full(len(steps), ei, dtype=np.int64))
            mem_anchor_steps_l.append(steps)

        mem_offsets_np = np.zeros(self.num_episodes + 1, dtype=np.int64)
        mem_offsets_np[1:] = np.cumsum(mem_lengths_np)
        mem_anchor_eps = np.concatenate(mem_anchor_eps_l)
        mem_anchor_steps = np.concatenate(mem_anchor_steps_l)
        self.mem_offsets_np = mem_offsets_np
        self.mem_lengths_np = mem_lengths_np
        self.mem_anchor_steps_np = mem_anchor_steps

        # Move dense features & actions onto GPU VRAM
        self.frame_features = torch.from_numpy(frame_feats_np).to(device)
        self.frame_offsets = torch.from_numpy(frame_offsets_np).to(device)
        self.ep_lengths = torch.from_numpy(ep_lengths_np.astype(np.int64)).to(device)
        self.actions_10d = torch.from_numpy(actions_10d_np).to(device)
        self.action_offsets = self.frame_offsets

        # Build `mem_h` (M_total, 4, 768) fp16 on GPU directly from frame_features
        a_ep_t = torch.from_numpy(mem_anchor_eps).to(device)
        a_st_t = torch.from_numpy(mem_anchor_steps.astype(np.int64)).to(device)
        a_prev_t = (a_st_t - 1).clamp_min(0)
        a_off = self.frame_offsets[a_ep_t]
        self.mem_h = (
            torch.stack([self.frame_features[a_off + a_prev_t], self.frame_features[a_off + a_st_t]], dim=1)
            .reshape(len(mem_anchor_eps), NUM_QUERY_TOKENS, EMBED_DIM)
            .contiguous()
        )
        self.mem_offsets = torch.from_numpy(mem_offsets_np).to(device)
        self.mem_lengths = torch.from_numpy(mem_lengths_np.astype(np.int64)).to(device)

        # Compute frozen encoder's `mem_b` and train-only `(z_mean, latent_std_s_c)`
        train_allow_set: Optional[Set[str]] = set(train_tasks_allowlist) if train_tasks_allowlist is not None else None
        ep_is_train = np.array(
            [
                e["fold"] == "train" and (train_allow_set is None or e["task"] in train_allow_set)
                for e in self.episodes
            ],
            dtype=bool,
        )
        train_mem_mask = ep_is_train[mem_anchor_eps]
        assert np.any(train_mem_mask), "No training episodes found for latent stats!"

        self.mem_b, self.z_mean, self.latent_std_s_c, self.latent_stats = compute_mem_b_and_latent_stats(
            encoder,
            frame_features=self.frame_features,
            frame_offsets=self.frame_offsets,
            ep_lengths=self.ep_lengths,
            mem_anchor_eps=mem_anchor_eps,
            mem_anchor_steps=mem_anchor_steps,
            train_mem_mask=train_mem_mask,
            device=device,
            batch_size=1024,
            use_bf16=use_bf16,
        )

        # Load S5 split & donor table (strictly 5% action-labeled episodes)
        table = torch.load(self.cache_dir / "s5_donor_table.pt", map_location="cpu", weights_only=False)
        assert not table.get("uses_u95_actions", True), "ANTI-LEAKAGE: table uses U95 actions!"
        raw_q_eps = [int(x) for x in np.asarray(table["query_ep_ids"]).tolist()]
        raw_donor_map: Dict[int, np.ndarray] = table["donor_map"]

        if train_allow_set is not None:
            kept_eps = [ep for ep in raw_q_eps if self.episodes[ep]["task"] in train_allow_set]
        else:
            kept_eps = raw_q_eps
        kept_set = set(kept_eps)
        self.kept_train_episode_ids = sorted(kept_eps)
        for ep in kept_eps:
            assert self.episodes[ep]["fold"] == "train", f"Non-train episode {ep} in S5!"

        self.train_cross_donors: Dict[int, np.ndarray] = {}
        for q in self.kept_train_episode_ids:
            donors = np.asarray(raw_donor_map[q], dtype=np.int32)
            assert len(donors) == FIXED_DONOR_K
            assert not np.any(donors == q), f"Self-match for query {q}"
            for d_ep in donors:
                assert int(d_ep) in kept_set, f"Donor {d_ep} outside kept S5 set!"
            self.train_cross_donors[q] = donors

        # Collect valid training starts from S5 episodes: frames [0 .. T-2] (clamped chunk at end)
        tr_ep_l, tr_fr_l = [], []
        for ep in self.kept_train_episode_ids:
            T = int(ep_lengths_np[ep])
            # Exclude only empty/1-frame episodes; valid starts match E5/E20 (0..T-2)
            fs = np.arange(0, max(1, T - 1), int(stride_starts), dtype=np.int32)
            tr_ep_l.append(np.full(len(fs), ep, dtype=np.int32))
            tr_fr_l.append(fs)
        self.train_episodes = np.concatenate(tr_ep_l)
        self.train_frames = np.concatenate(tr_fr_l)

        # Collect validation episodes & starts
        val_allow_set: Optional[Set[str]] = set(val_tasks_allowlist) if val_tasks_allowlist is not None else None
        val_ep_ids = [
            ei
            for ei, e in enumerate(self.episodes)
            if e["fold"] == self.val_fold and (val_allow_set is None or e["task"] in val_allow_set)
        ]
        # Hard anti-leakage assert: val episodes strictly disjoint from train episodes!
        assert not (set(val_ep_ids) & kept_set), "Val/Train episode overlap!"

        val_ep_l, val_fr_l = [], []
        for ep in val_ep_ids:
            T = int(ep_lengths_np[ep])
            # Stride 4 for compact, comprehensive validation starts across all tasks
            fs = np.arange(0, max(1, T - 1), 4, dtype=np.int32)
            val_ep_l.append(np.full(len(fs), ep, dtype=np.int32))
            val_fr_l.append(fs)
        self.val_episodes = np.concatenate(val_ep_l)
        self.val_frames = np.concatenate(val_fr_l)

        # Build val same-task cross donors & wrong-task donors strictly inside val_ep_ids
        by_task_val: Dict[str, List[int]] = defaultdict(list)
        for ep in val_ep_ids:
            by_task_val[self.episodes[ep]["task"]].append(ep)
        self.val_cross_donors: Dict[int, np.ndarray] = {}
        for eps_t in by_task_val.values():
            if len(eps_t) < 2:
                continue
            arr = np.array(eps_t, dtype=np.int32)
            for ep in eps_t:
                self.val_cross_donors[ep] = arr[arr != ep]

        self.val_valid_cross_mask = np.array(
            [int(ep) in self.val_cross_donors for ep in self.val_episodes], dtype=bool
        )
        n_v = len(self.val_episodes)
        self.val_cross_a = np.full(n_v, -1, dtype=np.int32)
        self.val_wrong_demos = np.full(n_v, -1, dtype=np.int32)
        val_tasks = sorted(by_task_val.keys())
        task_next = {t: val_tasks[(i + 1) % len(val_tasks)] for i, t in enumerate(val_tasks)}
        vrng = np.random.default_rng(12345)  # Fixed seed so val pairs are 100% identical across A/B & seeds
        for i in range(n_v):
            ep = int(self.val_episodes[i])
            pool = self.val_cross_donors.get(ep)
            if pool is not None and len(pool) > 0:
                self.val_cross_a[i] = int(pool[vrng.integers(0, len(pool))])
            nt = task_next[self.episodes[ep]["task"]]
            wpool = by_task_val[nt]
            self.val_wrong_demos[i] = int(wpool[vrng.integers(0, len(wpool))])

        # Deterministically permute valid val indices once so any `max_samples` covers all tasks uniformly
        valid_raw = np.flatnonzero(self.val_valid_cross_mask)
        perm_rng = np.random.default_rng(202630)
        self._val_shuffled_idx = valid_raw[perm_rng.permutation(len(valid_raw))]

        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)
        self._clip_offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)

        # Cache `train_z_self` on GPU for fast training alignment loss
        self.train_z_self: Optional[torch.Tensor] = None
        if cache_train_z_self:
            self.train_z_self = self._compute_train_z_self(encoder, use_bf16=use_bf16)

        print(
            f"[E30Bank:{self.benchmark}] Ready in {time.monotonic()-t0:.1f}s | "
            f"S5_eps={len(self.kept_train_episode_ids)} starts={len(self.train_episodes):,} | "
            f"val_eps={len(val_ep_ids)} val_starts={len(self._val_shuffled_idx):,} | "
            f"s_c={self.latent_std_s_c:.4f}",
            flush=True,
        )

    @torch.inference_mode()
    def _compute_train_z_self(self, encoder: nn.Module, *, batch_size: int = 2048, use_bf16: bool = True) -> torch.Tensor:
        dev = self.device
        out_dtype = torch.bfloat16 if (use_bf16 and dev.type == "cuda") else torch.float32
        n = len(self.train_episodes)
        z_gpu = torch.empty((n, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=out_dtype, device=dev)
        ep_t = torch.from_numpy(self.train_episodes.astype(np.int64)).to(dev)
        fr_t = torch.from_numpy(self.train_frames.astype(np.int64)).to(dev)
        amp_ctx = (
            torch.autocast(device_type=dev.type, dtype=torch.bfloat16)
            if (use_bf16 and dev.type == "cuda")
            else torch.autocast(device_type="cpu", enabled=False)
        )
        encoder.eval()
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            q_ep = ep_t[s:e]
            q_fr = fr_t[s:e]
            q_off = self.frame_offsets[q_ep]
            q_len = self.ep_lengths[q_ep]
            c_idx = q_fr[:, None] + self._clip_offs[None, :]
            pad_mask = c_idx >= q_len[:, None]
            safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
            clip_rgb = self.frame_features[q_off[:, None] + safe_c].float()
            clip_rgb = clip_rgb.masked_fill(pad_mask[:, :, None, None], 0.0)
            with amp_ctx:
                z = encoder(clip_rgb, clip_pad_mask=pad_mask)
            z_gpu[s:e] = z.to(dtype=out_dtype)
        return z_gpu

    def num_train_samples(self) -> int:
        return len(self.train_episodes)

    def num_val_cross_samples(self) -> int:
        return len(self._val_shuffled_idx)

    def _gather_batch(
        self,
        q_eps: np.ndarray,
        q_frames: np.ndarray,
        demo_eps: np.ndarray,
        *,
        include_query_clip: bool,
    ) -> Dict[str, torch.Tensor]:
        B = len(q_eps)
        dev = self.device
        q_ep_t = torch.from_numpy(q_eps.astype(np.int64)).to(dev, non_blocking=True)
        q_fr_t = torch.from_numpy(q_frames.astype(np.int64)).to(dev, non_blocking=True)
        d_ep_t = torch.from_numpy(demo_eps.astype(np.int64)).to(dev, non_blocking=True)

        d_lens = self.mem_lengths[d_ep_t]
        d_offs = self.mem_offsets[d_ep_t]
        M_max = int(d_lens.max().item())
        pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]
        mem_pad_mask = pos >= d_lens[:, None]
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos

        h_mem = self.mem_h[mem_idx].float().masked_fill(mem_pad_mask[:, :, None, None], 0.0)
        b_mem = self.mem_b[mem_idx].float().masked_fill(mem_pad_mask[:, :, None, None], 0.0)

        q_off = self.frame_offsets[q_ep_t]
        f_prev = (q_fr_t - 1).clamp_min(0)
        h_q = torch.stack(
            [self.frame_features[q_off + f_prev], self.frame_features[q_off + q_fr_t]],
            dim=1,
        ).reshape(B, NUM_QUERY_TOKENS, EMBED_DIM).float()

        a_off = self.action_offsets[q_ep_t]
        q_len = self.ep_lengths[q_ep_t]
        a_steps = torch.minimum(q_fr_t[:, None] + self._act_offs[None, :], (q_len - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()

        out: Dict[str, torch.Tensor] = {
            "h_mem": h_mem,
            "b_mem": b_mem,
            "mem_pad_mask": mem_pad_mask,
            "h_q": h_q,
            "actions_10d": actions_10d,
        }
        if include_query_clip:
            c_idx = q_fr_t[:, None] + self._clip_offs[None, :]
            clip_pad_mask = c_idx >= q_len[:, None]
            safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
            clip_rgb_q = self.frame_features[q_off[:, None] + safe_c].float()
            clip_rgb_q = clip_rgb_q.masked_fill(clip_pad_mask[:, :, None, None], 0.0)
            out["clip_rgb_q"] = clip_rgb_q
            out["clip_pad_mask_q"] = clip_pad_mask
        return out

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
        self,
        total_steps: int,
        batch_size: int,
        *,
        include_query_clip: bool = False,
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        """Yield `(global_step, pass_idx, batch)` for exact `total_steps`, bit-identical for A vs B."""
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
                batch = self._gather_batch(
                    self.train_episodes[idx],
                    self.train_frames[idx],
                    demos[lo:hi],
                    include_query_clip=include_query_clip,
                )
                if self.train_z_self is not None:
                    idx_t = torch.from_numpy(idx.astype(np.int64)).to(self.device, non_blocking=True)
                    batch["z_self"] = self.train_z_self[idx_t].float()
                step += 1
                yield step, pass_idx, batch
            pass_idx += 1

    def iter_val_batches(
        self,
        mode: str,
        batch_size: int,
        *,
        max_samples: Optional[int] = None,
        include_query_clip: bool = True,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        valid_idx = self._val_shuffled_idx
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
            yield self._gather_batch(
                self.val_episodes[idx],
                self.val_frames[idx],
                demos[lo:hi],
                include_query_clip=include_query_clip,
            )
