"""E20 GPU-Resident Transfer Data Bank (zero disk cache per encoder, strict anti-leakage).

Reuses:
  - `e5/outputs/cache/`: `episodes.json`, `actions_10d.npy`, `action_offsets.npy`,
    `action_normalizer.pt`, `query_ep_offsets.npy`, `query_frame_nums.npy`
  - `e9/outputs/dense_clip_cache/`: `frame_features.npy` (20Hz dual CLIP fp16),
    `frame_offsets.npy`, `ep_lengths.npy`
  - `e9/outputs/stage2_direct/cache/`: shared visual anchor keys `mem_h.npy`,
    `mem_offsets.npy`, `mem_lengths.npy`, `mem_anchor_steps.npy`

Computes `mem_b` (stride-16 Demo behavior latents, 1.4 GB fp16) and exact training-fold
centering stats `(z_mean, s_c)` on GPU in ~12 seconds per frozen encoder, and computes
training-only `z_self = E_frozen(V_{t:t+16}^Q)` on-the-fly under `torch.no_grad()`.

Strict Anti-Leakage Invariant:
  - `h_q` is constructed EXCLUSIVELY from frames `[max(0, t-1), t]` (ZERO future frames!).
  - `clip_rgb_q` (`V_{t:t+16}^Q`) is returned ONLY when `include_query_clip=True` (training
    and offline alignment diagnostics ONLY; never enters Reader, Adapter, or inference).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from e5.actions import ActionNormalizer

from . import (
    ACTION_HORIZON,
    DENSE_CACHE_DIR,
    E5_CACHE_DIR,
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    NUM_QUERY_TOKENS,
    STAGE2_MEM_H_DIR,
)
from .encoders import compute_mem_b_and_latent_stats


class E20TransferBank:
    """Fast GPU-resident data bank for E20 unified ICL policy training & offline validation."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        clip_cache_dir: Path = E5_CACHE_DIR,
        dense_cache_dir: Path = DENSE_CACHE_DIR,
        stage2_mem_dir: Path = STAGE2_MEM_H_DIR,
        device: torch.device = torch.device("cuda"),
        self_ratio: float = 0.025,
        seed: int = 42,
        use_bf16: bool = True,
    ):
        self.clip_cache_dir = Path(clip_cache_dir)
        self.dense_cache_dir = Path(dense_cache_dir)
        self.stage2_mem_dir = Path(stage2_mem_dir)
        self.device = device
        self.self_ratio = float(self_ratio)
        self.seed = int(seed)

        self.episodes = json.loads((self.clip_cache_dir / "episodes.json").read_text())
        self.num_episodes = len(self.episodes)

        norm_state = torch.load(
            self.clip_cache_dir / "action_normalizer.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.action_normalizer = ActionNormalizer(
            scale=norm_state["scale"], offset=norm_state["offset"]
        )

        # Load dense 20Hz dual-camera CLIP features (11 GB fp16) & action arrays
        frame_feats_np = np.load(self.dense_cache_dir / "frame_features.npy", allow_pickle=False)
        frame_offsets_np = np.load(self.dense_cache_dir / "frame_offsets.npy", allow_pickle=False)
        ep_lengths_np = np.load(self.dense_cache_dir / "ep_lengths.npy", allow_pickle=False)
        actions_10d_np = np.load(self.clip_cache_dir / "actions_10d.npy", allow_pickle=False)
        action_offsets_np = np.load(self.clip_cache_dir / "action_offsets.npy", allow_pickle=False)
        query_ep_offsets_np = np.load(self.clip_cache_dir / "query_ep_offsets.npy", allow_pickle=False)
        query_frame_nums_np = np.load(self.clip_cache_dir / "query_frame_nums.npy", allow_pickle=False)

        # Shared stride-16 Demo visual keys `mem_h` (1.4 GB fp16)
        mem_h_np = np.load(self.stage2_mem_dir / "mem_h.npy", allow_pickle=False)
        mem_offsets_np = np.load(self.stage2_mem_dir / "mem_offsets.npy", allow_pickle=False)
        mem_lengths_np = np.load(self.stage2_mem_dir / "mem_lengths.npy", allow_pickle=False)
        mem_anchor_steps_np = np.load(self.stage2_mem_dir / "mem_anchor_steps.npy", allow_pickle=False)

        self.ep_lengths_np = ep_lengths_np.astype(np.int32)
        self.frame_offsets_np = frame_offsets_np.astype(np.int64)
        self.action_offsets_np = action_offsets_np.astype(np.int64)
        self.query_ep_offsets_np = query_ep_offsets_np.astype(np.int64)
        self.query_frame_nums_np = query_frame_nums_np.astype(np.int32)
        self.mem_offsets_np = mem_offsets_np.astype(np.int64)
        self.mem_lengths_np = mem_lengths_np.astype(np.int32)
        self.mem_anchor_steps_np = mem_anchor_steps_np.astype(np.int32)

        # Map each memory row to its episode index & fold
        mem_anchor_eps = np.repeat(
            np.arange(self.num_episodes, dtype=np.int64), self.mem_lengths_np
        )
        ep_is_train = np.array([e["fold"] == "train" for e in self.episodes], dtype=bool)
        train_mem_mask = ep_is_train[mem_anchor_eps]

        # Move shared tensors onto GPU VRAM (~12.6 GB total)
        self.frame_features = torch.from_numpy(frame_feats_np).to(device)
        self.frame_offsets = torch.from_numpy(self.frame_offsets_np).to(device)
        self.ep_lengths = torch.from_numpy(self.ep_lengths_np.astype(np.int64)).to(device)
        self.actions_10d = torch.from_numpy(actions_10d_np).to(device)
        self.action_offsets = torch.from_numpy(self.action_offsets_np).to(device)
        self.mem_h = torch.from_numpy(mem_h_np).to(device)
        self.mem_offsets = torch.from_numpy(self.mem_offsets_np).to(device)
        self.mem_lengths = torch.from_numpy(self.mem_lengths_np.astype(np.int64)).to(device)

        # Compute frozen encoder's stride-16 `mem_b` (1.4 GB fp16) & exact train stats `(z_mean, s_c)`
        self.mem_b, self.z_mean, self.latent_std_s_c, self.latent_stats = (
            compute_mem_b_and_latent_stats(
                encoder,
                frame_features=self.frame_features,
                frame_offsets=self.frame_offsets,
                ep_lengths=self.ep_lengths,
                mem_anchor_eps=mem_anchor_eps,
                mem_anchor_steps=self.mem_anchor_steps_np,
                train_mem_mask=train_mem_mask,
                device=device,
                batch_size=1024,
                use_bf16=use_bf16,
            )
        )

        # Exact E6/E7/E9 train & val valid starts
        self.train_episodes, self.train_frames = self._collect_valid_starts("train")
        self.val_episodes, self.val_frames = self._collect_valid_starts("val")

        self.train_cross_donors = self._build_cross_donors("train")
        self.val_cross_donors = self._build_cross_donors("val")
        self.val_valid_cross_mask = np.array(
            [int(ep) in self.val_cross_donors for ep in self.val_episodes], dtype=bool
        )
        self.val_cross_a, self.val_cross_b, self.val_has_two_demos = (
            self._build_val_cross_assignments()
        )
        self.val_wrong_demos = self._build_wrong_demos(self.val_episodes)

        # Precompute offset helpers on GPU
        self._act_offs = torch.arange(ACTION_HORIZON, device=device, dtype=torch.long)
        self._clip_offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)

    def _collect_valid_starts(self, fold: str) -> Tuple[np.ndarray, np.ndarray]:
        ep_off = self.query_ep_offsets_np
        f_nums = self.query_frame_nums_np
        ep_list: List[np.ndarray] = []
        frame_list: List[np.ndarray] = []

        for ep_idx, row in enumerate(self.episodes):
            if row["fold"] != fold:
                continue
            lo, hi = int(ep_off[ep_idx]), int(ep_off[ep_idx + 1])
            ep_frames = f_nums[lo:hi]
            if len(ep_frames) == 0:
                continue
            prev_f = np.maximum(ep_frames - 1, 0)
            p0 = np.searchsorted(ep_frames, prev_f)
            valid = (p0 < len(ep_frames)) & (
                ep_frames[np.minimum(p0, len(ep_frames) - 1)] == prev_f
            )
            if not np.any(valid):
                continue
            v_frames = ep_frames[valid].astype(np.int32)
            ep_list.append(np.full(len(v_frames), ep_idx, dtype=np.int32))
            frame_list.append(v_frames)

        return np.concatenate(ep_list), np.concatenate(frame_list)

    def _build_cross_donors(self, fold: str) -> Dict[int, np.ndarray]:
        by_task: Dict[str, List[int]] = defaultdict(list)
        for i, row in enumerate(self.episodes):
            if row["fold"] == fold:
                by_task[row["task"]].append(i)
        donors: Dict[int, np.ndarray] = {}
        for eps in by_task.values():
            if len(eps) < 2:
                continue
            arr = np.array(eps, dtype=np.int32)
            for ep in eps:
                donors[ep] = arr[arr != ep]
        return donors

    def _build_val_cross_assignments(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.val_episodes)
        cross_a = np.full(n, -1, dtype=np.int32)
        cross_b = np.full(n, -1, dtype=np.int32)
        has_two = np.zeros(n, dtype=bool)
        rng = np.random.default_rng(self.seed + 777)
        for i in range(n):
            ep = int(self.val_episodes[i])
            pool = self.val_cross_donors.get(ep)
            if pool is None or len(pool) == 0:
                continue
            if len(pool) >= 2:
                chosen = rng.choice(pool, size=2, replace=False)
                cross_a[i] = int(chosen[0])
                cross_b[i] = int(chosen[1])
                has_two[i] = True
            else:
                cross_a[i] = int(pool[0])
                cross_b[i] = int(pool[0])
        return cross_a, cross_b, has_two

    def _build_wrong_demos(self, ep_arr: np.ndarray) -> np.ndarray:
        by_task: Dict[str, List[int]] = defaultdict(list)
        for i, row in enumerate(self.episodes):
            if row["fold"] == "val":
                by_task[row["task"]].append(i)
        tasks = sorted(by_task.keys())
        task_to_next = {t: tasks[(idx + 1) % len(tasks)] for idx, t in enumerate(tasks)}
        rng = np.random.default_rng(self.seed + 999)
        wrong = np.empty(len(ep_arr), dtype=np.int32)
        for i, ep in enumerate(ep_arr):
            nt = task_to_next[self.episodes[int(ep)]["task"]]
            pool = by_task[nt]
            wrong[i] = int(pool[rng.integers(0, len(pool))])
        return wrong

    def num_train_samples(self) -> int:
        return len(self.train_episodes)

    def num_val_cross_samples(self) -> int:
        return int(self.val_valid_cross_mask.sum())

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

        # 1. Gather Demo Behavior Memory `(h_mem, b_mem, mem_pad_mask)`
        d_lens = self.mem_lengths[d_ep_t]  # (B,)
        d_offs = self.mem_offsets[d_ep_t]  # (B,)
        M_max = int(d_lens.max().item())
        pos = torch.arange(M_max, device=dev, dtype=torch.long)[None, :]  # (1, M_max)
        mem_pad_mask = pos >= d_lens[:, None]  # (B, M_max) True=padded
        safe_pos = torch.minimum(pos, (d_lens - 1)[:, None])
        mem_idx = d_offs[:, None] + safe_pos  # (B, M_max)

        h_mem = self.mem_h[mem_idx].float()  # (B, M_max, 4, 768)
        b_mem = self.mem_b[mem_idx].float()  # (B, M_max, 4, 768)
        h_mem = h_mem.masked_fill(mem_pad_mask[:, :, None, None], 0.0)
        b_mem = b_mem.masked_fill(mem_pad_mask[:, :, None, None], 0.0)

        # 2. Gather Query current visual obs `h_q` STRICTLY from `[max(0, t-1), t]` (ZERO future!)
        q_off = self.frame_offsets[q_ep_t]
        f_prev = (q_fr_t - 1).clamp_min(0)
        h_q = torch.stack(
            [self.frame_features[q_off + f_prev], self.frame_features[q_off + q_fr_t]],
            dim=1,
        ).reshape(B, NUM_QUERY_TOKENS, EMBED_DIM).float()

        # 3. Gather GT 16-step 10D action chunk (clamped at episode end matching E5/E9)
        a_off = self.action_offsets[q_ep_t]
        q_len = self.ep_lengths[q_ep_t]
        a_steps = torch.minimum(q_fr_t[:, None] + self._act_offs[None, :], (q_len - 1)[:, None])
        actions_10d = self.actions_10d[a_off[:, None] + a_steps].float()  # (B, 16, 10)

        out: Dict[str, torch.Tensor] = {
            "h_mem": h_mem,
            "b_mem": b_mem,
            "mem_pad_mask": mem_pad_mask,
            "h_q": h_q,
            "actions_10d": actions_10d,
        }

        # 4. Training-only Query clip `V_{t:t+16}^Q` for computing alignment target `z_self`
        if include_query_clip:
            c_idx = q_fr_t[:, None] + self._clip_offs[None, :]  # (B, 16)
            clip_pad_mask = c_idx >= q_len[:, None]
            safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
            clip_rgb_q = self.frame_features[q_off[:, None] + safe_c].float()  # (B, 16, 2, 768)
            clip_rgb_q = clip_rgb_q.masked_fill(clip_pad_mask[:, :, None, None], 0.0)
            out["clip_rgb_q"] = clip_rgb_q
            out["clip_pad_mask_q"] = clip_pad_mask

        return out

    def sample_epoch_schedule(self, epoch: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact E7/E9 deterministic Cross/Self pairing schedule for `epoch` (97.5% Cross / 2.5% Self)."""
        rng = np.random.default_rng([self.seed, int(epoch), 6262])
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

    def iter_train_batches(
        self,
        epoch: int,
        batch_size: int,
        *,
        include_query_clip: bool = True,
        drop_last: bool = True,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        order, demos, _ = self.sample_epoch_schedule(epoch)
        n = len(order)
        n_steps = n // batch_size if drop_last else (n + batch_size - 1) // batch_size
        for s in range(n_steps):
            lo = s * batch_size
            hi = min(lo + batch_size, n)
            idx = order[lo:hi]
            yield self._gather_batch(
                self.train_episodes[idx],
                self.train_frames[idx],
                demos[lo:hi],
                include_query_clip=include_query_clip,
            )

    def iter_val_batches(
        self,
        mode: str,
        batch_size: int,
        *,
        max_samples: Optional[int] = None,
        include_query_clip: bool = True,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        """Deterministic validation iterator (`cross_a`, `self`, `wrong_demo`)."""
        valid_idx = np.flatnonzero(self.val_valid_cross_mask)
        if max_samples is not None:
            valid_idx = valid_idx[: min(int(max_samples), len(valid_idx))]
        if mode == "cross_a":
            demos = self.val_cross_a[valid_idx]
        elif mode == "cross_b":
            demos = self.val_cross_b[valid_idx]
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
