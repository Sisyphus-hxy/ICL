"""Pure-RGB Visual Clip Bank & Paired Batch Sampler for DEX1 Pretraining.

STRICT ZERO-LEAKAGE GUARANTEE:
  - Reads ONLY `dex1/cache/visual/` (`cls_feats.npy`, `spatial_feats.npy`, `ep_offsets.npy`,
    `ep_lengths.npy`, `ep_splits.npy`).
  - NEVER reads `dex1/cache/eval_only/`, actions, states, task names, or prompts!
  - `ep_splits`: 0=train, 1=val, 2=test_id, 3=test_unseen.
  - Pretraining loads ONLY split 0 (`train`) and split 1 (`val`) into GPU/CPU memory;
    test splits (2, 3) are untouched during pretraining!
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from . import VISUAL_CACHE_DIR, WINDOW_LEN


class PureVisualClipBank:
    """Fast GPU/CPU bank for synchronized 3-view DINOv3 global + 4x4 spatial clips."""

    def __init__(
        self,
        visual_cache_dir: Path = VISUAL_CACHE_DIR,
        *,
        splits_to_load: Tuple[int, ...] = (0, 1),  # default: train + val ONLY!
        device: torch.device = torch.device("cpu"),
        gpu_resident: bool = True,
        window_len: int = WINDOW_LEN,
        val_stride: int = 8,
    ):
        self.visual_cache_dir = Path(visual_cache_dir)
        self.device = device
        self.storage_device = device if (gpu_resident and device.type == "cuda") else torch.device("cpu")
        self.window_len = int(window_len)

        ep_offsets_full = np.load(self.visual_cache_dir / "ep_offsets.npy")
        ep_lengths_full = np.load(self.visual_cache_dir / "ep_lengths.npy")
        ep_splits_full = np.load(self.visual_cache_dir / "ep_splits.npy")

        cls_mm = np.load(self.visual_cache_dir / "cls_feats.npy", mmap_mode="r")
        sp_mm = np.load(self.visual_cache_dir / "spatial_feats.npy", mmap_mode="r")

        # Select ONLY the requested splits so train+val stay compact in GPU VRAM (~26 GB fp16!)
        keep_mask = np.isin(ep_splits_full, np.asarray(splits_to_load, dtype=ep_splits_full.dtype))
        kept_global_eps = np.flatnonzero(keep_mask)

        # Compact contiguous storage for kept episodes
        kept_lengths = ep_lengths_full[kept_global_eps].astype(np.int32)
        kept_splits = ep_splits_full[kept_global_eps].astype(np.int8)
        kept_offsets = np.zeros(len(kept_global_eps) + 1, dtype=np.int64)
        kept_offsets[1:] = np.cumsum(kept_lengths)
        total_kept = int(kept_offsets[-1])

        if len(kept_global_eps) > 0 and np.array_equal(
            kept_global_eps, np.arange(len(kept_global_eps), dtype=kept_global_eps.dtype)
        ):
            cls_buf = np.array(cls_mm[:total_kept], dtype=np.float16, copy=True)
            sp_buf = np.array(sp_mm[:total_kept], dtype=np.float16, copy=True)
        else:
            cls_buf = np.empty((total_kept, 3, 768), dtype=np.float16)
            sp_buf = np.empty((total_kept, 3, 16, 768), dtype=np.float16)
            for local_i, g_ep in enumerate(kept_global_eps):
                gs, ge = int(ep_offsets_full[g_ep]), int(ep_offsets_full[g_ep + 1])
                ls, le = int(kept_offsets[local_i]), int(kept_offsets[local_i + 1])
                cls_buf[ls:le] = cls_mm[gs:ge]
                sp_buf[ls:le] = sp_mm[gs:ge]

        self.kept_global_eps = kept_global_eps
        self.global_to_local = {int(g): i for i, g in enumerate(kept_global_eps)}
        self.ep_lengths_np = kept_lengths
        self.ep_offsets_np = kept_offsets
        self.ep_splits_np = kept_splits

        self.cls_feats = torch.from_numpy(cls_buf).to(self.storage_device)
        self.spatial_feats = torch.from_numpy(sp_buf).to(self.storage_device)
        self.ep_lengths = torch.from_numpy(kept_lengths.astype(np.int64)).to(self.storage_device)
        self.ep_offsets = torch.from_numpy(kept_offsets.astype(np.int64)).to(self.storage_device)

        # Build valid start indices for train (stride 1) and val (stride val_stride)
        tr_eps, tr_frs = [], []
        va_eps, va_frs = [], []
        for local_i, (length, sp) in enumerate(zip(kept_lengths, kept_splits)):
            L = int(length)
            # Keep every start frame where at least 4 valid frames exist (avoid trivial 1-frame tails)
            max_start = max(1, L - 4)
            if sp == 0:
                starts = np.arange(0, max_start, 1, dtype=np.int32)
                tr_eps.append(np.full(len(starts), local_i, dtype=np.int32))
                tr_frs.append(starts)
            elif sp == 1:
                starts = np.arange(0, max_start, val_stride, dtype=np.int32)
                va_eps.append(np.full(len(starts), local_i, dtype=np.int32))
                va_frs.append(starts)

        self.train_episodes = np.concatenate(tr_eps) if tr_eps else np.zeros(0, dtype=np.int32)
        self.train_frames = np.concatenate(tr_frs) if tr_frs else np.zeros(0, dtype=np.int32)
        self.val_episodes = np.concatenate(va_eps) if va_eps else np.zeros(0, dtype=np.int32)
        self.val_frames = np.concatenate(va_frs) if va_frs else np.zeros(0, dtype=np.int32)

    def num_train_samples(self) -> int:
        return int(len(self.train_episodes))

    def num_val_samples(self) -> int:
        return int(len(self.val_episodes))

    def gather_clips(
        self,
        local_episodes: np.ndarray | torch.Tensor,
        start_frames: np.ndarray | torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> Dict[str, torch.Tensor]:
        """Gather a batch of pure-RGB synchronized 3-view clips (ZERO actions/labels)."""
        dev = self.storage_device
        ep_np = np.asarray(local_episodes, dtype=np.int64)
        c_ep = torch.as_tensor(ep_np, dtype=torch.long, device=dev)
        c_fr = torch.as_tensor(np.asarray(start_frames, dtype=np.int64), dtype=torch.long, device=dev)

        c_len = self.ep_lengths[c_ep]
        c_off = self.ep_offsets[c_ep]
        win_offsets = torch.arange(self.window_len, device=dev, dtype=torch.long)[None, :]
        raw_steps = c_fr[:, None] + win_offsets
        pad_mask = raw_steps >= c_len[:, None]
        clamped = torch.minimum(raw_steps, (c_len - 1).clamp_min(0)[:, None])
        g_idx = c_off[:, None] + clamped  # (B, L)

        clip_cls = self.cls_feats[g_idx].to(dtype=out_dtype)
        clip_sp = self.spatial_feats[g_idx].to(dtype=out_dtype)
        clip_cls = clip_cls.masked_fill(pad_mask[:, :, None, None], 0.0)
        clip_sp = clip_sp.masked_fill(pad_mask[:, :, None, None, None], 0.0)

        ep_ids = torch.as_tensor(ep_np, dtype=torch.long, device=self.device)
        if dev != self.device:
            clip_cls = clip_cls.to(self.device, non_blocking=True)
            clip_sp = clip_sp.to(self.device, non_blocking=True)
            pad_mask = pad_mask.to(self.device, non_blocking=True)

        return {
            "clip_cls": clip_cls,
            "clip_spatial": clip_sp,
            "clip_pad_mask": pad_mask,
            "ep_ids": ep_ids,
        }


class DEXPairedBatchSampler:
    """Paired transition batch sampler (50% within-episode temporal pairs, 50% cross-episode).

    STRICTLY ZERO TASK LABELS: pairs are formed purely from episode IDs and timestamps!
    """

    def __init__(
        self,
        bank: PureVisualClipBank,
        within_ep_frac: float = 0.5,
        seed: int = 42,
    ):
        self.bank = bank
        self.within_ep_frac = float(within_ep_frac)
        self.seed = int(seed)

        ep_groups: Dict[int, List[int]] = defaultdict(list)
        for idx, ep in enumerate(bank.train_episodes):
            ep_groups[int(ep)].append(idx)

        self.multi_eps: List[np.ndarray] = []
        self.multi_frames: List[np.ndarray] = []
        for ep, idxs in ep_groups.items():
            if len(idxs) >= 2:
                arr = np.asarray(idxs, dtype=np.int64)
                frs = bank.train_frames[arr]
                if int(frs.max() - frs.min()) >= 16:
                    self.multi_eps.append(arr)
                    self.multi_frames.append(frs)
        self.num_multi_eps = len(self.multi_eps)

    def iter_batches(
        self,
        epoch: int,
        batch_size: int,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        assert batch_size % 2 == 0
        M = batch_size // 2
        n_within = int(round(M * self.within_ep_frac)) if self.num_multi_eps > 0 else 0
        n_cross = M - n_within

        rng = np.random.default_rng([self.seed, int(epoch), 202612])
        n_train = self.bank.num_train_samples()
        steps = math.ceil(n_train / batch_size)

        for _ in range(steps):
            idx_a = np.empty(M, dtype=np.int64)
            idx_b = np.empty(M, dtype=np.int64)
            if n_within > 0:
                ep_choices = rng.choice(
                    self.num_multi_eps, size=n_within, replace=(n_within > self.num_multi_eps)
                )
                for k, e_i in enumerate(ep_choices):
                    arr = self.multi_eps[e_i]
                    frs = self.multi_frames[e_i]
                    i0 = int(rng.integers(len(arr)))
                    f0 = int(frs[i0])
                    far = np.flatnonzero(np.abs(frs - f0) >= 16)
                    i1 = int(far[rng.integers(len(far))]) if len(far) > 0 else int(rng.integers(len(arr)))
                    idx_a[k] = arr[i0]
                    idx_b[k] = arr[i1]
            if n_cross > 0:
                idx_a[n_within:] = rng.integers(0, n_train, size=n_cross)
                idx_b[n_within:] = rng.integers(0, n_train, size=n_cross)

            batch_idx = np.empty(batch_size, dtype=np.int64)
            batch_idx[0::2] = idx_a
            batch_idx[1::2] = idx_b
            eps = self.bank.train_episodes[batch_idx]
            frs = self.bank.train_frames[batch_idx]
            yield self.bank.gather_clips(eps, frs)
