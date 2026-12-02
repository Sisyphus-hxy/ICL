"""E22 Action-Label Subset GPU-Resident Transfer Data Bank.

Strict Invariants:
  1. Upstream unsupervised encoder statistics `(z_mean, latent_std_s_c)` are computed
     strictly from unlabeled training-fold videos (zero actions, zero val/test leakage).
  2. Downstream action supervision at budget `pct in {5, 10, 25, 50, 100}` restricts BOTH
     query episodes AND same-task demo episodes exclusively to the nested stratified
     action-labeled episode subset `S_pct` (zero task-label or action leakage on unlabeled
     episodes, 100% fair match with BPP-Scratch).
  3. Action normalizer (`action_normalizer.pt`) and validation fold (1,555 episodes) are
     strictly identical across all methods and all action-label budgets (Discipline #3).
  4. Fixed optimization budget: `iter_fixed_step_batches(total_steps=32178)` cycles over
     deterministically reshuffled passes of `S_pct` preserving exact 97.5% Cross / 2.5% Self
     pairing so optimization budget never shrinks as labeled data decreases.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from e20.data import E20TransferBank
from e21 import E21_CACHE_DIR

from . import (
    E22_CACHE_DIR,
    EMBED_DIM,
    LOCAL_WINDOW_LEN,
    NUM_BEHAVIOR_TOKENS,
)
from .subsets import SUBSET_MANIFEST_PATH, load_subset_episode_indices


@torch.inference_mode()
def build_or_load_subset_z_self(
    *,
    encoder: nn.Module,
    bank: "E22TransferBank",
    method_key: str,
    full_train_keep_mask: np.ndarray,
    full_train_total: int,
    batch_size: int = 2048,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Return `(N_sub_starts, 4, 768)` bf16 `z_self` on `bank.device`.

    Reuses precomputed E21/E22 full-train bf16 cache if present on disk; otherwise computes
    directly on the active subset starts (only ~1–15s on GPU) without wasting disk space.
    """
    device = bank.device
    out_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32

    for cdir in (E21_CACHE_DIR, E22_CACHE_DIR):
        cpath = cdir / f"{method_key}_train_z_self_bf16.pt"
        if cpath.is_file():
            t0 = time.monotonic()
            z_all = torch.load(cpath, map_location="cpu", weights_only=True)
            if z_all.shape == (full_train_total, NUM_BEHAVIOR_TOKENS, EMBED_DIM):
                if bool(np.all(full_train_keep_mask)):
                    z_sub = z_all
                else:
                    idx_t = torch.from_numpy(np.flatnonzero(full_train_keep_mask).astype(np.int64))
                    z_sub = z_all[idx_t]
                del z_all
                z_gpu = z_sub.to(device=device, dtype=out_dtype)
                print(
                    f"[E22Cache] Loaded {cpath.name} -> subset {tuple(z_gpu.shape)} ({z_gpu.dtype}) "
                    f"in {time.monotonic()-t0:.1f}s",
                    flush=True,
                )
                return z_gpu

    t0 = time.monotonic()
    encoder.eval()
    n = bank.num_train_samples()
    z_gpu = torch.empty((n, NUM_BEHAVIOR_TOKENS, EMBED_DIM), dtype=out_dtype, device=device)

    ep_t = torch.from_numpy(bank.train_episodes.astype(np.int64)).to(device)
    fr_t = torch.from_numpy(bank.train_frames.astype(np.int64)).to(device)
    clip_offs = torch.arange(LOCAL_WINDOW_LEN, device=device, dtype=torch.long)
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.autocast(device_type="cpu", enabled=False)
    )
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        q_ep = ep_t[s:e]
        q_fr = fr_t[s:e]
        q_off = bank.frame_offsets[q_ep]
        q_len = bank.ep_lengths[q_ep]
        c_idx = q_fr[:, None] + clip_offs[None, :]
        pad_mask = c_idx >= q_len[:, None]
        safe_c = torch.minimum(c_idx, (q_len - 1)[:, None])
        clip_rgb = bank.frame_features[q_off[:, None] + safe_c].float()
        clip_rgb = clip_rgb.masked_fill(pad_mask[:, :, None, None], 0.0)
        with amp_ctx:
            z = encoder(clip_rgb, clip_pad_mask=pad_mask)
        z_gpu[s:e] = z.to(dtype=out_dtype)

    # Cache full 100% tensor once for reuse across lower budgets of the same encoder
    if bool(np.all(full_train_keep_mask)):
        E22_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = E22_CACHE_DIR / f"{method_key}_train_z_self_bf16.pt"
        tmp_path = E22_CACHE_DIR / f".{method_key}_train_z_self_bf16.{os.getpid()}.tmp.pt"
        torch.save(z_gpu.cpu(), tmp_path)
        os.replace(tmp_path, cache_path)
        print(
            f"[E22Cache] Built & saved full {cache_path.name} ({tuple(z_gpu.shape)}) in {time.monotonic()-t0:.1f}s",
            flush=True,
        )
    else:
        print(
            f"[E22Cache] Computed subset z_self ({tuple(z_gpu.shape)}) on-the-fly in {time.monotonic()-t0:.1f}s",
            flush=True,
        )
    return z_gpu


class _ZeroDummyEncoder(nn.Module):
    """Lightweight placeholder encoder for BPP_Scratch so bank initialization needs no real encoder."""

    def forward(self, clip_rgb: torch.Tensor, clip_pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return clip_rgb.new_zeros((clip_rgb.shape[0], NUM_BEHAVIOR_TOKENS, EMBED_DIM))


class E22TransferBank(E20TransferBank):
    """Action-label-budgeted GPU-resident transfer bank for E22."""

    def __init__(
        self,
        *,
        encoder: Optional[nn.Module],
        method_key: str,
        action_budget_pct: int = 100,
        subset_manifest_path: Path = SUBSET_MANIFEST_PATH,
        device: torch.device = torch.device("cuda"),
        self_ratio: float = 0.025,
        seed: int = 42,
        use_bf16: bool = True,
        cache_train_z_self: bool = False,
    ):
        real_enc = encoder if encoder is not None else _ZeroDummyEncoder().to(device).eval()
        super().__init__(
            encoder=real_enc,
            device=device,
            self_ratio=self_ratio,
            seed=seed,
            use_bf16=use_bf16,
        )
        self.method_key = str(method_key)
        self.action_budget_pct = int(action_budget_pct)
        self.full_train_num_starts = len(self.train_episodes)

        # Restrict training queries & cross-demo pools strictly to nested stratified subset S_pct
        kept_eps = load_subset_episode_indices(self.action_budget_pct, manifest_path=subset_manifest_path)
        kept_set = set(kept_eps)
        self.kept_train_episode_ids = kept_eps

        keep_mask = np.array([int(ep) in kept_set for ep in self.train_episodes], dtype=bool)
        if not np.any(keep_mask):
            raise RuntimeError(f"Empty training subset for action_budget_pct={action_budget_pct}")

        self.train_episodes = self.train_episodes[keep_mask]
        self.train_frames = self.train_frames[keep_mask]
        self.train_cross_donors = self._build_subset_cross_donors(kept_set)

        # Hard invariant: every kept training episode has at least 1 cross-demo donor in S_pct!
        missing_cross = [ep for ep in kept_eps if ep not in self.train_cross_donors]
        if missing_cross:
            raise RuntimeError(
                f"Subset pct={action_budget_pct} has {len(missing_cross)} episodes with no cross-demo donor!"
            )

        self.train_z_self: Optional[torch.Tensor] = None
        if cache_train_z_self and encoder is not None:
            self.train_z_self = build_or_load_subset_z_self(
                encoder=encoder,
                bank=self,
                method_key=method_key,
                full_train_keep_mask=keep_mask,
                full_train_total=self.full_train_num_starts,
                use_bf16=use_bf16,
            )

    def _build_subset_cross_donors(self, kept_set: set[int]) -> Dict[int, np.ndarray]:
        by_task: Dict[str, List[int]] = defaultdict(list)
        for ep_idx in sorted(kept_set):
            row = self.episodes[ep_idx]
            if row["fold"] != "train":
                raise RuntimeError(f"Non-train episode {ep_idx} (fold={row['fold']}) leaked into subset!")
            by_task[row["task"]].append(ep_idx)
        donors: Dict[int, np.ndarray] = {}
        for eps in by_task.values():
            if len(eps) < 2:
                continue
            arr = np.array(eps, dtype=np.int32)
            for ep in eps:
                donors[ep] = arr[arr != ep]
        return donors

    def iter_fixed_step_batches(
        self,
        total_steps: int,
        batch_size: int,
        *,
        include_query_clip: bool = True,
    ) -> Iterator[Tuple[int, int, Dict[str, torch.Tensor]]]:
        """Yield exactly `total_steps` batches cycling over reshuffled passes of `S_pct`."""
        use_cached_z = include_query_clip and (self.train_z_self is not None)
        step = 0
        pass_idx = 0
        while step < total_steps:
            pass_idx += 1
            order, demos, _ = self.sample_epoch_schedule(pass_idx)
            n = len(order)
            n_batches = n // batch_size
            if n_batches <= 0:
                raise RuntimeError(f"Subset too small ({n} starts) for batch_size={batch_size}")
            for b in range(n_batches):
                lo = b * batch_size
                hi = lo + batch_size
                idx = order[lo:hi]
                batch = self._gather_batch(
                    self.train_episodes[idx],
                    self.train_frames[idx],
                    demos[lo:hi],
                    include_query_clip=(include_query_clip and not use_cached_z),
                )
                if use_cached_z:
                    assert self.train_z_self is not None
                    idx_t = torch.from_numpy(idx.astype(np.int64)).to(self.device, non_blocking=True)
                    batch["z_self"] = self.train_z_self[idx_t]
                step += 1
                yield step, pass_idx, batch
                if step >= total_steps:
                    return
