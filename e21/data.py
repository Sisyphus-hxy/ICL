"""E21 GPU-Resident Transfer Data Bank with Optional Frozen-Encoder `z_self` Cache.

Strictly preserves E20's exact data split (311 train tasks / 13,995 episodes / 1,373,035 starts,
val tasks / 1,555 episodes), exact 97.5% Cross / 2.5% Self epoch pairing schedule, exact
stride-16 Demo memory `(h_mem, b_mem)`, and strict anti-leakage invariants:
  - `h_q` is constructed EXCLUSIVELY from frames `[max(0, t-1), t]` (ZERO future frames).
  - `z_self` is used ONLY for training-time `L_align` and offline validation diagnostics,
    NEVER entering Reader, Adapter, Decoder, or closed-loop inference.

Speedup (100% mathematically equivalent for strictly frozen eval-mode encoders):
  - Precomputes `z_self = E_frozen(V_{t:t+16}^Q)` once for all 1,373,035 training starts in
    bf16 (stored as fp16/bf16 on disk ~8.4 GB, loaded into GPU VRAM when `use_align_loss=True`).
  - Eliminates running the 42.5M frozen 6-layer LocalBehaviorEncoder 32,178 times per policy run!
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn

from e20.data import E20TransferBank

from . import E21_CACHE_DIR, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS


@torch.inference_mode()
def build_or_load_train_z_self_cache(
    *,
    encoder: nn.Module,
    bank: E20TransferBank,
    model_key: str,
    cache_dir: Path = E21_CACHE_DIR,
    batch_size: int = 2048,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Load or build `(N_train, 4, 768)` bf16 `z_self` cache on `bank.device`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{model_key}_train_z_self_bf16.pt"
    if cache_path.is_file():
        t0 = time.monotonic()
        z_all = torch.load(cache_path, map_location="cpu", weights_only=True)
        if z_all.shape == (bank.num_train_samples(), NUM_BEHAVIOR_TOKENS, EMBED_DIM):
            z_gpu = z_all.to(device=bank.device, dtype=torch.bfloat16 if use_bf16 else torch.float32)
            print(
                f"[E21Cache] Loaded {cache_path.name} ({tuple(z_gpu.shape)}, {z_gpu.dtype}) "
                f"to {bank.device} in {time.monotonic()-t0:.1f}s",
                flush=True,
            )
            return z_gpu

    t0 = time.monotonic()
    encoder.eval()
    device = bank.device
    n = bank.num_train_samples()
    out_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else torch.float32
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

    tmp_path = cache_dir / f".{model_key}_train_z_self_bf16.{os.getpid()}.tmp.pt"
    torch.save(z_gpu.cpu(), tmp_path)
    os.replace(tmp_path, cache_path)
    print(
        f"[E21Cache] Built & saved {cache_path.name} ({tuple(z_gpu.shape)}, {z_gpu.dtype}) "
        f"in {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    return z_gpu


class E21TransferBank(E20TransferBank):
    """Extends `E20TransferBank` with optional precomputed GPU-resident `train_z_self`."""

    def __init__(
        self,
        *,
        encoder: nn.Module,
        model_key: str,
        device: torch.device = torch.device("cuda"),
        self_ratio: float = 0.025,
        seed: int = 42,
        use_bf16: bool = True,
        cache_train_z_self: bool = False,
        cache_dir: Path = E21_CACHE_DIR,
    ):
        super().__init__(
            encoder=encoder,
            device=device,
            self_ratio=self_ratio,
            seed=seed,
            use_bf16=use_bf16,
        )
        self.train_z_self: Optional[torch.Tensor] = None
        if cache_train_z_self:
            self.train_z_self = build_or_load_train_z_self_cache(
                encoder=encoder,
                bank=self,
                model_key=model_key,
                cache_dir=cache_dir,
                use_bf16=use_bf16,
            )

    def iter_train_batches(
        self,
        epoch: int,
        batch_size: int,
        *,
        include_query_clip: bool = True,
        drop_last: bool = True,
    ) -> Iterator[Dict[str, torch.Tensor]]:
        use_cached_z = include_query_clip and (self.train_z_self is not None)
        order, demos, _ = self.sample_epoch_schedule(epoch)
        n = len(order)
        n_steps = n // batch_size if drop_last else (n + batch_size - 1) // batch_size
        for s in range(n_steps):
            lo = s * batch_size
            hi = min(lo + batch_size, n)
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
            yield batch
