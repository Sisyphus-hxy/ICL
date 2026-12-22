#!/usr/bin/env python3
"""D8.1 GPU-Resident Data Pool: Exact `D2P4x4DataPool` + Strictly-Causal D4.2 Context Windows.

Invariants:
  - Identical episode ordering, random batch sampling (`176 Chain + 80 Combo = 256`), and RNG
    stream to `D3-CellReuse` (`D2P4x4DataPool.sample_global_batch_spec("random", rng)`).
  - For every sampled fixed-16 chunk `[k_curr .. k_curr+3]` (exclusive end `P = min(k_curr + 4, L)`):
      * Looks up causal start `a_ctx` and reliability `ctx_rel` from `CausalContextLookup`,
        which was computed strictly on `ep_feats[:P]` (ZERO access to `k_fut` or any frame `>= P`).
      * Gathers `ctx_clips: (B, L_batch_ctx, 2, 16, 768)` left-aligned over `[a_ctx .. t_end]`
        where `t_end = min(k_curr + 3, L - 1)` and `4 <= ctx_len <= 12` (`16..48` raw frames).
      * Padded tail frames beyond `ctx_len[b]` are zero-filled.
  - Also attaches causal context spans to `val_packs` (purely for diagnostic comparison;
    validation also reports pure-local Router R² with `ctx_compat=None`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from exp_d.d2 import (
    CHAIN_CLIPS_PER_BATCH,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    DINO_DIM,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
)
from exp_d.d2.data import D2P4x4DataPool, _sample_s4_triplets

from exp_d.d8_1 import (
    DEFAULT_CAUSAL_CTX_CACHE,
    MAX_CTX_FRAMES_S4,
    MIN_BND_CONF,
    MIN_CTX_FRAMES_S4,
)
from exp_d.d8_1.causal_context import CausalContextLookup


class D81ContextDataPool(D2P4x4DataPool):
    """Exact `D2P4x4DataPool` augmented with strictly-causal D4.2 context windows."""

    def __init__(
        self,
        *,
        causal_ctx_cache: Path = DEFAULT_CAUSAL_CTX_CACHE,
        ctx_span_mode: str = "clamp",
        min_ctx_s4: int = MIN_CTX_FRAMES_S4,
        min_bnd_conf: float = MIN_BND_CONF,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        val_clips_per_bm: int = 512,
        val_seed: int = 42123,
        share_memory: bool = False,
        storage_device: str = "cpu",
    ):
        self.ctx_lookup = CausalContextLookup(causal_ctx_cache, mode=ctx_span_mode)
        self.ctx_span_mode = ctx_span_mode
        self.min_ctx_s4 = int(min_ctx_s4)
        self.min_bnd_conf = float(min_bnd_conf)
        super().__init__(
            p4x4_cache_dir=p4x4_cache_dir,
            s4_cache_dir=s4_cache_dir,
            val_clips_per_bm=val_clips_per_bm,
            val_seed=val_seed,
            share_memory=share_memory,
            storage_device=storage_device,
        )
        self._attach_val_contexts(
            s4_cache_dir=s4_cache_dir,
            val_clips_per_bm=val_clips_per_bm,
            val_seed=val_seed,
        )

    def _attach_val_contexts(
        self,
        *,
        s4_cache_dir: Path,
        val_clips_per_bm: int,
        val_seed: int,
    ) -> None:
        """Replicate exact D2 val pack episode/k_curr selection to attach strictly-causal val contexts."""
        from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

        vrng = np.random.default_rng(val_seed)
        for bm in self.benchmarks:
            idx = P4x4ShardIndex(
                p4x4_cache_dir=self.p4x4_cache_dir,
                s4_cache_dir=s4_cache_dir,
                benchmark=bm,
            )
            vrecs = sorted(
                [r for r in idx.records_by_gid.values() if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1],
                key=lambda r: int(r["ep_id"]),
            )
            chosen_idx = vrng.choice(
                len(vrecs), size=min(int(val_clips_per_bm), len(vrecs)), replace=False
            )
            chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
            N_v = len(chosen)
            gids_v = np.array([int(r["ep_id"]) for r in chosen], dtype=np.int64)
            lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
            kc_v, _, _ = _sample_s4_triplets(lens_v, vrng)

            # Verify exact alignment with D2P4x4DataPool.val_packs[bm]
            assert np.array_equal(gids_v, self.val_packs[bm]["ep_ids"].numpy()), f"Val ep_ids mismatch on {bm}"

            a_v, te_v, clen_v, crel_v = self.ctx_lookup.lookup_batch(
                gids_v,
                kc_v,
                lens_v,
                mode=self.ctx_span_mode,
                min_ctx_s4=self.min_ctx_s4,
                min_bnd_conf=self.min_bnd_conf,
            )
            ctx_clips = torch.zeros(
                (N_v, MAX_CTX_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16
            )
            mm_cache: Dict[str, np.ndarray] = {}
            for i, rec in enumerate(chosen):
                pf = rec["patches_file"]
                if pf not in mm_cache:
                    mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off = int(rec["offset"])
                a_i, te_i = int(a_v[i]), int(te_v[i])
                sl = te_i - a_i + 1
                assert 1 <= sl <= MAX_CTX_FRAMES_S4
                # Strictly causal: end index is te_i <= kc_v[i] + 3 < kf_v[i]
                assert te_i <= int(kc_v[i]) + CHUNK_FRAMES_S4 - 1
                ctx_clips[i, :sl] = torch.from_numpy(
                    np.array(mm_cache[pf][off + a_i : off + te_i + 1], dtype=np.float16, copy=True)
                )
            mm_cache.clear()
            self.val_packs[bm]["ctx_clips"] = ctx_clips
            self.val_packs[bm]["ctx_lens"] = torch.from_numpy(clen_v)
            self.val_packs[bm]["ctx_rel"] = torch.from_numpy(crel_v)
            self.val_packs[bm]["k_curr"] = torch.from_numpy(kc_v)
            self.val_packs[bm]["a_ctx"] = torch.from_numpy(a_v)

    def _gather_causal_ctx_clips(
        self,
        offs: np.ndarray,
        a_ctx: np.ndarray,
        ctx_lens: np.ndarray,
    ) -> torch.Tensor:
        """Gather left-aligned causal context clips `(B, L_batch_ctx, 2, 16, 768)` from resident `self.feats`."""
        B = len(offs)
        L_batch = int(ctx_lens.max())
        pos = np.arange(L_batch, dtype=np.int64)[None, :]  # (1, L_batch)
        pad_np = pos >= ctx_lens[:, None]                   # (B, L_batch)
        safe_pos = np.minimum(pos, (ctx_lens - 1)[:, None])
        flat_idx = torch.from_numpy((offs[:, None] + a_ctx[:, None] + safe_pos).reshape(-1)).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        clips = self.feats[flat_idx].reshape(B, L_batch, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
        pad_t = torch.from_numpy(pad_np).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        return clips.masked_fill(pad_t[:, :, None, None, None], 0.0)

    def gather_batch_with_context(
        self,
        rng: np.random.Generator,
        *,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
        return_meta: bool = False,
    ) -> Dict[str, Any]:
        """Sample exact D3 random batch (`B=256`) + strictly-causal D4.2 context windows."""
        offs, lens, k_curr, k_fut, k_neg, gids, tids = self.sample_global_batch_spec(
            "random",
            rng,
            chain_clips=chain_clips,
            combo_clips=combo_clips,
        )
        a_ctx, t_end, ctx_lens, ctx_rel = self.ctx_lookup.lookup_batch(
            gids,
            k_curr,
            lens,
            mode=self.ctx_span_mode,
            min_ctx_s4=self.min_ctx_s4,
            min_bnd_conf=self.min_bnd_conf,
        )
        # Strict causality assertion: context end NEVER reaches k_fut (when k_curr + 4 < lens)
        assert np.all(t_end == np.minimum(k_curr + CHUNK_FRAMES_S4 - 1, lens - 1))
        assert np.all(a_ctx <= k_curr)
        assert np.all((ctx_lens >= CHUNK_FRAMES_S4) & (ctx_lens <= MAX_CTX_FRAMES_S4))

        batch: Dict[str, Any] = {
            "clip_curr": self._gather_clips(offs, lens, k_curr),
            "clip_fut": self._gather_clips(offs, lens, k_fut),
            "clip_neg": self._gather_clips(offs, lens, k_neg),
            "ctx_clips": self._gather_causal_ctx_clips(offs, a_ctx, ctx_lens),
            "ctx_lens": torch.from_numpy(ctx_lens),
            "ctx_rel": torch.from_numpy(ctx_rel),
            "ep_ids": torch.from_numpy(gids),
            "task_ids_diag": torch.from_numpy(tids),
        }
        if return_meta:
            batch["meta_np"] = {
                "gids": gids,
                "lens": lens,
                "k_curr": k_curr,
                "k_fut": k_fut,
                "a_ctx": a_ctx,
                "t_end": t_end,
                "ctx_lens": ctx_lens,
                "ctx_rel": ctx_rel,
                "tids": tids,
            }
        return batch
