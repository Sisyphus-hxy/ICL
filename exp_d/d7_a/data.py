"""D7.A Data Pool & Held-Out Val Packs with Causal Episode-Bounded History Windows.

Strictly reuses `D2P4x4DataPool` episode ordering, train/val split, and `sample_global_batch_spec`
RNG stream so that for the same random seed, every batch's episodes and `(k_curr, k_fut, k_neg)`
chunk timestamps are bit-for-bit identical to D3-CellReuse (`W=0`), adding ONLY causal same-episode
history frames `[k - 4*W .. k - 1]` with explicit padding mask when `idx < 0`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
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
from exp_d.d7_a.model import build_history_window_indices_np


def build_val_packs_with_history(
    history_chunks: int,
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    val_clips_per_bm: int = 512,
    val_seed: int = 42123,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Build exact D2/D3/D6 held-out val packs augmented with causal same-episode history (`W` chunks).

    Guarantees identical episode selection and `(kc_v, kf_v)` timestamps as `D2P4x4DataPool.val_packs`,
    so `clip_curr[:, -4:]` and `clip_fut` match D3/D6/D7 bit-for-bit.
    """
    W = int(history_chunks)
    L = CHUNK_FRAMES_S4 * (W + 1)
    packs: Dict[str, Dict[str, torch.Tensor]] = {}
    vrng = np.random.default_rng(val_seed)
    task_base = {"chain": 0, "combination": 1000}
    step_fut = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)

    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(
            p4x4_cache_dir=Path(p4x4_cache_dir),
            s4_cache_dir=Path(s4_cache_dir),
            benchmark=bm,
        )
        vrecs = sorted(
            [
                r
                for r in idx.records_by_gid.values()
                if r["split"] == "val" and int(r["length"]) >= CHUNK_FRAMES_S4 + 1
            ],
            key=lambda r: int(r["ep_id"]),
        )
        chosen_idx = vrng.choice(len(vrecs), size=min(int(val_clips_per_bm), len(vrecs)), replace=False)
        chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
        v_task_names = sorted({str(r["task"]) for r in chosen})
        vt2id = {t: task_base[bm] + 5000 + i for i, t in enumerate(v_task_names)}
        N_v = len(chosen)

        cc = torch.empty((N_v, L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        pc = torch.empty((N_v, L), dtype=torch.bool)
        cf = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        vep = torch.empty((N_v,), dtype=torch.long)
        vtid = torch.empty((N_v,), dtype=torch.long)

        lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        kc_v, kf_v, _ = _sample_s4_triplets(lens_v, vrng)
        safe_c, pad_c = build_history_window_indices_np(kc_v, lens_v, history_chunks=W, chunk_frames=CHUNK_FRAMES_S4)

        mm_cache: Dict[str, np.ndarray] = {}
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(Path(p4x4_cache_dir) / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            arr_c = np.array(mm_cache[pf][off + safe_c[i]], dtype=np.float16, copy=True)
            if pad_c[i].any():
                arr_c[pad_c[i]] = 0.0
            cc[i] = torch.from_numpy(arr_c)
            pc[i] = torch.from_numpy(pad_c[i].copy())
            idx_f = np.minimum(kf_v[i] + step_fut, ln - 1)
            cf[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_f], dtype=np.float16, copy=True))
            vep[i] = int(rec["ep_id"])
            vtid[i] = int(vt2id[str(rec["task"])])
        mm_cache.clear()

        packs[bm] = {
            "clip_curr": cc,
            "pad_curr": pc,
            "clip_fut": cf,
            "k_curr": torch.from_numpy(kc_v.copy()),
            "ep_ids": vep,
            "task_ids": vtid,
        }
    return packs


class D7AP4x4DataPool(D2P4x4DataPool):
    """D2P4x4DataPool extended with causal episode-bounded history gathering (`W in {0, 1, 2}`)."""

    def __init__(
        self,
        *,
        history_chunks: int = 1,
        p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
        s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
        val_clips_per_bm: int = 512,
        val_seed: int = 42123,
        share_memory: bool = False,
        storage_device: str = "cpu",
    ):
        self.history_chunks = int(history_chunks)
        super().__init__(
            p4x4_cache_dir=p4x4_cache_dir,
            s4_cache_dir=s4_cache_dir,
            val_clips_per_bm=val_clips_per_bm,
            val_seed=val_seed,
            share_memory=share_memory,
            storage_device=storage_device,
        )
        # Replace W=0 val_packs with exact history-augmented val_packs (same episodes & timestamps)
        self.val_packs = build_val_packs_with_history(
            history_chunks=self.history_chunks,
            p4x4_cache_dir=p4x4_cache_dir,
            s4_cache_dir=s4_cache_dir,
            val_clips_per_bm=val_clips_per_bm,
            val_seed=val_seed,
        )

    def _gather_clips_with_history(
        self,
        offs: np.ndarray,
        lens: np.ndarray,
        starts: np.ndarray,
        history_chunks: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        L = CHUNK_FRAMES_S4 * (int(history_chunks) + 1)
        safe, pad = build_history_window_indices_np(
            starts, lens, history_chunks=int(history_chunks), chunk_frames=CHUNK_FRAMES_S4
        )
        flat_idx = torch.from_numpy((offs[:, None] + safe).reshape(-1)).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        pad_t = torch.from_numpy(pad).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        clips = self.feats[flat_idx].reshape(len(offs), L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
        if pad_t.any():
            clips = clips.masked_fill(pad_t[:, :, None, None, None], 0.0)
        return clips, pad_t

    def gather_rank_batch(
        self,
        sampling: str,
        rng: np.random.Generator,
        *,
        rank: int = 0,
        world_size: int = 1,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
    ) -> Dict[str, torch.Tensor]:
        """Gather batch with exact D3 sampling stream + causal same-episode history & padding masks."""
        offs, lens, kc, kf, kn, gids, tids = self.sample_global_batch_spec(
            sampling, rng, chain_clips=chain_clips, combo_clips=combo_clips
        )
        B_g = len(offs)
        assert B_g % world_size == 0
        per_r = B_g // world_size
        lo = rank * per_r
        hi = lo + per_r

        cc, pc = self._gather_clips_with_history(offs[lo:hi], lens[lo:hi], kc[lo:hi], self.history_chunks)
        cf, pf = self._gather_clips_with_history(offs[lo:hi], lens[lo:hi], kf[lo:hi], self.history_chunks)
        cn, pn = self._gather_clips_with_history(offs[lo:hi], lens[lo:hi], kn[lo:hi], self.history_chunks)
        return {
            "clip_curr": cc,
            "pad_curr": pc,
            "clip_fut": cf,
            "pad_fut": pf,
            "clip_neg": cn,
            "pad_neg": pn,
            "ep_ids": torch.from_numpy(gids[lo:hi]),
            "task_ids_diag": torch.from_numpy(tids[lo:hi]),
        }
