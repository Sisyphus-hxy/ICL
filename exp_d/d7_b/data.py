"""D7.B Full-Window Data Pool & Held-Out Validation Packs (with Shared-Memory Multi-Worker Support).

Provides:
  1. `build_d7b_val_packs(window_frames_s4, ...)`:
     Held-out Chain (512) + Combination (512) validation packs using the exact same episode subset
     as D2/D3/D7.A (`val_seed=42123`), sampling full windows `clip_curr = [k .. k+L-1]` and exact
     post-window next-16-frame targets `clip_fut_4 = [k+L .. k+L+3]`.
  2. `build_target_aligned_val_packs(window_frames_s4, ...)`:
     Target-aligned held-out validation packs where `k_fut >= 12` is identical across ALL window
     lengths `L in {4, 6, 8, 12}`, ensuring every model predicts the EXACT SAME `tgt_reuse`!
  3. `D7BSharedFeatureStore` + `D7BWindowSampler`:
     Loads the 53.7 GB FP16 LIBERO-Gen train feature tensor ONCE into CPU shared memory
     (`share_memory_()`) so parallel pretrain workers (`d7b_24`, `d7b_32`, `d7b_48`) share ONE
     physical RAM copy with zero duplication and zero OS page-cache eviction. Also supports
     `storage_device="cuda:0"` for single-process GPU-resident training (e.g., `d7b_32_compact`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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


def build_d7b_val_packs(
    window_frames_s4: int,
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    val_clips_per_bm: int = 512,
    val_seed: int = 42123,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Build held-out Chain + Combination val packs for window length `L = window_frames_s4`."""
    L = int(window_frames_s4)
    packs: Dict[str, Dict[str, torch.Tensor]] = {}
    vrng = np.random.default_rng(val_seed)
    task_base = {"chain": 0, "combination": 1000}
    step_curr = np.arange(L, dtype=np.int64)
    step_fut4 = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)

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
        cf = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        vep = torch.empty((N_v,), dtype=torch.long)
        vtid = torch.empty((N_v,), dtype=torch.long)

        lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        assert int(lens_v.min()) >= L + 1, f"{bm} val has ep len {lens_v.min()} < L+1={L+1}"
        kc_v, kf_v, _ = _sample_s4_triplets(lens_v, vrng, chunk_len=L)
        assert np.all(kf_v == kc_v + L), "Expected exact non-overlapping kf_v = kc_v + L"

        mm_cache: Dict[str, np.ndarray] = {}
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(Path(p4x4_cache_dir) / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            idx_c = np.minimum(kc_v[i] + step_curr, ln - 1)
            idx_f = np.minimum(kf_v[i] + step_fut4, ln - 1)
            cc[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_c], dtype=np.float16, copy=True))
            cf[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_f], dtype=np.float16, copy=True))
            vep[i] = int(rec["ep_id"])
            vtid[i] = int(vt2id[str(rec["task"])])
        mm_cache.clear()

        packs[bm] = {
            "clip_curr": cc,
            "clip_fut": cf,
            "k_curr": torch.from_numpy(kc_v.copy()),
            "k_fut": torch.from_numpy(kf_v.copy()),
            "ep_ids": vep,
            "task_ids": vtid,
        }
    return packs


def build_target_aligned_val_packs(
    window_frames_s4: int,
    *,
    max_window_s4: int = 12,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    val_clips_per_bm: int = 512,
    val_seed: int = 42123,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Build exact target-aligned val packs so `L in {4, 6, 8, 12}` predict the EXACT SAME `clip_fut`!

    Samples `k_fut in [max_window_s4 .. ln - 1]` using fixed RNG independent of `window_frames_s4`,
    then sets `k_curr = k_fut - L` so `clip_curr = [k_fut - L .. k_fut - 1]` and
    `clip_fut = [k_fut .. k_fut + 3]` are bit-for-bit identical in target across all window spans!
    """
    L = int(window_frames_s4)
    M_max = int(max_window_s4)
    assert 1 <= L <= M_max
    packs: Dict[str, Dict[str, torch.Tensor]] = {}
    vrng = np.random.default_rng(val_seed)
    task_base = {"chain": 0, "combination": 1000}
    step_curr = np.arange(L, dtype=np.int64)
    step_fut4 = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)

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

        lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
        assert int(lens_v.min()) >= M_max + 1
        # Sample k_fut strictly identically regardless of L!
        span_v = np.maximum(lens_v - M_max, 1)
        kf_v = M_max + (vrng.random(N_v) * span_v).astype(np.int64)
        kf_v = np.minimum(kf_v, lens_v - 1)
        kc_v = kf_v - L
        assert np.all(kc_v >= 0)

        cc = torch.empty((N_v, L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        cf = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        vep = torch.empty((N_v,), dtype=torch.long)
        vtid = torch.empty((N_v,), dtype=torch.long)

        mm_cache: Dict[str, np.ndarray] = {}
        for i, rec in enumerate(chosen):
            pf = rec["patches_file"]
            if pf not in mm_cache:
                mm_cache[pf] = np.load(Path(p4x4_cache_dir) / pf, mmap_mode="r")
            off, ln = int(rec["offset"]), int(rec["length"])
            idx_c = np.minimum(kc_v[i] + step_curr, ln - 1)
            idx_f = np.minimum(kf_v[i] + step_fut4, ln - 1)
            cc[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_c], dtype=np.float16, copy=True))
            cf[i] = torch.from_numpy(np.array(mm_cache[pf][off + idx_f], dtype=np.float16, copy=True))
            vep[i] = int(rec["ep_id"])
            vtid[i] = int(vt2id[str(rec["task"])])
        mm_cache.clear()

        packs[bm] = {
            "clip_curr": cc,
            "clip_fut": cf,
            "k_curr": torch.from_numpy(kc_v.copy()),
            "k_fut": torch.from_numpy(kf_v.copy()),
            "ep_ids": vep,
            "task_ids": vtid,
        }
    return packs


class D7BWindowSampler:
    """Lightweight view over a shared `(N_frames, 2, 16, 768)` FP16 feature tensor for window length `L`.

    Can wrap either a freshly loaded `D2P4x4DataPool` OR a shared-memory `(feats, bm_meta)` tuple
    passed from a parent launcher across multiple spawned worker processes (zero RAM duplication!).
    """

    def __init__(
        self,
        *,
        feats: torch.Tensor,
        bm_meta: Dict[str, Dict[str, Any]],
        window_frames_s4: int,
        val_packs: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ):
        self.feats = feats
        self.bm_meta = bm_meta
        self.window_frames_s4 = int(window_frames_s4)
        self.storage_device = feats.device
        self.val_packs = val_packs

    def _gather_windows(
        self,
        offs: np.ndarray,
        lens: np.ndarray,
        starts: np.ndarray,
    ) -> torch.Tensor:
        L = self.window_frames_s4
        step = np.arange(L, dtype=np.int64)[None, :]
        safe = np.minimum(starts[:, None] + step, np.maximum(lens - 1, 0)[:, None])
        flat_idx = torch.from_numpy((offs[:, None] + safe).reshape(-1)).to(
            device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
        )
        return self.feats[flat_idx].reshape(len(offs), L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)

    def sample_global_batch_spec(
        self,
        rng: np.random.Generator,
        *,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Random episode sampling (176 Chain + 80 Combo = 256) with non-overlapping L-frame triplets."""
        parts_off, parts_len, parts_gid, parts_tid = [], [], [], []
        for bm, n_c in (("chain", chain_clips), ("combination", combo_clips)):
            m = self.bm_meta[bm]
            sel = rng.choice(len(m["gids"]), size=int(n_c), replace=False)
            parts_off.append(m["offs"][sel])
            parts_len.append(m["lens"][sel])
            parts_gid.append(m["gids"][sel])
            parts_tid.append(m["tids"][sel])

        offs = np.concatenate(parts_off, axis=0)
        lens = np.concatenate(parts_len, axis=0)
        gids = np.concatenate(parts_gid, axis=0)
        tids = np.concatenate(parts_tid, axis=0)

        perm = rng.permutation(len(offs))
        offs, lens, gids, tids = offs[perm], lens[perm], gids[perm], tids[perm]
        kc, kf, kn = _sample_s4_triplets(lens, rng, chunk_len=self.window_frames_s4)
        return offs, lens, kc, kf, kn, gids, tids

    def gather_batch(
        self,
        rng: np.random.Generator,
        *,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
    ) -> Dict[str, torch.Tensor]:
        offs, lens, kc, kf, kn, gids, tids = self.sample_global_batch_spec(
            rng, chain_clips=chain_clips, combo_clips=combo_clips
        )
        cc = self._gather_windows(offs, lens, kc)
        cf = self._gather_windows(offs, lens, kf)
        cn = self._gather_windows(offs, lens, kn)
        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "ep_ids": torch.from_numpy(gids),
            "task_ids_diag": torch.from_numpy(tids),
        }

    def coverage_stats(self, total_reuse_steps: int, batch_size: int = 256) -> Dict[str, Any]:
        """Compute exact data-coverage metrics for this window span across `total_reuse_steps`."""
        L = self.window_frames_s4
        out: Dict[str, Any] = {
            "window_frames_s4": L,
            "window_frames_orig": L * 4,
            "total_reuse_steps": int(total_reuse_steps),
            "batch_size": int(batch_size),
            "total_windows_seen": int(total_reuse_steps * batch_size),
            "total_s4_frames_seen": int(total_reuse_steps * batch_size * L),
            "total_orig_frames_seen": int(total_reuse_steps * batch_size * L * 4),
            "frame_coverage_ratio_vs_d3": round(L / float(CHUNK_FRAMES_S4), 4),
        }
        for bm in ("chain", "combination"):
            lens = self.bm_meta[bm]["lens"]
            valid_starts = np.maximum(lens - L, 1)
            non_overlap_wins = (lens + L - 1) // L
            out[f"{bm}_train_eps"] = int(len(lens))
            out[f"{bm}_mean_len_s4"] = round(float(lens.mean()), 2)
            out[f"{bm}_mean_valid_starts"] = round(float(valid_starts.mean()), 2)
            out[f"{bm}_mean_non_overlap_windows"] = round(float(non_overlap_wins.mean()), 2)
        return out


def load_shared_train_store(
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    share_memory: bool = True,
    storage_device: str = "cpu",
) -> Tuple[torch.Tensor, Dict[str, Dict[str, Any]]]:
    """Load all 20,085 LIBERO-Gen train episodes ONCE into shared CPU RAM (or GPU)."""
    pool = D2P4x4DataPool(
        p4x4_cache_dir=p4x4_cache_dir,
        s4_cache_dir=s4_cache_dir,
        val_clips_per_bm=16,  # tiny placeholder; each D7.B variant builds its own exact val_packs
        share_memory=share_memory,
        storage_device=storage_device,
    )
    feats = pool.feats
    # Keep only picklable numpy arrays in bm_meta for torch.multiprocessing spawn
    bm_meta = {
        bm: {
            "gids": m["gids"],
            "offs": m["offs"],
            "lens": m["lens"],
            "tids": m["tids"],
        }
        for bm, m in pool.bm_meta.items()
    }
    del pool
    return feats, bm_meta
