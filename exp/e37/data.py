"""E37 60K Multi-Source Unlabeled RGB Data Bank (DROID 50K + LIBERO 8.2K + RLBench 1.8K).

Strictly RGB-only (ZERO actions, robot states, task IDs, language, depth, pose, or contact).
Reads ONLY from the verified manifest (`exp/e37/outputs/manifest/selected_splits.json`)
and compact caches. Uses OS-shared read-only memmaps so 2-GPU DDP ranks share the same
physical page cache (~48 GB total across both processes, zero RAM duplication).

Each sampled item returns:
  - `clip_curr`: (B, 16, 2, 768) current 16-frame window I_{i, t}
  - `pad_curr`:  (B, 16) bool pad mask
  - `clip_fut`:  (B, 16, 2, 768) non-overlapping future 16-frame window I_{i, t+H} (H=16)
  - `pad_fut`:   (B, 16) bool pad mask
  - `clip_neg`:  (B, 16, 2, 768) same-episode distant temporal negative I_{i, t_neg}
  - `pad_neg`:   (B, 16) bool pad mask
  - `ep_ids`:    (B,) globally unique underlying episode ID (DROID left_wrist & right_wrist
                 from the same episode share the EXACT same ep_id so they can NEVER act
                 as donor or negative for each other!)
  - `ds_ids`:    (B,) 0=droid, 1=libero_chain, 2=libero_combination, 3=rlbench (logging only!)
  - `sample_ids`:(B,) for exact per-source draw count & repeat-rate auditing
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from e34 import (
    E9_DENSE_CACHE_DIR,
    E18_RLBENCH_CACHE_DIR,
    E30_COMBO_CACHE_DIR,
)
from e34.build_multidata_cache import RLBENCH_TRAIN1800_DIR

from . import (
    E37_DROID_CACHE_DIR,
    E37_MANIFEST_DIR,
    FUTURE_HORIZON,
    LOCAL_WINDOW_LEN,
)

DATASET_NAMES = ("droid", "libero_chain", "libero_combination", "rlbench")

# Default proportional per-rank split for global B=256 (128 per GPU x 2 GPUs):
#   DROID: 212 (82.81%), Chain: 24 (9.38%), Combination: 12 (4.69%), RLBench: 8 (3.12%)
# Matches 50,000 / 5,714 / 2,486 / 1,800 (83.33% / 9.52% / 4.14% / 3.00%) closely while
# keeping every dataset count even per GPU and guaranteeing all sources in every batch!
DEFAULT_GLOBAL_SPLITS = (212, 24, 12, 8)
DEFAULT_PER_RANK_SPLITS = (106, 12, 6, 4)


def _gather_windows_from_mm(
    feats_mm: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    local_ep_idx: np.ndarray,
    starts: np.ndarray,
    cam_sel: Optional[np.ndarray] = None,
    win_len: int = LOCAL_WINDOW_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gather `(B, win_len, 2, 768)` float32 clips and `(B, win_len)` bool pad masks."""
    B = len(local_ep_idx)
    c_len = lengths[local_ep_idx]  # (B,)
    c_off = offsets[local_ep_idx]  # (B,)
    win = np.arange(win_len, dtype=np.int64)[None, :]
    raw = starts[:, None] + win  # (B, L)
    pad = raw >= c_len[:, None]
    clamped = np.minimum(raw, np.maximum(c_len - 1, 0)[:, None])
    g_idx = c_off[:, None] + clamped  # (B, L)

    if cam_sel is None:
        # 2-camera array: (N, 2, 768) fp16 (kept fp16 through H2D transfer for 2x speedup!)
        raw_f = np.array(feats_mm[g_idx], dtype=np.float16, copy=True)  # (B, L, 2, 768)
    else:
        # 3-camera DROID array: (N, 3, 768), cam_sel is (B, 2) int64 e.g. [0, 2] or [1, 2]
        raw3 = feats_mm[g_idx]  # (B, L, 3, 768) fp16
        b_idx = np.arange(B, dtype=np.int64)[:, None, None]
        l_idx = np.arange(win_len, dtype=np.int64)[None, :, None]
        raw_f = np.array(raw3[b_idx, l_idx, cam_sel[:, None, :]], dtype=np.float16, copy=True)

    if pad.any():
        raw_f[pad] = 0.0
    return raw_f, pad


def _sample_triplets_for_episodes(
    lengths: np.ndarray,
    rng: np.random.Generator,
    horizon: int = FUTURE_HORIZON,
    win_len: int = LOCAL_WINDOW_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(t_curr, t_fut, t_neg)` start frames for each episode length in `lengths`.

    - `t_curr` uniformly in `[0, max(0, T - win_len - horizon)]` so both `I_t` and `I_{t+H}`
      are strictly full, non-overlapping 16-frame windows whenever `T >= 32`.
    - `t_fut = min(t_curr + horizon, max(0, T - win_len))`
    - `t_neg`: same-episode distant window with `|t_neg - t_curr| >= 24` (fallback farthest valid).
    """
    B = len(lengths)
    max_curr = np.maximum(lengths - win_len - horizon, 0)
    t_curr = (rng.random(B) * (max_curr + 1)).astype(np.int64)
    t_fut = np.minimum(t_curr + horizon, np.maximum(lengths - win_len, 0))

    max_any = np.maximum(lengths - win_len, 0)
    t_neg = np.empty(B, dtype=np.int64)
    for i in range(B):
        ma = int(max_any[i])
        tc = int(t_curr[i])
        if ma <= 24:
            t_neg[i] = ma if tc < ma // 2 else 0
        else:
            # Draw uniformly from valid positions at distance >= 24 from t_curr
            lo_end = tc - 24
            hi_start = tc + 24
            n_lo = max(0, lo_end + 1)
            n_hi = max(0, ma - hi_start + 1)
            tot = n_lo + n_hi
            if tot > 0:
                u = int(rng.integers(0, tot))
                t_neg[i] = u if u < n_lo else hi_start + (u - n_lo)
            else:
                t_neg[i] = ma if tc < ma // 2 else 0
    return t_curr, t_fut, t_neg


def _open_feat_memmap(path: Path) -> np.ndarray:
    """Open either a standard `.npy` memmap or a raw `.raw` + `_shape.json` memmap."""
    if path.suffix == ".raw":
        shape_json = path.parent / path.name.replace("_feats.raw", "_shape.json")
        meta = json.loads(shape_json.read_text())
        return np.memmap(path, dtype=np.dtype(meta["dtype"]), mode="r", shape=tuple(meta["shape"]))
    return np.load(path, mmap_mode="r")


class SingleSourceBank:
    """Memory-mapped RGB-only feature bank for one dataset source."""

    def __init__(
        self,
        *,
        name: str,
        ds_id: int,
        feats_path: Path,
        offsets_path: Path,
        lengths_path: Path,
        train_local_ep_idx: np.ndarray,
        train_global_ep_id: np.ndarray,
        train_cam_sel: Optional[np.ndarray],
        val_feats_path: Optional[Path] = None,
        val_offsets_path: Optional[Path] = None,
        val_lengths_path: Optional[Path] = None,
        val_local_ep_idx: np.ndarray,
        val_global_ep_id: np.ndarray,
        val_cam_sel: Optional[np.ndarray],
        warm_page_cache: bool = False,
    ):
        self.name = str(name)
        self.ds_id = int(ds_id)
        self.feats_mm = _open_feat_memmap(feats_path)
        self.offsets = np.load(offsets_path, allow_pickle=False).astype(np.int64)
        self.lengths = np.load(lengths_path, allow_pickle=False).astype(np.int64)

        self.train_local_ep = np.asarray(train_local_ep_idx, dtype=np.int64)
        self.train_global_ep = np.asarray(train_global_ep_id, dtype=np.int64)
        self.train_cam_sel = (
            np.asarray(train_cam_sel, dtype=np.int64) if train_cam_sel is not None else None
        )
        self.num_train_samples = int(len(self.train_local_ep))
        self.train_draw_counts = np.zeros(self.num_train_samples, dtype=np.int64)

        if val_feats_path is not None:
            self.val_feats_mm = _open_feat_memmap(val_feats_path)
            self.val_offsets = np.load(val_offsets_path, allow_pickle=False).astype(np.int64)
            self.val_lengths = np.load(val_lengths_path, allow_pickle=False).astype(np.int64)
        else:
            self.val_feats_mm = self.feats_mm
            self.val_offsets = self.offsets
            self.val_lengths = self.lengths

        self.val_local_ep = np.asarray(val_local_ep_idx, dtype=np.int64)
        self.val_global_ep = np.asarray(val_global_ep_id, dtype=np.int64)
        self.val_cam_sel = (
            np.asarray(val_cam_sel, dtype=np.int64) if val_cam_sel is not None else None
        )
        self.num_val_samples = int(len(self.val_local_ep))

        # Anti-leakage check
        assert not (set(self.train_global_ep.tolist()) & set(self.val_global_ep.tolist())), (
            f"Train/Val episode overlap in {self.name}!"
        )

        if warm_page_cache:
            # Sequential 64MB read populates OS shared page cache once for ALL DDP ranks!
            with open(feats_path, "rb") as _f:
                while _f.read(64 * 1024 * 1024):
                    pass

    def sample_train_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        s_idx = rng.integers(0, self.num_train_samples, size=batch_size, dtype=np.int64)
        np.add.at(self.train_draw_counts, s_idx, 1)

        loc_ep = self.train_local_ep[s_idx]
        glob_ep = self.train_global_ep[s_idx]
        cam_sel = self.train_cam_sel[s_idx] if self.train_cam_sel is not None else None
        lens = self.lengths[loc_ep]

        t_curr, t_fut, t_neg = _sample_triplets_for_episodes(lens, rng)
        c_curr, p_curr = _gather_windows_from_mm(
            self.feats_mm, self.offsets, self.lengths, loc_ep, t_curr, cam_sel=cam_sel
        )
        c_fut, p_fut = _gather_windows_from_mm(
            self.feats_mm, self.offsets, self.lengths, loc_ep, t_fut, cam_sel=cam_sel
        )
        c_neg, p_neg = _gather_windows_from_mm(
            self.feats_mm, self.offsets, self.lengths, loc_ep, t_neg, cam_sel=cam_sel
        )

        return {
            "clip_curr": torch.from_numpy(c_curr).to(device, non_blocking=True),
            "pad_curr": torch.from_numpy(p_curr).to(device, non_blocking=True),
            "clip_fut": torch.from_numpy(c_fut).to(device, non_blocking=True),
            "pad_fut": torch.from_numpy(p_fut).to(device, non_blocking=True),
            "clip_neg": torch.from_numpy(c_neg).to(device, non_blocking=True),
            "pad_neg": torch.from_numpy(p_neg).to(device, non_blocking=True),
            "ep_ids": torch.from_numpy(glob_ep).to(device, non_blocking=True),
            "ds_ids": torch.full((batch_size,), self.ds_id, dtype=torch.long, device=device),
            "sample_ids": torch.from_numpy(s_idx).to(device, non_blocking=True),
        }

    def gather_val_clips(
        self,
        max_clips: int = 512,
        seed: int = 37123,
        device: torch.device = torch.device("cpu"),
    ) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(seed + self.ds_id * 97)
        n = min(int(max_clips), self.num_val_samples)
        # If num_val_samples < max_clips, take multiple non-overlapping timestamps per val ep
        if self.num_val_samples >= max_clips:
            s_idx = rng.choice(self.num_val_samples, size=n, replace=False)
            loc_ep = self.val_local_ep[s_idx]
            glob_ep = self.val_global_ep[s_idx]
            cam_sel = self.val_cam_sel[s_idx] if self.val_cam_sel is not None else None
            lens = self.val_lengths[loc_ep]
            t_curr, t_fut, t_neg = _sample_triplets_for_episodes(lens, rng)
        else:
            # Gather 2 timestamps per val episode up to max_clips
            s_l, tc_l, tf_l, tn_l = [], [], [], []
            for rep in range(3):
                order = rng.permutation(self.num_val_samples)
                loc = self.val_local_ep[order]
                lens = self.val_lengths[loc]
                tc, tf, tn = _sample_triplets_for_episodes(lens, rng)
                s_l.append(order)
                tc_l.append(tc)
                tf_l.append(tf)
                tn_l.append(tn)
            s_idx = np.concatenate(s_l)[:max_clips]
            t_curr = np.concatenate(tc_l)[:max_clips]
            t_fut = np.concatenate(tf_l)[:max_clips]
            t_neg = np.concatenate(tn_l)[:max_clips]
            loc_ep = self.val_local_ep[s_idx]
            glob_ep = self.val_global_ep[s_idx]
            cam_sel = self.val_cam_sel[s_idx] if self.val_cam_sel is not None else None

        c_curr, p_curr = _gather_windows_from_mm(
            self.val_feats_mm, self.val_offsets, self.val_lengths, loc_ep, t_curr, cam_sel=cam_sel
        )
        c_fut, p_fut = _gather_windows_from_mm(
            self.val_feats_mm, self.val_offsets, self.val_lengths, loc_ep, t_fut, cam_sel=cam_sel
        )
        c_neg, p_neg = _gather_windows_from_mm(
            self.val_feats_mm, self.val_offsets, self.val_lengths, loc_ep, t_neg, cam_sel=cam_sel
        )
        return {
            "clip_curr": torch.from_numpy(c_curr).to(device),
            "pad_curr": torch.from_numpy(p_curr).to(device),
            "clip_fut": torch.from_numpy(c_fut).to(device),
            "pad_fut": torch.from_numpy(p_fut).to(device),
            "clip_neg": torch.from_numpy(c_neg).to(device),
            "pad_neg": torch.from_numpy(p_neg).to(device),
            "ep_ids": torch.from_numpy(glob_ep).to(device),
            "ds_ids": torch.full((len(loc_ep),), self.ds_id, dtype=torch.long, device=device),
        }

    def sampling_stats(self) -> Dict[str, Any]:
        total_draws = int(self.train_draw_counts.sum())
        unique_seen = int((self.train_draw_counts > 0).sum())
        return {
            "num_samples": self.num_train_samples,
            "total_draws": total_draws,
            "unique_seen": unique_seen,
            "coverage_pct": round(100.0 * unique_seen / max(self.num_train_samples, 1), 2),
            "mean_repeat_rate": round(total_draws / max(self.num_train_samples, 1), 4),
            "max_draws_single_sample": int(self.train_draw_counts.max()) if self.num_train_samples > 0 else 0,
        }


class E37MultiSourceDataBank:
    """Unified 60K multi-source RGB-only data bank for E37 pretraining."""

    def __init__(self, *, warm_page_cache: bool = False):
        t0 = time.monotonic()
        splits_path = E37_MANIFEST_DIR / "selected_splits.json"
        assert splits_path.is_file(), f"Missing E37 manifest splits: {splits_path}"
        splits = json.loads(splits_path.read_text())

        # 0. DROID (50,000 train samples = 25,000 eps x 2 cam configs, shared underlying ep_id!)
        d_tr = splits["droid_train_eps"]
        d_va = splits["droid_val_eps"]
        d_tr_loc = np.repeat([r["local_ep_idx"] for r in d_tr], 2).astype(np.int64)
        d_tr_glob = np.repeat([r["source_ep_idx"] for r in d_tr], 2).astype(np.int64)
        d_tr_cam = np.tile(np.array([[0, 2], [1, 2]], dtype=np.int64), (len(d_tr), 1))

        d_va_loc = np.repeat([r["local_ep_idx"] for r in d_va], 2).astype(np.int64)
        d_va_glob = np.repeat([r["source_ep_idx"] for r in d_va], 2).astype(np.int64)
        d_va_cam = np.tile(np.array([[0, 2], [1, 2]], dtype=np.int64), (len(d_va), 1))

        self.bank_droid = SingleSourceBank(
            name="droid",
            ds_id=0,
            feats_path=E37_DROID_CACHE_DIR / "train_feats.raw",
            offsets_path=E37_DROID_CACHE_DIR / "train_offsets.npy",
            lengths_path=E37_DROID_CACHE_DIR / "train_lengths.npy",
            train_local_ep_idx=d_tr_loc,
            train_global_ep_id=d_tr_glob,
            train_cam_sel=d_tr_cam,
            val_feats_path=E37_DROID_CACHE_DIR / "val_feats.raw",
            val_offsets_path=E37_DROID_CACHE_DIR / "val_offsets.npy",
            val_lengths_path=E37_DROID_CACHE_DIR / "val_lengths.npy",
            val_local_ep_idx=d_va_loc,
            val_global_ep_id=d_va_glob,
            val_cam_sel=d_va_cam,
            warm_page_cache=warm_page_cache,
        )

        # 1. LIBERO Chain (5,714 train)
        ch_tr = np.asarray(splits["chain_train_ids"], dtype=np.int64)
        ch_va = np.asarray(splits["chain_val_ids"], dtype=np.int64)
        self.bank_chain = SingleSourceBank(
            name="libero_chain",
            ds_id=1,
            feats_path=E9_DENSE_CACHE_DIR / "frame_features.npy",
            offsets_path=E9_DENSE_CACHE_DIR / "frame_offsets.npy",
            lengths_path=E9_DENSE_CACHE_DIR / "ep_lengths.npy",
            train_local_ep_idx=ch_tr,
            train_global_ep_id=1_000_000 + ch_tr,
            train_cam_sel=None,
            val_local_ep_idx=ch_va,
            val_global_ep_id=1_000_000 + ch_va,
            val_cam_sel=None,
            warm_page_cache=warm_page_cache,
        )

        # 2. LIBERO Combination (2,486 train)
        co_tr = np.asarray(splits["combo_train_ids"], dtype=np.int64)
        co_va = np.asarray(splits["combo_val_ids"], dtype=np.int64)
        self.bank_combo = SingleSourceBank(
            name="libero_combination",
            ds_id=2,
            feats_path=E30_COMBO_CACHE_DIR / "frame_features.npy",
            offsets_path=E30_COMBO_CACHE_DIR / "frame_offsets.npy",
            lengths_path=E30_COMBO_CACHE_DIR / "ep_lengths.npy",
            train_local_ep_idx=co_tr,
            train_global_ep_id=2_000_000 + co_tr,
            train_cam_sel=None,
            val_local_ep_idx=co_va,
            val_global_ep_id=2_000_000 + co_va,
            val_cam_sel=None,
            warm_page_cache=warm_page_cache,
        )

        # 3. RLBench-18 (1,800 train)
        rl_tr = np.asarray(splits["rlbench_train_ids"], dtype=np.int64)
        rl_va = np.asarray(splits["rlbench_val_ids"], dtype=np.int64)
        self.bank_rlb = SingleSourceBank(
            name="rlbench",
            ds_id=3,
            feats_path=RLBENCH_TRAIN1800_DIR / "frame_features.npy",
            offsets_path=RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
            lengths_path=RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
            train_local_ep_idx=rl_tr,
            train_global_ep_id=3_000_000 + rl_tr,
            train_cam_sel=None,
            val_feats_path=E18_RLBENCH_CACHE_DIR / "frame_features.npy",
            val_offsets_path=E18_RLBENCH_CACHE_DIR / "frame_offsets.npy",
            val_lengths_path=E18_RLBENCH_CACHE_DIR / "ep_lengths.npy",
            val_local_ep_idx=rl_va,
            val_global_ep_id=3_500_000 + rl_va,
            val_cam_sel=None,
            warm_page_cache=warm_page_cache,
        )

        self.banks: List[SingleSourceBank] = [
            self.bank_droid,
            self.bank_chain,
            self.bank_combo,
            self.bank_rlb,
        ]
        self.total_train_samples = sum(b.num_train_samples for b in self.banks)
        assert self.total_train_samples == 60_000, f"Expected 60,000, got {self.total_train_samples}"
        self.load_elapsed_sec = round(time.monotonic() - t0, 2)

    def sample_batch(
        self,
        splits: Tuple[int, int, int, int],
        rngs: List[np.random.Generator],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        parts = [
            b.sample_train_batch(bs, r, device)
            for b, bs, r in zip(self.banks, splits, rngs)
            if bs > 0
        ]
        return {
            k: torch.cat([p[k] for p in parts], dim=0)
            for k in parts[0].keys()
        }

    def sampling_summary(self) -> Dict[str, Any]:
        return {b.name: b.sampling_stats() for b in self.banks}
