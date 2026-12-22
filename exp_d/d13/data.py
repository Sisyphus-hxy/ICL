"""D13 Multi-Source Unlabeled Video Data Pool (LIBERO + DROID 30K).

Key design guarantees:
  1. Strict physical-time alignment (W=0, 0.80s behavior window, 4 sampled frames @ 5.0 Hz):
       - LIBERO (20 FPS, stride=4 -> dt=0.20s, frame_step=1): 4 frames = 0.80s.
       - DROID  (15 FPS, stride=3 -> dt=0.20s, frame_step=1; OR stride=1 -> frame_step=3):
         automatically verifies `frame_step * stride / fps == 0.20s` and raises on mismatch.
  2. Strict same-physical-trajectory isolation on DROID:
       - Both `(exterior_1_left, wrist_left)` and `(exterior_2_left, wrist_left)` from the
         same DROID physical trajectory share the EXACT same `ep_id = DROID_EP_ID_BASE + raw_ep_id`.
       - DROID training batches draw `B=256` distinct physical trajectories (never putting two
         camera pairs of the same trajectory in the same training batch), and Router masks
         `ep_query != ep_donor` so multi-view eval pools also NEVER match same-trajectory views.
  3. Balanced domain-alternating full batches (`B=256`):
       - LIBERO batch: exact D2/D3 `176 Chain + 80 Combination = 256` (`68.75% / 31.25%`).
       - DROID  batch: `256` distinct physical trajectories (randomly picking `left_wrist` vs
         `right_wrist` per trajectory when both exterior views exist).
  4. Tiered memory-safe storage for 256 GB multi-user host + 85–96 GiB GPUs:
       - LIBERO (~50 GiB FP16): supports `gpu` (zero host RAM, immune to page-cache eviction!),
         `ram`, or `mmap`.
       - DROID (~100–215 GB FP16): supports `gpu` (if fits), `ram` (if fits), `slab` (bounded
         contiguous rotating macro-block slab with sequential background prefetch &
         `posix_fadvise(DONTNEED)` — zero random seek stalls & bounded RAM!), or `mmap`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex

from . import (
    CHAIN_CLIPS_PER_BATCH,
    CHUNK_FRAMES_S4,
    COMBO_CLIPS_PER_BATCH,
    DINO_DIM,
    DROID_EP_ID_BASE,
    DROID_RAW_FPS,
    DROID_RAW_STRIDE,
    LIBERO_P4X4_CACHE_DIR,
    LIBERO_RAW_FPS,
    LIBERO_RAW_STRIDE,
    LIBERO_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_4X4,
    PRETRAIN_BATCH_SIZE,
    TARGET_DT_SEC,
    TARGET_WINDOW_SEC,
    resolve_droid_cache_dir,
)


def _fadvise_dontneed(path: Path) -> None:
    """Hint Linux kernel to drop OS page-cache pages for a file after sequential read."""
    fn = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fn is None or flag is None:
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            fn(fd, 0, 0, flag)
        finally:
            os.close(fd)
    except OSError:
        pass


def _open_array_memmap(path: Path) -> np.ndarray:
    """Open `.npy` via mmap OR `.raw` + matching `*_shape.json` via np.memmap."""
    path = Path(path)
    if path.suffix == ".raw":
        shape_p = path.parent / path.name.replace("_feats.raw", "_shape.json").replace("_patches.raw", "_shape.json")
        meta = json.loads(shape_p.read_text())
        return np.memmap(path, dtype=np.dtype(meta["dtype"]), mode="r", shape=tuple(meta["shape"]))
    return np.load(path, mmap_mode="r")


def _sample_strided_triplets(
    lens: np.ndarray,
    rng: np.random.Generator,
    *,
    chunk_frames: int = CHUNK_FRAMES_S4,
    frame_step: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample strictly non-overlapping `(k_curr, k_fut, k_neg)` start indices at `frame_step` spacing.

    - Current clip occupies `[k_curr + i * frame_step for i in 0..chunk_frames-1]`.
    - Future clip starts strictly after current clip at `k_fut = k_curr + chunk_frames * frame_step`.
    - Negative clip is at least `chunk_frames * frame_step` away from `k_curr` within the same episode.
    """
    B = len(lens)
    span = int(chunk_frames) * int(frame_step)
    max_curr = np.maximum(lens - span - 1, 0)
    k_curr = (rng.random(B) * (max_curr + 1)).astype(np.int64)
    k_fut = np.minimum(k_curr + span, np.maximum(lens - 1, 0))

    max_any = np.maximum(lens - span, 0)
    k_neg = (rng.random(B) * (max_any + 1)).astype(np.int64)
    too_close = np.abs(k_neg - k_curr) < span
    if too_close.any():
        alt = (k_curr + np.maximum(lens // 2, span)) % np.maximum(max_any + 1, 1)
        k_neg = np.where(too_close, alt, k_neg)
    return k_curr, k_fut, k_neg


def _extract_physical_ep_id(rec: Dict[str, Any], fallback_idx: int) -> int:
    """Extract canonical integer DROID physical trajectory ID across manifest conventions."""
    for key in ("physical_ep_id", "raw_episode_id", "episode_index", "droid_ep_id", "orig_ep_id"):
        if key in rec and rec[key] is not None:
            return int(rec[key])
    # Fallback: parse digits from source_id / demo_key if camera suffix is appended
    for key in ("source_id", "sample_id", "episode_key"):
        val = rec.get(key)
        if isinstance(val, str):
            m = re.search(r"ep(?:isode)?[_-]?(\d+)", val)
            if m:
                return int(m.group(1))
    if "ep_id" in rec and rec["ep_id"] is not None:
        return int(rec["ep_id"])
    return int(fallback_idx)


def _detect_camera_layout(cameras: Sequence[str], num_cams: int) -> Dict[str, Any]:
    """Identify exterior & wrist camera indices from camera names and tensor shape."""
    cam_list = [str(c) for c in cameras] if cameras else []
    if num_cams == 3:
        wrist_candidates = [i for i, c in enumerate(cam_list) if "wrist" in c.lower() or "hand" in c.lower()]
        wrist_idx = wrist_candidates[0] if wrist_candidates else 2
        ext_indices = [i for i in range(3) if i != wrist_idx]
        return {
            "num_stored_cams": 3,
            "cameras": cam_list or ["exterior_1_left", "exterior_2_left", "wrist_left"],
            "wrist_idx": wrist_idx,
            "ext_indices": ext_indices,
            "cam_pairs": [(ext_indices[0], wrist_idx), (ext_indices[1], wrist_idx)],
            "pair_names": ("left_wrist", "right_wrist"),
        }
    if num_cams == 2:
        return {
            "num_stored_cams": 2,
            "cameras": cam_list or ["exterior", "wrist_left"],
            "wrist_idx": 1,
            "ext_indices": [0],
            "cam_pairs": [(0, 1)],
            "pair_names": ("dual_view",),
        }
    raise ValueError(f"Unsupported DROID stored camera count: {num_cams} (cameras={cam_list})")


INVALID_DROID_TASKS = frozenset({"no action", "none", "invalid", "do nothing"})


def _stratified_select_indices(
    items: List[Tuple[int, str]],
    target_n: int,
    seed: int,
) -> List[int]:
    """Deterministically select `target_n` items stratified round-robin across group keys
    (strictly offline dataset curation for lab/scene diversity; never exposed to training)."""
    if target_n > len(items):
        raise ValueError(f"Requested {target_n} items, only {len(items)} available")
    if target_n == len(items):
        return sorted(i for i, _ in items)

    rng = np.random.default_rng(seed)
    by_group: Dict[str, List[int]] = defaultdict(list)
    for idx, key in items:
        by_group[key].append(idx)

    groups = sorted(by_group.keys())
    rng.shuffle(groups)
    queues: List[List[int]] = []
    for g in groups:
        arr = list(by_group[g])
        rng.shuffle(arr)
        queues.append(arr)

    selected: List[int] = []
    round_idx = 0
    while len(selected) < target_n:
        progressed = False
        for q in queues:
            if round_idx < len(q):
                selected.append(q[round_idx])
                progressed = True
                if len(selected) == target_n:
                    break
        if not progressed:
            break
        round_idx += 1

    assert len(selected) == target_n
    return sorted(selected)


def _split_sha256(ids: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(sorted(ids), dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


@dataclass
class DroidViewRecord:
    """One view-record (3-cam stacked, 3-cam per-camera-shards, or 2-cam view) on disk."""
    physical_ep_id: int       # Raw DROID episode_index
    global_ep_id: int         # DROID_EP_ID_BASE + physical_ep_id (disjoint from LIBERO!)
    split: str                # "train" | "val" | "test"
    patches_file: str         # Relative path under cache_dir (or cam0 shard for per_camera_shards)
    offset: int               # Frame offset inside patches_file (or cam0 shard offset)
    length: int               # Number of cached frames
    camera_config: str        # "3cam" | "left_wrist" | "right_wrist" | "dual_view"
    num_stored_cams: int      # 2 or 3
    cam_files: Optional[Tuple[str, ...]] = None    # Set for layout=="per_camera_shards"
    cam_offsets: Optional[Tuple[int, ...]] = None  # Per-camera shard offsets matching cam_files


class DroidP4x4Index:
    """Format-agnostic, temporally-verified index for DROID 30K DINOv2 4x4 patch caches.

    Automatically supports:
      - Format 0 (Canonical DROID 1.0.1 extraction): `layout == "per_camera_shards"`
                  (`episodes_manifest.json` + `meta.json` + 3D per-camera shard arrays
                  `shards/{cam}_shard_XX_of_16_patches.npy` of shape `(N, 16, 768)` FP16).
                  Automatically curates a deterministic, stratified DROID 30K Train +
                  1,500 Val + 1,500 Test split when reading the full 95,658-episode cache.
      - Format A: Sharded stacked 4D layout (`shards/*_meta.json` + `shards/*_patches.npy`),
                  matching `caches/dinov2_reg_b14_s4_p4x4_liberogen` & `..._rlbench`.
      - Format B: Root manifest (`episodes_manifest.json` or `droid_pack_meta.json` or
                  `episodes.json` + `meta.json`) pointing to 4D `.npy` or `.raw` files.
      - Format C: Compact split files (`train_patches.npy`, `train_offsets.npy`, `train_lengths.npy`,
                  plus optional `val_*` files and `meta.json`).

    Strictly enforces:
      - Temporal alignment: `frame_step * stride / fps == 0.20s` -> 4 frames = 0.80s (1.25 Hz).
      - Physical trajectory grouping: multiple camera pairs of the same physical episode share
        the exact same `global_ep_id = DROID_EP_ID_BASE + physical_ep_id`.
      - Zero train/val/test physical episode overlap.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        *,
        max_train_phys_eps: Optional[int] = 30_000,
        default_val_eps: int = 1_500,
        default_test_eps: int = 1_500,
        min_clean_frames: int = 12,
        max_clean_frames: int = 500,
        val_split_seed: int = 13042,
        strict_temporal_check: bool = True,
        require_verified: bool = True,
    ):
        self.cache_dir = resolve_droid_cache_dir(cache_dir)
        if not self.cache_dir.is_dir():
            raise FileNotFoundError(
                f"DROID 30K DINOv2 4x4 cache directory not found: {self.cache_dir}. "
                "Set --droid-cache-dir or D13_DROID_CACHE_DIR once cache extraction completes."
            )

        meta_path = self.cache_dir / "meta.json"
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        ext_cfg = self.meta.get("extraction", {})

        self.fps = float(
            self.meta.get("fps", self.meta.get("fps_raw", ext_cfg.get("fps", DROID_RAW_FPS)))
        )
        self.stride = int(self.meta.get("stride", ext_cfg.get("temporal_stride", DROID_RAW_STRIDE)))
        dt_cached = float(self.stride) / self.fps
        self.frame_step = max(1, int(round(TARGET_DT_SEC / dt_cached)))
        self.effective_dt_sec = float(self.frame_step) * dt_cached
        self.effective_window_sec = float(CHUNK_FRAMES_S4) * self.effective_dt_sec

        if strict_temporal_check and abs(self.effective_dt_sec - TARGET_DT_SEC) > 0.025:
            raise ValueError(
                f"DROID temporal alignment mismatch! fps={self.fps}, stride={self.stride} -> "
                f"dt_cached={dt_cached:.4f}s, frame_step={self.frame_step}, "
                f"effective_dt={self.effective_dt_sec:.4f}s (expected {TARGET_DT_SEC:.4f}s for 0.80s window)."
            )

        self.min_valid_frames = CHUNK_FRAMES_S4 * self.frame_step + 1
        self.layout: str = str(self.meta.get("layout", "stacked_4d"))
        self.is_per_camera_shards: bool = False
        self.verification_status: Optional[str] = None
        self.curation_stats: Dict[str, Any] = {}
        self._max_train_phys_eps = max_train_phys_eps
        self._default_val_eps = int(default_val_eps)
        self._default_test_eps = int(default_test_eps)
        self._min_clean_frames = int(min_clean_frames)
        self._max_clean_frames = int(max_clean_frames)
        self._val_split_seed = int(val_split_seed)
        self._require_verified = bool(require_verified)

        records, sample_shape, sample_dtype, discovered_cams = self._discover_records()
        assert len(records) > 0, f"No valid DROID episode records found in {self.cache_dir}"

        # Verify patch grid & hidden dim
        if self.is_per_camera_shards:
            assert len(sample_shape) == 3, f"Expected 3D per-camera patches (N, 16, 768), got {sample_shape}"
            assert sample_shape[1] == NUM_PATCHES_4X4 and sample_shape[2] == DINO_DIM, (
                f"Expected (*, {NUM_PATCHES_4X4}, {DINO_DIM}), got {sample_shape}"
            )
            self.num_stored_cams = len(discovered_cams)
            cam_names = list(discovered_cams)
        else:
            assert len(sample_shape) == 4, f"Expected 4D patches (N, C, 16, 768), got {sample_shape}"
            assert sample_shape[2] == NUM_PATCHES_4X4 and sample_shape[3] == DINO_DIM, (
                f"Expected (*, C, {NUM_PATCHES_4X4}, {DINO_DIM}), got {sample_shape}"
            )
            self.num_stored_cams = int(sample_shape[1])
            cam_names = self.meta.get("cameras", ext_cfg.get("cameras", []))

        self.storage_dtype = str(sample_dtype)
        self.cam_layout = _detect_camera_layout(cam_names, self.num_stored_cams)

        # Filter out too-short episodes (cannot form non-overlapping curr + fut 0.8s chunks)
        self.dropped_short_records = 0
        valid_records: List[DroidViewRecord] = []
        for r in records:
            if r.length < self.min_valid_frames:
                self.dropped_short_records += 1
                continue
            r.num_stored_cams = self.num_stored_cams
            valid_records.append(r)

        # Ensure strict physical-episode-disjoint train / val / test splits
        has_explicit_val = any(r.split == "val" for r in valid_records)
        if not has_explicit_val:
            all_phys = sorted({r.physical_ep_id for r in valid_records if r.split == "train"})
            n_val = min(int(default_val_eps), max(1, len(all_phys) // 10))
            rng = np.random.default_rng(val_split_seed)
            val_phys = set(rng.choice(all_phys, size=n_val, replace=False).tolist())
            for r in valid_records:
                if r.split == "train" and r.physical_ep_id in val_phys:
                    r.split = "val"
            self.val_split_source = f"deterministic_holdout(seed={val_split_seed}, n_phys={n_val})"
        elif not hasattr(self, "val_split_source"):
            self.val_split_source = "explicit_cache_split"

        self.records_by_split: Dict[str, List[DroidViewRecord]] = {"train": [], "val": [], "test": []}
        self.phys_groups_by_split: Dict[str, Dict[int, List[DroidViewRecord]]] = {
            "train": defaultdict(list),
            "val": defaultdict(list),
            "test": defaultdict(list),
        }
        for r in valid_records:
            sp = r.split if r.split in self.records_by_split else "train"
            self.records_by_split[sp].append(r)
            self.phys_groups_by_split[sp][r.physical_ep_id].append(r)

        # Strict zero-overlap assertion across splits on physical_ep_id!
        tr_p = set(self.phys_groups_by_split["train"].keys())
        va_p = set(self.phys_groups_by_split["val"].keys())
        te_p = set(self.phys_groups_by_split["test"].keys())
        assert not (tr_p & va_p), f"DROID train/val physical episode overlap: {len(tr_p & va_p)}"
        assert not (tr_p & te_p), f"DROID train/test physical episode overlap: {len(tr_p & te_p)}"
        assert not (va_p & te_p), f"DROID val/test physical episode overlap: {len(va_p & te_p)}"

        # Sort records by (patches_file, offset) for fast sequential IO
        for sp in self.records_by_split:
            self.records_by_split[sp].sort(key=lambda r: (r.patches_file, r.offset))

    def _discover_per_camera_shards(
        self,
    ) -> Optional[Tuple[List[DroidViewRecord], Tuple[int, ...], np.dtype, List[str]]]:
        """Detect & curate `layout == 'per_camera_shards'` produced by `dinov2/extract_droid.py`."""
        mf_path = self.cache_dir / "episodes_manifest.json"
        vr_path = self.cache_dir / "verification_report.json"

        is_pcs = self.meta.get("layout") == "per_camera_shards"
        manifest: Optional[Dict[str, Any]] = None
        if not is_pcs and mf_path.is_file():
            # Peek manifest only if meta didn't already declare layout
            manifest = json.loads(mf_path.read_text())
            is_pcs = isinstance(manifest, dict) and manifest.get("layout") == "per_camera_shards"

        if not is_pcs:
            # Check if extraction is still in progress (pre_flight_summary exists, manifest doesn't)
            if (self.cache_dir / "pre_flight_summary.json").is_file() and not mf_path.is_file():
                raise RuntimeError(
                    f"DROID per_camera_shards cache at {self.cache_dir} is still extracting "
                    "(missing finalized episodes_manifest.json & verification_report.json)."
                )
            return None

        if vr_path.is_file():
            vr = json.loads(vr_path.read_text())
            self.verification_status = str(vr.get("status", "UNKNOWN"))
            if self._require_verified and self.verification_status != "PASS":
                raise RuntimeError(
                    f"DROID cache verification_report.json status is {self.verification_status!r} != 'PASS'"
                )
        elif self._require_verified:
            raise RuntimeError(
                f"DROID per_camera_shards cache at {self.cache_dir} missing verification_report.json "
                "(extraction/finalization not complete yet)."
            )

        if manifest is None:
            assert mf_path.is_file(), f"Missing episodes_manifest.json in {self.cache_dir}"
            manifest = json.loads(mf_path.read_text())

        cameras = list(manifest.get("cameras") or self.meta.get("cameras") or ("exterior_1_left", "exterior_2_left", "wrist_left"))
        assert len(cameras) in (2, 3), f"Expected 2 or 3 cameras in per_camera_shards, got {cameras}"
        raw_eps: List[Dict[str, Any]] = manifest.get("episodes", [])
        assert len(raw_eps) > 0, f"Empty episodes list in {mf_path}"

        # Inspect sample shape/dtype from first shard of first camera
        first_cam_info = raw_eps[0]["cameras"][cameras[0]]
        first_path = self.cache_dir / first_cam_info["patches_file"]
        assert first_path.is_file(), f"Missing shard array {first_path}"
        mm0 = np.load(first_path, mmap_mode="r")
        sample_shape = tuple(mm0.shape)
        sample_dtype = mm0.dtype
        del mm0

        self.layout = "per_camera_shards"
        self.is_per_camera_shards = True

        # Check if manifest already carries explicit splits, otherwise perform clean stratified curation
        has_explicit_split = any("split" in ep for ep in raw_eps[: min(64, len(raw_eps))])
        n_raw = len(raw_eps)
        target_train = self._max_train_phys_eps
        do_30k_curate = (
            (not has_explicit_split)
            and (target_train is not None)
            and (n_raw > int(target_train) + self._default_val_eps)
        )

        if do_30k_curate:
            assert target_train is not None
            n_val = int(self._default_val_eps)
            n_test = int(self._default_test_eps)
            filter_stats = {
                "total_raw_episodes": n_raw,
                "dropped_short": 0,
                "dropped_long": 0,
                "dropped_invalid_task": 0,
                "clean_pool": 0,
                "selected_train": int(target_train),
                "selected_val": n_val,
                "selected_test": n_test,
                "min_clean_frames": self._min_clean_frames,
                "max_clean_frames": self._max_clean_frames,
                "curation_seed": self._val_split_seed,
            }
            clean_items: List[Tuple[int, str]] = []
            ep_by_idx: Dict[int, Dict[str, Any]] = {}
            for i, ep in enumerate(raw_eps):
                ei = int(ep["ep_id"])
                ln = int(ep["length"])
                if ln < self._min_clean_frames:
                    filter_stats["dropped_short"] += 1
                    continue
                if ln > self._max_clean_frames:
                    filter_stats["dropped_long"] += 1
                    continue
                t_str = str(ep.get("task", "")).strip()
                if t_str.lower() in INVALID_DROID_TASKS:
                    filter_stats["dropped_invalid_task"] += 1
                    continue
                bucket = ei // 500
                gkey = f"{t_str.lower()[:48]}__b{bucket}" if t_str else f"unlabeled__b{bucket}"
                clean_items.append((ei, gkey))
                ep_by_idx[ei] = ep

            filter_stats["clean_pool"] = len(clean_items)
            need_total = int(target_train) + n_val + n_test
            if len(clean_items) < need_total:
                raise RuntimeError(
                    f"Only {len(clean_items):,} clean DROID episodes available, need {need_total:,}."
                )
            chosen_ids = _stratified_select_indices(clean_items, need_total, seed=self._val_split_seed)
            rng = np.random.default_rng(self._val_split_seed + 101)
            perm = rng.permutation(chosen_ids)
            val_ids = set(int(x) for x in perm[:n_val].tolist())
            test_ids = set(int(x) for x in perm[n_val : n_val + n_test].tolist())
            train_ids = set(int(x) for x in perm[n_val + n_test :].tolist())
            assert len(train_ids) == int(target_train)
            assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids)

            filter_stats["train_ids_sha256"] = _split_sha256(train_ids)
            filter_stats["val_ids_sha256"] = _split_sha256(val_ids)
            filter_stats["test_ids_sha256"] = _split_sha256(test_ids)
            self.curation_stats = filter_stats
            self.val_split_source = (
                f"stratified_droid30k_curation(seed={self._val_split_seed}, "
                f"train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)})"
            )

            records: List[DroidViewRecord] = []
            for ei in chosen_ids:
                ep = ep_by_idx[ei]
                sp = "val" if ei in val_ids else ("test" if ei in test_ids else "train")
                cams_d = ep["cameras"]
                c_files = tuple(str(cams_d[c]["patches_file"]) for c in cameras)
                c_offs = tuple(int(cams_d[c]["shard_offset"]) for c in cameras)
                records.append(
                    DroidViewRecord(
                        physical_ep_id=ei,
                        global_ep_id=DROID_EP_ID_BASE + ei,
                        split=sp,
                        patches_file=c_files[0],
                        offset=c_offs[0],
                        length=int(ep["length"]),
                        camera_config="3cam" if len(cameras) == 3 else "dual_view",
                        num_stored_cams=len(cameras),
                        cam_files=c_files,
                        cam_offsets=c_offs,
                    )
                )
            return records, sample_shape, sample_dtype, cameras

        # Smaller or pre-split per_camera_shards dataset: keep all valid records
        records = []
        for i, ep in enumerate(raw_eps):
            ei = int(ep.get("ep_id", i))
            cams_d = ep["cameras"]
            c_files = tuple(str(cams_d[c]["patches_file"]) for c in cameras)
            c_offs = tuple(int(cams_d[c]["shard_offset"]) for c in cameras)
            records.append(
                DroidViewRecord(
                    physical_ep_id=ei,
                    global_ep_id=DROID_EP_ID_BASE + ei,
                    split=str(ep.get("split", "train")).lower(),
                    patches_file=c_files[0],
                    offset=c_offs[0],
                    length=int(ep["length"]),
                    camera_config="3cam" if len(cameras) == 3 else "dual_view",
                    num_stored_cams=len(cameras),
                    cam_files=c_files,
                    cam_offsets=c_offs,
                )
            )
        return records, sample_shape, sample_dtype, cameras

    def _discover_records(self) -> Tuple[List[DroidViewRecord], Tuple[int, ...], np.dtype, List[str]]:
        # Format 0: per_camera_shards (canonical dinov2/extract_droid.py output)
        pcs = self._discover_per_camera_shards()
        if pcs is not None:
            return pcs

        records: List[DroidViewRecord] = []
        sample_shape: Optional[Tuple[int, ...]] = None
        sample_dtype: Optional[np.dtype] = None

        # Format A: shards/*_meta.json (exact LIBERO / RLBench DINOv2 stacked 4D cache convention)
        shards_dir = self.cache_dir / "shards"
        shard_metas = sorted(shards_dir.glob("*_meta.json")) if shards_dir.is_dir() else []
        if shard_metas:
            for mp in shard_metas:
                sm = json.loads(mp.read_text())
                pf = sm.get("patches_file")
                if not pf:
                    continue
                pp = self.cache_dir / pf
                if not pp.is_file():
                    continue
                if sample_shape is None:
                    mm = _open_array_memmap(pp)
                    sample_shape = tuple(mm.shape)
                    sample_dtype = mm.dtype
                    del mm
                for i, rec in enumerate(sm.get("episodes", [])):
                    phys = _extract_physical_ep_id(rec, i)
                    records.append(
                        DroidViewRecord(
                            physical_ep_id=phys,
                            global_ep_id=DROID_EP_ID_BASE + phys,
                            split=str(rec.get("split", "train")).lower(),
                            patches_file=str(pf),
                            offset=int(rec["offset"]),
                            length=int(rec["length"]),
                            camera_config=str(rec.get("camera_config", "3cam" if sample_shape[1] == 3 else "dual_view")),
                            num_stored_cams=int(sample_shape[1]),
                        )
                    )
            assert sample_shape is not None and sample_dtype is not None
            return records, sample_shape, sample_dtype, []

        # Format B: episodes_manifest.json or droid_pack_meta.json or episodes.json
        for mf_name in ("episodes_manifest.json", "droid_pack_meta.json", "episodes.json"):
            mf = self.cache_dir / mf_name
            if not mf.is_file():
                continue
            raw = json.loads(mf.read_text())
            ep_list = raw.get("episodes", raw if isinstance(raw, list) else [])
            if not ep_list and ("train_eps" in raw or "val_eps" in raw):
                for sp_k, def_pf in (("train_eps", "train_patches.npy"), ("val_eps", "val_patches.npy")):
                    for rec in raw.get(sp_k, []):
                        r2 = dict(rec)
                        r2.setdefault("split", "train" if sp_k == "train_eps" else "val")
                        if "patches_file" not in r2:
                            for cand_f in (def_pf, def_pf.replace("patches.npy", "feats.raw"), def_pf.replace("patches", "feats")):
                                if (self.cache_dir / cand_f).is_file():
                                    r2["patches_file"] = cand_f
                                    break
                        ep_list.append(r2)
            if ep_list:
                for i, rec in enumerate(ep_list):
                    pf = rec.get("patches_file") or rec.get("feats_file")
                    if not pf:
                        sp_s = str(rec.get("split", "train")).lower()
                        for cand_f in (f"{sp_s}_patches.npy", "patches.npy", f"{sp_s}_feats.raw"):
                            if (self.cache_dir / cand_f).is_file():
                                pf = cand_f
                                break
                    if not pf or not (self.cache_dir / pf).is_file():
                        continue
                    if sample_shape is None:
                        mm = _open_array_memmap(self.cache_dir / pf)
                        sample_shape = tuple(mm.shape)
                        sample_dtype = mm.dtype
                        del mm
                    phys = _extract_physical_ep_id(rec, i)
                    records.append(
                        DroidViewRecord(
                            physical_ep_id=phys,
                            global_ep_id=DROID_EP_ID_BASE + phys,
                            split=str(rec.get("split", "train")).lower(),
                            patches_file=str(pf),
                            offset=int(rec["offset"]),
                            length=int(rec["length"]),
                            camera_config=str(rec.get("camera_config", "3cam" if sample_shape[1] == 3 else "dual_view")),
                            num_stored_cams=int(sample_shape[1]),
                        )
                    )
                if records:
                    assert sample_shape is not None and sample_dtype is not None
                    return records, sample_shape, sample_dtype, []

        # Format C: flat train_patches.npy + train_offsets.npy + train_lengths.npy
        for sp_s in ("train", "val", "test"):
            for fn in (f"{sp_s}_patches.npy", f"{sp_s}_feats.npy", f"{sp_s}_feats.raw"):
                pp = self.cache_dir / fn
                op = self.cache_dir / f"{sp_s}_offsets.npy"
                lp = self.cache_dir / f"{sp_s}_lengths.npy"
                if pp.is_file() and op.is_file() and lp.is_file():
                    mm = _open_array_memmap(pp)
                    sample_shape = tuple(mm.shape)
                    sample_dtype = mm.dtype
                    del mm
                    offs = np.load(op, allow_pickle=False).astype(np.int64)
                    lens = np.load(lp, allow_pickle=False).astype(np.int64)
                    ep_id_p = self.cache_dir / f"{sp_s}_ep_ids.npy"
                    ep_ids = np.load(ep_id_p, allow_pickle=False).astype(np.int64) if ep_id_p.is_file() else np.arange(len(offs))
                    base_off = {"train": 0, "val": 1_000_000, "test": 2_000_000}[sp_s]
                    for i in range(len(offs)):
                        phys = int(ep_ids[i]) if ep_id_p.is_file() else (base_off + i)
                        records.append(
                            DroidViewRecord(
                                physical_ep_id=phys,
                                global_ep_id=DROID_EP_ID_BASE + phys,
                                split=sp_s,
                                patches_file=fn,
                                offset=int(offs[i]),
                                length=int(lens[i]),
                                camera_config="3cam" if sample_shape[1] == 3 else "dual_view",
                                num_stored_cams=int(sample_shape[1]),
                            )
                        )
                    break

        if not records or sample_shape is None or sample_dtype is None:
            raise RuntimeError(f"Could not detect supported DROID 4x4 cache layout in {self.cache_dir}")
        return records, sample_shape, sample_dtype, []

    def save_split_manifest(self, out_path: Path) -> None:
        """Persist deterministic physical-episode split IDs for full reproducibility."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cache_dir": str(self.cache_dir),
            "layout": self.layout,
            "val_split_source": self.val_split_source,
            "curation_stats": self.curation_stats,
            "splits": {
                sp: sorted(int(pid) for pid in self.phys_groups_by_split[sp].keys())
                for sp in ("train", "val", "test")
            },
            "split_sha256": {
                sp: _split_sha256(self.phys_groups_by_split[sp].keys())
                for sp in ("train", "val", "test")
            },
        }
        tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n")
        tmp.replace(out_path)

    def split_stats(self, split: str = "train") -> Dict[str, Any]:
        recs = self.records_by_split[split]
        phys_groups = self.phys_groups_by_split[split]
        span = CHUNK_FRAMES_S4 * self.frame_step
        total_frames = sum(r.length for r in recs)
        # Count physical chunks (averaged/max across camera views of same physical trajectory,
        # NOT double-counting physical trajectory time unless explicitly counting view-chunks)
        phys_frames = sum(max(r.length for r in grp) for grp in phys_groups.values())
        phys_nonoverlap_chunks = sum(max(1, max(r.length for r in grp) // span) for grp in phys_groups.values())
        view_nonoverlap_chunks = sum(max(1, r.length // span) for r in recs)
        # If 3-cam records store 2 exterior views in one file, effective view-trajectories = 2 * n_phys
        eff_view_mult = len(self.cam_layout["cam_pairs"]) if self.num_stored_cams == 3 else 1
        eff_view_chunks = view_nonoverlap_chunks * eff_view_mult
        bytes_fp16 = total_frames * self.num_stored_cams * NUM_PATCHES_4X4 * DINO_DIM * 2
        return {
            "split": split,
            "num_physical_episodes": len(phys_groups),
            "num_stored_records": len(recs),
            "num_effective_view_trajectories": len(recs) * eff_view_mult,
            "total_cached_frames": int(total_frames),
            "physical_cached_frames": int(phys_frames),
            "num_physical_chunks_0p8s": int(phys_nonoverlap_chunks),
            "num_view_chunks_0p8s": int(eff_view_chunks),
            "mean_cached_frames_per_ep": round(phys_frames / max(len(phys_groups), 1), 2),
            "mean_sec_per_ep": round((phys_frames / max(len(phys_groups), 1)) * (self.stride / self.fps), 2),
            "disk_gb_fp16": round(bytes_fp16 / 1e9, 3),
            "phys_ids_sha256": _split_sha256(phys_groups.keys()),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "cache_dir": str(self.cache_dir),
            "layout": self.layout,
            "verification_status": self.verification_status,
            "fps": self.fps,
            "stride": self.stride,
            "frame_step": self.frame_step,
            "effective_dt_sec": round(self.effective_dt_sec, 4),
            "effective_window_sec": round(self.effective_window_sec, 4),
            "num_stored_cams": self.num_stored_cams,
            "storage_dtype": self.storage_dtype,
            "cam_layout": self.cam_layout,
            "dropped_short_records": self.dropped_short_records,
            "val_split_source": self.val_split_source,
            "curation_stats": self.curation_stats,
            "splits": {sp: self.split_stats(sp) for sp in ("train", "val", "test")},
        }


class DroidTrainBank:
    """Memory-safe DROID 30K train sampler supporting `gpu`, `ram`, `slab`, and `mmap` modes.

    Always guarantees:
      - Each batch of size `B` draws `B` **distinct physical trajectories** (zero same-trajectory
        multi-view matching inside a batch!), selecting camera pair `(ext_1, wrist)` vs
        `(ext_2, wrist)` uniformly at random per trajectory when both exterior views exist.
      - Output clips have exact shape `(B, 4, 2, 16, 768)` FP16 at `0.20s` frame spacing (`0.80s`).
    """

    def __init__(
        self,
        index: DroidP4x4Index,
        *,
        storage: str = "auto",
        device: torch.device = torch.device("cpu"),
        gpu_budget_gb: float = 20.0,
        ram_budget_gb: float = 40.0,
        slab_gb: float = 14.0,
        slab_refresh_steps: int = 256,
        slab_device: str = "auto",
        slab_seed: int = 13100,
    ):
        self.index = index
        self.device = device
        self.frame_step = index.frame_step
        self.num_stored_cams = index.num_stored_cams
        self.cam_pairs = index.cam_layout["cam_pairs"]

        tr_stats = index.split_stats("train")
        self.disk_gb = float(tr_stats["disk_gb_fp16"])
        self.phys_ids = sorted(index.phys_groups_by_split["train"].keys())
        self.phys_groups = index.phys_groups_by_split["train"]
        self.num_physical_eps = len(self.phys_ids)
        assert self.num_physical_eps >= 2, f"Need >= 2 DROID train physical eps, got {self.num_physical_eps}"

        # Resolve `auto` storage mode safely for 256 GB host + 85/96 GiB GPUs
        if storage == "auto":
            if device.type == "cuda" and self.disk_gb <= gpu_budget_gb:
                storage = "gpu"
            elif self.disk_gb <= ram_budget_gb:
                storage = "ram"
            else:
                storage = "slab"
        assert storage in ("gpu", "ram", "slab", "mmap"), f"Unsupported droid storage={storage!r}"
        self.storage = storage

        # Resolve active slab device (`cuda` keeps hot DROID slab directly in GPU VRAM!)
        if slab_device == "auto":
            if self.storage == "slab" and device.type == "cuda":
                total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
                used_vram_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
                free_vram_gib = total_vram_gib - used_vram_gib
                slab_gib = float(slab_gb) / 1.07374
                # Keep >= 16 GiB headroom for model, optimizer, EMA, Anchor & B=256 activations
                slab_device = "cuda" if free_vram_gib >= (slab_gib + 16.0) else "cpu"
            else:
                slab_device = "cpu"
        assert slab_device in ("cpu", "cuda"), f"Unsupported slab_device={slab_device!r}"
        if slab_device == "cuda" and device.type != "cuda":
            slab_device = "cpu"
        self.slab_device = slab_device

        # Backing buffers
        self._resident_feats: Optional[torch.Tensor] = None
        self._resident_rec_loc: Dict[Tuple[str, int], Tuple[int, int]] = {}
        self._mm_cache: Dict[str, np.ndarray] = {}

        # Slab state (reused GPU slab + single CPU staging buffer when slab_device == "cuda")
        self._slab_gb = float(slab_gb)
        self._slab_refresh_steps = max(1, int(slab_refresh_steps))
        self._slab_steps_used = 0
        self._slab_rng = np.random.default_rng(slab_seed)
        self._macro_blocks: List[List[int]] = []
        self._block_cursor = 0
        self._slab_max_frames: int = 0
        self._cpu_staging: Optional[torch.Tensor] = None
        self._gpu_slab: Optional[torch.Tensor] = None
        self._active_slab: Optional[Dict[str, Any]] = None
        self._next_slab_fut: Optional[Future] = None
        self._slab_ex: Optional[ThreadPoolExecutor] = None
        self._slab_lock = threading.Lock()

        # Draw statistics (tracks unique physical episode coverage)
        self.phys_draw_counts = np.zeros(self.num_physical_eps, dtype=np.int64)
        self._phys_to_slot = {pid: i for i, pid in enumerate(self.phys_ids)}

        if self.storage in ("gpu", "ram"):
            self._load_all_resident(target_device=(device if self.storage == "gpu" else torch.device("cpu")))
        elif self.storage == "slab":
            self._init_rotating_slab()
        else:
            print(
                f"[D13 DROID] Mode=mmap | {self.num_physical_eps:,} physical eps "
                f"({self.disk_gb:.2f} GB FP16 on disk)",
                flush=True,
            )

    def _fill_records_into_tensor(
        self,
        recs: List[DroidViewRecord],
        buf: torch.Tensor,
        rec_loc_out: Dict[Tuple[str, int], Tuple[int, int]],
    ) -> int:
        """Sequentially read `recs` into `buf[:total_frames]` (supports both 4D stacked and
        3D `per_camera_shards` layouts) with ascending shard order, gap coalescing, and
        `posix_fadvise(DONTNEED)` to keep host page cache clean."""
        if not recs:
            return 0

        if recs[0].cam_files is not None:
            # Layout 0: `per_camera_shards` — assign contiguous destination slots once,
            # then sweep each camera's shards in strictly ascending offset order!
            cur = 0
            rec_slots: List[Tuple[DroidViewRecord, int]] = []
            for r in recs:
                rec_loc_out[(r.patches_file, r.offset)] = (cur, r.length)
                rec_slots.append((r, cur))
                cur += r.length
            total_frames = cur
            assert total_frames <= buf.shape[0]

            for c_idx in range(self.num_stored_cams):
                by_file: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
                for r, dst_off in rec_slots:
                    assert r.cam_files is not None and r.cam_offsets is not None
                    by_file[r.cam_files[c_idx]].append((r.cam_offsets[c_idx], r.length, dst_off))

                for pf in sorted(by_file.keys()):
                    pp = self.index.cache_dir / pf
                    mm = _open_array_memmap(pp)
                    items = sorted(by_file[pf], key=lambda x: x[0])
                    i = 0
                    while i < len(items):
                        s0, l0, d0 = items[i]
                        run_start = s0
                        run_end = s0 + l0
                        run = [(s0, l0, d0)]
                        i += 1
                        while i < len(items):
                            sn, ln, dn = items[i]
                            # Coalesce adjacent or small-gap (<=32 frames ≈ 0.78 MB) sequential reads
                            if (sn - run_end) <= 32 and (sn + ln - run_start) <= 4096:
                                run_end = max(run_end, sn + ln)
                                run.append((sn, ln, dn))
                                i += 1
                            else:
                                break
                        arr = np.array(mm[run_start:run_end], dtype=np.float16, copy=True)
                        for sr, lr, dr in run:
                            rel = sr - run_start
                            buf[dr : dr + lr, c_idx].copy_(torch.from_numpy(arr[rel : rel + lr]))
                        del arr
                    del mm
                    _fadvise_dontneed(pp)
            return total_frames

        # Stacked 4D records
        by_file_4d: Dict[str, List[DroidViewRecord]] = defaultdict(list)
        for r in recs:
            by_file_4d[r.patches_file].append(r)

        cur = 0
        for pf in sorted(by_file_4d.keys()):
            pp = self.index.cache_dir / pf
            mm = _open_array_memmap(pp)
            srecs = sorted(by_file_4d[pf], key=lambda r: r.offset)
            i = 0
            while i < len(srecs):
                r0 = srecs[i]
                r_off = r0.offset
                r_end = r0.offset + r0.length
                run4 = [r0]
                i += 1
                while i < len(srecs):
                    rn = srecs[i]
                    if rn.offset == r_end and (rn.offset + rn.length - r_off) <= 4096:
                        r_end = rn.offset + rn.length
                        run4.append(rn)
                        i += 1
                    else:
                        break
                span = r_end - r_off
                arr = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
                buf[cur : cur + span].copy_(torch.from_numpy(arr))
                del arr
                for rr in run4:
                    rec_loc_out[(rr.patches_file, rr.offset)] = (cur, rr.length)
                    cur += rr.length
            del mm
            _fadvise_dontneed(pp)
        return cur

    def _load_all_resident(self, target_device: torch.device) -> None:
        t0 = time.monotonic()
        recs = self.index.records_by_split["train"]
        total_frames = sum(r.length for r in recs)
        print(
            f"[D13 DROID] Loading {len(recs):,} records ({self.num_physical_eps:,} physical eps, "
            f"{total_frames:,} frames, {self.disk_gb:.2f} GB FP16) into {target_device}...",
            flush=True,
        )
        buf = torch.empty(
            (total_frames, self.num_stored_cams, NUM_PATCHES_4X4, DINO_DIM),
            dtype=torch.float16,
            device=target_device,
        )
        written = self._fill_records_into_tensor(recs, buf, self._resident_rec_loc)
        assert written == total_frames
        self._resident_feats = buf
        dt = max(time.monotonic() - t0, 1e-6)
        print(f"[D13 DROID] Resident ready in {dt:.1f}s ({self.disk_gb / dt:.2f} GB/s)", flush=True)

    def _init_rotating_slab(self) -> None:
        """Build shuffled disk-contiguous macro-blocks so each slab mixes labs/scenes uniformly."""
        ordered_phys = sorted(
            self.phys_ids,
            key=lambda pid: (self.phys_groups[pid][0].patches_file, self.phys_groups[pid][0].offset),
        )
        block_size = max(16, min(128, len(ordered_phys) // 16 or len(ordered_phys)))
        self._macro_blocks = [
            ordered_phys[i : i + block_size] for i in range(0, len(ordered_phys), block_size)
        ]
        self._slab_rng.shuffle(self._macro_blocks)
        self._block_cursor = 0

        bytes_per_frame = self.num_stored_cams * NUM_PATCHES_4X4 * DINO_DIM * 2
        max_ep_frames = max(sum(r.length for r in self.phys_groups[pid]) for pid in self.phys_ids)
        total_all_frames = sum(r.length for r in self.index.records_by_split["train"])
        self._slab_max_frames = min(
            total_all_frames,
            max(int(self._slab_gb * 1e9 / bytes_per_frame), max_ep_frames, 256),
        )

        self._slab_ex = ThreadPoolExecutor(max_workers=1)
        if self.slab_device == "cuda":
            # Pre-allocate ONE reusable CPU staging buffer + ONE reusable GPU slab buffer
            # (eliminates VRAM double-allocation spikes & repeated OS page allocations!)
            self._cpu_staging = torch.empty(
                (self._slab_max_frames, self.num_stored_cams, NUM_PATCHES_4X4, DINO_DIM),
                dtype=torch.float16,
                device="cpu",
            )
            self._gpu_slab = torch.empty(
                (self._slab_max_frames, self.num_stored_cams, NUM_PATCHES_4X4, DINO_DIM),
                dtype=torch.float16,
                device=self.device,
            )
            meta0 = self._load_next_slab_sync(into_buf=self._cpu_staging)
            n0 = int(meta0["n_frames"])
            self._gpu_slab[:n0].copy_(self._cpu_staging[:n0], non_blocking=False)
            meta0["feats"] = self._gpu_slab[:n0]
            self._active_slab = meta0
            self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, self._cpu_staging)
        else:
            self._active_slab = self._load_next_slab_sync(into_buf=None)
            self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, None)

        slab_actual_gb = self._active_slab["n_frames"] * bytes_per_frame / 1e9
        print(
            f"[D13 DROID] Mode=slab/{self.slab_device} (budget={self._slab_gb:.1f} GB, actual={slab_actual_gb:.2f} GB, "
            f"refresh={self._slab_refresh_steps} DROID steps, "
            f"active_eps={len(self._active_slab['phys_ids']):,}/{self.num_physical_eps:,}, "
            f"blocks={len(self._macro_blocks)}, init_load={self._active_slab['load_sec']:.1f}s)",
            flush=True,
        )

    def _load_next_slab_sync(self, into_buf: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """Sequentially read macro-blocks from disk strictly within `self._slab_max_frames`."""
        t0 = time.monotonic()
        max_frames = int(self._slab_max_frames)

        chosen_phys: List[int] = []
        chosen_recs: List[DroidViewRecord] = []
        frame_budget = 0
        with self._slab_lock:
            n_blocks = len(self._macro_blocks)
            blocks_taken = 0
            while blocks_taken < n_blocks:
                if self._block_cursor >= n_blocks:
                    self._slab_rng.shuffle(self._macro_blocks)
                    self._block_cursor = 0
                blk = self._macro_blocks[self._block_cursor]
                blk_recs = [r for pid in blk for r in self.phys_groups[pid]]
                blk_frames = sum(r.length for r in blk_recs)
                if chosen_phys and (frame_budget + blk_frames > max_frames):
                    break
                self._block_cursor += 1
                blocks_taken += 1
                if frame_budget + blk_frames <= max_frames:
                    chosen_phys.extend(blk)
                    chosen_recs.extend(blk_recs)
                    frame_budget += blk_frames
                else:
                    # Single block exceeds max_frames (e.g. tiny unit-test slab): pack eps up to cap
                    for pid in blk:
                        precs = self.phys_groups[pid]
                        pf_n = sum(r.length for r in precs)
                        if chosen_phys and (frame_budget + pf_n > max_frames):
                            break
                        chosen_phys.append(pid)
                        chosen_recs.extend(precs)
                        frame_budget += pf_n
                    break
                if len(chosen_phys) >= self.num_physical_eps:
                    break

        chosen_recs.sort(key=lambda r: (r.patches_file, r.offset))
        total_frames = sum(r.length for r in chosen_recs)
        if into_buf is not None:
            assert total_frames <= into_buf.shape[0], f"Slab overflow: {total_frames} > {into_buf.shape[0]}"
            feats = into_buf[:total_frames]
        else:
            feats = torch.empty(
                (total_frames, self.num_stored_cams, NUM_PATCHES_4X4, DINO_DIM),
                dtype=torch.float16,
                device="cpu",
            )
        rec_loc: Dict[Tuple[str, int], Tuple[int, int]] = {}
        written = self._fill_records_into_tensor(chosen_recs, feats, rec_loc)
        assert written == total_frames
        return {
            "feats": feats if into_buf is None else None,
            "n_frames": total_frames,
            "phys_ids": sorted(set(chosen_phys)),
            "rec_loc": rec_loc,
            "load_sec": round(time.monotonic() - t0, 2),
        }

    def _maybe_rotate_slab(self) -> None:
        if self.storage != "slab":
            return
        self._slab_steps_used += 1
        if self._slab_steps_used >= self._slab_refresh_steps and self._next_slab_fut is not None:
            if self._next_slab_fut.done() or self._slab_steps_used >= self._slab_refresh_steps * 2:
                nxt = self._next_slab_fut.result()
                self._slab_steps_used = 0
                assert self._slab_ex is not None
                if self.slab_device == "cuda":
                    assert self._gpu_slab is not None and self._cpu_staging is not None
                    # Ensure prior GPU gathers from `_gpu_slab` finish before overwriting
                    torch.cuda.synchronize(self.device)
                    n_f = int(nxt["n_frames"])
                    self._gpu_slab[:n_f].copy_(self._cpu_staging[:n_f], non_blocking=False)
                    nxt["feats"] = self._gpu_slab[:n_f]
                    self._active_slab = nxt
                    self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, self._cpu_staging)
                else:
                    self._active_slab = nxt
                    self._next_slab_fut = self._slab_ex.submit(self._load_next_slab_sync, None)

    def _gather_from_tensor(
        self,
        feats: torch.Tensor,
        offs: np.ndarray,
        lens: np.ndarray,
        starts: np.ndarray,
        cam_sel: Optional[np.ndarray],
    ) -> torch.Tensor:
        step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :] * self.frame_step
        safe = np.minimum(starts[:, None] + step, np.maximum(lens - 1, 0)[:, None])
        flat_idx = torch.from_numpy((offs[:, None] + safe).reshape(-1)).to(
            device=feats.device, non_blocking=(feats.device.type == "cuda")
        )
        gathered = feats[flat_idx].reshape(
            len(offs), CHUNK_FRAMES_S4, self.num_stored_cams, NUM_PATCHES_4X4, DINO_DIM
        )
        if cam_sel is None or self.num_stored_cams == NUM_CAMERAS:
            return gathered
        # Select 2 cameras `(ext_i, wrist)` per sample from 3-camera tensor
        B = len(offs)
        b_idx = torch.arange(B, device=gathered.device)[:, None, None]
        l_idx = torch.arange(CHUNK_FRAMES_S4, device=gathered.device)[None, :, None]
        c_idx = torch.from_numpy(cam_sel).to(device=gathered.device)[:, None, :]
        return gathered[b_idx, l_idx, c_idx]

    def _gather_from_mmap(
        self,
        recs: List[DroidViewRecord],
        starts: np.ndarray,
        cam_sel: Optional[np.ndarray],
    ) -> torch.Tensor:
        B = len(recs)
        out = torch.empty((B, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64) * self.frame_step
        for i, rec in enumerate(recs):
            idx = np.minimum(int(starts[i]) + step, rec.length - 1)
            if rec.cam_files is not None and rec.cam_offsets is not None:
                c_pair = tuple(int(c) for c in cam_sel[i]) if cam_sel is not None else (0, 1)
                for dst_c, src_c in enumerate(c_pair):
                    pf = rec.cam_files[src_c]
                    if pf not in self._mm_cache:
                        self._mm_cache[pf] = _open_array_memmap(self.index.cache_dir / pf)
                    arr_c = np.array(self._mm_cache[pf][rec.cam_offsets[src_c] + idx], dtype=np.float16, copy=True)
                    out[i, :, dst_c] = torch.from_numpy(arr_c)
            else:
                pf = rec.patches_file
                if pf not in self._mm_cache:
                    self._mm_cache[pf] = _open_array_memmap(self.index.cache_dir / pf)
                arr = np.array(self._mm_cache[pf][rec.offset + idx], dtype=np.float16, copy=True)
                if cam_sel is not None and self.num_stored_cams == 3:
                    arr = arr[:, cam_sel[i], :, :]
                out[i] = torch.from_numpy(arr)
        return out

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Deterministically sample global `batch_size` DISTINCT physical DROID trajectories."""
        assert batch_size % world_size == 0
        if self.storage == "slab":
            assert self._active_slab is not None
            pool_phys = self._active_slab["phys_ids"]
            rec_loc = self._active_slab["rec_loc"]
            feats_src = self._active_slab["feats"]
        else:
            pool_phys = self.phys_ids
            rec_loc = self._resident_rec_loc
            feats_src = self._resident_feats

        replace = len(pool_phys) < batch_size
        chosen_idx = rng.choice(len(pool_phys), size=batch_size, replace=replace)
        chosen_phys = [pool_phys[int(i)] for i in chosen_idx.tolist()]

        # Select one camera-pair record per distinct physical trajectory (random across available views!)
        chosen_recs: List[DroidViewRecord] = []
        cam_sel_list: List[Tuple[int, int]] = []
        for pid in chosen_phys:
            grp = self.phys_groups[pid]
            if len(grp) == 1:
                rec = grp[0]
            else:
                rec = grp[int(rng.integers(0, len(grp)))]
            chosen_recs.append(rec)
            if self.num_stored_cams == 3:
                pair = self.cam_pairs[int(rng.integers(0, len(self.cam_pairs)))]
                cam_sel_list.append(pair)
            else:
                cam_sel_list.append((0, 1))

        gids = np.array([r.global_ep_id for r in chosen_recs], dtype=np.int64)
        lens = np.array([r.length for r in chosen_recs], dtype=np.int64)
        kc, kf, kn = _sample_strided_triplets(lens, rng, frame_step=self.frame_step)
        cam_sel_np = np.array(cam_sel_list, dtype=np.int64) if self.num_stored_cams == 3 else None

        # Track physical episode draw counts
        for pid in chosen_phys:
            self.phys_draw_counts[self._phys_to_slot[pid]] += 1

        per_r = batch_size // world_size
        lo = rank * per_r
        hi = lo + per_r
        sub_recs = chosen_recs[lo:hi]
        sub_lens = lens[lo:hi]
        sub_cam = cam_sel_np[lo:hi] if cam_sel_np is not None else None

        if self.storage == "mmap":
            cc = self._gather_from_mmap(sub_recs, kc[lo:hi], sub_cam)
            cf = self._gather_from_mmap(sub_recs, kf[lo:hi], sub_cam)
            cn = self._gather_from_mmap(sub_recs, kn[lo:hi], sub_cam)
        else:
            assert feats_src is not None
            sub_offs = np.array([rec_loc[(r.patches_file, r.offset)][0] for r in sub_recs], dtype=np.int64)
            cc = self._gather_from_tensor(feats_src, sub_offs, sub_lens, kc[lo:hi], sub_cam)
            cf = self._gather_from_tensor(feats_src, sub_offs, sub_lens, kf[lo:hi], sub_cam)
            cn = self._gather_from_tensor(feats_src, sub_offs, sub_lens, kn[lo:hi], sub_cam)

        if self.storage == "slab":
            self._maybe_rotate_slab()

        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "ep_ids": torch.from_numpy(gids[lo:hi]),
            "task_ids_diag": torch.full((per_r,), -1, dtype=torch.long),
            "domain": "droid",
        }

    def coverage_stats(self) -> Dict[str, Any]:
        tot_draws = int(self.phys_draw_counts.sum())
        seen = int((self.phys_draw_counts > 0).sum())
        return {
            "num_physical_eps": self.num_physical_eps,
            "total_draws": tot_draws,
            "unique_eps_seen": seen,
            "unique_eps_coverage_pct": round(100.0 * seen / max(self.num_physical_eps, 1), 2),
            "mean_draws_per_ep": round(tot_draws / max(self.num_physical_eps, 1), 2),
        }

    def close(self) -> None:
        if self._slab_ex is not None:
            self._slab_ex.shutdown(wait=True)
            self._slab_ex = None
        self._mm_cache.clear()
        self._cpu_staging = None
        self._gpu_slab = None
        self._active_slab = None


def build_droid_val_packs(
    index: DroidP4x4Index,
    *,
    max_clips: int = 512,
    max_paired_views: int = 256,
    seed: int = 13222,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Build held-out DROID validation packs (standard + paired L/R views for cross-view audits)."""
    rng = np.random.default_rng(seed)
    val_phys = sorted(index.phys_groups_by_split["val"].keys())
    assert len(val_phys) > 0, "DROID index has zero validation physical episodes!"

    n_sel = min(int(max_clips), len(val_phys))
    chosen_phys = sorted(rng.choice(val_phys, size=n_sel, replace=False).tolist())
    step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64) * index.frame_step

    cc = torch.empty((n_sel, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
    cf = torch.empty((n_sel, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
    cn = torch.empty((n_sel, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
    vep = torch.empty((n_sel,), dtype=torch.long)

    # Also build paired (left_wrist, right_wrist) pack when 2 exterior views exist
    paired_cc_l, paired_cc_r, paired_cf_l, paired_cf_r, paired_ep = [], [], [], [], []
    mm_cache: Dict[str, np.ndarray] = {}

    def _read_rec(rec: DroidViewRecord, start_k: int, cam_pair: Optional[Tuple[int, int]]) -> torch.Tensor:
        idx = np.minimum(int(start_k) + step, rec.length - 1)
        if rec.cam_files is not None and rec.cam_offsets is not None:
            c_pair = cam_pair if cam_pair is not None else (0, 1)
            out_r = torch.empty((CHUNK_FRAMES_S4, len(c_pair), NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            for dst_c, src_c in enumerate(c_pair):
                pf = rec.cam_files[src_c]
                if pf not in mm_cache:
                    mm_cache[pf] = _open_array_memmap(index.cache_dir / pf)
                arr_c = np.array(mm_cache[pf][rec.cam_offsets[src_c] + idx], dtype=np.float16, copy=True)
                out_r[:, dst_c] = torch.from_numpy(arr_c)
            return out_r
        pf = rec.patches_file
        if pf not in mm_cache:
            mm_cache[pf] = _open_array_memmap(index.cache_dir / pf)
        arr = np.array(mm_cache[pf][rec.offset + idx], dtype=np.float16, copy=True)
        if cam_pair is not None and index.num_stored_cams == 3:
            arr = arr[:, list(cam_pair), :, :]
        return torch.from_numpy(arr)

    lens = np.array([index.phys_groups_by_split["val"][pid][0].length for pid in chosen_phys], dtype=np.int64)
    kc, kf, kn = _sample_strided_triplets(lens, rng, frame_step=index.frame_step)

    for i, pid in enumerate(chosen_phys):
        grp = index.phys_groups_by_split["val"][pid]
        if index.num_stored_cams == 3:
            rec = grp[0]
            pair_pick = index.cam_layout["cam_pairs"][i % len(index.cam_layout["cam_pairs"])]
            cc[i] = _read_rec(rec, int(kc[i]), pair_pick)
            cf[i] = _read_rec(rec, int(kf[i]), pair_pick)
            cn[i] = _read_rec(rec, int(kn[i]), pair_pick)
            vep[i] = rec.global_ep_id
            if len(paired_ep) < max_paired_views and len(index.cam_layout["cam_pairs"]) >= 2:
                p0, p1 = index.cam_layout["cam_pairs"][0], index.cam_layout["cam_pairs"][1]
                paired_cc_l.append(_read_rec(rec, int(kc[i]), p0))
                paired_cc_r.append(_read_rec(rec, int(kc[i]), p1))
                paired_cf_l.append(_read_rec(rec, int(kf[i]), p0))
                paired_cf_r.append(_read_rec(rec, int(kf[i]), p1))
                paired_ep.append(rec.global_ep_id)
        else:
            rec = grp[i % len(grp)]
            cc[i] = _read_rec(rec, int(kc[i]), None)
            cf[i] = _read_rec(rec, int(kf[i]), None)
            cn[i] = _read_rec(rec, int(kn[i]), None)
            vep[i] = rec.global_ep_id
            if len(paired_ep) < max_paired_views and len(grp) >= 2:
                # Two separate 2-cam view records for the SAME physical trajectory!
                r0, r1 = grp[0], grp[1]
                k_min = min(r0.length, r1.length)
                k_c0 = min(int(kc[i]), max(k_min - CHUNK_FRAMES_S4 * index.frame_step - 1, 0))
                k_f0 = min(k_c0 + CHUNK_FRAMES_S4 * index.frame_step, max(k_min - 1, 0))
                paired_cc_l.append(_read_rec(r0, k_c0, None))
                paired_cc_r.append(_read_rec(r1, k_c0, None))
                paired_cf_l.append(_read_rec(r0, k_f0, None))
                paired_cf_r.append(_read_rec(r1, k_f0, None))
                paired_ep.append(r0.global_ep_id)

    mm_cache.clear()

    packs: Dict[str, Dict[str, torch.Tensor]] = {
        "droid": {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "ep_ids": vep,
            "task_ids": torch.full((n_sel,), -1, dtype=torch.long),
        }
    }
    if paired_ep:
        packs["droid_paired_views"] = {
            "clip_curr_left": torch.stack(paired_cc_l, dim=0),
            "clip_curr_right": torch.stack(paired_cc_r, dim=0),
            "clip_fut_left": torch.stack(paired_cf_l, dim=0),
            "clip_fut_right": torch.stack(paired_cf_r, dim=0),
            "ep_ids": torch.tensor(paired_ep, dtype=torch.long),
        }
    return packs


class LiberoTrainBank:
    """LIBERO-Gen train bank (Chain + Combination, 176:80 batch mix) with `gpu` / `ram` / `mmap` storage."""

    def __init__(
        self,
        *,
        p4x4_cache_dir: Path = LIBERO_P4X4_CACHE_DIR,
        s4_cache_dir: Path = LIBERO_S4_CACHE_DIR,
        storage: str = "auto",
        device: torch.device = torch.device("cpu"),
        val_clips_per_bm: int = 512,
        val_seed: int = 42123,
    ):
        self.p4x4_cache_dir = Path(p4x4_cache_dir)
        self.s4_cache_dir = Path(s4_cache_dir)
        self.benchmarks = ("chain", "combination")

        train_recs: Dict[int, Dict[str, Any]] = {}
        val_recs_by_bm: Dict[str, List[Dict[str, Any]]] = {bm: [] for bm in self.benchmarks}
        test_gids_by_bm: Dict[str, List[int]] = {bm: [] for bm in self.benchmarks}
        train_gids_by_bm: Dict[str, List[int]] = {bm: [] for bm in self.benchmarks}

        for bm in self.benchmarks:
            idx = P4x4ShardIndex(
                p4x4_cache_dir=self.p4x4_cache_dir,
                s4_cache_dir=self.s4_cache_dir,
                benchmark=bm,
            )
            for gid, rec in idx.records_by_gid.items():
                ln = int(rec["length"])
                if ln < CHUNK_FRAMES_S4 + 1:
                    continue
                if rec["split"] == "train":
                    train_recs[gid] = rec
                    train_gids_by_bm[bm].append(gid)
                elif rec["split"] == "val":
                    val_recs_by_bm[bm].append(rec)
                elif rec["split"] == "test":
                    test_gids_by_bm[bm].append(gid)

        # Strict isolation assertion: zero overlap across train / val / test
        tr_set = set(train_recs.keys())
        va_set = {int(r["ep_id"]) for bm in self.benchmarks for r in val_recs_by_bm[bm]}
        te_set = {g for bm in self.benchmarks for g in test_gids_by_bm[bm]}
        assert not (tr_set & va_set), "LIBERO train/val overlap!"
        assert not (tr_set & te_set), "LIBERO train/test overlap!"
        assert not (va_set & te_set), "LIBERO val/test overlap!"

        ordered = sorted(
            train_recs.keys(),
            key=lambda g: (train_recs[g]["patches_file"], int(train_recs[g]["offset"])),
        )
        total_frames = sum(int(train_recs[g]["length"]) for g in ordered)
        self.disk_gb = total_frames * NUM_CAMERAS * NUM_PATCHES_4X4 * DINO_DIM * 2 / 1e9

        if storage == "auto":
            if device.type == "cuda":
                vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
                # 50 GiB FP16 fits comfortably on 85 GiB RTX 6000D and 96 GiB Blackwell!
                storage = "gpu" if vram_gb >= (self.disk_gb / 1.07374 + 18.0) else "ram"
            else:
                storage = "ram"
        assert storage in ("gpu", "ram", "mmap"), f"Unsupported libero storage={storage!r}"
        self.storage = storage
        self.storage_device = device if storage == "gpu" else torch.device("cpu")

        self.train_recs = train_recs
        self._feats: Optional[torch.Tensor] = None
        self._mm_cache: Dict[str, np.ndarray] = {}
        loc: Dict[int, Tuple[int, int]] = {}

        if self.storage in ("gpu", "ram"):
            t0 = time.monotonic()
            print(
                f"[D13 LIBERO] Loading {len(ordered):,} train eps ({total_frames:,} s4-frames, "
                f"{self.disk_gb:.2f} GB FP16) into {self.storage_device}...",
                flush=True,
            )
            self._feats = torch.empty(
                (total_frames, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM),
                dtype=torch.float16,
                device=self.storage_device,
            )
            by_shard: Dict[str, List[int]] = defaultdict(list)
            for g in ordered:
                by_shard[train_recs[g]["patches_file"]].append(g)

            cur = 0
            for pf in sorted(by_shard.keys()):
                pp = self.p4x4_cache_dir / pf
                mm = np.load(pp, mmap_mode="r")
                sgids = by_shard[pf]
                i = 0
                while i < len(sgids):
                    g0 = sgids[i]
                    r_off = int(train_recs[g0]["offset"])
                    r_end = r_off + int(train_recs[g0]["length"])
                    run = [g0]
                    i += 1
                    while i < len(sgids):
                        gn = sgids[i]
                        n_off = int(train_recs[gn]["offset"])
                        n_len = int(train_recs[gn]["length"])
                        if n_off == r_end and (n_off + n_len - r_off) <= 2048:
                            r_end = n_off + n_len
                            run.append(gn)
                            i += 1
                        else:
                            break
                    span = r_end - r_off
                    arr = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
                    self._feats[cur : cur + span].copy_(torch.from_numpy(arr))
                    del arr
                    for rg in run:
                        rl = int(train_recs[rg]["length"])
                        loc[rg] = (cur, rl)
                        cur += rl
                del mm
                _fadvise_dontneed(pp)
            assert cur == total_frames
            dt = max(time.monotonic() - t0, 1e-6)
            print(f"[D13 LIBERO] Ready in {dt:.1f}s ({self.disk_gb / dt:.2f} GB/s)", flush=True)
        else:
            for g in ordered:
                loc[g] = (int(train_recs[g]["offset"]), int(train_recs[g]["length"]))
            print(
                f"[D13 LIBERO] Mode=mmap | {len(ordered):,} train eps ({total_frames:,} s4-frames)",
                flush=True,
            )

        self.bm_meta: Dict[str, Dict[str, Any]] = {}
        task_base = {"chain": 0, "combination": 1000}
        for bm in self.benchmarks:
            gids = sorted(train_gids_by_bm[bm])
            offs = np.array([loc[g][0] for g in gids], dtype=np.int64)
            lens = np.array([loc[g][1] for g in gids], dtype=np.int64)
            task_names = sorted({str(train_recs[g]["task"]) for g in gids})
            t2id = {t: task_base[bm] + i for i, t in enumerate(task_names)}
            tids = np.array([t2id[str(train_recs[g]["task"])] for g in gids], dtype=np.int64)
            self.bm_meta[bm] = {
                "gids": np.array(gids, dtype=np.int64),
                "offs": offs,
                "lens": lens,
                "tids": tids,
                "pfiles": [train_recs[g]["patches_file"] for g in gids],
                "draw_counts": np.zeros(len(gids), dtype=np.int64),
                "num_chunks_0p8s": int(sum(max(1, int(l) // CHUNK_FRAMES_S4) for l in lens.tolist())),
            }

        # Held-out validation packs (Chain 512 + Combo 512)
        self.val_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        vrng = np.random.default_rng(val_seed)
        step_offs = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)
        for bm in self.benchmarks:
            vrecs = sorted(val_recs_by_bm[bm], key=lambda r: int(r["ep_id"]))
            chosen_idx = vrng.choice(len(vrecs), size=min(int(val_clips_per_bm), len(vrecs)), replace=False)
            chosen = [vrecs[i] for i in sorted(chosen_idx.tolist())]
            v_tasks = sorted({str(r["task"]) for r in chosen})
            vt2id = {t: task_base[bm] + 5000 + i for i, t in enumerate(v_tasks)}
            N_v = len(chosen)
            cc = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            cf = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            cn = torch.empty((N_v, CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
            vep = torch.empty((N_v,), dtype=torch.long)
            vtid = torch.empty((N_v,), dtype=torch.long)

            mm_v: Dict[str, np.ndarray] = {}
            lens_v = np.array([int(r["length"]) for r in chosen], dtype=np.int64)
            kc_v, kf_v, kn_v = _sample_strided_triplets(lens_v, vrng, frame_step=1)
            for i, rec in enumerate(chosen):
                pf = rec["patches_file"]
                if pf not in mm_v:
                    mm_v[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
                off, ln = int(rec["offset"]), int(rec["length"])
                cc[i] = torch.from_numpy(np.array(mm_v[pf][off + np.minimum(kc_v[i] + step_offs, ln - 1)], dtype=np.float16, copy=True))
                cf[i] = torch.from_numpy(np.array(mm_v[pf][off + np.minimum(kf_v[i] + step_offs, ln - 1)], dtype=np.float16, copy=True))
                cn[i] = torch.from_numpy(np.array(mm_v[pf][off + np.minimum(kn_v[i] + step_offs, ln - 1)], dtype=np.float16, copy=True))
                vep[i] = int(rec["ep_id"])
                vtid[i] = int(vt2id[str(rec["task"])])
            mm_v.clear()
            self.val_packs[f"libero_{bm}"] = {
                "clip_curr": cc,
                "clip_fut": cf,
                "clip_neg": cn,
                "ep_ids": vep,
                "task_ids": vtid,
            }

    @property
    def num_chunks_chain(self) -> int:
        return int(self.bm_meta["chain"]["num_chunks_0p8s"])

    @property
    def num_chunks_combo(self) -> int:
        return int(self.bm_meta["combination"]["num_chunks_0p8s"])

    @property
    def num_chunks_total(self) -> int:
        return self.num_chunks_chain + self.num_chunks_combo

    def _gather_clips(
        self,
        offs: np.ndarray,
        lens: np.ndarray,
        starts: np.ndarray,
        pfiles: Optional[List[str]] = None,
    ) -> torch.Tensor:
        step = np.arange(CHUNK_FRAMES_S4, dtype=np.int64)[None, :]
        safe = np.minimum(starts[:, None] + step, np.maximum(lens - 1, 0)[:, None])
        if self.storage in ("gpu", "ram"):
            assert self._feats is not None
            flat_idx = torch.from_numpy((offs[:, None] + safe).reshape(-1)).to(
                device=self.storage_device, non_blocking=(self.storage_device.type == "cuda")
            )
            return self._feats[flat_idx].reshape(
                len(offs), CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM
            )
        assert pfiles is not None
        out = torch.empty((len(offs), CHUNK_FRAMES_S4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM), dtype=torch.float16)
        for i in range(len(offs)):
            pf = pfiles[i]
            if pf not in self._mm_cache:
                self._mm_cache[pf] = np.load(self.p4x4_cache_dir / pf, mmap_mode="r")
            out[i] = torch.from_numpy(np.array(self._mm_cache[pf][offs[i] + safe[i]], dtype=np.float16, copy=True))
        return out

    def sample_batch(
        self,
        rng: np.random.Generator,
        *,
        chain_clips: int = CHAIN_CLIPS_PER_BATCH,
        combo_clips: int = COMBO_CLIPS_PER_BATCH,
        rank: int = 0,
        world_size: int = 1,
    ) -> Dict[str, torch.Tensor]:
        """Sample exact D2/D3 balanced LIBERO batch (`176 Chain + 80 Combination = 256`)."""
        parts_off, parts_len, parts_gid, parts_tid, parts_pf = [], [], [], [], []
        for bm, n_c in (("chain", chain_clips), ("combination", combo_clips)):
            m = self.bm_meta[bm]
            replace = len(m["gids"]) < int(n_c)
            sel = rng.choice(len(m["gids"]), size=int(n_c), replace=replace)
            np.add.at(m["draw_counts"], sel, 1)
            parts_off.append(m["offs"][sel])
            parts_len.append(m["lens"][sel])
            parts_gid.append(m["gids"][sel])
            parts_tid.append(m["tids"][sel])
            parts_pf.extend([m["pfiles"][int(i)] for i in sel.tolist()])

        offs = np.concatenate(parts_off, axis=0)
        lens = np.concatenate(parts_len, axis=0)
        gids = np.concatenate(parts_gid, axis=0)
        tids = np.concatenate(parts_tid, axis=0)
        perm = rng.permutation(len(offs))
        offs, lens, gids, tids = offs[perm], lens[perm], gids[perm], tids[perm]
        pfiles = [parts_pf[int(i)] for i in perm.tolist()]
        kc, kf, kn = _sample_strided_triplets(lens, rng, frame_step=1)

        B_g = len(offs)
        assert B_g % world_size == 0
        per_r = B_g // world_size
        lo = rank * per_r
        hi = lo + per_r

        cc = self._gather_clips(offs[lo:hi], lens[lo:hi], kc[lo:hi], pfiles[lo:hi])
        cf = self._gather_clips(offs[lo:hi], lens[lo:hi], kf[lo:hi], pfiles[lo:hi])
        cn = self._gather_clips(offs[lo:hi], lens[lo:hi], kn[lo:hi], pfiles[lo:hi])
        return {
            "clip_curr": cc,
            "clip_fut": cf,
            "clip_neg": cn,
            "ep_ids": torch.from_numpy(gids[lo:hi]),
            "task_ids_diag": torch.from_numpy(tids[lo:hi]),
            "domain": "libero",
            "chain_clips": int(chain_clips),
            "combo_clips": int(combo_clips),
        }

    def coverage_stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for bm in self.benchmarks:
            dc = self.bm_meta[bm]["draw_counts"]
            seen = int((dc > 0).sum())
            out[bm] = {
                "num_eps": int(len(dc)),
                "total_draws": int(dc.sum()),
                "unique_eps_seen": seen,
                "unique_eps_coverage_pct": round(100.0 * seen / max(len(dc), 1), 2),
            }
        return out

    def close(self) -> None:
        self._mm_cache.clear()


class MultiSourceDataPool:
    """Unified LIBERO + DROID 30K Data Pool serving domain-alternating full B=256 batches."""

    def __init__(
        self,
        *,
        libero_p4x4_dir: Path = LIBERO_P4X4_CACHE_DIR,
        libero_s4_dir: Path = LIBERO_S4_CACHE_DIR,
        droid_cache_dir: Optional[Path] = None,
        libero_storage: str = "auto",
        droid_storage: str = "auto",
        device: torch.device = torch.device("cpu"),
        droid_slab_gb: float = 14.0,
        droid_slab_refresh_steps: int = 256,
        droid_slab_device: str = "auto",
        droid_max_train_eps: Optional[int] = 30_000,
        val_clips_per_split: int = 512,
        droid_chunk_count_mode: str = "physical",
    ):
        self.libero = LiberoTrainBank(
            p4x4_cache_dir=libero_p4x4_dir,
            s4_cache_dir=libero_s4_dir,
            storage=libero_storage,
            device=device,
            val_clips_per_bm=val_clips_per_split,
        )
        self.droid_index = DroidP4x4Index(
            droid_cache_dir,
            max_train_phys_eps=droid_max_train_eps,
        )
        self.droid = DroidTrainBank(
            self.droid_index,
            storage=droid_storage,
            device=device,
            slab_gb=droid_slab_gb,
            slab_refresh_steps=droid_slab_refresh_steps,
            slab_device=droid_slab_device,
        )

        # Validation packs for BOTH LIBERO (chain, combination) and DROID (+ paired L/R views)
        self.val_packs: Dict[str, Dict[str, torch.Tensor]] = {}
        self.val_packs.update(self.libero.val_packs)
        self.val_packs.update(build_droid_val_packs(self.droid_index, max_clips=val_clips_per_split))

        assert droid_chunk_count_mode in ("physical", "view")
        self.droid_chunk_count_mode = droid_chunk_count_mode
        d_stats = self.droid_index.split_stats("train")
        self.n_libero_chunks = self.libero.num_chunks_total
        self.n_droid_chunks = int(
            d_stats["num_physical_chunks_0p8s"]
            if droid_chunk_count_mode == "physical"
            else d_stats["num_view_chunks_0p8s"]
        )

    def sample_domain_batch(
        self,
        domain: str,
        rng: np.random.Generator,
        *,
        batch_size: int = PRETRAIN_BATCH_SIZE,
        rank: int = 0,
        world_size: int = 1,
    ) -> Dict[str, Any]:
        if domain == "libero":
            chain_c = int(round(batch_size * (CHAIN_CLIPS_PER_BATCH / float(PRETRAIN_BATCH_SIZE))))
            combo_c = batch_size - chain_c
            return self.libero.sample_batch(
                rng, chain_clips=chain_c, combo_clips=combo_c, rank=rank, world_size=world_size
            )
        if domain == "droid":
            return self.droid.sample_batch(batch_size, rng, rank=rank, world_size=world_size)
        raise ValueError(f"Unknown domain={domain!r}")

    def close(self) -> None:
        self.libero.close()
        self.droid.close()
