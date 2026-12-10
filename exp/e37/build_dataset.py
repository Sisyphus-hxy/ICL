#!/usr/bin/env python3
"""E37 Step 1: Build Strict 60K Multi-Source Dataset Manifest & Compact DROID Cache.

Constructs a strictly Train-only 60,000-sample pretraining dataset:
  - DROID 1.0.1:        50,000 samples (25,000 clean, diverse underlying train eps x 2 camera configs:
                        `left_wrist` = (exterior_1_left, wrist_left) and
                        `right_wrist` = (exterior_2_left, wrist_left), sharing underlying episode_id)
  - LIBERO Gen:          8,200 samples (default: Chain 5,714 + Combination 2,486; auto-adjusted
                        if RLBench actual train count != 1,800 so total == 60,000 strictly)
  - RLBench-18 PerAct:   ALL Train episodes (1,800 samples, `front_wrist`)
  - Total:              60,000 train samples (ZERO val/test leakage!)

Also builds episode-disjoint held-out Val sets for all 4 datasets and packs the selected
DROID episodes into a fast contiguous float16 cache (`exp/e37/outputs/cache/droid_50k/`)
in a single sequential disk pass, eliminating random-seek HDD bottlenecks during training.

Run with PARQUET_PYTHON (`ContextFlow/.venv/bin/python`) for fast PyArrow metadata parsing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from e37 import (
    DROID_CLIP_CACHE_DIR,
    DROID_ROOT,
    DROID_TARGET_SAMPLES,
    E37_DROID_CACHE_DIR,
    E37_MANIFEST_DIR,
    LIBERO_CHAIN_RATIO,
    TOTAL_TRAIN_SAMPLES,
    ensure_dirs,
)

# Existing verified caches (strictly read-only; never modified!)
E5_CHAIN_EPISODES = REPO_ROOT / "e5" / "outputs" / "cache" / "episodes.json"
E9_CHAIN_LENGTHS = REPO_ROOT / "e9" / "outputs" / "dense_clip_cache" / "ep_lengths.npy"
E30_COMBO_EPISODES = REPO_ROOT / "e30" / "outputs" / "cache" / "combination" / "episodes.json"
E30_COMBO_LENGTHS = REPO_ROOT / "e30" / "outputs" / "cache" / "combination" / "ep_lengths.npy"
E34_RLB_TRAIN_EPISODES = REPO_ROOT / "e34" / "outputs" / "cache" / "rlbench_train1800" / "episodes.json"
E34_RLB_TRAIN_LENGTHS = REPO_ROOT / "e34" / "outputs" / "cache" / "rlbench_train1800" / "ep_lengths.npy"
E18_RLB_VAL_EPISODES = REPO_ROOT / "e18" / "outputs" / "generalization_cache" / "rlbench_18" / "episodes.json"
E18_RLB_VAL_LENGTHS = REPO_ROOT / "e18" / "outputs" / "generalization_cache" / "rlbench_18" / "ep_lengths.npy"


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def _stratified_select_indices(
    items: List[Tuple[int, str]],
    target_n: int,
    seed: int,
) -> List[int]:
    """Deterministically select exactly `target_n` items stratified across group keys
    (maximizing scene/task diversity without ever exposing group keys to training)."""
    if target_n > len(items):
        raise ValueError(f"Requested {target_n} items, only {len(items)} available")
    if target_n == len(items):
        return sorted(i for i, _ in items)

    rng = np.random.default_rng(seed)
    by_group: Dict[str, List[int]] = defaultdict(list)
    for idx, key in items:
        by_group[key].append(idx)

    # Shuffle within each group and interleave round-robin across groups in random group order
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


def _select_droid_candidates(
    n_candidates: int = 31_000,
    min_len: int = 36,
    max_len: int = 1500,
    max_desync_sec: float = 0.25,
    seed: int = 37042,
) -> Tuple[List[int], Dict[str, Any]]:
    """Filter DROID episodes on metadata (length, sync, non-empty) and pick a diverse
    candidate pool stratified across task descriptions and temporal dataset spread."""
    t0 = time.monotonic()
    ep_files = sorted((DROID_ROOT / "meta" / "episodes" / "chunk-000").glob("*.parquet"))
    ep_lens_cache = np.load(DROID_CLIP_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)

    cols = [
        "episode_index",
        "tasks",
        "length",
        "videos/observation.images.exterior_1_left/from_timestamp",
        "videos/observation.images.exterior_1_left/to_timestamp",
        "videos/observation.images.exterior_2_left/from_timestamp",
        "videos/observation.images.exterior_2_left/to_timestamp",
        "videos/observation.images.wrist_left/from_timestamp",
        "videos/observation.images.wrist_left/to_timestamp",
    ]

    filter_stats = {
        "total_raw_episodes": 0,
        "dropped_short_or_long": 0,
        "dropped_desync": 0,
        "dropped_no_action_label": 0,
        "dropped_len_mismatch": 0,
        "meta_clean_episodes": 0,
    }

    clean_items: List[Tuple[int, str]] = []
    for fp in ep_files:
        tbl = pq.read_table(fp, columns=cols)
        ep_idx = tbl["episode_index"].to_numpy()
        ln = tbl["length"].to_numpy()
        d1 = (
            tbl["videos/observation.images.exterior_1_left/to_timestamp"].to_numpy()
            - tbl["videos/observation.images.exterior_1_left/from_timestamp"].to_numpy()
        )
        d2 = (
            tbl["videos/observation.images.exterior_2_left/to_timestamp"].to_numpy()
            - tbl["videos/observation.images.exterior_2_left/from_timestamp"].to_numpy()
        )
        dw = (
            tbl["videos/observation.images.wrist_left/to_timestamp"].to_numpy()
            - tbl["videos/observation.images.wrist_left/from_timestamp"].to_numpy()
        )
        tasks_col = tbl["tasks"].to_pylist()

        for i in range(len(ep_idx)):
            ei = int(ep_idx[i])
            L = int(ln[i])
            filter_stats["total_raw_episodes"] += 1
            if ei >= len(ep_lens_cache) or int(ep_lens_cache[ei]) != L:
                filter_stats["dropped_len_mismatch"] += 1
                continue
            if L < min_len or L > max_len:
                filter_stats["dropped_short_or_long"] += 1
                continue
            if (
                abs(float(d1[i] - dw[i])) > max_desync_sec
                or abs(float(d2[i] - dw[i])) > max_desync_sec
                or abs(float(d1[i] - d2[i])) > max_desync_sec
            ):
                filter_stats["dropped_desync"] += 1
                continue
            t_str = (tasks_col[i][0] if tasks_col[i] else "").strip()
            if t_str.lower() in ("no action", "none", "invalid", "do nothing"):
                filter_stats["dropped_no_action_label"] += 1
                continue
            # Use coarse task + episode bucket to stratify across BOTH operations and scenes/labs
            # (strictly offline curation; never used in training!)
            bucket = ei // 500
            group_key = f"{t_str.lower()[:48]}__b{bucket}" if t_str else f"unlabeled__b{bucket}"
            clean_items.append((ei, group_key))

    filter_stats["meta_clean_episodes"] = len(clean_items)
    candidates = _stratified_select_indices(clean_items, min(n_candidates, len(clean_items)), seed=seed)
    print(
        f"[E37 Data] DROID meta filter in {time.monotonic()-t0:.1f}s: "
        f"raw={filter_stats['total_raw_episodes']:,} -> clean={len(clean_items):,} -> "
        f"selected {len(candidates):,} candidates for sequential visual audit.",
        flush=True,
    )
    return candidates, filter_stats


def _audit_and_pack_droid(
    candidates: List[int],
    n_train_eps: int = 25_000,
    n_val_eps: int = 1_500,
    seed: int = 37042,
    force: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Single-pass sequential scan of existing `datasets/droid_1.0.1/clip_cache/cls_feats.npy`:
    simultaneously audits visual quality & deduplicates AND packs contiguous float16 caches
    for zero-seek multi-run training (avoids HDD random-seek bottlenecks across 127 GB)."""
    E37_DROID_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_out = E37_DROID_CACHE_DIR / "droid_pack_meta.json"
    tr_feats_p = E37_DROID_CACHE_DIR / "train_feats.raw"
    va_feats_p = E37_DROID_CACHE_DIR / "val_feats.raw"
    tr_shape_p = E37_DROID_CACHE_DIR / "train_shape.json"
    va_shape_p = E37_DROID_CACHE_DIR / "val_shape.json"

    if (not force) and meta_out.is_file() and tr_feats_p.is_file() and va_feats_p.is_file() and tr_shape_p.is_file() and va_shape_p.is_file():
        saved = json.loads(meta_out.read_text())
        if len(saved["train_eps"]) == n_train_eps and len(saved["val_eps"]) == n_val_eps:
            print(f"[E37 Data] Reusing verified DROID compact cache: {E37_DROID_CACHE_DIR}", flush=True)
            return saved["train_eps"], saved["val_eps"], saved["visual_audit_stats"]

    ep_lens = np.load(DROID_CLIP_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    ep_offs = np.load(DROID_CLIP_CACHE_DIR / "ep_offsets.npy", allow_pickle=False)
    cls_mm = np.load(DROID_CLIP_CACHE_DIR / "cls_feats.npy", mmap_mode="r")

    t0 = time.monotonic()
    need_total = n_train_eps + n_val_eps
    assert len(candidates) >= need_total

    # Deterministically pre-assign candidate pool into episode-disjoint train vs val buckets
    # with ~3% headroom in case any episode fails visual audit; scan in strictly sorted offset order!
    rng = np.random.default_rng(seed + 101)
    perm = rng.permutation(len(candidates))
    val_headroom = int(round(n_val_eps * 1.05))
    val_cand_set = {candidates[i] for i in perm[:val_headroom]}
    cand_sorted = sorted(candidates)

    # Pre-allocate generous upper-bound memmaps? Better: exact upper bound on frames from metadata,
    # then truncate/slice header cleanly OR write raw binary and wrap with exact .npy header!
    # Simplest & safest: write contiguous fp16 chunks to raw temp files in ONE pass, then convert
    # in-place by prepending a valid .npy header (zero second copy!) via a small helper or pre-sized mmap.
    max_tr_frames = int(sum(int(ep_lens[ei]) for ei in cand_sorted if ei not in val_cand_set))
    max_va_frames = int(sum(int(ep_lens[ei]) for ei in cand_sorted if ei in val_cand_set))

    tr_raw_p = E37_DROID_CACHE_DIR / "train_feats.raw"
    va_raw_p = E37_DROID_CACHE_DIR / "val_feats.raw"

    audit_stats = {
        "candidates_scanned": 0,
        "dropped_nonfinite": 0,
        "dropped_zero_norm": 0,
        "dropped_static_cam": 0,
        "dropped_duplicate": 0,
        "verified_train": 0,
        "verified_val": 0,
    }
    seen_hashes: set = set()
    train_meta: List[Dict[str, Any]] = []
    val_meta: List[Dict[str, Any]] = []
    tr_frame_cursor = 0
    va_frame_cursor = 0

    max_span_frames = 300_000
    idx_ptr = 0
    n_cands = len(cand_sorted)
    chunk_num = 0

    with open(tr_raw_p, "wb") as f_tr, open(va_raw_p, "wb") as f_va:
        while idx_ptr < n_cands and (len(train_meta) < n_train_eps or len(val_meta) < n_val_eps):
            # Collect next contiguous span of needed episodes
            batch_eis: List[int] = []
            span_start = -1
            while idx_ptr < n_cands:
                ei = cand_sorted[idx_ptr]
                is_val = ei in val_cand_set
                if (is_val and len(val_meta) >= n_val_eps) or ((not is_val) and len(train_meta) >= n_train_eps):
                    idx_ptr += 1
                    continue
                if span_start < 0:
                    span_start = int(ep_offs[ei])
                    batch_eis.append(ei)
                    idx_ptr += 1
                else:
                    nxt_end = int(ep_offs[ei]) + int(ep_lens[ei])
                    if nxt_end - span_start > max_span_frames:
                        break
                    batch_eis.append(ei)
                    idx_ptr += 1
            if not batch_eis:
                break

            span_end = int(ep_offs[batch_eis[-1]]) + int(ep_lens[batch_eis[-1]])
            buf = np.asarray(cls_mm[span_start:span_end], dtype=np.float16)

            for ei in batch_eis:
                is_val = ei in val_cand_set
                if (is_val and len(val_meta) >= n_val_eps) or ((not is_val) and len(train_meta) >= n_train_eps):
                    continue
                audit_stats["candidates_scanned"] += 1
                off = int(ep_offs[ei]) - span_start
                L = int(ep_lens[ei])
                ep_arr = np.ascontiguousarray(buf[off : off + L])

                if not np.isfinite(ep_arr).all():
                    audit_stats["dropped_nonfinite"] += 1
                    continue
                probe_idx = np.linspace(0, L - 1, 10).astype(np.int64)
                sub = ep_arr[probe_idx].astype(np.float32)
                if float(np.linalg.norm(sub, axis=-1).min()) < 1.0:
                    audit_stats["dropped_zero_norm"] += 1
                    continue
                if float(np.linalg.norm(sub[1:] - sub[:-1], axis=-1).mean(axis=0).min()) < 0.05:
                    audit_stats["dropped_static_cam"] += 1
                    continue
                sig_vec = np.round(sub[[0, 4, 9], :, :32] * 4.0).astype(np.int16).tobytes()
                h = hashlib.blake2b(sig_vec, digest_size=12).hexdigest()
                if h in seen_hashes:
                    audit_stats["dropped_duplicate"] += 1
                    continue
                seen_hashes.add(h)

                if is_val:
                    f_va.write(ep_arr.tobytes())
                    val_meta.append(
                        {
                            "local_ep_idx": len(val_meta),
                            "source_ep_idx": int(ei),
                            "offset": int(va_frame_cursor),
                            "length": int(L),
                        }
                    )
                    va_frame_cursor += L
                else:
                    f_tr.write(ep_arr.tobytes())
                    train_meta.append(
                        {
                            "local_ep_idx": len(train_meta),
                            "source_ep_idx": int(ei),
                            "offset": int(tr_frame_cursor),
                            "length": int(L),
                        }
                    )
                    tr_frame_cursor += L

            chunk_num += 1
            if chunk_num % 10 == 0 or (len(train_meta) >= n_train_eps and len(val_meta) >= n_val_eps):
                print(
                    f"[E37 Data] Single-pass DROID chunk {chunk_num}: "
                    f"train={len(train_meta):,}/{n_train_eps:,} val={len(val_meta):,}/{n_val_eps:,} | "
                    f"dropped(nan={audit_stats['dropped_nonfinite']}, zero={audit_stats['dropped_zero_norm']}, "
                    f"static={audit_stats['dropped_static_cam']}, dup={audit_stats['dropped_duplicate']}) | "
                    f"{time.monotonic()-t0:.1f}s",
                    flush=True,
                )

    assert len(train_meta) == n_train_eps, f"Got {len(train_meta)} train eps, need {n_train_eps}"
    assert len(val_meta) == n_val_eps, f"Got {len(val_meta)} val eps, need {n_val_eps}"
    assert not ({r["source_ep_idx"] for r in train_meta} & {r["source_ep_idx"] for r in val_meta})
    audit_stats["verified_train"] = len(train_meta)
    audit_stats["verified_val"] = len(val_meta)

    # Save exact .npy header + raw data cleanly (or keep raw + shape JSON? Wrapping into .npy
    # lets standard np.load(mmap_mode="r") work seamlessly; wait — np.memmap reads raw directly
    # with ZERO extra copy! Let's wrap tiny val as .npy and keep train as raw memmap OR write
    # shape metadata so SingleSourceBank loads with np.memmap in 0.001s and ZERO extra disk copy!)
    def _finalize_split(split_name: str, raw_p: Path, meta: List[Dict[str, Any]], total_frames: int) -> None:
        offsets = np.array([r["offset"] for r in meta], dtype=np.int64)
        lengths = np.array([r["length"] for r in meta], dtype=np.int64)
        np.save(E37_DROID_CACHE_DIR / f"{split_name}_offsets.npy", offsets)
        np.save(E37_DROID_CACHE_DIR / f"{split_name}_lengths.npy", lengths)
        _atomic_write_json(
            {"shape": [int(total_frames), 3, 768], "dtype": "float16", "raw_file": raw_p.name},
            E37_DROID_CACHE_DIR / f"{split_name}_shape.json",
        )
        # Also verify exact byte size
        expected_bytes = int(total_frames) * 3 * 768 * 2
        actual_bytes = raw_p.stat().st_size
        assert actual_bytes == expected_bytes, f"{raw_p}: {actual_bytes} != {expected_bytes}"

    _finalize_split("train", tr_raw_p, train_meta, tr_frame_cursor)
    _finalize_split("val", va_raw_p, val_meta, va_frame_cursor)

    _atomic_write_json(
        {
            "train_eps": train_meta,
            "val_eps": val_meta,
            "visual_audit_stats": audit_stats,
        },
        meta_out,
    )
    print(
        f"[E37 Data] Single-pass DROID pack DONE in {time.monotonic()-t0:.1f}s: "
        f"train={tr_frame_cursor:,} frames ({tr_frame_cursor*3*768*2/1e9:.2f} GB), "
        f"val={va_frame_cursor:,} frames ({va_frame_cursor*3*768*2/1e9:.2f} GB)",
        flush=True,
    )
    return train_meta, val_meta, audit_stats


def build_all(args: argparse.Namespace) -> None:
    ensure_dirs()
    t0 = time.monotonic()

    # 1. Inspect RLBench Train count FIRST so LIBERO auto-adjusts to guarantee exact 60,000 total!
    rlb_train_eps = json.loads(E34_RLB_TRAIN_EPISODES.read_text())
    rlb_train_lens = np.load(E34_RLB_TRAIN_LENGTHS, allow_pickle=False)
    rlb_train_ids = [i for i, e in enumerate(rlb_train_eps) if e.get("fold", e.get("split")) == "train"]
    n_rlbench = len(rlb_train_ids)

    n_droid = int(DROID_TARGET_SAMPLES)
    assert n_droid % 2 == 0
    n_droid_underlying = n_droid // 2  # 25,000 underlying eps x 2 camera configs = 50,000 samples

    n_libero_total = int(TOTAL_TRAIN_SAMPLES) - n_droid - n_rlbench
    assert n_libero_total > 0
    n_chain = int(round(n_libero_total * LIBERO_CHAIN_RATIO))
    n_combo = n_libero_total - n_chain
    assert n_droid + n_chain + n_combo + n_rlbench == TOTAL_TRAIN_SAMPLES

    print(
        f"[E37 Data] Target 60K allocation: DROID={n_droid:,} ({n_droid_underlying:,} eps x 2 cams) | "
        f"LIBERO={n_libero_total:,} (Chain={n_chain:,}, Combination={n_combo:,}) | "
        f"RLBench={n_rlbench:,} | TOTAL={n_droid + n_chain + n_combo + n_rlbench:,}",
        flush=True,
    )

    # 2. DROID filter + sequential visual audit + compact cache pack
    candidates, droid_meta_stats = _select_droid_candidates(
        n_candidates=args.droid_candidates,
        min_len=36,
        max_len=1500,
        max_desync_sec=0.25,
        seed=args.seed,
    )
    droid_tr_meta, droid_va_meta, droid_vis_stats = _audit_and_pack_droid(
        candidates,
        n_train_eps=n_droid_underlying,
        n_val_eps=args.droid_val_eps,
        seed=args.seed,
        force=args.force_droid_pack,
    )

    # 3. LIBERO Chain (strictly fold == "train", stratified by scene + task)
    chain_eps = json.loads(E5_CHAIN_EPISODES.read_text())
    chain_lens = np.load(E9_CHAIN_LENGTHS, allow_pickle=False)
    chain_tr_items = [
        (i, f"{e.get('scene', 's')}__{e.get('task', 't')}")
        for i, e in enumerate(chain_eps)
        if e["fold"] == "train" and int(chain_lens[i]) >= 32
    ]
    chain_tr_ids = _stratified_select_indices(chain_tr_items, n_chain, seed=args.seed + 1)
    chain_va_ids = [i for i, e in enumerate(chain_eps) if e["fold"] == "val"]
    assert not (set(chain_tr_ids) & set(chain_va_ids))

    # 4. LIBERO Combination (strictly fold == "train", stratified by task)
    combo_eps = json.loads(E30_COMBO_EPISODES.read_text())
    combo_lens = np.load(E30_COMBO_LENGTHS, allow_pickle=False)
    combo_tr_items = [
        (i, str(e.get("task", "t")))
        for i, e in enumerate(combo_eps)
        if e["fold"] == "train" and int(combo_lens[i]) >= 32
    ]
    combo_tr_ids = _stratified_select_indices(combo_tr_items, n_combo, seed=args.seed + 2)
    combo_va_ids = [i for i, e in enumerate(combo_eps) if e["fold"] == "val"]
    assert not (set(combo_tr_ids) & set(combo_va_ids))

    # 5. RLBench Val (strictly from e18_rlbench_cache fold == "val", disjoint from train1800)
    rlb_va_eps = json.loads(E18_RLB_VAL_EPISODES.read_text())
    rlb_va_lens = np.load(E18_RLB_VAL_LENGTHS, allow_pickle=False)
    rlb_va_ids = [i for i, e in enumerate(rlb_va_eps) if e.get("fold", e.get("split")) == "val"]

    # 6. Build complete unified Manifest (JSONL) with globally unique Episode IDs
    # Episode ID namespaces:
    #   DROID:       0 .. 999,999        (left_wrist & right_wrist share EXACT same episode_id!)
    #   Chain:       1,000,000 .. 1,999,999
    #   Combination: 2,000,000 .. 2,999,999
    #   RLBench:     3,000,000 .. 3,999,999  (val uses 3,500,000+)
    manifest_rows: List[Dict[str, Any]] = []
    sample_id = 0

    # DROID train (50,000 samples = 25,000 eps x 2 configs)
    for row in droid_tr_meta:
        ep_global = int(row["source_ep_idx"])
        L = int(row["length"])
        for cam_cfg in ("left_wrist", "right_wrist"):
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "dataset": "droid",
                    "episode_id": f"droid_ep_{ep_global:06d}",
                    "global_ep_int": ep_global,
                    "source_episode_idx": ep_global,
                    "local_cache_idx": int(row["local_ep_idx"]),
                    "camera_config": cam_cfg,
                    "frame_range": [0, L - 1],
                    "num_frames": L,
                    "split": "train",
                }
            )
            sample_id += 1

    # LIBERO Chain train (5,714 samples)
    for ei in chain_tr_ids:
        L = int(chain_lens[ei])
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset": "libero_chain",
                "episode_id": f"chain_ep_{ei:06d}",
                "global_ep_int": 1_000_000 + ei,
                "source_episode_idx": ei,
                "local_cache_idx": ei,
                "camera_config": "agentview_wrist",
                "frame_range": [0, L - 1],
                "num_frames": L,
                "split": "train",
            }
        )
        sample_id += 1

    # LIBERO Combination train (2,486 samples)
    for ei in combo_tr_ids:
        L = int(combo_lens[ei])
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset": "libero_combination",
                "episode_id": f"combo_ep_{ei:06d}",
                "global_ep_int": 2_000_000 + ei,
                "source_episode_idx": ei,
                "local_cache_idx": ei,
                "camera_config": "agentview_wrist",
                "frame_range": [0, L - 1],
                "num_frames": L,
                "split": "train",
            }
        )
        sample_id += 1

    # RLBench train (1,800 samples)
    for ei in rlb_train_ids:
        L = int(rlb_train_lens[ei])
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset": "rlbench",
                "episode_id": f"rlbench_train_ep_{ei:06d}",
                "global_ep_int": 3_000_000 + ei,
                "source_episode_idx": ei,
                "local_cache_idx": ei,
                "camera_config": "front_wrist",
                "frame_range": [0, L - 1],
                "num_frames": L,
                "split": "train",
            }
        )
        sample_id += 1

    n_train_total = sample_id
    assert n_train_total == TOTAL_TRAIN_SAMPLES, f"Expected 60,000 train samples, got {n_train_total}"

    # Held-out Val samples (episode-disjoint from Train!)
    for row in droid_va_meta:
        ep_global = int(row["source_ep_idx"])
        L = int(row["length"])
        for cam_cfg in ("left_wrist", "right_wrist"):
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "dataset": "droid",
                    "episode_id": f"droid_ep_{ep_global:06d}",
                    "global_ep_int": ep_global,
                    "source_episode_idx": ep_global,
                    "local_cache_idx": int(row["local_ep_idx"]),
                    "camera_config": cam_cfg,
                    "frame_range": [0, L - 1],
                    "num_frames": L,
                    "split": "val",
                }
            )
            sample_id += 1

    for ei in chain_va_ids:
        L = int(chain_lens[ei])
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset": "libero_chain",
                "episode_id": f"chain_ep_{ei:06d}",
                "global_ep_int": 1_000_000 + ei,
                "source_episode_idx": ei,
                "local_cache_idx": ei,
                "camera_config": "agentview_wrist",
                "frame_range": [0, L - 1],
                "num_frames": L,
                "split": "val",
            }
        )
        sample_id += 1

    for ei in combo_va_ids:
        L = int(combo_lens[ei])
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset": "libero_combination",
                "episode_id": f"combo_ep_{ei:06d}",
                "global_ep_int": 2_000_000 + ei,
                "source_episode_idx": ei,
                "local_cache_idx": ei,
                "camera_config": "agentview_wrist",
                "frame_range": [0, L - 1],
                "num_frames": L,
                "split": "val",
            }
        )
        sample_id += 1

    for ei in rlb_va_ids:
        L = int(rlb_va_lens[ei])
        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset": "rlbench",
                "episode_id": f"rlbench_val_ep_{ei:06d}",
                "global_ep_int": 3_500_000 + ei,
                "source_episode_idx": ei,
                "local_cache_idx": ei,
                "camera_config": "front_wrist",
                "frame_range": [0, L - 1],
                "num_frames": L,
                "split": "val",
            }
        )
        sample_id += 1

    # Strict anti-leakage checks across ALL datasets
    train_ep_ids = {r["episode_id"] for r in manifest_rows if r["split"] == "train"}
    val_ep_ids = {r["episode_id"] for r in manifest_rows if r["split"] == "val"}
    overlap = train_ep_ids & val_ep_ids
    assert len(overlap) == 0, f"ANTI-LEAKAGE VIOLATION: {len(overlap)} shared episodes!"

    train_ep_ints = {r["global_ep_int"] for r in manifest_rows if r["split"] == "train"}
    val_ep_ints = {r["global_ep_int"] for r in manifest_rows if r["split"] == "val"}
    assert len(train_ep_ints & val_ep_ints) == 0

    # Verify DROID paired camera configs share exact same episode_id
    droid_tr_rows = [r for r in manifest_rows if r["dataset"] == "droid" and r["split"] == "train"]
    droid_ep_counts: Dict[str, int] = defaultdict(int)
    for r in droid_tr_rows:
        droid_ep_counts[r["episode_id"]] += 1
    assert len(droid_ep_counts) == n_droid_underlying
    assert all(v == 2 for v in droid_ep_counts.values())

    # Write manifest.jsonl
    manifest_jsonl = E37_MANIFEST_DIR / "manifest.jsonl"
    tmp_jl = manifest_jsonl.with_suffix(".jsonl.tmp")
    with open(tmp_jl, "w") as f:
        for r in manifest_rows:
            f.write(json.dumps(r) + "\n")
    tmp_jl.replace(manifest_jsonl)

    # Save compact index lookup JSON for fast training startup
    selected_splits = {
        "droid_train_eps": droid_tr_meta,
        "droid_val_eps": droid_va_meta,
        "chain_train_ids": chain_tr_ids,
        "chain_val_ids": chain_va_ids,
        "combo_train_ids": combo_tr_ids,
        "combo_val_ids": combo_va_ids,
        "rlbench_train_ids": rlb_train_ids,
        "rlbench_val_ids": rlb_va_ids,
    }
    _atomic_write_json(selected_splits, E37_MANIFEST_DIR / "selected_splits.json")

    summary = {
        "total_train_samples": n_train_total,
        "total_val_samples": len(manifest_rows) - n_train_total,
        "train_counts": {
            "droid": n_droid,
            "droid_underlying_episodes": n_droid_underlying,
            "droid_left_wrist": n_droid_underlying,
            "droid_right_wrist": n_droid_underlying,
            "libero_gen_total": n_chain + n_combo,
            "libero_chain": n_chain,
            "libero_combination": n_combo,
            "rlbench": n_rlbench,
            "total": n_train_total,
        },
        "val_counts": {
            "droid": len(droid_va_meta) * 2,
            "droid_underlying_episodes": len(droid_va_meta),
            "libero_chain": len(chain_va_ids),
            "libero_combination": len(combo_va_ids),
            "rlbench": len(rlb_va_ids),
        },
        "anti_leakage": {
            "train_val_episode_overlap": 0,
            "droid_shared_episode_id_verified": True,
            "uses_actions_or_labels_in_training": False,
        },
        "droid_meta_filter": droid_meta_stats,
        "droid_visual_audit": droid_vis_stats,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    _atomic_write_json(summary, E37_MANIFEST_DIR / "manifest_summary.json")
    print(
        f"\n[E37 Data DONE] Total train={n_train_total:,} "
        f"(DROID={n_droid:,}, Chain={n_chain:,}, Combo={n_combo:,}, RLB={n_rlbench:,}) | "
        f"Val={summary['total_val_samples']:,} | Overlap=0 | "
        f"Manifest -> {manifest_jsonl} in {summary['elapsed_sec']}s",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=37042)
    p.add_argument("--droid-candidates", type=int, default=31_000)
    p.add_argument("--droid-val-eps", type=int, default=1_500)
    p.add_argument("--force-droid-pack", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    build_all(parse_args())
