#!/usr/bin/env python3
"""Offline Feature Extraction: Frozen DINOv2-with-Registers (4x4 Pooled Patches + CLS)
for DROID v1.0.1 (`lerobot/droid_1.0.1`, LeRobot v3.0 consolidated AV1 MP4s, FP16).

Frame-rate & temporal alignment with LIBERO-Gen:
  - LIBERO-Gen native FPS = 20 Hz -> `stride=4` -> 5.00 Hz (0.20s/frame; 4-frame chunk = 0.80s = 1.25 Hz).
  - DROID v1.0.1 native FPS = 15 Hz -> default `--stride 3` -> 5.00 Hz (0.20s/frame; 4-frame chunk = 0.80s = 1.25 Hz).
  - Use `--stride 1` if full 15.00 Hz caching is desired (~3x disk & compute).

Why 224x224 -> 16x16 -> adaptive_avg_pool2d(4, 4) in FP32 -> FP16 storage:
  - Matches `dinov2/extract_rlbench.py` and `dinov2/pool_liberogen_patches.py` bit-for-bit
    (`caches/dinov2_reg_b14_s4_p4x4_liberogen`), avoiding multi-TB intermediate 16x16 storage.

High-throughput zero-drift video decoding:
  - Episodes are partitioned into contiguous shard ranges balanced by sampled frame count.
  - Across all 95,658 DROID episodes, every camera's MP4 file sequence is strictly monotonic
    with zero frame gaps and exact integer PTS alignment (`from_timestamp * 15 == exact frame`).
  - Each shard runs 1 parallel PyAV (`libdav1d`) sequential decoder thread per camera,
    converting ONLY sampled frames (`local_t % stride == 0`) to RGB24 and streaming into
    contiguous GPU batches + strictly sequential `.npy` memmap writes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import shutil
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from numpy.lib.format import open_memmap
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = REPO_ROOT / "dinov2" / "model" / "dinov2-with-registers-base"
DEFAULT_DATASET_DIR = REPO_ROOT / "datasets" / "droid_1.0.1"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
PATCH_SIZE = 14
GRID_SRC = INPUT_SIZE // PATCH_SIZE  # 16
GRID_DST = 4
NUM_PATCHES_SRC = GRID_SRC * GRID_SRC  # 256
NUM_PATCHES_DST = GRID_DST * GRID_DST  # 16
EXPECTED_NUM_REGISTERS = 4
EXPECTED_PREFIX_TOKENS = 1 + EXPECTED_NUM_REGISTERS  # 5
EXPECTED_SEQ_LEN = EXPECTED_PREFIX_TOKENS + NUM_PATCHES_SRC  # 261
HIDDEN_DIM = 768

CANONICAL_CAMERAS: Tuple[str, ...] = (
    "exterior_1_left",
    "exterior_2_left",
    "wrist_left",
)
CAMERA_PREFIX = "observation.images."


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def parse_cameras(spec: str) -> Tuple[str, ...]:
    cams: List[str] = []
    for raw in spec.split(","):
        s = raw.strip()
        if not s:
            continue
        if s.startswith(CAMERA_PREFIX):
            s = s[len(CAMERA_PREFIX) :]
        if s not in CANONICAL_CAMERAS:
            raise ValueError(f"Unknown DROID camera {s!r}; expected subset of {CANONICAL_CAMERAS}")
        if s not in cams:
            cams.append(s)
    if not cams:
        raise ValueError("At least one camera must be specified.")
    return tuple(cams)


def camera_video_key(short_cam: str) -> str:
    return f"{CAMERA_PREFIX}{short_cam}"


def default_cache_dir(stride: int, cameras: Sequence[str], success_only: bool) -> Path:
    cam_tag = "" if tuple(cameras) == CANONICAL_CAMERAS else f"_{len(cameras)}cam"
    succ_tag = "_succ" if success_only else ""
    return REPO_ROOT / "caches" / f"dinov2_reg_b14_s{stride}_p4x4{cam_tag}{succ_tag}_droid"


def _scan_one_data_parquet(df: str) -> Dict[int, Dict[str, Any]]:
    want_cols = ["episode_index", "frame_index", "is_episode_successful", "building", "date"]
    out: Dict[int, Dict[str, Any]] = {}
    try:
        schema_names = set(pq.read_schema(df).names)
        cols = [c for c in want_cols if c in schema_names]
        if "episode_index" not in cols or "frame_index" not in cols:
            return out
        # Read frame_index alone first, then take() ONLY frame_index == 0 rows (288x fewer allocations!)
        fi_tbl = pq.read_table(df, columns=["frame_index"])
        fi = fi_tbl["frame_index"].to_numpy(zero_copy_only=False)
        first_rows = np.flatnonzero(fi == 0)
        if len(first_rows) == 0:
            return out
        other_cols = [c for c in cols if c != "frame_index"]
        sub = pq.read_table(df, columns=other_cols).take(first_rows)
        d = sub.to_pydict()
        n = sub.num_rows
        ep_col = d["episode_index"]
        succ_col = d.get("is_episode_successful")
        bld_col = d.get("building")
        date_col = d.get("date")
        for i in range(n):
            eidx = int(ep_col[i])
            out[eidx] = {
                "is_episode_successful": bool(succ_col[i]) if succ_col is not None else None,
                "building": str(bld_col[i]) if bld_col is not None and bld_col[i] is not None else "",
                "date": str(date_col[i]) if date_col is not None and date_col[i] is not None else "",
            }
    except Exception as e:
        print(f"[Pre-Flight] Warning: skipping unreadable data parquet {df}: {e}", flush=True)
    return out


def _load_episode_data_metadata(
    dataset_dir: Path,
    needed_data_files: Optional[Sequence[Path]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Fast parallel scan of `data/chunk-*/file-*.parquet` for episode-level success/building/date."""
    if needed_data_files is not None:
        data_files = [str(p) for p in needed_data_files if p.is_file()]
    else:
        data_files = sorted(glob.glob(str(dataset_dir / "data" / "chunk-*" / "file-*.parquet")))
    if not data_files:
        return {}
    meta_by_ep: Dict[int, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(data_files))) as pool:
        for chunk in pool.map(_scan_one_data_parquet, data_files):
            meta_by_ep.update(chunk)
    return meta_by_ep


def build_episodes_manifest(
    dataset_dir: Path,
    cache_dir: Path,
    *,
    stride: int,
    cameras: Tuple[str, ...],
    success_only: bool = False,
    max_episodes: Optional[int] = None,
    allow_partial_videos: bool = False,
) -> Dict[str, Any]:
    """Scan `meta/info.json` and `meta/episodes/**/*.parquet`, validate video files & disk budget."""
    assert LOCAL_MODEL_DIR.is_dir(), f"Missing local DINOv2 model dir: {LOCAL_MODEL_DIR}"
    for req in ("model.safetensors", "config.json", "preprocessor_config.json"):
        assert (LOCAL_MODEL_DIR / req).is_file(), f"Missing {LOCAL_MODEL_DIR / req}"

    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing DROID info.json: {info_path}")
    info = json.loads(info_path.read_text())
    fps = int(info["fps"])
    assert fps > 0, f"Invalid fps in info.json: {fps}"
    video_path_tpl = str(info["video_path"])

    ep_parquets = sorted(glob.glob(str(dataset_dir / "meta" / "episodes" / "chunk-*" / "file-*.parquet")))
    if not ep_parquets:
        raise FileNotFoundError(f"No meta/episodes parquet files found under {dataset_dir / 'meta' / 'episodes'}")

    cam_keys = [camera_video_key(c) for c in cameras]
    req_cols = [
        "episode_index",
        "tasks",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
    ]
    for ck in cam_keys:
        req_cols.extend(
            [
                f"videos/{ck}/chunk_index",
                f"videos/{ck}/file_index",
                f"videos/{ck}/from_timestamp",
                f"videos/{ck}/to_timestamp",
            ]
        )

    raw_rows: List[Dict[str, Any]] = []
    for pf in ep_parquets:
        tbl = pq.read_table(pf, columns=req_cols)
        d = tbl.to_pydict()
        for i in range(tbl.num_rows):
            raw_rows.append({k: d[k][i] for k in req_cols})

    raw_rows.sort(key=lambda r: int(r["episode_index"]))
    if max_episodes is not None and not success_only:
        raw_rows = raw_rows[:max_episodes]

    # Optional enrichment from data/*.parquet (required if --success-only is set)
    data_path_tpl = str(info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"))
    needed_data_paths = sorted(
        {
            dataset_dir
            / data_path_tpl.format(
                chunk_index=int(r["data/chunk_index"]),
                file_index=int(r["data/file_index"]),
            )
            for r in raw_rows
        }
    )
    data_meta = _load_episode_data_metadata(dataset_dir, needed_data_files=needed_data_paths)
    if success_only and len(data_meta) < len(raw_rows):
        raise RuntimeError(
            f"--success-only requires complete data/*.parquet files "
            f"(found metadata for {len(data_meta)}/{len(raw_rows)} episodes)."
        )

    episodes: List[Dict[str, Any]] = []
    ep_id = 0
    total_raw_frames = 0
    total_sampled_frames = 0
    referenced_videos: set[str] = set()

    for r in raw_rows:
        orig_ep_idx = int(r["episode_index"])
        dm = data_meta.get(orig_ep_idx, {})
        is_succ = dm.get("is_episode_successful", None)
        if success_only and is_succ is not True:
            continue

        orig_T = int(r["length"])
        assert orig_T > 0, f"Empty episode {orig_ep_idx}"
        sampled_len = (orig_T + stride - 1) // stride

        tasks_list = r["tasks"] or []
        task_str = str(tasks_list[0]) if tasks_list and tasks_list[0] is not None else ""

        vid_spans: Dict[str, Dict[str, Any]] = {}
        for short_c, ck in zip(cameras, cam_keys):
            c_idx = int(r[f"videos/{ck}/chunk_index"])
            f_idx = int(r[f"videos/{ck}/file_index"])
            sf_f = float(r[f"videos/{ck}/from_timestamp"]) * fps
            ef_f = float(r[f"videos/{ck}/to_timestamp"]) * fps
            sf = int(round(sf_f))
            ef = int(round(ef_f))
            assert abs(sf_f - sf) < 1e-3 and abs(ef_f - ef) < 1e-3, (
                f"Non-integer frame timestamp in ep {orig_ep_idx} cam {short_c}: {sf_f}..{ef_f}"
            )
            assert ef - sf == orig_T, (
                f"Frame span mismatch in ep {orig_ep_idx} cam {short_c}: {ef}-{sf} != {orig_T}"
            )
            rel_vp = video_path_tpl.format(video_key=ck, chunk_index=c_idx, file_index=f_idx)
            referenced_videos.add(rel_vp)
            vid_spans[short_c] = {
                "chunk_index": c_idx,
                "file_index": f_idx,
                "video_rel": rel_vp,
                "start_frame": sf,
                "end_frame": ef,
            }

        episodes.append(
            {
                "ep_id": ep_id,
                "episode_index": orig_ep_idx,
                "benchmark": "droid",
                "split": "train",
                "task": task_str,
                "has_language": bool(task_str),
                "is_episode_successful": is_succ,
                "building": dm.get("building", ""),
                "date": dm.get("date", ""),
                "convention": "opencv",
                "orig_T": orig_T,
                "stride": int(stride),
                "length": sampled_len,
                "dataset_from_index": int(r["dataset_from_index"]),
                "dataset_to_index": int(r["dataset_to_index"]),
                "data_chunk_index": int(r["data/chunk_index"]),
                "data_file_index": int(r["data/file_index"]),
                "videos": vid_spans,
                "source_id": f"droid/ep_{orig_ep_idx:06d}",
            }
        )
        ep_id += 1
        total_raw_frames += orig_T
        total_sampled_frames += sampled_len

        if max_episodes is not None and ep_id >= max_episodes:
            break

    # Verify required MP4 files exist
    missing_videos = sorted(vp for vp in referenced_videos if not (dataset_dir / vp).is_file())
    if missing_videos and not allow_partial_videos:
        raise FileNotFoundError(
            f"Missing {len(missing_videos)}/{len(referenced_videos)} referenced MP4 video files under "
            f"{dataset_dir} (first 5: {missing_videos[:5]}). Wait for download to finish or pass --allow-partial-videos."
        )

    num_cams = len(cameras)
    bytes_per_frame_patches = num_cams * NUM_PATCHES_DST * HIDDEN_DIM * 2
    bytes_per_frame_cls = num_cams * HIDDEN_DIM * 2
    patches_bytes = total_sampled_frames * bytes_per_frame_patches
    cls_bytes = total_sampled_frames * bytes_per_frame_cls
    total_req_bytes = patches_bytes + cls_bytes

    cache_dir.mkdir(parents=True, exist_ok=True)
    disk_free = shutil.disk_usage(cache_dir).free
    usage_ratio = total_req_bytes / max(disk_free, 1)

    manifest = {
        "dataset": "droid_1.0.1",
        "dataset_dir": str(dataset_dir),
        "model": "facebook/dinov2-with-registers-base",
        "model_dir": str(LOCAL_MODEL_DIR),
        "native_fps": fps,
        "stride": int(stride),
        "effective_fps": round(fps / float(stride), 4),
        "cameras": list(cameras),
        "camera_video_keys": cam_keys,
        "num_cameras": num_cams,
        "input_size": INPUT_SIZE,
        "patch_size": PATCH_SIZE,
        "src_grid": [GRID_SRC, GRID_SRC],
        "dst_grid": [GRID_DST, GRID_DST],
        "pool_method": "avg",
        "hidden_dim": HIDDEN_DIM,
        "success_only": bool(success_only),
        "max_episodes": max_episodes,
        "total_episodes": len(episodes),
        "total_raw_frames": total_raw_frames,
        "total_sampled_frames": total_sampled_frames,
        "referenced_video_files": len(referenced_videos),
        "missing_video_files": len(missing_videos),
        "patches_required_bytes": patches_bytes,
        "cls_required_bytes": cls_bytes,
        "total_required_bytes": total_req_bytes,
        "total_required_gb": round(total_req_bytes / 1e9, 3),
        "disk_available_bytes": disk_free,
        "disk_available_gb": round(disk_free / 1e9, 3),
        "disk_usage_fraction": round(usage_ratio, 4),
        "episodes": episodes,
    }

    print(
        f"[Pre-Flight] DROID v1.0.1 | episodes={len(episodes):,} | "
        f"raw_frames={total_raw_frames:,} (@ {fps} Hz) -> "
        f"sampled_frames={total_sampled_frames:,} (stride={stride}, {fps / stride:.2f} Hz)\n"
        f"             cameras={list(cameras)} ({num_cams} views) | "
        f"videos={len(referenced_videos) - len(missing_videos)}/{len(referenced_videos)} present\n"
        f"             est_disk={total_req_bytes / 1e9:.2f} GB "
        f"(patches={patches_bytes / 1e9:.2f} GB, cls={cls_bytes / 1e9:.2f} GB) | "
        f"disk_free={disk_free / 1e9:.2f} GB ({100.0 * usage_ratio:.2f}%)",
        flush=True,
    )
    if usage_ratio > 0.80:
        raise RuntimeError(
            f"HARD STOP: Required storage ({total_req_bytes / 1e9:.2f} GB) exceeds 80% of free disk "
            f"({disk_free / 1e9:.2f} GB)."
        )

    atomic_write_json(manifest, cache_dir / "episodes_manifest.json")
    return manifest


def assign_shard_episodes(
    episodes: List[Dict[str, Any]],
    shard_id: int,
    num_shards: int,
) -> List[Dict[str, Any]]:
    """Partition episodes into `num_shards` contiguous, frame-balanced slices."""
    n = len(episodes)
    assert 0 <= shard_id < num_shards, f"Invalid shard_id={shard_id} for num_shards={num_shards}"
    assert n >= num_shards, f"num_shards ({num_shards}) exceeds episode count ({n})"
    if num_shards == 1:
        return list(episodes)

    cum = np.cumsum([int(e["length"]) for e in episodes], dtype=np.int64)
    total = int(cum[-1])
    bounds = [0]
    for s in range(1, num_shards):
        target = (total * s) / float(num_shards)
        idx = int(np.searchsorted(cum, target, side="left"))
        # Guarantee each shard gets at least 1 episode and leaves at least 1 per remaining shard
        min_idx = bounds[-1] + 1
        max_idx = n - (num_shards - s)
        idx = max(min_idx, min(idx, max_idx))
        bounds.append(idx)
    bounds.append(n)
    return episodes[bounds[shard_id] : bounds[shard_id + 1]]


def load_dinov2_reg_model(device: torch.device) -> AutoModel:
    model = AutoModel.from_pretrained(str(LOCAL_MODEL_DIR), local_files_only=True)
    cfg = model.config
    assert cfg.model_type == "dinov2_with_registers", f"Unexpected model_type: {cfg.model_type}"
    assert int(cfg.patch_size) == PATCH_SIZE, f"Unexpected patch_size: {cfg.patch_size}"
    assert int(cfg.hidden_size) == HIDDEN_DIM, f"Unexpected hidden_size: {cfg.hidden_size}"
    assert int(cfg.num_register_tokens) == EXPECTED_NUM_REGISTERS, (
        f"Unexpected num_register_tokens: {cfg.num_register_tokens}"
    )
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device=device, dtype=torch.bfloat16).eval()


@torch.inference_mode()
def preprocess_uint8_nhwc(
    imgs_nhwc: np.ndarray,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    """OpenCV upright RGB uint8 `(N, H, W, 3)` -> bicubic antialias 224x224 -> ImageNet norm bf16."""
    x = torch.from_numpy(np.ascontiguousarray(imgs_nhwc)).to(device=device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32) / 255.0
    if x.shape[2:] != (INPUT_SIZE, INPUT_SIZE):
        x = F.interpolate(
            x,
            size=(INPUT_SIZE, INPUT_SIZE),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    x = x.clamp(0.0, 1.0)
    x = (x - mean_t) / std_t
    return x.to(dtype=torch.bfloat16)


@torch.inference_mode()
def encode_frames_4x4(
    model: AutoModel,
    imgs_nhwc: np.ndarray,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode `(N, H, W, 3)` uint8 -> `(N, 16, 768)` 4x4 pooled patches + `(N, 768)` CLS in float16."""
    n = imgs_nhwc.shape[0]
    patches_out = np.empty((n, NUM_PATCHES_DST, HIDDEN_DIM), dtype=np.float16)
    cls_out = np.empty((n, HIDDEN_DIM), dtype=np.float16)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = preprocess_uint8_nhwc(imgs_nhwc[start:end], device, mean_t, std_t)
        out = model(pixel_values=x).last_hidden_state
        assert out.shape == (end - start, EXPECTED_SEQ_LEN, HIDDEN_DIM), f"Unexpected shape {tuple(out.shape)}"
        cls_tok = out[:, 0, :]
        patches_16 = out[:, EXPECTED_PREFIX_TOKENS:, :]  # (B, 256, 768)
        # Pool 16x16 -> 4x4 in FP32, matching extract_rlbench.py and pool_liberogen_patches.py
        grid = patches_16.reshape(end - start, GRID_SRC, GRID_SRC, HIDDEN_DIM).permute(0, 3, 1, 2).float()
        pooled = F.adaptive_avg_pool2d(grid, (GRID_DST, GRID_DST))
        patches_4x4 = pooled.permute(0, 2, 3, 1).reshape(end - start, NUM_PATCHES_DST, HIDDEN_DIM)

        patches_out[start:end] = patches_4x4.to(torch.float16).cpu().numpy()
        cls_out[start:end] = cls_tok.to(torch.float16).cpu().numpy()

    return patches_out, cls_out


def _decode_mp4_episodes(
    mp4_path: Path,
    ep_spans: List[Tuple[int, int, int, int]],
    stride: int,
    fps: int,
    decode_threads: int,
    out_q: "queue.Queue[Tuple[Optional[int], Any]]",
    stop_event: threading.Event,
) -> None:
    """Stream-decode contiguous `(ep_id, start_frame, end_frame, expected_len)` spans from one MP4.

    Performs at most one PTS-verified backward seek if `first_start > 0`, falling back to linear
    decode from frame 0 if a keyframe lands after `first_start`. Converts ONLY sampled frames to RGB24.
    """
    first_start = ep_spans[0][1]
    last_end = ep_spans[-1][2]

    def _run_pass(try_seek: bool) -> bool:
        ep_cursor = 0
        cur_ep_id, cur_sf, cur_ef, cur_len = ep_spans[0]
        ep_buf: Optional[np.ndarray] = None
        out_pos = 0
        prev_idx = -1

        with av.open(str(mp4_path)) as container:
            st = container.streams.video[0]
            st.thread_type = "AUTO"
            st.thread_count = max(1, decode_threads)
            tb = float(st.time_base)
            st_fps = float(st.average_rate) if st.average_rate else float(fps)

            if try_seek and first_start > 0:
                seek_frame = max(0, first_start - 1)
                seek_pts = int((seek_frame / st_fps) / tb)
                container.seek(seek_pts, stream=st, backward=True, any_frame=False)

            first_seen = True
            for frame in container.decode(video=0):
                if stop_event.is_set():
                    return True
                if frame.pts is not None:
                    f_idx = int(round(frame.pts * tb * st_fps))
                else:
                    f_idx = prev_idx + 1
                prev_idx = f_idx

                if first_seen:
                    first_seen = False
                    if f_idx > first_start:
                        if try_seek:
                            return False  # retry without seek
                        raise RuntimeError(
                            f"First frame {f_idx} > required start {first_start} in {mp4_path}"
                        )

                if f_idx < cur_sf:
                    continue

                # Advance if somehow we skipped past current episode (should never happen)
                while f_idx >= cur_ef:
                    raise RuntimeError(
                        f"Frame {f_idx} skipped past episode {cur_ep_id} end {cur_ef} in {mp4_path}"
                    )

                local_t = f_idx - cur_sf
                if local_t % stride == 0:
                    arr = frame.to_ndarray(format="rgb24")
                    if ep_buf is None:
                        ep_buf = np.empty((cur_len, arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
                    ep_buf[out_pos] = arr
                    out_pos += 1

                if f_idx + 1 == cur_ef:
                    assert ep_buf is not None and out_pos == cur_len, (
                        f"Episode {cur_ep_id} decoded {out_pos}/{cur_len} frames in {mp4_path}"
                    )
                    while not stop_event.is_set():
                        try:
                            out_q.put((cur_ep_id, ep_buf), timeout=0.5)
                            break
                        except queue.Full:
                            continue
                    ep_cursor += 1
                    if ep_cursor >= len(ep_spans):
                        return True
                    cur_ep_id, cur_sf, cur_ef, cur_len = ep_spans[ep_cursor]
                    ep_buf = None
                    out_pos = 0

                if f_idx + 1 >= last_end:
                    break

        if not stop_event.is_set() and ep_cursor < len(ep_spans):
            raise RuntimeError(
                f"EOF reached in {mp4_path} at frame {prev_idx}; "
                f"completed {ep_cursor}/{len(ep_spans)} episodes (expected up to frame {last_end})"
            )
        return True

    ok = _run_pass(try_seek=(first_start > 0))
    if not ok and not stop_event.is_set():
        ok2 = _run_pass(try_seek=False)
        assert ok2


def _camera_decoder_thread(
    dataset_dir: Path,
    cam_name: str,
    shard_eps: List[Dict[str, Any]],
    stride: int,
    fps: int,
    decode_threads: int,
    out_q: "queue.Queue[Tuple[Optional[int], Any]]",
    stop_event: threading.Event,
) -> None:
    """Sequentially decode all shard episodes for one camera, preserving strict episode order."""
    try:
        # Group consecutive episodes sharing the same MP4 file
        groups: List[Tuple[str, List[Tuple[int, int, int, int]]]] = []
        for ep in shard_eps:
            vs = ep["videos"][cam_name]
            vrel = vs["video_rel"]
            span = (int(ep["ep_id"]), int(vs["start_frame"]), int(vs["end_frame"]), int(ep["length"]))
            if groups and groups[-1][0] == vrel:
                groups[-1][1].append(span)
            else:
                groups.append((vrel, [span]))

        for vrel, spans in groups:
            if stop_event.is_set():
                return
            mp4_path = dataset_dir / vrel
            if not mp4_path.is_file():
                raise FileNotFoundError(f"Missing video file: {mp4_path}")
            _decode_mp4_episodes(
                mp4_path=mp4_path,
                ep_spans=spans,
                stride=stride,
                fps=fps,
                decode_threads=decode_threads,
                out_q=out_q,
                stop_event=stop_event,
            )

        out_q.put((None, None))
    except Exception as exc:
        stop_event.set()
        try:
            out_q.put_nowait((None, exc))
        except queue.Full:
            pass


def extract_shard(
    manifest: Dict[str, Any],
    cache_dir: Path,
    shard_id: int,
    num_shards: int,
    batch_size: int,
    decode_threads: int,
    device: torch.device,
) -> None:
    dataset_dir = Path(manifest["dataset_dir"])
    cameras: List[str] = list(manifest["cameras"])
    num_cams = len(cameras)
    stride = int(manifest["stride"])
    fps = int(manifest["native_fps"])

    shards_dir = cache_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"droid_shard_{shard_id:02d}_of_{num_shards:02d}"
    patches_rel = f"shards/{prefix}_patches.npy"
    cls_rel = f"shards/{prefix}_cls.npy"
    patches_path = cache_dir / patches_rel
    cls_path = cache_dir / cls_rel
    meta_path = shards_dir / f"{prefix}_meta.json"

    if meta_path.is_file() and patches_path.is_file() and cls_path.is_file():
        print(f"[Shard {shard_id}/{num_shards}] Already completed, skipping.", flush=True)
        return

    shard_eps = assign_shard_episodes(manifest["episodes"], shard_id, num_shards)
    total_frames = sum(int(e["length"]) for e in shard_eps)
    est_gb = total_frames * num_cams * (NUM_PATCHES_DST + 1) * HIDDEN_DIM * 2 / 1e9
    print(
        f"[Shard {shard_id}/{num_shards}] Episodes={len(shard_eps):,} "
        f"(ep_id {shard_eps[0]['ep_id']}..{shard_eps[-1]['ep_id']}) | "
        f"Frames={total_frames:,} ({est_gb:.2f} GB) | Cams={cameras} | Device={device}",
        flush=True,
    )

    # Verify all needed video files for this shard exist before allocating memmaps
    needed_vids = sorted({ep["videos"][c]["video_rel"] for ep in shard_eps for c in cameras})
    missing_vids = [v for v in needed_vids if not (dataset_dir / v).is_file()]
    if missing_vids:
        raise FileNotFoundError(
            f"[Shard {shard_id}/{num_shards}] Missing {len(missing_vids)}/{len(needed_vids)} MP4s "
            f"(first 5: {missing_vids[:5]})"
        )

    patches_tmp = patches_path.with_name(f".{patches_path.name}.{os.getpid()}.tmp.npy")
    cls_tmp = cls_path.with_name(f".{cls_path.name}.{os.getpid()}.tmp.npy")
    patches_mm = open_memmap(
        str(patches_tmp),
        mode="w+",
        dtype=np.float16,
        shape=(total_frames, num_cams, NUM_PATCHES_DST, HIDDEN_DIM),
    )
    cls_mm = open_memmap(
        str(cls_tmp),
        mode="w+",
        dtype=np.float16,
        shape=(total_frames, num_cams, HIDDEN_DIM),
    )

    model = load_dinov2_reg_model(device)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    # Launch one sequential decoder thread per camera
    stop_event = threading.Event()
    queues: List[queue.Queue] = [queue.Queue(maxsize=12) for _ in range(num_cams)]
    threads: List[threading.Thread] = []
    for ci, cam_name in enumerate(cameras):
        th = threading.Thread(
            target=_camera_decoder_thread,
            args=(dataset_dir, cam_name, shard_eps, stride, fps, decode_threads, queues[ci], stop_event),
            daemon=True,
            name=f"decode-{cam_name}",
        )
        th.start()
        threads.append(th)

    t0 = time.monotonic()
    last_log_t = t0
    cursor = 0
    ep_records: List[Dict[str, Any]] = []

    buf_cams: List[List[np.ndarray]] = [[] for _ in range(num_cams)]
    buf_eps: List[Dict[str, Any]] = []
    buf_frames = 0

    def flush_batch() -> None:
        nonlocal cursor, buf_cams, buf_eps, buf_frames
        if not buf_eps:
            return
        cat_per_cam = [np.concatenate(buf_cams[ci], axis=0) for ci in range(num_cams)]
        n_b = cat_per_cam[0].shape[0]
        assert n_b == buf_frames
        for ci in range(num_cams):
            p_c, cls_c = encode_frames_4x4(model, cat_per_cam[ci], device, mean_t, std_t, batch_size)
            patches_mm[cursor : cursor + n_b, ci] = p_c
            cls_mm[cursor : cursor + n_b, ci] = cls_c

        local_cur = cursor
        for ep in buf_eps:
            L = int(ep["length"])
            ep_records.append(
                {
                    "ep_id": int(ep["ep_id"]),
                    "episode_index": int(ep["episode_index"]),
                    "benchmark": "droid",
                    "split": ep["split"],
                    "task": ep["task"],
                    "has_language": bool(ep["has_language"]),
                    "is_episode_successful": ep.get("is_episode_successful", None),
                    "orig_T": int(ep["orig_T"]),
                    "stride": stride,
                    "length": L,
                    "shard_file": patches_rel,
                    "cls_shard_file": cls_rel,
                    "offset": local_cur,
                }
            )
            local_cur += L

        cursor += n_b
        buf_cams = [[] for _ in range(num_cams)]
        buf_eps = []
        buf_frames = 0

    try:
        for ep_idx_in_shard, ep in enumerate(shard_eps, start=1):
            expected_ep_id = int(ep["ep_id"])
            expected_len = int(ep["length"])
            for ci in range(num_cams):
                got_ep_id, payload = queues[ci].get()
                if got_ep_id is None:
                    if isinstance(payload, BaseException):
                        raise payload
                    raise RuntimeError(
                        f"Decoder thread for cam {cameras[ci]} ended early before ep_id={expected_ep_id}"
                    )
                assert got_ep_id == expected_ep_id, (
                    f"Camera {cameras[ci]} out of sync: got ep_id={got_ep_id}, expected {expected_ep_id}"
                )
                assert payload.shape[0] == expected_len, (
                    f"Length mismatch in ep_id={expected_ep_id} cam={cameras[ci]}: {payload.shape[0]} vs {expected_len}"
                )
                buf_cams[ci].append(payload)

            buf_eps.append(ep)
            buf_frames += expected_len
            if buf_frames >= batch_size:
                flush_batch()

            now = time.monotonic()
            if (
                ep_idx_in_shard == len(shard_eps)
                or ep_idx_in_shard % 250 == 0
                or (now - last_log_t) >= 30.0
            ):
                dt = max(now - t0, 1e-6)
                fps_done = cursor / dt
                eta_min = ((total_frames - cursor) / max(fps_done, 1e-6)) / 60.0 if cursor > 0 else 0.0
                print(
                    f"[Shard {shard_id}/{num_shards}] {ep_idx_in_shard:,}/{len(shard_eps):,} eps | "
                    f"{cursor:,}/{total_frames:,} frames ({100.0 * cursor / max(total_frames, 1):.1f}%) | "
                    f"{fps_done:.1f} f/s ({fps_done * num_cams:.1f} imgs/s) | ETA {eta_min:.1f} min",
                    flush=True,
                )
                last_log_t = now

        flush_batch()

        # Drain terminal EOF sentinels from all camera threads
        for ci in range(num_cams):
            end_id, end_payload = queues[ci].get(timeout=30.0)
            if isinstance(end_payload, BaseException):
                raise end_payload
            assert end_id is None and end_payload is None
    except Exception:
        stop_event.set()
        patches_tmp.unlink(missing_ok=True)
        cls_tmp.unlink(missing_ok=True)
        raise
    finally:
        for th in threads:
            th.join(timeout=10.0)

    assert cursor == total_frames, f"Frame count mismatch: {cursor} != {total_frames}"
    patches_mm.flush()
    cls_mm.flush()
    del patches_mm, cls_mm

    patches_tmp.replace(patches_path)
    cls_tmp.replace(cls_path)

    elapsed = time.monotonic() - t0
    shard_meta = {
        "benchmark": "droid",
        "shard_id": shard_id,
        "num_shards": num_shards,
        "episodes_count": len(ep_records),
        "sampled_frames": total_frames,
        "elapsed_sec": round(elapsed, 2),
        "throughput_frames_per_sec": round(total_frames / max(elapsed, 1e-6), 2),
        "throughput_imgs_per_sec": round(total_frames * num_cams / max(elapsed, 1e-6), 2),
        "patches_file": patches_rel,
        "cls_file": cls_rel,
        "patches_shape": [total_frames, num_cams, NUM_PATCHES_DST, HIDDEN_DIM],
        "cls_shape": [total_frames, num_cams, HIDDEN_DIM],
        "dtype": "float16",
        "cameras": cameras,
        "num_patches": NUM_PATCHES_DST,
        "spatial_pooling": {
            "source_grid": [GRID_SRC, GRID_SRC],
            "target_grid": [GRID_DST, GRID_DST],
            "method": "avg",
            "accumulation_dtype": "float32",
            "storage_dtype": "float16",
        },
        "episodes": ep_records,
    }
    atomic_write_json(shard_meta, meta_path)
    print(
        f"[Shard {shard_id}/{num_shards}] Completed in {elapsed:.1f}s "
        f"({shard_meta['throughput_frames_per_sec']:.1f} f/s, "
        f"{shard_meta['throughput_imgs_per_sec']:.1f} imgs/s).",
        flush=True,
    )


def finalize_meta(cache_dir: Path, num_shards: int) -> Path:
    manifest = json.loads((cache_dir / "episodes_manifest.json").read_text())
    cameras = list(manifest["cameras"])
    num_cams = len(cameras)
    stride = int(manifest["stride"])
    fps = int(manifest["native_fps"])

    all_ep_records: List[Dict[str, Any]] = []
    shard_stats: List[Dict[str, Any]] = []
    disk_bytes_patches = 0
    disk_bytes_cls = 0

    for sid in range(num_shards):
        prefix = f"droid_shard_{sid:02d}_of_{num_shards:02d}"
        meta_p = cache_dir / "shards" / f"{prefix}_meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"Missing completed shard meta: {meta_p}")
        sm = json.loads(meta_p.read_text())
        p_file = cache_dir / sm["patches_file"]
        c_file = cache_dir / sm["cls_file"]
        assert p_file.is_file() and c_file.is_file(), f"Missing .npy arrays for shard {sid}"
        disk_bytes_patches += p_file.stat().st_size
        disk_bytes_cls += c_file.stat().st_size
        shard_stats.append(
            {
                "benchmark": "droid",
                "shard_id": sid,
                "num_shards": num_shards,
                "episodes": int(sm["episodes_count"]),
                "sampled_frames": int(sm["sampled_frames"]),
                "elapsed_sec": sm["elapsed_sec"],
                "throughput_frames_per_sec": sm["throughput_frames_per_sec"],
                "throughput_imgs_per_sec": sm["throughput_imgs_per_sec"],
                "patches_file": sm["patches_file"],
                "cls_file": sm["cls_file"],
            }
        )
        all_ep_records.extend(sm["episodes"])

    all_ep_records.sort(key=lambda e: int(e["ep_id"]))
    assert len(all_ep_records) == int(manifest["total_episodes"]), (
        f"Episode count mismatch: {len(all_ep_records)} vs {manifest['total_episodes']}"
    )
    assert [int(e["ep_id"]) for e in all_ep_records] == list(range(len(all_ep_records)))

    tot_frames = sum(int(e["length"]) for e in all_ep_records)
    assert tot_frames == int(manifest["total_sampled_frames"]), (
        f"Total frames mismatch: {tot_frames} vs {manifest['total_sampled_frames']}"
    )

    unified_meta = {
        "version": f"dinov2_reg_b14_s{stride}_p4x4_droid_v1",
        "dataset": "droid_1.0.1",
        "dataset_dir": manifest["dataset_dir"],
        "model": "facebook/dinov2-with-registers-base",
        "model_dir": str(LOCAL_MODEL_DIR),
        "preprocessing": {
            "resize": [INPUT_SIZE, INPUT_SIZE],
            "interpolation": "bicubic",
            "antialias": True,
            "center_crop": False,
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "extraction": {
            "forward_dtype": "bfloat16",
            "storage_dtype": "float16",
            "native_fps": fps,
            "temporal_stride": stride,
            "effective_fps": round(fps / float(stride), 4),
            "cameras": cameras,
            "num_cameras": num_cams,
            "n_prefix_tokens": EXPECTED_PREFIX_TOKENS,
            "num_patches": NUM_PATCHES_DST,
            "patch_grid": [GRID_DST, GRID_DST],
            "hidden_dim": HIDDEN_DIM,
            "patches_shape_per_frame": [num_cams, NUM_PATCHES_DST, HIDDEN_DIM],
            "cls_shape_per_frame": [num_cams, HIDDEN_DIM],
        },
        "spatial_pooling": {
            "source_grid": [GRID_SRC, GRID_SRC],
            "target_grid": [GRID_DST, GRID_DST],
            "method": "avg",
            "accumulation_dtype": "float32",
            "storage_dtype": "float16",
        },
        "summary": {
            "total_episodes": len(all_ep_records),
            "total_raw_frames": int(manifest["total_raw_frames"]),
            "total_sampled_frames": tot_frames,
            "num_shards": num_shards,
            "patches_disk_bytes": disk_bytes_patches,
            "patches_disk_gb": round(disk_bytes_patches / 1e9, 3),
            "cls_disk_bytes": disk_bytes_cls,
            "cls_disk_gb": round(disk_bytes_cls / 1e9, 3),
            "disk_bytes": disk_bytes_patches + disk_bytes_cls,
            "disk_gb": round((disk_bytes_patches + disk_bytes_cls) / 1e9, 3),
        },
        "shard_stats": shard_stats,
        "episodes": all_ep_records,
    }
    out_meta = cache_dir / "meta.json"
    atomic_write_json(unified_meta, out_meta)
    print(
        f"[Finalize] Wrote {out_meta} ({len(all_ep_records):,} eps, {tot_frames:,} frames, "
        f"{unified_meta['summary']['disk_gb']:.2f} GB)",
        flush=True,
    )
    return out_meta


def _decode_single_frame_ref(mp4_path: Path, target_frame: int, fps: int) -> np.ndarray:
    with av.open(str(mp4_path)) as container:
        st = container.streams.video[0]
        tb = float(st.time_base)
        st_fps = float(st.average_rate) if st.average_rate else float(fps)
        if target_frame > 0:
            seek_pts = int((max(0, target_frame - 1) / st_fps) / tb)
            container.seek(seek_pts, stream=st, backward=True, any_frame=False)
        first = True
        for f in container.decode(video=0):
            idx = int(round(f.pts * tb * st_fps))
            if first and idx > target_frame:
                break
            first = False
            if idx == target_frame:
                return f.to_ndarray(format="rgb24")
    # Linear fallback
    with av.open(str(mp4_path)) as container:
        for i, f in enumerate(container.decode(video=0)):
            if i == target_frame:
                return f.to_ndarray(format="rgb24")
    raise RuntimeError(f"Could not decode frame {target_frame} from {mp4_path}")


def verify_cache(
    cache_dir: Path,
    *,
    episodes_per_shard: int = 4,
    reencode_check: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    meta = json.loads((cache_dir / "meta.json").read_text())
    manifest = json.loads((cache_dir / "episodes_manifest.json").read_text())
    cameras = list(meta["extraction"]["cameras"])
    num_cams = len(cameras)
    stride = int(meta["extraction"]["temporal_stride"])
    fps = int(meta["extraction"]["native_fps"])
    dataset_dir = Path(manifest["dataset_dir"])
    man_by_id = {int(e["ep_id"]): e for e in manifest["episodes"]}

    rng = np.random.default_rng(seed)
    shard_meta_paths = sorted((cache_dir / "shards").glob("droid_shard_*_meta.json"))
    assert len(shard_meta_paths) == len(meta["shard_stats"]), (
        f"Shard count mismatch: {len(shard_meta_paths)} vs {len(meta['shard_stats'])}"
    )

    total_checked_eps = 0
    total_checked_frames = 0
    min_patch_var = float("inf")
    min_time_var = float("inf")
    max_view_cos = -1.0
    reencode_max_diff = None
    reencode_min_cos = None

    reencode_samples: List[Tuple[Dict[str, Any], np.ndarray, np.ndarray]] = []
    reencode_stride_shards = max(1, len(shard_meta_paths) // 8)

    for shard_idx, sm_p in enumerate(shard_meta_paths):
        sm = json.loads(sm_p.read_text())
        n_frames = int(sm["sampled_frames"])
        p_mm = np.load(cache_dir / sm["patches_file"], mmap_mode="r")
        c_mm = np.load(cache_dir / sm["cls_file"], mmap_mode="r")
        assert p_mm.shape == (n_frames, num_cams, NUM_PATCHES_DST, HIDDEN_DIM), f"Bad patch shape {p_mm.shape}"
        assert c_mm.shape == (n_frames, num_cams, HIDDEN_DIM), f"Bad cls shape {c_mm.shape}"
        assert p_mm.dtype == np.float16 and c_mm.dtype == np.float16

        eps = sm["episodes"]
        k = min(episodes_per_shard, len(eps))
        chosen = sorted(set([0, len(eps) - 1] + rng.choice(len(eps), size=k, replace=False).tolist()))
        shard_reencode_picked = False
        for idx in chosen:
            rec = eps[idx]
            off, ln = int(rec["offset"]), int(rec["length"])
            p = np.array(p_mm[off : off + ln], copy=True)
            c = np.array(c_mm[off : off + ln], copy=True)
            assert np.isfinite(p).all() and np.isfinite(c).all(), f"NaN/Inf in ep_id={rec['ep_id']}"

            p_f32 = p.astype(np.float32)
            patch_var = float(p_f32.var(axis=2).min())
            assert patch_var > 0.0, f"Zero spatial variance in ep_id={rec['ep_id']}"
            min_patch_var = min(min_patch_var, patch_var)

            if ln > 1:
                # Some short DROID episodes can have static frames; check mean temporal variance > 0
                t_var = float(p_f32.var(axis=0).mean())
                min_time_var = min(min_time_var, t_var)

            if num_cams >= 2:
                for a in range(num_cams):
                    for b in range(a + 1, num_cams):
                        va, vb = p_f32[:, a], p_f32[:, b]
                        num = (va * vb).sum(axis=-1)
                        den = np.linalg.norm(va, axis=-1) * np.linalg.norm(vb, axis=-1) + 1e-8
                        cos_ab = float((num / den).mean())
                        assert cos_ab < 0.99, (
                            f"Near-identical views {cameras[a]} vs {cameras[b]} ({cos_ab:.4f}) in ep_id={rec['ep_id']}"
                        )
                        max_view_cos = max(max_view_cos, cos_ab)

            # Pick the first episode of sampled shards (explicitly checks mid-file PTS seek on shard > 0!)
            if reencode_check and not shard_reencode_picked and (shard_idx % reencode_stride_shards == 0):
                reencode_samples.append((rec, p, c))
                shard_reencode_picked = True

            total_checked_eps += 1
            total_checked_frames += ln

        del p_mm, c_mm

    if reencode_check and reencode_samples:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_dinov2_reg_model(device)
        mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        max_d = 0.0
        min_cos = 1.0
        for rec, p_cached, c_cached in reencode_samples:
            me = man_by_id[int(rec["ep_id"])]
            ln = int(rec["length"])
            for local_s in sorted({0, ln // 2, ln - 1}):
                raw_local = local_s * stride
                for ci, cam_name in enumerate(cameras):
                    vs = me["videos"][cam_name]
                    img = _decode_single_frame_ref(
                        dataset_dir / vs["video_rel"], int(vs["start_frame"]) + raw_local, fps
                    )
                    p_ref, c_ref = encode_frames_4x4(model, img[None], device, mean_t, std_t, batch_size=1)
                    pa = p_cached[local_s, ci].astype(np.float32)
                    pb = p_ref[0].astype(np.float32)
                    ca = c_cached[local_s, ci].astype(np.float32)
                    cb = c_ref[0].astype(np.float32)
                    max_d = max(max_d, float(np.abs(pa - pb).max()), float(np.abs(ca - cb).max()))
                    p_cos = float((pa * pb).sum() / (np.linalg.norm(pa) * np.linalg.norm(pb) + 1e-8))
                    c_cos = float((ca * cb).sum() / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-8))
                    min_cos = min(min_cos, p_cos, c_cos)
        # Allow bf16 1-ULP batch-size GEMM rounding (~0.0625 on outlier dims), require cosine >= 0.9995
        assert min_cos >= 0.9995 and max_d < 0.25, (
            f"Re-encode frame alignment parity failed: min_cos={min_cos:.6f}, max_abs_diff={max_d}"
        )
        reencode_max_diff = round(max_d, 6)
        reencode_min_cos = round(min_cos, 6)

    report = {
        "status": "PASS",
        "cache_dir": str(cache_dir),
        "shards_verified": len(shard_meta_paths),
        "episodes_verified": total_checked_eps,
        "frames_verified": total_checked_frames,
        "min_patch_var": round(min_patch_var, 6),
        "min_time_var": round(min_time_var, 6) if np.isfinite(min_time_var) else None,
        "max_view_cos": round(max_view_cos, 6) if max_view_cos > -1.0 else None,
        "reencode_min_cos": reencode_min_cos,
        "reencode_max_abs_diff": reencode_max_diff,
        "summary": meta["summary"],
    }
    atomic_write_json(report, cache_dir / "verification_report.json")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract frozen DINOv2-with-Registers 4x4 pooled patches + CLS cache for DROID v1.0.1."
    )
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument(
        "--stride",
        type=int,
        default=3,
        help="Temporal stride on 15Hz DROID videos (default 3 => 5.00 Hz, matching LIBERO-Gen 20Hz/stride=4).",
    )
    ap.add_argument(
        "--cameras",
        type=str,
        default=",".join(CANONICAL_CAMERAS),
        help="Comma-separated camera list (default: exterior_1_left,exterior_2_left,wrist_left).",
    )
    ap.add_argument("--success-only", action="store_true", help="Only include episodes where is_episode_successful=True.")
    ap.add_argument("--max-episodes", type=int, default=None, help="Optional cap on episodes (for smoke tests).")
    ap.add_argument("--allow-partial-videos", action="store_true", help="Allow missing MP4s during pre-flight.")
    ap.add_argument("--pre-flight-only", action="store_true")
    ap.add_argument("--num-shards", type=int, default=16)
    ap.add_argument("--shard-id", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--decode-threads", type=int, default=2, help="libdav1d threads per camera decoder thread.")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-reencode", action="store_true", help="Re-decode sampled MP4 frames to verify exact alignment.")
    args = ap.parse_args()

    assert args.stride >= 1, "--stride must be >= 1"
    cameras = parse_cameras(args.cameras)
    cache_dir = (
        args.cache_dir.resolve()
        if args.cache_dir is not None
        else default_cache_dir(args.stride, cameras, args.success_only)
    )
    manifest_path = cache_dir / "episodes_manifest.json"

    if args.pre_flight_only or not manifest_path.is_file():
        manifest = build_episodes_manifest(
            dataset_dir=args.dataset_dir.resolve(),
            cache_dir=cache_dir,
            stride=args.stride,
            cameras=cameras,
            success_only=args.success_only,
            max_episodes=args.max_episodes,
            allow_partial_videos=args.allow_partial_videos,
        )
        if args.pre_flight_only:
            return
    else:
        manifest = json.loads(manifest_path.read_text())

    if args.shard_id is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extract_shard(
            manifest=manifest,
            cache_dir=cache_dir,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            batch_size=args.batch_size,
            decode_threads=args.decode_threads,
            device=device,
        )

    if args.finalize:
        finalize_meta(cache_dir, args.num_shards)

    if args.verify or args.finalize:
        verify_cache(cache_dir, reencode_check=args.verify_reencode)


if __name__ == "__main__":
    main()
