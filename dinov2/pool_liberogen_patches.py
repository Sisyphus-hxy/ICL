#!/usr/bin/env python3
"""Offline Spatial Pooling for Cached DINOv2-with-Registers Patch Shards.

Pools cached `(N, 2, H*W, 768)` FP16 spatial patch shards (e.g., 16x16 = 256 tokens)
down to a target spatial grid (e.g., 4x4 = 16 tokens or 8x8 = 64 tokens) using
FP32 accumulation followed by FP16 storage.

For `method="avg"` with `grid=(4, 4)` from `16x16`, this is bit-for-bit identical
to `torch.nn.functional.adaptive_avg_pool2d(patch_grid, (4, 4))` used in
`dinov3/vision.py`.

HDD-Friendly Streaming Design:
  - Reads one source shard strictly sequentially in bounded chunks (default 256
    frames ~= 201 MB) using `POSIX_FADV_SEQUENTIAL` and releases consumed pages
    immediately via `POSIX_FADV_DONTNEED` to avoid evicting host page cache.
  - Overlaps sequential disk reads with multi-threaded FP32 spatial pooling.
  - Buffers the compact pooled shard in RAM (when <= `--ram-buffer-limit-gb`,
    e.g. 2.7-5.9 GB for 4x4) and writes the output `.npy` atomically in a single
    sequential burst, eliminating read/write disk head contention on spinning HDDs.
  - Optionally computes a full Blake2b digest of the pooled array and verifies
    disk persistence via post-flush readback (`POSIX_FADV_DONTNEED`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib import format as npy_format

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_liberogen"
CAMERAS = ("agentview_rgb", "eye_in_hand_rgb")
HIDDEN_DIM = 768


def parse_grid(spec: str) -> Tuple[int, int]:
    s = spec.strip().lower().replace("*", "x").replace(",", "x")
    if "x" in s:
        parts = s.split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid grid spec: {spec!r}")
        gh, gw = int(parts[0]), int(parts[1])
    else:
        g = int(s)
        gh, gw = g, g
    if gh <= 0 or gw <= 0:
        raise ValueError(f"Grid dimensions must be positive, got {(gh, gw)}")
    return gh, gw


def default_dst_dir(src_dir: Path, grid: Tuple[int, int], method: str) -> Path:
    gh, gw = grid
    tag = f"p{gh}x{gw}" if method == "avg" else f"p{gh}x{gw}_{method}"
    name = src_dir.name
    if "_liberogen" in name:
        new_name = name.replace("_liberogen", f"_{tag}_liberogen", 1)
    else:
        new_name = f"{name}_{tag}"
    return src_dir.parent / new_name


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def try_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
    fn = getattr(os, "posix_fadvise", None)
    if fn is None:
        return
    try:
        fn(fd, offset, length, advice)
    except OSError:
        pass


def read_npy_header(path: Path) -> Tuple[Tuple[int, ...], bool, np.dtype, int]:
    """Read `.npy` header and return `(shape, fortran_order, dtype, data_offset)`."""
    with open(path, "rb") as f:
        major, minor = npy_format.read_magic(f)
        if (major, minor) == (1, 0):
            shape, fortran_order, dtype = npy_format.read_array_header_1_0(f)
        elif (major, minor) == (2, 0):
            shape, fortran_order, dtype = npy_format.read_array_header_2_0(f)
        elif (major, minor) == (3, 0):
            shape, fortran_order, dtype = npy_format._read_array_header(f, (3, 0))
        else:
            raise ValueError(f"Unsupported .npy version {(major, minor)} in {path}")
        data_offset = f.tell()
    return tuple(int(x) for x in shape), bool(fortran_order), np.dtype(dtype), int(data_offset)


def write_npy_header(f, shape: Tuple[int, ...], dtype: np.dtype) -> int:
    header = {
        "descr": npy_format.dtype_to_descr(np.dtype(dtype)),
        "fortran_order": False,
        "shape": tuple(int(x) for x in shape),
    }
    npy_format.write_array_header_1_0(f, header)
    return f.tell()


def _pool_slice_numpy(
    x_fp16: np.ndarray,
    src_h: int,
    src_w: int,
    gh: int,
    gw: int,
    method: str,
) -> np.ndarray:
    """Fast exact FP32 block pooling via NumPy for grids dividing `(src_h, src_w)`."""
    b, c, _, d = x_fp16.shape
    kh, kw = src_h // gh, src_w // gw
    x_f32 = x_fp16.astype(np.float32, copy=False).reshape(b, c, gh, kh, gw, kw, d)
    if method == "avg":
        out_f32 = x_f32.mean(axis=(3, 5))
    elif method == "max":
        out_f32 = x_f32.max(axis=(3, 5))
    else:
        raise ValueError(f"NumPy fast path does not support method={method!r}")
    return out_f32.reshape(b, c, gh * gw, d).astype(np.float16)


def _pool_chunk_torch(
    x_fp16: np.ndarray,
    src_h: int,
    src_w: int,
    gh: int,
    gw: int,
    method: str,
) -> np.ndarray:
    """General PyTorch spatial pooling path (supports arbitrary target grids and bilinear)."""
    import torch
    import torch.nn.functional as F

    b, c, p, d = x_fp16.shape
    xt = torch.from_numpy(x_fp16).to(dtype=torch.float32)
    grid = xt.reshape(b * c, p, d).transpose(1, 2).reshape(b * c, d, src_h, src_w)
    if method == "avg":
        pooled = F.adaptive_avg_pool2d(grid, (gh, gw))
    elif method == "max":
        pooled = F.adaptive_max_pool2d(grid, (gh, gw))
    elif method == "bilinear":
        pooled = F.interpolate(
            grid, size=(gh, gw), mode="bilinear", align_corners=False, antialias=True
        )
    else:
        raise ValueError(f"Unsupported pooling method: {method!r}")
    out = pooled.flatten(2).transpose(1, 2).reshape(b, c, gh * gw, d)
    return out.to(dtype=torch.float16).numpy()


def pool_chunk(
    x_fp16: np.ndarray,
    src_h: int,
    src_w: int,
    gh: int,
    gw: int,
    method: str,
    executor: Optional[ThreadPoolExecutor] = None,
    num_workers: int = 1,
) -> np.ndarray:
    """Pool `(B, C, src_H*src_W, D)` FP16 patches -> `(B, C, gh*gw, D)` FP16."""
    divisible = (src_h % gh == 0) and (src_w % gw == 0)
    if method in ("avg", "max") and divisible:
        b = x_fp16.shape[0]
        if executor is not None and num_workers > 1 and b >= num_workers * 2:
            step = (b + num_workers - 1) // num_workers
            futs = []
            for start in range(0, b, step):
                end = min(start + step, b)
                futs.append(
                    executor.submit(_pool_slice_numpy, x_fp16[start:end], src_h, src_w, gh, gw, method)
                )
            return np.concatenate([f.result() for f in futs], axis=0)
        return _pool_slice_numpy(x_fp16, src_h, src_w, gh, gw, method)
    return _pool_chunk_torch(x_fp16, src_h, src_w, gh, gw, method)


def link_or_copy_cls(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        # Reuse if already identical size (or same inode)
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            if mode == "hardlink" and os.path.samefile(src, dst):
                return
            if mode == "copy":
                return
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            shutil.copy2(src, dst)
    elif mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unknown cls-mode: {mode!r}")


def hash_file_data_region(path: Path, data_offset: int, expected_bytes: int) -> str:
    """Compute Blake2b-256 of `.npy` payload bytes, forcing a cold readback via DONTNEED."""
    h = hashlib.blake2b(digest_size=32)
    buf = bytearray(64 * 1024 * 1024)  # 64 MiB sequential read buffer
    mv = memoryview(buf)
    total = 0
    with open(path, "rb") as f:
        fd = f.fileno()
        try_fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
        try_fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_SEQUENTIAL", 2))
        f.seek(data_offset)
        pos = data_offset
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(mv[:n])
            total += n
            try_fadvise(fd, pos, n, getattr(os, "POSIX_FADV_DONTNEED", 4))
            pos += n
    if total != expected_bytes:
        raise RuntimeError(f"Readback byte count mismatch for {path}: got {total}, expected {expected_bytes}")
    return h.hexdigest()


def load_source_index(src_dir: Path) -> Tuple[Dict[str, Any], Dict[Tuple[str, str, str, str], Dict[str, Any]]]:
    manifest_path = src_dir / "episodes_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing source manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for e in manifest["episodes"]:
        key = (e["benchmark"], e["split"], e["task"], e["demo_key"])
        if key in by_key:
            raise RuntimeError(f"Duplicate episode key in manifest: {key}")
        by_key[key] = e
    return manifest, by_key


def normalize_shard_episodes(
    sm: Dict[str, Any],
    manifest_by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    norm_eps: List[Dict[str, Any]] = []
    off_check = 0
    for rec in sm["episodes"]:
        key = (rec["benchmark"], rec["split"], rec["task"], rec["demo_key"])
        if key not in manifest_by_key:
            raise KeyError(f"Shard episode missing from manifest: {key}")
        me = manifest_by_key[key]
        if int(me["orig_T"]) != int(rec["orig_T"]) or int(me["length"]) != int(rec["length"]):
            raise RuntimeError(f"Length mismatch for {key}: manifest={me['length']} vs shard={rec['length']}")
        if me["sampled_indices"] != rec["sampled_indices"]:
            raise RuntimeError(f"sampled_indices mismatch for {key}")
        if int(rec["offset"]) != off_check:
            raise RuntimeError(f"Non-contiguous offset for {key}: got {rec['offset']}, expected {off_check}")
        off_check += int(rec["length"])
        rec_norm = dict(rec)
        rec_norm["ep_id"] = int(me["ep_id"])
        norm_eps.append(rec_norm)
    if off_check != int(sm["sampled_frames"]):
        raise RuntimeError(f"Shard frame sum {off_check} != sampled_frames {sm['sampled_frames']}")
    return norm_eps


def is_shard_already_valid(
    dst_dir: Path,
    meta_name: str,
    expected_frames: int,
    target_patches: int,
    grid: Tuple[int, int],
    method: str,
) -> bool:
    meta_path = dst_dir / "shards" / meta_name
    if not meta_path.is_file():
        return False
    try:
        dm = json.loads(meta_path.read_text())
    except Exception:
        return False
    sp = dm.get("spatial_pooling", {})
    if (
        sp.get("method") != method
        or sp.get("target_grid") != list(grid)
        or int(dm.get("num_patches", -1)) != target_patches
        or int(dm.get("sampled_frames", -1)) != expected_frames
    ):
        return False
    p_path = dst_dir / dm["patches_file"]
    c_path = dst_dir / dm["cls_file"]
    if not (p_path.is_file() and c_path.is_file()):
        return False
    try:
        p_shape, p_fort, p_dtype, p_off = read_npy_header(p_path)
        c_shape, c_fort, c_dtype, _ = read_npy_header(c_path)
    except Exception:
        return False
    expected_payload = expected_frames * 2 * target_patches * HIDDEN_DIM * 2
    return (
        not p_fort
        and not c_fort
        and p_dtype == np.float16
        and c_dtype == np.float16
        and p_shape == (expected_frames, 2, target_patches, HIDDEN_DIM)
        and c_shape == (expected_frames, 2, HIDDEN_DIM)
        and p_path.stat().st_size == p_off + expected_payload
    )


def pool_single_shard(
    src_dir: Path,
    dst_dir: Path,
    shard_meta_path: Path,
    manifest_by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]],
    *,
    grid: Tuple[int, int],
    method: str,
    chunk_frames: int,
    compute_workers: int,
    cls_mode: str,
    ram_buffer_limit_gb: float,
    verify_readback: bool,
    skip_existing: bool,
) -> Dict[str, Any]:
    gh, gw = grid
    target_patches = gh * gw

    sm = json.loads(shard_meta_path.read_text())
    norm_eps = normalize_shard_episodes(sm, manifest_by_key)
    sampled_frames = int(sm["sampled_frames"])

    if skip_existing and is_shard_already_valid(
        dst_dir, shard_meta_path.name, sampled_frames, target_patches, grid, method
    ):
        print(f"[Skip] {shard_meta_path.name} already complete and valid.", flush=True)
        return json.loads((dst_dir / "shards" / shard_meta_path.name).read_text())

    src_patches_path = src_dir / sm["patches_file"]
    src_cls_path = src_dir / sm["cls_file"]
    dst_patches_path = dst_dir / sm["patches_file"]
    dst_cls_path = dst_dir / sm["cls_file"]
    dst_meta_path = dst_dir / "shards" / shard_meta_path.name

    if not src_patches_path.is_file():
        raise FileNotFoundError(f"Missing source patches file: {src_patches_path}")
    if not src_cls_path.is_file():
        raise FileNotFoundError(f"Missing source cls file: {src_cls_path}")

    src_shape, fortran_order, src_dtype, src_data_offset = read_npy_header(src_patches_path)
    if fortran_order:
        raise RuntimeError(f"Unsupported Fortran-order .npy: {src_patches_path}")
    if src_dtype != np.float16:
        raise RuntimeError(f"Expected float16 source dtype, got {src_dtype} in {src_patches_path}")
    if len(src_shape) != 4 or src_shape[0] != sampled_frames or src_shape[1] != 2 or src_shape[3] != HIDDEN_DIM:
        raise RuntimeError(f"Unexpected source shape {src_shape} in {src_patches_path}")

    src_patches = src_shape[2]
    src_side = int(round(math.sqrt(src_patches)))
    if src_side * src_side != src_patches:
        raise RuntimeError(f"Source num_patches={src_patches} is not a perfect square")
    src_h, src_w = src_side, src_side

    bytes_per_in_frame = 2 * src_patches * HIDDEN_DIM * 2
    bytes_per_out_frame = 2 * target_patches * HIDDEN_DIM * 2
    src_total_bytes = sampled_frames * bytes_per_in_frame
    dst_total_bytes = sampled_frames * bytes_per_out_frame
    use_ram_buffer = (dst_total_bytes / 1e9) <= ram_buffer_limit_gb

    dst_patches_path.parent.mkdir(parents=True, exist_ok=True)
    dst_tmp = dst_patches_path.with_name(f".{dst_patches_path.name}.{os.getpid()}.tmp.npy")

    print(
        f"[Pool] {shard_meta_path.stem}: frames={sampled_frames:,} | "
        f"{src_h}x{src_w} ({src_total_bytes/1e9:.2f} GB) -> {gh}x{gw} ({dst_total_bytes/1e9:.2f} GB) | "
        f"method={method} | chunk={chunk_frames} | workers={compute_workers} | "
        f"write={'ram-burst' if use_ram_buffer else 'streaming'}",
        flush=True,
    )

    out_shape = (sampled_frames, 2, target_patches, HIDDEN_DIM)
    out_arr: Optional[np.ndarray] = None
    out_file = None
    out_data_offset = 0
    if use_ram_buffer:
        out_arr = np.empty(out_shape, dtype=np.float16)
    else:
        out_file = open(dst_tmp, "wb")
        out_data_offset = write_npy_header(out_file, out_shape, np.dtype(np.float16))

    # Double-buffered reader -> compute pipeline (bounded memory: at most 2 chunks in flight)
    q: "queue.Queue[Optional[Tuple[int, int, np.ndarray]]]" = queue.Queue(maxsize=2)
    reader_err: List[BaseException] = []

    def reader_loop() -> None:
        try:
            with open(src_patches_path, "rb") as f:
                fd = f.fileno()
                try_fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_SEQUENTIAL", 2))
                f.seek(src_data_offset)
                file_pos = src_data_offset
                frame_idx = 0
                while frame_idx < sampled_frames:
                    n = min(chunk_frames, sampled_frames - frame_idx)
                    nbytes = n * bytes_per_in_frame
                    raw = np.empty((n, 2, src_patches, HIDDEN_DIM), dtype=np.float16)
                    mv = memoryview(raw).cast("B")
                    got = 0
                    while got < nbytes:
                        r = f.readinto(mv[got:])
                        if not r:
                            raise EOFError(
                                f"Unexpected EOF in {src_patches_path} at frame {frame_idx} ({got}/{nbytes})"
                            )
                        got += r
                    # Release consumed pages from OS page cache to keep host RAM clean
                    try_fadvise(fd, file_pos, nbytes, getattr(os, "POSIX_FADV_DONTNEED", 4))
                    file_pos += nbytes
                    q.put((frame_idx, n, raw))
                    frame_idx += n
        except BaseException as exc:
            reader_err.append(exc)
        finally:
            q.put(None)

    t0 = time.monotonic()
    reader_thread = threading.Thread(target=reader_loop, daemon=True)
    reader_thread.start()

    digest = hashlib.blake2b(digest_size=32) if verify_readback else None
    val_min = float("inf")
    val_max = float("-inf")
    val_sum = 0.0
    val_sum_sq = 0.0
    total_elems = 0
    processed_frames = 0
    last_log = t0

    try:
        with ThreadPoolExecutor(max_workers=max(1, compute_workers)) as pool_exec:
            while True:
                item = q.get()
                if item is None:
                    break
                start_f, n, raw_chunk = item
                pooled = pool_chunk(
                    raw_chunk,
                    src_h,
                    src_w,
                    gh,
                    gw,
                    method,
                    executor=pool_exec,
                    num_workers=compute_workers,
                )
                del raw_chunk

                if not np.isfinite(pooled).all():
                    raise RuntimeError(
                        f"Non-finite pooled values detected in {shard_meta_path.name} frames [{start_f}:{start_f+n}]"
                    )

                p_f64 = pooled.astype(np.float32, copy=False)
                c_min = float(p_f64.min())
                c_max = float(p_f64.max())
                if c_min < val_min:
                    val_min = c_min
                if c_max > val_max:
                    val_max = c_max
                val_sum += float(p_f64.sum(dtype=np.float64))
                val_sum_sq += float(np.square(p_f64, dtype=np.float32).sum(dtype=np.float64))
                total_elems += pooled.size

                if digest is not None:
                    digest.update(memoryview(pooled).cast("B"))

                if out_arr is not None:
                    out_arr[start_f : start_f + n] = pooled
                else:
                    assert out_file is not None
                    out_file.write(memoryview(pooled).cast("B"))

                processed_frames += n
                now = time.monotonic()
                if (now - last_log) >= 30.0 or processed_frames == sampled_frames:
                    dt = max(now - t0, 1e-6)
                    read_mb_s = (processed_frames * bytes_per_in_frame) / dt / 1e6
                    pct = 100.0 * processed_frames / sampled_frames
                    eta_s = (sampled_frames - processed_frames) / max(processed_frames / dt, 1e-6)
                    print(
                        f"  [{shard_meta_path.stem}] {processed_frames:,}/{sampled_frames:,} "
                        f"({pct:5.1f}%) | {read_mb_s:6.1f} MB/s read | elapsed={dt:5.1f}s | eta={eta_s:5.1f}s",
                        flush=True,
                    )
                    last_log = now
    finally:
        reader_thread.join()
        if out_file is not None:
            out_file.close()

    if reader_err:
        if dst_tmp.exists():
            dst_tmp.unlink()
        raise reader_err[0]
    if processed_frames != sampled_frames:
        if dst_tmp.exists():
            dst_tmp.unlink()
        raise RuntimeError(f"Processed {processed_frames} != expected {sampled_frames}")

    read_elapsed = time.monotonic() - t0
    t_write = time.monotonic()

    if out_arr is not None:
        with open(dst_tmp, "wb") as f:
            out_data_offset = write_npy_header(f, out_shape, np.dtype(np.float16))
            # Write in 64 MiB slices to avoid single-write syscall limits (>2GB on Linux)
            mv = memoryview(out_arr).cast("B")
            step = 64 * 1024 * 1024
            for pos in range(0, len(mv), step):
                f.write(mv[pos : pos + step])
            f.flush()
            os.fsync(f.fileno())
            try_fadvise(f.fileno(), 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
        del out_arr
    else:
        with open(dst_tmp, "rb+") as f:
            os.fsync(f.fileno())
            try_fadvise(f.fileno(), 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))

    write_elapsed = time.monotonic() - t_write

    # Verify disk persistence via cold Blake2b readback before atomic promote
    readback_elapsed = 0.0
    blake2b_hex = digest.hexdigest() if digest is not None else None
    if verify_readback:
        t_rb = time.monotonic()
        disk_hex = hash_file_data_region(dst_tmp, out_data_offset, dst_total_bytes)
        readback_elapsed = time.monotonic() - t_rb
        if disk_hex != blake2b_hex:
            dst_tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"DISK READBACK HASH MISMATCH for {dst_patches_path}: expected {blake2b_hex}, got {disk_hex}"
            )

    dst_tmp.replace(dst_patches_path)
    link_or_copy_cls(src_cls_path, dst_cls_path, cls_mode)

    total_elapsed = time.monotonic() - t0
    mean_val = val_sum / max(total_elems, 1)
    var_val = max(val_sum_sq / max(total_elems, 1) - mean_val * mean_val, 0.0)
    std_val = math.sqrt(var_val)

    out_meta = {
        "benchmark": sm["benchmark"],
        "shard_id": int(sm["shard_id"]),
        "num_shards": int(sm["num_shards"]),
        "episodes_count": len(norm_eps),
        "sampled_frames": sampled_frames,
        "elapsed_sec": round(total_elapsed, 2),
        "throughput_dual_frames_per_sec": round(sampled_frames / max(total_elapsed, 1e-6), 2),
        "patches_file": sm["patches_file"],
        "cls_file": sm["cls_file"],
        "num_patches": target_patches,
        "patch_grid": [gh, gw],
        "hidden_dim": HIDDEN_DIM,
        "patches_shape": list(out_shape),
        "patches_dtype": "float16",
        "spatial_pooling": {
            "method": method,
            "torch_equivalent": (
                "F.adaptive_avg_pool2d"
                if method == "avg"
                else ("F.adaptive_max_pool2d" if method == "max" else "F.interpolate(bilinear, antialias=True)")
            ),
            "compute_dtype": "float32",
            "storage_dtype": "float16",
            "source_grid": [src_h, src_w],
            "target_grid": [gh, gw],
            "source_num_patches": src_patches,
            "target_num_patches": target_patches,
        },
        "pool_stats": {
            "read_pool_sec": round(read_elapsed, 2),
            "write_sec": round(write_elapsed, 2),
            "readback_verify_sec": round(readback_elapsed, 2),
            "read_mb_per_sec": round(src_total_bytes / max(read_elapsed, 1e-6) / 1e6, 2),
            "write_mb_per_sec": round(dst_total_bytes / max(write_elapsed, 1e-6) / 1e6, 2),
            "blake2b_256": blake2b_hex,
            "min": round(val_min, 6),
            "max": round(val_max, 6),
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
        },
        "episodes": norm_eps,
    }
    atomic_write_json(out_meta, dst_meta_path)
    print(
        f"[Done] {shard_meta_path.stem}: read+pool={read_elapsed:.1f}s "
        f"({src_total_bytes/max(read_elapsed,1e-6)/1e6:.1f} MB/s), "
        f"write={write_elapsed:.1f}s ({dst_total_bytes/max(write_elapsed,1e-6)/1e6:.1f} MB/s), "
        f"readback={readback_elapsed:.1f}s | min={val_min:.3f} max={val_max:.3f} std={std_val:.4f}",
        flush=True,
    )
    return out_meta


def write_dst_manifests(
    src_dir: Path,
    dst_dir: Path,
    src_manifest: Dict[str, Any],
    shard_metas: List[Dict[str, Any]],
    *,
    grid: Tuple[int, int],
    method: str,
) -> Tuple[Path, Path]:
    gh, gw = grid
    target_patches = gh * gw
    bytes_per_frame_patches = 2 * target_patches * HIDDEN_DIM * 2
    bytes_per_frame_cls = 2 * HIDDEN_DIM * 2

    # 1. Updated episodes_manifest.json (same episodes list, updated storage sizes)
    dst_manifest = dict(src_manifest)
    new_summary: Dict[str, Any] = {}
    for bm, s in src_manifest["summary"].items():
        n_sub = int(s["sampled_frames"])
        p_bytes = n_sub * bytes_per_frame_patches
        c_bytes = n_sub * bytes_per_frame_cls
        tot = p_bytes + c_bytes
        new_summary[bm] = {
            "episodes": int(s["episodes"]),
            "orig_frames": int(s["orig_frames"]),
            "sampled_frames": n_sub,
            "patches_bytes": p_bytes,
            "cls_bytes": c_bytes,
            "total_bytes": tot,
            "total_gb": round(tot / 1e9, 3),
        }
    total_req = sum(v["total_bytes"] for v in new_summary.values())
    disk_free = shutil.disk_usage(dst_dir).free
    dst_manifest["summary"] = new_summary
    dst_manifest["total_required_bytes"] = total_req
    dst_manifest["total_required_gb"] = round(total_req / 1e9, 3)
    dst_manifest["disk_available_bytes"] = disk_free
    dst_manifest["disk_available_gb"] = round(disk_free / 1e9, 3)
    dst_manifest["disk_usage_fraction"] = round(total_req / max(disk_free, 1), 4)
    dst_manifest["source_cache_dir"] = str(src_dir)
    dst_manifest["spatial_pooling"] = shard_metas[0]["spatial_pooling"]
    manifest_out = dst_dir / "episodes_manifest.json"
    atomic_write_json(dst_manifest, manifest_out)

    # 2. Unified meta.json matching dinov2/extract_liberogen.py schema
    all_ep_records: List[Dict[str, Any]] = []
    shard_stats: List[Dict[str, Any]] = []
    disk_bytes_patches = 0
    disk_bytes_cls = 0
    for sm in sorted(shard_metas, key=lambda x: (x["benchmark"], int(x["shard_id"]))):
        p_file = dst_dir / sm["patches_file"]
        c_file = dst_dir / sm["cls_file"]
        disk_bytes_patches += p_file.stat().st_size
        disk_bytes_cls += c_file.stat().st_size
        shard_stats.append({
            "benchmark": sm["benchmark"],
            "shard_id": int(sm["shard_id"]),
            "num_shards": int(sm["num_shards"]),
            "episodes": int(sm["episodes_count"]),
            "sampled_frames": int(sm["sampled_frames"]),
            "elapsed_sec": sm["elapsed_sec"],
            "patches_file": sm["patches_file"],
            "cls_file": sm["cls_file"],
            "pool_stats": sm.get("pool_stats", {}),
        })
        all_ep_records.extend(sm["episodes"])

    all_ep_records.sort(key=lambda e: int(e["ep_id"]))
    expected_n_eps = int(src_manifest["total_episodes"])
    if len(all_ep_records) != expected_n_eps:
        raise RuntimeError(f"Episode count mismatch in meta.json: {len(all_ep_records)} vs {expected_n_eps}")
    if [int(e["ep_id"]) for e in all_ep_records] != list(range(expected_n_eps)):
        raise RuntimeError("ep_id sequence is not 0..N-1 after normalization!")

    tot_frames = sum(int(e["length"]) for e in all_ep_records)
    tag = f"p{gh}x{gw}" if method == "avg" else f"p{gh}x{gw}_{method}"
    unified_meta = {
        "version": f"dinov2_reg_b14_s4_{tag}_liberogen_v1",
        "model": "facebook/dinov2-with-registers-base",
        "model_dir": src_manifest["model_dir"],
        "source_cache_dir": str(src_dir),
        "preprocessing": {
            "resize": [224, 224],
            "interpolation": "bicubic",
            "antialias": True,
            "center_crop": False,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "extraction": {
            "forward_dtype": "bfloat16",
            "storage_dtype": "float16",
            "temporal_stride": int(src_manifest["stride"]),
            "cameras": list(src_manifest["cameras"]),
            "n_prefix_tokens": 5,
            "num_patches": target_patches,
            "patch_grid": [gh, gw],
            "hidden_dim": HIDDEN_DIM,
            "patches_shape_per_frame": [2, target_patches, HIDDEN_DIM],
            "cls_shape_per_frame": [2, HIDDEN_DIM],
        },
        "spatial_pooling": shard_metas[0]["spatial_pooling"],
        "summary": {
            "total_episodes": len(all_ep_records),
            "combination_episodes": sum(1 for e in all_ep_records if e["benchmark"] == "combination"),
            "chain_episodes": sum(1 for e in all_ep_records if e["benchmark"] == "chain"),
            "total_sampled_frames": tot_frames,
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
    meta_out = dst_dir / "meta.json"
    atomic_write_json(unified_meta, meta_out)
    print(
        f"[Finalize] Wrote {meta_out} and {manifest_out}\n"
        f"  total_episodes={len(all_ep_records):,} | total_frames={tot_frames:,} | "
        f"patches={disk_bytes_patches/1e9:.2f} GB | cls={disk_bytes_cls/1e9:.2f} GB",
        flush=True,
    )
    return manifest_out, meta_out


def verify_pooled_cache(
    dst_dir: Path,
    *,
    src_dir: Optional[Path] = None,
    grid: Tuple[int, int],
    method: str,
    episodes_per_shard: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Verify structural integrity across all shards and exact PyTorch parity against source."""
    import torch
    import torch.nn.functional as F

    gh, gw = grid
    target_patches = gh * gw

    meta_path = dst_dir / "meta.json"
    manifest_path = dst_dir / "episodes_manifest.json"
    assert meta_path.is_file(), f"Missing {meta_path}"
    assert manifest_path.is_file(), f"Missing {manifest_path}"

    meta = json.loads(meta_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    assert len(meta["episodes"]) == len(manifest["episodes"]) == int(manifest["total_episodes"])
    assert [int(e["ep_id"]) for e in meta["episodes"]] == list(range(len(meta["episodes"])))

    rng = np.random.default_rng(seed)
    shard_meta_paths = sorted((dst_dir / "shards").glob("*_meta.json"))
    assert len(shard_meta_paths) == len(meta["shard_stats"]), (
        f"Shard meta count mismatch: {len(shard_meta_paths)} vs {len(meta['shard_stats'])}"
    )

    total_checked_frames = 0
    total_checked_eps = 0
    max_abs_diff = 0.0
    max_view_cos = -1.0
    min_patch_var = float("inf")
    min_time_var = float("inf")
    parity_checked = False

    for sm_p in shard_meta_paths:
        sm = json.loads(sm_p.read_text())
        n_frames = int(sm["sampled_frames"])
        p_path = dst_dir / sm["patches_file"]
        c_path = dst_dir / sm["cls_file"]

        p_shape, p_fort, p_dtype, p_off = read_npy_header(p_path)
        c_shape, c_fort, c_dtype, c_off = read_npy_header(c_path)
        assert not p_fort and not c_fort
        assert p_dtype == np.float16 and c_dtype == np.float16
        assert p_shape == (n_frames, 2, target_patches, HIDDEN_DIM), f"Bad shape {p_shape} in {p_path}"
        assert c_shape == (n_frames, 2, HIDDEN_DIM), f"Bad cls shape {c_shape} in {c_path}"
        assert p_path.stat().st_size == p_off + n_frames * 2 * target_patches * HIDDEN_DIM * 2
        assert c_path.stat().st_size == c_off + n_frames * 2 * HIDDEN_DIM * 2

        dst_mm = np.load(p_path, mmap_mode="r")
        cls_mm = np.load(c_path, mmap_mode="r")

        src_mm = None
        src_h = src_w = 0
        if src_dir is not None and (src_dir / sm["patches_file"]).is_file():
            src_mm = np.load(src_dir / sm["patches_file"], mmap_mode="r")
            src_side = int(round(math.sqrt(src_mm.shape[2])))
            assert src_side * src_side == src_mm.shape[2]
            src_h = src_w = src_side
            parity_checked = True

        eps = sm["episodes"]
        # Always include first ep, last ep, plus random eps from this shard
        k = min(episodes_per_shard, len(eps))
        chosen_idx = sorted(set([0, len(eps) - 1] + rng.choice(len(eps), size=k, replace=False).tolist()))

        for idx in chosen_idx:
            rec = eps[idx]
            off, ln = int(rec["offset"]), int(rec["length"])
            p = np.array(dst_mm[off : off + ln], copy=True)
            c = np.array(cls_mm[off : off + ln], copy=True)

            assert p.shape == (ln, 2, target_patches, HIDDEN_DIM)
            assert c.shape == (ln, 2, HIDDEN_DIM)
            assert np.isfinite(p).all() and np.isfinite(c).all(), f"NaN/Inf in ep_id={rec['ep_id']}"

            p_f32 = p.astype(np.float32)
            patch_var = float(p_f32.var(axis=2).min())
            time_var = float(p_f32.var(axis=0).min())
            assert patch_var > 0.0, f"Zero spatial variance in ep_id={rec['ep_id']}"
            assert time_var > 0.0, f"Zero temporal variance in ep_id={rec['ep_id']}"
            min_patch_var = min(min_patch_var, patch_var)
            min_time_var = min(min_time_var, time_var)

            v0 = p_f32[:, 0, :, :]
            v1 = p_f32[:, 1, :, :]
            num = (v0 * v1).sum(axis=-1)
            den = np.linalg.norm(v0, axis=-1) * np.linalg.norm(v1, axis=-1) + 1e-8
            ep_cos = float((num / den).mean())
            assert ep_cos < 0.99, f"agentview vs wrist cosine >= 0.99 ({ep_cos}) in ep_id={rec['ep_id']}"
            max_view_cos = max(max_view_cos, ep_cos)

            # Exact reference parity check using PyTorch F.adaptive_avg_pool2d / max / bilinear
            if src_mm is not None:
                src_p = np.array(src_mm[off : off + ln], copy=True)
                xt = torch.from_numpy(src_p).to(dtype=torch.float32)
                pg = xt.reshape(ln * 2, src_h * src_w, HIDDEN_DIM).transpose(1, 2).reshape(ln * 2, HIDDEN_DIM, src_h, src_w)
                if method == "avg":
                    ref_g = F.adaptive_avg_pool2d(pg, (gh, gw))
                elif method == "max":
                    ref_g = F.adaptive_max_pool2d(pg, (gh, gw))
                elif method == "bilinear":
                    ref_g = F.interpolate(pg, size=(gh, gw), mode="bilinear", align_corners=False, antialias=True)
                else:
                    raise ValueError(f"Unsupported method {method}")
                ref = ref_g.flatten(2).transpose(1, 2).reshape(ln, 2, target_patches, HIDDEN_DIM).to(torch.float16).numpy()
                diff = float(np.abs(p.astype(np.float32) - ref.astype(np.float32)).max())
                max_abs_diff = max(max_abs_diff, diff)
                assert np.array_equal(p, ref), (
                    f"Parity mismatch in {sm_p.name} ep_id={rec['ep_id']}: max_abs_diff={diff}"
                )

            total_checked_frames += ln
            total_checked_eps += 1

        del dst_mm, cls_mm
        if src_mm is not None:
            del src_mm

    report = {
        "status": "PASS",
        "dst_dir": str(dst_dir),
        "shards_verified": len(shard_meta_paths),
        "episodes_verified": total_checked_eps,
        "frames_verified": total_checked_frames,
        "parity_checked_against_src": parity_checked,
        "max_abs_diff_vs_torch_ref": max_abs_diff,
        "min_patch_var": round(min_patch_var, 6),
        "min_time_var": round(min_time_var, 6),
        "max_view_cos": round(max_view_cos, 6),
        "summary": meta["summary"],
    }
    print(
        f"[Verify] PASS across all {len(shard_meta_paths)} shards!\n"
        f"  checked_eps={total_checked_eps} ({total_checked_frames:,} frames)\n"
        f"  parity_vs_torch_ref={'EXACT (max_abs_diff=0.0)' if parity_checked and max_abs_diff == 0.0 else f'max_abs={max_abs_diff}'}\n"
        f"  min_patch_var={min_patch_var:.6f}, min_time_var={min_time_var:.6f}, max_view_cos={max_view_cos:.4f}\n"
        f"  patches_disk_gb={meta['summary']['patches_disk_gb']:.3f} GB, cls_disk_gb={meta['summary']['cls_disk_gb']:.3f} GB",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spatially pool cached DINOv2-with-Registers LIBERO-Gen patch shards."
    )
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    parser.add_argument("--dst-dir", type=Path, default=None)
    parser.add_argument("--grid", type=str, default="4x4", help="Target spatial grid, e.g. 4x4, 8x8, 4")
    parser.add_argument("--method", choices=["avg", "max", "bilinear"], default="avg")
    parser.add_argument("--chunk-frames", type=int, default=256)
    parser.add_argument("--compute-workers", type=int, default=4)
    parser.add_argument("--cls-mode", choices=["hardlink", "symlink", "copy"], default="hardlink")
    parser.add_argument("--ram-buffer-limit-gb", type=float, default=12.0)
    parser.add_argument("--no-readback-verify", action="store_true")
    parser.add_argument("--no-skip-existing", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-episodes-per-shard", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    grid = parse_grid(args.grid)
    dst_dir = args.dst_dir if args.dst_dir is not None else default_dst_dir(args.src_dir, grid, args.method)
    if dst_dir.resolve() == args.src_dir.resolve():
        raise ValueError("--dst-dir must be distinct from --src-dir to guarantee safe atomic verification.")

    if not args.verify_only:
        src_manifest, manifest_by_key = load_source_index(args.src_dir)
        shard_meta_paths = sorted((args.src_dir / "shards").glob("*_meta.json"))
        if not shard_meta_paths:
            raise FileNotFoundError(f"No *_meta.json shards found under {args.src_dir / 'shards'}")

        # Process smaller combination shards first, then chain shards
        shard_meta_paths.sort(key=lambda p: (0 if p.name.startswith("combination_") else 1, p.name))
        print(
            f"[Start] Pooling {len(shard_meta_paths)} shards: {args.src_dir} -> {dst_dir}\n"
            f"        target_grid={grid[0]}x{grid[1]} ({grid[0]*grid[1]} tokens) | method={args.method} | "
            f"readback_verify={not args.no_readback_verify}",
            flush=True,
        )

        t_all = time.monotonic()
        dst_shard_metas: List[Dict[str, Any]] = []
        for idx, sm_p in enumerate(shard_meta_paths, start=1):
            print(f"\n=== Shard {idx}/{len(shard_meta_paths)}: {sm_p.name} ===", flush=True)
            out_sm = pool_single_shard(
                src_dir=args.src_dir,
                dst_dir=dst_dir,
                shard_meta_path=sm_p,
                manifest_by_key=manifest_by_key,
                grid=grid,
                method=args.method,
                chunk_frames=args.chunk_frames,
                compute_workers=args.compute_workers,
                cls_mode=args.cls_mode,
                ram_buffer_limit_gb=args.ram_buffer_limit_gb,
                verify_readback=not args.no_readback_verify,
                skip_existing=not args.no_skip_existing,
            )
            dst_shard_metas.append(out_sm)

        write_dst_manifests(
            src_dir=args.src_dir,
            dst_dir=dst_dir,
            src_manifest=src_manifest,
            shard_metas=dst_shard_metas,
            grid=grid,
            method=args.method,
        )
        print(f"\n[All Shards Done] Total wall time: {(time.monotonic() - t_all)/60.0:.2f} min", flush=True)

    report = verify_pooled_cache(
        dst_dir,
        src_dir=args.src_dir,
        grid=grid,
        method=args.method,
        episodes_per_shard=args.verify_episodes_per_shard,
        seed=args.seed,
    )
    atomic_write_json(report, dst_dir / "verification_report.json")


if __name__ == "__main__":
    main()
