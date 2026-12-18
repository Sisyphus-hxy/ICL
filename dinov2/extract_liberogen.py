#!/usr/bin/env python3
"""Offline Feature Extraction: Frozen DINOv2-with-Registers Spatial Patches
for LIBERO-Gen Combination & LIBERO-Gen Chain (stride=4, FP16, isolated cache).

Scope:
  - Strictly LIBERO-Gen Combination (train + val + test/eval) and
    LIBERO-Gen Chain (train + val + unseen eval).
  - Never scans or extracts DROID or RLBench.
  - Never overwrites existing CLIP caches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.format import open_memmap
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = REPO_ROOT / "dinov2" / "model" / "dinov2-with-registers-base"
DEFAULT_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s4_liberogen"

LIBERO_DATA_ROOT = REPO_ROOT / "bpp" / "datasets" / "libero"
LIBERO_COV_ROOT = REPO_ROOT / "bpp" / "datasets" / "libero_coverage"
COMBO_EPISODES_JSON = REPO_ROOT / "exp" / "e30" / "outputs" / "cache" / "combination" / "episodes.json"
CHAIN_EPISODES_JSON = REPO_ROOT / "exp" / "e5" / "outputs" / "cache" / "episodes.json"
CHAIN_EVAL_DIR = LIBERO_DATA_ROOT / "libero_goal_chain_selected_view"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
PATCH_SIZE = 14
EXPECTED_NUM_REGISTERS = 4
EXPECTED_PREFIX_TOKENS = 1 + EXPECTED_NUM_REGISTERS  # 5
EXPECTED_NUM_PATCHES = (INPUT_SIZE // PATCH_SIZE) ** 2  # 256
EXPECTED_SEQ_LEN = EXPECTED_PREFIX_TOKENS + EXPECTED_NUM_PATCHES  # 261
HIDDEN_DIM = 768
TEMPORAL_STRIDE = 4
CAMERAS = ("agentview_rgb", "eye_in_hand_rgb")

BYTES_PER_SAMPLED_FRAME_PATCHES = 2 * EXPECTED_NUM_PATCHES * HIDDEN_DIM * 2  # 786,432 B (768 KiB)
BYTES_PER_SAMPLED_FRAME_CLS = 2 * HIDDEN_DIM * 2  # 3,072 B (3 KiB)


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def build_unified_episodes_manifest(cache_dir: Path, chain_only: bool = False) -> Dict[str, Any]:
    """Scan existing LIBERO-Gen Combination & Chain manifests + Chain unseen eval HDF5s."""
    assert LOCAL_MODEL_DIR.is_dir(), f"Missing local DINOv2 model dir: {LOCAL_MODEL_DIR}"
    for req in ("model.safetensors", "config.json", "preprocessor_config.json"):
        assert (LOCAL_MODEL_DIR / req).is_file(), f"Missing {LOCAL_MODEL_DIR / req}"

    episodes: List[Dict[str, Any]] = []
    ep_id = 0

    # 1. LIBERO-Gen Combination (train + val + test)
    if not chain_only:
        combo_raw = json.loads(COMBO_EPISODES_JSON.read_text())
        for rec in combo_raw:
            T = int(rec["frames"])
            t_sub = (T + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE
            h5_path = Path(rec["h5_path"])
            if not h5_path.is_file():
                raise FileNotFoundError(f"Missing Combination HDF5: {h5_path}")
            episodes.append({
                "ep_id": ep_id,
                "benchmark": "combination",
                "split": str(rec["fold"]),
                "split_group": str(rec.get("split_group", rec["fold"])),
                "task": str(rec["task"]),
                "demo_key": str(rec["demo_key"]),
                "h5_path": str(h5_path),
                "convention": str(rec.get("convention", "opengl")),
                "orig_T": T,
                "sampled_indices": [int(i) for i in range(0, T, TEMPORAL_STRIDE)],
                "length": t_sub,
                "source_id": str(rec["id"]),
            })
            ep_id += 1

    # 2. LIBERO-Gen Chain train + val (from e5/outputs/cache/episodes.json)
    chain_raw = json.loads(CHAIN_EPISODES_JSON.read_text())
    for rec in chain_raw:
        T = int(rec["frames"])
        t_sub = (T + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE
        task = str(rec["task"])
        demo_key = str(rec["id"]).rsplit("/", 1)[1]
        h5_path = LIBERO_DATA_ROOT / f"{task}_demo.hdf5"
        if not h5_path.is_file():
            raise FileNotFoundError(f"Missing Chain HDF5: {h5_path}")
        episodes.append({
            "ep_id": ep_id,
            "benchmark": "chain",
            "split": str(rec["fold"]),
            "split_group": task.split("/")[0],
            "task": task,
            "demo_key": demo_key,
            "h5_path": str(h5_path),
            "convention": str(rec.get("convention", "opengl")),
            "orig_T": T,
            "sampled_indices": [int(i) for i in range(0, T, TEMPORAL_STRIDE)],
            "length": t_sub,
            "source_id": str(rec["id"]),
        })
        ep_id += 1

    # 3. LIBERO-Gen Chain unseen eval (libero_goal_chain_selected_view)
    eval_h5s = sorted(CHAIN_EVAL_DIR.glob("*.hdf5"))
    if not eval_h5s:
        raise FileNotFoundError(f"No HDF5 files found in {CHAIN_EVAL_DIR}")
    for h5_path in eval_h5s:
        task_stem = h5_path.stem.replace("_demo", "")
        task = f"libero_goal_chain_selected_view/{task_stem}"
        with h5py.File(h5_path, "r") as f:
            dg = f["data"]
            conv = str(dg.attrs.get("macros_image_convention", "opengl"))
            dkeys = sorted(dg.keys(), key=lambda s: int(s.split("_")[1]))
            for dk in dkeys:
                T = int(dg[dk]["actions"].shape[0])
                t_sub = (T + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE
                episodes.append({
                    "ep_id": ep_id,
                    "benchmark": "chain",
                    "split": "test",
                    "split_group": "libero_goal_chain_selected_view",
                    "task": task,
                    "demo_key": dk,
                    "h5_path": str(h5_path),
                    "convention": conv,
                    "orig_T": T,
                    "sampled_indices": [int(i) for i in range(0, T, TEMPORAL_STRIDE)],
                    "length": t_sub,
                    "source_id": f"{task}/{dk}",
                })
                ep_id += 1

    # Pre-flight disk check
    summary = {}
    for bm in ("combination", "chain"):
        bm_eps = [e for e in episodes if e["benchmark"] == bm]
        n_ep = len(bm_eps)
        n_orig = sum(e["orig_T"] for e in bm_eps)
        n_sub = sum(e["length"] for e in bm_eps)
        req_bytes = n_sub * (BYTES_PER_SAMPLED_FRAME_PATCHES + BYTES_PER_SAMPLED_FRAME_CLS)
        summary[bm] = {
            "episodes": n_ep,
            "orig_frames": n_orig,
            "sampled_frames": n_sub,
            "patches_bytes": n_sub * BYTES_PER_SAMPLED_FRAME_PATCHES,
            "cls_bytes": n_sub * BYTES_PER_SAMPLED_FRAME_CLS,
            "total_bytes": req_bytes,
            "total_gb": round(req_bytes / 1e9, 3),
        }

    total_req = sum(v["total_bytes"] for v in summary.values())
    cache_dir.mkdir(parents=True, exist_ok=True)
    disk_free = shutil.disk_usage(cache_dir).free
    usage_ratio = total_req / max(disk_free, 1)

    manifest = {
        "model_dir": str(LOCAL_MODEL_DIR),
        "stride": TEMPORAL_STRIDE,
        "cameras": list(CAMERAS),
        "summary": summary,
        "total_episodes": len(episodes),
        "total_sampled_frames": sum(v["sampled_frames"] for v in summary.values()),
        "total_required_bytes": total_req,
        "total_required_gb": round(total_req / 1e9, 3),
        "disk_available_bytes": disk_free,
        "disk_available_gb": round(disk_free / 1e9, 3),
        "disk_usage_fraction": round(usage_ratio, 4),
        "episodes": episodes,
    }

    print(
        f"[Pre-Flight] Combination: {summary['combination']['episodes']} eps, "
        f"{summary['combination']['sampled_frames']:,} frames ({summary['combination']['total_gb']:.2f} GB)",
        flush=True,
    )
    print(
        f"[Pre-Flight] Chain      : {summary['chain']['episodes']} eps, "
        f"{summary['chain']['sampled_frames']:,} frames ({summary['chain']['total_gb']:.2f} GB)",
        flush=True,
    )
    print(
        f"[Pre-Flight] Total Req  : {total_req / 1e9:.2f} GB | Disk Avail: {disk_free / 1e9:.2f} GB "
        f"({100.0 * usage_ratio:.2f}%)",
        flush=True,
    )
    if usage_ratio > 0.80:
        raise RuntimeError(
            f"HARD STOP: Required storage ({total_req / 1e9:.2f} GB) exceeds 80% of available disk space "
            f"({disk_free / 1e9:.2f} GB)."
        )

    manifest_path = cache_dir / "episodes_manifest.json"
    atomic_write_json(manifest, manifest_path)
    return manifest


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
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    return model


@torch.inference_mode()
def preprocess_uint8_nhwc(
    imgs_nhwc: np.ndarray,
    convention: str,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
) -> torch.Tensor:
    """Resize directly to (224, 224) with bicubic + antialias=True (NO center crop), ImageNet norm."""
    x = torch.from_numpy(np.ascontiguousarray(imgs_nhwc)).to(device=device, non_blocking=True)
    if convention == "opengl":
        x = torch.flip(x, dims=[1])
    elif convention != "opencv":
        raise ValueError(f"Unknown camera convention: {convention}")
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
def encode_frames_batch(
    model: AutoModel,
    imgs_nhwc: np.ndarray,
    convention: str,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode `(N, H, W, 3)` uint8 images -> `(N, 256, 768)` patches + `(N, 768)` cls in float16."""
    n = imgs_nhwc.shape[0]
    patches_out = np.empty((n, EXPECTED_NUM_PATCHES, HIDDEN_DIM), dtype=np.float16)
    cls_out = np.empty((n, HIDDEN_DIM), dtype=np.float16)
    n_prefix = 1 + int(model.config.num_register_tokens)
    assert n_prefix == EXPECTED_PREFIX_TOKENS, f"Expected n_prefix=5, got {n_prefix}"

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = preprocess_uint8_nhwc(imgs_nhwc[start:end], convention, device, mean_t, std_t)
        out = model(pixel_values=x).last_hidden_state
        assert out.shape == (end - start, EXPECTED_SEQ_LEN, HIDDEN_DIM), (
            f"Unexpected output shape {tuple(out.shape)}"
        )
        patches = out[:, n_prefix:, :]
        cls_tok = out[:, 0, :]
        assert patches.shape == (end - start, EXPECTED_NUM_PATCHES, HIDDEN_DIM)
        patches_out[start:end] = patches.to(torch.float16).cpu().numpy()
        cls_out[start:end] = cls_tok.to(torch.float16).cpu().numpy()

    return patches_out, cls_out


def extract_shard(
    manifest: Dict[str, Any],
    cache_dir: Path,
    benchmark: str,
    shard_id: int,
    num_shards: int,
    batch_size: int,
    device: torch.device,
) -> None:
    shards_dir = cache_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{benchmark}_shard_{shard_id:02d}_of_{num_shards:02d}"
    patches_name = f"shards/{prefix}_patches.npy"
    cls_name = f"shards/{prefix}_cls.npy"
    patches_path = cache_dir / patches_name
    cls_path = cache_dir / cls_name
    meta_path = shards_dir / f"{prefix}_meta.json"

    if meta_path.is_file() and patches_path.is_file() and cls_path.is_file():
        print(f"[Shard {benchmark} {shard_id}/{num_shards}] Already complete, skipping.", flush=True)
        return

    bm_eps = [e for e in manifest["episodes"] if e["benchmark"] == benchmark]
    # Group by h5_path so each HDF5 file is assigned to a single shard (avoids concurrent file contention)
    # while balancing sampled frame count across shards.
    by_file: Dict[str, List[Dict[str, Any]]] = {}
    for e in bm_eps:
        by_file.setdefault(e["h5_path"], []).append(e)
    file_groups = sorted(by_file.items(), key=lambda kv: (-sum(x["length"] for x in kv[1]), kv[0]))

    shard_loads = [0] * num_shards
    assigned_eps: List[Dict[str, Any]] = []
    for h5_path, eps in file_groups:
        target_shard = min(range(num_shards), key=lambda s: shard_loads[s])
        shard_loads[target_shard] += sum(x["length"] for x in eps)
        if target_shard == shard_id:
            assigned_eps.extend(eps)
    assigned_eps.sort(key=lambda e: e["ep_id"])

    total_frames = sum(e["length"] for e in assigned_eps)
    print(
        f"[Shard {benchmark} {shard_id}/{num_shards}] Assigned {len(assigned_eps)} eps, "
        f"{total_frames:,} sampled frames ({total_frames * BYTES_PER_SAMPLED_FRAME_PATCHES / 1e9:.2f} GB) "
        f"on {device}",
        flush=True,
    )

    patches_tmp = patches_path.with_name(f".{patches_path.name}.{os.getpid()}.tmp.npy")
    cls_tmp = cls_path.with_name(f".{cls_path.name}.{os.getpid()}.tmp.npy")

    patches_mm = open_memmap(
        str(patches_tmp),
        mode="w+",
        dtype=np.float16,
        shape=(total_frames, 2, EXPECTED_NUM_PATCHES, HIDDEN_DIM),
    )
    cls_mm = open_memmap(
        str(cls_tmp),
        mode="w+",
        dtype=np.float16,
        shape=(total_frames, 2, HIDDEN_DIM),
    )

    model = load_dinov2_reg_model(device)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    t0 = time.monotonic()
    offset = 0
    ep_records: List[Dict[str, Any]] = []

    # Group assigned episodes by h5_path for sequential HDF5 reads
    assigned_by_file: Dict[str, List[Dict[str, Any]]] = {}
    for e in assigned_eps:
        assigned_by_file.setdefault(e["h5_path"], []).append(e)

    processed_eps = 0
    for h5_path_str, eps_in_file in assigned_by_file.items():
        with h5py.File(h5_path_str, "r") as f:
            dg = f["data"]
            conv_attr = str(dg.attrs.get("macros_image_convention", "opengl"))
            # Accumulate frames across episodes in the same HDF5 file up to batch_size for high GPU utilization
            buf_av: List[np.ndarray] = []
            buf_eh: List[np.ndarray] = []
            buf_meta: List[Tuple[Dict[str, Any], int, int]] = []
            buf_frames = 0

            def flush_buf() -> None:
                nonlocal offset, buf_av, buf_eh, buf_meta, buf_frames
                if not buf_meta:
                    return
                cat_av = np.concatenate(buf_av, axis=0)
                cat_eh = np.concatenate(buf_eh, axis=0)
                # Both cameras share the same convention
                p_av, c_av = encode_frames_batch(model, cat_av, conv_attr, device, mean_t, std_t, batch_size)
                p_eh, c_eh = encode_frames_batch(model, cat_eh, conv_attr, device, mean_t, std_t, batch_size)
                cur = 0
                for e_rec, ep_len, _ in buf_meta:
                    patches_mm[offset : offset + ep_len, 0] = p_av[cur : cur + ep_len]
                    patches_mm[offset : offset + ep_len, 1] = p_eh[cur : cur + ep_len]
                    cls_mm[offset : offset + ep_len, 0] = c_av[cur : cur + ep_len]
                    cls_mm[offset : offset + ep_len, 1] = c_eh[cur : cur + ep_len]
                    ep_records.append({
                        "ep_id": e_rec["ep_id"],
                        "benchmark": e_rec["benchmark"],
                        "split": e_rec["split"],
                        "task": e_rec["task"],
                        "demo_key": e_rec["demo_key"],
                        "orig_T": e_rec["orig_T"],
                        "sampled_indices": e_rec["sampled_indices"],
                        "shard_file": patches_name,
                        "cls_shard_file": cls_name,
                        "offset": offset,
                        "length": ep_len,
                    })
                    offset += ep_len
                    cur += ep_len
                buf_av, buf_eh, buf_meta, buf_frames = [], [], [], 0

            for e_rec in eps_in_file:
                idx = e_rec["sampled_indices"]
                ep_grp = dg[e_rec["demo_key"]]
                av = np.ascontiguousarray(ep_grp["obs"]["agentview_rgb"][::TEMPORAL_STRIDE])
                eh = np.ascontiguousarray(ep_grp["obs"]["eye_in_hand_rgb"][::TEMPORAL_STRIDE])
                ep_len = len(idx)
                assert av.shape[0] == ep_len and eh.shape[0] == ep_len, (
                    f"Stride slice length mismatch: av={av.shape[0]}, eh={eh.shape[0]}, expected={ep_len}"
                )
                buf_av.append(av)
                buf_eh.append(eh)
                buf_meta.append((e_rec, ep_len, offset))
                buf_frames += ep_len
                processed_eps += 1
                if buf_frames >= batch_size:
                    flush_buf()
            flush_buf()

        if processed_eps % 100 == 0 or processed_eps == len(assigned_eps):
            dt = max(time.monotonic() - t0, 1e-6)
            fps = offset / dt
            print(
                f"[Shard {benchmark} {shard_id}/{num_shards}] {processed_eps}/{len(assigned_eps)} eps | "
                f"{offset:,}/{total_frames:,} frames | {fps:.1f} dual-frames/s ({2*fps:.1f} imgs/s)",
                flush=True,
            )

    assert offset == total_frames, f"Frame count mismatch: {offset} vs {total_frames}"
    patches_mm.flush()
    cls_mm.flush()
    del patches_mm
    del cls_mm

    patches_tmp.replace(patches_path)
    cls_tmp.replace(cls_path)

    elapsed = time.monotonic() - t0
    shard_meta = {
        "benchmark": benchmark,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "episodes_count": len(ep_records),
        "sampled_frames": total_frames,
        "elapsed_sec": round(elapsed, 2),
        "throughput_dual_frames_per_sec": round(total_frames / max(elapsed, 1e-6), 2),
        "patches_file": patches_name,
        "cls_file": cls_name,
        "episodes": ep_records,
    }
    atomic_write_json(shard_meta, meta_path)
    print(
        f"[Shard {benchmark} {shard_id}/{num_shards}] Completed in {elapsed:.1f}s "
        f"({total_frames / max(elapsed, 1e-6):.1f} dual-frames/s).",
        flush=True,
    )


def finalize_meta(cache_dir: Path, num_shards_combo: int, num_shards_chain: int) -> Path:
    manifest = json.loads((cache_dir / "episodes_manifest.json").read_text())
    all_ep_records: List[Dict[str, Any]] = []
    shard_stats: List[Dict[str, Any]] = []
    disk_bytes = 0

    for bm, n_sh in (("combination", num_shards_combo), ("chain", num_shards_chain)):
        for sid in range(n_sh):
            prefix = f"{bm}_shard_{sid:02d}_of_{n_sh:02d}"
            meta_p = cache_dir / "shards" / f"{prefix}_meta.json"
            if not meta_p.is_file():
                raise FileNotFoundError(f"Missing completed shard meta: {meta_p}")
            sm = json.loads(meta_p.read_text())
            p_file = cache_dir / sm["patches_file"]
            c_file = cache_dir / sm["cls_file"]
            assert p_file.is_file() and c_file.is_file()
            disk_bytes += p_file.stat().st_size + c_file.stat().st_size
            shard_stats.append({
                "benchmark": bm,
                "shard_id": sid,
                "episodes": sm["episodes_count"],
                "sampled_frames": sm["sampled_frames"],
                "elapsed_sec": sm["elapsed_sec"],
                "throughput_dual_frames_per_sec": sm["throughput_dual_frames_per_sec"],
            })
            all_ep_records.extend(sm["episodes"])

    all_ep_records.sort(key=lambda e: e["ep_id"])
    assert len(all_ep_records) == manifest["total_episodes"], (
        f"Episode count mismatch: {len(all_ep_records)} vs {manifest['total_episodes']}"
    )
    assert [e["ep_id"] for e in all_ep_records] == list(range(len(all_ep_records)))

    tot_frames = sum(e["length"] for e in all_ep_records)
    tot_elapsed_sum = sum(s["elapsed_sec"] for s in shard_stats)
    unified_meta = {
        "version": "dinov2_reg_b14_s4_liberogen_v1",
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
            "temporal_stride": TEMPORAL_STRIDE,
            "cameras": list(CAMERAS),
            "n_prefix_tokens": EXPECTED_PREFIX_TOKENS,
            "num_patches": EXPECTED_NUM_PATCHES,
            "hidden_dim": HIDDEN_DIM,
            "patches_shape_per_frame": [2, EXPECTED_NUM_PATCHES, HIDDEN_DIM],
            "cls_shape_per_frame": [2, HIDDEN_DIM],
        },
        "summary": {
            "total_episodes": len(all_ep_records),
            "combination_episodes": sum(1 for e in all_ep_records if e["benchmark"] == "combination"),
            "chain_episodes": sum(1 for e in all_ep_records if e["benchmark"] == "chain"),
            "total_sampled_frames": tot_frames,
            "disk_bytes": disk_bytes,
            "disk_gb": round(disk_bytes / 1e9, 3),
            "aggregate_worker_seconds": round(tot_elapsed_sum, 2),
        },
        "shard_stats": shard_stats,
        "episodes": all_ep_records,
    }
    out_meta = cache_dir / "meta.json"
    atomic_write_json(unified_meta, out_meta)
    print(f"[Finalize] Wrote {out_meta} ({len(all_ep_records)} eps, {tot_frames:,} frames, {disk_bytes/1e9:.2f} GB)")
    return out_meta


def verify_integrity(cache_dir: Path, seed: int = 42) -> None:
    meta_path = cache_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    episodes = meta["episodes"]
    rng = np.random.default_rng(seed)

    combo_eps = [e for e in episodes if e["benchmark"] == "combination"]
    chain_eps = [e for e in episodes if e["benchmark"] == "chain"]
    sample_combo = [combo_eps[i] for i in rng.choice(len(combo_eps), size=10, replace=False)]
    sample_chain = [chain_eps[i] for i in rng.choice(len(chain_eps), size=10, replace=False)]
    samples = sample_combo + sample_chain

    mm_cache: Dict[str, np.ndarray] = {}
    max_cos = -1.0
    min_patch_var = float("inf")
    min_time_var = float("inf")

    for rec in samples:
        sf = rec["shard_file"]
        cf = rec["cls_shard_file"]
        if sf not in mm_cache:
            mm_cache[sf] = np.load(cache_dir / sf, mmap_mode="r")
        if cf not in mm_cache:
            mm_cache[cf] = np.load(cache_dir / cf, mmap_mode="r")

        off, ln = int(rec["offset"]), int(rec["length"])
        p = np.asarray(mm_cache[sf][off : off + ln])
        c = np.asarray(mm_cache[cf][off : off + ln])

        assert p.shape == (ln, 2, EXPECTED_NUM_PATCHES, HIDDEN_DIM), f"Bad patch shape {p.shape}"
        assert c.shape == (ln, 2, HIDDEN_DIM), f"Bad cls shape {c.shape}"
        assert p.dtype == np.float16 and c.dtype == np.float16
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
        max_cos = max(max_cos, ep_cos)

    s = meta["summary"]
    print(
        f"[Verify] Checked 20 episodes (10 combination + 10 chain): PASS\n"
        f"  total_episodes={s['total_episodes']} (combo={s['combination_episodes']}, chain={s['chain_episodes']})\n"
        f"  total_sampled_frames={s['total_sampled_frames']:,}\n"
        f"  disk_gb={s['disk_gb']:.3f} GB\n"
        f"  min_patch_var={min_patch_var:.6f}, min_time_var={min_time_var:.6f}, max_view_cos={max_cos:.4f}\n"
        f"  meta_json={meta_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--pre-flight-only", action="store_true")
    parser.add_argument("--chain-only", action="store_true", help="Only scan/manifest LIBERO-Gen Chain (skip Combination)")
    parser.add_argument("--benchmark", choices=["combination", "chain"])
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--num-shards-combo", type=int, default=4)
    parser.add_argument("--num-shards-chain", type=int, default=8)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    manifest_path = args.cache_dir / "episodes_manifest.json"
    if args.pre_flight_only or not manifest_path.is_file():
        manifest = build_unified_episodes_manifest(args.cache_dir, chain_only=args.chain_only)
        if args.pre_flight_only:
            return
    else:
        manifest = json.loads(manifest_path.read_text())

    if args.benchmark is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extract_shard(
            manifest=manifest,
            cache_dir=args.cache_dir,
            benchmark=args.benchmark,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            batch_size=args.batch_size,
            device=device,
        )

    if args.finalize:
        finalize_meta(args.cache_dir, args.num_shards_combo, args.num_shards_chain)

    if args.verify:
        verify_integrity(args.cache_dir)


if __name__ == "__main__":
    main()
