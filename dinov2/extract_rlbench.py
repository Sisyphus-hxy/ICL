#!/usr/bin/env python3
"""Offline Feature Extraction: Frozen DINOv2-with-Registers (4x4 Pooled Patches + CLS)
for RLBench PerAct 18-Task Dataset (train + val + test = 2,700 episodes, stride=1, FP16).

Why 224x224 -> 16x16 -> adaptive_avg_pool2d(4, 4) instead of direct 56x56 input:
  - DINOv2-with-Registers ViT-B/14 has patch_size=14; direct 4x4 patches would require
    resizing images to 56x56, losing fine visual detail and breaking pretrained scale/pos_embed.
  - Running at 224x224 (16x16=256 patches) and pooling on-the-fly in FP32 to (4, 4) matches
    `caches/dinov2_reg_b14_s4_p4x4_liberogen` while avoiding intermediate 16x16 disk storage.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.format import open_memmap
from PIL import Image
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = REPO_ROOT / "dinov2" / "model" / "dinov2-with-registers-base"
RLBENCH_ARCHIVE_ROOT = REPO_ROOT / "datasets" / "rlbench" / "peract" / "archives"
DEFAULT_CACHE_DIR = REPO_ROOT / "caches" / "dinov2_reg_b14_s1_p4x4_rlbench"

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
CAMERAS = ("front_rgb", "wrist_rgb")
SPLITS = ("train", "val", "test")


def atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def scan_rlbench_archives(stride: int = 1) -> Dict[str, Any]:
    """Scan all train/val/test RLBench PerAct zip archives and count frames per episode."""
    assert LOCAL_MODEL_DIR.is_dir(), f"Missing local DINOv2 model dir: {LOCAL_MODEL_DIR}"
    assert RLBENCH_ARCHIVE_ROOT.is_dir(), f"Missing RLBench archives dir: {RLBENCH_ARCHIVE_ROOT}"

    episodes: List[Dict[str, Any]] = []
    ep_id = 0
    total_raw_frames = 0
    total_sampled_frames = 0

    for split in SPLITS:
        zips = sorted((RLBENCH_ARCHIVE_ROOT / split).glob("*.zip"))
        assert len(zips) == 18, f"Expected 18 zips in {split}, got {len(zips)}"
        for zpath in zips:
            task = zpath.stem
            ep_front: Dict[int, int] = defaultdict(int)
            with zipfile.ZipFile(zpath, "r") as zf:
                for nm in zf.namelist():
                    parts = nm.split("/")
                    if (
                        len(parts) == 6
                        and parts[2] == "episodes"
                        and parts[4] == "front_rgb"
                        and parts[5].endswith(".png")
                    ):
                        ep_idx = int(parts[3][len("episode") :])
                        ep_front[ep_idx] += 1

            for ep_idx in sorted(ep_front.keys()):
                orig_T = int(ep_front[ep_idx])
                assert orig_T > 0, f"Empty episode {split}/{task}/episode{ep_idx}"
                sampled_indices = list(range(0, orig_T, stride))
                length = len(sampled_indices)
                episodes.append({
                    "ep_id": ep_id,
                    "benchmark": "rlbench",
                    "split": split,
                    "task": task,
                    "archive_ep_idx": int(ep_idx),
                    "zip_path": str(zpath),
                    "convention": "opencv",
                    "orig_T": orig_T,
                    "stride": int(stride),
                    "length": length,
                    "source_id": f"rlbench/{split}/{task}/ep_{ep_idx}",
                })
                ep_id += 1
                total_raw_frames += orig_T
                total_sampled_frames += length

    return {
        "dataset": "rlbench_peract_18_tasks",
        "backbone": "dinov2-with-registers-base",
        "cameras": list(CAMERAS),
        "input_size": INPUT_SIZE,
        "patch_size": PATCH_SIZE,
        "src_grid": [GRID_SRC, GRID_SRC],
        "dst_grid": [GRID_DST, GRID_DST],
        "pool_method": "avg",
        "hidden_dim": HIDDEN_DIM,
        "stride": int(stride),
        "num_episodes": len(episodes),
        "total_raw_frames": total_raw_frames,
        "total_sampled_frames": total_sampled_frames,
        "episodes": episodes,
    }


def load_dinov2_reg_model(device: torch.device) -> AutoModel:
    model = AutoModel.from_pretrained(str(LOCAL_MODEL_DIR), local_files_only=True)
    cfg = model.config
    assert cfg.model_type == "dinov2_with_registers"
    assert int(cfg.patch_size) == PATCH_SIZE
    assert int(cfg.hidden_size) == HIDDEN_DIM
    assert int(cfg.num_register_tokens) == EXPECTED_NUM_REGISTERS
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
    """OpenCV upright RGB uint8 (N, H, W, 3) -> bicubic antialias 224x224 -> ImageNet norm bf16."""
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
    """Encode (N, H, W, 3) -> (N, 16, 768) 4x4 pooled patches + (N, 768) CLS in float16."""
    n = imgs_nhwc.shape[0]
    patches_out = np.empty((n, NUM_PATCHES_DST, HIDDEN_DIM), dtype=np.float16)
    cls_out = np.empty((n, HIDDEN_DIM), dtype=np.float16)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = preprocess_uint8_nhwc(imgs_nhwc[start:end], device, mean_t, std_t)
        out = model(pixel_values=x).last_hidden_state
        assert out.shape == (end - start, EXPECTED_SEQ_LEN, HIDDEN_DIM)
        cls_tok = out[:, 0, :]
        patches_16 = out[:, EXPECTED_PREFIX_TOKENS:, :]  # (B, 256, 768)
        # Pool 16x16 -> 4x4 in FP32, matching pool_liberogen_patches.py
        grid = patches_16.reshape(end - start, GRID_SRC, GRID_SRC, HIDDEN_DIM).permute(0, 3, 1, 2).float()
        pooled = F.adaptive_avg_pool2d(grid, (GRID_DST, GRID_DST))
        patches_4x4 = pooled.permute(0, 2, 3, 1).reshape(end - start, NUM_PATCHES_DST, HIDDEN_DIM)

        patches_out[start:end] = patches_4x4.to(torch.float16).cpu().numpy()
        cls_out[start:end] = cls_tok.to(torch.float16).cpu().numpy()

    return patches_out, cls_out


def _decode_episodes_from_zip(args: Tuple[str, str, List[Dict[str, Any]]]) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    zip_path_str, task, ep_list = args
    results: List[Tuple[int, np.ndarray, np.ndarray]] = []
    with zipfile.ZipFile(zip_path_str, "r") as zf:
        for ep in ep_list:
            ep_idx = int(ep["archive_ep_idx"])
            orig_T = int(ep["orig_T"])
            stride = int(ep["stride"])
            indices = list(range(0, orig_T, stride))
            T_sub = len(indices)
            prefix = f"{task}/all_variations/episodes/episode{ep_idx}/"
            front_rgb = np.empty((T_sub, 128, 128, 3), dtype=np.uint8)
            wrist_rgb = np.empty((T_sub, 128, 128, 3), dtype=np.uint8)
            for out_i, t in enumerate(indices):
                with zf.open(f"{prefix}front_rgb/{t}.png") as s:
                    front_rgb[out_i] = np.asarray(Image.open(s), dtype=np.uint8)
                with zf.open(f"{prefix}wrist_rgb/{t}.png") as s:
                    wrist_rgb[out_i] = np.asarray(Image.open(s), dtype=np.uint8)
            results.append((int(ep["ep_id"]), front_rgb, wrist_rgb))
    return results


def extract_shard(
    manifest: Dict[str, Any],
    cache_dir: Path,
    shard_id: int,
    num_shards: int,
    batch_size: int,
    decode_workers: int,
    device: torch.device,
) -> None:
    shards_dir = cache_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"rlbench_shard_{shard_id:02d}_of_{num_shards:02d}"
    patches_rel = f"shards/{prefix}_patches.npy"
    cls_rel = f"shards/{prefix}_cls.npy"
    patches_path = cache_dir / patches_rel
    cls_path = cache_dir / cls_rel
    meta_path = shards_dir / f"{prefix}_meta.json"

    if meta_path.is_file() and patches_path.is_file() and cls_path.is_file():
        print(f"[Shard {shard_id}/{num_shards}] Already completed, skipping.", flush=True)
        return

    my_eps = [ep for i, ep in enumerate(manifest["episodes"]) if i % num_shards == shard_id]
    total_frames = sum(int(ep["length"]) for ep in my_eps)
    print(
        f"[Shard {shard_id}/{num_shards}] Episodes={len(my_eps)}, Frames={total_frames:,}, Device={device}",
        flush=True,
    )

    tmp_patches = patches_path.with_name(f".{patches_path.name}.tmp")
    tmp_cls = cls_path.with_name(f".{cls_path.name}.tmp")
    patches_mm = open_memmap(tmp_patches, mode="w+", dtype=np.float16, shape=(total_frames, 2, NUM_PATCHES_DST, HIDDEN_DIM))
    cls_mm = open_memmap(tmp_cls, mode="w+", dtype=np.float16, shape=(total_frames, 2, HIDDEN_DIM))

    model = load_dinov2_reg_model(device)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    # Group episodes by zip_path for efficient sequential zip reading
    by_zip: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for ep in my_eps:
        by_zip[(ep["zip_path"], ep["task"])].append(ep)

    ep_records: List[Dict[str, Any]] = []
    cursor = 0
    t0 = time.monotonic()

    zip_items = sorted(by_zip.items(), key=lambda kv: kv[0][0])
    # Decode in parallel across zips
    jobs = [(zp, task, eps) for (zp, task), eps in zip_items]
    with ProcessPoolExecutor(max_workers=min(decode_workers, max(1, len(jobs)))) as pool:
        for zi, decoded_list in enumerate(pool.map(_decode_episodes_from_zip, jobs)):
            ep_map = {int(ep["ep_id"]): ep for ep in jobs[zi][2]}
            for ep_id, front_rgb, wrist_rgb in decoded_list:
                ep = ep_map[ep_id]
                L = int(ep["length"])
                f_p, f_c = encode_frames_4x4(model, front_rgb, device, mean_t, std_t, batch_size)
                w_p, w_c = encode_frames_4x4(model, wrist_rgb, device, mean_t, std_t, batch_size)

                patches_mm[cursor : cursor + L, 0] = f_p
                patches_mm[cursor : cursor + L, 1] = w_p
                cls_mm[cursor : cursor + L, 0] = f_c
                cls_mm[cursor : cursor + L, 1] = w_c

                ep_records.append({
                    "ep_id": ep_id,
                    "split": ep["split"],
                    "task": ep["task"],
                    "archive_ep_idx": ep["archive_ep_idx"],
                    "orig_T": ep["orig_T"],
                    "length": L,
                    "shard_offset": cursor,
                })
                cursor += L

            elapsed = time.monotonic() - t0
            fps = cursor / max(elapsed, 1e-6)
            print(
                f"[Shard {shard_id}/{num_shards}] Zip {zi + 1}/{len(jobs)} | "
                f"{cursor:,}/{total_frames:,} frames ({100.0 * cursor / total_frames:.1f}%) | "
                f"{fps:.1f} f/s | {elapsed:.1f}s",
                flush=True,
            )

    assert cursor == total_frames, f"Frame count mismatch: {cursor} != {total_frames}"
    patches_mm.flush()
    cls_mm.flush()
    del patches_mm, cls_mm

    tmp_patches.replace(patches_path)
    tmp_cls.replace(cls_path)

    shard_meta = {
        "shard_id": shard_id,
        "num_shards": num_shards,
        "num_episodes": len(ep_records),
        "sampled_frames": total_frames,
        "patches_file": patches_rel,
        "cls_file": cls_rel,
        "patches_shape": [total_frames, 2, NUM_PATCHES_DST, HIDDEN_DIM],
        "cls_shape": [total_frames, 2, HIDDEN_DIM],
        "dtype": "float16",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "episodes": ep_records,
    }
    atomic_write_json(shard_meta, meta_path)
    print(f"[Shard {shard_id}/{num_shards}] Done in {shard_meta['elapsed_sec']}s.", flush=True)


def finalize_and_verify(cache_dir: Path, num_shards: int, verify_episodes: int = 12) -> None:
    manifest_path = cache_dir / "episodes_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    shards_dir = cache_dir / "shards"

    ep_lookup = {int(ep["ep_id"]): ep for ep in manifest["episodes"]}
    total_patches_bytes = 0
    total_cls_bytes = 0
    total_frames_check = 0
    shard_summaries = []

    for sid in range(num_shards):
        prefix = f"rlbench_shard_{sid:02d}_of_{num_shards:02d}"
        meta_p = shards_dir / f"{prefix}_meta.json"
        assert meta_p.is_file(), f"Missing shard meta: {meta_p}"
        sm = json.loads(meta_p.read_text())
        pp = cache_dir / sm["patches_file"]
        cp = cache_dir / sm["cls_file"]
        assert pp.is_file() and cp.is_file(), f"Missing shard arrays for shard {sid}"
        total_patches_bytes += pp.stat().st_size
        total_cls_bytes += cp.stat().st_size
        total_frames_check += int(sm["sampled_frames"])
        shard_summaries.append({
            "shard_id": sid,
            "num_episodes": sm["num_episodes"],
            "sampled_frames": sm["sampled_frames"],
            "patches_file": sm["patches_file"],
            "cls_file": sm["cls_file"],
        })
        for rec in sm["episodes"]:
            ep = ep_lookup[int(rec["ep_id"])]
            ep["shard_id"] = sid
            ep["patches_file"] = sm["patches_file"]
            ep["cls_file"] = sm["cls_file"]
            ep["shard_offset"] = int(rec["shard_offset"])

    assert total_frames_check == int(manifest["total_sampled_frames"]), (
        f"Total frames mismatch: {total_frames_check} != {manifest['total_sampled_frames']}"
    )
    atomic_write_json(manifest, manifest_path)

    meta = {
        "dataset": manifest["dataset"],
        "backbone": manifest["backbone"],
        "cameras": manifest["cameras"],
        "input_size": INPUT_SIZE,
        "patch_size": PATCH_SIZE,
        "src_grid": [GRID_SRC, GRID_SRC],
        "dst_grid": [GRID_DST, GRID_DST],
        "pool_method": "avg",
        "hidden_dim": HIDDEN_DIM,
        "stride": manifest["stride"],
        "num_episodes": manifest["num_episodes"],
        "total_raw_frames": manifest["total_raw_frames"],
        "total_sampled_frames": manifest["total_sampled_frames"],
        "num_shards": num_shards,
        "patches_disk_gb": round(total_patches_bytes / (1024**3), 3),
        "cls_disk_gb": round(total_cls_bytes / (1024**3), 3),
        "total_disk_gb": round((total_patches_bytes + total_cls_bytes) / (1024**3), 3),
        "shards": shard_summaries,
    }
    atomic_write_json(meta, cache_dir / "meta.json")

    # Verification: check random episodes across shards
    rng = np.random.default_rng(42)
    sample_sids = rng.integers(0, num_shards, size=verify_episodes)
    frames_checked = 0
    min_patch_var = float("inf")
    min_time_var = float("inf")
    max_view_cos = -1.0

    for sid in range(num_shards):
        prefix = f"rlbench_shard_{sid:02d}_of_{num_shards:02d}"
        sm = json.loads((shards_dir / f"{prefix}_meta.json").read_text())
        p_mm = np.load(cache_dir / sm["patches_file"], mmap_mode="r")
        c_mm = np.load(cache_dir / sm["cls_file"], mmap_mode="r")
        assert p_mm.shape == tuple(sm["patches_shape"])
        assert c_mm.shape == tuple(sm["cls_shape"])

        eps_in_shard = sm["episodes"]
        pick_n = max(1, verify_episodes // num_shards)
        chosen = rng.choice(len(eps_in_shard), size=min(pick_n, len(eps_in_shard)), replace=False)
        for idx in chosen:
            rec = eps_in_shard[int(idx)]
            s = int(rec["shard_offset"])
            L = int(rec["length"])
            p_ep = np.asarray(p_mm[s : s + L], dtype=np.float32)
            c_ep = np.asarray(c_mm[s : s + L], dtype=np.float32)
            assert np.isfinite(p_ep).all(), f"Non-finite patches in ep {rec['ep_id']}"
            assert np.isfinite(c_ep).all(), f"Non-finite cls in ep {rec['ep_id']}"
            min_patch_var = min(min_patch_var, float(p_ep.var(axis=2).mean()))
            if L > 1:
                min_time_var = min(min_time_var, float(p_ep.var(axis=0).mean()))
            v0 = c_ep[:, 0] / (np.linalg.norm(c_ep[:, 0], axis=-1, keepdims=True) + 1e-8)
            v1 = c_ep[:, 1] / (np.linalg.norm(c_ep[:, 1], axis=-1, keepdims=True) + 1e-8)
            max_view_cos = max(max_view_cos, float((v0 * v1).sum(axis=-1).mean()))
            frames_checked += L

    report = {
        "status": "PASS",
        "cache_dir": str(cache_dir),
        "shards_verified": num_shards,
        "frames_verified": frames_checked,
        "min_patch_var": round(min_patch_var, 6),
        "min_time_var": round(min_time_var, 6),
        "max_view_cos": round(max_view_cos, 6),
        "summary": meta,
    }
    atomic_write_json(report, cache_dir / "verification_report.json")
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--pre-flight-only", action="store_true")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--decode-workers", type=int, default=4)
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.cache_dir / "episodes_manifest.json"

    if args.pre_flight_only:
        manifest = scan_rlbench_archives(stride=args.stride)
        atomic_write_json(manifest, manifest_path)
        est_bytes = manifest["total_sampled_frames"] * 2 * (NUM_PATCHES_DST + 1) * HIDDEN_DIM * 2
        print(
            f"[Pre-Flight] Episodes={manifest['num_episodes']}, "
            f"RawFrames={manifest['total_raw_frames']:,}, "
            f"SampledFrames={manifest['total_sampled_frames']:,} (stride={args.stride}), "
            f"EstDisk={est_bytes / (1024**3):.2f} GB"
        )
        return

    if args.finalize:
        finalize_and_verify(args.cache_dir, args.num_shards)
        return

    assert manifest_path.is_file(), f"Run --pre-flight-only first: missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extract_shard(
        manifest=manifest,
        cache_dir=args.cache_dir,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        batch_size=args.batch_size,
        decode_workers=args.decode_workers,
        device=device,
    )


if __name__ == "__main__":
    main()
