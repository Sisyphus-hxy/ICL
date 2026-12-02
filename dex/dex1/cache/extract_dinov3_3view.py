#!/usr/bin/env python3
"""Extract synchronized 3-view frozen DINOv3 ViT-B/16 global + 4x4 spatial features.

Supports multi-worker parallel sharded execution on the SAME GPU (e.g. 4 workers on GPU 2)
using ProcessPoolExecutor for GIL-free H.264 decoding into disjoint episode slices of the
shared memmap `.npy` arrays.

STRICTLY PURE-RGB: Reads ONLY the 3 synchronized MP4 videos (`front`, `wrist_left`,
`wrist_right`) at stride=3 (10 Hz). NEVER reads parquet states, actions, or task labels!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import cv2
import numpy as np
import torch
from numpy.lib.format import open_memmap

REPO_ROOT = Path("/data2/huangxiangyun/project/icl")
sys.path.insert(0, str(REPO_ROOT))
from dinov3.vision import DINOv3VisualEncoder

HANDSON_ROOT = REPO_ROOT / "datasets/dexterous/handson"
AUDIT_DIR = REPO_ROOT / "dex/dex1/audit"
VISUAL_CACHE_DIR = REPO_ROOT / "dex/dex1/cache/visual"

VIEWS = ("front", "wrist_left", "wrist_right")
SPLIT_TO_ID = {"train": 0, "val": 1, "test_id": 2, "test_unseen": 3}
STRIDE = 3
IMG_SIZE = 224  # Exact official DINOv3 ViT-B/16 input size


def decode_episode_3view_224(ep: Dict[str, Any]) -> Tuple[int, np.ndarray]:
    """Decode all 3 synchronized views at stride=3, resized to 224x224 uint8 RGB."""
    dex_id = int(ep["dex1_ep_id"])
    n_raw = int(ep["frames"])
    n_sub = (n_raw + STRIDE - 1) // STRIDE
    out = np.empty((n_sub, 3, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    for v_idx, cam in enumerate(VIEWS):
        vpath = HANDSON_ROOT / ep["video_paths"][cam]
        k_out = 0
        with av.open(str(vpath)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            stream.thread_count = 1
            for f_i, frame in enumerate(container.decode(stream)):
                if f_i % STRIDE == 0:
                    img = frame.to_ndarray(format="rgb24")
                    out[k_out, v_idx] = cv2.resize(
                        img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR
                    )
                    k_out += 1
        if k_out != n_sub:
            raise RuntimeError(
                f"Decoded frame count mismatch ep={ep['episode_index']} cam={cam}: {k_out} != {n_sub}"
            )
    return dex_id, out


@torch.inference_mode()
def extract_dinov3_batch(
    encoder: DINOv3VisualEncoder,
    imgs_nhwc: np.ndarray,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    batch_size: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    N = imgs_nhwc.shape[0]
    dev = encoder.device
    cls_out = np.empty((N, 768), dtype=np.float16)
    sp_out = np.empty((N, 16, 768), dtype=np.float16)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        x = torch.from_numpy(imgs_nhwc[s:e]).to(device=dev, non_blocking=True)
        x = x.permute(0, 3, 1, 2).to(dtype=torch.float32).mul_(1.0 / 255.0)
        x = (x - mean_t) / std_t
        g, sp = encoder.forward_pixel_values(x, autocast_dtype=torch.bfloat16)
        cls_out[s:e] = g.to(dtype=torch.float16).cpu().numpy()
        sp_out[s:e] = sp.to(dtype=torch.float16).cpu().numpy()

    return cls_out, sp_out


def finalize_cache(episodes: List[Dict[str, Any]], num_shards: int) -> None:
    n_eps = len(episodes)
    offsets = np.load(VISUAL_CACHE_DIR / "ep_offsets.npy")
    total_frames = int(offsets[-1])
    done_path = VISUAL_CACHE_DIR / "episode_done.npy"
    done = np.load(done_path) if done_path.is_file() else np.zeros(n_eps, dtype=bool)
    for k in range(num_shards):
        sp = VISUAL_CACHE_DIR / f"episode_done_shard{k}.npy"
        if sp.is_file():
            done = done | np.load(sp)
    np.save(done_path, done)
    print(f"[DINOv3-Finalize] Completed episodes: {int(done.sum())}/{n_eps}", flush=True)
    assert bool(done.all()), f"Incomplete extraction: {int(done.sum())}/{n_eps}"

    cls_mm = open_memmap(VISUAL_CACHE_DIR / "cls_feats.npy", mode="r")
    sp_mm = open_memmap(VISUAL_CACHE_DIR / "spatial_feats.npy", mode="r")
    # Fast contiguous block sampling across the entire file (avoids 20k random seeks!)
    cls_norms = []
    for st in np.linspace(0, max(total_frames - 500, 0), 20, dtype=np.int64):
        en = min(int(st) + 500, total_frames)
        c_blk = np.asarray(cls_mm[st:en])
        s_blk = np.asarray(sp_mm[st:en])
        assert np.isfinite(c_blk).all(), f"NaN/Inf in cls_feats at {st}:{en}!"
        assert np.isfinite(s_blk).all(), f"NaN/Inf in spatial_feats at {st}:{en}!"
        cls_norms.append(np.linalg.norm(c_blk.astype(np.float32), axis=-1))
    cls_norm = np.concatenate(cls_norms, axis=0)
    assert float(cls_norm.min()) > 0.1, f"Suspicious zero feature vector! min_norm={cls_norm.min()}"

    meta = {
        "backbone_id": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "views": list(VIEWS),
        "stride": STRIDE,
        "effective_fps": 30 // STRIDE,
        "input_size": IMG_SIZE,
        "spatial_pool_grid": [4, 4],
        "num_episodes": n_eps,
        "total_frames": total_frames,
        "cls_shape": [total_frames, 3, 768],
        "spatial_shape": [total_frames, 3, 16, 768],
        "dtype": "float16",
        "pure_rgb_only": True,
        "contains_actions_or_labels": False,
        "spot_check_min_cls_norm": round(float(cls_norm.min()), 4),
        "spot_check_mean_cls_norm": round(float(cls_norm.mean()), 4),
    }
    (VISUAL_CACHE_DIR / "visual_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[DINOv3-Finalize] VERIFIED 100% COMPLETE & FINITE! Saved visual_meta.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--decode-workers", type=int, default=8)
    parser.add_argument("--group-eps", type=int, default=24)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--finalize", action="store_true", default=False)
    args = parser.parse_args()

    t0 = time.monotonic()
    VISUAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    episodes = json.loads((AUDIT_DIR / "dex1_episodes.json").read_text())

    if args.finalize:
        finalize_cache(episodes, args.num_shards)
        return

    n_eps = len(episodes)
    lengths = np.array([(int(e["frames"]) + STRIDE - 1) // STRIDE for e in episodes], dtype=np.int32)
    offsets = np.zeros(n_eps + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)
    splits = np.array([SPLIT_TO_ID[e["dex1_split"]] for e in episodes], dtype=np.int8)
    total_frames = int(offsets[-1])

    cls_path = VISUAL_CACHE_DIR / "cls_feats.npy"
    sp_path = VISUAL_CACHE_DIR / "spatial_feats.npy"
    base_done_path = VISUAL_CACHE_DIR / "episode_done.npy"
    shard_done_path = VISUAL_CACHE_DIR / f"episode_done_shard{args.shard_id}.npy"

    assert cls_path.is_file() and sp_path.is_file(), "Pre-allocated memmaps expected!"
    cls_mm = open_memmap(cls_path, mode="r+")
    sp_mm = open_memmap(sp_path, mode="r+")
    assert cls_mm.shape == (total_frames, 3, 768)
    assert sp_mm.shape == (total_frames, 3, 16, 768)

    done = np.load(base_done_path) if base_done_path.is_file() else np.zeros(n_eps, dtype=bool)
    if shard_done_path.is_file():
        done = done | np.load(shard_done_path)
    shard_done = done.copy()

    pending = [
        ep
        for ep in episodes
        if (not done[int(ep["dex1_ep_id"])])
        and (int(ep["dex1_ep_id"]) % args.num_shards == args.shard_id)
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected CUDA GPU!"
    encoder = DINOv3VisualEncoder(local_files_only=True).to(device).eval()
    mean_t = torch.tensor(encoder.processor.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(encoder.processor.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    print(
        f"[Shard {args.shard_id}/{args.num_shards}] GPU={torch.cuda.get_device_name(0)} | "
        f"pending={len(pending)} eps | workers={args.decode_workers}",
        flush=True,
    )

    frames_processed = 0
    eps_processed = 0
    t_loop = time.monotonic()

    with ProcessPoolExecutor(max_workers=args.decode_workers) as ex:
        for g_start in range(0, len(pending), args.group_eps):
            grp = pending[g_start : g_start + args.group_eps]
            decoded = list(ex.map(decode_episode_3view_224, grp))

            ep_ids = [d[0] for d in decoded]
            ep_lens = [d[1].shape[0] for d in decoded]
            imgs_cat = np.concatenate([d[1].reshape(-1, IMG_SIZE, IMG_SIZE, 3) for d in decoded], axis=0)

            cls_cat, sp_cat = extract_dinov3_batch(
                encoder, imgs_cat, mean_t, std_t, batch_size=args.batch_size
            )

            cursor = 0
            for dex_id, t_len in zip(ep_ids, ep_lens):
                n_img = t_len * 3
                s = int(offsets[dex_id])
                e = int(offsets[dex_id + 1])
                cls_mm[s:e] = cls_cat[cursor : cursor + n_img].reshape(t_len, 3, 768)
                sp_mm[s:e] = sp_cat[cursor : cursor + n_img].reshape(t_len, 3, 16, 768)
                shard_done[dex_id] = True
                cursor += n_img
                frames_processed += t_len
                eps_processed += 1

            if eps_processed % (args.group_eps * 4) == 0 or (g_start + args.group_eps >= len(pending)):
                cls_mm.flush()
                sp_mm.flush()
                np.save(shard_done_path, shard_done)
                dt = max(time.monotonic() - t_loop, 1e-3)
                ips = (frames_processed * 3) / dt
                rem = len(pending) - eps_processed
                eta_s = (rem / max(eps_processed, 1)) * dt
                print(
                    f"[Shard {args.shard_id}] {eps_processed:4d}/{len(pending)} eps | "
                    f"{ips:,.0f} img/s | elapsed={dt:.1f}s | ETA={eta_s/60:.1f}m",
                    flush=True,
                )

    cls_mm.flush()
    sp_mm.flush()
    np.save(shard_done_path, shard_done)
    print(
        f"[Shard {args.shard_id}] DONE {eps_processed} eps in {(time.monotonic()-t0)/60:.2f}m!",
        flush=True,
    )


if __name__ == "__main__":
    main()
