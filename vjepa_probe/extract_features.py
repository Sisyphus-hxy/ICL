"""Frozen V-JEPA 2.1 ViT-B feature extraction -> per-episode npz cache.

For each episode video we save, at tubelet (2-frame) granularity:
  pooled : (n_tub, 768)   f16  spatial mean of the 24x24 patch grid
  patch  : (n_tub, 36,768) f16  6x6 avg-pooled spatial grid (localized matching)
  px     : (n_tub, 768)   f16  pixel baseline: mid-frame resized to 16x16 RGB
  eef    : (T,3)          f32  end-effector position (pseudo-GT / oracle)
  phase  : (n_tub,)       i8   semantic phase id if a trajectory csv exists
  init_obj_xyz / init_obj_names : initial object positions (layout distance)

Clips are non-overlapping <=64-frame windows (fpc64, RoPE handles shorter
tails). The encoder is fully frozen; the only compute is a forward pass.

Usage:
  CUDA_VISIBLE_DEVICES=6 python extract_features.py --episodes-per-task 24
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import data_lib
import vjepa_common as vc

CLIP_FRAMES = 64  # fpc64
PATCH_GRID = 6    # 24x24 -> 6x6 avg pool


def pixel_desc(frames: np.ndarray) -> np.ndarray:
    """(n_tub, 768) f16: tubelet mid-frame resized to 16x16 RGB."""
    mid = frames[::2] if frames.shape[0] % 2 == 0 else frames[:-1:2]
    small = np.stack([cv2.resize(f, (16, 16), interpolation=cv2.INTER_AREA)
                      for f in mid])
    return (small.reshape(len(mid), -1).astype(np.float32) / 255.0).astype(np.float16)


@torch.no_grad()
def encode_video(enc, frames: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
    """frames (T,H,W,3) u8 -> pooled (n_tub,768), patch (n_tub,36,768)."""
    T = frames.shape[0] - frames.shape[0] % 2
    pooled, patch = [], []
    for s in range(0, T, CLIP_FRAMES):
        clip = frames[s : s + CLIP_FRAMES]
        x = vc.preprocess_batch(clip, device)                       # 1,3,t,H,W
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = enc(x)                                            # 1, N, 768
        n_tub = clip.shape[0] // vc.TUBELET
        hp = wp = vc.IMG_SIZE // vc.PATCH
        tok = out.float().reshape(n_tub, hp, wp, vc.EMBED)          # t,h,w,d
        pooled.append(tok.mean(dim=(1, 2)).cpu().numpy().astype(np.float16))
        g = torch.nn.functional.avg_pool2d(
            tok.permute(0, 3, 1, 2), kernel_size=hp // PATCH_GRID)  # t,d,g,g
        patch.append(g.flatten(2).permute(0, 2, 1).cpu().numpy().astype(np.float16))
        del x, out, tok
    return np.concatenate(pooled), np.concatenate(patch)


def feature_path(out_root: pathlib.Path, name: str) -> pathlib.Path:
    return out_root / f"{name}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="vjepa_probe/outputs/features")
    ap.add_argument("--episodes-per-task", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_root = pathlib.Path(args.out)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    episodes = data_lib.scan_episodes(args.episodes_per_task)
    if args.limit:
        episodes = episodes[: args.limit]
    idx = data_lib.scan_to_csv(episodes, out_root / "index.csv")
    print(f"[scan] {len(episodes)} episodes "
          f"({idx.group.value_counts().to_dict()})", flush=True)

    enc = vc.load_encoder(device)
    rows = []
    t0 = time.time()
    for i, ep in enumerate(episodes):
        fp = feature_path(out_root, ep.name)
        if fp.exists():
            meta = json.loads(np.load(fp)["meta"].item())
            rows.append(meta)
            continue
        fp.parent.mkdir(parents=True, exist_ok=True)
        frames = data_lib.load_frames(ep)
        T = frames.shape[0] - frames.shape[0] % 2
        frames = frames[:T]
        pooled, patch = encode_video(enc, frames, device)
        n_tub = pooled.shape[0]

        eef = data_lib.load_eef(ep)
        ph = data_lib.load_phases(ep, n_tub)
        obj = data_lib.load_init_objects(ep)

        meta = ep.to_row() | {
            "n_frames": int(T), "n_tub": int(n_tub),
            "objects": sorted(obj.keys()),
        }
        np.savez_compressed(
            fp,
            pooled=pooled, patch=patch, px=pixel_desc(frames),
            eef=np.zeros((0, 3), np.float32) if eef is None else eef[:T],
            phase=np.full(n_tub, -1, np.int8) if ph is None else ph.astype(np.int8),
            init_obj_xyz=np.stack(list(obj.values())) if obj else np.zeros((0, 3)),
            meta=json.dumps(meta),
        )
        rows.append(meta)
        if (i + 1) % 10 == 0 or i == len(episodes) - 1:
            dt = time.time() - t0
            print(f"[enc] {i+1}/{len(episodes)}  {dt:.0f}s  last={ep.name} "
                  f"T={T} tub={n_tub}", flush=True)

    pd.DataFrame(rows).to_csv(out_root / "features_index.csv", index=False)
    print(f"[done] {len(rows)} feature files under {out_root}")


if __name__ == "__main__":
    main()
