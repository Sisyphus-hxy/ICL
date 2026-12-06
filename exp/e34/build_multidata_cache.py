"""E34 Phase B Step 1: Unlabeled Multi-Dataset Video Cache Builder (RGB-Only, ZERO Actions).

Builds strictly Train-only unlabeled video caches needed for 3-dataset E33-B (`B_mean`) pretraining:
  1. LIBERO Goal Chain: REUSES existing `e9/outputs/dense_clip_cache` + `e16/outputs/motion_cache`
     (13,995 train episodes, 3,266,802 frames). Zero duplication.
  2. LIBERO Spatial Combination: REUSES existing `e30/outputs/cache/combination/frame_features.npy`
     and extracts 100% unlabeled 2D optical flow `motion_features.npy` (64D/cam, fp16) across
     the 6,090 unique train (+670 val) episodes -> `exp/e34/outputs/cache/combination_motion/`.
     `motion_mean.npy` / `motion_std.npy` are computed strictly on `fold == "train"`.
  3. RLBench-18 PerAct (ALL 1,800 official train episodes = 18 tasks x 100 eps, 375,567 frames):
     Extracts exact BPP frozen CLIP (`BPPVisualEncoder`, `front_rgb + wrist_rgb`, `convention="opencv"`)
     and 2D optical flow (`GPUPyramidalFlowExtractor`, `convention="opencv"`) strictly from
     `datasets/rlbench/peract/archives/train/*.zip` (ZERO val/test, ZERO depth, ZERO actions!)
     -> `exp/e34/outputs/cache/rlbench_train1800/`.
  4. Shared 3-dataset Linear Cross-View CCA (`cv_geo_cca_multi.pt`):
     Closed-form SVD-CCA fitted strictly on balanced unlabeled train dual-camera optical flow
     across all 3 datasets (20,000 clips/dataset = 60,000 unlabeled clips, ZERO actions).
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
from PIL import Image

from e5.train import atomic_torch_save, atomic_write_json
from e5.vision import BPPVisualEncoder
from e16.extract_video_motion import GPUPyramidalFlowExtractor
from e16.video_relations import VideoMotionLocalBank
from e18.geometry_relations import LinearCVCCAEncoder, extract_per_camera_motion_clips

from . import (
    E5_CACHE_DIR,
    E9_DENSE_CACHE_DIR,
    E16_MOTION_CACHE_DIR,
    E18_CV_GEO_CCA_CKPT,
    E30_COMBO_CACHE_DIR,
    E34_CACHE_DIR,
    LOCAL_WINDOW_LEN,
    RLBENCH_ARCHIVE_ROOT,
    ensure_dirs,
)

COMBO_MOTION_DIR = E34_CACHE_DIR / "combination_motion"
RLBENCH_TRAIN1800_DIR = E34_CACHE_DIR / "rlbench_train1800"
CV_GEO_CCA_MULTI_CKPT = E34_CACHE_DIR / "cv_geo_cca_multi.pt"


def _extract_combo_motion_shard(shard_idx: int, num_shards: int, batch_size: int = 512) -> None:
    shard_dir = COMBO_MOTION_DIR / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_npy = shard_dir / f"shard_{shard_idx}_motion.npy"
    out_meta = shard_dir / f"shard_{shard_idx}_meta.json"
    if out_npy.is_file() and out_meta.is_file():
        print(f"[E34 ComboMotion] Shard {shard_idx}/{num_shards} exists, skipping.", flush=True)
        return

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    # Group by h5_path so each HDF5 is opened once; include only train & val (never test!)
    by_h5: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in eps:
        if row["fold"] in ("train", "val"):
            by_h5[row["h5_path"]].append(row)
    h5_keys = sorted(by_h5.keys())
    my_h5s = [p for i, p in enumerate(h5_keys) if i % num_shards == shard_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow_ext = GPUPyramidalFlowExtractor(device)
    t0 = time.monotonic()

    mots_l: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []
    total_f = 0

    for idx_h, h5p in enumerate(my_h5s):
        rows = sorted(by_h5[h5p], key=lambda r: int(r["ep_idx"]))
        with h5py.File(h5p, "r") as f:
            dg = f["data"]
            conv = str(dg.attrs.get("macros_image_convention", "opengl"))
            for row in rows:
                ep = dg[row["demo_key"]]
                av = np.ascontiguousarray(ep["obs"]["agentview_rgb"][:])
                eh = np.ascontiguousarray(ep["obs"]["eye_in_hand_rgb"][:])
                T = len(av)
                assert T == int(row["frames"]), f"Frame count mismatch for {row['id']}: {T} vs {row['frames']}"
                av1 = np.concatenate([av[1:], av[-1:]], axis=0)
                eh1 = np.concatenate([eh[1:], eh[-1:]], axis=0)
                mf = np.empty((T, 2, 64), dtype=np.float16)
                for s in range(0, T, batch_size):
                    e = min(s + batch_size, T)
                    mf[s:e, 0] = flow_ext.extract_pair_descriptors(av[s:e], av1[s:e], convention=conv)
                    mf[s:e, 1] = flow_ext.extract_pair_descriptors(eh[s:e], eh1[s:e], convention=conv)
                mots_l.append(mf)
                meta_rows.append({"ep_idx": int(row["ep_idx"]), "offset": int(row["offset"]), "frames": int(T), "fold": row["fold"]})
                total_f += T
        if (idx_h + 1) % 20 == 0 or (idx_h + 1) == len(my_h5s):
            print(
                f"[E34 ComboMotion s{shard_idx}] {idx_h+1}/{len(my_h5s)} files | "
                f"{len(meta_rows)} eps | {total_f:,} frames | {time.monotonic()-t0:.1f}s",
                flush=True,
            )

    np.save(out_npy, np.concatenate(mots_l, axis=0))
    atomic_write_json(meta_rows, out_meta)
    print(f"[E34 ComboMotion s{shard_idx}] DONE in {time.monotonic()-t0:.1f}s", flush=True)


def merge_combo_motion(num_shards: int) -> Path:
    COMBO_MOTION_DIR.mkdir(parents=True, exist_ok=True)
    if (COMBO_MOTION_DIR / "motion_features.npy").is_file() and (COMBO_MOTION_DIR / "motion_mean.npy").is_file():
        print(f"[E34 ComboMotion] Merged cache already exists at {COMBO_MOTION_DIR}", flush=True)
        return COMBO_MOTION_DIR

    eps = json.loads((E30_COMBO_CACHE_DIR / "episodes.json").read_text())
    frame_offsets = np.load(E30_COMBO_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)
    total_frames = int(frame_offsets[-1])
    full_mot = np.zeros((total_frames, 2, 64), dtype=np.float16)

    shard_dir = COMBO_MOTION_DIR / "shards"
    train_sum = np.zeros((2, 64), dtype=np.float64)
    train_sq = np.zeros((2, 64), dtype=np.float64)
    train_n = 0
    seen_eps = 0

    for si in range(num_shards):
        m_arr = np.load(shard_dir / f"shard_{si}_motion.npy", allow_pickle=False)
        rows = json.loads((shard_dir / f"shard_{si}_meta.json").read_text())
        cur = 0
        for r in rows:
            T = int(r["frames"])
            off = int(r["offset"])
            sl = m_arr[cur : cur + T]
            full_mot[off : off + T] = sl
            if r["fold"] == "train":
                slf = sl.astype(np.float64)
                train_sum += slf.sum(axis=0)
                train_sq += (slf * slf).sum(axis=0)
                train_n += T
            cur += T
            seen_eps += 1
        assert cur == len(m_arr)

    expected_tv = sum(1 for e in eps if e["fold"] in ("train", "val"))
    assert seen_eps == expected_tv, f"Expected {expected_tv} train+val eps, got {seen_eps}"
    mean = (train_sum / max(train_n, 1)).astype(np.float32)
    var = np.maximum(train_sq / max(train_n, 1) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32).clip(min=1e-3)

    np.save(COMBO_MOTION_DIR / "motion_features.npy", full_mot)
    np.save(COMBO_MOTION_DIR / "motion_mean.npy", mean)
    np.save(COMBO_MOTION_DIR / "motion_std.npy", std)
    atomic_write_json(
        {
            "total_frames_aligned": total_frames,
            "train_val_episodes_extracted": seen_eps,
            "train_frames_for_stats": train_n,
            "test_frames_left_zero": total_frames - sum(int(e["frames"]) for e in eps if e["fold"] in ("train", "val")),
        },
        COMBO_MOTION_DIR / "meta.json",
    )
    for p in shard_dir.glob("shard_*"):
        p.unlink(missing_ok=True)
    print(f"[E34 ComboMotion] Merged -> {COMBO_MOTION_DIR} ({seen_eps} train+val eps, train_n={train_n:,})", flush=True)
    return COMBO_MOTION_DIR


def _decode_rlbench_train_episodes_batch(args_tuple: Tuple[Path, str, List[int]]) -> List[Dict[str, Any]]:
    """Decode a batch of RGB-only episodes from one RLBench train task ZIP (no depth, no actions)."""
    zip_path, task, ep_indices = args_tuple
    out: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Pre-index frame counts per episode from namelist
        ep_front: Dict[int, int] = defaultdict(int)
        for nm in zf.namelist():
            parts = nm.split("/")
            if len(parts) == 6 and parts[2] == "episodes" and parts[4] == "front_rgb" and parts[5].endswith(".png"):
                ep_front[int(parts[3][len("episode"):])] += 1

        for ep_idx in ep_indices:
            T = ep_front[ep_idx]
            assert T > 0, f"Empty episode {task}/episode{ep_idx}"
            prefix = f"{task}/all_variations/episodes/episode{ep_idx}/"
            front_rgb = np.empty((T, 128, 128, 3), dtype=np.uint8)
            wrist_rgb = np.empty((T, 128, 128, 3), dtype=np.uint8)
            for t in range(T):
                with zf.open(f"{prefix}front_rgb/{t}.png") as s:
                    front_rgb[t] = np.asarray(Image.open(s), dtype=np.uint8)
                with zf.open(f"{prefix}wrist_rgb/{t}.png") as s:
                    wrist_rgb[t] = np.asarray(Image.open(s), dtype=np.uint8)
            out.append({
                "task": task,
                "archive_ep_idx": int(ep_idx),
                "frames": int(T),
                "front_rgb": front_rgb,
                "wrist_rgb": wrist_rgb,
            })
    return out


@torch.inference_mode()
def _extract_rlbench_train1800_shard(shard_idx: int, num_shards: int, batch_size: int = 512, decode_workers: int = 6) -> None:
    shard_dir = RLBENCH_TRAIN1800_DIR / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_meta = shard_dir / f"shard_{shard_idx}_meta.json"
    out_ff = shard_dir / f"shard_{shard_idx}_feats.npy"
    out_mf = shard_dir / f"shard_{shard_idx}_motion.npy"
    if out_meta.is_file() and out_ff.is_file() and out_mf.is_file():
        print(f"[E34 RLB1800] Shard {shard_idx}/{num_shards} exists, skipping.", flush=True)
        return

    train_zips = sorted((RLBENCH_ARCHIVE_ROOT / "train").glob("*.zip"))
    assert len(train_zips) == 18, f"Expected 18 RLBench train zips, got {len(train_zips)}"
    my_zips = [z for i, z in enumerate(train_zips) if i % num_shards == shard_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vis = BPPVisualEncoder().to(device).eval()
    flow_ext = GPUPyramidalFlowExtractor(device)
    t0 = time.monotonic()

    feats_l: List[np.ndarray] = []
    mots_l: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []
    total_f = 0

    for zi, zpath in enumerate(my_zips):
        task = zpath.stem
        # Split 100 episodes into chunks for parallel CPU PNG decoding (20 eps x 5 workers)
        chunks = [list(range(s, min(s + 20, 100))) for s in range(0, 100, 20)]
        jobs = [(zpath, task, ch) for ch in chunks]
        with ProcessPoolExecutor(max_workers=min(decode_workers, len(jobs))) as ex:
            decoded_batches = list(ex.map(_decode_rlbench_train_episodes_batch, jobs))

        for batch_eps in decoded_batches:
            for item in batch_eps:
                fr = item["front_rgb"]
                wr = item["wrist_rgb"]
                T = item["frames"]
                # Exact BPP CLIP extraction (opencv upright, NO vertical flip!)
                cf = (
                    vis.encode_dual_camera_uint8(
                        fr, wr, convention="opencv", batch_size=batch_size, autocast_dtype=torch.float16
                    )
                    .to(torch.float16)
                    .cpu()
                    .numpy()
                )
                # 2D optical flow (opencv upright!)
                fr1 = np.concatenate([fr[1:], fr[-1:]], axis=0)
                wr1 = np.concatenate([wr[1:], wr[-1:]], axis=0)
                mf = np.empty((T, 2, 64), dtype=np.float16)
                for s in range(0, T, batch_size):
                    e = min(s + batch_size, T)
                    mf[s:e, 0] = flow_ext.extract_pair_descriptors(fr[s:e], fr1[s:e], convention="opencv")
                    mf[s:e, 1] = flow_ext.extract_pair_descriptors(wr[s:e], wr1[s:e], convention="opencv")

                feats_l.append(cf)
                mots_l.append(mf)
                meta_rows.append({
                    "id": f"train/{task}/ep_{item['archive_ep_idx']}",
                    "task": task,
                    "archive_ep_idx": int(item["archive_ep_idx"]),
                    "fold": "train",
                    "frames": int(T),
                    "convention": "opencv",
                })
                total_f += T

        print(
            f"[E34 RLB1800 s{shard_idx}] {zi+1}/{len(my_zips)} tasks ({task}) | "
            f"{len(meta_rows)} eps | {total_f:,} frames | {time.monotonic()-t0:.1f}s",
            flush=True,
        )

    np.save(out_ff, np.concatenate(feats_l, axis=0))
    np.save(out_mf, np.concatenate(mots_l, axis=0))
    atomic_write_json(meta_rows, out_meta)
    print(f"[E34 RLB1800 s{shard_idx}] DONE in {time.monotonic()-t0:.1f}s", flush=True)


def merge_rlbench_train1800(num_shards: int) -> Path:
    RLBENCH_TRAIN1800_DIR.mkdir(parents=True, exist_ok=True)
    if (RLBENCH_TRAIN1800_DIR / "meta.json").is_file() and (RLBENCH_TRAIN1800_DIR / "frame_features.npy").is_file():
        print(f"[E34 RLB1800] Merged cache already exists at {RLBENCH_TRAIN1800_DIR}", flush=True)
        return RLBENCH_TRAIN1800_DIR

    shard_dir = RLBENCH_TRAIN1800_DIR / "shards"
    all_eps: List[Dict[str, Any]] = []
    ff_parts, mf_parts = [], []
    for si in range(num_shards):
        all_eps.extend(json.loads((shard_dir / f"shard_{si}_meta.json").read_text()))
        ff_parts.append(np.load(shard_dir / f"shard_{si}_feats.npy", allow_pickle=False))
        mf_parts.append(np.load(shard_dir / f"shard_{si}_motion.npy", allow_pickle=False))

    feats = np.concatenate(ff_parts, axis=0)
    mots = np.concatenate(mf_parts, axis=0)
    del ff_parts, mf_parts

    assert len(all_eps) == 1800, f"Expected 1,800 RLBench train episodes, got {len(all_eps)}"
    ep_lengths = np.array([e["frames"] for e in all_eps], dtype=np.int32)
    frame_offsets = np.zeros(len(all_eps) + 1, dtype=np.int64)
    frame_offsets[1:] = np.cumsum(ep_lengths)
    for i, e in enumerate(all_eps):
        e["ep_idx"] = i
        e["offset"] = int(frame_offsets[i])

    m_f64 = mots.astype(np.float64)
    m_mean = m_f64.mean(axis=0).astype(np.float32)
    m_std = np.sqrt(np.maximum(m_f64.var(axis=0), 1e-6)).astype(np.float32).clip(min=1e-3)

    np.save(RLBENCH_TRAIN1800_DIR / "frame_features.npy", feats)
    np.save(RLBENCH_TRAIN1800_DIR / "motion_features.npy", mots)
    np.save(RLBENCH_TRAIN1800_DIR / "motion_mean.npy", m_mean)
    np.save(RLBENCH_TRAIN1800_DIR / "motion_std.npy", m_std)
    np.save(RLBENCH_TRAIN1800_DIR / "ep_lengths.npy", ep_lengths)
    np.save(RLBENCH_TRAIN1800_DIR / "frame_offsets.npy", frame_offsets)
    atomic_write_json(all_eps, RLBENCH_TRAIN1800_DIR / "episodes.json")
    meta = {
        "dataset": "rlbench_18_peract_train_1800_unlabeled",
        "num_tasks": len({e["task"] for e in all_eps}),
        "num_episodes": len(all_eps),
        "total_frames": int(len(feats)),
        "uses_depth": False,
        "uses_actions": False,
        "fold": "train_only",
    }
    atomic_write_json(meta, RLBENCH_TRAIN1800_DIR / "meta.json")
    for p in shard_dir.glob("shard_*"):
        p.unlink(missing_ok=True)
    print(f"[E34 RLB1800] Merged -> {RLBENCH_TRAIN1800_DIR}: {json.dumps(meta)}", flush=True)
    return RLBENCH_TRAIN1800_DIR


def _sample_standardized_motion_clips(
    motion_npy: Path,
    mean_npy: Path,
    std_npy: Path,
    episodes_json: Path,
    ep_lengths_npy: Path,
    frame_offsets_npy: Path,
    n_clips: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    eps = json.loads(episodes_json.read_text())
    el = np.load(ep_lengths_npy, allow_pickle=False).astype(np.int64)
    fo = np.load(frame_offsets_npy, allow_pickle=False).astype(np.int64)
    mot = np.load(motion_npy, mmap_mode="r")
    mean = np.load(mean_npy, allow_pickle=False).astype(np.float32)
    std = np.load(std_npy, allow_pickle=False).astype(np.float32)

    train_eps = [i for i, e in enumerate(eps) if e["fold"] == "train"]
    rng = np.random.default_rng(seed)
    chosen_eps = rng.choice(train_eps, size=n_clips, replace=True)

    win = np.arange(LOCAL_WINDOW_LEN, dtype=np.int64)[None, :]
    frames = np.array([int(rng.integers(0, max(1, int(el[ep]) - 1))) for ep in chosen_eps], dtype=np.int64)
    raw_steps = frames[:, None] + win
    pad_mask = raw_steps >= el[chosen_eps][:, None]
    clamped = np.minimum(raw_steps, np.maximum(el[chosen_eps] - 1, 0)[:, None])
    g_idx = fo[chosen_eps][:, None] + clamped

    cm = np.asarray(mot[g_idx], dtype=np.float32)
    cm = np.clip((cm - mean[None, None]) / std[None, None], -8.0, 8.0)
    cm[pad_mask] = 0.0
    m0, m1 = extract_per_camera_motion_clips(torch.from_numpy(cm), torch.from_numpy(pad_mask))
    return m0, m1


@torch.no_grad()
def fit_multidata_cv_geo_cca(n_per_dataset: int = 20000, seed: int = 42) -> Path:
    """Fit shared 3-dataset LinearCVCCAEncoder strictly on unlabeled train optical flow."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[E34 CV-CCA] Sampling balanced unlabeled train optical flow from all 3 datasets...", flush=True)
    c_m0, c_m1 = _sample_standardized_motion_clips(
        E16_MOTION_CACHE_DIR / "motion_features.npy",
        E16_MOTION_CACHE_DIR / "motion_mean.npy",
        E16_MOTION_CACHE_DIR / "motion_std.npy",
        E5_CACHE_DIR / "episodes.json",
        E9_DENSE_CACHE_DIR / "ep_lengths.npy",
        E9_DENSE_CACHE_DIR / "frame_offsets.npy",
        n_per_dataset,
        seed + 101,
    )
    k_m0, k_m1 = _sample_standardized_motion_clips(
        COMBO_MOTION_DIR / "motion_features.npy",
        COMBO_MOTION_DIR / "motion_mean.npy",
        COMBO_MOTION_DIR / "motion_std.npy",
        E30_COMBO_CACHE_DIR / "episodes.json",
        E30_COMBO_CACHE_DIR / "ep_lengths.npy",
        E30_COMBO_CACHE_DIR / "frame_offsets.npy",
        n_per_dataset,
        seed + 202,
    )
    r_m0, r_m1 = _sample_standardized_motion_clips(
        RLBENCH_TRAIN1800_DIR / "motion_features.npy",
        RLBENCH_TRAIN1800_DIR / "motion_mean.npy",
        RLBENCH_TRAIN1800_DIR / "motion_std.npy",
        RLBENCH_TRAIN1800_DIR / "episodes.json",
        RLBENCH_TRAIN1800_DIR / "ep_lengths.npy",
        RLBENCH_TRAIN1800_DIR / "frame_offsets.npy",
        n_per_dataset,
        seed + 303,
    )

    all_m0 = torch.cat([c_m0, k_m0, r_m0], dim=0).to(device)
    all_m1 = torch.cat([c_m1, k_m1, r_m1], dim=0).to(device)
    cca = LinearCVCCAEncoder(in_dim=384, out_dim=64).to(device)
    stats = cca.fit_from_unlabeled(all_m0, all_m1, reg=0.05)

    # Compare cross-view agreement per dataset: Chain-only CCA vs Multi-dataset CCA
    chain_pl = torch.load(E18_CV_GEO_CCA_CKPT, map_location="cpu", weights_only=False)
    chain_cca = LinearCVCCAEncoder(**chain_pl["config"]).to(device).eval()
    chain_cca.load_state_dict(chain_pl["state_dict"], strict=True)

    diag: Dict[str, Any] = {"multi_cca_fit_stats": stats, "per_dataset_agreement": {}}
    for name, (m0, m1) in [("chain", (c_m0, c_m1)), ("combination", (k_m0, k_m1)), ("rlbench", (r_m0, r_m1))]:
        m0d, m1d = m0.to(device), m1.to(device)
        u0_m = (m0d - cca.mu0) @ cca.W0
        u1_m = (m1d - cca.mu1) @ cca.W1
        ag_m = float(torch.nn.functional.cosine_similarity(u0_m, u1_m, dim=-1).mean().item())
        u0_c = (m0d - chain_cca.mu0) @ chain_cca.W0
        u1_c = (m1d - chain_cca.mu1) @ chain_cca.W1
        ag_c = float(torch.nn.functional.cosine_similarity(u0_c, u1_c, dim=-1).mean().item())
        diag["per_dataset_agreement"][name] = {
            "chain_only_cca_mean_cos": round(ag_c, 4),
            "multi_dataset_cca_mean_cos": round(ag_m, 4),
        }

    atomic_torch_save(
        {
            "state_dict": {k: v.cpu() for k, v in cca.state_dict().items()},
            "config": {"in_dim": 384, "out_dim": 64},
            "stats": stats,
            "diagnostics": diag,
            "n_per_dataset": int(n_per_dataset),
        },
        CV_GEO_CCA_MULTI_CKPT,
    )
    atomic_write_json(diag, E34_CACHE_DIR / "cv_geo_cca_multi_diag.json")
    print(f"[E34 CV-CCA] Saved {CV_GEO_CCA_MULTI_CKPT}\n{json.dumps(diag, indent=2)}", flush=True)
    return CV_GEO_CCA_MULTI_CKPT


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=str, required=True, choices=("combo_motion", "rlbench_1800", "fit_cv_cca"))
    p.add_argument("--shard-idx", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=2)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--decode-workers", type=int, default=5)
    args = p.parse_args()

    if args.task == "combo_motion":
        if args.shard_idx is not None:
            _extract_combo_motion_shard(args.shard_idx, args.num_shards, batch_size=args.batch_size)
        if args.merge:
            merge_combo_motion(args.num_shards)
    elif args.task == "rlbench_1800":
        if args.shard_idx is not None:
            _extract_rlbench_train1800_shard(
                args.shard_idx, args.num_shards, batch_size=args.batch_size, decode_workers=args.decode_workers
            )
        if args.merge:
            merge_rlbench_train1800(args.num_shards)
    elif args.task == "fit_cv_cca":
        fit_multidata_cv_geo_cca()


if __name__ == "__main__":
    main()
