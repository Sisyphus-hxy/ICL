#!/usr/bin/env python3
"""Extract stride-1 (20Hz) Frozen DINOv2-with-Registers CLS Features (No Patches) for S5 + Val.

Reuses already-extracted `t % 4 == 0` CLS tokens from `caches/dinov2_reg_b14_s4_liberogen/shards/*_cls.npy`
and extracts ONLY the missing 3/4 frames (`t % 4 != 0`) from raw HDF5s on GPU, saving a compact
`float16` `(total_frames, 2, 768)` cache strictly for `S5 ∪ Val` episodes:
  - Combination: `369 S5 + 670 Val = 1,039` episodes (`185,471` frames -> `~570 MB`)
  - Chain      : `700 S5 + 1,555 Val = 2,255` episodes (`525,266` frames -> `~1.61 GB`)

Strictly zero U95 or test episodes are extracted here, and existing CLIP / DINOv2-s4 caches
are never modified. Runs the Step 0 Online-vs-Offline Parity Gate immediately after completion.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
from numpy.lib.format import open_memmap

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d0.data_bank import load_benchmark_metadata_and_actions
from exp_d.d0_1 import (
    D01_CACHE_DIR,
    DINO_DIM,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    TEMPORAL_STRIDE_S4,
)
from exp_d.d0_1.online_dinov2_cls import OnlineDINOv2CLSEncoder, verify_dense_cls_parity


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def _index_s4_cls_shards(s4_cache_dir: Path, benchmark: str) -> Dict[Tuple[str, str, str, str], Tuple[str, Dict[str, Any]]]:
    """Map `(benchmark, split, task, demo_key) -> (cls_file_rel, shard_ep_record)`."""
    out: Dict[Tuple[str, str, str, str], Tuple[str, Dict[str, Any]]] = {}
    shards_dir = s4_cache_dir / "shards"
    for meta_p in sorted(shards_dir.glob(f"{benchmark}_*_meta.json")):
        sm = json.loads(meta_p.read_text())
        cls_file = sm["cls_file"]
        cls_p = s4_cache_dir / cls_file
        if not cls_p.is_file():
            continue
        expected_bytes = int(sm["sampled_frames"]) * NUM_CAMERAS * DINO_DIM * 2
        if cls_p.stat().st_size < expected_bytes:
            continue
        for rec in sm["episodes"]:
            key = (rec["benchmark"], rec["split"], rec["task"], rec["demo_key"])
            out[key] = (cls_file, rec)
    return out


def extract_benchmark_s5_val_cls(
    benchmark: str,
    *,
    out_root: Path = D01_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    batch_size: int = 512,
    overwrite: bool = False,
) -> Path:
    assert benchmark in ("combination", "chain")
    bm_dir = Path(out_root) / benchmark
    bm_dir.mkdir(parents=True, exist_ok=True)
    feats_path = bm_dir / "frame_features.npy"
    meta_path = bm_dir / "cache_meta.json"
    if not overwrite and feats_path.is_file() and meta_path.is_file():
        meta_existing = json.loads(meta_path.read_text())
        if meta_existing.get("parity_gate", {}).get("passed", False):
            print(f"[D0_1 Extract:{benchmark}] Cache already complete & verified at {bm_dir}", flush=True)
            return bm_dir

    t0 = time.monotonic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"

    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_id_base = int(bm_meta["ep_id_base"])
    s5_eps = list(bm_meta["s5_local_eps"])
    val_eps = list(bm_meta["val_local_eps"])
    kept_local_eps = sorted(set(s5_eps) | set(val_eps))
    ep_lengths_all = bm_meta["ep_lengths"]

    manifest = json.loads((s4_cache_dir / "episodes_manifest.json").read_text())
    man_by_id = {int(e["ep_id"]): e for e in manifest["episodes"]}
    s4_cls_index = _index_s4_cls_shards(s4_cache_dir, benchmark)

    # Compute dense offsets for kept episodes
    ep_ids_arr = np.asarray(kept_local_eps, dtype=np.int32)
    ep_lens_arr = np.asarray([int(ep_lengths_all[e]) for e in kept_local_eps], dtype=np.int32)
    ep_offs_arr = np.zeros(len(kept_local_eps) + 1, dtype=np.int64)
    ep_offs_arr[1:] = np.cumsum(ep_lens_arr)
    total_frames = int(ep_offs_arr[-1])
    local_to_slot = {int(e): i for i, e in enumerate(kept_local_eps)}

    print(
        f"[D0_1 Extract:{benchmark}] Preparing {len(kept_local_eps)} eps "
        f"(S5={len(s5_eps)}, Val={len(val_eps)}), {total_frames:,} total frames "
        f"({total_frames * NUM_CAMERAS * DINO_DIM * 2 / 1e6:.1f} MB fp16) on {dev_name}",
        flush=True,
    )

    tmp_feats_path = feats_path.with_name(f".{feats_path.name}.{os.getpid()}.tmp.npy")
    mm_out = open_memmap(
        str(tmp_feats_path),
        mode="w+",
        dtype=np.float16,
        shape=(total_frames, NUM_CAMERAS, DINO_DIM),
    )

    # Step 1: Copy pre-extracted `t % 4 == 0` CLS tokens from existing stride-4 shards (grouped by shard)
    t_s4 = time.monotonic()
    by_s4_file: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    s4_hit_eps = set()
    for local_ep in kept_local_eps:
        me = man_by_id[ep_id_base + local_ep]
        assert int(me["orig_T"]) == int(ep_lengths_all[local_ep]), (
            f"Length mismatch for {benchmark} ep {local_ep}: {me['orig_T']} vs {ep_lengths_all[local_ep]}"
        )
        key = (me["benchmark"], me["split"], me["task"], me["demo_key"])
        if key in s4_cls_index:
            cls_file, rec = s4_cls_index[key]
            by_s4_file[cls_file].append((local_ep, rec))
            s4_hit_eps.add(local_ep)

    s4_copied_frames = 0
    for cls_file, items in sorted(by_s4_file.items()):
        items.sort(key=lambda x: int(x[1]["offset"]))
        src_mm = np.load(s4_cache_dir / cls_file, mmap_mode="r")
        for local_ep, rec in items:
            slot = local_to_slot[local_ep]
            dst_off = int(ep_offs_arr[slot])
            T = int(ep_lens_arr[slot])
            src_off = int(rec["offset"])
            src_len = int(rec["length"])
            s4_idx = np.arange(0, T, TEMPORAL_STRIDE_S4, dtype=np.int64)
            assert len(s4_idx) == src_len, f"s4 length mismatch for ep {local_ep}: {len(s4_idx)} vs {src_len}"
            mm_out[dst_off + s4_idx] = src_mm[src_off : src_off + src_len]
            s4_copied_frames += src_len
        del src_mm

    print(
        f"[D0_1 Extract:{benchmark}] Reused {s4_copied_frames:,} stride-4 CLS frames across "
        f"{len(s4_hit_eps)}/{len(kept_local_eps)} eps in {time.monotonic()-t_s4:.1f}s",
        flush=True,
    )

    # Step 2: Extract ONLY missing frames (`t % 4 != 0`, or all frames if not in s4 shards) grouped by h5_path
    encoder = OnlineDINOv2CLSEncoder(device=dev)
    by_h5: Dict[str, List[int]] = defaultdict(list)
    for local_ep in kept_local_eps:
        me = man_by_id[ep_id_base + local_ep]
        by_h5[me["h5_path"]].append(local_ep)

    h5_list = sorted(by_h5.items(), key=lambda kv: kv[0])
    extracted_frames = 0
    done_eps = 0
    t_gpu = time.monotonic()

    # Accumulate frames across episodes within the same HDF5 file so GPU always sees large batches!
    for h5_idx, (h5_path, eps_in_h5) in enumerate(h5_list):
        with h5py.File(h5_path, "r") as f:
            dg = f["data"]
            conv = str(dg.attrs.get("macros_image_convention", "opengl"))
            av_chunks: List[np.ndarray] = []
            eh_chunks: List[np.ndarray] = []
            dst_indices_chunks: List[np.ndarray] = []

            for local_ep in eps_in_h5:
                me = man_by_id[ep_id_base + local_ep]
                slot = local_to_slot[local_ep]
                dst_off = int(ep_offs_arr[slot])
                T = int(ep_lens_arr[slot])
                if local_ep in s4_hit_eps:
                    miss_t = np.asarray([t for t in range(T) if (t % TEMPORAL_STRIDE_S4) != 0], dtype=np.int64)
                else:
                    miss_t = np.arange(T, dtype=np.int64)
                if len(miss_t) == 0:
                    done_eps += 1
                    continue
                ep_g = dg[me["demo_key"]]
                # Read full episode once (faster than fancy indexing in HDF5) and slice in RAM
                av_all = ep_g["obs/agentview_rgb"][:]
                eh_all = ep_g["obs/eye_in_hand_rgb"][:]
                assert len(av_all) == T and len(eh_all) == T
                av_chunks.append(np.ascontiguousarray(av_all[miss_t]))
                eh_chunks.append(np.ascontiguousarray(eh_all[miss_t]))
                dst_indices_chunks.append(dst_off + miss_t)
                done_eps += 1

            if av_chunks:
                av_cat = np.concatenate(av_chunks, axis=0)
                eh_cat = np.concatenate(eh_chunks, axis=0)
                dst_cat = np.concatenate(dst_indices_chunks, axis=0)
                cls_t = encoder.encode_dual_camera_uint8(
                    av_cat,
                    eh_cat,
                    convention=conv,
                    batch_size=batch_size,
                    out_dtype=torch.float16,
                )
                mm_out[dst_cat] = cls_t.cpu().numpy()
                extracted_frames += int(len(dst_cat))

        if (h5_idx + 1) % 25 == 0 or (h5_idx + 1) == len(h5_list):
            dt_g = max(time.monotonic() - t_gpu, 1e-6)
            print(
                f"[D0_1 Extract:{benchmark}] HDF5 {h5_idx+1}/{len(h5_list)} | "
                f"eps {done_eps}/{len(kept_local_eps)} | extracted {extracted_frames:,} frames "
                f"({2*extracted_frames/dt_g:.0f} imgs/s, {dt_g:.1f}s)",
                flush=True,
            )

    mm_out.flush()
    del mm_out

    # Quick NaN / Inf / zero-frame sanity check
    chk = np.load(tmp_feats_path, mmap_mode="r")
    sample_idx = np.linspace(0, total_frames - 1, num=min(5000, total_frames), dtype=np.int64)
    sample_arr = np.array(chk[sample_idx], dtype=np.float32, copy=True)
    assert np.isfinite(sample_arr).all(), "Non-finite values detected in extracted DINOv2 CLS!"
    norms = np.linalg.norm(sample_arr, axis=-1)
    assert float(norms.min()) > 1.0, f"Unexpected near-zero CLS norm: min={norms.min()}"
    stats = {
        "mean": round(float(sample_arr.mean()), 5),
        "std": round(float(sample_arr.std()), 5),
        "min": round(float(sample_arr.min()), 4),
        "max": round(float(sample_arr.max()), 4),
        "l2_mean": round(float(norms.mean()), 4),
        "l2_std": round(float(norms.std()), 4),
    }
    del chk

    # Atomically finalize files
    os.replace(tmp_feats_path, feats_path)
    np.save(bm_dir / "ep_ids.npy", ep_ids_arr)
    np.save(bm_dir / "ep_offsets.npy", ep_offs_arr)
    np.save(bm_dir / "ep_lengths.npy", ep_lens_arr)

    meta = {
        "benchmark": benchmark,
        "ep_id_base": ep_id_base,
        "num_episodes": len(kept_local_eps),
        "num_s5_episodes": len(s5_eps),
        "num_val_episodes": len(val_eps),
        "total_frames": total_frames,
        "reused_s4_frames": s4_copied_frames,
        "newly_extracted_frames": extracted_frames,
        "dtype": "float16",
        "shape": [total_frames, NUM_CAMERAS, DINO_DIM],
        "feature_stats": stats,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "device_name": dev_name,
    }
    _atomic_write_json(meta, meta_path)

    # Step 0 Hard Parity Gate (online DINOv2 vs dense cache AND s4 shard vs dense cache)
    parity = verify_dense_cls_parity(
        benchmark,
        encoder=encoder,
        dense_cache_dir=out_root,
        s4_cache_dir=s4_cache_dir,
        n_episodes=5,
    )
    meta["parity_gate"] = parity
    _atomic_write_json(meta, meta_path)
    print(
        f"[D0_1 Extract:{benchmark}] DONE in {time.monotonic()-t0:.1f}s | "
        f"stats={stats} | PARITY PASS: online_cos={parity['online_vs_dense_mean_cos']:.6f} "
        f"(max_abs={parity['online_vs_dense_max_abs']:.5f}), "
        f"s4_cos={parity['s4_shard_vs_dense_mean_cos']:.6f} (max_abs={parity['s4_shard_vs_dense_max_abs']:.5f})",
        flush=True,
    )
    return bm_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--out-root", type=Path, default=D01_CACHE_DIR)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    extract_benchmark_s5_val_cls(
        args.benchmark,
        out_root=args.out_root,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
