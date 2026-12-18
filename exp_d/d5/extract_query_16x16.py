#!/usr/bin/env python3
"""Extract Shared Dense 16x16 DINOv2 Reg-B/14 Query Cache for D5 (`exp_d/d5/cache/`).

Strictly extracts ONLY the stride-4 frames needed for 5% S5 downstream training + fixed 1,024
held-out validation queries (zero test frames, zero U95 frames):
  - Combination: 369 S5 eps (16,943 frames) + 2,000 unique Val-1024 frames = 18,943 frames (14.90 GB FP16)
  - Goal Chain : 700 S5 eps (40,946 frames) + 2,023 unique Val-1024 frames = 42,969 frames (33.79 GB FP16)

Uses the EXACT `OnlineDINOv2P16x16Encoder` class used during online MuJoCo closed-loop evaluation,
guarantees 100% preprocessing parity (`macros_image_convention`, bicubic antialias 128->224,
ImageNet norm, bf16 backbone -> fp16 raw 256 patches), and enforces TWO parity gates upon completion:
  1. `OnlineDINOv2P16x16Encoder` vs saved 16x16 cache (`cos >= 0.999`, `max_abs <= 0.08`)
  2. `adaptive_avg_pool2d(cache_16x16, (4, 4))` vs existing `p4x4` cache (`cos >= 0.999`, `max_abs <= 0.08`)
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0.data_bank import load_benchmark_metadata_and_actions

from exp_d.d5 import (
    D5_CACHE_DIR,
    DEFAULT_VAL_DDIM_SAMPLES,
    DINO_DIM,
    DINOV2_S4_CACHE_DIR,
    NUM_CAMERAS,
    NUM_PATCHES_16X16,
    TEMPORAL_STRIDE_S4,
    ensure_dirs,
    query_cache_paths,
)
from exp_d.d5.policy import OnlineDINOv2P16x16Encoder, verify_p16x16_parity


def compute_val1024_unique_frames(
    bm_meta: Dict[str, Any],
    max_val_samples: int = DEFAULT_VAL_DDIM_SAMPLES,
) -> Tuple[List[Tuple[int, int]], int]:
    """Replicate D2FrozenChunkS5Bank's exact `_val_eval_order[:1024]` and collect unique `(local_ep, k_s4)` frames."""
    episodes = bm_meta["episodes"]
    val_eps = list(bm_meta["val_local_eps"])
    ep_lengths = bm_meta["ep_lengths"]

    val_ep_l, val_k_l = [], []
    for ep in val_eps:
        T20 = int(ep_lengths[ep])
        fs = np.arange(0, max(1, T20 - 1), TEMPORAL_STRIDE_S4, dtype=np.int32)
        ks = (fs // TEMPORAL_STRIDE_S4).astype(np.int32)
        val_ep_l.append(np.full(len(ks), ep, dtype=np.int32))
        val_k_l.append(ks)
    val_episodes = np.concatenate(val_ep_l)
    val_ks = np.concatenate(val_k_l)

    by_task_val: Dict[str, List[int]] = defaultdict(list)
    for ep in val_eps:
        by_task_val[episodes[ep]["task"]].append(ep)
    val_cross_donors = {ep for eps_t in by_task_val.values() if len(eps_t) >= 2 for ep in eps_t}

    valid_mask = np.array([int(ep) in val_cross_donors for ep in val_episodes], dtype=bool)
    valid_raw = np.flatnonzero(valid_mask)
    perm_rng = np.random.default_rng(202630)
    order = valid_raw[perm_rng.permutation(len(valid_raw))]
    n_val = min(int(max_val_samples), len(order))
    sel = order[:n_val]

    uniq = set()
    for idx in sel:
        ep = int(val_episodes[idx])
        k = int(val_ks[idx])
        uniq.add((ep, max(0, k - 1)))
        uniq.add((ep, k))
    return sorted(uniq), n_val


def extract_benchmark_query_16x16(
    benchmark: str,
    *,
    batch_size: int = 256,
    overwrite: bool = False,
    device: str = "cuda",
) -> Dict[str, Any]:
    ensure_dirs()
    assert benchmark in ("combination", "chain")
    paths = query_cache_paths(benchmark)
    if (
        paths["feats"].is_file()
        and paths["meta"].is_file()
        and paths["parity"].is_file()
        and not overwrite
    ):
        print(f"[D5Extract:{benchmark}] Already complete & verified: {paths['feats']}", flush=True)
        return json.loads(paths["parity"].read_text())

    t0 = time.monotonic()
    bm_meta = load_benchmark_metadata_and_actions(benchmark)
    ep_id_base = int(bm_meta["ep_id_base"])
    s5_local_eps = sorted(int(e) for e in bm_meta["s5_local_eps"])
    ep_lengths = bm_meta["ep_lengths"]

    val_unique_frames, n_val_queries = compute_val1024_unique_frames(bm_meta)

    manifest = json.loads((Path(DINOV2_S4_CACHE_DIR) / "episodes_manifest.json").read_text())
    man_by_gid = {int(e["ep_id"]): e for e in manifest["episodes"] if e["benchmark"] == benchmark}

    # Plan layout: [all S5 stride-4 frames contiguously by ep] + [all unique Val-1024 frames]
    s5_records: List[Dict[str, Any]] = []
    cur = 0
    for ep in s5_local_eps:
        gid = ep_id_base + ep
        T20 = int(ep_lengths[ep])
        len_s4 = (T20 + TEMPORAL_STRIDE_S4 - 1) // TEMPORAL_STRIDE_S4
        me = man_by_gid[gid]
        assert int(me["orig_T"]) == T20 and int(me["length"]) == len_s4
        s5_records.append(
            {
                "local_ep": ep,
                "gid": gid,
                "offset": cur,
                "length": len_s4,
                "orig_T": T20,
                "h5_path": me["h5_path"],
                "demo_key": me["demo_key"],
                "convention": me.get("convention", "opengl"),
            }
        )
        cur += len_s4
    s5_total_frames = cur

    val_records: List[Dict[str, Any]] = []
    val_by_ep: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for ep, k_s4 in val_unique_frames:
        gid = ep_id_base + ep
        val_records.append({"local_ep": ep, "gid": gid, "k_s4": k_s4, "row": cur})
        val_by_ep[ep].append((k_s4, cur))
        cur += 1
    total_frames = cur
    total_gb = total_frames * NUM_CAMERAS * NUM_PATCHES_16X16 * DINO_DIM * 2 / 1e9
    print(
        f"[D5Extract:{benchmark}] Plan: S5={len(s5_records)} eps ({s5_total_frames:,} frames) + "
        f"Val1024={len(val_records):,} unique frames ({len(val_by_ep)} eps) => "
        f"{total_frames:,} frames ({total_gb:.2f} GB FP16)",
        flush=True,
    )

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    enc = OnlineDINOv2P16x16Encoder(device=dev)

    tmp_npy = paths["feats"].with_name(f".{paths['feats'].name}.{os.getpid()}.tmp.npy")
    if tmp_npy.exists():
        tmp_npy.unlink()
    out_mm = np.lib.format.open_memmap(
        tmp_npy,
        mode="w+",
        dtype=np.float16,
        shape=(total_frames, NUM_CAMERAS, NUM_PATCHES_16X16, DINO_DIM),
    )

    # Group HDF5 reads by h5_path to avoid reopening files repeatedly
    s5_by_h5: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in s5_records:
        s5_by_h5[rec["h5_path"]].append(rec)

    done_frames = 0
    t_enc = time.monotonic()
    for h5_path, recs in sorted(s5_by_h5.items()):
        with h5py.File(h5_path, "r") as f:
            conv = str(f["data"].attrs.get("macros_image_convention", recs[0]["convention"]))
            for rec in recs:
                ep_g = f["data"][rec["demo_key"]]
                idx_20 = np.arange(0, int(rec["orig_T"]), TEMPORAL_STRIDE_S4, dtype=np.int64)
                assert len(idx_20) == int(rec["length"])
                av = np.ascontiguousarray(ep_g["obs/agentview_rgb"][idx_20])
                eh = np.ascontiguousarray(ep_g["obs/eye_in_hand_rgb"][idx_20])
                feats = enc.encode_dual_camera_uint8(
                    av, eh, convention=conv, batch_size=batch_size, out_dtype=torch.float16
                )
                off, ln = int(rec["offset"]), int(rec["length"])
                out_mm[off : off + ln] = feats.cpu().numpy()
                done_frames += ln
        if done_frames % 5000 < 400 or done_frames == s5_total_frames:
            dt = max(time.monotonic() - t_enc, 1e-6)
            print(
                f"[D5Extract:{benchmark}] S5 progress: {done_frames:,}/{s5_total_frames:,} frames "
                f"({done_frames/dt:.1f} fr/s, elapsed={time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    # Extract Val-1024 unique frames grouped by h5_path
    val_by_h5: Dict[str, List[Tuple[int, Dict[str, Any], List[Tuple[int, int]]]]] = defaultdict(list)
    for ep, pairs in val_by_ep.items():
        gid = ep_id_base + ep
        me = man_by_gid[gid]
        val_by_h5[me["h5_path"]].append((ep, me, pairs))

    val_done = 0
    for h5_path, items in sorted(val_by_h5.items()):
        with h5py.File(h5_path, "r") as f:
            conv = str(f["data"].attrs.get("macros_image_convention", items[0][1].get("convention", "opengl")))
            for ep, me, pairs in items:
                ep_g = f["data"][me["demo_key"]]
                ks = [p[0] for p in pairs]
                rows = [p[1] for p in pairs]
                idx_20 = np.asarray([k * TEMPORAL_STRIDE_S4 for k in ks], dtype=np.int64)
                av = np.ascontiguousarray(ep_g["obs/agentview_rgb"][idx_20])
                eh = np.ascontiguousarray(ep_g["obs/eye_in_hand_rgb"][idx_20])
                feats = (
                    enc.encode_dual_camera_uint8(
                        av, eh, convention=conv, batch_size=batch_size, out_dtype=torch.float16
                    )
                    .cpu()
                    .numpy()
                )
                for j, r_idx in enumerate(rows):
                    out_mm[r_idx] = feats[j]
                val_done += len(rows)

    out_mm.flush()
    del out_mm
    os.replace(tmp_npy, paths["feats"])

    meta = {
        "benchmark": benchmark,
        "dtype": "float16",
        "shape": [total_frames, NUM_CAMERAS, NUM_PATCHES_16X16, DINO_DIM],
        "s5_num_episodes": len(s5_records),
        "s5_total_frames": s5_total_frames,
        "val_num_queries": n_val_queries,
        "val_unique_frames": len(val_records),
        "total_frames": total_frames,
        "size_gb": round(total_gb, 3),
        "extract_sec": round(time.monotonic() - t0, 1),
        "s5_episodes": [
            {
                "local_ep": r["local_ep"],
                "gid": r["gid"],
                "offset": r["offset"],
                "length": r["length"],
                "orig_T": r["orig_T"],
            }
            for r in s5_records
        ],
        "val_frames": val_records,
    }
    atomic_write_json(meta, paths["meta"])
    print(
        f"[D5Extract:{benchmark}] Saved {paths['feats']} ({total_gb:.2f} GB) in {time.monotonic()-t0:.1f}s. "
        f"Running strict parity gates...",
        flush=True,
    )

    parity = verify_p16x16_parity(benchmark=benchmark, n_episodes=5, device=str(dev))
    atomic_write_json(parity, paths["parity"])
    print(
        f"[D5Extract:{benchmark}] PARITY PASS | online16_cos={parity['online_vs_cache_16x16_cos']:.6f} "
        f"(max_abs={parity['online_vs_cache_16x16_max_abs']:.5f}) | "
        f"pool4_vs_p4x4_cos={parity['pool4_vs_p4x4_cache_cos']:.6f} "
        f"(max_abs={parity['pool4_vs_p4x4_cache_max_abs']:.5f})",
        flush=True,
    )
    return parity


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=str, required=True, choices=("combination", "chain"))
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    extract_benchmark_query_16x16(
        args.benchmark,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


if __name__ == "__main__":
    main()
