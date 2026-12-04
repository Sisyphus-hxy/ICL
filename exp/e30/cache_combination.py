"""Step 2a: Fast Multi-GPU Sharded CLIP + 10D Action Cache for LIBERO-Gen Spatial Combination.

Covers ALL 164 training tasks (`libero_spatial_selected_combinations_inverse_view`, combining
134 full 50-demo HDF5 files + 30 2-demo coverage HDF5 files) and ALL 10 unseen test tasks
(`libero_spatial_selected_combinations_view`, 50 demos each).

Strict Anti-Leakage Guarantees:
  - Test tasks (`fold="test"`, 10 tasks x 50 demos) NEVER enter train stats, S5, or normalizer.
  - Validation fold (`fold="val"`, 134 tasks x 5 demos = 670 eps) is strictly disjoint from train.
  - 5% action-labeled subset `S5` (369 eps = 5.00% of official 164 x 45 = 7,380 train pool)
    is stratified across ALL 164 training tasks with >= 2 demos per task (123 tasks x 2 + 41 tasks x 3).
  - `action_normalizer.pt` is fitted strictly on `S5` training actions.
  - `s5_donor_table.pt` uses ONLY same-task donors strictly inside `S5` (excluding self, K=8 padded).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch

from e5.actions import ActionNormalizer, action_7d_to_10d
from e5.train import atomic_torch_save, atomic_write_json
from e5.vision import BPPVisualEncoder
from e24.donor_tables import cyclic_pad_to_k

from . import (
    COMBO_TEST_SPLIT,
    COMBO_TRAIN_SPLIT,
    E30_CACHE_DIR,
    FIXED_DONOR_K,
    LIBERO_COVERAGE_ROOT,
    LIBERO_DATA_ROOT,
    get_combo_test_tasks,
)

COMBO_CACHE_DIR = E30_CACHE_DIR / "combination"


def discover_combination_files() -> List[Dict[str, Any]]:
    full_dir = LIBERO_DATA_ROOT / COMBO_TRAIN_SPLIT
    cov_dir = LIBERO_COVERAGE_ROOT / COMBO_TRAIN_SPLIT
    test_dir = LIBERO_DATA_ROOT / COMBO_TEST_SPLIT

    full_map = {p.stem.replace("_demo", ""): p for p in sorted(full_dir.glob("*.hdf5"))}
    cov_map = {p.stem.replace("_demo", ""): p for p in sorted(cov_dir.glob("*.hdf5"))}
    train_tasks = sorted(set(full_map.keys()) | set(cov_map.keys()))
    test_tasks = get_combo_test_tasks()

    assert len(train_tasks) == 164, f"Expected 164 train tasks, got {len(train_tasks)}"
    assert len(set(train_tasks) & set(test_tasks)) == 0, "Train/test overlap!"

    items: List[Dict[str, Any]] = []
    for t in train_tasks:
        if t in full_map:
            items.append({"task": t, "h5_path": str(full_map[t]), "split_group": "train_full"})
        else:
            items.append({"task": t, "h5_path": str(cov_map[t]), "split_group": "train_cov2"})
    for t in test_tasks:
        items.append({"task": t, "h5_path": str(test_dir / f"{t}_demo.hdf5"), "split_group": "test"})
    return items


@torch.inference_mode()
def run_shard(shard_idx: int, num_shards: int, batch_size: int = 512) -> None:
    out_dir = COMBO_CACHE_DIR / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / f"shard_{shard_idx}_meta.json"
    if done_marker.is_file() and (out_dir / f"shard_{shard_idx}_feats.npy").is_file():
        print(f"[ComboCache] Shard {shard_idx}/{num_shards} already exists, skipping.", flush=True)
        return

    items = discover_combination_files()
    my_items = [it for idx, it in enumerate(items) if idx % num_shards == shard_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()
    vis = BPPVisualEncoder().to(device).eval()

    eps_meta: List[Dict[str, Any]] = []
    feats_l, a10_l, a7_l = [], [], []
    offset = 0

    for idx_in_shard, it in enumerate(my_items):
        task = it["task"]
        sg = it["split_group"]
        h5_path = Path(it["h5_path"])
        with h5py.File(h5_path, "r") as f:
            dg = f["data"]
            conv = str(dg.attrs.get("macros_image_convention", "opengl"))
            dkeys = sorted(dg.keys(), key=lambda s: int(s.split("_")[1]))
            for dk in dkeys:
                di = int(dk.split("_")[1])
                if sg == "test":
                    fold = "test"
                elif sg == "train_full":
                    fold = "val" if di >= 45 else "train"
                else:
                    fold = "train"
                ep = dg[dk]
                av = np.ascontiguousarray(ep["obs"]["agentview_rgb"][:])
                eh = np.ascontiguousarray(ep["obs"]["eye_in_hand_rgb"][:])
                a7 = ep["actions"][:].astype(np.float32)
                a10 = action_7d_to_10d(a7)
                T = len(a7)
                cf = (
                    vis.encode_dual_camera_uint8(
                        av, eh, convention=conv, batch_size=batch_size, autocast_dtype=torch.float16
                    )
                    .to(torch.float16)
                    .cpu()
                    .numpy()
                )
                feats_l.append(cf)
                a10_l.append(a10)
                a7_l.append(a7)
                eps_meta.append(
                    {
                        "id": f"{sg}/{task}/{dk}",
                        "task": task,
                        "demo_key": dk,
                        "demo_idx": di,
                        "split_group": sg,
                        "fold": fold,
                        "frames": int(T),
                        "convention": conv,
                        "h5_path": str(h5_path),
                    }
                )
                offset += T
        if (idx_in_shard + 1) % 10 == 0 or (idx_in_shard + 1) == len(my_items):
            print(
                f"[ComboCache s{shard_idx}] {idx_in_shard+1}/{len(my_items)} tasks | "
                f"{len(eps_meta)} eps | {offset:,} frames | {time.monotonic()-t0:.1f}s",
                flush=True,
            )

    np.save(out_dir / f"shard_{shard_idx}_feats.npy", np.concatenate(feats_l, axis=0))
    np.save(out_dir / f"shard_{shard_idx}_a10.npy", np.concatenate(a10_l, axis=0))
    np.save(out_dir / f"shard_{shard_idx}_a7.npy", np.concatenate(a7_l, axis=0))
    atomic_write_json(eps_meta, done_marker)
    print(f"[ComboCache s{shard_idx}] DONE in {time.monotonic()-t0:.1f}s", flush=True)


def build_s5_and_merge(num_shards: int, s5_seed: int = 3001) -> Path:
    COMBO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if (COMBO_CACHE_DIR / "meta.json").is_file() and (COMBO_CACHE_DIR / "s5_donor_table.pt").is_file():
        print(f"[ComboCache] Merged cache already exists at {COMBO_CACHE_DIR}", flush=True)
        return COMBO_CACHE_DIR

    shard_dir = COMBO_CACHE_DIR / "shards"
    t0 = time.monotonic()

    # Load all shard metadata & reorder deterministically by (fold_order, task, demo_idx)
    all_eps: List[Dict[str, Any]] = []
    feats_parts, a10_parts, a7_parts = [], [], []
    for si in range(num_shards):
        meta = json.loads((shard_dir / f"shard_{si}_meta.json").read_text())
        all_eps.extend(meta)
        feats_parts.append(np.load(shard_dir / f"shard_{si}_feats.npy", allow_pickle=False))
        a10_parts.append(np.load(shard_dir / f"shard_{si}_a10.npy", allow_pickle=False))
        a7_parts.append(np.load(shard_dir / f"shard_{si}_a7.npy", allow_pickle=False))

    feats = np.concatenate(feats_parts, axis=0)
    a10 = np.concatenate(a10_parts, axis=0)
    a7 = np.concatenate(a7_parts, axis=0)
    del feats_parts, a10_parts, a7_parts

    ep_lengths = np.array([e["frames"] for e in all_eps], dtype=np.int32)
    frame_offsets = np.zeros(len(all_eps) + 1, dtype=np.int64)
    frame_offsets[1:] = np.cumsum(ep_lengths)
    for i, e in enumerate(all_eps):
        e["ep_idx"] = i
        e["offset"] = int(frame_offsets[i])

    # Build stratified 5% S5 split across ALL 164 training tasks
    # Official 90%-train pool = 164 * 45 = 7,380 -> 5% = 369 episodes (123 tasks x 2 + 41 tasks x 3)
    by_task_train: Dict[str, List[int]] = defaultdict(list)
    for i, e in enumerate(all_eps):
        if e["fold"] == "train":
            by_task_train[e["task"]].append(i)
    train_tasks = sorted(by_task_train.keys())
    assert len(train_tasks) == 164

    rng = np.random.default_rng(s5_seed)
    full_tasks = [t for t in train_tasks if len(by_task_train[t]) >= 3]
    assert len(full_tasks) == 134
    extra_tasks = set(rng.choice(full_tasks, size=41, replace=False).tolist())

    s5_eps: List[int] = []
    s5_by_task: Dict[str, List[int]] = {}
    for t in train_tasks:
        pool = sorted(by_task_train[t])
        k = 3 if t in extra_tasks else 2
        chosen = sorted(rng.choice(pool, size=k, replace=False).tolist())
        s5_eps.extend(chosen)
        s5_by_task[t] = chosen
    s5_eps = sorted(s5_eps)
    assert len(s5_eps) == 369, f"Expected 369 S5 eps, got {len(s5_eps)}"

    # Build fixed-K=8 same-task donor map strictly within S5 (excluding self)
    donor_map: Dict[int, np.ndarray] = {}
    for t, ep_list in s5_by_task.items():
        for q in ep_list:
            others = np.array([d for d in ep_list if d != q], dtype=np.int32)
            assert len(others) >= 1
            donor_map[int(q)] = cyclic_pad_to_k(others, k=FIXED_DONOR_K)

    # Fit ActionNormalizer STRICTLY on S5 training actions (zero U95/val/test leakage!)
    s5_act_slices = [a10[int(frame_offsets[ep]) : int(frame_offsets[ep + 1])] for ep in s5_eps]
    s5_a10_cat = np.concatenate(s5_act_slices, axis=0)
    normalizer = ActionNormalizer.fit_from_train_actions_10d(s5_a10_cat)

    np.save(COMBO_CACHE_DIR / "frame_features.npy", feats)
    np.save(COMBO_CACHE_DIR / "actions_10d.npy", a10)
    np.save(COMBO_CACHE_DIR / "actions_7d.npy", a7)
    np.save(COMBO_CACHE_DIR / "ep_lengths.npy", ep_lengths)
    np.save(COMBO_CACHE_DIR / "frame_offsets.npy", frame_offsets)
    atomic_write_json(all_eps, COMBO_CACHE_DIR / "episodes.json")
    atomic_torch_save(
        {"scale": normalizer.scale.cpu(), "offset": normalizer.offset.cpu()},
        COMBO_CACHE_DIR / "action_normalizer.pt",
    )
    atomic_torch_save(
        {
            "table_key": "combo_s5_same_task_k8",
            "pool_name": "S5",
            "fixed_slot_k": FIXED_DONOR_K,
            "uses_u95_actions": False,
            "s5_seed": s5_seed,
            "query_ep_ids": np.array(s5_eps, dtype=np.int64),
            "donor_map": donor_map,
        },
        COMBO_CACHE_DIR / "s5_donor_table.pt",
    )
    atomic_write_json(
        {
            "s5_seed": s5_seed,
            "num_s5_episodes": len(s5_eps),
            "num_tasks": len(train_tasks),
            "s5_episode_ids": s5_eps,
            "s5_by_task": s5_by_task,
        },
        COMBO_CACHE_DIR / "s5_split.json",
    )

    fold_counts = {f: sum(1 for e in all_eps if e["fold"] == f) for f in ("train", "val", "test")}
    meta = {
        "benchmark": "libero_gen_spatial_combination",
        "num_episodes": len(all_eps),
        "total_frames": int(len(feats)),
        "fold_counts": fold_counts,
        "num_train_tasks": 164,
        "num_test_tasks": 10,
        "s5_episodes": len(s5_eps),
        "s5_pct_of_nominal_90pct_train": round(100.0 * len(s5_eps) / (164 * 45), 3),
        "s5_pct_of_available_train": round(100.0 * len(s5_eps) / fold_counts["train"], 3),
        "action_normalizer_scale": [round(float(x), 5) for x in normalizer.scale.tolist()],
        "action_normalizer_offset": [round(float(x), 5) for x in normalizer.offset.tolist()],
        "merge_elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(meta, COMBO_CACHE_DIR / "meta.json")

    # Clean up temporary shard files to save disk space
    for p in shard_dir.glob("shard_*"):
        p.unlink(missing_ok=True)
    print(f"[ComboCache] Merged & saved to {COMBO_CACHE_DIR}: {json.dumps(meta, indent=2)}", flush=True)
    return COMBO_CACHE_DIR


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-idx", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=3)
    p.add_argument("--merge", action="store_true")
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()

    if args.shard_idx is not None:
        run_shard(args.shard_idx, args.num_shards, batch_size=args.batch_size)
    if args.merge:
        build_s5_and_merge(args.num_shards)


if __name__ == "__main__":
    main()
