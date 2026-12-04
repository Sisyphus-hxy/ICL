"""Step 2b: RLBench-18 Action-Interface, S5 Stratified Split & Held-Out Task Cache Builder.

Reuses E18's pre-extracted `frame_features.npy` (`front_rgb` + `wrist_rgb` exact BPP CLIP
features, `convention="opencv"`, 810 episodes = 15 train / 15 val / 15 test x 18 tasks,
167,254 frames) with ZERO redundant CLIP extraction, and adds:
  1. True physical world-frame 10D delta EEF actions `actions_10d.npy`:
       `[dx_m, dy_m, dz_m, rot6d(R_{t+1} * R_t^{-1}), gripper_signed(+1 open / -1 closed)]`
     matching RLBench's `EndEffectorPoseViaIK(absolute_mode=False, frame='world')` + `Discrete()`!
  2. Exact variation IDs & instructions read from PerAct archives (fast pickle-only read).
  3. Stratified 5% action-labeled subset `S5` = 90 train episodes (5 per task x 18 tasks =
     exact 5.00% of PerAct's 1,800 official training episodes), stratified across variations.
  4. Robust `ActionNormalizer` fitted STRICTLY on RLBench `S5` training actions using
     p0.5-p99.5 clipping on `dpos_m` (avoiding rare OMPL single-step outlier compression).
  5. Fixed-K=8 same-task donor table `s5_donor_table.pt` strictly inside RLBench `S5`.
  6. 3-seed Held-out Task Generalization splits (12 train tasks -> 6 unseen tasks).
"""

from __future__ import annotations

import json
import os
import pickle
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from e5.actions import ActionNormalizer, action_7d_to_10d
from e5.train import atomic_torch_save, atomic_write_json
from e24.donor_tables import cyclic_pad_to_k

from . import (
    E18_RLBENCH_CACHE_DIR,
    E30_CACHE_DIR,
    FIXED_DONOR_K,
    RLBENCH_ARCHIVE_ROOT,
    SEEDS,
)

RLBENCH_CACHE_DIR = E30_CACHE_DIR / "rlbench"


def compute_rlbench_physical_actions_7d_10d(
    gripper_pose: np.ndarray,
    gripper_open_signed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical world-frame delta EEF actions matching RLBench `EndEffectorPoseViaIK`.

    Returns:
      - `a7_phys`: `(T, 7)` float32 = `[dx_m, dy_m, dz_m, rotvec_x, rotvec_y, rotvec_z, grip_signed]`
      - `a10_phys`: `(T, 10)` float32 = `[dx_m, dy_m, dz_m, rot6d(6), grip_signed]`
    """
    T = len(gripper_pose)
    a7 = np.zeros((T, 7), dtype=np.float32)
    if T >= 2:
        dpos = gripper_pose[1:, :3] - gripper_pose[:-1, :3]  # meters, world frame
        q0 = gripper_pose[:-1, 3:7]
        q1 = gripper_pose[1:, 3:7]
        q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True).clip(1e-8)
        q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True).clip(1e-8)
        drot = (Rotation.from_quat(q1) * Rotation.from_quat(q0).inv()).as_rotvec()  # radians, world frame
        a7[:-1, :3] = dpos
        a7[:-1, 3:6] = drot
        a7[-1, :6] = 0.0  # terminal frame holds pose
    a7[:, 6] = np.where(gripper_open_signed.reshape(-1) > 0.0, 1.0, -1.0).astype(np.float32)
    a10 = action_7d_to_10d(a7)
    return a7, a10


def fit_robust_action_normalizer(
    actions_10d: np.ndarray,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
    min_half_range: float = 0.015,
) -> ActionNormalizer:
    """Fit linear [-1, 1] normalizer on position deltas [:3] using robust percentiles."""
    flat = actions_10d.reshape(-1, 10)
    p_lo = np.percentile(flat[:, :3], low_pct, axis=0).astype(np.float32)
    p_hi = np.percentile(flat[:, :3], high_pct, axis=0).astype(np.float32)
    # Symmetric-safe robust range around 0 with minimum floor
    half = np.maximum(np.maximum(np.abs(p_lo), np.abs(p_hi)), min_half_range).astype(np.float32)
    scale = np.ones(10, dtype=np.float32)
    offset = np.zeros(10, dtype=np.float32)
    scale[:3] = 1.0 / half
    offset[:3] = 0.0
    return ActionNormalizer(torch.from_numpy(scale), torch.from_numpy(offset))


def build_rlbench_e30_cache(s5_seed: int = 3002) -> Path:
    RLBENCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if (RLBENCH_CACHE_DIR / "meta.json").is_file() and (RLBENCH_CACHE_DIR / "s5_donor_table.pt").is_file():
        print(f"[RLBenchCache] Already exists at {RLBENCH_CACHE_DIR}", flush=True)
        return RLBENCH_CACHE_DIR

    t0 = time.monotonic()
    eps = json.loads((E18_RLBENCH_CACHE_DIR / "episodes.json").read_text())
    gp = np.load(E18_RLBENCH_CACHE_DIR / "gripper_pose.npy", allow_pickle=False)
    a7_e18 = np.load(E18_RLBENCH_CACHE_DIR / "actions_7d.npy", allow_pickle=False)
    el = np.load(E18_RLBENCH_CACHE_DIR / "ep_lengths.npy", allow_pickle=False)
    fo = np.load(E18_RLBENCH_CACHE_DIR / "frame_offsets.npy", allow_pickle=False)

    # Read variation_number and first instruction from PerAct archives (pickle-only, fast!)
    import sys
    from . import WORKSPACE_ROOT
    if str(WORKSPACE_ROOT) not in sys.path:
        sys.path.insert(0, str(WORKSPACE_ROOT))
    from datasets.rlbench.read_episode import _RecordReader

    var_cache: Dict[tuple[str, str, int], tuple[int, str]] = {}
    needed_by_zip: Dict[tuple[str, str], List[int]] = defaultdict(list)
    for row in eps:
        ep_num = int(row["id"].split("ep_")[-1])
        needed_by_zip[(row["split"], row["task"])].append(ep_num)

    for (split, task), ep_nums in sorted(needed_by_zip.items()):
        zpath = RLBENCH_ARCHIVE_ROOT / split / f"{task}.zip"
        with zipfile.ZipFile(zpath, "r") as zf:
            for ep_num in ep_nums:
                prefix = f"{task}/all_variations/episodes/episode{ep_num}/"
                with zf.open(prefix + "variation_number.pkl") as f:
                    vnum = int(_RecordReader(f).load())
                with zf.open(prefix + "variation_descriptions.pkl") as f:
                    descs = _RecordReader(f).load()
                var_cache[(split, task, ep_num)] = (vnum, str(descs[0]) if descs else task)

    # Compute exact physical world-frame 7D & 10D actions per episode
    a7_phys = np.zeros_like(a7_e18, dtype=np.float32)
    a10_phys = np.zeros((len(gp), 10), dtype=np.float32)
    for i, row in enumerate(eps):
        s, e = int(fo[i]), int(fo[i] + el[i])
        ep_num = int(row["id"].split("ep_")[-1])
        vnum, desc = var_cache[(row["split"], row["task"], ep_num)]
        row["ep_idx"] = i
        row["archive_ep_idx"] = ep_num
        row["fold"] = row["split"]  # train / val / test
        row["variation"] = vnum
        row["instruction"] = desc
        a7_i, a10_i = compute_rlbench_physical_actions_7d_10d(gp[s:e], a7_e18[s:e, 6])
        a7_phys[s:e] = a7_i
        a10_phys[s:e] = a10_i

    # Stratified 5% S5 split: 5 train episodes per task x 18 tasks = 90 episodes (= 5.00% of 1,800)
    # Stratified to maximize variation coverage inside each task's train pool!
    rng = np.random.default_rng(s5_seed)
    by_task_train: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(eps):
        if row["fold"] == "train":
            by_task_train[row["task"]].append(i)

    tasks = sorted(by_task_train.keys())
    assert len(tasks) == 18

    s5_eps: List[int] = []
    s5_by_task: Dict[str, List[int]] = {}
    for t in tasks:
        pool = by_task_train[t]
        by_var: Dict[int, List[int]] = defaultdict(list)
        for ei in pool:
            by_var[eps[ei]["variation"]].append(ei)
        var_keys = sorted(by_var.keys())
        rng.shuffle(var_keys)
        for vk in var_keys:
            rng.shuffle(by_var[vk])
        chosen: List[int] = []
        # Round-robin across variations so 5 labeled episodes maximize variation diversity
        while len(chosen) < 5:
            progressed = False
            for vk in var_keys:
                if by_var[vk] and len(chosen) < 5:
                    chosen.append(by_var[vk].pop(0))
                    progressed = True
            if not progressed:
                break
        chosen = sorted(chosen)
        assert len(chosen) == 5
        s5_eps.extend(chosen)
        s5_by_task[t] = chosen
    s5_eps = sorted(s5_eps)
    assert len(s5_eps) == 90

    # Fixed-K=8 same-task donor table strictly within RLBench S5 (u(q)=4 unique donors/query)
    donor_map: Dict[int, np.ndarray] = {}
    for t, ep_list in s5_by_task.items():
        for q in ep_list:
            others = np.array([d for d in ep_list if d != q], dtype=np.int32)
            assert len(others) == 4
            donor_map[int(q)] = cyclic_pad_to_k(others, k=FIXED_DONOR_K)

    # Fit robust ActionNormalizer strictly on RLBench S5 training actions
    s5_a10 = np.concatenate([a10_phys[int(fo[ep]) : int(fo[ep + 1])] for ep in s5_eps], axis=0)
    normalizer = fit_robust_action_normalizer(s5_a10)

    # Held-out task generalization splits (12 train tasks -> 6 unseen tasks, 3 seeds)
    heldout_splits: Dict[str, Any] = {}
    for sd in SEEDS:
        r = np.random.default_rng(sd + 3090)
        perm = r.permutation(tasks).tolist()
        heldout_splits[str(sd)] = {
            "train_tasks": sorted(perm[:12]),
            "heldout_tasks": sorted(perm[12:]),
        }

    # Symlink E18 CLIP frame_features.npy so zero extra disk space is wasted
    ff_link = RLBENCH_CACHE_DIR / "frame_features.npy"
    if not ff_link.exists():
        os.symlink(E18_RLBENCH_CACHE_DIR / "frame_features.npy", ff_link)

    np.save(RLBENCH_CACHE_DIR / "actions_10d.npy", a10_phys)
    np.save(RLBENCH_CACHE_DIR / "actions_7d.npy", a7_phys)
    np.save(RLBENCH_CACHE_DIR / "ep_lengths.npy", el)
    np.save(RLBENCH_CACHE_DIR / "frame_offsets.npy", fo)
    atomic_write_json(eps, RLBENCH_CACHE_DIR / "episodes.json")
    atomic_torch_save(
        {"scale": normalizer.scale.cpu(), "offset": normalizer.offset.cpu()},
        RLBENCH_CACHE_DIR / "action_normalizer.pt",
    )
    atomic_torch_save(
        {
            "table_key": "rlbench_s5_same_task_k8",
            "pool_name": "S5",
            "fixed_slot_k": FIXED_DONOR_K,
            "uses_u95_actions": False,
            "s5_seed": s5_seed,
            "query_ep_ids": np.array(s5_eps, dtype=np.int64),
            "donor_map": donor_map,
        },
        RLBENCH_CACHE_DIR / "s5_donor_table.pt",
    )
    atomic_write_json(
        {
            "s5_seed": s5_seed,
            "num_s5_episodes": len(s5_eps),
            "num_tasks": 18,
            "s5_episode_ids": s5_eps,
            "s5_by_task": s5_by_task,
        },
        RLBENCH_CACHE_DIR / "s5_split.json",
    )
    atomic_write_json(heldout_splits, RLBENCH_CACHE_DIR / "heldout_task_splits.json")

    meta = {
        "benchmark": "rlbench_18_peract",
        "num_tasks": 18,
        "num_episodes": len(eps),
        "total_frames": int(len(gp)),
        "fold_counts": {f: sum(1 for e in eps if e["fold"] == f) for f in ("train", "val", "test")},
        "s5_episodes": len(s5_eps),
        "s5_pct_of_official_1800_train": 5.0,
        "action_normalizer_scale": [round(float(x), 4) for x in normalizer.scale.tolist()],
        "action_normalizer_offset": [round(float(x), 4) for x in normalizer.offset.tolist()],
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    atomic_write_json(meta, RLBENCH_CACHE_DIR / "meta.json")
    print(f"[RLBenchCache] Built at {RLBENCH_CACHE_DIR}: {json.dumps(meta, indent=2)}", flush=True)
    return RLBENCH_CACHE_DIR


def main() -> None:
    build_rlbench_e30_cache()


if __name__ == "__main__":
    main()
