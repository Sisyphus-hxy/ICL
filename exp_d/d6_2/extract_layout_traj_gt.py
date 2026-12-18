#!/usr/bin/env python3
"""D6.2 Phase 0 Prep: Augment D6.1 Physical GT with Initial Layout & Target-Relative Trajectories.

Strictly OFFLINE diagnostic tool (NEVER used in model training):
  - Reuses `exp_d/d6_1/outputs/gt/combo_fine_gt.pkl` (1,539 episodes: 369 S5, 670 Val, 500 Test).
  - Extracts initial scene layout (`p_src_0`, `p_goal_0`, `p_ee_0`, `init_rel_xyz`),
    grasp/release timing fractions, and target-relative motion trajectories
    (`p_src - p_goal` over carry->release and pre-release windows, `p_ee - p_src` over approach,
    and pre-release vertical velocity profile) directly from LIBERO HDF5 via `LiberoEpisodeOracle`.
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d4_3.oracle import LiberoEpisodeOracle
from exp_d.d6_1 import D61_GT_DIR
from exp_d.d6_2 import D62_GT_DIR, ensure_dirs


def _resample_1d_or_2d(arr: np.ndarray, n_pts: int) -> np.ndarray:
    """Linearly resample `(L, ...)` array to `(n_pts, ...)` along axis 0."""
    L = int(arr.shape[0])
    if L <= 1:
        return np.repeat(arr[:1], n_pts, axis=0).astype(np.float32)
    t_src = np.linspace(0.0, 1.0, L)
    t_dst = np.linspace(0.0, 1.0, n_pts)
    if arr.ndim == 1:
        return np.interp(t_dst, t_src, arr).astype(np.float32)
    out = np.empty((n_pts, arr.shape[1]), dtype=np.float32)
    for d in range(arr.shape[1]):
        out[:, d] = np.interp(t_dst, t_src, arr[:, d])
    return out


def _extract_worker(job: Tuple[int, str, str, int, int, int]) -> Tuple[int, Dict[str, Any]]:
    gid, h5_path, demo_key, t_grasp, t_release, T_exp = job
    ora = LiberoEpisodeOracle(h5_path, demo_key)
    T = int(ora.T)
    assert T == T_exp, f"gid={gid} T mismatch {T} != {T_exp}"
    sp = ora.ordered_specs[0]
    src_name = sp.src_name
    goal_name = sp.goal_name

    p_src = np.zeros((T, 3), dtype=np.float64)
    p_goal = np.zeros((T, 3), dtype=np.float64)
    p_ee = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        ora.set_obs_frame(t)
        p_src[t] = ora.resolve_entity_3d(src_name)
        p_goal[t] = ora.resolve_entity_3d(goal_name)
        p_ee[t] = ora.data.site_xpos[ora.grip_site_id]

    dt = 0.05
    v_ee = np.zeros((T, 3), dtype=np.float64)
    if T >= 3:
        v_ee[1:-1] = (p_ee[2:] - p_ee[:-2]) / (2.0 * dt)
        v_ee[0] = (p_ee[1] - p_ee[0]) / dt
        v_ee[-1] = (p_ee[-1] - p_ee[-2]) / dt

    rel_xyz_cm = (p_src - p_goal) * 100.0
    ee_src_cm = (p_ee - p_src) * 100.0
    ee_goal_cm = (p_ee - p_goal) * 100.0

    tg = max(0, min(T - 1, int(t_grasp)))
    tr = max(tg + 1, min(T - 1, int(t_release))) if T > tg + 1 else tg
    pre_s = max(tg, tr - 15)  # 0.75s pre-release window

    traj_carry_rel_cm = _resample_1d_or_2d(rel_xyz_cm[tg : tr + 1], 16)       # (16, 3)
    traj_pre_rel_cm = _resample_1d_or_2d(rel_xyz_cm[pre_s : tr + 1], 8)       # (8, 3)
    traj_pre_rel_ee_goal_cm = _resample_1d_or_2d(ee_goal_cm[pre_s : tr + 1], 8)
    traj_pre_rel_vz_cms = _resample_1d_or_2d(v_ee[pre_s : tr + 1, 2] * 100.0, 8)  # (8,)
    traj_pre_rel_speed_cms = _resample_1d_or_2d(np.linalg.norm(v_ee[pre_s : tr + 1], axis=-1) * 100.0, 8)
    traj_approach_ee_src_cm = _resample_1d_or_2d(ee_src_cm[: tg + 1], 8)      # (8, 3)

    # Trajectory shape descriptor: displacement relative to release endpoint (layout-invariant path shape!)
    traj_carry_shape_cm = traj_carry_rel_cm - traj_carry_rel_cm[-1:]
    traj_pre_rel_shape_cm = traj_pre_rel_cm - traj_pre_rel_cm[-1:]

    # Carry peak clearance height above goal (cm)
    carry_peak_dz_cm = float(rel_xyz_cm[tg : tr + 1, 2].max())

    extra = {
        "p_src_0_cm": (p_src[0] * 100.0).astype(np.float32),
        "p_goal_0_cm": (p_goal[0] * 100.0).astype(np.float32),
        "p_ee_0_cm": (p_ee[0] * 100.0).astype(np.float32),
        "init_rel_xyz_cm": rel_xyz_cm[0].astype(np.float32),
        "init_rel_dxy_cm": float(np.linalg.norm(rel_xyz_cm[0, :2])),
        "init_ee_src_xyz_cm": ee_src_cm[0].astype(np.float32),
        "ep_t_grasp_s": float(tg * dt),
        "ep_t_grasp_frac": float(tg / max(T - 1, 1)),
        "ep_t_release_frac": float(tr / max(T - 1, 1)),
        "ep_duration_s": float(T * dt),
        "ep_carry_peak_dz_cm": carry_peak_dz_cm,
        "traj_carry_rel_cm": traj_carry_rel_cm,
        "traj_carry_shape_cm": traj_carry_shape_cm,
        "traj_pre_rel_cm": traj_pre_rel_cm,
        "traj_pre_rel_shape_cm": traj_pre_rel_shape_cm,
        "traj_pre_rel_ee_goal_cm": traj_pre_rel_ee_goal_cm,
        "traj_pre_rel_vz_cms": traj_pre_rel_vz_cms,
        "traj_pre_rel_speed_cms": traj_pre_rel_speed_cms,
        "traj_approach_ee_src_cm": traj_approach_ee_src_cm,
    }
    return int(gid), extra


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description="Augment D6.1 physical GT with layout & trajectories")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_pkl = D62_GT_DIR / "combo_fine_gt_aug.pkl"
    out_meta = D62_GT_DIR / "gt_aug_audit.json"
    if out_pkl.is_file() and out_meta.is_file() and not args.overwrite:
        print(f"[D6.2 GT] Already cached -> {out_pkl}", flush=True)
        return

    t0 = time.monotonic()
    in_pkl = D61_GT_DIR / "combo_fine_gt.pkl"
    with open(in_pkl, "rb") as f:
        gt_all: Dict[int, Dict[str, Any]] = pickle.load(f)

    jobs: List[Tuple[int, str, str, int, int, int]] = []
    for gid in sorted(gt_all.keys()):
        ep = gt_all[gid]
        jobs.append(
            (
                int(gid),
                str(ep["h5_path"]),
                str(ep["demo_key"]),
                int(ep["t_grasp"]),
                int(ep["t_release"]),
                int(ep["T"]),
            )
        )

    print(f"[D6.2 GT] Extracting layout & trajectory GT for {len(jobs)} episodes ({args.workers} workers)...", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for gid, extra in ex.map(_extract_worker, jobs, chunksize=16):
            gt_all[gid].update(extra)
            done += 1
            if done % 400 == 0 or done == len(jobs):
                print(f"  -> {done}/{len(jobs)} ({time.monotonic() - t0:.1f}s)", flush=True)

    with open(out_pkl, "wb") as f:
        pickle.dump(gt_all, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Quick audit stats on S5 train
    s5_eps = [e for e in gt_all.values() if e["split"] == "train"]
    audit = {
        "total_episodes": len(gt_all),
        "s5_train_episodes": len(s5_eps),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "s5_init_rel_dxy_cm_mean_std": [
            round(float(np.mean([e["init_rel_dxy_cm"] for e in s5_eps])), 3),
            round(float(np.std([e["init_rel_dxy_cm"] for e in s5_eps])), 3),
        ],
        "s5_t_grasp_s_mean_std": [
            round(float(np.mean([e["ep_t_grasp_s"] for e in s5_eps])), 3),
            round(float(np.std([e["ep_t_grasp_s"] for e in s5_eps])), 3),
        ],
        "s5_carry_peak_dz_cm_mean_std": [
            round(float(np.mean([e["ep_carry_peak_dz_cm"] for e in s5_eps])), 3),
            round(float(np.std([e["ep_carry_peak_dz_cm"] for e in s5_eps])), 3),
        ],
    }
    atomic_write_json(audit, out_meta)
    print(f"[D6.2 GT DONE] Saved -> {out_pkl} in {time.monotonic() - t0:.1f}s | {audit}", flush=True)


if __name__ == "__main__":
    main()
