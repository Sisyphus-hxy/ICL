#!/usr/bin/env python3
"""Build D4.2.1 compact per-episode high-confidence stage boundary metadata (`ep_stage_boundary_meta.npz`).

Strictly read-only with respect to `exp_d/d4_2/outputs/stage_pseudo/stage_pseudo_labels.npz`:
uses the exact same video-only `compute_episode_stage_boundaries` detector on frozen DINOv2
4x4 patches to record exact per-episode:
  - `ep_gids`      : global episode ID
  - `ep_is_combo`  : bool (`True` for Combination single-stage dataset, `False` for Goal Chain)
  - `ep_lens`      : s4 length
  - `ep_n_bnd`     : total detected interior visual boundaries (`z > 0.45`)
  - `ep_n_hi_bnd`  : exact count of high-confidence interior visual boundaries (`conf >= 0.72`)
  - `ep_n_hi70_bnd`: exact count of high-confidence interior visual boundaries (`conf >= 0.70`)
  - `ep_n_hi75_bnd`: exact count of high-confidence interior visual boundaries (`conf >= 0.75`)

Also verifies bit-exact consistency of `ep_n_bnd` against D4.2's `stage_pseudo_labels.npz`.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.train import atomic_write_json
from exp_d.d0_1.p4x4_data_bank import P4x4ShardIndex
from exp_d.d4_2.stage_boundaries import compute_episode_stage_boundaries

from exp_d.d4_2_1 import (
    CHUNK_FRAMES_S4,
    D421_ROUTE_HI_CONF_THRESH,
    D421_STAGE_DIR,
    DINOV2_P4X4_CACHE_DIR,
    DINOV2_S4_CACHE_DIR,
    STAGE_BOUNDARY_META_PATH,
    STAGE_PSEUDO_CACHE_PATH,
    ensure_dirs,
)


def build_stage_boundary_meta(
    *,
    p4x4_cache_dir: Path = DINOV2_P4X4_CACHE_DIR,
    s4_cache_dir: Path = DINOV2_S4_CACHE_DIR,
    out_path: Path = STAGE_BOUNDARY_META_PATH,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    recs: Dict[int, Dict[str, Any]] = {}
    is_combo_map: Dict[int, bool] = {}

    for bm in ("chain", "combination"):
        idx = P4x4ShardIndex(p4x4_cache_dir=p4x4_cache_dir, s4_cache_dir=s4_cache_dir, benchmark=bm)
        for gid, rec in idx.records_by_gid.items():
            if rec["split"] in ("train", "val") and int(rec["length"]) >= CHUNK_FRAMES_S4 + 1:
                g = int(gid)
                recs[g] = rec
                is_combo_map[g] = (bm == "combination")

    ordered_gids = sorted(
        recs.keys(),
        key=lambda g: (recs[g]["patches_file"], int(recs[g]["offset"])),
    )
    n_eps = len(ordered_gids)
    print(f"[D421StageMeta] Computing exact high-conf boundary counts for {n_eps:,} eps...", flush=True)

    ep_gids = np.empty(n_eps, dtype=np.int64)
    ep_is_combo = np.empty(n_eps, dtype=np.bool_)
    ep_lens = np.empty(n_eps, dtype=np.int32)
    ep_n_bnd = np.empty(n_eps, dtype=np.uint8)
    ep_n_hi_bnd = np.empty(n_eps, dtype=np.uint8)
    ep_n_hi70_bnd = np.empty(n_eps, dtype=np.uint8)
    ep_n_hi75_bnd = np.empty(n_eps, dtype=np.uint8)

    by_shard: Dict[str, List[int]] = defaultdict(list)
    for g in ordered_gids:
        by_shard[recs[g]["patches_file"]].append(g)

    cur_ep = 0
    for s_i, pf in enumerate(sorted(by_shard.keys()), start=1):
        sgids = by_shard[pf]
        mm = np.load(p4x4_cache_dir / pf, mmap_mode="r")
        i = 0
        n_g = len(sgids)
        while i < n_g:
            g0 = sgids[i]
            r_off = int(recs[g0]["offset"])
            r_end = r_off + int(recs[g0]["length"])
            run_gs = [g0]
            i += 1
            while i < n_g:
                gn = sgids[i]
                n_off = int(recs[gn]["offset"])
                n_len = int(recs[gn]["length"])
                if n_off == r_end and (n_off + n_len - r_off) <= 4096:
                    r_end = n_off + n_len
                    run_gs.append(gn)
                    i += 1
                else:
                    break
            block = np.array(mm[r_off:r_end], dtype=np.float16, copy=True)
            b_cur = 0
            for rg in run_gs:
                ln = int(recs[rg]["length"])
                ep_x = block[b_cur : b_cur + ln]
                b_cur += ln
                res = compute_episode_stage_boundaries(ep_x)
                bcs = res["boundary_conf"]
                ep_gids[cur_ep] = rg
                ep_is_combo[cur_ep] = is_combo_map[rg]
                ep_lens[cur_ep] = ln
                ep_n_bnd[cur_ep] = min(len(bcs), 255)
                ep_n_hi_bnd[cur_ep] = min(sum(1 for c in bcs if c >= float(D421_ROUTE_HI_CONF_THRESH)), 255)
                ep_n_hi70_bnd[cur_ep] = min(sum(1 for c in bcs if c >= 0.70), 255)
                ep_n_hi75_bnd[cur_ep] = min(sum(1 for c in bcs if c >= 0.75), 255)
                cur_ep += 1
            del block
        del mm
        if s_i % 5 == 0 or s_i == len(by_shard):
            print(
                f"[D421StageMeta] Shard {s_i}/{len(by_shard)} | eps={cur_ep:,}/{n_eps:,} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )

    assert cur_ep == n_eps

    # Verify 100% consistency with existing read-only D4.2 stage_pseudo_labels.npz
    if STAGE_PSEUDO_CACHE_PATH.is_file():
        d42 = np.load(STAGE_PSEUDO_CACHE_PATH, allow_pickle=False)
        assert np.array_equal(ep_gids, d42["ep_gids"].astype(np.int64)), "ep_gids order mismatch vs D4.2!"
        assert np.array_equal(ep_n_bnd, d42["ep_n_bnd"].astype(np.uint8)), "ep_n_bnd mismatch vs D4.2!"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        ep_gids=ep_gids,
        ep_is_combo=ep_is_combo,
        ep_lens=ep_lens,
        ep_n_bnd=ep_n_bnd,
        ep_n_hi_bnd=ep_n_hi_bnd,
        ep_n_hi70_bnd=ep_n_hi70_bnd,
        ep_n_hi75_bnd=ep_n_hi75_bnd,
    )
    tmp_path.replace(out_path)

    stats: Dict[str, Any] = {"n_episodes": int(n_eps), "hi_conf_thresh": float(D421_ROUTE_HI_CONF_THRESH)}
    for bm, mask in (("chain", ~ep_is_combo), ("combination", ep_is_combo)):
        nb = ep_n_bnd[mask]
        nh = ep_n_hi_bnd[mask]
        ln_m = ep_lens[mask]
        route_on = (~ep_is_combo[mask]) & (nh >= 3)
        stats[bm] = {
            "n_eps": int(mask.sum()),
            "mean_len_s4": round(float(ln_m.mean()), 2),
            "mean_n_bnd": round(float(nb.mean()), 3),
            "mean_n_hi_bnd_72": round(float(nh.mean()), 3),
            "frac_n_hi_ge2": round(float((nh >= 2).mean()), 4),
            "frac_n_hi_ge3": round(float((nh >= 3).mean()), 4),
            "frac_n_hi_ge4": round(float((nh >= 4).mean()), 4),
            "route_beta_active_frac": round(float(route_on.mean()), 4),
            "mean_len_when_route_on": round(float(ln_m[route_on].mean()), 2) if route_on.any() else 0.0,
            "mean_len_when_route_off": round(float(ln_m[~route_on].mean()), 2) if (~route_on).any() else 0.0,
        }
    stats["elapsed_sec"] = round(time.monotonic() - t0, 1)
    atomic_write_json(stats, D421_STAGE_DIR / "ep_stage_boundary_meta_summary.json")
    print(f"[D421StageMeta] Saved {out_path} ({out_path.stat().st_size/1e3:.1f} KB) | {stats}", flush=True)
    return stats


def main() -> None:
    ensure_dirs()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--p4x4-cache-dir", type=Path, default=DINOV2_P4X4_CACHE_DIR)
    p.add_argument("--s4-cache-dir", type=Path, default=DINOV2_S4_CACHE_DIR)
    p.add_argument("--out-path", type=Path, default=STAGE_BOUNDARY_META_PATH)
    args = p.parse_args()
    build_stage_boundary_meta(
        p4x4_cache_dir=args.p4x4_cache_dir,
        s4_cache_dir=args.s4_cache_dir,
        out_path=args.out_path,
    )


if __name__ == "__main__":
    main()
