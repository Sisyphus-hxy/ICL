#!/usr/bin/env python3
"""Aggregate E0 results into per-arm / per-task / per-shift tables.

Works for both sides: result files are `<arm>_result.json` inside
`<task>/<rtag>/` directories, where rtag = dXX_epYYY (same arms) or
qZZ_dXX_epYYY (cross arms). Shift magnitude is taken from the rtag
directories' `_meta` (pair shift recorded in recommended_pairs) when
available, else recomputed is left NaN.

Usage:
    python e0_report.py --root outputs/e0/cf [--csv summary.csv]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["same_replay", "same_track", "cross_raw", "cross_transfer"]


def load_results(root):
    rows = []
    for p in sorted(Path(root).rglob("*_result.json")):
        r = json.loads(p.read_text())
        arm = p.name.replace("_result.json", "")
        rtag = p.parent.name          # dXX_epYYY or qZZ_dXX_epYYY
        task_dir = p.parent.parent
        task = task_dir.name
        suite = task_dir.parent.name
        # pair shift = max |body_pos| displacement between the query init
        # (step-0 poses saved in <arm>_objects.npz) and the donor's init
        # poses (row 0 of the recorded donor episode).
        shift = None
        shift_manip = None
        manip_end_err = None
        dtag = rtag.split("_", 1)[1] if rtag.startswith("q") else rtag
        objs = p.parent / f"{arm}_objects.npz"
        don = task_dir / "donors" / f"{dtag}.npz"
        if not don.exists():          # BPP convention: d38 -> demo_38.npz
            don = task_dir / "donors" / f"demo_{dtag[1:]}.npz"
        if objs.exists() and don.exists():
            q_np = np.load(objs)
            d_np = np.load(don)
            names = [str(n) for n in q_np["body_names"]]
            wins = r.get("windows") or []
            manip = next((w.get("manipulated") for w in wins
                          if w.get("manipulated") in names), None)
            if manip is None:
                # cross_raw lacks donor segmentation; reuse the sibling
                # cross_transfer result in the same rtag directory.
                sib = p.parent / "cross_transfer_result.json"
                if sib.exists() and sib != p:
                    sw = json.loads(sib.read_text()).get("windows") or []
                    manip = next((w.get("manipulated") for w in sw
                                  if w.get("manipulated") in names), None)
            P = q_np["obj_poses"]
            D = d_np["obj_poses"]
            if manip is not None:
                i = names.index(manip)
                manip_end_err = float(np.linalg.norm(P[-1, i, :3]
                                                     - D[-1, i, :3]))
                if rtag.startswith("q"):
                    shift_manip = float(np.linalg.norm(P[0, i, :3]
                                                       - D[0, i, :3]))
            if rtag.startswith("q"):
                q0, d0 = P[0, :, :3], D[0, :, :3]
                shift = float(np.abs(q0 - d0).max(axis=0).max()
                              if q0.shape == d0.shape
                              else np.linalg.norm(q0 - d0, axis=1).max())
        rows.append(dict(suite=suite, task=task, rtag=rtag, arm=arm,
                         success=r["success"], n_steps=r["n_steps"],
                         track_pos_mean=r.get("track_pos_mean"),
                         track_pos_max=r.get("track_pos_max"),
                         track_rot_mean=r.get("track_rot_mean"),
                         shift=shift, shift_manip=shift_manip,
                         manip_end_err=manip_end_err,
                         windows=r.get("windows"), path=str(p)))
    return rows


def shift_bin(s):
    if s is None:
        return "?"
    if s < 0.02:
        return "<2cm"
    if s < 0.05:
        return "2-5cm"
    if s < 0.10:
        return "5-10cm"
    return ">=10cm"


def report(rows):
    by_arm = defaultdict(list)
    by_task = defaultdict(lambda: defaultdict(list))
    by_shift = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_arm[r["arm"]].append(r)
        by_task[(r["suite"], r["task"])][r["arm"]].append(r)
        if r["arm"].startswith("cross"):
            by_shift[r["arm"]][shift_bin(r["shift_manip"])].append(r)

    print("=== per-arm success rate ===")
    for arm in ARMS:
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        n = len(rs)
        k = sum(r["success"] for r in rs)
        tm = [r["track_pos_mean"] for r in rs if r["track_pos_mean"]]
        extra = ""
        if tm:
            extra = (f"  track_pos mean={1000*sum(tm)/len(tm):.1f}mm "
                     f"(n={len(tm)})")
        print(f"{arm:16s} {k:3d}/{n:3d} = {k/n*100:5.1f}%{extra}")

    print("\n=== cross arms by manipulated-object shift bin ===")
    for arm in ["cross_raw", "cross_transfer"]:
        print(f"-- {arm}")
        for b in ["<2cm", "2-5cm", "5-10cm", ">=10cm", "?"]:
            rs = by_shift[arm].get(b, [])
            if not rs:
                continue
            k = sum(r["success"] for r in rs)
            print(f"  {b:8s} {k:3d}/{len(rs):3d} = {k/len(rs)*100:5.1f}%")

    print("\n=== per-task table (SR by arm) ===")
    hdr = f"{'task':62s} {'same_rep':>8s} {'same_trk':>8s} {'x_raw':>8s} {'x_xfer':>8s}"
    print(hdr)
    for (suite, task), arms in sorted(by_task.items()):
        cells = [f"{suite}/{task[:48]:48s}"[:62]]
        for arm in ARMS:
            rs = arms.get(arm, [])
            cells.append(f"{sum(r['success'] for r in rs)}/{len(rs)}"
                         if rs else "-")
        print(f"{cells[0]:62s} {cells[1]:>8s} {cells[2]:>8s} "
              f"{cells[3]:>8s} {cells[4]:>8s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    rows = load_results(args.root)
    print(f"{len(rows)} result rows under {args.root}\n")
    report(rows)
    if args.csv:
        import csv
        keys = ["suite", "task", "rtag", "arm", "success", "n_steps",
                "track_pos_mean", "track_pos_max", "track_rot_mean", "shift",
                "shift_manip", "manip_end_err"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in keys})
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
