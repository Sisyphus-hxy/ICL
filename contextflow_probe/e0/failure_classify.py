#!/usr/bin/env python3
"""Classify failed cross_transfer / same_track runs into failure buckets.

Buckets (checked in order):
  stall        — des progress stopped before the trajectory end
  no_grasp     — manipulated object moved <1 cm during its close window
  drop_early   — object lifted then lost >3 cm below carry height mid-run
  place_miss   — object reached its anchor region but ended >3 cm from
                 the donor end pose (placement error / slip)
  success_fail — trajectory done, object at donor end (±3 cm) yet the
                 env success predicate did not fire (label noise / edge)

Usage: python3 failure_classify.py --root outputs/e0/cf
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def classify(run_dir, arm, result, donor_npz, names):
    rows = list(csv.DictReader(open(run_dir / f"{arm}_trajectory.csv")))
    T = len(donor_npz["eef_poses"])
    j_end = int(float(rows[-1]["des_idx"]))
    if j_end < T - 5:
        return "stall"
    P = np.load(run_dir / f"{arm}_objects.npz")["obj_poses"]
    D = donor_npz["obj_poses"]
    wins = [w for w in (result.get("windows") or []) if w.get("manipulated")]
    if not wins:
        return "place_miss" if result["success"] is False else "success_fail"
    worst = "success_fail"
    for w in wins:
        m = w["manipulated"]
        if m not in names:
            continue
        i = names.index(m)
        t0, t1 = w["window"]
        lifted = P[:, i, 2].max() - P[0, i, 2] > 0.02
        moved_xy = np.linalg.norm(P[-1, i, :3] - P[0, i, :3]) > 0.01
        if not (lifted or moved_xy):
            return "no_grasp"
        end_err = np.linalg.norm(P[-1, i, :3] - D[-1, i, :3])
        if end_err > 0.03:
            worst = "place_miss"
        # mid-run drop: after the carry window peak, z fell >3cm below it
        # while still inside the episode — object slipped out early.
        if lifted:
            zmax_i = int(np.argmax(P[:, i, 2]))
            if zmax_i < len(P) - 15 and \
                    P[:, i, 2].max() - P[zmax_i:].min() > 0.03 and \
                    P[-1, i, 2] < P[0, i, 2] + 0.015:
                return "drop_early"
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    per = defaultdict(Counter)
    for p in sorted(Path(args.root).rglob("*_result.json")):
        arm = p.name.replace("_result.json", "")
        if arm not in ("same_track", "cross_transfer"):
            continue
        r = json.loads(p.read_text())
        if r["success"]:
            continue
        rtag = p.parent.name
        task_dir = p.parent.parent
        dtag = rtag.split("_", 1)[1] if rtag.startswith("q") else rtag
        don = task_dir / "donors" / f"{dtag}.npz"
        if not don.exists():
            don = task_dir / "donors" / f"demo_{dtag[1:]}.npz"
        objs = p.parent / f"{arm}_objects.npz"
        if not (don.exists() and objs.exists()):
            per[(task_dir.parent.name, task_dir.name, arm)]["no_data"] += 1
            continue
        names = [str(n) for n in np.load(objs)["body_names"]]
        b = classify(p.parent, arm, r, np.load(don), names)
        per[(task_dir.parent.name, task_dir.name, arm)][b] += 1
    for (suite, task, arm), c in sorted(per.items()):
        print(f"{suite}/{task[:55]:55s} {arm:15s} {dict(c)}")


if __name__ == "__main__":
    main()
