"""E0 batch driver for the ContextFlow side.

For each unseen task: read recommended_pairs.json (donor init:ep pairs +
query inits), then invoke cf_run_e0.py as one subprocess per task. Cap the
query list per task to keep runtimes bounded while still spanning the
layout-shift range (farthest + nearest vs each donor).

Usage:
    PYTHONPATH=. python cf_e0_all.py --out outputs/e0/cf [--tasks all]
"""

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
PY = "/data2/huangxiangyun/project/xvla/env/libero/bin/python"

SPECS = [("libero_spatial", 3), ("libero_spatial", 8),
         ("libero_object", 5), ("libero_object", 7),
         ("libero_goal", 1), ("libero_goal", 8),
         ("libero_10", 0), ("libero_10", 6)]


def task_dir(out, suite, task_id):
    for d in (pathlib.Path(out) / suite).glob("*/recommended_pairs.json"):
        r = json.loads(d.read_text())
        if r["task_id"] == task_id:
            return d.parent, r
    return None, None


def cap_queries(rec, shift_path, k=10):
    """Keep ~k queries spanning the shift range vs the donors."""
    m = json.loads(pathlib.Path(shift_path).read_text())["matrix"]
    donors = [d["init"] for d in rec["donors"]]
    keep = set()
    for dn in donors:
        order = np.argsort(-np.asarray(m[dn]))
        keep.update(int(q) for q in order[:4] if q != dn)
    pool = sorted(set(rec["queries"]) | keep)
    pool = [q for q in pool if q not in donors]
    order = sorted(pool, key=lambda q: -max(m[d][q] for d in donors))
    picked = order[: k - 2] + order[-2:]
    return sorted(set(picked))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/e0/cf")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="suite:task_id entries; default all")
    ap.add_argument("--n-queries", type=int, default=10)
    ap.add_argument("--arms", nargs="+",
                    default=["same_replay", "same_track", "cross_raw",
                             "cross_transfer"])
    args = ap.parse_args()

    want = set(args.tasks) if args.tasks else None
    procs = []
    for suite, tid in SPECS:
        if want and f"{suite}:{tid}" not in want:
            continue
        td, rec = task_dir(args.out, suite, tid)
        assert td, (suite, tid)
        q = cap_queries(rec, td / "init_shift_matrix.json", args.n_queries)
        donors = [f"{d['init']}:{d['ep']}" for d in rec["donors"]]
        cmd = [PY, str(HERE / "cf_run_e0.py"), "--suite", suite,
               "--task-id", str(tid), "--donors", *donors,
               "--queries", *map(str, q), "--arms", *args.arms,
               "--out", args.out]
        log = open(f"/tmp/e0_{suite}_{tid}.log", "w")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        procs.append((suite, tid, p, cmd))
        print("launch", suite, tid, "donors", donors, "queries", q)
    for suite, tid, p, cmd in procs:
        p.wait()
        print(suite, tid, "rc=", p.returncode)


if __name__ == "__main__":
    main()
