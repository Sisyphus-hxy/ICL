#!/usr/bin/env python3
"""Extract E0 donor trajectories from a task's unseen demo HDF5.

Each demo contributes: eef poses (post-action, ee_pos + ee_ori->quat), the
recorded action sequence incl. gripper channel, and per-step oracle body
poses recovered by restoring ``states[k+1]`` into a live env. Written as
donors/demo_XX.npz + .json under the task's E0 output dir.

Usage:
    bpp/env/bpp/bin/python experiments/e0_ocbt/extract_donor.py \
        --benchmark liberogen_spatial_combination \
        --task pick_up_... --demos 0 17 33
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib as L                                             # noqa: E402
import ocbt_core as oc                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--task', required=True)
    ap.add_argument('--demos', nargs='+', type=int, required=True)
    ap.add_argument('--out', default=str(HERE / 'outputs' / 'e0'))
    args = ap.parse_args()

    w = L.make_env(L.T.bddl_path(args.benchmark, args.task))
    out_dir = Path(args.out) / args.benchmark / args.task / 'donors'
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i in args.demos:
            rec = L.extract_donor(w, args.benchmark, args.task, i)
            np.savez(out_dir / f'demo_{i:02d}.npz', **rec)
            windows = oc.detect_windows(rec['grip_cmd'])
            meta = {'benchmark': args.benchmark, 'task': args.task,
                    'demo': i, 'n_steps': int(len(rec['eef_poses'])),
                    'success': bool(rec['success']),
                    'grip_windows': [list(map(int, x)) for x in windows],
                    'body_names': [str(n) for n in rec['body_names']]}
            (out_dir / f'demo_{i:02d}.json').write_text(json.dumps(meta, indent=1))
            print(json.dumps(meta), flush=True)
    finally:
        w.close()


if __name__ == '__main__':
    main()
