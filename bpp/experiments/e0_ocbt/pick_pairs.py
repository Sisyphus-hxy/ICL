#!/usr/bin/env python3
"""Pick demo->query pairs per task for the BPP side of E0.

Computes oracle body poses at every ``.pruned_init`` query state and at each
unseen-demo init (``states[0]``), builds the layout-shift matrix, and
recommends donors (demos spread over shift space) and queries (pruned inits
spanning the shift range vs each donor).

Usage:
    bpp/env/bpp/bin/python experiments/e0_ocbt/pick_pairs.py \
        --benchmark liberogen_spatial_combination --task pick_up_... \
        --n-donors 3 --n-queries 8
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib as L                                             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--task', required=True)
    ap.add_argument('--n-donors', type=int, default=3)
    ap.add_argument('--n-queries', type=int, default=8)
    ap.add_argument('--out', default=str(HERE / 'outputs' / 'e0'))
    args = ap.parse_args()

    w = L.make_env(L.T.bddl_path(args.benchmark, args.task))
    e = w.env
    names = list(e.obj_body_id.keys())
    inits = L.T.load_init_states(args.benchmark, args.task)
    with h5py.File(L.T.unseen_hdf5(args.benchmark, args.task), 'r') as f:
        demos = sorted(int(k.split('_')[1]) for k in f['data'].keys())
        demo_states = {i: np.asarray(f[f'data/demo_{i}/states'][0])
                       for i in demos}
    try:
        qposes = np.empty((len(inits), len(names), 7))
        for j, s in enumerate(inits):
            L.set_sim_state_from_flattened_with_update(e, np.asarray(s))
            qposes[j] = L.all_body_poses(e, names)
        dposes = np.empty((len(demos), len(names), 7))
        for k, i in enumerate(demos):
            L.set_sim_state_from_flattened_with_update(e, demo_states[i])
            dposes[k] = L.all_body_poses(e, names)
    finally:
        w.close()

    # demo -> query shift matrix
    d = np.linalg.norm(
        qposes[None, :, :, :3] - dposes[:, None, :, :3], axis=-1).max(axis=-1)

    # Donor spread: greedy farthest-point on demo-init object poses.
    donors = [demos[0]]
    while len(donors) < min(args.n_donors, len(demos)):
        cand = max(demos, key=lambda c: min(
            np.abs(dposes[demos.index(c), :, :3]
                   - dposes[demos.index(x), :, :3]).max()
            for x in donors) if c not in donors else -1)
        donors.append(cand)

    queries = set()
    for dn in donors:
        row = d[demos.index(dn)]
        order = np.argsort(-row)
        queries.update(int(q) for q in order[: args.n_queries // 2])
        queries.update(int(q) for q in order[-args.n_queries // 4:])
    queries = sorted(queries)

    rec = {'benchmark': args.benchmark, 'task': args.task,
           'donors': donors, 'queries': queries,
           'shift_matrix_max': float(d.max())}
    out_dir = Path(args.out) / args.benchmark / args.task
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'recommended_pairs.json').write_text(json.dumps(rec, indent=1))
    (out_dir / 'init_shift_matrix.json').write_text(json.dumps(
        {'names': names, 'demos': demos, 'matrix': d.round(4).tolist()},
        indent=1))
    print(json.dumps(rec, indent=1), flush=True)


if __name__ == '__main__':
    main()
