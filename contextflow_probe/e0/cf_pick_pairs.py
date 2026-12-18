"""Pick demo->query pairs per task for E0.

Computes the pairwise layout-shift matrix across all task init states
(post-settle oracle body poses), then recommends donors (verified inits with
recorded episodes, spread across shift space) and queries (inits spanning
the shift range vs each donor).

Usage:
    PYTHONPATH=. python cf_pick_pairs.py --suite libero_spatial --task-id 3 \
        --n-donors 3 --n-queries 8 --out outputs/e0/cf
"""

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cf_libero as cf                                     # noqa: E402
import ocbt_core as oc                                     # noqa: E402


def poses_at_init(env, init, names, wait=10):
    cf.reset_to_init(env, init, wait)
    return cf.all_body_poses(env.env, names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--n-donors", type=int, default=3)
    ap.add_argument("--n-queries", type=int, default=8)
    ap.add_argument("--out", default="outputs/e0/cf")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    env, task, suite, inits, desc = cf.make_env(args.suite, args.task_id,
                                                seed=args.seed)
    slug = cf.task_slug(desc)
    names = list(env.env.obj_body_id.keys())
    movable = cf.movable_names(env.env)

    init_map = cf.load_init_map()
    verified = {int(k): v for k, v in init_map[args.suite][desc].items()}
    n_inits = len(inits)

    poses = np.empty((n_inits, len(names), 7))
    for j in range(n_inits):
        poses[j] = poses_at_init(env, inits[j], names)
        print(f"init {j}/{n_inits} settled", flush=True)

    # Shift scalar per pair: max |dp| over movable bodies + anchor bodies.
    d = np.zeros((n_inits, n_inits))
    for a in range(n_inits):
        for b in range(n_inits):
            if a == b:
                continue
            dpos = np.linalg.norm(poses[b, :, :3] - poses[a, :, :3], axis=-1)
            d[a, b] = float(dpos.max())

    verified_ids = sorted(verified)
    # Donors: verified inits, greedy max-min spread over the shift matrix.
    donors = [verified_ids[0]]
    while len(donors) < min(args.n_donors, len(verified_ids)):
        cand = max(verified_ids,
                   key=lambda c: min(d[c, x] for x in donors)
                   if c not in donors else -1)
        if cand in donors:
            break
        donors.append(cand)
    # Queries: per donor, the largest shifts plus a couple of small shifts.
    def picks(dn):
        nonzero = np.nonzero(d[dn] > 1e-9)[0]
        far = nonzero[np.argsort(-d[dn][nonzero])][: args.n_queries // 2]
        near = nonzero[np.argsort(d[dn][nonzero])][: args.n_queries // 4]
        return [int(q) for q in np.r_[far, near] if q != dn]
    queries = sorted({q for dn in donors for q in picks(dn)})
    rec = {
        "suite": args.suite, "task_id": args.task_id, "task": desc,
        "donors": [{"init": i, "ep": int(verified[i])} for i in donors],
        "queries": queries,
        "shift_matrix_max": float(d.max()),
        "per_init_shift_vs_first": {str(i): float(d[i, 0]) for i in range(n_inits)},
    }
    out_dir = pathlib.Path(args.out) / args.suite / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "init_poses.npy", poses)
    (out_dir / "init_shift_matrix.json").write_text(
        json.dumps({"names": names, "movable": movable,
                    "matrix": d.round(4).tolist()}, indent=1))
    (out_dir / "recommended_pairs.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    sys.stdout.flush()
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
