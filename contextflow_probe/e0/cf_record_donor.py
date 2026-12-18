"""Record a donor trajectory for E0 in the ContextFlow LIBERO sim.

Replays a cached episode's actions from its verified init state and records
the post-action EEF pose, every oracle body pose, and the gripper channel at
each step. Output npz feeds ``cf_run_e0.py``.

Usage:
    PYTHONPATH=. python cf_record_donor.py \
        --suite libero_spatial --task-id 3 --init-idx 3 --ep 1357 \
        --out outputs/e0/cf
"""

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import cf_libero as cf                                     # noqa: E402
from ocbt_core import detect_windows, ensure_quat_continuity  # noqa: E402


def record(env, init_state, actions, num_steps_wait=10):
    """Replay actions; record post-step eef+body poses. Returns dict or None."""
    e = env.env
    names = list(e.obj_body_id.keys())
    obs = cf.reset_to_init(env, init_state, num_steps_wait)
    init_poses = cf.all_body_poses(e, names)
    eef, objs, gripq, succ = [], [], [], []
    success = False
    for t, a in enumerate(actions):
        obs, _, done, _ = env.step(np.asarray(a, dtype=float))
        eef.append(cf.eef_pose(obs))
        objs.append(cf.all_body_poses(e, names))
        gripq.append(cf.gripper_qpos(obs))
        s = bool(done) or cf.check_success(env)
        succ.append(s)
        success |= s
        if done:
            break
    out = {
        "eef_poses": np.asarray(eef),
        "obj_poses": np.asarray(objs),
        "gripper_qpos": np.asarray(gripq),
        "grip_cmd": np.asarray(actions)[:, 6][: len(eef)],
        "actions": np.asarray(actions)[: len(eef)],
        "body_names": np.asarray(names),
        "init_obj_poses": init_poses,
        "success_per_step": np.asarray(succ),
        "success": success,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--init-idx", type=int, required=True)
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--out", default="outputs/e0/cf")
    ap.add_argument("--num-steps-wait", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    env, task, suite, inits, desc = cf.make_env(args.suite, args.task_id,
                                                seed=args.seed)
    slug = cf.task_slug(desc)
    out_dir = (pathlib.Path(args.out) / args.suite / slug / "donors")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"d{args.init_idx:02d}_ep{args.ep}.npz"

    actions = cf.episode_actions(args.ep)
    rec = record(env, inits[args.init_idx], actions, args.num_steps_wait)
    np.savez(out_path, **rec)

    windows = detect_windows(rec["grip_cmd"])
    meta = {
        "suite": args.suite, "task_id": args.task_id, "task": desc,
        "init_idx": args.init_idx, "episode": args.ep,
        "n_steps": int(len(rec["eef_poses"])), "success": bool(rec["success"]),
        "grip_windows": [list(map(int, w)) for w in windows],
        "body_names": [str(n) for n in rec["body_names"]],
    }
    (out_dir / f"d{args.init_idx:02d}_ep{args.ep}.json").write_text(
        json.dumps(meta, indent=2))
    print(json.dumps(meta))
    sys.stdout.flush()
    import os
    os._exit(0 if rec["success"] else 2)


if __name__ == "__main__":
    main()
