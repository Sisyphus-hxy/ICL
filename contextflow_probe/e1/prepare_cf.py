"""Record independent successful GT action replays using the E0 reset."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0"))
import cf_libero as cf
from cf_record_donor import record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task-id", type=int, default=8)
    parser.add_argument("--out", type=Path, default=HERE / "outputs/cf")
    args = parser.parse_args()
    w, _, _, inits, desc = cf.make_env(args.suite, args.task_id, headless=True)
    dest = args.out / args.suite / cf.task_slug(desc)
    rows, rejected = [], []
    try:
        for idx, ep in sorted(
            cf.load_init_map()[args.suite][desc].items(), key=lambda item: int(item[0])
        ):
            lid = "layout_%02d" % int(idx)
            name = lid + "/demo"
            source = cf.GT_DEMO_CACHE / ("ep_%06d.npz" % ep)
            if not source.is_file():
                rejected.append(dict(episode=ep, reason="missing cache"))
                continue
            # Fixed fixture placements are sampled by reset, outside flattened qpos.
            w.seed(7)
            rec = record(w, inits[int(idx)], cf.episode_actions(ep))
            if not rec["success"]:
                rejected.append(dict(episode=ep, reason="failed replay"))
                continue
            (dest / lid).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dest / (name + ".npz"), **rec, gripper=rec["gripper_qpos"], init_state=inits[int(idx)]
            )
            rows.append(
                dict(name=name, layout=lid, procedure="demo", episode=str(ep), source=str(source))
            )
    finally:
        w.close()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(stack="cf", suite=args.suite, task_id=args.task_id, episodes=rows, rejected=rejected),
            indent=2,
        )
    )
    print(dest, len(rows), "successful episodes", flush=True)


if __name__ == "__main__":
    main()
