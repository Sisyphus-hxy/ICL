"""Independent scripted episodes for the crossed layout/procedure test."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

from prepare_bpp import HERE, L, settle

sys.path.insert(0, str(HERE.parent / "procedural_constraints"))
from generate import Scene, set_layout

DATA = HERE.parent / "procedural_constraints/data/minimal"


def reset_scene(scene, rec):
    scene.canonical_state = rec["init_state"]
    set_layout(scene, str(rec["layout"]), rec["post_xyz"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "outputs")
    args = p.parse_args()
    task = "obstacle_clearance"
    dest = args.out / "procedural_constraints" / task
    dest.mkdir(parents=True, exist_ok=True)
    validation = json.loads((DATA / "replay_validation.json").read_text())
    checks = json.loads((DATA / "pair_validation.json").read_text())["checks"]
    rows, rejected = [], []
    scene = Scene(record_images=False)
    try:
        for row in validation["reports"]:
            prefix, layout, proc = row["name"].split("/")
            if prefix != task:
                continue
            if not (row["goal_success"] and row["valid"] and checks[prefix + "/" + layout]["valid"]):
                rejected.append(row["name"])
                continue
            source = DATA / (row["name"] + ".hdf5")
            with h5py.File(source) as f:
                d = f["data/demo_0"]
                states, act = d["states"][:], d["actions"][:]
                rec = dict(
                    layout=layout,
                    post_xyz=np.array(json.loads(d.attrs["obstacle_position"])),
                    init_state=states[0],
                    actions=act,
                    grip_cmd=act[:, 6],
                    success=True,
                    eef_poses=np.c_[d["obs/ee_pos"][:], L.axis_angle_to_quat(d["obs/ee_ori"][:])],
                    gripper=d["obs/gripper_states"][:],
                    transport=d["phases"][:] == b"transport",
                    gt_clearance=float(d.attrs["object_min_clearance_m"]),
                )
                terminal = d["terminal_state"][:]
            reset_scene(scene, rec)
            names = list(scene.env.obj_body_id)
            poses = []
            for st in [*states[1:], terminal]:
                scene.env.sim.set_state_from_flattened(st)
                scene.env.sim.forward()
                poses.append(L.all_body_poses(scene.env, names))
            reset_scene(scene, rec)
            settle(scene.env)
            geom = L.all_body_poses(scene.env, names)
            rec.update(
                body_names=np.array(names),
                obj_poses=np.stack(poses),
                init_obj_poses=np.vstack([geom, np.r_[rec["post_xyz"], [0, 0, 0, 1]]]),
            )
            name = layout + "/" + proc
            (dest / layout).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest / (name + ".npz"), **rec)
            rows.append(
                dict(name=name, layout=layout, procedure=proc, episode=row["name"], source=str(source))
            )
    finally:
        scene.close()
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(
                stack="clearance",
                suite="procedural_constraints",
                task=task,
                episodes=rows,
                rejected=rejected,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
