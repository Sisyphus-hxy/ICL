"""Prepare successful native demonstrations or replay-validated obstacle procedures."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e0_ocbt"))
import lib as L
from run_e0 import DUMMY

DATA = HERE.parent / "procedural_demos/outputs"
BENCHMARK = "liberogen_spatial_combination"
TASK = "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin"


class StateEnv(L.ControlEnvForRunner):
    """E0 reset and controller with state-only observations."""

    def prepare_observation(self, raw_obs):
        return raw_obs


def native_env(suite, task):
    return StateEnv(
        str(L.T.bddl_path(suite, task)),
        control_delta=True,
        use_camera_obs=False,
        has_offscreen_renderer=False,
        hard_reset=False,
        ignore_done=True,
    )


def obstacle_scene():
    sys.path[:0] = [str(HERE.parent / "procedural_demos"), str(HERE.parent / "clearance")]
    from scene_lib import SemanticScene, MATERIALS

    return SemanticScene(post_rgba=MATERIALS["plastic"], record_images=False)


def reset_obstacle(scene, rec):
    scene.post_pos = rec["post_xyz"]
    scene.canonical_state = rec["init_state"]
    scene.reset()


def settle(e):
    for _ in range(10):
        e.step(DUMMY)


def prepare(args):
    native = args.kind == "native"
    suite, task = (args.benchmark, args.task) if native else ("procedural_demos", "obstacle")
    dest = args.out / suite / task
    dest.mkdir(parents=True, exist_ok=True)
    rows, rejected = [], []
    if native:
        source = L.T.unseen_hdf5(suite, task)
        with h5py.File(source) as h:
            keys = sorted(h["data"], key=lambda k: int(k.split("_")[-1]))
        w = native_env(suite, task)
    else:
        report = json.loads((DATA / "validation_report.json").read_text())
        keys = [
            r["name"]
            for r in report["demos"]
            if r["name"].startswith("obstacle/") and r["goal_success"]
        ]
        scene = obstacle_scene()
        w = scene.wrapper
    e = w.env
    try:
        for key in keys:
            idx = int(key.split("_")[-1]) if native else None
            if native:
                lid, proc = "layout_%02d" % idx, "demo"
                with h5py.File(source) as h:
                    d = h["data"][key]
                    if not (d["dones"][-1] and d["rewards"][-1] > 0):
                        rejected.append(key)
                        continue
                    fingers = d["obs/gripper_states"][:]
                rec = L.extract_donor(w, suite, task, idx)
                state = rec.pop("states")[0]
                L.reset_to_state(w, state)
                episode = key
            else:
                _, lid, proc = key.split("/")
                source = DATA / (key + ".hdf5")
                with h5py.File(source) as h:
                    d = h["data/demo_0"]
                    states, act = d["states"][:], d["actions"][:]
                    fingers = d["obs/gripper_states"][:]
                    state = states[0]
                    rec = dict(
                        eef_poses=np.c_[d["obs/ee_pos"][:], L.axis_angle_to_quat(d["obs/ee_ori"][:])],
                        grip_cmd=act[:, 6],
                        actions=act,
                        post_xyz=np.array(json.loads(d.attrs["post_xyz"])),
                        transport=d["phases"][:] == b"transport",
                        init_state=state,
                        success=True,
                    )
                    terminal = d["terminal_state"][:]
                reset_obstacle(scene, rec)
                names = list(e.obj_body_id)
                poses = []
                for st in [*states[1:], terminal]:
                    scene.set_state(st)
                    e.sim.forward()
                    poses.append(L.all_body_poses(e, names))
                rec.update(body_names=np.array(names), obj_poses=np.stack(poses))
                reset_obstacle(scene, rec)
                episode = key
            settle(e)
            geom = L.all_body_poses(e, list(rec["body_names"]))
            if not native:
                geom = np.vstack([geom, np.r_[rec["post_xyz"], [0, 0, 0, 1]]])
            rec.update(init_obj_poses=geom, gripper=fingers, init_state=state)
            name = lid + "/" + proc
            (dest / lid).mkdir(exist_ok=True)
            np.savez_compressed(dest / (name + ".npz"), **rec)
            rows.append(
                dict(name=name, layout=lid, procedure=proc, episode=episode, source=str(source))
            )
    finally:
        w.close()
    (dest / "manifest.json").write_text(
        json.dumps(
            dict(stack=args.kind, suite=suite, task=task, episodes=rows, rejected=rejected), indent=2
        )
    )
    print(dest, len(rows), "successful episodes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["native", "obstacle"])
    p.add_argument("--benchmark", default=BENCHMARK)
    p.add_argument("--task", default=TASK)
    p.add_argument("--out", type=Path, default=HERE / "outputs")
    prepare(p.parse_args())
