"""Execute decoded plans in the native simulator; query GT scoring is a separate process."""

import argparse
import os
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from .common import E1, B1, OUT, ROOT, read

sys.path.insert(0, str(E1.parent / "e0"))
sys.path.insert(0, str(E1))
from ocbt_core import PoseTracker
from e1_common import resample_trajectory


def execute(task_file, case_index=None):
    job = read(task_file)
    src = ROOT / job["source"]
    cf = job["benchmark"] == "cf"
    scene = None
    if cf:
        import cf_libero as lib

        env, *_ = lib.make_env(job["suite"], job["task_id"], headless=True)
    else:
        sys.path.insert(0, str(B1))
        from prepare_bpp import (
            L as lib,
            native_env,
            obstacle_scene,
            reset_obstacle,
            settle,
        )

        if job["stack"] == "clearance":
            from prepare_clearance import Scene, reset_scene

            scene = Scene(record_images=False)
        elif job["stack"] == "obstacle":
            scene = obstacle_scene()
            reset_scene = reset_obstacle
        env = scene.wrapper if scene else native_env(job["suite"], job["task"])
    try:
        selected = job["cases"] if case_index is None else [job["cases"][case_index]]
        for case in selected:
            dest = task_file.parent / case["leaf"]
            # The reset contract contains only the initial simulator state and geometry.
            with np.load(src / (case["query"] + ".npz")) as f:
                keys = ["init_state", "body_names", "init_obj_poses"]
                if scene:
                    keys += ["post_xyz"]
                if job["stack"] == "clearance":
                    keys += ["layout"]
                initial = {k: f[k] for k in keys}
            for method in job["methods"]:
                target = dest / (method + "_rollout.npz")
                if target.exists():
                    with np.load(target) as done:
                        if str(done["run_id"]) == job["run_id"]:
                            continue
                if cf:
                    env.seed(7)
                    obs = lib.reset_to_init(env, initial["init_state"])
                    cur = lib.eef_pose(obs)
                else:
                    if scene:
                        reset_scene(scene, initial)
                    else:
                        lib.reset_to_state(env, initial["init_state"])
                    settle(env.env)
                    cur = lib.eef_pose(env.env)
                geometry = lib.all_body_poses(env.env, list(initial["body_names"]))
                if not np.allclose(
                    geometry, initial["init_obj_poses"][: len(geometry)], atol=1e-4
                ):
                    raise ValueError("Reset geometry mismatch " + str(task_file))
                if scene and not np.allclose(
                    scene.d.mocap_pos[scene.mocap_id], initial["post_xyz"]
                ):
                    raise ValueError("Post reset mismatch")
                with np.load(dest / (method + ".npz")) as pred:
                    y = pred["relative"]
                r0 = Rotation.from_quat(cur[3:])
                world = np.c_[
                    r0.apply(y[:, :3]) + cur[:3],
                    (r0 * Rotation.from_quat(y[:, 3:7])).as_quat(),
                ]
                cmd = np.where(y[:, 7] > 0, 1.0, -1.0)
                path = resample_trajectory(world, cmd, n=case["cadence"])[0]
                tracker = PoseTracker(path[:, :7].copy(), path[:, 7])
                realized = []
                control = []
                indices = []
                success_steps = []
                clearance = []
                tail = 0
                for step in range(case["budget"]):
                    action, j = tracker.step(cur)
                    if cf:
                        obs, _, done, _ = env.step(action.astype(float))
                        cur = lib.eef_pose(obs)
                        success = bool(done) or lib.check_success(env)
                    else:
                        env.env.step(action.astype(float))
                        cur = lib.eef_pose(env.env)
                        done = False
                        success = lib.check_success(env.env)
                    realized.append(cur.copy())
                    control.append(action.copy())
                    indices.append(j)
                    success_steps.append(bool(success))
                    if scene:
                        clearance.append(scene.surface_clearance(scene.object_geoms))
                    if done:
                        break
                    if tracker.done:
                        tail += 1
                        if tail >= 6:
                            break
                tmp = target.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(
                        f,
                        world=world,
                        grip=cmd,
                        poses=realized,
                        actions=control,
                        indices=indices,
                        success_steps=success_steps,
                        clearance=clearance,
                        run_id=job["run_id"],
                    )
                tmp.replace(target)
                print(
                    case["donor"],
                    case["query"],
                    method,
                    int(any(success_steps)),
                    len(indices),
                    flush=True,
                )
    finally:
        env.close()


def launch(workers):
    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    tasks = sorted((OUT / "evaluation").glob("*/*/*/job.json"))
    if not tasks:
        raise ValueError("Export evaluation plans first")

    jobs = []
    for p in tasks:
        job = read(p)
        if job["stack"] == "clearance":
            jobs.extend((p, i) for i in range(len(job["cases"])))
        else:
            jobs.append((p, None))

    def one(item):
        p, case_index = item
        cf = read(p)["benchmark"] == "cf"
        python = (
            ROOT.parent / "xvla/env/libero/bin/python"
            if cf
            else ROOT.parent / "bpp/env/bpp/bin/python"
        )
        cmd = [str(python), "-u", "-m", "e2.rollout", "--task-file", str(p)]
        if case_index is not None:
            cmd.extend(["--case-index", str(case_index)])
        if not cf:
            cmd = [
                "bash",
                "-c",
                'source bpp/scripts/common.sh && exec "$@"',
                "bpp",
                *cmd,
            ]
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MUJOCO_GL="egl",
            PYNPUT_BACKEND="dummy",
            CUDA_VISIBLE_DEVICES="",
        )
        log_dir = (
            p.parent
            if case_index is None
            else p.parent / read(p)["cases"][case_index]["leaf"]
        )
        with (log_dir / "rollout.log").open("w") as log:
            subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        print("complete", p.parent.relative_to(OUT), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--case-index", type=int)
    a = parser.parse_args()
    if a.task_file:
        execute(a.task_file, a.case_index)
    else:
        launch(a.workers)
