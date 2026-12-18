"""Native E1 resets and on-demand live camera observations. Used inside each simulator environment."""

import hashlib
import random
import sys
from pathlib import Path
import numpy as np
from PIL import Image

from e2.common import ROOT, B1, E1, read


class Simulator:
    def __init__(self, kind):
        self.cf = kind == "cf_sim"
        self.job_path = None
        self.env = None
        self.scene = None
        sys.path.insert(0, str(E1.parent / "e0" if self.cf else B1))
        if self.cf:
            import cf_libero as lib
        else:
            from prepare_bpp import L as lib
        self.lib = lib

    def open(self, job_path):
        # Build a fresh controller for each arm to exclude hidden gripper/controller history.
        np.random.seed(7)
        random.seed(7)
        if self.env is not None:
            self.env.close()
        self.job = read(Path(job_path))
        job = self.job
        self.scene = None
        if self.cf:
            self.env, *_ = self.lib.make_env(
                job["suite"], job["task_id"], headless=True
            )
        else:
            from prepare_bpp import native_env, obstacle_scene, reset_obstacle

            if job["stack"] == "clearance":
                from prepare_clearance import Scene, reset_scene

                self.scene = Scene(record_images=False)
                self.reset_scene = reset_scene
            elif job["stack"] == "obstacle":
                self.scene = obstacle_scene()
                self.reset_scene = reset_obstacle
            self.env = (
                self.scene.wrapper
                if self.scene
                else native_env(job["suite"], job["task"])
            )
        self.job_path = job_path

    def frame(self, obs):
        from robosuite.utils.binding_utils import MjRenderContextOffscreen

        sim = self.env.env.sim
        if sim._render_context_offscreen is None:
            ctx = MjRenderContextOffscreen(sim, device_id=-1)
            ctx.vopt.geomgroup[0] = 0
            ctx.vopt.geomgroup[1] = 1
        size = 256 if self.cf else 128
        cams = [
            sim.render(width=size, height=size, camera_name=c).copy()
            for c in ("agentview", "robot0_eye_in_hand")
        ]
        q = np.asarray(obs["robot0_eef_quat"])
        w = np.clip(q[3], -1.0, 1.0)
        den = np.sqrt(1 - w * w)
        rv = q[:3] * (2 * np.arccos(w) / den) if den > 1e-8 else np.zeros(3)
        state = np.r_[obs["robot0_eef_pos"], rv, obs["robot0_gripper_qpos"]].astype("f")
        if self.cf:
            cams = [
                np.asarray(
                    Image.fromarray(x[::-1, ::-1]).resize(
                        (224, 224), Image.Resampling.BILINEAR
                    )
                )
                for x in cams
            ]
        return (*cams, state)

    def live(self):
        if self.cf:
            return (*self.history[-1], self.job["task"].replace("_", " "))
        return tuple(np.stack(a) for a in zip(*self.history))

    def reset(self, job_path, i):
        self.open(job_path)
        case = self.job["cases"][i]
        with np.load(ROOT / self.job["source"] / (case["query"] + ".npz")) as f:
            keys = ["init_state", "body_names", "init_obj_poses"]
            if self.scene:
                keys += ["post_xyz"]
            if self.job["stack"] == "clearance":
                keys += ["layout"]
            initial = {k: f[k] for k in keys}
        if self.cf:
            self.env.seed(7)
            obs = self.lib.reset_to_init(self.env, initial["init_state"])
            self.history = [self.frame(obs)]
        else:
            if self.scene:
                self.reset_scene(self.scene, initial)
            else:
                self.lib.reset_to_state(self.env, initial["init_state"])
            self.history = []
            for j in range(10):
                obs, *_ = self.env.env.step(np.array([0.0] * 6 + [-1.0]))
                if j >= 8:
                    self.history.append(self.frame(obs))
        geom = self.lib.all_body_poses(self.env.env, list(initial["body_names"]))
        np.testing.assert_allclose(
            geom, initial["init_obj_poses"][: len(geom)], atol=1e-4
        )
        if self.scene:
            np.testing.assert_allclose(
                self.scene.d.mocap_pos[self.scene.mocap_id],
                initial["post_xyz"],
                atol=1e-5,
            )
            self.height = self.scene.object_pos()[2]
        sig = hashlib.sha256()
        for x in self.history[-1]:
            sig.update(np.ascontiguousarray(x).tobytes())
        return self.live(), sig.hexdigest()

    def advance(self, actions):
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite native policy actions")
        poses = []
        clearance = []
        lifted = []
        success = False
        for j, act in enumerate(actions):
            if self.cf:
                obs, _, done, _ = self.env.step(act.tolist())
                success = bool(done) or self.lib.check_success(self.env)
            else:
                obs, *_ = self.env.env.step(act)
                success = self.lib.check_success(self.env.env)
            poses.append(np.r_[obs["robot0_eef_pos"], obs["robot0_eef_quat"]])
            if self.scene:
                clearance.append(self.scene.surface_clearance(self.scene.object_geoms))
                lifted.append(self.scene.object_pos()[2] > self.height + 0.035)
            if success:
                break
            if j >= len(actions) - (1 if self.cf else 2):
                self.history.append(self.frame(obs))
                self.history = self.history[-2:]
        return (
            self.live(),
            bool(success),
            np.asarray(poses),
            np.asarray(clearance),
            np.asarray(lifted),
        )
