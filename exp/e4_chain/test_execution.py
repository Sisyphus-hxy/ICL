"""Regression checks for the E4 action and pose interfaces."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from contextflow_probe.e0.ocbt_core import PoseTracker
from e2.data import world_pose
from .data import LEGACY_FRAME, pose_reference, rebase_pose, tracker
from .eval_chain import native_commands


class ExecutionTest(unittest.TestCase):
    def test_grasp_survives_return_to_same_position(self):
        poses = np.tile([0., 0., 0., 0., 0., 0., 1.], (20, 1))
        poses[8:15, 0] = 0.08
        grip = np.full(len(poses), -1.)
        grip[4:16] = 1
        policy = PoseTracker(poses, grip)
        self.assertEqual(policy.step(poses[0])[0][-1], 1.)
        self.assertEqual(policy.trans, [(16, -1.)])
        self.assertEqual(policy.step(poses[0])[0][-1], 1.)
        for _ in range(550):
            action, progress = policy.step(poses[min(policy.j + 1, len(poses) - 1)])
            if action[-1] < 0:
                self.assertGreaterEqual(progress + policy.lookahead, 16)
                break
        else:
            self.fail("Release never fired")
        self.assertEqual(policy.trans, [])

    def test_unreachable_last_release(self):
        poses = np.tile([0., 0., 0., 0., 0., 0., 1.], (4, 1))
        poses[:, 0] = np.arange(len(poses))
        policy = PoseTracker(poses, [1., 1., 1., -1.])
        far = poses[-1].copy()
        far[0] += 1
        self.assertEqual(policy.step(far)[0][-1], -1.)
        self.assertTrue(policy.done)

    def test_pose_frame_round_trip(self):
        origin = np.r_[[.2, -.3, .8], Rotation.from_euler("x", 1.2).as_quat()]
        ref = np.r_[[-.1, .2, .5], Rotation.from_euler("y", -.5).as_quat()]
        relative = np.array([[.04, .02, -.08, 0., 0., 0., 1.],
                             [.15, -.07, .06, 0., 0.6, 0., 0.8]])
        plan = np.zeros((2, 16))
        plan[:, :7] = rebase_pose(relative, origin, ref)
        frame = dict(kind="fixed_train_eef", reference_xyzw=ref.tolist())
        policy = tracker(plan, pose_reference(frame, live_eef=None))
        world = world_pose(relative, origin)
        np.testing.assert_allclose(policy.des[:, :3], world[:, :3], atol=1e-7)
        np.testing.assert_allclose(np.abs((policy.des[:, 3:] * world[:, 3:]).sum(1)), 1.)
        np.testing.assert_array_equal(pose_reference(LEGACY_FRAME, origin), origin)
        with self.assertRaises(ValueError):
            pose_reference({"kind": "unknown"}, origin)

    def test_native_uses_osc_and_signed_grip_on_donor_clock(self):
        plan = np.full((3, 16), 99.)
        plan[:, 8:14] = np.arange(6) + np.array([[0], [1], [2]])
        plan[:, 7] = [-.2, .1, -.3]
        commands, indices = native_commands(plan, 7)
        np.testing.assert_allclose(commands[:, :6], np.arange(6) + np.linspace(0, 2, 7)[:, None])
        np.testing.assert_array_equal(commands[:, -1], [-1, -1, 1, 1, 1, -1, -1])
        np.testing.assert_array_equal(indices, [0, 0, 1, 1, 1, 2, 2])
        with self.assertRaises(ValueError):
            native_commands(plan, 0)


if __name__ == "__main__":
    unittest.main()
