"""Automated unit tests for E30 cross-benchmark transfer invariants."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from e5.actions import action_10d_to_7d, action_7d_to_10d
from e21 import ARCH_REGISTRY
from e21.policy import build_e21_policy
from e29.train_downstream import load_frozen_e29_local_encoder
from e30 import CELLS, SEEDS, e29_encoder_ckpt
from e30.cache_rlbench import compute_rlbench_physical_actions_7d_10d, fit_robust_action_normalizer
from e30.eval_rlbench_cl import delta_7d_to_rlbench_ik_8d


class TestE30Invariants(unittest.TestCase):
    def test_frozen_e29_encoders_and_shape(self) -> None:
        for cell in CELLS:
            for seed in SEEDS:
                enc = load_frozen_e29_local_encoder(e29_encoder_ckpt(cell, seed), device="cpu")
                self.assertEqual(sum(p.numel() for p in enc.parameters() if p.requires_grad), 0)
                with torch.no_grad():
                    y = enc(torch.zeros(2, 16, 2, 768))
                self.assertEqual(tuple(y.shape), (2, 4, 768))

    def test_rlbench_action_roundtrip_and_ik_conversion(self) -> None:
        rng = np.random.default_rng(7)
        T = 20
        pos = np.cumsum(rng.normal(0.0, 0.008, size=(T, 3)), axis=0)
        rots = Rotation.random(T, random_state=7)
        quats = rots.as_quat()
        gp = np.concatenate([pos, quats], axis=-1).astype(np.float32)
        gopen = np.where(np.arange(T) % 2 == 0, 1.0, -1.0).astype(np.float32)

        a7, a10 = compute_rlbench_physical_actions_7d_10d(gp, gopen)
        norm = fit_robust_action_normalizer(a10)
        a10_rt = norm.unnormalize(norm.normalize(torch.from_numpy(a10))).numpy()
        a7_rt = action_10d_to_7d(a10_rt)

        # Verify position delta round-trip < 1e-5
        self.assertLess(float(np.max(np.abs(a7_rt[:-1, :3] - a7[:-1, :3]))), 1e-5)
        # Verify rotation matrix round-trip < 1e-4
        for t in range(T - 1):
            a8 = delta_7d_to_rlbench_ik_8d(a7_rt[t], max_dpos_m=1.0, max_drot_rad=10.0)
            p_pred = gp[t, :3] + a8[:3]
            r_pred = Rotation.from_quat(a8[3:7]) * Rotation.from_quat(gp[t, 3:7])
            self.assertLess(float(np.max(np.abs(p_pred - gp[t + 1, :3]))), 1e-4)
            rot_err = (r_pred * Rotation.from_quat(gp[t + 1, 3:7]).inv()).magnitude()
            self.assertLess(float(rot_err), 1e-4)

    def test_bit_identical_policy_init_for_a_and_b(self) -> None:
        z_mean = torch.zeros(4, 768)
        an = fit_robust_action_normalizer(np.zeros((10, 10), dtype=np.float32))
        torch.manual_seed(142)
        p1 = build_e21_policy(
            arch_key="X_Res_Vis",
            z_mean=z_mean,
            latent_std_s_c=1.0,
            action_normalizer=an,
            lambda_align=ARCH_REGISTRY["X_Res_Vis"].default_lambda_align,
        )
        torch.manual_seed(142)
        p2 = build_e21_policy(
            arch_key="X_Res_Vis",
            z_mean=z_mean,
            latent_std_s_c=1.0,
            action_normalizer=an,
            lambda_align=ARCH_REGISTRY["X_Res_Vis"].default_lambda_align,
        )
        for (k1, v1), (k2, v2) in zip(p1.state_dict().items(), p2.state_dict().items()):
            self.assertEqual(k1, k2)
            self.assertTrue(torch.equal(v1, v2), f"Init mismatch on {k1}")


if __name__ == "__main__":
    unittest.main()
