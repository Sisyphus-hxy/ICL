"""Regression coverage for Stage 1 handoff and query-only encoder supervision."""

import unittest

import torch
from torch.nn import functional as F

from .simplified_model import JointTransfer, RGBAction


class SimplifiedTest(unittest.TestCase):
    def test_joint_reencodes_demo_and_backpropagates_query_loss(self):
        torch.manual_seed(41)
        stage1 = RGBAction()
        model = JointTransfer(stage1_weights=stage1.state_dict())
        for name, weights in stage1.state_dict().items():
            self.assertTrue(torch.equal(weights, model.state_dict()[name]), name)
        features = torch.randn(1, 32, 8, 8, 768)
        rgb = torch.randint(256, (1, 128, 128, 3), dtype=torch.uint8)
        proprio = torch.randn(1, 11)
        target = torch.randn(1, 192, 7)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        query, first_z, delta = model.predict(features, rgb, proprio)
        self.assertEqual(delta.count_nonzero().item(), 0)
        self.assertTrue(torch.equal(stage1(features), query))

        F.mse_loss(query, target).backward()
        encoder_grad = model.behavior_encoder.frames.weight.grad
        self.assertIsNotNone(encoder_grad)
        self.assertTrue(torch.isfinite(encoder_grad).all())
        self.assertGreater(encoder_grad.norm().item(), 0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        query, z, delta = model.predict(features, rgb, proprio)
        self.assertFalse(torch.equal(first_z, z))
        self.assertTrue(torch.equal(query, model.decoder(z + delta)))
        # Once the zero head has had one update, the residual path itself also reaches Z_d.
        dz = torch.autograd.grad(delta.square().mean(), z, retain_graph=True)[0]
        self.assertGreater(dz.norm().item(), 0)
        F.mse_loss(query, target).backward()
        for module in (model.observation_encoder.vision[0], model.observation_encoder.robot,
                       model.transfer.project, model.behavior_encoder.frames):
            self.assertGreater(module.weight.grad.norm().item(), 0)


if __name__ == "__main__":
    unittest.main()
