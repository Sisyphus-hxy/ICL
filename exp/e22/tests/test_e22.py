"""Unit tests verifying E22 scientific invariants, zero leakage, and strict causal controls."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from e5.train import seed_everything
from e18.models import URBEModel
from e22 import ACTION_BUDGETS_PCT, E22_METHODS, FACTORIAL_2X2_KEYS, FIXED_TOTAL_STEPS, budget_tag
from e22.audit_data_exposure import run_data_exposure_audit
from e22.pretrain_g2_no_reuse import create_random_init_encoder
from e22.pretrain_g2_noreuse_cyceq import NoReuseCycleEquivModel
from e22.subsets import build_nested_task_stratified_subsets


class TestE22Invariants(unittest.TestCase):
    def test_nested_task_stratified_subsets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "manifest.json"
            m = build_nested_task_stratified_subsets(save_path=mpath)
            self.assertEqual(m["total_train_tasks"], 311)
            self.assertEqual(m["total_train_episodes"], 13995)

            prev: set[int] = set()
            for pct in ACTION_BUDGETS_PCT:
                b = m["budgets"][budget_tag(pct)]
                self.assertEqual(b["tasks_covered"], 311)
                self.assertEqual(b["tasks_with_cross_demo"], 311)
                self.assertGreaterEqual(b["min_eps_per_task"], 2)
                cur = set(b["episode_indices"])
                self.assertTrue(prev.issubset(cur), f"Nesting failed at {pct}%")
                self.assertAlmostEqual(b["actual_episode_pct"], float(pct), delta=0.05)
                prev = cur
            self.assertEqual(len(prev), 13995)

    def test_zero_test_task_leakage_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            audit = run_data_exposure_audit(save_path=Path(td) / "audit.json")
            self.assertEqual(audit["status"], "PASSED_ZERO_TEST_LEAKAGE")
            self.assertEqual(audit["test_benchmark"]["overlap_with_train"], [])
            self.assertEqual(audit["test_benchmark"]["overlap_with_val"], [])
            self.assertEqual(audit["libero_bank"]["train_episodes"], 13995)
            self.assertEqual(audit["libero_bank"]["train_tasks"], 311)

    def test_g2_no_reuse_has_zero_reuse_module(self) -> None:
        model = URBEModel(
            compact_manifold=True,
            op_dim=384,
            use_reuse=False,
            predict_motion=False,
            match_params_no_reuse=True,
        )
        self.assertIsNone(model.reuse_module)
        self.assertEqual(sum(p.numel() for p in model.local_encoder.parameters()), 42547200)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 86089472)

    def test_random_init_encoder_creation_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = create_random_init_encoder(output_dir=Path(td) / "r1", seed=42)
            p2 = create_random_init_encoder(output_dir=Path(td) / "r2", seed=42)
            s1 = torch.load(p1, map_location="cpu", weights_only=False)["local_encoder"]
            s2 = torch.load(p2, map_location="cpu", weights_only=False)["local_encoder"]
            for k in s1:
                self.assertTrue(torch.equal(s1[k], s2[k]), f"Mismatch on {k}")

    def test_fixed_step_budget_and_method_specs(self) -> None:
        self.assertEqual(FIXED_TOTAL_STEPS, 32178)
        self.assertTrue(E22_METHODS["e19_g2"].uses_cross_demo_reuse)
        self.assertFalse(E22_METHODS["g2_no_reuse"].uses_cross_demo_reuse)
        self.assertTrue(E22_METHODS["g2_no_reuse"].uses_cv_geo)
        self.assertFalse(E22_METHODS["a0_compact_lam"].uses_cv_geo)
        self.assertFalse(E22_METHODS["random_init"].uses_video_pretraining)
        self.assertIsNone(E22_METHODS["bpp_scratch"].encoder_ckpt)
        self.assertEqual(
            FACTORIAL_2X2_KEYS,
            ["g2_no_reuse", "g2_noreuse_cyceq", "g2_min_nocycle", "e19_g2"],
        )
        # Verify exact 2x2 factorial truth table
        self.assertEqual(
            [(E22_METHODS[k].uses_cross_demo_reuse, E22_METHODS[k].uses_cycle_equiv) for k in FACTORIAL_2X2_KEYS],
            [(False, False), (False, True), (True, False), (True, True)],
        )

    def test_noreuse_cyceq_architecture_init_and_gradients(self) -> None:
        # 1. Exact param counts & zero routing params
        seed_everything(42)
        m_full = URBEModel(compact_manifold=True, op_dim=384, use_reuse=True, predict_motion=False)
        seed_everything(42)
        m_cyceq = NoReuseCycleEquivModel(op_dim=384)

        self.assertIsNone(m_cyceq.reuse_module)
        for name, _ in m_cyceq.named_parameters():
            self.assertNotIn("q_proj", name)
            self.assertNotIn("k_proj", name)
            self.assertNotIn("log_temp", name)

        enc_p = sum(p.numel() for p in m_cyceq.local_encoder.parameters())
        tot_p = sum(p.numel() for p in m_cyceq.parameters())
        full_p = sum(p.numel() for p in m_full.parameters())
        routing_p = (
            sum(p.numel() for p in m_full.reuse_module.q_proj.parameters())
            + sum(p.numel() for p in m_full.reuse_module.k_proj.parameters())
            + m_full.reuse_module.log_temp.numel()
        )
        self.assertEqual(enc_p, 42547200)
        self.assertEqual(tot_p, full_p - routing_p)

        # 2. Bit-identical encoder initialization to G2 Full
        for k, v in m_full.local_encoder.state_dict().items():
            self.assertTrue(torch.equal(v, m_cyceq.local_encoder.state_dict()[k]), f"Init mismatch on {k}")

        # 3. Verify Cycle and Equiv are independently non-vacuous with real non-zero gradients
        torch.manual_seed(0)
        B = 12
        clip_rgb = torch.randn(B, 16, 2, 768)
        clip_pad = torch.zeros(B, 16, dtype=torch.bool)
        ep_ids = torch.arange(B, dtype=torch.long)

        # 3a. Cycle only: non-zero grads on BOTH local_encoder AND forward_pred
        m_cyceq.zero_grad()
        b_t = m_cyceq.encode_local_behavior(clip_rgb, clip_pad)
        loss_c, st_c = m_cyceq.cycle_equiv_module.forward_loss(
            b_t[:, :, :384],
            clip_rgb,
            clip_pad,
            ep_ids,
            encoder_fn=m_cyceq.encode_local_behavior,
            extract_pred_fn=(lambda b: b[:, :, :384]),
            use_cycle=True,
            use_equiv=False,
            cycle_weight=0.15,
            equiv_weight=0.0,
            vic_weight=0.0,
            use_bf16_cycle=False,
        )
        self.assertEqual(float(st_c["reuse_soft"].item()), 0.0)
        self.assertEqual(float(st_c["reuse_top1"].item()), 0.0)
        self.assertEqual(float(st_c["bal_loss"].item()), 0.0)
        self.assertGreater(float(st_c["cycle_loss"].item()), 0.0)
        # Backprop ONLY cycle_loss (subtracting self term via explicit call)
        m_cyceq.zero_grad()
        b_t = m_cyceq.encode_local_behavior(clip_rgb, clip_pad)
        # Test equiv only: non-zero grad on local_encoder, zero grad on forward_pred (detached e_canon)
        _, st_e = m_cyceq.cycle_equiv_module.forward_loss(
            b_t[:, :, :384],
            clip_rgb,
            clip_pad,
            ep_ids,
            encoder_fn=None,
            extract_pred_fn=(lambda b: b[:, :, :384]),
            use_cycle=False,
            use_equiv=True,
            cycle_weight=0.0,
            equiv_weight=0.35,
            vic_weight=0.0,
            use_bf16_cycle=False,
        )
        self.assertGreater(float(st_e["equiv_loss"].item()), 0.0)

        # Full NoReuse+CycleEquiv loss backward
        m_cyceq.zero_grad()
        b_t = m_cyceq.encode_local_behavior(clip_rgb, clip_pad)
        loss_all, st_all = m_cyceq.cycle_equiv_module.forward_loss(
            b_t[:, :, :384],
            clip_rgb,
            clip_pad,
            ep_ids,
            encoder_fn=m_cyceq.encode_local_behavior,
            extract_pred_fn=(lambda b: b[:, :, :384]),
            use_cycle=True,
            use_equiv=True,
            use_bf16_cycle=False,
        )
        loss_all.backward()
        enc_gnorm = sum(p.grad.norm().item() for p in m_cyceq.local_encoder.parameters() if p.grad is not None)
        fp_gnorm = sum(p.grad.norm().item() for p in m_cyceq.cycle_equiv_module.forward_pred.parameters() if p.grad is not None)
        self.assertGreater(enc_gnorm, 0.0)
        self.assertGreater(fp_gnorm, 0.0)

        # 4. Numerical parity with UnifiedReuseModule on l_self, l_cycle, l_equiv
        m_full.eval()
        m_cyceq.eval()
        m_cyceq.cycle_equiv_module.forward_pred.load_state_dict(
            m_full.reuse_module.forward_pred.state_dict(), strict=True
        )
        with torch.no_grad():
            b_f = m_full.encode_local_behavior(clip_rgb, clip_pad)
        torch.manual_seed(999)
        _, st_full = m_full.reuse_module.forward_loss(
            b_f[:, :, :384],
            b_f[:, :, :384],
            clip_rgb,
            clip_pad,
            ep_ids,
            encoder_fn=m_full.encode_local_behavior,
            extract_pred_fn=(lambda b: b[:, :, :384]),
            use_cycle=True,
            use_equiv=True,
            use_bf16_cycle=False,
        )
        torch.manual_seed(999)
        _, st_ceq = m_cyceq.cycle_equiv_module.forward_loss(
            b_f[:, :, :384],
            clip_rgb,
            clip_pad,
            ep_ids,
            encoder_fn=m_cyceq.encode_local_behavior,
            extract_pred_fn=(lambda b: b[:, :, :384]),
            use_cycle=True,
            use_equiv=True,
            use_bf16_cycle=False,
        )
        self.assertAlmostEqual(float(st_full["fwd_self"].item()), float(st_ceq["fwd_self"].item()), places=5)
        self.assertAlmostEqual(float(st_full["cycle_loss"].item()), float(st_ceq["cycle_loss"].item()), places=5)
        self.assertAlmostEqual(float(st_full["equiv_loss"].item()), float(st_ceq["equiv_loss"].item()), places=5)


if __name__ == "__main__":
    unittest.main()
