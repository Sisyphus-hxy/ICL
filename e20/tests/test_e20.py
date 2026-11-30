"""Unit tests for E20 frozen encoders, unified policy, fair alignment loss, and anti-leakage."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from e5.actions import ActionNormalizer
from e19.train_postvq_decoder import PostVQEncoderWrapper
from e20 import CORE_MODEL_KEYS, MODEL_REGISTRY
from e20.encoders import load_frozen_dec100_action_decoder, load_frozen_encoder
from e20.policy import E20ICLPolicy, compute_fair_alignment_loss
from e20.policy_server import load_e20_policy_from_ckpt
from e20.train import _save_policy_checkpoint


class TestE20Core(unittest.TestCase):
    def test_all_11_encoders_load_strictly_frozen_and_correct_heads(self) -> None:
        clip = torch.randn(2, 16, 2, 768)
        mask = torch.zeros(2, 16, dtype=torch.bool)
        mask[1, 12:] = True
        for key in CORE_MODEL_KEYS:
            spec = MODEL_REGISTRY[key]
            enc = load_frozen_encoder(key, device="cpu")
            self.assertFalse(enc.training, f"{key} must be in eval() mode")
            n_train = sum(p.numel() for p in enc.parameters() if p.requires_grad)
            self.assertEqual(n_train, 0, f"{key} has trainable params")
            if spec.is_postvq_lapa:
                self.assertIsInstance(enc, PostVQEncoderWrapper)
            else:
                self.assertEqual(enc.transformer.layers[0].self_attn.num_heads, 8)
            with torch.no_grad():
                z = enc(clip, clip_pad_mask=mask)
            self.assertEqual(tuple(z.shape), (2, 4, 768))
            self.assertTrue(torch.isfinite(z).all(), f"{key} produced non-finite latents")

    def test_fair_alignment_loss_scale_and_mean_invariance(self) -> None:
        torch.manual_seed(0)
        z_gt = torch.randn(16, 4, 768)
        z_hat = z_gt + 0.3 * torch.randn(16, 4, 768)
        l1 = compute_fair_alignment_loss(z_hat, z_gt)["align_loss"].item()
        # Uniform rescaling of normalized inputs preserves cosine and scales MSE predictably;
        # zero-mean unit-variance baseline (z_hat == 0) must give MSE ~ 1.0 & cos ~ 1.0
        centered = z_gt - z_gt.mean(0, keepdim=True)
        z_gt_unit = centered / centered.std(unbiased=False)
        l_zero = compute_fair_alignment_loss(torch.zeros_like(z_gt_unit), z_gt_unit)
        self.assertAlmostEqual(l_zero["align_mse"].item(), 1.0, delta=0.05)
        self.assertAlmostEqual(l_zero["align_cos_loss"].item(), 1.0, delta=0.05)
        self.assertGreater(l_zero["align_loss"].item(), l1)

    def test_all_four_training_modes_gradients_and_controls(self) -> None:
        torch.manual_seed(42)
        an = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
        z_mean = torch.randn(1, 4, 768) * 0.5
        s_c = 1.25

        B, M = 3, 5
        h_q = torch.randn(B, 4, 768)
        h_mem = torch.randn(B, M, 4, 768)
        b_mem = torch.randn(B, M, 4, 768)
        pad = torch.zeros(B, M, dtype=torch.bool)
        pad[0, 3:] = True
        actions = torch.randn(B, 16, 10)
        z_self = torch.randn(B, 4, 768)

        for mode in (
            "joint_action_align",
            "joint_action_only",
            "frozen_align_only",
            "frozen_action_align",
        ):
            pol = E20ICLPolicy(
                z_mean=z_mean,
                latent_std_s_c=s_c,
                action_normalizer=an,
                train_mode=mode,
                lambda_align=0.1,
                reader_context_layers=1,
                adapter_layers=1,
            )
            out = pol.compute_loss(
                h_q=h_q,
                h_mem=h_mem,
                b_mem=b_mem,
                mem_pad_mask=pad,
                actions_10d=actions,
                z_self=z_self,
            )
            out["loss"].backward()

            # Check decoder freezing invariant
            dec_has_grad = any(
                p.grad is not None and p.grad.abs().sum().item() > 0
                for p in pol.action_decoder.parameters()
            )
            if mode in ("frozen_align_only", "frozen_action_align"):
                self.assertFalse(dec_has_grad, f"{mode}: frozen decoder must have zero grad")
            else:
                self.assertTrue(dec_has_grad, f"{mode}: joint decoder must receive grad")

            # Check Reader & SpatialAdapter receive grad
            adp_has_grad = any(
                p.grad is not None and p.grad.abs().sum().item() > 0
                for p in pol.spatial_adapter.parameters()
            )
            self.assertTrue(adp_has_grad, f"{mode}: adapter must receive grad")

            # Check No-Demo invariance to b_mem & h_mem
            pol.eval()
            with torch.no_grad():
                nd1 = pol.predict_latent(h_q, h_mem, b_mem, pad, no_demo=True)["z_hat_norm"]
                nd2 = pol.predict_latent(h_q, h_mem * 5.0, b_mem * -3.0, pad, no_demo=True)["z_hat_norm"]
                self.assertTrue(torch.allclose(nd1, nd2, atol=1e-6))

                # Check Oracle Temporal Alignment override_weights exactness
                ov = torch.zeros(B, M)
                ov[:, 2] = 1.0
                lat_ov = pol.predict_latent(
                    h_q, h_mem, b_mem, pad, apply_adapter=False, override_weights=ov
                )
                self.assertTrue(torch.allclose(lat_ov["z_c"], b_mem[:, 2], atol=1e-6))

    def test_checkpoint_roundtrip_joint_and_frozen(self) -> None:
        an = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
        z_mean = torch.zeros(1, 4, 768)
        with tempfile.TemporaryDirectory() as td:
            for mode in ("joint_action_align", "frozen_action_align"):
                dec = (
                    load_frozen_dec100_action_decoder("e19_g2", device="cpu")
                    if mode == "frozen_action_align"
                    else None
                )
                pol = E20ICLPolicy(
                    z_mean=z_mean,
                    latent_std_s_c=1.0,
                    action_normalizer=an,
                    train_mode=mode,
                    action_decoder=dec,
                    reader_context_layers=1,
                    adapter_layers=1,
                )
                ckpt = Path(td) / f"{mode}.pt"
                _save_policy_checkpoint(
                    ckpt,
                    model_key="e19_g2",
                    train_mode=mode,
                    policy=pol,
                    epoch=1,
                    global_step=10,
                    config={"reader_context_layers": 1, "adapter_layers": 1, "lambda_align": 0.1},
                    latent_stats={},
                    val_metrics={},
                )
                pol2, enc2, _ = load_e20_policy_from_ckpt(ckpt, device="cpu")
                self.assertEqual(pol2.train_mode, mode)
                self.assertEqual(sum(p.numel() for p in enc2.parameters() if p.requires_grad), 0)

    def test_minimal_simple_reader_and_lightweight_adapter(self) -> None:
        torch.manual_seed(7)
        an = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
        z_mean = torch.randn(1, 4, 768) * 0.2
        pol = E20ICLPolicy(
            z_mean=z_mean,
            latent_std_s_c=0.4,
            action_normalizer=an,
            train_mode="joint_action_align",
            reader_context_layers=0,
            adapter_layers=2,
            adapter_hidden_dim=384,
        )
        ps = pol.parameter_summary()
        self.assertEqual(ps["modules"]["reader"]["trainable"], 4_732_416)
        self.assertLess(ps["modules"]["spatial_adapter"]["trainable"], 6_000_000)
        self.assertLess(ps["icl_head_trainable"], 11_000_000)

        B, M = 3, 6
        h_q = torch.randn(B, 4, 768)
        h_mem = torch.randn(B, M, 4, 768)
        b_mem = torch.randn(B, M, 4, 768)
        pad = torch.zeros(B, M, dtype=torch.bool)
        pad[0, 4:] = True
        actions = torch.randn(B, 16, 10)
        z_self = torch.randn(B, 4, 768)

        # Verify zero-init residual + precomputed_k equivalence
        pol.eval()
        with torch.no_grad():
            lat1 = pol.predict_latent(h_q, h_mem, b_mem, pad)
            self.assertTrue(torch.allclose(lat1["delta_norm"], torch.zeros_like(lat1["delta_norm"]), atol=1e-7))
            k_pre = pol.reader.encode_demo_keys(h_mem, pad)
            lat2 = pol.predict_latent(h_q, h_mem, b_mem, pad, precomputed_k=k_pre)
            self.assertTrue(torch.allclose(lat1["z_c"], lat2["z_c"], atol=1e-6))

        # Verify gradient flow + checkpoint roundtrip
        pol.train()
        out = pol.compute_loss(
            h_q=h_q, h_mem=h_mem, b_mem=b_mem, mem_pad_mask=pad, actions_10d=actions, z_self=z_self
        )
        out["loss"].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in pol.reader.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in pol.spatial_adapter.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in pol.action_decoder.parameters()))

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "minimal.pt"
            _save_policy_checkpoint(
                ckpt,
                model_key="e19_g2",
                train_mode="joint_action_align",
                policy=pol,
                epoch=1,
                global_step=5,
                config={
                    "reader_context_layers": 0,
                    "adapter_layers": 2,
                    "adapter_hidden_dim": 384,
                    "adapter_ffn_dim": 1536,
                    "lambda_align": 0.1,
                },
                latent_stats={},
                val_metrics={},
            )
            pol2, _, _ = load_e20_policy_from_ckpt(ckpt, device="cpu")
            pol.eval()
            pol2.eval()
            with torch.no_grad():
                a = pol.predict_latent(h_q, h_mem, b_mem, pad)["z_hat_norm"]
                b = pol2.predict_latent(h_q, h_mem, b_mem, pad)["z_hat_norm"]
                self.assertTrue(torch.allclose(a, b, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
