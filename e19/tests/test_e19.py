"""Unit tests for E19 controlled models, stop-grad cycle, pool modes, MoCo/Online-RT queues, NSVQ & CycleMimic-NCE."""

import unittest

import torch

from e19.models_e19 import CycleMimicInfoNCEModel, E19URBEModel, LAPANSVQModel


class TestE19Models(unittest.TestCase):
    def test_parameter_alignment(self):
        m_urbe = E19URBEModel(compact_manifold=True, use_reuse=True)
        m_pres = E19URBEModel(compact_manifold=True, preserve_res_rank=True, use_reuse=True)
        m_lapa = LAPANSVQModel(codebook_size=16, code_dim=128, fdm_hidden=1920)
        m_cyc = CycleMimicInfoNCEModel(op_dim=384, fdm_hidden=1408)

        enc_counts = [sum(p.numel() for p in m.local_encoder.parameters()) for m in (m_urbe, m_pres, m_lapa, m_cyc)]
        self.assertEqual(len(set(enc_counts)), 1)
        self.assertAlmostEqual(enc_counts[0] / 1e6, 42.55, delta=0.1)

    def test_stop_grad_encoder_cycle_only_trains_predictor(self):
        """Crucial Pillar 2 check: cycle_stop_grad_encoder must send ZERO grad to local_encoder from L_cycle,
        while sending NON-ZERO grad to reuse_module.forward_pred!"""
        torch.manual_seed(0)
        m = E19URBEModel(use_reuse=True, cycle_stop_grad_encoder=True, top_k_donors=4)
        B = 8
        rgb = torch.randn(B, 16, 2, 768)
        mask = torch.zeros(B, 16, dtype=torch.bool)
        ep_ids = torch.arange(B)

        # Isolate cycle loss directly by detaching z_reuse input
        with torch.no_grad():
            b_t = m.encode_local_behavior(rgb, mask)
        z_det = b_t[:, :, :384].detach()
        m.zero_grad()
        loss, st = m.reuse_module.forward_loss(
            z_det, z_det, rgb, mask, ep_ids,
            encoder_module=m.local_encoder,
            extract_pred_fn=lambda b: b[:, :, :384],
            use_cycle=True, use_equiv=False,
        )
        loss.backward()
        enc_grad_sum = sum(p.grad.abs().sum().item() for p in m.local_encoder.parameters() if p.grad is not None)
        pred_grad_sum = sum(p.grad.abs().sum().item() for p in m.reuse_module.forward_pred.parameters() if p.grad is not None)
        self.assertEqual(enc_grad_sum, 0.0, "Encoder received gradient from stop-grad cycle!")
        self.assertGreater(pred_grad_sum, 0.0, "Forward predictor received ZERO gradient from stop-grad cycle!")
        self.assertTrue(all(p.requires_grad for p in m.local_encoder.parameters()), "Encoder requires_grad not restored!")

    def test_pool_selection_modes_and_compute_pad(self):
        torch.manual_seed(1)
        B = 16
        rgb = torch.randn(B, 16, 2, 768)
        mask = torch.zeros(B, 16, dtype=torch.bool)
        ep_ids = torch.arange(B)
        u_vid = torch.randn(B, 64)

        for mode, pool_sz in [
            ("video_high_match", 6),
            ("video_low_match_pruned", None),
            ("anti_scene", 6),
            ("pro_scene", 6),
            ("compute_padded", 4),
        ]:
            m = E19URBEModel(
                use_reuse=True, top_k_donors=4, donor_pool_size=pool_sz,
                pool_selection_mode=mode, prune_top_k=4, compute_pad_size=16,
            )
            b_t = m.encode_local_behavior(rgb, mask)
            z = b_t[:, :, :384]
            l, st = m.reuse_module.forward_loss(z, z, rgb, mask, ep_ids, video_match_desc=u_vid)
            l.backward()
            self.assertTrue(torch.isfinite(l).item(), f"Non-finite loss for mode={mode}")

    def test_moco_online_rt_and_confidence_filter(self):
        torch.manual_seed(2)
        B = 8
        rgb = torch.randn(B, 16, 2, 768)
        mask = torch.zeros(B, 16, dtype=torch.bool)
        ep_ids = torch.arange(B)

        # MoCo queue + soft_median confidence filter
        m = E19URBEModel(
            use_reuse=True, top_k_donors=4, queue_mode="moco", memory_queue_size=16,
            moco_momentum=0.99, confidence_filter_mode="soft_median", pred_v0_dropout=0.3,
        )
        for step in range(1, 4):
            b_t = m.encode_local_behavior(rgb, mask)
            z = b_t[:, :, :384]
            moco_enq = m.encode_moco_keys_and_z(rgb, mask)
            l, st = m.reuse_module.forward_loss(z, z, rgb, mask, ep_ids + 100 * step, moco_enqueue_data=moco_enq, step=step)
            l.backward()
            m.zero_grad()
            m.update_moco()
        self.assertEqual(int(m.reuse_module.queue_filled.item()), 16)
        self.assertGreater(float(st["n_valid_donors"].item()), B)

        # Online-RT extra donors
        m_rt = E19URBEModel(use_reuse=True, top_k_donors=4, queue_mode="online_rt", memory_queue_size=12)
        b_t = m_rt.encode_local_behavior(rgb, mask)
        z = b_t[:, :, :384]
        ex = (torch.randn(12, 256), torch.randn(12, 4 * 384), torch.arange(100, 112), None)
        l_rt, st_rt = m_rt.reuse_module.forward_loss(z, z, rgb, mask, ep_ids, extra_donors=ex)
        l_rt.backward()
        self.assertGreater(float(st_rt["n_valid_donors"].item()), B)

    def test_lapa_nsvq_and_cyclemimic_nce(self):
        torch.manual_seed(3)
        B = 8
        rgb = torch.randn(B, 16, 2, 768)
        mask = torch.zeros(B, 16, dtype=torch.bool)
        ep_ids = torch.arange(B)

        lapa = LAPANSVQModel(codebook_size=16, code_dim=64, fdm_hidden=256)
        b_l = lapa.encode_local_behavior(rgb, mask)
        ll, stl = lapa.compute_loss(b_l, rgb, mask)
        ll.backward()
        self.assertGreater(float(stl["vq_perplexity"].item()), 1.0)
        self.assertGreater(lapa.vq.codebook.grad.abs().sum().item(), 0.0)

        cyc = CycleMimicInfoNCEModel(op_dim=384, fdm_hidden=256)
        b_c = cyc.encode_local_behavior(rgb, mask)
        lc, stc = cyc.compute_loss(b_c, rgb, mask, ep_ids, do_cycle=True)
        lc.backward()
        self.assertTrue(torch.isfinite(lc).item())
        self.assertIn("cyc_nce", stc)


if __name__ == "__main__":
    unittest.main()
