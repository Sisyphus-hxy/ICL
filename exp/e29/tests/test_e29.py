"""Unit tests for E29 2x2 Behavioral Representation Learning invariants."""

from __future__ import annotations

import unittest

import torch

from e5.actions import ActionNormalizer
from e21.policy import build_e21_policy
from e29 import CELL_ORDER, CELL_SPECS, EMBED_DIM, LOCAL_WINDOW_LEN, NUM_BEHAVIOR_TOKENS, OP_DIM
from e29.model import DirectedCompatibilityHead, E29BehaviorModel


class TestE29Invariants(unittest.TestCase):
    def test_bit_identical_encoder_init_across_2x2(self) -> None:
        models = {
            k: E29BehaviorModel(
                use_reuse=CELL_SPECS[k].use_reuse,
                use_compat=CELL_SPECS[k].use_compat,
                init_seed=42,
            )
            for k in CELL_ORDER
        }
        ref_sd = models["A_base"].local_encoder.state_dict()
        for k in CELL_ORDER[1:]:
            sd = models[k].local_encoder.state_dict()
            self.assertEqual(set(ref_sd.keys()), set(sd.keys()))
            for pname in ref_sd:
                self.assertTrue(
                    torch.equal(ref_sd[pname], sd[pname]),
                    f"LocalBehaviorEncoder weight {pname} differed between A_base and {k}!",
                )

    def test_directed_compat_head_factorization_and_asymmetry(self) -> None:
        torch.manual_seed(0)
        head = DirectedCompatibilityHead()
        head.eval()
        z = torch.randn(16, NUM_BEHAVIOR_TOKENS, OP_DIM)
        hq, hk = head.project(z)
        S = head.score_matrix(hq, hk)
        Q_ret, K_ret = head.pack_retrieval_vectors(hq, hk)
        S_fact = Q_ret @ K_ret.T
        max_err = float((S - S_fact).abs().max().item())
        self.assertLess(max_err, 1e-5, f"Factorized score mismatch: {max_err}")
        # Genuine directional asymmetry s(A<-B) != s(B<-A)
        asym = float((S - S.T).abs().mean().item())
        self.assertGreater(asym, 1e-4, "DirectedCompatibilityHead must support directional asymmetry!")

    def test_compat_loss_updates_encoder_and_preserves_z_res_isolation(self) -> None:
        torch.manual_seed(1)
        m = E29BehaviorModel(use_reuse=False, use_compat=True, init_seed=42)
        m.train()
        B = 16
        rgb = torch.randn(B, LOCAL_WINDOW_LEN, 2, EMBED_DIM)
        pad = torch.zeros(B, LOCAL_WINDOW_LEN, dtype=torch.bool)
        b_s5 = m.encode_local_behavior(rgb, pad)
        b_s5.retain_grad()

        # Construct synthetic S5 batch with valid Pos, HN1, HN2 pairs
        ep_ids = torch.arange(B, dtype=torch.long)
        phi = torch.randn(B, 112)
        phi[1] = phi[0] + 0.01 * torch.randn(112)  # pos of 0
        phi[2] = phi[0] + 2.0 * torch.randn(112)   # hn1 of 0
        phi[3] = phi[0] + 0.02 * torch.randn(112)  # hn2 of 0
        gp = torch.zeros(B, dtype=torch.long)
        gp[3] = 2  # phase conflict for hn2
        ct = torch.zeros(B, dtype=torch.long)
        ct[3] = 3
        vag = torch.nn.functional.normalize(torch.randn(B, 768), dim=-1)
        vag[1] = -vag[0]  # distinct scene for pos
        vag[2] = vag[0]   # same scene for hn1
        s5_batch = {
            "clip_rgb": rgb,
            "clip_pad_mask": pad,
            "ep_ids": ep_ids,
            "phi": phi,
            "grip_phase": gp,
            "contact_state": ct,
            "move_mag": torch.full((B,), 0.2),
            "move_dir": torch.nn.functional.normalize(torch.ones(B, 3), dim=-1),
            "ee_z": torch.full((B,), 0.5),
            "ee_ori": torch.nn.functional.normalize(torch.ones(B, 6), dim=-1),
            "gw_mid": torch.full((B,), 0.04),
            "v0_agent": vag,
            "v0_wrist": vag,
            "v0_both": torch.nn.functional.normalize(torch.cat([vag, vag], dim=-1), dim=-1),
        }
        loss, stats = m.compute_compat_loss(b_s5, s5_batch, use_online_dir=True)
        loss.backward()

        # Verify gradient reaches LocalBehaviorEncoder directly!
        enc_grad_norm = sum(
            p.grad.detach().square().sum().item()
            for p in m.local_encoder.parameters()
            if p.grad is not None
        ) ** 0.5
        self.assertGreater(enc_grad_norm, 1e-6, "L_compat must backpropagate into LocalBehaviorEncoder!")
        # Verify z_res receives ZERO gradient from L_compat!
        z_res_grad = float(b_s5.grad[:, :, OP_DIM:].abs().max().item())
        self.assertEqual(z_res_grad, 0.0, "L_compat must not directly leak gradients into z_res!")
        self.assertGreater(float(stats["compat_n_p1"].item()), 0.0)
        self.assertGreater(float(stats["compat_n_p2"].item()), 0.0)

    def test_downstream_x_res_vis_policy_compatibility(self) -> None:
        torch.manual_seed(2)
        m = E29BehaviorModel(use_reuse=True, use_compat=True, init_seed=42)
        m.eval()
        M = 12
        rgb = torch.randn(M, LOCAL_WINDOW_LEN, 2, EMBED_DIM)
        with torch.no_grad():
            b_tokens = m.encode_local_behavior(rgb, None)
        self.assertEqual(tuple(b_tokens.shape), (M, NUM_BEHAVIOR_TOKENS, EMBED_DIM))

        # Verify unmodified E21/E24 X_Res_Vis policy accepts b_tokens directly
        an = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
        pol = build_e21_policy(
            arch_key="X_Res_Vis",
            z_mean=torch.zeros(NUM_BEHAVIOR_TOKENS, EMBED_DIM),
            latent_std_s_c=0.4,
            action_normalizer=an,
            lambda_align=0.1,
        )
        pol.eval()
        B = 2
        h_mem = torch.randn(B, M, 2, 2, EMBED_DIM)
        b_mem = b_tokens.unsqueeze(0).expand(B, -1, -1, -1)
        mem_pad = torch.zeros(B, M, dtype=torch.bool)
        h_q = torch.randn(B, 4, EMBED_DIM)
        with torch.no_grad():
            out = pol.predict_latent(h_q, h_mem, b_mem, mem_pad, need_weights=True)
        self.assertEqual(tuple(out["z_hat_norm"].shape), (B, NUM_BEHAVIOR_TOKENS, EMBED_DIM))
        self.assertEqual(tuple(out["weights"].shape), (B, M))


if __name__ == "__main__":
    unittest.main()
