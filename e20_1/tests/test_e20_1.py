"""Unit tests for E20_1 BPP-Aligned Policy invariants."""

from __future__ import annotations

import torch

from e5.actions import ActionNormalizer
from e20_1.policy import E20_1AlignedPolicy


def test_e20_1_policy_invariants() -> None:
    torch.manual_seed(0)
    z_mean = torch.randn(1, 4, 768) * 0.1
    policy = E20_1AlignedPolicy(
        z_mean=z_mean,
        latent_std_s_c=0.3887,
        action_normalizer=ActionNormalizer(),
        lambda_align=0.1,
        load_pretrained_reader=True,
    )

    # 1. Verify BPP pretrained ReferenceReader weights loaded & UNet capacity matches bpp_rgb_only
    rr_rep = policy.weight_compat_report["reference_reader"]
    assert rr_rep["decoder_loaded"] is True, rr_rep
    assert rr_rep["prompt_pos_emb_loaded"] is True, rr_rep
    assert rr_rep["attention_sink_loaded"] is True, rr_rep
    assert rr_rep["current_obs_pos_emb_loaded"] is True, rr_rep
    assert rr_rep["decoder_params"] == 56_710_656, rr_rep

    ps = policy.parameter_summary()
    assert ps["modules"]["action_decoder"]["trainable"] == 151_075_722, ps
    assert ps["modules"]["prompt_pooler"]["trainable"] == 7_085_568, ps
    assert ps["modules"]["spatial_adapter"]["trainable"] == 28_956_672, ps
    print("Parameter summary:", ps)

    # 2. Forward + backward: verify ZERO unused parameters (safe for DDP find_unused_parameters=False)
    B, M = 3, 12
    h_q = torch.randn(B, 4, 768)
    h_mem = torch.randn(B, M, 4, 768)
    b_mem = torch.randn(B, M, 4, 768)
    pad_mask = torch.zeros(B, M, dtype=torch.bool)
    pad_mask[0, 8:] = True
    pad_mask[1, 10:] = True
    actions = torch.randn(B, 16, 10)
    z_self = torch.randn(B, 4, 768)

    out = policy(h_q, h_mem, b_mem, pad_mask, actions, z_self)
    out["loss"].backward()

    unused = [n for n, p in policy.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused parameters found: {unused[:10]}"
    bad_grad = [
        n
        for n, p in policy.named_parameters()
        if p.requires_grad and (not torch.isfinite(p.grad).all())
    ]
    assert not bad_grad, f"Non-finite grads: {bad_grad[:10]}"

    # 3. Verify strict convex weights & pad masking
    w = out["weights"]
    assert torch.allclose(w.sum(dim=-1), torch.ones(B), atol=1e-5)
    assert (w >= 0).all()
    assert (w[pad_mask] == 0).all()

    # 4. Verify precomputed_demo inference matches uncached inference identically
    policy.eval()
    init_noise = torch.randn(B, 16, 10)
    with torch.inference_mode():
        M_d, k_mem = policy.reader.precompute_demo(h_mem, mem_pad_mask=pad_mask)
        res_direct = policy.predict_action(h_q, h_mem, b_mem, pad_mask, init_noise=init_noise)
        res_cached = policy.predict_action(
            h_q, h_mem, b_mem, pad_mask, init_noise=init_noise, precomputed_demo=(M_d, k_mem)
        )
        max_diff = (res_direct["action_10d"] - res_cached["action_10d"]).abs().max().item()
        assert max_diff < 1e-5, f"Precompute mismatch: {max_diff}"

        # 5. Verify no_demo ignores Demo completely
        nd1 = policy.predict_action(
            h_q, h_mem, b_mem, pad_mask, init_noise=init_noise, no_demo=True
        )
        nd2 = policy.predict_action(
            h_q,
            torch.randn_like(h_mem),
            torch.randn_like(b_mem),
            pad_mask,
            init_noise=init_noise,
            no_demo=True,
        )
        assert torch.allclose(nd1["action_10d"], nd2["action_10d"], atol=1e-6)

    print("ALL E20_1 UNIT TESTS PASSED!")


if __name__ == "__main__":
    test_e20_1_policy_invariants()
