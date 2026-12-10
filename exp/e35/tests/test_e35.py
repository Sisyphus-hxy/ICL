"""Unit tests verifying E35 experimental invariants before full GPU runs."""

from __future__ import annotations

import torch

from e29.model import E29BehaviorModel
from e35.pretrain import (
    _module_sha256,
    compute_reuse_loss_decomposed,
    measure_step_gradient_audit,
)


def test_identical_random_init_and_zero_lam_grad_in_group_b() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_a = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=42,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)
    m_b = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=42,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)

    # 1. Bit-identical random initialization
    assert _module_sha256(m_a.local_encoder) == _module_sha256(m_b.local_encoder)
    assert _module_sha256(m_a.reuse_module) == _module_sha256(m_b.reuse_module)

    # 2. Verify compute_reuse_loss_decomposed(self_weight=0.5) matches UnifiedReuseModule.forward_loss
    torch.manual_seed(123)
    B = 16
    clip_rgb = torch.randn(B, 16, 2, 768, device=device)
    clip_pad = torch.zeros(B, 16, device=device, dtype=torch.bool)
    ep_ids = torch.arange(B, device=device, dtype=torch.long)

    m_a.eval()
    m_b.eval()
    b_a = m_a.encode_local_behavior(clip_rgb, clip_pad)
    z_a = b_a[:, :, : m_a.urbe.reuse_dim]

    torch.manual_seed(777)
    loss_orig, _ = m_a.reuse_module.forward_loss(
        z_a, z_a, clip_rgb, clip_pad, ep_ids,
        encoder_fn=m_a.encode_local_behavior,
        extract_pred_fn=(lambda b: b[:, :, : m_a.urbe.reuse_dim]),
        use_cycle=True,
        use_equiv=True,
    )
    torch.manual_seed(777)
    loss_decomp, _, _ = compute_reuse_loss_decomposed(
        m_a.reuse_module,
        z_a, z_a, clip_rgb, clip_pad, ep_ids,
        encoder_fn=m_a.encode_local_behavior,
        extract_pred_fn=(lambda b: b[:, :, : m_a.urbe.reuse_dim]),
        use_cycle=True,
        use_equiv=True,
        self_weight=0.50,
    )
    assert torch.allclose(loss_orig, loss_decomp, atol=1e-5), f"Mismatch: {loss_orig} vs {loss_decomp}"

    # 3. Verify Group B (self_weight=0.0, use_lam=False) has STRICTLY ZERO LAM and ZERO l_self gradient!
    m_b.train()
    b_b = m_b.encode_local_behavior(clip_rgb, clip_pad)
    z_op = b_b[:, :, : m_b.op_dim]
    z_res = b_b[:, :, m_b.op_dim :]
    lam_zero = b_b.new_zeros(())
    cvgeo_dummy = 0.25 * z_op.float().square().mean()
    creg = 0.015 * z_res.float().square().mean() + 0.003 * z_op.float().square().mean()
    reu_b, _, terms_b = compute_reuse_loss_decomposed(
        m_b.reuse_module,
        z_op, z_op, clip_rgb, clip_pad, ep_ids,
        encoder_fn=m_b.encode_local_behavior,
        extract_pred_fn=(lambda b: b[:, :, : m_b.op_dim]),
        use_cycle=True,
        use_equiv=True,
        self_weight=0.0,
    )
    g_diag = measure_step_gradient_audit(
        m_b,
        b_b,
        lam_term=lam_zero,
        cvgeo_term=cvgeo_dummy,
        reuse_term=1.0 * reu_b,
        compact_reg_term=creg,
        reuse_subterms=terms_b,
        cur_lreu=1.0,
    )
    assert g_diag["encoder_grad_norms"]["lam"] == 0.0, "LAM grad must be 0 in Group B!"
    assert g_diag["encoder_grad_norms"]["reuse_self"] == 0.0, "l_self grad must be 0 in Group B!"
    assert g_diag["encoder_grad_norms"]["reuse_pred"] > 0.0, "Cross-demo reuse pred grad must be > 0!"
    assert g_diag["encoder_grad_norms"]["reuse_cyceq"] > 0.0, "Cycle/equiv grad must be > 0!"
    tot_proj = sum(g_diag["proj_share_pct"].values())
    assert abs(tot_proj - 100.0) < 0.2, f"Projection shares must sum to ~100%, got {tot_proj}"
    # Verify LAM predictor params receive ZERO gradient in Group B
    (cvgeo_dummy + reu_b + creg).backward()
    for name, p in m_b.urbe.named_parameters():
        if name.startswith(("lam_bottleneck", "lam_predictor", "lam_dyn_proj", "lam_dyn_pred")):
            assert p.grad is None, f"LAM param {name} should NOT receive gradient in Group B!"
    print("[E35 TEST PASSED] All invariants verified cleanly!", flush=True)


if __name__ == "__main__":
    test_identical_random_init_and_zero_lam_grad_in_group_b()
