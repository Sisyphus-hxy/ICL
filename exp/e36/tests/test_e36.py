"""Unit tests verifying E36 3-stage schedule and strict gradient invariants."""

from __future__ import annotations

import torch

from e29.model import E29BehaviorModel
from e35.pretrain import _module_sha256, compute_reuse_loss_decomposed
from e36.pretrain import get_stage_schedule, measure_e36_gradient_audit


def test_e36_schedule_and_stage_gradients() -> None:
    # 1. Verify stage schedule boundaries
    s1_start = get_stage_schedule(1)
    s1_mid = get_stage_schedule(500)
    s1_end = get_stage_schedule(4000)
    assert s1_start.stage == "stage1_lam_bootstrap"
    assert s1_start.w_lam == 1.0 and s1_start.w_reuse == 0.0 and not s1_start.reuse_active
    assert abs(s1_mid.w_cvgeo - 0.25) < 1e-7
    assert s1_end.w_lam == 1.0 and s1_end.w_reuse == 0.0 and not s1_end.reuse_active

    s2_mid = get_stage_schedule(5000)
    s2_end = get_stage_schedule(6000)
    assert s2_mid.stage == "stage2_transition"
    assert abs(s2_mid.w_lam - 0.5) < 1e-7
    assert abs(s2_mid.w_reuse - 0.625) < 1e-7
    assert s2_mid.w_cvgeo == 0.25 and s2_mid.reuse_active and s2_mid.reuse_self_weight == 0.50
    assert abs(s2_end.w_lam - 0.0) < 1e-7 and abs(s2_end.w_reuse - 1.0) < 1e-7

    s3_start = get_stage_schedule(6001)
    s3_end = get_stage_schedule(32184)
    assert s3_start.stage == "stage3_reuse_dominant"
    assert s3_start.w_lam == 0.0 and s3_start.w_cvgeo == 0.25 and s3_start.w_reuse == 1.0
    assert s3_start.reuse_active and s3_start.reuse_self_weight == 0.0
    assert s3_end.w_lam == 0.0 and s3_end.w_reuse == 1.0 and s3_end.reuse_self_weight == 0.0

    # 2. Verify random init SHA-256 matches E35
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E29BehaviorModel(
        use_reuse=True,
        use_compat=False,
        init_seed=42,
        top_k_donors=16,
        top1_reuse_weight=0.40,
        init_temp=0.07,
        max_skew_alpha=0.06,
        dropout=0.10,
    ).to(device)
    assert _module_sha256(model.local_encoder) == "085ad2810d829cf7"
    assert _module_sha256(model.reuse_module) == "29d2dd98be272d75"

    torch.manual_seed(99)
    B = 16
    clip_rgb = torch.randn(B, 16, 2, 768, device=device)
    clip_pad = torch.zeros(B, 16, device=device, dtype=torch.bool)
    ep_ids = torch.arange(B, device=device, dtype=torch.long)

    # 3. Verify Stage 1 has STRICTLY ZERO Reuse gradient (encoder + reuse_module)
    model.train()
    model.zero_grad(set_to_none=True)
    b1 = model.encode_local_behavior(clip_rgb, clip_pad)
    lam1, _ = model.urbe.compute_lam_loss(b1, clip_rgb, clip_pad, None)
    cv1 = 0.25 * b1[:, :, : model.op_dim].float().square().mean()
    zero = b1.new_zeros(())
    g1 = measure_e36_gradient_audit(
        model, b1, lam_term=lam1, cvgeo_term=cv1, reuse_term=zero, compact_reg_term=zero,
        reuse_subterms=None, cur_lreu=0.0,
    )
    assert g1["encoder_grad_norms"]["lam"] > 0.0
    assert g1["encoder_grad_norms"]["reuse"] == 0.0
    assert g1["head_grad_norms"]["reuse_module"] == 0.0
    (lam1 + cv1).backward()
    for name, p in model.reuse_module.named_parameters():
        assert p.grad is None, f"Stage 1 leaked gradient to reuse_module.{name}!"

    # 4. Verify Stage 2 has BOTH LAM and full Reuse (incl. self & cyceq) gradients
    model.zero_grad(set_to_none=True)
    b2 = model.encode_local_behavior(clip_rgb, clip_pad)
    lam2, _ = model.urbe.compute_lam_loss(b2, clip_rgb, clip_pad, None)
    cv2 = 0.25 * b2[:, :, : model.op_dim].float().square().mean()
    z2 = b2[:, :, : model.urbe.reuse_dim]
    reu2, _, terms2 = compute_reuse_loss_decomposed(
        model.reuse_module, z2, z2, clip_rgb, clip_pad, ep_ids,
        encoder_fn=model.encode_local_behavior,
        extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
        use_cycle=True, use_equiv=True, self_weight=0.50,
    )
    g2 = measure_e36_gradient_audit(
        model, b2, lam_term=0.5 * lam2, cvgeo_term=cv2, reuse_term=0.625 * reu2, compact_reg_term=zero,
        reuse_subterms=terms2, cur_lreu=0.625,
    )
    assert g2["encoder_grad_norms"]["lam"] > 0.0
    assert g2["encoder_grad_norms"]["reuse"] > 0.0
    assert g2["encoder_grad_norms"]["reuse_self"] > 0.0
    assert g2["encoder_grad_norms"]["reuse_cyceq"] > 0.0
    assert g2["head_grad_norms"]["reuse_module"] > 0.0

    # 5. Verify Stage 3 has STRICTLY ZERO LAM and ZERO reuse_self gradients
    model.zero_grad(set_to_none=True)
    b3 = model.encode_local_behavior(clip_rgb, clip_pad)
    z_op3 = b3[:, :, : model.op_dim]
    z_res3 = b3[:, :, model.op_dim :]
    cv3 = 0.25 * z_op3.float().square().mean()
    creg3 = 0.015 * z_res3.float().square().mean() + 0.003 * z_op3.float().square().mean()
    z3 = b3[:, :, : model.urbe.reuse_dim]
    reu3, _, terms3 = compute_reuse_loss_decomposed(
        model.reuse_module, z3, z3, clip_rgb, clip_pad, ep_ids,
        encoder_fn=model.encode_local_behavior,
        extract_pred_fn=(lambda b: b[:, :, : model.urbe.reuse_dim]),
        use_cycle=True, use_equiv=True, self_weight=0.0,
    )
    g3 = measure_e36_gradient_audit(
        model, b3, lam_term=zero, cvgeo_term=cv3, reuse_term=1.0 * reu3, compact_reg_term=creg3,
        reuse_subterms=terms3, cur_lreu=1.0,
    )
    assert g3["encoder_grad_norms"]["lam"] == 0.0
    assert g3["encoder_grad_norms"]["reuse_self"] == 0.0
    assert g3["head_grad_norms"]["lam_heads"] == 0.0
    assert g3["encoder_grad_norms"]["reuse_pred"] > 0.0
    assert g3["encoder_grad_norms"]["reuse_cyceq"] > 0.0
    (cv3 + reu3 + creg3).backward()
    for name, p in model.urbe.named_parameters():
        if name.startswith(("lam_bottleneck", "lam_predictor", "lam_dyn_proj", "lam_dyn_pred")):
            assert p.grad is None, f"Stage 3 leaked gradient to urbe.{name}!"

    print("[E36 TEST PASSED] All 3-stage schedules and gradient invariants verified!", flush=True)


if __name__ == "__main__":
    test_e36_schedule_and_stage_gradients()
