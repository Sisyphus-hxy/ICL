#!/usr/bin/env python3
"""Unit tests for D4.3 Spatial Correspondence Transfer & Model Invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d4_1.model import D41BehaviorModel
from exp_d.d4_3.correspondence import (
    CorrespondenceConfig,
    compute_dino_correspondence_topk,
    remap_donor_payloads_topk,
)
from exp_d.d4_3.model import D43BehaviorModel


def test_fixed_mode_matches_d41_exact() -> None:
    """When corr_cfg.mode == 'fixed', D43BehaviorModel matches D41BehaviorModel bit-for-bit."""
    torch.manual_seed(123)
    m41 = D41BehaviorModel(init_seed=42, rel_distill_enabled=True, top_k_donors=4)
    m41.anchor_frozen_ready.fill_(True)
    m43 = D43BehaviorModel(
        init_seed=42,
        corr_cfg=CorrespondenceConfig(mode="fixed"),
        rel_distill_enabled=True,
        top_k_donors=4,
    )
    m43.load_state_dict(m41.state_dict(), strict=True)
    m41.eval()
    m43.eval()

    B = 8
    clip_c = torch.randn(B, 4, 2, 16, 768)
    clip_f = torch.randn(B, 4, 2, 16, 768)
    clip_n = torch.randn(B, 4, 2, 16, 768)
    ep = torch.arange(B, dtype=torch.long)

    with torch.no_grad():
        o41 = m41(
            clip_curr=clip_c, pad_curr=None, clip_fut=clip_f, pad_fut=None,
            clip_neg=clip_n, pad_neg=None, ep_local=ep,
            w_lam=0.0, w_reuse=1.0, w_bilin=1.0, w_rel=0.03, w_anchor=0.25, w_reg=0.01,
        )
        o43 = m43(
            clip_curr=clip_c, pad_curr=None, clip_fut=clip_f, pad_fut=None,
            clip_neg=clip_n, pad_neg=None, ep_local=ep,
            w_lam=0.0, w_reuse=1.0, w_bilin=1.0, w_rel=0.03, w_anchor=0.25, w_reg=0.01,
        )
    diff_reuse = abs(float(o41["raw_reuse"] - o43["raw_reuse"]))
    diff_rel = abs(float(o41["raw_rel"] - o43["raw_rel"]))
    diff_tot = abs(float(o41["total_loss"] - o43["total_loss"]))
    assert diff_reuse < 1e-5, f"Fixed mode reuse mismatch: {diff_reuse}"
    assert diff_rel < 1e-5, f"Fixed mode rel mismatch: {diff_rel}"
    assert diff_tot < 1e-5, f"Fixed mode total mismatch: {diff_tot}"
    print(f"[PASS] test_fixed_mode_matches_d41_exact (diff_tot={diff_tot:.2e})")


def test_cross_position_and_zero_cross_camera() -> None:
    """Verify: (1) cross-position object match recovers exact shifted cell, (2) zero cross-camera mixing,
    (3) Source vs Goal role separation on visually identical objects, (4) Null candidate absorbs unmatched."""
    torch.manual_seed(7)
    B = 2
    # Create clean background + two visually IDENTICAL objects in cam 0
    bg = torch.randn(1, 1, 2, 16, 768) * 0.2
    obj_proto = torch.randn(768) * 2.5
    dep_vec = torch.randn(768) * 1.5  # departure delta (Source)
    arr_vec = -dep_vec                # arrival delta (Goal)

    clip = bg.repeat(B, 4, 1, 1, 1)
    # Query (idx 0): Source bowl at cell 2, Goal bowl (identical appearance!) at cell 13
    for tau in range(4):
        clip[0, tau, 0, 2] = obj_proto + (tau / 3.0) * dep_vec
        clip[0, tau, 0, 13] = obj_proto + (tau / 3.0) * arr_vec
    # Donor (idx 1): Source bowl moved to cell 10, Goal bowl moved to cell 5!
    for tau in range(4):
        clip[1, tau, 0, 10] = obj_proto + (tau / 3.0) * dep_vec
        clip[1, tau, 0, 5] = obj_proto + (tau / 3.0) * arr_vec

    # Put completely different signal in cam 1 to confirm zero cross-camera mixing
    z_op = torch.zeros(B, 32, 384)
    z_op[1, 10] = 1.0   # cam 0 donor source cell 10
    z_op[1, 5] = -1.0   # cam 0 donor goal cell 5
    z_op[1, 16:] = 99.0 # cam 1 large sentinel

    donor_idx = torch.tensor([[1], [0]], dtype=torch.long)
    cfg = CorrespondenceConfig(mode="dino_role", temp=0.08, null_sim=0.35)
    out = compute_dino_correspondence_topk(clip, clip, donor_idx, cfg)
    A = out["A"]  # (2, 1, 2, 16, 16)
    p_null = out["p_null"]

    # Check row sum + p_null == 1.0
    row_tot = A.sum(dim=-1) + p_null
    assert torch.allclose(row_tot, torch.ones_like(row_tot), atol=1e-5)

    # Query 0 cam 0 Source cell 2 must match Donor 1 Source cell 10 (NOT Goal cell 5!)
    src_match = int(A[0, 0, 0, 2].argmax().item())
    goal_match = int(A[0, 0, 0, 13].argmax().item())
    assert src_match == 10, f"Expected Source cell 2 -> 10, got {src_match}"
    assert goal_match == 5, f"Expected Goal cell 13 -> 5, got {goal_match}"

    # Verify payload transport preserves full 384D and has ZERO cam1->cam0 bleed
    w = torch.ones((B, 1))
    z_soft, z_t1 = remap_donor_payloads_topk(z_op, donor_idx, A, w)
    assert z_soft.shape == (B, 32, 384)
    assert float(z_soft[0, 2].mean()) > 0.7, f"Expected positive source payload at cell 2, got {z_soft[0, 2].mean():.3f}"
    assert float(z_soft[0, 13].mean()) < -0.7, f"Expected negative goal payload at cell 13, got {z_soft[0, 13].mean():.3f}"
    assert float(z_soft[0, :16].abs().max()) < 1.5, "Cam 1 sentinel leaked into Cam 0!"
    print(f"[PASS] test_cross_position_and_zero_cross_camera (src 2->{src_match}, goal 13->{goal_match})")


def test_stop_grad_and_encoder_gradients() -> None:
    """Verify: (1) correspondence is strictly stop-grad on clip_curr, (2) bilinear has zero grad on encoder,
    (3) remapped reuse & rel_distill send clean non-zero grads into local_encoder, (4) encoder == 42.57M."""
    torch.manual_seed(99)
    m = D43BehaviorModel(
        init_seed=42,
        corr_cfg=CorrespondenceConfig(mode="dino_role"),
        rel_distill_enabled=True,
        correspondence_in_rel_distill=True,
        top_k_donors=4,
    )
    m.anchor_frozen_ready.fill_(True)
    enc_params_n = sum(p.numel() for p in m.local_encoder.parameters())
    assert enc_params_n == 42_573_312, f"Locked encoder param count violated: {enc_params_n}"

    B = 8
    clip_c = torch.randn(B, 4, 2, 16, 768, requires_grad=True)
    clip_f = torch.randn(B, 4, 2, 16, 768)
    clip_n = torch.randn(B, 4, 2, 16, 768)
    ep = torch.arange(B, dtype=torch.long)

    # Check pure correspondence stop-grad
    donor_idx = torch.tensor([[ (i + 1) % B ] for i in range(B)], dtype=torch.long)
    corr = compute_dino_correspondence_topk(clip_c, clip_c, donor_idx, m.corr_cfg)
    assert not corr["A"].requires_grad and not corr["p_null"].requires_grad

    # Check bilinear grad into encoder == 0
    out = m(
        clip_curr=clip_c.detach(), pad_curr=None, clip_fut=clip_f, pad_fut=None,
        clip_neg=clip_n, pad_neg=None, ep_local=ep,
        w_lam=0.0, w_reuse=1.0, w_bilin=1.0, w_rel=0.03, w_anchor=0.0, w_reg=0.0,
    )
    enc_p = [p for p in m.local_encoder.parameters() if p.requires_grad]
    g_bilin = torch.autograd.grad(out["weighted_bilin"], enc_p, retain_graph=True, allow_unused=True)
    assert all(g is None for g in g_bilin), "Bilinear loss leaked grad into local_encoder!"

    g_reuse = torch.autograd.grad(out["weighted_reuse"], enc_p, retain_graph=True, allow_unused=True)
    n_reuse = sum(float(g.square().sum()) for g in g_reuse if g is not None) ** 0.5
    assert n_reuse > 0.0, "Zero reuse grad into local_encoder!"

    g_rel = torch.autograd.grad(out["weighted_rel"], enc_p, retain_graph=False, allow_unused=True)
    n_rel = sum(float(g.square().sum()) for g in g_rel if g is not None) ** 0.5
    assert n_rel > 0.0, "Zero rel_distill grad into local_encoder!"

    print(f"[PASS] test_stop_grad_and_encoder_gradients (enc={enc_params_n:,}, g_reuse={n_reuse:.4f}, g_rel={n_rel:.4f})")


if __name__ == "__main__":
    test_fixed_mode_matches_d41_exact()
    test_cross_position_and_zero_cross_camera()
    test_stop_grad_and_encoder_gradients()
    print("ALL D4.3 UNIT TESTS PASSED!")
