"""Unit tests for D4.4 core invariants (locks, zero-bypass, zero dynamic leak, gradient flow, polarity)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d4_4.model import D44BehaviorModel, LowRankRelationPayloadAdapter
from exp_d.d4_4.rel_geom import (
    REL_TARGET_DIM,
    STATIC_GEOM_DIM,
    extract_local_relative_geom_targets,
    extract_static_frame0_geometry,
)
from exp_d.d4_4.stage_audit import classify_kinematic_stage_and_grip


def test_locked_encoder_params_and_export_interface() -> None:
    for arm_b in (False, True):
        m = D44BehaviorModel(init_seed=42, enable_relation_head=True, enable_relation_adapter=arm_b)
        enc_n = sum(p.numel() for p in m.local_encoder.parameters())
        assert enc_n == 42_573_312, f"Locked encoder count violated: {enc_n}"
        x = torch.randn(2, 4, 2, 16, 768)
        b = m.encode_local_behavior(x)
        assert b.shape == (2, 32, 768)
        assert m.extract_z_op(b).shape == (2, 32, 384)
        assert m.extract_z_ctx(b).shape == (2, 32, 384)


def test_static_frame0_zero_dynamic_leakage() -> None:
    torch.manual_seed(0)
    cc = torch.randn(8, 4, 2, 16, 768)
    g1 = extract_static_frame0_geometry(cc)
    cc2 = cc.clone()
    cc2[:, 1:] = torch.randn_like(cc2[:, 1:]) * 50.0
    g2 = extract_static_frame0_geometry(cc2)
    assert g1.shape == (8, 2, 16, STATIC_GEOM_DIM)
    assert float((g1 - g2).abs().max().item()) == 0.0, "Static frame-0 geometry leaked t>0 frames!"


def test_adapter_exact_identity_init_and_zero_bypass_null_invariance() -> None:
    torch.manual_seed(1)
    ad = LowRankRelationPayloadAdapter()
    zt = torch.randn(4, 3, 2, 16, 384)
    rt = torch.randn(4, 3, 2, 16, 48)
    gq = torch.randn(4, 3, 2, 16, STATIC_GEOM_DIM)
    gd = torch.randn(4, 3, 2, 16, STATIC_GEOM_DIM)

    # 1. Exact identity init at step 0
    out0 = ad(zt, rt, gq, gd)
    assert float((out0 - zt).abs().max().item()) == 0.0, "Adapter must be exact identity at init!"

    # 2. Exact zero-bypass / Null invariance EVEN AFTER alpha_gate is opened!
    with torch.no_grad():
        ad.alpha_gate.fill_(2.5)
    out_null = ad(torch.zeros_like(zt), rt, gq, gd)
    assert float(out_null.abs().max().item()) == 0.0, "Null donor must produce EXACT ZERO (no Query bypass)!"

    # 3. Non-trivial adaptation when zt != 0 and alpha_gate != 0
    out_open = ad(zt, rt, gq, gd)
    assert float((out_open - zt).abs().max().item()) > 1e-3

    # 4. Adapter bypass mode
    out_byp = ad(zt, rt, gq, gd, bypass_adapter=True)
    assert float((out_byp - zt).abs().max().item()) == 0.0


def test_arm_a_and_arm_b_forward_backward_and_bilinear_stopgrad() -> None:
    torch.manual_seed(7)
    B = 8
    cc = torch.randn(B, 4, 2, 16, 768)
    cf = torch.randn(B, 4, 2, 16, 768)
    cn = torch.randn(B, 4, 2, 16, 768)
    ep = torch.arange(B, dtype=torch.long)

    for name, arm_b in (("arm_a", False), ("arm_b", True)):
        m = D44BehaviorModel(init_seed=42, enable_relation_head=True, enable_relation_adapter=arm_b)
        m.anchor_frozen_ready.fill_(True)
        for p in m.anchor_encoder.parameters():
            p.requires_grad_(False)

        # Bilinear strictly stop-grad wrt encoder
        m.zero_grad(set_to_none=True)
        out_b = m(
            clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
            ep_local=ep, w_lam=0.0, w_reuse=0.0, w_bilin=1.0, w_rel=0.0, w_rel_geom=0.0, w_anchor=0.0, w_reg=0.0,
        )
        out_b["total_loss"].backward()
        enc_grad = sum(float(p.grad.abs().sum().item()) for p in m.local_encoder.parameters() if p.grad is not None)
        assert enc_grad == 0.0, f"{name}: Bilinear leaked grad into encoder!"

        # Full forward/backward: step 1 must give non-zero grad to encoder, relation_head, and (Arm B) alpha_gate!
        m.zero_grad(set_to_none=True)
        out = m(
            clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
            ep_local=ep, w_lam=0.2, w_reuse=1.0, w_bilin=0.25, w_rel=0.15, w_rel_geom=0.5,
            w_rel_donor_aux=0.20, w_anchor=0.25, w_reg=0.05,
        )
        assert torch.isfinite(out["total_loss"])
        out["total_loss"].backward()
        g_enc = sum(float(p.grad.abs().sum().item()) for p in m.local_encoder.parameters() if p.grad is not None)
        g_rh = sum(float(p.grad.abs().sum().item()) for p in m.relation_head.parameters() if p.grad is not None)
        assert g_enc > 0.0 and g_rh > 0.0
        if arm_b:
            assert m.payload_adapter.alpha_gate.grad is not None
            assert float(m.payload_adapter.alpha_gate.grad.abs().item()) > 0.0, "alpha_gate grad must be non-zero at step 0!"


def test_stage_polarity_fix() -> None:
    # Synthetic LIBERO: -1=open, +1=closed
    dpos = np.zeros((4, 16, 3), dtype=np.float32)
    dpos[0, :, 2] = -0.02  # open moving down -> approach (0)
    dpos[1, :, 2] = +0.02  # closed moving up -> lift_up (2)
    dpos[2, :, 0] = +0.02  # closed horizontal -> transport (3)
    dpos[3, :, 2] = -0.02  # closing -> grasp (1) vs opening -> release (5)
    grip = np.array([
        [-1.0] * 16,
        [+1.0] * 16,
        [+1.0] * 16,
        [+1.0] * 8 + [-1.0] * 8,  # +1 -> -1 = RELEASE in LIBERO
    ], dtype=np.float32)
    gb, gp, ms6, ms7 = classify_kinematic_stage_and_grip(dpos, grip, closed_sign=+1)
    assert ms6.tolist() == [0, 2, 3, 5], f"LIBERO stages wrong: {ms6.tolist()}"
    assert ms7.tolist() == [0, 2, 3, 5], f"LIBERO stage7 wrong: {ms7.tolist()}"
    assert gb.tolist() == [1, 0, 0, 0] or gb[0] == 1 and gb[1] == 0 and gb[2] == 0


if __name__ == "__main__":
    test_locked_encoder_params_and_export_interface()
    test_static_frame0_zero_dynamic_leakage()
    test_adapter_exact_identity_init_and_zero_bypass_null_invariance()
    test_arm_a_and_arm_b_forward_backward_and_bilinear_stopgrad()
    test_stage_polarity_fix()
    print("ALL D4.4 CORE UNIT TESTS PASSED!")
