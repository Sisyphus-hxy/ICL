"""Strict unit tests for E40 — Cross-View Behavior Reuse.

Verifies:
  1. Exact 0.0 wrist camera leakage in single-view / masked-wrist encoding (forward & backward).
  2. Exact equivalence between E40 `encode_single_view` and E37/E39 `_encode_single_cam_masked_wrist`.
  3. Exact 0.0 target future-frame leakage into Cross-View Reuse Predictor (frames 1..15 NEVER enter P).
  4. Strict stop-gradient on CVR frozen visual targets & zero encoder gradient from Null-Donor term.
  5. Exact 2x2 ablation switches (Baseline / E40-A / E40-B / E40-C) & frozen legacy reuse/anchor modules.
  6. Clean loading of E37 Stage-1 4K checkpoint (`stage1_4000.pt`, E0 SHA match).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_EXP = Path(__file__).resolve().parent.parent.parent
if str(REPO_EXP) not in sys.path:
    sys.path.insert(0, str(REPO_EXP))

from e37.model import module_sha256
from e37_metric_calibration.audit_eval import _encode_single_cam_masked_wrist
from e40 import E37_STAGE1_CKPT, EXPECTED_E0_SHA256, VARIANT_SPECS
from e40.model import E40CrossViewModel


def test_zero_wrist_leakage_forward_and_backward() -> None:
    torch.manual_seed(0)
    m = E40CrossViewModel(use_cvc=True, use_cvr=True, init_seed=42)
    m.eval()
    B, L, D = 6, 16, 768
    v_ext = torch.randn(B, L, D)
    clip_a = torch.stack([v_ext, torch.randn(B, L, D) * 1e4], dim=2)
    clip_b = torch.stack([v_ext, torch.randn(B, L, D) * -1e4], dim=2)
    mw = torch.ones((B,), dtype=torch.bool)

    with torch.no_grad():
        out_a = m.encode_local_with_wrist_mask(clip_a, None, mask_wrist=mw)
        out_b = m.encode_local_with_wrist_mask(clip_b, None, mask_wrist=mw)
        out_sv = m.encode_single_view(v_ext, None)
    assert (out_a - out_b).abs().max().item() == 0.0, "Wrist camera leaked into masked_wrist forward!"
    assert (out_a - out_sv).abs().max().item() == 0.0, "encode_single_view differs from masked_wrist!"

    # Backward check: gradient w.r.t. camera-1 MUST be exact 0.0
    m.train()
    clip_req = clip_a.clone().detach().requires_grad_(True)
    out = m.encode_local_with_wrist_mask(clip_req, None, mask_wrist=mw)
    out.square().mean().backward()
    assert clip_req.grad[:, :, 1, :].abs().max().item() == 0.0, "Non-zero gradient into masked wrist!"
    assert clip_req.grad[:, :, 0, :].abs().max().item() > 0.0, "Zero gradient into external camera!"
    print("[PASS] test_zero_wrist_leakage_forward_and_backward")


def test_equivalence_with_e39_masked_wrist() -> None:
    torch.manual_seed(1)
    m = E40CrossViewModel(use_cvc=True, use_cvr=True, init_seed=42)
    m.eval()
    B, L, D = 8, 16, 768
    arr = np.random.default_rng(123).standard_normal((B, L, 2, D)).astype(np.float32)
    pad = np.zeros((B, L), dtype=bool)
    pad[0, 12:] = True

    z_ref = _encode_single_cam_masked_wrist(m.local_encoder, arr, pad, torch.device("cpu"))
    with torch.no_grad():
        b_e40 = m.encode_single_view(torch.from_numpy(arr[:, :, 0, :]), torch.from_numpy(pad))
        z_e40 = m.extract_z_op(b_e40)
    max_diff = (z_ref - z_e40).abs().max().item()
    assert max_diff < 1e-5, f"Mismatch vs E37/E39 _encode_single_cam_masked_wrist: {max_diff}"
    print(f"[PASS] test_equivalence_with_e39_masked_wrist (max_diff={max_diff:.2e})")


def test_zero_target_video_leakage_in_cvr_predictor() -> None:
    torch.manual_seed(2)
    m = E40CrossViewModel(use_cvc=False, use_cvr=True, init_seed=42)
    m.eval()
    B, L, D = 8, 16, 768
    v_l = torch.randn(B, L, D)
    v_r_a = torch.randn(B, L, D)
    v_r_b = v_r_a.clone()
    v_r_b[:, 1:, :] = torch.randn(B, L - 1, D) * 1e4  # wildly perturb target frames 1..15

    with torch.no_grad():
        z_l = m.extract_z_op(m.encode_single_view(v_l))
        pred_a = m.cvr_predictor(v_r_a[:, 0, :], z_l)
        pred_b = m.cvr_predictor(v_r_b[:, 0, :], z_l)
    assert (pred_a - pred_b).abs().max().item() == 0.0, "Target frames 1..15 leaked into CVR predictor!"
    print("[PASS] test_zero_target_video_leakage_in_cvr_predictor")


def test_cvr_stop_gradient_and_null_donor() -> None:
    torch.manual_seed(3)
    m = E40CrossViewModel(use_cvc=False, use_cvr=True, init_seed=42)
    m.train()
    B, L, D = 8, 16, 768
    v_l1 = torch.randn(B, L, D, requires_grad=True)
    v_r1 = torch.randn(B, L, D, requires_grad=True)
    v_l2 = torch.randn(B, L, D, requires_grad=True)
    v_r2 = torch.randn(B, L, D, requires_grad=True)
    z_l1 = m.extract_z_op(m.encode_single_view(v_l1))
    z_r1 = m.extract_z_op(m.encode_single_view(v_r1))
    z_l2 = m.extract_z_op(m.encode_single_view(v_l2))
    z_r2 = m.extract_z_op(m.encode_single_view(v_r2))

    # Detach z_l/z_r to verify target branch itself NEVER backprops into v_l/v_r!
    loss_det, _ = m.compute_cvr_loss(
        v_l1, v_r1, v_l2, v_r2, z_l1.detach(), z_r1.detach(), z_l2.detach(), z_r2.detach()
    )
    loss_det.backward()
    for name, t in (("v_l1", v_l1), ("v_r1", v_r1), ("v_l2", v_l2), ("v_r2", v_r2)):
        assert t.grad is None, f"CVR target leaked gradient into {name}!"
    # Verify predictor received gradients while encoder received ZERO when z is detached
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.cvr_predictor.parameters())
    assert all(p.grad is None for p in m.local_encoder.parameters())
    print("[PASS] test_cvr_stop_gradient_and_null_donor")


def test_2x2_ablation_variants_and_frozen_legacy() -> None:
    torch.manual_seed(4)
    B, B_cv, L, D = 12, 8, 16, 768
    clip_curr = torch.randn(B, L, 2, D)
    clip_fut = torch.randn(B, L, 2, D)
    clip_neg = torch.randn(B, L, 2, D)
    pad = torch.zeros((B, L), dtype=torch.bool)
    mw = torch.zeros((B,), dtype=torch.bool)
    mw[B // 2 :] = True
    v_l1, v_r1 = torch.randn(B_cv, L, D), torch.randn(B_cv, L, D)
    v_l2, v_r2 = torch.randn(B_cv, L, D), torch.randn(B_cv, L, D)
    cv_pad = torch.zeros((B_cv, L), dtype=torch.bool)

    for vname, spec in VARIANT_SPECS.items():
        m = E40CrossViewModel(use_cvc=bool(spec["use_cvc"]), use_cvr=bool(spec["use_cvr"]), init_seed=42)
        m.train()
        out = m(
            clip_curr=clip_curr, pad_curr=pad,
            clip_fut=clip_fut, pad_fut=pad,
            clip_neg=clip_neg, pad_neg=pad,
            lam_mask_wrist=mw,
            cv_v_l1=v_l1, cv_v_r1=v_r1, cv_pad1=cv_pad,
            cv_v_l2=v_l2, cv_v_r2=v_r2, cv_pad2=cv_pad,
            w_lam=0.5,
            w_cvc=1.0 if spec["use_cvc"] else 0.0,
            w_cvr=1.0 if spec["use_cvr"] else 0.0,
            w_reg=0.05,
        )
        assert torch.isfinite(out["total_loss"]), f"Non-finite loss in {vname}"
        if spec["use_cvc"]:
            assert out["raw_cvc"].item() > 0.0
        else:
            assert out["raw_cvc"].item() == 0.0
        if spec["use_cvr"]:
            assert out["raw_cvr"].item() > 0.0
        else:
            assert out["raw_cvr"].item() == 0.0

        out["total_loss"].backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.local_encoder.parameters())
        # Legacy reuse_module and anchor_encoder MUST remain frozen
        for mod_name, mod in (
            ("reuse_module", m.reuse_module),
            ("anchor_encoder", m.anchor_encoder),
        ):
            assert all(not p.requires_grad and p.grad is None for p in mod.parameters()), (
                f"{mod_name} unexpectedly trainable in {vname}"
            )
        if spec["use_cvr"]:
            assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.cvr_predictor.parameters())
        else:
            assert all(not p.requires_grad and p.grad is None for p in m.cvr_predictor.parameters())
    print("[PASS] test_2x2_ablation_variants_and_frozen_legacy")


def test_stage1_4k_checkpoint_loading() -> None:
    assert E37_STAGE1_CKPT.is_file(), f"Missing {E37_STAGE1_CKPT}"
    pl = torch.load(E37_STAGE1_CKPT, map_location="cpu", weights_only=False)
    m = E40CrossViewModel(use_cvc=True, use_cvr=True, init_seed=42)
    m.load_e37_stage1_weights(pl["model"])
    sha = module_sha256(m.anchor_encoder)
    assert sha == EXPECTED_E0_SHA256, f"E0 SHA mismatch: {sha} != {EXPECTED_E0_SHA256}"
    print(f"[PASS] test_stage1_4k_checkpoint_loading (E0 sha={sha})")


if __name__ == "__main__":
    test_zero_wrist_leakage_forward_and_backward()
    test_equivalence_with_e39_masked_wrist()
    test_zero_target_video_leakage_in_cvr_predictor()
    test_cvr_stop_gradient_and_null_donor()
    test_2x2_ablation_variants_and_frozen_legacy()
    test_stage1_4k_checkpoint_loading()
    print("ALL E40 UNIT TESTS PASSED!")
