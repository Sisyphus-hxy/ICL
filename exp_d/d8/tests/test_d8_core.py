#!/usr/bin/env python3
"""Unit tests for D8 variable-duration behavior encoder, padding isolation, zero leakage & D2 policy parity."""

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

from e5.actions import ActionNormalizer
from exp_d.d2 import CTX_DIM, DINO_DIM, NUM_CAMERAS, NUM_PATCHES_4X4, NUM_SPATIAL_TOKENS, OP_DIM
from exp_d.d2.model import D2SpatialBehaviorEncoder, module_sha256
from exp_d.d2.policy import D2CompactPolicy
from exp_d.d8.model import (
    D8AlignedCellReuseModule,
    D8BehaviorModel,
    D8FrozenBehaviorEncoder,
    D8SpatialBehaviorEncoder,
    resample_variable_clips_to_4,
    reverse_valid_segments,
)


def test_padding_isolation_both_modes() -> None:
    """Modifying padded frames must have ZERO effect on encoded representations."""
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    B, L = 6, 12
    x1 = torch.randn(B, L, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM, device=dev)
    lens = torch.tensor([3, 4, 6, 8, 10, 12], device=dev)
    pad = torch.arange(L, device=dev)[None, :] >= lens[:, None]
    x2 = x1.clone()
    # Corrupt ALL padded frames heavily
    x2[pad] = torch.randn_like(x2[pad]) * 100.0 + 50.0

    for aligned in (False, True):
        enc = D8SpatialBehaviorEncoder(max_frames=12, dropout=0.0, progress_aligned=aligned).to(dev).eval()
        with torch.inference_mode():
            b1, u1 = enc(x1, clip_pad_mask=pad, return_progress=True)
            b2, u2 = enc(x2, clip_pad_mask=pad, return_progress=True)
        diff_b = float((b1 - b2).abs().max().item())
        assert diff_b < 1e-5, f"Padding leak (aligned={aligned}): max_diff={diff_b}"
        if aligned:
            assert u1 is not None and u2 is not None and u1.shape == (B, 4, 32, OP_DIM)
            diff_u = float((u1 - u2).abs().max().item())
            assert diff_u < 1e-5, f"Progress padding leak: max_diff={diff_u}"
    print("[PASS] test_padding_isolation_both_modes")


def test_d2_warmstart_exact_l4_parity() -> None:
    """Loading D2 encoder weights into D8SpatialBehaviorEncoder (aligned=False) matches D2 on L=4 bit-closely."""
    torch.manual_seed(42)
    d2 = D2SpatialBehaviorEncoder(max_frames=4, dropout=0.0).eval()
    d8 = D8SpatialBehaviorEncoder(max_frames=12, dropout=0.0, progress_aligned=False).eval()
    d8.load_from_d2_encoder_sd(d2.state_dict())

    x = torch.randn(4, 4, NUM_CAMERAS, NUM_PATCHES_4X4, DINO_DIM)
    with torch.inference_mode():
        y_d2 = d2(x)
        y_d8 = d8(x)
    diff = float((y_d2 - y_d8).abs().max().item())
    assert diff < 1e-5, f"D2->D8 L=4 warmstart parity failed: max_diff={diff}"
    print(f"[PASS] test_d2_warmstart_exact_l4_parity (max_diff={diff:.2e})")


def test_resample_and_reverse_no_leakage() -> None:
    """resample_variable_clips_to_4 & reverse_valid_segments must never touch padded frames."""
    B, L = 4, 10
    x = torch.arange(B * L, dtype=torch.float32).reshape(B, L, 1, 1, 1).expand(B, L, 2, 16, 768).clone()
    lens = torch.tensor([3, 4, 7, 10])
    pad = torch.arange(L)[None, :] >= lens[:, None]
    x[pad] = -9999.0

    c4 = resample_variable_clips_to_4(x, pad)
    assert c4.shape == (B, 4, 2, 16, 768)
    assert float(c4.min().item()) >= 0.0, "resample_variable_clips_to_4 touched padded frames!"
    # Exact identity at L=4 (row 1)
    assert torch.equal(c4[1], x[1, :4])

    xr, pr = reverse_valid_segments(x, pad)
    assert torch.equal(pr, pad)
    assert float(xr[~pad].min().item()) >= 0.0
    assert float(xr[pad].abs().max().item()) == 0.0
    # Check row 0 (len=3): [0, 1, 2] -> [2, 1, 0]
    assert xr[0, 0, 0, 0, 0].item() == 2.0 and xr[0, 2, 0, 0, 0].item() == 0.0
    print("[PASS] test_resample_and_reverse_no_leakage")


def test_aligned_null_donor_zero_leakage_and_fwd_bwd() -> None:
    """Verify Null donor receives strict zero payload, Anchor E0 stays frozen, and all 3 arms backprop cleanly."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    B, L = 16, 12
    cc = torch.randn(B, L, 2, 16, 768, device=dev)
    lens = torch.randint(3, L + 1, (B,), device=dev)
    pad = torch.arange(L, device=dev)[None, :] >= lens[:, None]
    cc = cc.masked_fill(pad[:, :, None, None, None], 0.0)
    cf = torch.randn(B, 4, 2, 16, 768, device=dev)
    cn = torch.randn(B, 4, 2, 16, 768, device=dev)
    ep = torch.arange(B, device=dev)
    tid = torch.arange(B, device=dev) % 4

    # 1. Verify D8AlignedCellReuseModule Null payload is strictly zero independent of Query u_q
    rm = D8AlignedCellReuseModule().to(dev).eval()
    u_q1 = torch.randn(32, 4, OP_DIM, device=dev)
    u_q2 = torch.randn(32, 4, OP_DIM, device=dev) * 50.0
    z_zero = torch.zeros(32, OP_DIM, device=dev)
    u_zero = torch.zeros(32, 4, OP_DIM, device=dev)
    out1, _ = rm.warp_and_fuse_donor(z_zero, u_q1, u_zero)
    out2, _ = rm.warp_and_fuse_donor(z_zero, u_q2, u_zero)
    assert float(out1.abs().max().item()) == 0.0 and float(out2.abs().max().item()) == 0.0

    # 2. Verify full forward + backward + E0 immutability for all 3 arms
    for arm, use_reu, aligned in (("d8_lam", False, False), ("d8_reuse", True, False), ("d8_aligned", True, True)):
        m = D8BehaviorModel(
            active_cell_reuse=use_reu,
            progress_aligned=aligned,
            max_seg_frames=12,
        ).to(dev)
        m.anchor_frozen_ready.fill_(True)
        sha0 = module_sha256(m.anchor_encoder)

        out = m(
            clip_curr=cc,
            pad_curr=pad,
            clip_fut=cf,
            pad_fut=None,
            clip_neg=cn,
            pad_neg=None,
            ep_local=ep,
            task_local_diag=tid,
            w_lam=0.25 if use_reu else 1.0,
            w_reuse=1.0 if use_reu else 0.0,
            reuse_active=use_reu,
            reuse_self_weight=0.0,
            w_anchor=0.25 if use_reu else 0.0,
            w_reg=0.05,
        )
        loss = out["total_loss"]
        assert torch.isfinite(loss), f"{arm} non-finite loss!"
        loss.backward()
        assert module_sha256(m.anchor_encoder) == sha0
        for p in m.anchor_encoder.parameters():
            assert p.grad is None, f"{arm}: Anchor E0 received gradients!"
        assert m.local_encoder.duration_mlp[2].weight.grad is not None
        if aligned:
            assert m.local_encoder.progress_resampler is not None
            assert m.local_encoder.progress_resampler.log_sigma.grad is not None
            assert m.reuse_module.prog_fuse_out.weight.grad is not None
        print(f"[PASS] {arm}: loss={float(loss.item()):.4f}, enc_params={sum(p.numel() for p in m.local_encoder.parameters())/1e6:.2f}M")


def test_downstream_37_54m_policy_compatibility() -> None:
    """Verify variable-N `(N, 32, 768)` demo outputs feed cleanly into unmodified 37.54M D2CompactPolicy."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    enc = D8SpatialBehaviorEncoder(max_frames=12, dropout=0.0, progress_aligned=True).to(dev).eval()
    anc = D2SpatialBehaviorEncoder(max_frames=4, dropout=0.0).to(dev).eval()
    wrap = D8FrozenBehaviorEncoder(enc, active_cell_reuse=True, anchor_encoder=anc).to(dev).eval()

    ep1 = torch.randn(42, 2, 16, 768, device=dev)
    ep2 = torch.randn(79, 2, 16, 768, device=dev)
    spans1 = [(0, 6), (6, 15), (15, 22), (22, 33), (33, 42)]              # N=5
    spans2 = [(0, 8), (8, 18), (18, 25), (25, 36), (36, 48), (48, 60), (60, 71), (71, 79)]  # N=8
    z1 = wrap.encode_s4_episode_to_segments(ep1, spans1)
    z2 = wrap.encode_s4_episode_to_segments(ep2, spans2)
    assert z1.shape == (5, 32, 768) and z2.shape == (8, 32, 768)

    # Collate into padded batch for unmodified 37.54M D2CompactPolicy
    demo = torch.zeros(2, 8, 32, 768, device=dev)
    demo[0, :5] = z1
    demo[1, :8] = z2
    pad = torch.zeros(2, 8, device=dev, dtype=torch.bool)
    pad[0, 5:] = True

    an = ActionNormalizer(scale=torch.ones(10, dtype=torch.float32), offset=torch.zeros(10, dtype=torch.float32))
    pol = D2CompactPolicy(action_normalizer=an).to(dev).eval()
    n_pol = pol.parameter_summary()["total_trainable"]
    assert n_pol == 37_539_051, f"Unexpected policy params: {n_pol}"
    obs = torch.randn(2, 2, 2, 16, 768, device=dev)
    with torch.inference_mode():
        out = pol.predict_action(obs, precomputed_demo_768=demo, chunk_pad_mask=pad, need_weights=True)
    assert out["action_10d"].shape == (2, 16, 10), f"Got {out['action_10d'].shape}"
    assert out["weights"].shape == (2, 8)
    assert float(out["weights"][0, 5:].abs().max().item()) < 1e-6
    print(f"[PASS] test_downstream_37_54m_policy_compatibility (policy_params={n_pol:,})")


if __name__ == "__main__":
    test_padding_isolation_both_modes()
    test_d2_warmstart_exact_l4_parity()
    test_resample_and_reverse_no_leakage()
    test_aligned_null_donor_zero_leakage_and_fwd_bwd()
    test_downstream_37_54m_policy_compatibility()
    print("ALL D8 CORE UNIT TESTS PASSED!")
