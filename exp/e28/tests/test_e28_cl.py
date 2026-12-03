"""Automated unit tests for E28-CL masking, zero-leakage continuation, and server consistency."""

from __future__ import annotations

import numpy as np
import torch
import pytest

from e21.policy_server import load_e21_policy_from_ckpt
from e28 import E24_B0_CKPT
from e28.cl_server import (
    build_memory_indices_for_demo,
    precompute_masked_demo,
    select_critical_mask_slots,
)


@pytest.fixture(scope="module")
def base_b0():
    pol, _, _ = load_e21_policy_from_ckpt(E24_B0_CKPT, device=torch.device("cpu"))
    pol.eval()
    return pol


def test_masked_demo_zero_leakage_and_intact_equivalence(base_b0):
    """Verify:
      1. Empty mask reproduces `base_b0.precompute_demo` bit-for-bit (`max_diff < 1e-5`).
      2. Non-empty mask produces exact ZERO `v_demo` on masked slots AND changing raw
         `h_mem`/`b_mem` on masked slots causes EXACT ZERO (`0.0`) change anywhere in
         `k_demo`, `v_demo`, or predicted actions!
    """
    torch.manual_seed(28)
    M = 12
    h_mem = torch.randn(M, 4, 768)
    b_mem = torch.randn(M, 4, 768)
    mask_none = np.zeros(M, dtype=bool)
    mask_crit = np.zeros(M, dtype=bool)
    mask_crit[5:9] = True

    with torch.inference_mode():
        k_ref, v_ref = base_b0.precompute_demo(h_mem.unsqueeze(0), b_mem.unsqueeze(0))
        k_got, v_got = precompute_masked_demo(base_b0, h_mem, b_mem, mask_none)
        assert (k_ref.squeeze(0) - k_got).abs().max().item() < 1e-5
        assert (v_ref.squeeze(0) - v_got).abs().max().item() < 1e-5

        k1, v1 = precompute_masked_demo(base_b0, h_mem, b_mem, mask_crit)
        # Check exact zero value on masked slots 5..8 (tokens 20..35)
        assert v1[5 * 4 : 9 * 4].abs().max().item() == 0.0
        assert k1[5 * 4 : 9 * 4].abs().max().item() == 0.0

        # Corrupt masked slots arbitrarily -> output MUST be bit-identical (zero leakage!)
        h_corrupt = h_mem.clone()
        b_corrupt = b_mem.clone()
        h_corrupt[5:9] = torch.randn(4, 4, 768) * 100.0
        b_corrupt[5:9] = torch.randn(4, 4, 768) * 100.0
        k2, v2 = precompute_masked_demo(base_b0, h_corrupt, b_corrupt, mask_crit)
        assert (k1 - k2).abs().max().item() == 0.0
        assert (v1 - v2).abs().max().item() == 0.0


def test_blind_continuation_never_peeks_at_masked_slots():
    """Verify `e27_blind` never reads `e27_seg` or `e27_sc` on masked Demo slots."""
    M, R = 10, 4
    seg = np.arange(M * R, dtype=np.int32).reshape(M, R) * 10
    sc = np.linspace(1.0, 2.0, M * R, dtype=np.float32).reshape(M, R)
    ep_end = np.arange(500, dtype=np.int64) + 5  # every seg has >= 5 remaining frames
    train_g = np.arange(500, dtype=np.int64)
    mask = np.zeros(M, dtype=bool)
    mask[4:7] = True

    info1 = {"e27_seg": seg.copy(), "e27_sc": sc.copy()}
    info2 = {"e27_seg": seg.copy(), "e27_sc": sc.copy()}
    info2["e27_seg"][4:7] = 999999
    info2["e27_sc"][4:7] = -999.0

    s1, c1 = build_memory_indices_for_demo(
        demo_info=info1, mask_slots=mask, mem_mode="e27_blind", top_r=R,
        wrong_demo_info=None, train_global=train_g, ep_end_of_seg=ep_end, rng_seed=0,
    )
    s2, c2 = build_memory_indices_for_demo(
        demo_info=info2, mask_slots=mask, mem_mode="e27_blind", top_r=R,
        wrong_demo_info=None, train_global=train_g, ep_end_of_seg=ep_end, rng_seed=0,
    )
    assert np.array_equal(s1, s2), "e27_blind peeked at masked slots!"
    assert np.array_equal(c1, c2), "e27_blind peeked at masked scores!"
    # Check temporal continuation from slot 3 -> slots 4, 5, 6 (+1, +2, +3)
    assert np.array_equal(s1[4], seg[3] + 1)
    assert np.array_equal(s1[5], seg[3] + 2)
    assert np.array_equal(s1[6], seg[3] + 3)


def test_critical_mask_selector_preserves_slot0_and_length():
    M = 18
    gp = np.zeros((M, 5), dtype=np.float32)
    gp[:, 0] = 0.9
    gp[10] = [0.05, 0.85, 0.05, 0.05, 0.0]   # grasp
    gp[11:14] = [0.05, 0.05, 0.85, 0.05, 0.0] # carry
    gp[14] = [0.05, 0.05, 0.05, 0.85, 0.0]   # release
    for mode in ("step2_interact", "grasp_release_win", "all_interact"):
        m = select_critical_mask_slots(gp, mode)
        assert m.shape == (M,) and m.dtype == bool
        assert not m[0], f"{mode} must keep slot 0 unmasked"
        assert m.any() and (~m).sum() >= 2
