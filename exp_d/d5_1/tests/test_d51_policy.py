#!/usr/bin/env python3
"""Unit tests for D5.1 Dual-Scale Query Conditioning (Arms A, B, C, Q4 parity, ablations)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e5.actions import ActionNormalizer
from exp_d.d5_1.policy import (
    D51DualScalePolicy,
    pool_16x16_to_4x4,
    split_16x16_to_cells,
)


def _dummy_batch(B: int = 2, M: int = 5):
    obs16 = torch.randn(B, 2, 2, 256, 768)
    demo = torch.randn(B, M, 32, 768)
    pad = torch.zeros(B, M, dtype=torch.bool)
    pad[0, -1] = True
    act = torch.randn(B, 16, 10)
    return obs16, demo, pad, act


def test_arms_forward_backward_and_shapes():
    norm = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
    obs16, demo, pad, act = _dummy_batch(B=2, M=4)
    for mode in ("arm_a", "arm_b", "arm_c", "q4_parity"):
        pol = D51DualScalePolicy(action_normalizer=norm, arch_mode=mode)
        out = pol(
            obs_16x16=obs16,
            precomputed_demo_768=demo,
            demo_pad_mask=pad,
            actions_10d=act,
            need_weights=True,
        )
        assert torch.isfinite(out["loss"]), f"Non-finite loss for {mode}"
        out["loss"].backward()
        # Verify every trainable param received a finite gradient
        zero_grad_names = [
            n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None
        ]
        assert not zero_grad_names, f"{mode} has None grads: {zero_grad_names}"
        pol.zero_grad(set_to_none=True)

        # Inference test
        pol.eval()
        pred = pol.predict_action(
            obs16, precomputed_demo_768=demo, demo_pad_mask=pad, return_aux=True
        )
        assert pred["action_10d"].shape == (2, 16, 10)
        assert "h_to_z_std_ratio" in pred["aux"]


def test_arm_c_local_detail_properties_and_ablations():
    norm = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
    pol = D51DualScalePolicy(action_normalizer=norm, arch_mode="arm_c").eval()
    obs16, demo, pad, _ = _dummy_batch(B=2, M=4)

    # 1. Uniform cell patches -> zero local detail -> only rel_pos_v if attn non-uniform,
    #    and under no_demo=True -> EXACT zero delta (no high-res visual shortcut leak!)
    h_skip, h_r = pol.encode_query(obs16)
    z_nd, _, _ = pol.read_demo(h_r, demo_pad_mask=pad, no_demo=True)
    assert torch.all(z_nd == 0)
    delta_nd, _ = pol.local_detail_reader(z_nd, obs16, no_demo=True)
    assert float(delta_nd.abs().max().item()) == 0.0

    # 2. Verify zero-mean local detail property on flat cells:
    #    if every sub-patch in a cell equals cell mean, p_detail == 0 identically.
    obs4 = pool_16x16_to_4x4(obs16)
    obs16_flat = (
        obs4.reshape(2, 2, 2, 4, 1, 4, 1, 768)
        .expand(2, 2, 2, 4, 4, 4, 4, 768)
        .reshape(2, 2, 2, 256, 768)
    )
    cells_flat = split_16x16_to_cells(obs16_flat)
    p_norm = pol.local_detail_reader.patch_norm(cells_flat)
    p_detail = p_norm - p_norm.mean(dim=2, keepdim=True)
    assert float(p_detail.abs().max().item()) < 1e-6

    # 3. Verify disable_local_detail and shuffle_local_query change outputs cleanly
    z_ref, _, _ = pol.read_demo(h_r, demo_pad_mask=pad, precomputed_demo_768=demo)
    gc_base = pol.build_global_cond(z_ref, h_skip, obs_16x16=obs16)
    gc_off = pol.build_global_cond(z_ref, h_skip, obs_16x16=obs16, disable_local_detail=True)
    gc_shuf_c = pol.build_global_cond(z_ref, h_skip, obs_16x16=obs16, shuffle_local_query="cell")
    gc_shuf_b = pol.build_global_cond(z_ref, h_skip, obs_16x16=obs16, shuffle_local_query="batch")
    # h_part (second half) MUST be 100% identical across all ablations (NO direct HR visual skip!)
    assert torch.equal(gc_base[:, 768:], gc_off[:, 768:])
    assert torch.equal(gc_base[:, 768:], gc_shuf_c[:, 768:])
    assert torch.equal(gc_base[:, 768:], gc_shuf_b[:, 768:])
    # z_part (first half) MUST reflect local detail and query sensitivity
    assert float((gc_base[:, :768] - gc_off[:, :768]).abs().max().item()) > 1e-4
    assert float((gc_base[:, :768] - gc_shuf_c[:, :768]).abs().max().item()) > 1e-5
    assert float((gc_base[:, :768] - gc_shuf_b[:, :768]).abs().max().item()) > 1e-5


if __name__ == "__main__":
    test_arms_forward_backward_and_shapes()
    test_arm_c_local_detail_properties_and_ablations()
    print("ALL D5.1 UNIT TESTS PASSED!")
