#!/usr/bin/env python3
"""Unit tests for D5 Asymmetric Resolution Robot ICL (`exp_d/d5/`)."""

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
from exp_d.d5 import NUM_PATCHES_16X16, NUM_QUERY_TOKENS_16X16, NUM_SPATIAL_TOKENS
from exp_d.d5.policy import D5AsymmetricPolicy, DenseSpatialVisualSkipConditioner


def test_parameter_budget_and_modes() -> None:
    norm = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
    pol_chunk = D5AsymmetricPolicy(action_normalizer=norm, demo_mode="chunk_32")
    pol_raw = D5AsymmetricPolicy(action_normalizer=norm, demo_mode="raw_s4")

    ps_c = pol_chunk.parameter_summary()
    ps_r = pol_raw.parameter_summary()
    print(pol_chunk.format_parameter_table())
    print(pol_raw.format_parameter_table())

    assert ps_c["action_decoder"] == 27_336_458, f"UNet modified! {ps_c['action_decoder']}"
    assert ps_c["query_and_slot_pos_emb"] == 39_936, f"Query pos budget changed! {ps_c['query_and_slot_pos_emb']}"
    assert ps_c["reader_in_proj"] == 593_665, f"Reader proj changed! {ps_c['reader_in_proj']}"
    assert ps_c["reference_reader"] == 9_512_064, f"ReferenceReader changed! {ps_c['reference_reader']}"
    assert ps_r["reference_reader"] == 9_512_064 + 1_536, "raw_s4 should add only 4x384=1536 subframe pos params"
    assert ps_c["total_trainable"] == 38_368_491, f"Unexpected chunk_32 total: {ps_c['total_trainable']}"
    assert ps_r["total_trainable"] == 38_370_027, f"Unexpected raw_s4 total: {ps_r['total_trainable']}"
    print("[PASS] test_parameter_budget_and_modes")


def test_2d_bicubic_pos_distinctness() -> None:
    torch.manual_seed(0)
    norm = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))
    pol = D5AsymmetricPolicy(action_normalizer=norm, demo_mode="chunk_32")
    sp = pol.get_query_spatial_pos_16x16().view(16, 16, 768)
    # Check adjacent sub-patches inside the SAME 4x4 cell are strictly distinct (not piecewise-constant!)
    d_x = float((sp[0, 0] - sp[0, 1]).abs().max().item())
    d_y = float((sp[0, 0] - sp[1, 0]).abs().max().item())
    assert d_x > 1e-4 and d_y > 1e-4, f"2D pos interp collapsed: d_x={d_x}, d_y={d_y}"

    qp = pol.reference_reader.get_query_pos_emb().view(4, 16, 16, 384)
    qd_x = float((qp[0, 0, 0] - qp[0, 0, 1]).abs().max().item())
    qd_y = float((qp[0, 0, 0] - qp[0, 1, 0]).abs().max().item())
    assert qd_x > 1e-4 and qd_y > 1e-4, f"Reader 2D pos interp collapsed: {qd_x}, {qd_y}"
    print(f"[PASS] test_2d_bicubic_pos_distinctness (d_x={d_x:.4f}, d_y={d_y:.4f})")


def test_dense_skip_no_avgpool_collapse() -> None:
    """Two 16x16 inputs with IDENTICAL 4x4 block averages but shifted sub-patch MUST produce distinct global_cond."""
    torch.manual_seed(1)
    cond = DenseSpatialVisualSkipConditioner()
    z1 = torch.zeros(1, 4, 16, 16, 384)
    z2 = torch.zeros(1, 4, 16, 16, 384)
    h1 = torch.zeros(1, 4, 16, 16, 768)
    h2 = torch.zeros(1, 4, 16, 16, 768)
    # Put identical feature vector at sub-pixel (0,0) vs (0,1) inside the SAME 4x4 macro-cell!
    v_z = torch.randn(384)
    v_h = torch.randn(768)
    z1[0, 0, 0, 0] = v_z
    z2[0, 0, 0, 1] = v_z
    h1[0, 0, 0, 0] = v_h
    h2[0, 0, 0, 1] = v_h

    # Verify their 4x4 average pools are bit-identical
    p1 = h1[0, 0].permute(2, 0, 1).unsqueeze(0)
    p2 = h2[0, 0].permute(2, 0, 1).unsqueeze(0)
    assert torch.allclose(
        torch.nn.functional.adaptive_avg_pool2d(p1, (4, 4)),
        torch.nn.functional.adaptive_avg_pool2d(p2, (4, 4)),
    )

    c1 = cond(z1.reshape(1, NUM_QUERY_TOKENS_16X16, 384), h1.reshape(1, NUM_QUERY_TOKENS_16X16, 768))
    c2 = cond(z2.reshape(1, NUM_QUERY_TOKENS_16X16, 384), h2.reshape(1, NUM_QUERY_TOKENS_16X16, 768))
    diff = float((c1 - c2).abs().max().item())
    assert c1.shape == (1, 1536) and diff > 0.1, f"Dense skip insensitive to 1-patch shift! diff={diff}"
    print(f"[PASS] test_dense_skip_no_avgpool_collapse (sub-patch shift max_diff={diff:.4f})")


def test_forward_backward_predict_and_grad_accum_parity() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    norm = ActionNormalizer(scale=torch.ones(10), offset=torch.zeros(10))

    for mode, T_demo in (("chunk_32", 18), ("raw_s4", 72)):
        pol = D5AsymmetricPolicy(action_normalizer=norm, demo_mode=mode, dropout=0.0).to(dev)
        B = 4
        obs = torch.randn(B, 2, 2, NUM_PATCHES_16X16, 768, device=dev)
        demo = torch.randn(B, T_demo, NUM_SPATIAL_TOKENS, 768, device=dev)
        mask = torch.zeros(B, T_demo, dtype=torch.bool, device=dev)
        mask[0, -3:] = True
        act = torch.randn(B, 16, 10, device=dev)
        noise = torch.randn(B, 16, 10, device=dev)
        pertub = torch.randn(B, 16, 10, device=dev)
        t = torch.randint(0, 50, (B,), device=dev)

        # Full batch gradient
        pol.train()
        pol.zero_grad(set_to_none=True)
        out = pol(
            obs_16x16=obs,
            precomputed_demo_768=demo,
            demo_pad_mask=mask,
            actions_10d=act,
            noise=noise,
            pertub=pertub,
            timesteps=t,
            need_weights=True,
        )
        out["loss"].backward()
        grads_full = {n: p.grad.detach().clone() for n, p in pol.named_parameters() if p.grad is not None}

        # Micro-batch (2 x 2) accumulated gradient
        pol.zero_grad(set_to_none=True)
        for s in (slice(0, 2), slice(2, 4)):
            o_m = pol(
                obs_16x16=obs[s],
                precomputed_demo_768=demo[s],
                demo_pad_mask=mask[s],
                actions_10d=act[s],
                noise=noise[s],
                pertub=pertub[s],
                timesteps=t[s],
                need_weights=False,
            )
            (o_m["loss"] / 2.0).backward()
        max_gdiff = max(
            float((p.grad - grads_full[n]).abs().max().item())
            for n, p in pol.named_parameters()
            if p.grad is not None
        )
        assert max_gdiff < 1e-4, f"[{mode}] Grad accum mismatch: {max_gdiff}"

        # Predict action (normal & no_demo) + diagnose_reader
        pol.eval()
        pred = pol.predict_action(obs[:2], precomputed_demo_768=demo[:2], demo_pad_mask=mask[:2], need_weights=True)
        assert pred["action_10d"].shape == (2, 16, 10)
        assert pred["weights"].shape == (2, T_demo)
        pred_nd = pol.predict_action(obs[:2], demo_pad_mask=mask[:2], no_demo=True)
        assert pred_nd["action_10d"].shape == (2, 16, 10)
        diag = pol.diagnose_reader(
            obs_16x16=obs[:2], precomputed_demo_768=demo[:2], demo_pad_mask=mask[:2], actions_10d=act[:2]
        )
        assert len(diag["layers"]) == 4
        print(f"[PASS] test_forward_backward_predict_and_grad_accum_parity ({mode}, max_gdiff={max_gdiff:.2e})")


if __name__ == "__main__":
    test_parameter_budget_and_modes()
    test_2d_bicubic_pos_distinctness()
    test_dense_skip_no_avgpool_collapse()
    test_forward_backward_predict_and_grad_accum_parity()
    print("ALL D5 CORE UNIT TESTS PASSED!")
