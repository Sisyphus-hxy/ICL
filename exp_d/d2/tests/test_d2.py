#!/usr/bin/env python3
"""Unit tests for D2 Spatially-Anchored 32-Token Encoder, E38-B/E41 Reuse, and ~40M Compact Policy."""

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
from exp_d.d2 import ACTION_DIM_10D, ACTION_HORIZON, DINO_DIM, NUM_SPATIAL_TOKENS
from exp_d.d2.model import D2BehaviorModel, D2SpatialBehaviorEncoder, make_static_twin_p4x4, module_sha256
from exp_d.d2.policy import D2CompactPolicy


def test_encoder_shapes_padding_and_static_twin() -> None:
    enc = D2SpatialBehaviorEncoder(dropout=0.0).eval()
    n_params = sum(p.numel() for p in enc.parameters())
    print(f"[Test] D2SpatialBehaviorEncoder params = {n_params:,} ({n_params/1e6:.2f}M)")
    assert 30_000_000 <= n_params <= 55_000_000

    x = torch.randn(4, 4, 2, 16, 768)
    b4 = enc(x)
    assert b4.shape == (4, 32, 768)

    # L=1 initial-frame context
    b1 = enc(x[:, :1])
    assert b1.shape == (4, 32, 768)

    # Padding invariance: frame 3 padded -> changing frame 3 must not alter output
    x_alt = x.clone()
    x_alt[:, 3] = 1234.0
    pad = torch.tensor([[False, False, False, True]] * 4)
    out_a = enc(x, clip_pad_mask=pad)
    out_b = enc(x_alt, clip_pad_mask=pad)
    diff = float((out_a - out_b).abs().max().item())
    assert diff < 1e-5, f"Padding leakage detected: max diff={diff}"

    # Static-Twin produces non-zero z_op (essential for E38-B Future Dynamic Target y_t!)
    st = make_static_twin_p4x4(x)
    b_st = enc(st)
    zop_st = b_st[:, :, 384:]
    assert float(zop_st.abs().mean().item()) > 0.05, "Static-Twin z_op unexpectedly collapsed to 0!"
    print("[Test PASS] encoder_shapes_padding_and_static_twin")


def test_model_stage1_and_e38b_global_router_invariants() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = D2BehaviorModel(init_seed=42, top_k_donors=4, dropout=0.0).to(device)
    B = 12
    cc = torch.randn(B, 4, 2, 16, 768, device=device)
    cf = torch.randn(B, 4, 2, 16, 768, device=device)
    cn = torch.randn(B, 4, 2, 16, 768, device=device)
    ep = torch.tensor([0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9], device=device)
    tid = torch.tensor([10, 10, 10, 10, 20, 20, 30, 30, 40, 40, 50, 50], device=device)

    # 1. Stage-1 LAM forward + backward
    out1 = model(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, task_local_diag=tid,
        w_lam=1.0, w_reuse=0.0, reuse_active=False, reuse_self_weight=0.0, w_anchor=0.0, w_reg=0.0,
    )
    assert torch.isfinite(out1["total_loss"])
    out1["total_loss"].backward()
    model.zero_grad(set_to_none=True)

    # 2. Freeze Anchor E0 + verify SHA invariance after Reuse/Anchor optimizer step
    sha0 = model.freeze_anchor_from_encoder(model.local_encoder.state_dict())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    # Check stop-gradient on anchor signals
    anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
    assert not anc["z0_curr"].requires_grad
    assert not anc["ctx_reuse"].requires_grad
    assert not anc["tgt_reuse"].requires_grad

    # Check Global Router mask: zero same-episode weight, ALLOWS cross-task donors (no hard task mask!)
    z_op = model.extract_z_op(model.encode_local_behavior(cc))
    W, W_st, valid, l_bal, top1 = model.reuse_module.compute_relation_weights(z_op, z_op, ep, ep)
    same_ep = ep[:, None] == ep[None, :]
    assert float(W[same_ep].max().item()) == 0.0, "Same-episode leakage in Global Router!"
    cross_task = tid[:, None] != tid[None, :]
    assert float(W[cross_task].sum().item()) > 0.0, "Global Router must retain cross-task candidates!"

    # 3. Stage-2/3 Reuse + Anchor forward + backward + step
    out2 = model(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, task_local_diag=tid,
        w_lam=0.1, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0, w_anchor=0.25, w_reg=0.05,
    )
    assert torch.isfinite(out2["total_loss"])
    opt.zero_grad(set_to_none=True)
    out2["total_loss"].backward()
    opt.step()
    sha1 = module_sha256(model.anchor_encoder)
    assert sha1 == sha0, f"Fixed Anchor E0 drifted! {sha1} != {sha0}"
    print(f"[Test PASS] model_stage1_and_e38b_global_router_invariants (E0 sha={sha0})")


def test_compact_40m_policy() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    norm = ActionNormalizer(scale=torch.ones(ACTION_DIM_10D), offset=torch.zeros(ACTION_DIM_10D))
    pol = D2CompactPolicy(action_normalizer=norm).to(device)
    ps = pol.parameter_summary()
    print(pol.format_parameter_table())
    tot = ps["total_trainable"]
    assert 35_000_000 <= tot <= 42_000_000, f"Expected ~37.5M-40M policy params, got {tot:,}"
    assert pol.use_demo_in_norm and pol.use_qk_rmsnorm and pol.alpha_m is not None
    assert abs(float(pol.alpha_m.item()) - 0.1) < 1e-6

    B, M = 4, 25
    obs = torch.randn(B, 2, 2, 16, DINO_DIM, device=device)
    demo = torch.randn(B, M, NUM_SPATIAL_TOKENS, DINO_DIM, device=device)
    pad = torch.zeros(B, M, dtype=torch.bool, device=device)
    pad[0, 20:] = True
    act = torch.randn(B, ACTION_HORIZON, ACTION_DIM_10D, device=device)

    out = pol(obs_4x4=obs, precomputed_demo_768=demo, chunk_pad_mask=pad, actions_10d=act, need_weights=True)
    assert torch.isfinite(out["loss"])
    assert out["weights"].shape == (B, M)
    assert out["sink_mass"].shape == (B,)
    out["loss"].backward()

    pred = pol.predict_action(obs, precomputed_demo_768=demo, chunk_pad_mask=pad, need_weights=True)
    assert pred["action_10d"].shape == (B, ACTION_HORIZON, ACTION_DIM_10D)
    diag = pol.diagnose_reader(obs_4x4=obs, precomputed_demo_768=demo, chunk_pad_mask=pad, actions_10d=act)
    assert "last_layer_sink_mass" in diag
    print(f"[Test PASS] compact_40m_policy (trainable={tot/1e6:.3f}M, M*K={M*NUM_SPATIAL_TOKENS})")


if __name__ == "__main__":
    test_encoder_shapes_padding_and_static_twin()
    test_model_stage1_and_e38b_global_router_invariants()
    test_compact_40m_policy()
    print("ALL D2 UNIT TESTS PASSED!")
