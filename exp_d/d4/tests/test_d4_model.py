#!/usr/bin/env python3
"""Unit tests & B=256 GPU timing/VRAM benchmark for D4 Bilinear Dynamics Graph & RelDistill."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d4 import D2_E38B_ENCODER_EMA_CKPT
from exp_d.d4.model import (
    BilinearDynamicsPredictor,
    D4BehaviorModel,
    RelationalDistillationHead,
    build_cross_episode_mask,
    compute_dynamics_distribution,
    load_d2_e38b_into_d4,
)


def test_algebraic_exactness() -> None:
    """Verify matrix-mult algebraic expansion matches brute-force y_hat_{i<-j} = b_i + U_i v_j."""
    torch.manual_seed(0)
    pred = BilinearDynamicsPredictor(tok_dim=32, num_tokens=4, rank=8, ctx_hidden=64, u_bottleneck=32, v_hidden=64)
    pred.eval()
    B_q, B_d = 12, 10
    ctx = torch.randn(B_q, 4, 32)
    tgt = torch.randn(B_q, 4, 32)
    z_don = torch.randn(B_d, 4, 32)

    pw = pred.compute_pairwise_matrix(ctx, tgt, z_don, z_op_self_detached=torch.randn(B_q, 4, 32))
    E_alg = pw["E_ij"]
    E_null_alg = pw["E_null"]
    u_alg = pw["u_ij"]

    # Brute force explicit y_hat_{i <- j} = b_i + U_i v_j
    b = pred.predict_null(ctx).reshape(B_q, -1)           # (B_q, D)
    U = pred.predict_receiver(ctx)                        # (B_q, D, r)
    v = pred.encode_donor_op(z_don)                       # (B_d, r)
    y = tgt.reshape(B_q, -1)                              # (B_q, D)

    E_bf = torch.zeros(B_q, B_d)
    for i in range(B_q):
        for j in range(B_d):
            y_hat = b[i] + U[i] @ v[j]
            E_bf[i, j] = (y[i] - y_hat).square().mean()

    E_null_bf = (y - b).square().mean(dim=-1)
    u_bf = (E_null_bf[:, None] - E_bf) / (E_null_bf[:, None] + 1e-6)

    max_err_e = float((E_alg - E_bf).abs().max().item())
    max_err_null = float((E_null_alg - E_null_bf).abs().max().item())
    max_err_u = float((u_alg - u_bf).abs().max().item())
    assert max_err_e < 1e-5, f"E_ij mismatch: {max_err_e}"
    assert max_err_null < 1e-5, f"E_null mismatch: {max_err_null}"
    assert max_err_u < 1e-4, f"u_ij mismatch: {max_err_u}"
    print(f"[PASS] test_algebraic_exactness: max_err_E={max_err_e:.2e}, max_err_u={max_err_u:.2e}")


def test_directedness_and_null_edge() -> None:
    """Verify directedness (u_ij != u_ji), episode masking, and Null candidate behavior."""
    torch.manual_seed(1)
    B = 16
    ep = torch.tensor([0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    valid = build_cross_episode_mask(ep, ep)
    # Self and same-episode strictly excluded
    assert not valid.diag().any()
    assert not valid[0, 1] and not valid[1, 0]
    assert not valid[6, 7] and not valid[7, 6]

    # Case 1: No useful donors (all u_ij <= 0) -> Null dominates!
    u_bad = -0.05 * torch.ones(B, B)
    P_bad, _ = compute_dynamics_distribution(u_bad, valid, tau_u=0.04, null_margin=0.02)
    assert P_bad[:, -1].mean().item() > 0.80, f"Expected Null dominance, got {P_bad[:, -1].mean().item():.3f}"
    assert (P_bad[:, :B][~valid] == 0.0).all()

    # Case 2: Strong positive donor for query 0 -> donor dominates, directed (asym)!
    u_good = -0.05 * torch.ones(B, B)
    u_good[0, 3] = 0.35
    P_good, _ = compute_dynamics_distribution(u_good, valid, tau_u=0.04, null_margin=0.02)
    assert P_good[0, 3].item() > 0.90, f"Expected donor 3 to dominate, got {P_good[0, 3].item():.3f}"
    assert P_good[3, 0].item() < 0.05, f"Expected asymmetry P[3,0] small, got {P_good[3, 0].item():.3f}"
    print(
        f"[PASS] test_directedness_and_null_edge: bad_null={P_bad[:,-1].mean().item():.3f}, "
        f"good_P03={P_good[0,3].item():.3f}, good_P30={P_good[3,0].item():.4f}"
    )


def test_gradients_and_d2_loading() -> None:
    """Verify exact gradient routing (L_pair, L_null, L_rel -> z_op, zero leak to EMA/Anchor) & D2 init."""
    torch.manual_seed(2)
    model = D4BehaviorModel(init_seed=42, rel_distill_enabled=True)
    enc_params = sum(p.numel() for p in model.local_encoder.parameters())
    bilin_params = sum(p.numel() for p in model.bilinear_pred.parameters())
    rel_params = sum(p.numel() for p in model.rel_distill.parameters())
    assert enc_params == 42_573_312, f"Encoder params changed! {enc_params}"

    info = load_d2_e38b_into_d4(model, D2_E38B_ENCODER_EMA_CKPT)
    assert info["anchor_e0_sha256"] == "7da3f4dfc0de06bb", f"Unexpected E0 sha: {info}"
    print(
        f"[PASS] D2 E38-B load: enc={enc_params/1e6:.2f}M, bilin={bilin_params/1e6:.2f}M, "
        f"rel={rel_params/1e6:.2f}M, E0={info['anchor_e0_sha256']}, y_rms={info['target_y_rms']:.5f}"
    )

    # Tiny batch gradient check on CPU
    B = 6
    cc = torch.randn(B, 4, 2, 16, 768)
    cf = torch.randn(B, 4, 2, 16, 768)
    cn = torch.randn(B, 4, 2, 16, 768)
    ep = torch.arange(B)

    # 1. Check L_rel gradient strictly reaches local_encoder and NOT bilinear_pred_ema / anchor_encoder
    model.zero_grad(set_to_none=True)
    out = model(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, w_lam=0.0, w_pair=0.0, w_rel=1.0, w_anchor=0.0, w_reg=0.0,
    )
    out["total_loss"].backward()
    enc_g = sum(p.grad.abs().sum().item() for p in model.local_encoder.parameters() if p.grad is not None)
    rel_g = sum(p.grad.abs().sum().item() for p in model.rel_distill.parameters() if p.grad is not None)
    ema_g = sum(
        p.grad.abs().sum().item()
        for p in list(model.bilinear_pred_ema.parameters()) + list(model.anchor_encoder.parameters())
        if p.grad is not None
    )
    assert enc_g > 0.0, "L_rel did NOT send gradients back to local_encoder!"
    assert rel_g > 0.0, "L_rel did NOT send gradients to rel_distill!"
    assert ema_g == 0.0, "EMA / Anchor received gradients!"
    print(f"[PASS] L_rel grad check: enc_grad={enc_g:.4f}, rel_grad={rel_g:.4f}, ema_grad={ema_g:.1f}")

    # 2. Check L_pair (with null_weight=0) sends grad to U_net, v_net, local_encoder and ZERO to b_net
    model.zero_grad(set_to_none=True)
    model.null_weight = 0.0
    out2 = model(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, w_lam=0.0, w_pair=1.0, w_rel=0.0, w_anchor=0.0, w_reg=0.0,
    )
    out2["total_loss"].backward()
    b_g = sum(
        p.grad.abs().sum().item()
        for n, p in model.bilinear_pred.named_parameters()
        if n.startswith("b_") and p.grad is not None
    )
    u_g = sum(
        p.grad.abs().sum().item()
        for n, p in model.bilinear_pred.named_parameters()
        if n.startswith("u_") and p.grad is not None
    )
    v_g = sum(
        p.grad.abs().sum().item()
        for n, p in model.bilinear_pred.named_parameters()
        if n.startswith("v_") and p.grad is not None
    )
    enc_g2 = sum(p.grad.abs().sum().item() for p in model.local_encoder.parameters() if p.grad is not None)
    assert b_g == 0.0, f"b_net leaked gradients from pairwise loss: {b_g}"
    assert u_g > 0.0 and v_g > 0.0 and enc_g2 > 0.0
    print(f"[PASS] L_pair grad isolation: b_grad={b_g:.1f}, u_grad={u_g:.4f}, v_grad={v_g:.4f}, enc_grad={enc_g2:.4f}")


def benchmark_b2_gpu() -> None:
    """Measure exact B=256 B^2 Bilinear pairwise compute latency and VRAM on CUDA."""
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available for B=256 benchmark")
        return
    dev = torch.device("cuda:0")
    pred = BilinearDynamicsPredictor().to(dev)
    rel = RelationalDistillationHead().to(dev)
    B = 256
    ctx = torch.randn(B, 32, 384, device=dev)
    tgt = torch.randn(B, 32, 384, device=dev)
    z_op = torch.randn(B, 32, 384, device=dev, requires_grad=True)
    ep = torch.arange(B, device=dev)

    # Warmup
    for _ in range(5):
        loss, _ = pred.forward_loss(ctx, tgt, z_op, z_op, ep, ep)
        loss.backward()
        pred.zero_grad(set_to_none=True)
        z_op.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        loss, _ = pred.forward_loss(ctx, tgt, z_op, z_op, ep, ep)
        loss.backward()
        pred.zero_grad(set_to_none=True)
        z_op.grad = None
    torch.cuda.synchronize()
    dt_ms = 1000.0 * (time.perf_counter() - t0) / iters
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

    # Also time pure forward B^2 matrix build + RelDistill
    with torch.no_grad():
        pw = pred.compute_pairwise_matrix(ctx, tgt, z_op)
        valid = build_cross_episode_mask(ep, ep)
        p_dyn, _ = compute_dynamics_distribution(pw["u_ij"], valid)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(iters):
        l_rel, _ = rel.forward_kl(z_op, z_op, valid, p_dyn)
        l_rel.backward()
        rel.zero_grad(set_to_none=True)
        z_op.grad = None
    torch.cuda.synchronize()
    rel_ms = 1000.0 * (time.perf_counter() - t1) / iters

    naive_gb = (B * B * 32 * 384 * 4) / (1024 ** 3)
    print(
        f"[BENCH B=256 on {torch.cuda.get_device_name(dev)}] "
        f"Bilinear fwd+bwd={dt_ms:.2f} ms/step, RelDistill fwd+bwd={rel_ms:.2f} ms/step, "
        f"Bilinear peak VRAM={peak_mb:.1f} MiB (vs naive (B,B,D) tensor alone = {naive_gb:.2f} GiB!)"
    )


if __name__ == "__main__":
    test_algebraic_exactness()
    test_directedness_and_null_edge()
    test_gradients_and_d2_loading()
    benchmark_b2_gpu()
