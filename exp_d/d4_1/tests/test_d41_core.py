#!/usr/bin/env python3
"""Unit tests & real-checkpoint gradient/VRAM/timing verification for D4.1."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d2.model import module_sha256
from exp_d.d4_1 import (
    D2_E38B_ENCODER_EMA_CKPT,
    D41_W_BILIN,
    D41_W_LAM,
    D41_W_REUSE,
    D4_WARMUP_CKPT,
    LAMBDA_REG,
    SPATIAL_REL_LAMBDA,
)
from exp_d.d4_1.model import (
    D41BehaviorModel,
    compute_hybrid_edge_distribution,
    load_d2_and_d4_warmup_into_d41,
)


def test_gradient_isolation_and_spatial_preservation() -> None:
    """Verify:
      1. Bilinear loss `L_bilin` sends EXACT ZERO gradient to `local_encoder` (no 32D bottleneck!).
      2. Hybrid Spatial FiLM Reuse `L_reuse` sends gradients to ALL 32 spatial tokens of `z_op`.
      3. Spatial RelDistill `L_rel` sends gradients to ALL 32 spatial tokens of `z_op` (d41_full only).
      4. Fixed Anchor E0 stays immutable with zero gradient.
      5. Self and same-episode pairs are strictly masked out (zero edge weight).
    """
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = D41BehaviorModel(init_seed=42, rel_distill_enabled=True, dropout=0.0).to(dev)
    info = load_d2_and_d4_warmup_into_d41(model, D2_E38B_ENCODER_EMA_CKPT, D4_WARMUP_CKPT)
    assert info["anchor_e0_sha256"] == "7da3f4dfc0de06bb", f"Unexpected E0 sha: {info['anchor_e0_sha256']}"
    assert info["d4_warmup_gate_pass"] is True

    enc_params = [p for p in model.local_encoder.parameters() if p.requires_grad]
    bilin_params = [p for p in model.bilinear_pred.parameters() if p.requires_grad]
    reuse_params = [p for p in model.reuse_module.parameters() if p.requires_grad]
    rel_params = [p for p in model.rel_distill.parameters() if p.requires_grad]
    print(
        f"[Params] enc={sum(p.numel() for p in enc_params)/1e6:.2f}M | "
        f"reuse={sum(p.numel() for p in reuse_params)/1e6:.2f}M | "
        f"bilin={sum(p.numel() for p in bilin_params)/1e6:.2f}M | "
        f"rel={sum(p.numel() for p in rel_params)/1e6:.2f}M",
        flush=True,
    )
    assert abs(sum(p.numel() for p in enc_params) - 42_573_312) == 0, "Encoder params drifted from 42.57M!"

    B = 32
    torch.manual_seed(123)
    cc = torch.randn(B, 4, 2, 16, 768, device=dev)
    cf = torch.randn(B, 4, 2, 16, 768, device=dev)
    cn = torch.randn(B, 4, 2, 16, 768, device=dev)
    # Deliberately include repeated episode IDs to verify cross-episode masking
    ep = torch.arange(B, device=dev) // 2

    model.train()
    # Test 1: L_bilin ONLY -> ZERO grad into local_encoder, NON-ZERO grad into bilinear_pred
    out1 = model(
        clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
        ep_local=ep, w_lam=0.0, w_reuse=0.0, w_bilin=1.0, w_rel=0.0, w_anchor=0.0, w_reg=0.0,
    )
    g_enc_bilin = torch.autograd.grad(out1["total_loss"], enc_params, retain_graph=True, allow_unused=True)
    assert all(g is None for g in g_enc_bilin), "BUG: L_bilin leaked gradient into local_encoder!"
    g_bilin = torch.autograd.grad(out1["total_loss"], bilin_params, retain_graph=False, allow_unused=True)
    assert any(g is not None and g.abs().sum().item() > 0 for g in g_bilin), "L_bilin must train bilinear_pred!"
    print("[PASS] 1. L_bilin strictly isolates encoder (zero 32D bottleneck grad) while training bilinear_pred.")

    # Test 2: L_reuse ONLY -> non-zero gradient to ALL 32 spatial tokens of z_op!
    b_curr = model.encode_local_behavior(cc)
    z_op = model.extract_z_op(b_curr).float()
    z_op.retain_grad()
    anc = model.encode_e38b_anchor_signals(cc, None, cf, None)
    ema_sig = model.compute_ema_dynamics_and_teacher(anc["ctx_reuse"], anc["tgt_reuse"], cc, None, ep)
    l_reu, r_stats = model.compute_hybrid_spatial_reuse_loss(
        z_op, ep, anc["ctx_reuse"], anc["tgt_reuse"], ema_sig["u_ij_ema"]
    )
    l_reu.backward()
    tok_gnorms = z_op.grad.detach().norm(dim=(0, 2))  # (32,)
    assert tok_gnorms.shape == (32,) and (tok_gnorms > 0).all(), f"Dead spatial tokens in L_reuse: {tok_gnorms}"
    print(
        f"[PASS] 2. Hybrid D2 Spatial FiLM Reuse drives ALL 32 spatial tokens "
        f"(min_tok_g={tok_gnorms.min():.5f}, max_tok_g={tok_gnorms.max():.5f}, p_null={r_stats['hyb_null_prob']:.3f})."
    )
    model.zero_grad(set_to_none=True)

    # Test 3: L_rel ONLY -> non-zero gradient to ALL 32 spatial tokens of z_op!
    b_curr = model.encode_local_behavior(cc)
    z_op = model.extract_z_op(b_curr).float()
    z_op.retain_grad()
    l_rel, rel_stats = model.rel_distill.forward_kl(z_op, z_op, ema_sig["valid"], ema_sig["p_teach"])
    l_rel.backward()
    tok_gnorms_rel = z_op.grad.detach().norm(dim=(0, 2))
    assert tok_gnorms_rel.shape == (32,) and (tok_gnorms_rel > 0).all(), f"Dead spatial tokens in L_rel: {tok_gnorms_rel}"
    print(
        f"[PASS] 3. Spatial RelDistill drives ALL 32 spatial tokens "
        f"(min_tok_g={tok_gnorms_rel.min():.5f}, max_tok_g={tok_gnorms_rel.max():.5f}, "
        f"cell_ent={rel_stats['rel_cell_ent_norm']:.3f})."
    )
    model.zero_grad(set_to_none=True)

    # Test 4: Cross-episode masking & Null candidate sanity
    hyb = compute_hybrid_edge_distribution(
        model.reuse_module, z_op.detach(), z_op.detach(), ema_sig["u_ij_ema"], ep, ep
    )
    same_ep_mask = ep[:, None] == ep[None, :]
    assert float(hyb["W"][same_ep_mask].abs().max().item()) == 0.0, "Same-episode leak in hybrid W!"
    assert float(hyb["W_cond"][same_ep_mask].abs().max().item()) == 0.0, "Same-episode leak in W_cond!"
    row_sums = hyb["P_ext"].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), "P_ext rows do not sum to 1!"
    assert float(hyb["p_null"].mean().item()) > 0.0, "Null probability collapsed to 0!"
    print(
        f"[PASS] 4. Strict cross-episode mask verified; P_ext sums to 1; "
        f"p_null={hyb['p_null'].mean().item():.3f}."
    )

    # Test 5: Full B=256 forward+backward VRAM, timing, and grad-norm calibration check!
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        B256 = 256
        cc256 = torch.randn(B256, 4, 2, 16, 768, device=dev)
        cf256 = torch.randn(B256, 4, 2, 16, 768, device=dev)
        cn256 = torch.randn(B256, 4, 2, 16, 768, device=dev)
        ep256 = torch.arange(B256, device=dev)

        t0 = time.perf_counter()
        out256 = model(
            clip_curr=cc256, pad_curr=None, clip_fut=cf256, pad_fut=None, clip_neg=cn256, pad_neg=None,
            ep_local=ep256, w_lam=D41_W_LAM, w_reuse=D41_W_REUSE, w_bilin=D41_W_BILIN,
            w_rel=SPATIAL_REL_LAMBDA, w_anchor=0.5, w_reg=LAMBDA_REG,
        )
        # Measure enc grad norms for L_reuse vs L_rel
        g_reu = torch.autograd.grad(out256["weighted_reuse"], enc_params, retain_graph=True, allow_unused=True)
        n_reu = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_reu if g is not None))
        g_rel = torch.autograd.grad(out256["weighted_rel"], enc_params, retain_graph=True, allow_unused=True)
        n_rel = math.sqrt(sum(float(g.detach().float().square().sum().item()) for g in g_rel if g is not None))
        out256["total_loss"].backward()
        torch.cuda.synchronize(dev)
        dt_ms = 1000.0 * (time.perf_counter() - t0)
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        assert module_sha256(model.anchor_encoder) == info["anchor_e0_sha256"]
        assert all(p.grad is None for p in model.anchor_encoder.parameters())
        print(
            f"[PASS] 5. Full B=256 D4.1-Full step: peak_vram={peak_gb:.2f} GiB | step_ms={dt_ms:.1f}ms | "
            f"||g_reuse||={n_reu:.4f}, ||g_rel(lam={SPATIAL_REL_LAMBDA})||={n_rel:.4f} "
            f"(ratio={n_rel/max(n_reu,1e-8):.3f})",
            flush=True,
        )


if __name__ == "__main__":
    test_gradient_isolation_and_spatial_preservation()
    print("\nALL D4.1 UNIT TESTS PASSED!", flush=True)
