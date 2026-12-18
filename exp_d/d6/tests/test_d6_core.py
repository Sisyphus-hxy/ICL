#!/usr/bin/env python3
"""Unit tests verifying D6 mathematical invariants and exact D3-CellReuse parity."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d2 import OP_DIM
from exp_d.d3.model import D3BehaviorModel
from exp_d.d6.model import D6BehaviorModel, D6CellReuseModule, _DonorPayloadGradMod


def test_encoder_param_count_and_state_dict_parity() -> None:
    m_d3 = D3BehaviorModel(active_cell_reuse=True, struct_code=False, init_seed=42)
    m_d6 = D6BehaviorModel(grad_mode="conflict_project", init_seed=42)
    enc_n = sum(p.numel() for p in m_d6.local_encoder.parameters())
    assert enc_n == 42_573_312, f"Expected 42,573,312 encoder params, got {enc_n:,}"
    assert set(m_d3.state_dict().keys()) == set(m_d6.state_dict().keys())


def test_donor_payload_grad_mod_invariants() -> None:
    torch.manual_seed(123)
    N, D = 64, OP_DIM
    z_base = torch.randn(N, D)
    g_ref = torch.randn(N, D)
    g_up = torch.randn(N, D)

    # 1. Passthrough
    z0 = z_base.clone().requires_grad_(True)
    y0 = _DonorPayloadGradMod.apply(z0, g_ref, 0, 1e-12, None)
    assert torch.equal(y0, z0)
    (y0 * g_up).sum().backward()
    assert torch.allclose(z0.grad, g_up, atol=1e-6)

    # 2. Conflict-Projected
    z1 = z_base.clone().requires_grad_(True)
    st1 = {}
    y1 = _DonorPayloadGradMod.apply(z1, g_ref, 1, 1e-12, st1)
    assert torch.equal(y1, z1)
    (y1 * g_up).sum().backward()
    g1 = z1.grad
    dots_after = (g1 * g_ref).sum(dim=-1)
    assert float(dots_after.min().item()) >= -1e-5, f"Negative residual dot: {dots_after.min().item()}"
    # Aligned cells must be strictly unchanged
    aligned = (g_up * g_ref).sum(dim=-1) >= 0
    assert torch.allclose(g1[aligned], g_up[aligned], atol=1e-6)
    assert st1["grad_conflict_frac"] > 0.2

    # 3. Norm-Matched
    z2 = z_base.clone().requires_grad_(True)
    st2 = {}
    y2 = _DonorPayloadGradMod.apply(z2, g_ref, 2, 1e-12, st2)
    assert torch.equal(y2, z2)
    (y2 * g_up).sum().backward()
    g2 = z2.grad
    assert torch.allclose(g2.norm(dim=-1), g1.norm(dim=-1), atol=1e-5, rtol=1e-5)
    cos_dir = F.cosine_similarity(g2, g_up, dim=-1)
    assert float(cos_dir.min().item()) > 0.999999


def test_reuse_module_exact_isolation() -> None:
    """Verify forward_pred, Router params, and Router encoder paths have IDENTICAL gradients across modes."""
    torch.manual_seed(42)
    N = 48
    base_mod = D6CellReuseModule(grad_mode="passthrough", dropout=0.0)
    base_mod.eval()

    z_raw = torch.randn(N, OP_DIM)
    cell = torch.randint(0, 32, (N,))
    ep = torch.arange(N) // 4
    ctx = torch.randn(N, OP_DIM)
    tgt = torch.randn(N, OP_DIM)

    results = {}
    for mode in ("passthrough", "conflict_project", "norm_matched"):
        mod = D6CellReuseModule(grad_mode=mode, dropout=0.0)
        mod.load_state_dict(copy.deepcopy(base_mod.state_dict()), strict=True)
        mod.eval()

        # Separate z_router vs z_donor leaf check: pass same z_in as both zl & zg,
        # AND check router/predictor parameter grads!
        z_in = z_raw.clone().requires_grad_(True)
        loss, stats = mod.forward_loss(
            z_in, z_in, cell, cell, ep, ep, ctx, tgt, self_weight=0.0, null_weight=0.25, bal_weight=0.05
        )
        # Before backward: forward_pred must have ZERO grads (g_ref did not leak!)
        for n, p in mod.named_parameters():
            assert p.grad is None, f"Grad leaked before backward on {n}"

        loss.backward()
        results[mode] = {
            "loss": float(loss.item()),
            "z_grad": z_in.grad.detach().clone(),
            "param_grads": {n: p.grad.detach().clone() for n, p in mod.named_parameters()},
            "grad_stats": dict(mod.last_grad_stats),
        }

    # 1. Exact forward loss identity
    assert abs(results["passthrough"]["loss"] - results["conflict_project"]["loss"]) < 1e-6
    assert abs(results["passthrough"]["loss"] - results["norm_matched"]["loss"]) < 1e-6

    # 2. Exact Router & Predictor parameter gradient identity across ALL 3 modes!
    for mode in ("conflict_project", "norm_matched"):
        for n in results["passthrough"]["param_grads"]:
            diff = (results[mode]["param_grads"][n] - results["passthrough"]["param_grads"][n]).abs().max().item()
            assert diff < 1e-5, f"Param grad drifted in {mode} on {n}: max_diff={diff}"

    # 3. z_grad must genuinely differ between passthrough, conflict_project, and norm_matched!
    d_proj = (results["conflict_project"]["z_grad"] - results["passthrough"]["z_grad"]).abs().max().item()
    d_norm = (results["norm_matched"]["z_grad"] - results["passthrough"]["z_grad"]).abs().max().item()
    d_pn = (results["conflict_project"]["z_grad"] - results["norm_matched"]["z_grad"]).abs().max().item()
    assert d_proj > 1e-5 and d_norm > 1e-6 and d_pn > 1e-5, (
        f"Expected non-trivial z_grad differences: proj={d_proj}, norm={d_norm}, pn={d_pn}"
    )


def test_cudnn_flash_attention_smoke() -> None:
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda:0")
    m = D6BehaviorModel(grad_mode="conflict_project", init_seed=42).to(device)
    m.freeze_anchor_from_encoder(m.local_encoder.state_dict())
    cc = torch.randn(4, 4, 2, 16, 768, device=device, dtype=torch.float16)
    cf = torch.randn(4, 4, 2, 16, 768, device=device, dtype=torch.float16)
    cn = torch.randn(4, 4, 2, 16, 768, device=device, dtype=torch.float16)
    ep = torch.arange(4, device=device)
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        out = m(
            clip_curr=cc, pad_curr=None, clip_fut=cf, pad_fut=None, clip_neg=cn, pad_neg=None,
            ep_local=ep, w_lam=0.1, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0, w_anchor=0.5, w_reg=0.05
        )
        out["total_loss"].backward()
    assert m.reuse_module.last_grad_stats["grad_conflict_frac"] >= 0.0
    assert m.reuse_module.last_grad_stats["grad_proj_retain"] <= 1.0


if __name__ == "__main__":
    test_encoder_param_count_and_state_dict_parity()
    test_donor_payload_grad_mod_invariants()
    test_reuse_module_exact_isolation()
    test_cudnn_flash_attention_smoke()
    print("ALL D6 CORE UNIT TESTS PASSED!", flush=True)
