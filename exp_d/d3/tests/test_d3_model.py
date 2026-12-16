"""Unit tests for D3 models, FSQ, saliency gate, and 2D spatial detrending."""

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EXP_ROOT = REPO_ROOT / "exp"
for p in (str(REPO_ROOT), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_d.d3.fsq import D3StructCodeBottleneck, FiniteScalarQuantizer
from exp_d.d3.model import (
    D3BehaviorModel,
    compute_self_supervised_saliency,
    detrend_2d_spatial_position,
)


def test_fsq_codebook_free_and_ste():
    fsq = FiniteScalarQuantizer(levels=(8, 5, 5, 5))
    assert fsq.num_codes == 1000
    assert sum(p.numel() for p in fsq.parameters()) == 0
    z = torch.randn(32, 8, 4, requires_grad=True)
    zq, idx = fsq(z)
    assert zq.shape == (32, 8, 4)
    assert idx.shape == (32, 8)
    assert idx.min() >= 0 and idx.max() < 1000
    zq.square().mean().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    stats = fsq.compute_code_stats(idx)
    assert 0.0 < stats["fsq_code_usage"] <= 1.0
    assert stats["fsq_perplexity"] >= 1.0


def test_saliency_and_detrend():
    tgt = torch.randn(4, 32, 384)
    tgt[:, :8, :] *= 5.0
    gate, top_idx, is_top, s_norm = compute_self_supervised_saliency(tgt, top_k=8, bg_floor=0.05)
    assert gate.shape == (4, 32)
    assert top_idx.shape == (4, 8)
    assert is_top.sum(dim=-1).eq(8).all()
    assert (gate[is_top].min() > gate[~is_top].max())

    # Detrending removes static 2D (row, col) bias
    sp_idx = torch.arange(16).repeat(4)
    bias = torch.randn(16, 64) * 10.0
    z = bias[sp_idx] + torch.randn(64, 64) * 0.01
    z_det = detrend_2d_spatial_position(z, sp_idx)
    assert z_det.abs().mean() < 0.05


def test_all_three_d3_variants_forward_backward():
    B = 4
    clip_curr = torch.randn(B, 4, 2, 16, 768)
    clip_fut = torch.randn(B, 4, 2, 16, 768)
    clip_neg = torch.randn(B, 4, 2, 16, 768)
    ep = torch.arange(B, dtype=torch.long)

    for name, act_cell, sc in [
        ("d3_cell_reuse", True, False),
        ("d3_struct_code", False, True),
        ("d3_full", True, True),
    ]:
        model = D3BehaviorModel(active_cell_reuse=act_cell, struct_code=sc)
        model.freeze_anchor_from_encoder(model.local_encoder.state_dict())
        out = model(
            clip_curr=clip_curr,
            pad_curr=None,
            clip_fut=clip_fut,
            pad_fut=None,
            clip_neg=clip_neg,
            pad_neg=None,
            ep_local=ep,
            w_lam=0.5,
            w_reuse=1.0,
            reuse_active=True,
            reuse_self_weight=0.0,
            w_anchor=0.1,
            w_reg=0.05,
            use_ddp_gather=False,
        )
        assert out["b_curr"].shape == (B, 32, 768), f"{name}: bad b_curr shape"
        assert torch.isfinite(out["total_loss"]), f"{name}: non-finite loss"
        out["total_loss"].backward()
        enc_params = sum(p.numel() for p in model.local_encoder.parameters())
        assert enc_params == 42573312, f"{name}: enc_params={enc_params}"
        print(f"[PASS] {name}: loss={out['total_loss'].item():.4f}, enc_params={enc_params:,}")


if __name__ == "__main__":
    test_fsq_codebook_free_and_ste()
    test_saliency_and_detrend()
    test_all_three_d3_variants_forward_backward()
    print("ALL D3 MODEL UNIT TESTS PASSED!")
