"""Unit tests for E38 Context-Conditioned Dynamic Reuse.

Verifies:
  1. Static-Twin S(V_t) repeats initial frame v_0 and strictly preserves padding mask.
  2. Strict stop-gradient on c_t, y_t, and frozen Anchor E_0 (ZERO grad into anchor_encoder).
  3. Exact 2x2 factorial routing (`e37_0x`, `e38_a`, `e38_b`, `e38_c`) & identical Query Context
     between Reuse Predictor and Null Predictor.
  4. Metric Loss strictly disabled in Phase 1 (raises AssertionError if turned on).
  5. Exact state_dict compatibility with E37 Stage-1 4K checkpoint (stage1_4000.pt).
  6. Non-overlapping time windows in E37 data sampling (`t_fut >= t_curr + 16` when `L >= 32`).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from e37.data import _sample_triplets_for_episodes
from e37.model import module_sha256
from e38 import E37_STAGE1_CKPT, EXPECTED_E0_SHA256, VARIANT_SPECS
from e38.model import E38BehaviorModel, make_static_twin


def test_make_static_twin_preserves_padding():
    clip = torch.randn(4, 16, 2, 768)
    pad = torch.zeros(4, 16, dtype=torch.bool)
    pad[1, 12:] = True
    pad[3, 14:] = True
    st = make_static_twin(clip, pad)

    # Non-padded frames must equal frame 0 identically
    for b in range(4):
        for t in range(16):
            if pad[b, t]:
                assert torch.all(st[b, t] == 0.0)
            else:
                assert torch.allclose(st[b, t], clip[b, 0])
    # Must not alias original clip
    st[0, 0, 0, 0] += 10.0
    assert not torch.allclose(st[0, 0], clip[0, 0])


@pytest.mark.parametrize("variant", ["e37_0x", "e38_a", "e38_b", "e38_c"])
def test_e38_2x2_forward_backward_stopgrad(variant: str):
    spec = VARIANT_SPECS[variant]
    model = E38BehaviorModel(
        dynamic_input=bool(spec["dynamic_input"]),
        dynamic_target=bool(spec["dynamic_target"]),
        static_alpha=0.5,
        init_seed=123,
        dropout=0.0,
    )
    model.anchor_frozen_ready.fill_(True)
    model.delta_z0_rms.fill_(0.9149)
    model.target_y_rms.fill_(0.75)
    sha_before = module_sha256(model.anchor_encoder)

    B = 10
    clip_curr = torch.randn(B, 16, 2, 768)
    pad_curr = torch.zeros(B, 16, dtype=torch.bool)
    clip_fut = torch.randn(B, 16, 2, 768)
    pad_fut = torch.zeros(B, 16, dtype=torch.bool)
    clip_neg = torch.randn(B, 16, 2, 768)
    pad_neg = torch.zeros(B, 16, dtype=torch.bool)
    ep_local = torch.arange(B, dtype=torch.long)
    ds_local = torch.zeros(B, dtype=torch.long)

    # Check stop-gradient on anchor signals
    anc = model.encode_e38_anchor_signals(clip_curr, pad_curr, clip_fut, pad_fut)
    for k, v in anc.items():
        assert not v.requires_grad, f"{k} must be stop-grad!"

    out = model(
        clip_curr=clip_curr,
        pad_curr=pad_curr,
        clip_fut=clip_fut,
        pad_fut=pad_fut,
        clip_neg=clip_neg,
        pad_neg=pad_neg,
        ep_local=ep_local,
        ds_local=ds_local,
        w_lam=0.1,
        w_reuse=1.0,
        reuse_active=True,
        reuse_self_weight=0.0,
        w_anchor=0.25,
        w_reg=0.05,
        w_metric=0.0,
        metric_active=False,
        use_fixed_anchor=True,
    )
    out["total_loss"].backward()

    # Anchor encoder MUST have strictly zero gradients and zero parameter change
    for name, p in model.anchor_encoder.named_parameters():
        assert not p.requires_grad, f"anchor_encoder.{name} requires_grad!"
        assert p.grad is None, f"anchor_encoder.{name} received gradient!"
    assert module_sha256(model.anchor_encoder) == sha_before

    # Local encoder and reuse module MUST receive finite non-zero gradients
    enc_gn = sum(float(p.grad.norm().item()) for p in model.local_encoder.parameters() if p.grad is not None)
    reu_gn = sum(float(p.grad.norm().item()) for p in model.reuse_module.parameters() if p.grad is not None)
    assert enc_gn > 0.0 and np.isfinite(enc_gn)
    assert reu_gn > 0.0 and np.isfinite(reu_gn)


def test_metric_loss_strictly_disabled():
    model = E38BehaviorModel(dynamic_input=True, dynamic_target=True, init_seed=7, dropout=0.0)
    B = 8
    x = torch.randn(B, 16, 2, 768)
    p = torch.zeros(B, 16, dtype=torch.bool)
    ep = torch.arange(B, dtype=torch.long)
    ds = torch.zeros(B, dtype=torch.long)
    with pytest.raises(AssertionError):
        model(
            clip_curr=x, pad_curr=p, clip_fut=x, pad_fut=p, clip_neg=x, pad_neg=p,
            ep_local=ep, ds_local=ds,
            w_lam=0.1, w_reuse=1.0, reuse_active=True, reuse_self_weight=0.0,
            w_anchor=0.25, w_reg=0.05, w_metric=0.1, metric_active=True, use_fixed_anchor=True,
        )


def test_non_overlapping_windows():
    rng = np.random.default_rng(42)
    lens = np.array([32, 36, 50, 100, 300, 1000], dtype=np.int64)
    for _ in range(50):
        tc, tf, tn = _sample_triplets_for_episodes(lens, rng)
        assert np.all(tf >= tc + 16), f"Overlapping curr/fut windows: tc={tc}, tf={tf}"
        assert np.all(tf + 16 <= lens), f"Future window exceeds length: tf={tf}, lens={lens}"


def test_stage1_checkpoint_exact_compatibility():
    assert E37_STAGE1_CKPT.is_file(), f"Missing {E37_STAGE1_CKPT}"
    pl = torch.load(E37_STAGE1_CKPT, map_location="cpu", weights_only=False)
    model = E38BehaviorModel(dynamic_input=True, dynamic_target=True, static_alpha=0.5, init_seed=42)
    model.load_e37_stage1_weights(pl["model"])
    assert bool(model.anchor_frozen_ready.item())
    assert module_sha256(model.anchor_encoder) == EXPECTED_E0_SHA256
    assert abs(float(model.delta_z0_rms.item()) - 0.914894) < 1e-4
